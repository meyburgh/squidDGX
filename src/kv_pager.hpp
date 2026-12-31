#pragma once

#include "config.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace squid {

// 3-Tier KV Page-Table Eviction & Prefetch Manager:
//   Tier 1: GPU VRAM physical frames (0 .. vram_pages - 1)
//   Tier 2: 4 KiB-aligned lazily allocated Host RAM slabs (CUDA-registered on discrete GPUs)
//   Tier 3: 4 KiB-aligned NVMe O_DIRECT backing file (falling back to buffered + DONTNEED)
//
// Pure C++20 + POSIX with pluggable GPU/DMA ops so Engine uses real async CUDA DMA
// while unit tests can exercise all tier transitions deterministically under Valgrind.

struct KvPagerConfig {
    uint64_t ram_mb = 0;         // --kv-ram-mb: Tier 2 host RAM budget in MiB (0 = disabled unless nvme_dir set)
    std::string nvme_dir;        // --kv-nvme-dir: optional Tier 3 NVMe swap directory
    uint64_t nvme_mb = 0;        // --kv-nvme-mb: Tier 3 backing file cap in MiB (0 = auto from statvfs)
    uint32_t quantum_steps = 16; // --kv-quantum: decode steps per resident quantum before rotation
};

// Pluggable GPU/DMA operations (0 == success, non-zero == error).
// Keeps kv_pager.cpp free of libcudart link dependencies for CPU unit tests.
struct KvPagerOps {
    static constexpr int kMemcpyH2D = 1;
    static constexpr int kMemcpyD2H = 2;

    int (*memcpy_async)(void* dst, const void* src, size_t bytes, int kind, void* stream) = nullptr;
    int (*stream_create)(void** out_stream) = nullptr;
    int (*stream_destroy)(void* stream) = nullptr;
    int (*stream_sync)(void* stream) = nullptr;
    int (*event_create)(void** out_event) = nullptr;
    int (*event_destroy)(void* event) = nullptr;
    int (*event_record)(void* event, void* stream) = nullptr;
    int (*stream_wait_event)(void* stream, void* event) = nullptr;
    int (*host_register)(void* ptr, size_t bytes) = nullptr;
    int (*host_unregister)(void* ptr) = nullptr;
};

struct KvPageSlice {
    void* dev_base = nullptr; // base pointer of this slice's global KV buffer in VRAM
    size_t page_bytes = 0;    // bytes per 256-token page in this slice
    size_t host_off = 0;      // offset within a 4 KiB-aligned host/NVMe page frame
};

struct KvPagerStats {
    uint64_t vram_pages = 0;
    uint64_t ram_pages = 0;
    uint64_t nvme_pages = 0;
    uint64_t vram_free = 0;
    uint64_t ram_free = 0;
    uint64_t nvme_free = 0;
    uint64_t logical_free = 0;
    uint64_t evict_v2r = 0;
    uint64_t evict_r2n = 0;
    uint64_t promo_r2v = 0;
    uint64_t promo_n2r = 0;
    uint64_t clean_drops = 0;
    uint64_t ram_bytes_allocated = 0;
};

enum class KvPageState : uint8_t {
    Unalloc = 0,
    Vram = 1,
    Ram = 2,
    Nvme = 3,
};

struct KvPageDesc {
    KvPageState state = KvPageState::Unalloc;
    uint8_t vram_dirty = 0; // VRAM copy modified since last sync to RAM
    uint8_t ram_dirty = 0;  // RAM copy modified since last sync to NVMe
    uint8_t reserved = 0;
    int32_t vram_frame = -1;
    int32_t ram_frame = -1;
    int32_t nvme_slot = -1;
    uint64_t lru_tick = 0;
};

class KvPager {
public:
    static constexpr uint32_t kMaxSlices = 36;      // 8 global visits * 4 + 1 DSpark global * 4
    static constexpr uint32_t kMaxRamFrames = 32768;
    static constexpr uint32_t kMaxNvmeSlots = 65536;
    static constexpr uint32_t kSlabFrames = 4;      // lazy RAM allocation granularity

    KvPager() = default;
    ~KvPager() { deinit(); }

    KvPager(const KvPager&) = delete;
    KvPager& operator=(const KvPager&) = delete;
    KvPager(KvPager&& other) noexcept;
    KvPager& operator=(KvPager&& other) noexcept;

    // Initializes the 3-tier pager over an Engine's global KV slices and VRAM frame pool.
    // Returns false if configuration is invalid or Tier 2/3 setup fails.
    bool init(const KvPagerConfig& cfg,
              const KvPagerOps& ops,
              uint32_t vram_pages,
              uint32_t max_slots,
              const KvPageSlice* slices,
              uint32_t num_slices);

    void deinit();
    void reset_all();

    bool is_active() const { return active_; }
    uint32_t vram_cap_pages() const { return vram_pages_; }
    uint32_t ram_cap_pages() const { return ram_pages_; }
    uint32_t nvme_cap_pages() const { return nvme_pages_; }
    size_t frame_bytes() const { return frame_bytes_; }

    // Pin active batch slots (bitmask of slot_id 0..MAX_BATCH_SLOTS-1) so their VRAM
    // frames cannot be evicted while a GPU step is being prepared or executed.
    void pin_slots(uint32_t slot_mask) { pinned_mask_ = slot_mask; }
    void unpin_all() { pinned_mask_ = 0; }
    uint32_t pinned_mask() const { return pinned_mask_; }

    // Returns true if `slot` can hold `needed_tokens` (single sequence <= vram_pages,
    // and additional pages fit across VRAM + RAM + NVMe free pools).
    bool can_fit_across_tiers(int slot, uint32_t needed_tokens) const;

    // Returns how many pages `slot` currently tracks (across all 3 tiers).
    uint32_t slot_num_pages(int slot) const;

    // Ensures all logical pages [0, needed_pages(needed_tokens)) of `slot` are resident in
    // Tier 1 VRAM, promoting from Tier 2/3 and evicting LRU unpinned pages as needed.
    // Updates `slot_pages_out[0..need_n-1]` with current VRAM frame indices and sets
    // `*out_pt_dirty = true` if the page table changed and `*out_promoted = true` if any
    // page was promoted from RAM/NVMe (so callers can rebuild QBox pages).
    // Newly allocated pages are marked dirty; caller can also mark frontier pages dirty.
    bool ensure_slot_kv(int slot,
                        uint32_t needed_tokens,
                        void* compute_stream,
                        int32_t* slot_pages_out,
                        uint32_t* slot_num_pages_out,
                        bool* out_pt_dirty,
                        bool* out_promoted);

    // Mark logical pages [start_page, end_page) of `slot` as dirty in VRAM (about to be written).
    void mark_dirty_range(int slot, uint32_t start_page, uint32_t end_page);

    // Releases all VRAM, RAM, and NVMe frames owned by `slot`.
    void release_slot(int slot);

    // Quantum-based resident-set filter for oversubscribed batches: selects a subset of
    // `candidates[0..n_cand-1]` whose combined `slot_needed_pages[s]` fits in `vram_pages_`,
    // rotating the starting candidate every `quantum_steps_` calls to prevent thrashing.
    int sched_filter_slots(const int* candidates,
                           int n_cand,
                           const uint32_t* slot_needed_pages,
                           int* out_selected,
                           bool advance_quantum = true);

    KvPagerStats get_stats() const;

private:
    struct FrameOwner {
        int16_t slot = -1;
        int16_t page = -1;
    };

    struct RamSlab {
        uint8_t* ptr = nullptr;
        size_t bytes = 0;
        uint32_t num_frames = 0;
        bool registered = false;
    };

    bool active_ = false;
    KvPagerConfig cfg_{};
    KvPagerOps ops_{};

    uint32_t max_slots_ = 0;
    uint32_t vram_pages_ = 0;
    uint32_t ram_pages_ = 0;
    uint32_t nvme_pages_ = 0;

    KvPageSlice slices_[kMaxSlices]{};
    uint32_t num_slices_ = 0;
    size_t frame_bytes_ = 0;

    void* dma_stream_ = nullptr;
    void* dma_event_ = nullptr;
    void* last_dma_stream_ = nullptr;
    bool dma_pending_ = false;
    uint64_t dma_gen_ = 1;

    // Logical page descriptors [MAX_BATCH_SLOTS][MAX_KV_PAGES]
    KvPageDesc* descs_ = nullptr;
    uint32_t slot_pages_count_[MAX_BATCH_SLOTS]{};
    uint32_t slot_vram_pages_[MAX_BATCH_SLOTS]{};
    uint64_t slot_lru_tick_[MAX_BATCH_SLOTS]{};

    // Tier 1 (VRAM) free stack + reverse owner table
    int32_t* free_vram_ = nullptr;
    uint32_t free_vram_cnt_ = 0;
    FrameOwner* vram_owner_ = nullptr;

    // Tier 2 (Host RAM) lazy slabs + free stack + reverse owner table
    RamSlab* ram_slabs_ = nullptr;
    uint32_t ram_slab_cap_ = 0;
    uint32_t ram_allocated_frames_ = 0;
    uint64_t ram_bytes_allocated_ = 0;
    int32_t* free_ram_ = nullptr;
    uint32_t free_ram_cnt_ = 0;
    FrameOwner* ram_owner_ = nullptr;
    uint64_t* ram_dma_gen_ = nullptr;

    // Tier 3 (NVMe) backing file + free stack
    int nvme_fd_ = -1;
    bool nvme_direct_ = false;
    std::string nvme_path_;
    int32_t* free_nvme_ = nullptr;
    uint32_t free_nvme_cnt_ = 0;

    uint32_t pinned_mask_ = 0;
    int32_t pinned_ram_frame_ = -1;
    uint64_t lru_clock_ = 1;
    uint32_t quantum_head_ = 0;
    uint32_t quantum_tick_ = 0;

    // Counters
    uint64_t evict_v2r_ = 0;
    uint64_t evict_r2n_ = 0;
    uint64_t promo_r2v_ = 0;
    uint64_t promo_n2r_ = 0;
    uint64_t clean_drops_ = 0;

    mutable std::mutex stats_mu_;
    KvPagerStats stats_{};

    KvPageDesc& desc(int slot, uint32_t page) {
        return descs_[static_cast<size_t>(slot) * MAX_KV_PAGES + page];
    }
    const KvPageDesc& desc(int slot, uint32_t page) const {
        return descs_[static_cast<size_t>(slot) * MAX_KV_PAGES + page];
    }

    uint8_t* ram_frame_ptr(int32_t ram_frame) const;
    bool alloc_ram_slab();
    int32_t alloc_ram_frame(void* compute_stream);
    int32_t alloc_vram_frame(void* compute_stream, bool* dma_used);
    bool evict_one_vram_to_ram(void* compute_stream, bool* dma_used);
    bool evict_one_ram_to_nvme(void* compute_stream);
    bool reclaim_shadow_nvme_slot();
    bool sync_dma_if_pending(void* compute_stream);
    bool sync_dma_for_ram_frame(int32_t ram_frame, void* compute_stream);
    uint64_t effective_lru_tick(int slot, const KvPageDesc& d) const {
        if (d.state != KvPageState::Vram) return d.lru_tick;
        return (d.lru_tick >= slot_lru_tick_[slot]) ? d.lru_tick : slot_lru_tick_[slot];
    }
    bool disable_nvme_direct();
    void publish_stats();
    bool dma_page_v2r(int32_t vram_frame, int32_t ram_frame, void* compute_stream, bool* dma_used);
    bool dma_page_r2v(int32_t ram_frame, int32_t vram_frame, void* compute_stream, bool* dma_used);
    bool nvme_write_frame(int32_t nvme_slot, const uint8_t* buf);
    bool nvme_read_frame(int32_t nvme_slot, uint8_t* buf);
    void free_vram_frame(int32_t f);
    void free_ram_frame(int32_t f);
    void free_nvme_slot(int32_t s);
};

} // namespace squid
