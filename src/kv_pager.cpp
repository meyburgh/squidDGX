#include "kv_pager.hpp"

#include "tiger.hpp"

#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace squid {

namespace {

constexpr size_t kPageAlign = 4096;

uint64_t tokens_to_pages(uint32_t needed_tokens) {
    return (static_cast<uint64_t>(needed_tokens) + static_cast<uint64_t>(KV_PAGE_SIZE) - 1ULL) /
           static_cast<uint64_t>(KV_PAGE_SIZE);
}

bool pread_all_eintr(int fd, uint8_t* dst, size_t len, uint64_t off, int* out_errno) {
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd, dst + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return false;
        }
        if (n == 0) {
            if (out_errno) *out_errno = EIO;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

bool pwrite_all_eintr(int fd, const uint8_t* src, size_t len, uint64_t off, int* out_errno) {
    size_t done = 0;
    while (done < len) {
        const ssize_t n = ::pwrite(fd, src + done, len - done, static_cast<off_t>(off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            if (out_errno) *out_errno = errno;
            return false;
        }
        if (n == 0) {
            if (out_errno) *out_errno = EIO;
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
}

} // namespace

bool KvPager::init(const KvPagerConfig& cfg,
                   const KvPagerOps& ops,
                   uint32_t vram_pages,
                   uint32_t max_slots,
                   const KvPageSlice* slices,
                   uint32_t num_slices) {
    deinit();

    if (cfg.ram_mb == 0 && cfg.nvme_dir.empty()) {
        return true; // disabled cleanly
    }
    if (vram_pages == 0 || vram_pages > static_cast<uint32_t>(MAX_KV_PAGES)) return false;
    if (max_slots == 0 || max_slots > static_cast<uint32_t>(MAX_BATCH_SLOTS)) return false;
    if (!slices || num_slices == 0 || num_slices > kMaxSlices) return false;
    if (!ops.memcpy_async) return false;

    cfg_ = cfg;
    if (cfg_.quantum_steps == 0) cfg_.quantum_steps = 16;
    ops_ = ops;
    vram_pages_ = vram_pages;
    max_slots_ = max_slots;
    num_slices_ = num_slices;

    size_t raw_bytes = 0;
    for (uint32_t i = 0; i < num_slices; ++i) {
        if (!slices[i].dev_base || slices[i].page_bytes == 0) {
            deinit();
            return false;
        }
        slices_[i] = slices[i];
        slices_[i].host_off = raw_bytes;
        if (slices[i].page_bytes > SIZE_MAX - raw_bytes) {
            deinit();
            return false;
        }
        raw_bytes += slices[i].page_bytes;
    }
    frame_bytes_ = static_cast<size_t>(align_up_u64(raw_bytes, kPageAlign));
    if (frame_bytes_ == 0) {
        deinit();
        return false;
    }

    // Tier 2 (Host RAM) capacity: if nvme_dir is set with ram_mb == 0, keep >= 2
    // staging frames in RAM so NVMe spilling/promoting can function without deadlock.
    uint64_t ram_budget_bytes = 0;
    if (cfg_.ram_mb > 0) {
        if (cfg_.ram_mb > (UINT64_MAX >> 20)) {
            fprintf(stderr, "[kv-pager] --kv-ram-mb overflow\n");
            deinit();
            return false;
        }
        ram_budget_bytes = cfg_.ram_mb << 20;
        const uint64_t frames = ram_budget_bytes / frame_bytes_;
        ram_pages_ = static_cast<uint32_t>(std::min<uint64_t>(frames, kMaxRamFrames));
    } else if (!cfg_.nvme_dir.empty()) {
        ram_pages_ = std::max<uint32_t>(2u, std::min<uint32_t>(kSlabFrames * 2u, kMaxRamFrames));
    }

    if (ram_pages_ < 2) {
        fprintf(stderr, "[kv-pager] --kv-ram-mb %llu MiB yields %u KV pages (page=%.2f MiB); need at least 2 RAM pages\n",
                static_cast<unsigned long long>(cfg_.ram_mb),
                ram_pages_,
                static_cast<double>(frame_bytes_) / (1024.0 * 1024.0));
        deinit();
        return false;
    }

    // Tier 3 (NVMe) backing file setup
    if (!cfg_.nvme_dir.empty()) {
        struct stat st{};
        if (::stat(cfg_.nvme_dir.c_str(), &st) != 0 || !S_ISDIR(st.st_mode)) {
            fprintf(stderr, "[kv-pager] --kv-nvme-dir '%s' is not an existing directory\n", cfg_.nvme_dir.c_str());
            deinit();
            return false;
        }
        uint64_t nvme_budget_bytes = 0;
        if (cfg_.nvme_mb > 0) {
            if (cfg_.nvme_mb > (UINT64_MAX >> 20)) {
                fprintf(stderr, "[kv-pager] --kv-nvme-mb overflow\n");
                deinit();
                return false;
            }
            nvme_budget_bytes = cfg_.nvme_mb << 20;
        } else {
            struct statvfs vfs{};
            if (::statvfs(cfg_.nvme_dir.c_str(), &vfs) == 0) {
                const uint64_t avail = static_cast<uint64_t>(vfs.f_bavail) * static_cast<uint64_t>(vfs.f_frsize);
                // Leave at least 2 GiB free and cap auto-size at 64 GiB.
                const uint64_t reserve = 2ULL << 30;
                const uint64_t usable = (avail > reserve) ? (avail - reserve) : 0ULL;
                nvme_budget_bytes = std::min<uint64_t>(usable, 64ULL << 30);
            }
        }
        const uint64_t max_off_pages = static_cast<uint64_t>(INT64_MAX) / static_cast<uint64_t>(frame_bytes_);
        const uint64_t nslots = nvme_budget_bytes / frame_bytes_;
        nvme_pages_ = static_cast<uint32_t>(std::min<uint64_t>(nslots, std::min<uint64_t>(kMaxNvmeSlots, max_off_pages)));
        if (nvme_pages_ < 2) {
            fprintf(stderr, "[kv-pager] Tier 3 NVMe budget in '%s' yields %u KV pages (page=%.2f MiB); need at least 2 NVMe pages\n",
                    cfg_.nvme_dir.c_str(), nvme_pages_, static_cast<double>(frame_bytes_) / (1024.0 * 1024.0));
            deinit();
            return false;
        }

        char path_buf[1024];
        const int pn = std::snprintf(path_buf, sizeof(path_buf), "%s/squid_kv_swap_%ld_%p.bin",
                                     cfg_.nvme_dir.c_str(), static_cast<long>(::getpid()), static_cast<const void*>(this));
        if (pn <= 0 || static_cast<size_t>(pn) >= sizeof(path_buf)) {
            fprintf(stderr, "[kv-pager] NVMe swap path too long\n");
            deinit();
            return false;
        }
        nvme_path_.assign(path_buf, static_cast<size_t>(pn));

        int flags = O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC;
#ifdef O_DIRECT
        nvme_fd_ = ::open(nvme_path_.c_str(), flags | O_DIRECT, 0600);
        if (nvme_fd_ >= 0) {
            nvme_direct_ = true;
        } else if (errno == EINVAL || errno == EOPNOTSUPP) {
            nvme_fd_ = ::open(nvme_path_.c_str(), flags, 0600);
            nvme_direct_ = false;
        }
#else
        nvme_fd_ = ::open(nvme_path_.c_str(), flags, 0600);
        nvme_direct_ = false;
#endif
        if (nvme_fd_ < 0) {
            fprintf(stderr, "[kv-pager] Failed to create NVMe swap file '%s' (errno=%d)\n",
                    nvme_path_.c_str(), errno);
            nvme_path_.clear();
            deinit();
            return false;
        }
        // Unlink immediately so SIGKILL/crash never leaks GiB swap files on disk.
        (void)::unlink(nvme_path_.c_str());
        nvme_path_.clear();
    }

    // Create optional async DMA stream & sync event
    if (ops_.stream_create && ops_.stream_create(&dma_stream_) != 0) {
        fprintf(stderr, "[kv-pager] Failed to create DMA stream\n");
        deinit();
        return false;
    }
    if (ops_.event_create && ops_.event_create(&dma_event_) != 0) {
        fprintf(stderr, "[kv-pager] Failed to create DMA sync event\n");
        deinit();
        return false;
    }

    // Allocate descriptor tables & free stacks
    const size_t total_descs = static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_KV_PAGES;
    descs_ = static_cast<KvPageDesc*>(std::calloc(total_descs, sizeof(KvPageDesc)));
    free_vram_ = static_cast<int32_t*>(std::calloc(vram_pages_, sizeof(int32_t)));
    vram_owner_ = static_cast<FrameOwner*>(std::calloc(vram_pages_, sizeof(FrameOwner)));
    if (!descs_ || !free_vram_ || !vram_owner_) {
        deinit();
        return false;
    }

    if (ram_pages_ > 0) {
        ram_slab_cap_ = (ram_pages_ + kSlabFrames - 1u) / kSlabFrames;
        ram_slabs_ = static_cast<RamSlab*>(std::calloc(ram_slab_cap_, sizeof(RamSlab)));
        free_ram_ = static_cast<int32_t*>(std::calloc(ram_pages_, sizeof(int32_t)));
        ram_owner_ = static_cast<FrameOwner*>(std::calloc(ram_pages_, sizeof(FrameOwner)));
        ram_dma_gen_ = static_cast<uint64_t*>(std::calloc(ram_pages_, sizeof(uint64_t)));
        if (!ram_slabs_ || !free_ram_ || !ram_owner_ || !ram_dma_gen_) {
            deinit();
            return false;
        }
    }

    if (nvme_pages_ > 0) {
        free_nvme_ = static_cast<int32_t*>(std::calloc(nvme_pages_, sizeof(int32_t)));
        if (!free_nvme_) {
            deinit();
            return false;
        }
    }

    active_ = true;
    reset_all();

    printf("[kv-pager] Enabled 3-tier KV paging: page=%.2f MiB | Tier1(VRAM)=%u pages (%.1f MiB) | "
           "Tier2(RAM)=%u pages (%.1f MiB, lazy) | Tier3(NVMe)=%u pages (%.1f MiB%s) | quantum=%u\n",
           static_cast<double>(frame_bytes_) / (1024.0 * 1024.0),
           vram_pages_, static_cast<double>(vram_pages_) * frame_bytes_ / (1024.0 * 1024.0),
           ram_pages_, static_cast<double>(ram_pages_) * frame_bytes_ / (1024.0 * 1024.0),
           nvme_pages_, static_cast<double>(nvme_pages_) * frame_bytes_ / (1024.0 * 1024.0),
           nvme_pages_ > 0 ? (nvme_direct_ ? ", O_DIRECT" : ", buffered") : "",
           cfg_.quantum_steps);
    return true;
}

void KvPager::deinit() {
    if ((dma_stream_ || dma_pending_) && ops_.stream_sync) {
        void* s = dma_stream_ ? dma_stream_ : last_dma_stream_;
        (void)ops_.stream_sync(s);
    }
    dma_pending_ = false;
    last_dma_stream_ = nullptr;
    if (ram_slabs_) {
        for (uint32_t i = 0; i < ram_slab_cap_; ++i) {
            if (ram_slabs_[i].ptr) {
                if (ram_slabs_[i].registered && ops_.host_unregister) {
                    (void)ops_.host_unregister(ram_slabs_[i].ptr);
                }
                std::free(ram_slabs_[i].ptr);
            }
        }
        std::free(ram_slabs_);
        ram_slabs_ = nullptr;
    }
    if (nvme_fd_ >= 0) {
        (void)::close(nvme_fd_);
        nvme_fd_ = -1;
    }
    if (!nvme_path_.empty()) {
        (void)::unlink(nvme_path_.c_str());
        nvme_path_.clear();
    }
    if (dma_event_ && ops_.event_destroy) {
        (void)ops_.event_destroy(dma_event_);
        dma_event_ = nullptr;
    }
    if (dma_stream_ && ops_.stream_destroy) {
        (void)ops_.stream_destroy(dma_stream_);
        dma_stream_ = nullptr;
    }
    std::free(descs_);       descs_ = nullptr;
    std::free(free_vram_);   free_vram_ = nullptr;
    std::free(vram_owner_);  vram_owner_ = nullptr;
    std::free(free_ram_);    free_ram_ = nullptr;
    std::free(ram_owner_);   ram_owner_ = nullptr;
    std::free(ram_dma_gen_); ram_dma_gen_ = nullptr;
    std::free(free_nvme_);   free_nvme_ = nullptr;

    active_ = false;
    vram_pages_ = 0;
    ram_pages_ = 0;
    nvme_pages_ = 0;
    ram_slab_cap_ = 0;
    ram_allocated_frames_ = 0;
    ram_bytes_allocated_ = 0;
    free_vram_cnt_ = 0;
    free_ram_cnt_ = 0;
    free_nvme_cnt_ = 0;
    pinned_mask_ = 0;
    pinned_ram_frame_ = -1;
    nvme_direct_ = false;
    num_slices_ = 0;
    frame_bytes_ = 0;
    dma_gen_ = 1;
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
        slot_pages_count_[s] = 0;
        slot_vram_pages_[s] = 0;
        slot_lru_tick_[s] = 0;
    }
    evict_v2r_ = 0;
    evict_r2n_ = 0;
    promo_r2v_ = 0;
    promo_n2r_ = 0;
    clean_drops_ = 0;
    publish_stats();
}

KvPager::KvPager(KvPager&& other) noexcept {
    *this = std::move(other);
}

KvPager& KvPager::operator=(KvPager&& other) noexcept {
    if (this == &other) return *this;
    deinit();

    active_ = other.active_;
    cfg_ = std::move(other.cfg_);
    ops_ = other.ops_;
    max_slots_ = other.max_slots_;
    vram_pages_ = other.vram_pages_;
    ram_pages_ = other.ram_pages_;
    nvme_pages_ = other.nvme_pages_;
    std::memcpy(slices_, other.slices_, sizeof(slices_));
    num_slices_ = other.num_slices_;
    frame_bytes_ = other.frame_bytes_;
    dma_stream_ = other.dma_stream_;
    dma_event_ = other.dma_event_;
    last_dma_stream_ = other.last_dma_stream_;
    dma_pending_ = other.dma_pending_;
    dma_gen_ = other.dma_gen_;
    descs_ = other.descs_;
    std::memcpy(slot_pages_count_, other.slot_pages_count_, sizeof(slot_pages_count_));
    std::memcpy(slot_vram_pages_, other.slot_vram_pages_, sizeof(slot_vram_pages_));
    std::memcpy(slot_lru_tick_, other.slot_lru_tick_, sizeof(slot_lru_tick_));
    free_vram_ = other.free_vram_;
    free_vram_cnt_ = other.free_vram_cnt_;
    vram_owner_ = other.vram_owner_;
    ram_slabs_ = other.ram_slabs_;
    ram_slab_cap_ = other.ram_slab_cap_;
    ram_allocated_frames_ = other.ram_allocated_frames_;
    ram_bytes_allocated_ = other.ram_bytes_allocated_;
    free_ram_ = other.free_ram_;
    free_ram_cnt_ = other.free_ram_cnt_;
    ram_owner_ = other.ram_owner_;
    ram_dma_gen_ = other.ram_dma_gen_;
    nvme_fd_ = other.nvme_fd_;
    nvme_direct_ = other.nvme_direct_;
    nvme_path_ = std::move(other.nvme_path_);
    free_nvme_ = other.free_nvme_;
    free_nvme_cnt_ = other.free_nvme_cnt_;
    pinned_mask_ = other.pinned_mask_;
    pinned_ram_frame_ = other.pinned_ram_frame_;
    lru_clock_ = other.lru_clock_;
    quantum_head_ = other.quantum_head_;
    quantum_tick_ = other.quantum_tick_;
    evict_v2r_ = other.evict_v2r_;
    evict_r2n_ = other.evict_r2n_;
    promo_r2v_ = other.promo_r2v_;
    promo_n2r_ = other.promo_n2r_;
    clean_drops_ = other.clean_drops_;

    other.active_ = false;
    other.max_slots_ = 0;
    other.vram_pages_ = 0;
    other.ram_pages_ = 0;
    other.nvme_pages_ = 0;
    other.dma_stream_ = nullptr;
    other.dma_event_ = nullptr;
    other.last_dma_stream_ = nullptr;
    other.dma_pending_ = false;
    other.dma_gen_ = 1;
    other.descs_ = nullptr;
    other.free_vram_ = nullptr;
    other.vram_owner_ = nullptr;
    other.ram_slabs_ = nullptr;
    other.free_ram_ = nullptr;
    other.ram_owner_ = nullptr;
    other.ram_dma_gen_ = nullptr;
    other.nvme_fd_ = -1;
    other.nvme_path_.clear();
    other.free_nvme_ = nullptr;
    other.ram_slab_cap_ = 0;
    other.ram_allocated_frames_ = 0;
    other.ram_bytes_allocated_ = 0;
    other.free_vram_cnt_ = 0;
    other.free_ram_cnt_ = 0;
    other.free_nvme_cnt_ = 0;
    other.pinned_mask_ = 0;
    other.pinned_ram_frame_ = -1;
    other.evict_v2r_ = 0;
    other.evict_r2n_ = 0;
    other.promo_r2v_ = 0;
    other.promo_n2r_ = 0;
    other.clean_drops_ = 0;
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
        other.slot_pages_count_[s] = 0;
        other.slot_vram_pages_[s] = 0;
        other.slot_lru_tick_[s] = 0;
    }
    publish_stats();
    other.publish_stats();
    return *this;
}

void KvPager::reset_all() {
    if (!active_) return;
    if (dma_pending_) {
        if (ops_.stream_sync) {
            void* s = dma_stream_ ? dma_stream_ : last_dma_stream_;
            (void)ops_.stream_sync(s);
        }
        dma_pending_ = false;
        last_dma_stream_ = nullptr;
    }
    const size_t total_descs = static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_KV_PAGES;
    for (size_t i = 0; i < total_descs; ++i) {
        descs_[i] = KvPageDesc{};
    }
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) {
        slot_pages_count_[s] = 0;
        slot_vram_pages_[s] = 0;
        slot_lru_tick_[s] = 0;
    }
    dma_gen_ = 1;
    if (ram_dma_gen_ && ram_pages_ > 0) {
        std::memset(ram_dma_gen_, 0, static_cast<size_t>(ram_pages_) * sizeof(uint64_t));
    }

    free_vram_cnt_ = vram_pages_;
    for (uint32_t i = 0; i < vram_pages_; ++i) {
        free_vram_[i] = static_cast<int32_t>(vram_pages_ - 1u - i);
        vram_owner_[i] = {-1, -1};
    }

    // Keep already-allocated RAM slabs in the free stack; unallocated frames remain lazy.
    free_ram_cnt_ = ram_allocated_frames_;
    for (uint32_t i = 0; i < ram_allocated_frames_; ++i) {
        free_ram_[i] = static_cast<int32_t>(ram_allocated_frames_ - 1u - i);
    }
    for (uint32_t i = 0; i < ram_pages_; ++i) {
        ram_owner_[i] = {-1, -1};
    }

    free_nvme_cnt_ = nvme_pages_;
    for (uint32_t i = 0; i < nvme_pages_; ++i) {
        free_nvme_[i] = static_cast<int32_t>(nvme_pages_ - 1u - i);
    }

    pinned_mask_ = 0;
    pinned_ram_frame_ = -1;
    lru_clock_ = 1;
    quantum_head_ = 0;
    quantum_tick_ = 0;
    publish_stats();
}

uint8_t* KvPager::ram_frame_ptr(int32_t ram_frame) const {
    if (ram_frame < 0 || static_cast<uint32_t>(ram_frame) >= ram_allocated_frames_) return nullptr;
    const uint32_t slab_idx = static_cast<uint32_t>(ram_frame) / kSlabFrames;
    const uint32_t off_in_slab = static_cast<uint32_t>(ram_frame) % kSlabFrames;
    return ram_slabs_[slab_idx].ptr + static_cast<size_t>(off_in_slab) * frame_bytes_;
}

bool KvPager::alloc_ram_slab() {
    if (ram_allocated_frames_ >= ram_pages_) return false;
    const uint32_t slab_idx = ram_allocated_frames_ / kSlabFrames;
    if (slab_idx >= ram_slab_cap_) return false;
    const uint32_t nf = std::min<uint32_t>(kSlabFrames, ram_pages_ - ram_allocated_frames_);
    const size_t bytes = static_cast<size_t>(nf) * frame_bytes_;
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, kPageAlign, bytes) != 0 || !ptr) return false;

    bool reg = false;
    if (ops_.host_register && ops_.host_register(ptr, bytes) == 0) {
        reg = true;
    }
    ram_slabs_[slab_idx] = {static_cast<uint8_t*>(ptr), bytes, nf, reg};
    const uint32_t base = ram_allocated_frames_;
    ram_allocated_frames_ += nf;
    ram_bytes_allocated_ += bytes;
    for (uint32_t i = 0; i < nf; ++i) {
        free_ram_[free_ram_cnt_++] = static_cast<int32_t>(base + nf - 1u - i);
    }
    return true;
}

int32_t KvPager::alloc_ram_frame(void* compute_stream) {
    if (free_ram_cnt_ > 0) return free_ram_[--free_ram_cnt_];
    if (alloc_ram_slab() && free_ram_cnt_ > 0) return free_ram_[--free_ram_cnt_];
    if (evict_one_ram_to_nvme(compute_stream) && free_ram_cnt_ > 0) return free_ram_[--free_ram_cnt_];
    return -1;
}

bool KvPager::sync_dma_if_pending(void* compute_stream) {
    if (!dma_pending_) return true;
    if (ops_.stream_sync) {
        void* xfer_stream = dma_stream_ ? dma_stream_ : (last_dma_stream_ ? last_dma_stream_ : compute_stream);
        if (ops_.stream_sync(xfer_stream) != 0) return false;
    }
    dma_pending_ = false;
    last_dma_stream_ = nullptr;
    ++dma_gen_;
    return true;
}

bool KvPager::sync_dma_for_ram_frame(int32_t ram_frame, void* compute_stream) {
    if (!dma_pending_) return true;
    if (ram_frame >= 0 && static_cast<uint32_t>(ram_frame) < ram_pages_ &&
        ram_dma_gen_ && ram_dma_gen_[ram_frame] < dma_gen_) {
        return true;
    }
    return sync_dma_if_pending(compute_stream);
}

bool KvPager::disable_nvme_direct() {
    if (nvme_fd_ < 0 || !nvme_direct_) return false;
#ifdef O_DIRECT
    const int flags = ::fcntl(nvme_fd_, F_GETFL, 0);
    if (flags < 0) return false;
    if (::fcntl(nvme_fd_, F_SETFL, flags & ~O_DIRECT) != 0) return false;
    nvme_direct_ = false;
    return true;
#else
    nvme_direct_ = false;
    return false;
#endif
}

void KvPager::publish_stats() {
    KvPagerStats st{};
    st.vram_pages = vram_pages_;
    st.ram_pages = ram_pages_;
    st.nvme_pages = nvme_pages_;
    st.vram_free = free_vram_cnt_;
    if (ram_pages_ > 0) {
        st.ram_free = static_cast<uint64_t>(free_ram_cnt_) +
                      static_cast<uint64_t>(ram_pages_ - ram_allocated_frames_);
    }
    st.nvme_free = free_nvme_cnt_;
    if (active_) {
        uint64_t total_allocated = 0;
        for (uint32_t s = 0; s < max_slots_; ++s) total_allocated += slot_pages_count_[s];
        const uint64_t usable_ram = (ram_pages_ > 1u) ? static_cast<uint64_t>(ram_pages_ - 1u) : 0u;
        const uint64_t usable_nvme = (nvme_pages_ > 1u) ? static_cast<uint64_t>(nvme_pages_ - 1u) : 0u;
        const uint64_t usable_cap = static_cast<uint64_t>(vram_pages_) + usable_ram + usable_nvme;
        st.logical_free = (usable_cap > total_allocated) ? (usable_cap - total_allocated) : 0u;
    }
    st.evict_v2r = evict_v2r_;
    st.evict_r2n = evict_r2n_;
    st.promo_r2v = promo_r2v_;
    st.promo_n2r = promo_n2r_;
    st.clean_drops = clean_drops_;
    st.ram_bytes_allocated = ram_bytes_allocated_;
    std::lock_guard<std::mutex> lk(stats_mu_);
    stats_ = st;
}

void KvPager::free_vram_frame(int32_t f) {
    if (f < 0 || static_cast<uint32_t>(f) >= vram_pages_) return;
    vram_owner_[f] = {-1, -1};
    free_vram_[free_vram_cnt_++] = f;
}

void KvPager::free_ram_frame(int32_t f) {
    if (f < 0 || static_cast<uint32_t>(f) >= ram_pages_) return;
    ram_owner_[f] = {-1, -1};
    free_ram_[free_ram_cnt_++] = f;
}

void KvPager::free_nvme_slot(int32_t s) {
    if (s < 0 || static_cast<uint32_t>(s) >= nvme_pages_) return;
    free_nvme_[free_nvme_cnt_++] = s;
}

bool KvPager::nvme_write_frame(int32_t nvme_slot, const uint8_t* buf) {
    if (nvme_fd_ < 0 || nvme_slot < 0 || static_cast<uint32_t>(nvme_slot) >= nvme_pages_) return false;
    const uint64_t off = static_cast<uint64_t>(nvme_slot) * static_cast<uint64_t>(frame_bytes_);
    int io_err = 0;
    if (!pwrite_all_eintr(nvme_fd_, buf, frame_bytes_, off, &io_err)) {
        if (nvme_direct_ && io_err == EINVAL && disable_nvme_direct()) {
            io_err = 0;
            if (!pwrite_all_eintr(nvme_fd_, buf, frame_bytes_, off, &io_err)) return false;
        } else {
            return false;
        }
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!nvme_direct_) {
        (void)::posix_fadvise(nvme_fd_, static_cast<off_t>(off), static_cast<off_t>(frame_bytes_), POSIX_FADV_DONTNEED);
    }
#endif
    return true;
}

bool KvPager::nvme_read_frame(int32_t nvme_slot, uint8_t* buf) {
    if (nvme_fd_ < 0 || nvme_slot < 0 || static_cast<uint32_t>(nvme_slot) >= nvme_pages_) return false;
    const uint64_t off = static_cast<uint64_t>(nvme_slot) * static_cast<uint64_t>(frame_bytes_);
    int io_err = 0;
    if (!pread_all_eintr(nvme_fd_, buf, frame_bytes_, off, &io_err)) {
        if (nvme_direct_ && io_err == EINVAL && disable_nvme_direct()) {
            io_err = 0;
            if (!pread_all_eintr(nvme_fd_, buf, frame_bytes_, off, &io_err)) return false;
        } else {
            return false;
        }
    }
#if defined(POSIX_FADV_DONTNEED)
    if (!nvme_direct_) {
        (void)::posix_fadvise(nvme_fd_, static_cast<off_t>(off), static_cast<off_t>(frame_bytes_), POSIX_FADV_DONTNEED);
    }
#endif
    return true;
}

bool KvPager::dma_page_v2r(int32_t vram_frame, int32_t ram_frame, void* compute_stream, bool* dma_used) {
    uint8_t* host_base = ram_frame_ptr(ram_frame);
    if (!host_base) return false;
    void* xfer_stream = dma_stream_ ? dma_stream_ : compute_stream;
    if (dma_stream_ && dma_event_ && ops_.event_record && ops_.stream_wait_event && !(*dma_used)) {
        if (ops_.event_record(dma_event_, compute_stream) != 0) return false;
        if (ops_.stream_wait_event(dma_stream_, dma_event_) != 0) return false;
    }
    *dma_used = true;
    dma_pending_ = true;
    last_dma_stream_ = xfer_stream;
    if (ram_dma_gen_ && ram_frame >= 0 && static_cast<uint32_t>(ram_frame) < ram_pages_) {
        ram_dma_gen_[ram_frame] = dma_gen_;
    }
    for (uint32_t i = 0; i < num_slices_; ++i) {
        const auto& sl = slices_[i];
        const uint8_t* dev_src = static_cast<const uint8_t*>(sl.dev_base) +
                                 static_cast<size_t>(vram_frame) * sl.page_bytes;
        if (ops_.memcpy_async(host_base + sl.host_off, dev_src, sl.page_bytes,
                              KvPagerOps::kMemcpyD2H, xfer_stream) != 0) {
            return false;
        }
    }
    return true;
}

bool KvPager::dma_page_r2v(int32_t ram_frame, int32_t vram_frame, void* compute_stream, bool* dma_used) {
    const uint8_t* host_base = ram_frame_ptr(ram_frame);
    if (!host_base) return false;
    void* xfer_stream = dma_stream_ ? dma_stream_ : compute_stream;
    if (dma_stream_ && dma_event_ && ops_.event_record && ops_.stream_wait_event && !(*dma_used)) {
        if (ops_.event_record(dma_event_, compute_stream) != 0) return false;
        if (ops_.stream_wait_event(dma_stream_, dma_event_) != 0) return false;
    }
    *dma_used = true;
    dma_pending_ = true;
    last_dma_stream_ = xfer_stream;
    if (ram_dma_gen_ && ram_frame >= 0 && static_cast<uint32_t>(ram_frame) < ram_pages_) {
        ram_dma_gen_[ram_frame] = dma_gen_;
    }
    for (uint32_t i = 0; i < num_slices_; ++i) {
        const auto& sl = slices_[i];
        uint8_t* dev_dst = static_cast<uint8_t*>(sl.dev_base) +
                           static_cast<size_t>(vram_frame) * sl.page_bytes;
        if (ops_.memcpy_async(dev_dst, host_base + sl.host_off, sl.page_bytes,
                              KvPagerOps::kMemcpyH2D, xfer_stream) != 0) {
            return false;
        }
    }
    return true;
}

bool KvPager::reclaim_shadow_nvme_slot() {
    if (nvme_pages_ == 0) return false;
    int best_s = -1;
    uint32_t best_p = 0;
    bool best_stale = false;
    uint64_t best_tick = UINT64_MAX;
    for (uint32_t s = 0; s < max_slots_; ++s) {
        const uint32_t n = slot_pages_count_[s];
        for (uint32_t p = 0; p < n; ++p) {
            const KvPageDesc& d = desc(static_cast<int>(s), p);
            if (d.nvme_slot < 0 || d.state == KvPageState::Nvme) continue;
            const bool stale = (d.vram_dirty != 0 || d.ram_dirty != 0);
            const uint64_t tick = effective_lru_tick(static_cast<int>(s), d);
            if (best_s < 0 ||
                (stale && !best_stale) ||
                (stale == best_stale && tick < best_tick)) {
                best_s = static_cast<int>(s);
                best_p = p;
                best_stale = stale;
                best_tick = tick;
            }
        }
    }
    if (best_s < 0) return false;

    KvPageDesc& d = desc(best_s, best_p);
    const int32_t nslot = d.nvme_slot;
    d.nvme_slot = -1;
    if (d.state == KvPageState::Vram) {
        if (d.ram_frame < 0) d.vram_dirty = 1;
        else d.ram_dirty = 1;
    } else if (d.state == KvPageState::Ram) {
        d.ram_dirty = 1;
    }
    free_nvme_slot(nslot);
    ++clean_drops_;
    return true;
}

bool KvPager::evict_one_ram_to_nvme(void* compute_stream) {
    // Pick LRU RAM frame that can be freed:
    //  - A shadow copy of a live VRAM page needs 0 NVMe slots (works even when nvme_pages_ == 0 or free_nvme_cnt_ == 0).
    //  - A RAM-only page that already owns an nvme_slot needs 0 new NVMe slots.
    //  - A RAM-only page without an nvme_slot requires nvme_pages_ > 0 && free_nvme_cnt_ > 0.
    auto find_victim = [&]() -> int32_t {
        int32_t best_rf = -1;
        uint64_t best_tick = UINT64_MAX;
        for (uint32_t rf = 0; rf < ram_allocated_frames_; ++rf) {
            if (static_cast<int32_t>(rf) == pinned_ram_frame_) continue;
            const FrameOwner ow = ram_owner_[rf];
            if (ow.slot < 0) continue;
            const KvPageDesc& d = desc(ow.slot, static_cast<uint32_t>(ow.page));
            if (d.state != KvPageState::Vram && d.nvme_slot < 0 && (nvme_pages_ == 0 || free_nvme_cnt_ == 0)) continue;
            const uint64_t tick = effective_lru_tick(ow.slot, d);
            if (tick < best_tick) {
                best_tick = tick;
                best_rf = static_cast<int32_t>(rf);
            }
        }
        return best_rf;
    };

    int32_t victim_rf = find_victim();
    if (victim_rf < 0 && nvme_pages_ > 0 && free_nvme_cnt_ == 0 && reclaim_shadow_nvme_slot()) {
        victim_rf = find_victim();
    }
    if (victim_rf < 0) return false;

    const FrameOwner ow = ram_owner_[victim_rf];
    KvPageDesc& d = desc(ow.slot, static_cast<uint32_t>(ow.page));

    if (d.state == KvPageState::Vram) {
        // RAM frame was only a shadow copy of a live VRAM page: drop the shadow copy!
        d.ram_frame = -1;
        if (d.nvme_slot < 0 || d.ram_dirty) {
            d.vram_dirty = 1; // no clean NVMe backup exists, so VRAM is now sole up-to-date copy
        }
        free_ram_frame(victim_rf);
        ++clean_drops_;
        return true;
    }

    if (d.ram_dirty || d.nvme_slot < 0) {
        // Ensure any in-flight async DMA on this RAM frame has completed before CPU pwrite reads it.
        if (!sync_dma_for_ram_frame(victim_rf, compute_stream)) return false;

        int32_t nslot = d.nvme_slot;
        const bool alloc_new = (nslot < 0);
        if (alloc_new) nslot = free_nvme_[--free_nvme_cnt_];
        if (!nvme_write_frame(nslot, ram_frame_ptr(victim_rf))) {
            if (alloc_new) free_nvme_slot(nslot);
            return false;
        }
        d.nvme_slot = nslot;
        d.ram_dirty = 0;
        ++evict_r2n_;
    } else {
        ++clean_drops_;
    }

    d.ram_frame = -1;
    d.state = KvPageState::Nvme;
    free_ram_frame(victim_rf);
    return true;
}

bool KvPager::evict_one_vram_to_ram(void* compute_stream, bool* dma_used) {
    // Pick LRU unpinned VRAM frame (preferring clean frames with existing RAM/NVMe backup!).
    int32_t victim_vf = -1;
    uint64_t best_tick = UINT64_MAX;
    bool best_is_clean = false;
    for (uint32_t vf = 0; vf < vram_pages_; ++vf) {
        const FrameOwner ow = vram_owner_[vf];
        if (ow.slot < 0) continue;
        if (pinned_mask_ & (1u << ow.slot)) continue;
        const KvPageDesc& d = desc(ow.slot, static_cast<uint32_t>(ow.page));
        const bool clean = (!d.vram_dirty && (d.ram_frame >= 0 || d.nvme_slot >= 0));
        const uint64_t tick = effective_lru_tick(ow.slot, d);
        if (victim_vf < 0 ||
            (clean && !best_is_clean) ||
            (clean == best_is_clean && tick < best_tick)) {
            victim_vf = static_cast<int32_t>(vf);
            best_tick = tick;
            best_is_clean = clean;
        }
    }
    if (victim_vf < 0) return false;

    const FrameOwner ow = vram_owner_[victim_vf];
    KvPageDesc& d = desc(ow.slot, static_cast<uint32_t>(ow.page));

    if (!d.vram_dirty && (d.ram_frame >= 0 || d.nvme_slot >= 0)) {
        // Clean-drop: O(1), zero D2H traffic!
        d.lru_tick = effective_lru_tick(ow.slot, d);
        d.vram_frame = -1;
        d.state = (d.ram_frame >= 0) ? KvPageState::Ram : KvPageState::Nvme;
        --slot_vram_pages_[ow.slot];
        free_vram_frame(victim_vf);
        ++clean_drops_;
        return true;
    }

    int32_t rf = d.ram_frame;
    const bool new_rf = (rf < 0);
    if (new_rf) {
        rf = alloc_ram_frame(compute_stream);
        if (rf < 0) return false;
    }

    if (!dma_page_v2r(victim_vf, rf, compute_stream, dma_used)) {
        if (new_rf) free_ram_frame(rf);
        return false;
    }

    d.lru_tick = effective_lru_tick(ow.slot, d);
    d.vram_frame = -1;
    d.ram_frame = rf;
    d.vram_dirty = 0;
    d.ram_dirty = 1;
    d.state = KvPageState::Ram;
    --slot_vram_pages_[ow.slot];
    ram_owner_[rf] = ow;
    free_vram_frame(victim_vf);
    ++evict_v2r_;
    return true;
}

int32_t KvPager::alloc_vram_frame(void* compute_stream, bool* dma_used) {
    if (free_vram_cnt_ > 0) return free_vram_[--free_vram_cnt_];
    if (evict_one_vram_to_ram(compute_stream, dma_used) && free_vram_cnt_ > 0) {
        return free_vram_[--free_vram_cnt_];
    }
    return -1;
}

uint32_t KvPager::slot_num_pages(int slot) const {
    if (slot < 0 || slot >= MAX_BATCH_SLOTS) return 0;
    return slot_pages_count_[slot];
}

bool KvPager::can_fit_across_tiers(int slot, uint32_t needed_tokens) const {
    if (!active_ || slot < 0 || static_cast<uint32_t>(slot) >= max_slots_) return false;
    const uint64_t need_n_u64 = tokens_to_pages(needed_tokens);
    if (need_n_u64 > static_cast<uint64_t>(vram_pages_)) return false; // one sequence's working set must fit in VRAM
    const uint32_t need_n = static_cast<uint32_t>(need_n_u64);
    const uint32_t cur_n = slot_pages_count_[slot];
    if (need_n <= cur_n) return true;
    const uint64_t delta = static_cast<uint64_t>(need_n - cur_n);
    uint64_t total_allocated_pages = 0;
    for (uint32_t s = 0; s < max_slots_; ++s) total_allocated_pages += slot_pages_count_[s];
    // Reserve 1 RAM staging frame (and 1 NVMe staging slot when Tier 3 is active)
    // so promoting a pinned RAM frame can always evict a dirty VRAM victim.
    const uint64_t usable_cap = static_cast<uint64_t>(vram_pages_) +
                                static_cast<uint64_t>(ram_pages_ - 1u) +
                                (nvme_pages_ > 0 ? static_cast<uint64_t>(nvme_pages_ - 1u) : 0ULL);
    return total_allocated_pages + delta <= usable_cap;
}

bool KvPager::ensure_slot_kv(int slot,
                             uint32_t needed_tokens,
                             void* compute_stream,
                             int32_t* slot_pages_out,
                             uint32_t* slot_num_pages_out,
                             bool* out_pt_dirty,
                             bool* out_promoted) {
    if (out_pt_dirty) *out_pt_dirty = false;
    if (out_promoted) *out_promoted = false;
    if (!active_ || slot < 0 || static_cast<uint32_t>(slot) >= max_slots_) return false;

    const uint64_t need_n_u64 = tokens_to_pages(needed_tokens);
    if (need_n_u64 > static_cast<uint64_t>(vram_pages_)) return false;
    const uint32_t need_n = static_cast<uint32_t>(need_n_u64);

    // O(1) steady-state decode fast path: all pages of this slot are already resident in VRAM.
    if (need_n <= slot_pages_count_[slot] && slot_vram_pages_[slot] == slot_pages_count_[slot]) {
        slot_lru_tick_[slot] = ++lru_clock_;
        if (slot_num_pages_out) *slot_num_pages_out = slot_pages_count_[slot];
        return true;
    }

    // Temporarily ensure this slot is pinned while we bring its pages into VRAM.
    const uint32_t saved_pin = pinned_mask_;
    pinned_mask_ |= (1u << slot);

    bool ok = true;
    bool pt_dirty = false;
    bool promoted = false;
    bool dma_used = false;
    const uint64_t tick = ++lru_clock_;

    for (uint32_t p = 0; p < need_n; ++p) {
        KvPageDesc& d = desc(slot, p);
        d.lru_tick = tick;

        if (d.state == KvPageState::Vram) {
            if (slot_pages_out[p] != d.vram_frame) {
                slot_pages_out[p] = d.vram_frame;
                pt_dirty = true;
            }
            continue;
        }

        if (d.state == KvPageState::Unalloc) {
            const int32_t vf = alloc_vram_frame(compute_stream, &dma_used);
            if (vf < 0) {
                ok = false;
                break;
            }
            d.state = KvPageState::Vram;
            d.vram_frame = vf;
            d.vram_dirty = 1;
            ++slot_vram_pages_[slot];
            vram_owner_[vf] = {static_cast<int16_t>(slot), static_cast<int16_t>(p)};
            slot_pages_out[p] = vf;
            if (p + 1u > slot_pages_count_[slot]) {
                slot_pages_count_[slot] = p + 1u;
            }
            pt_dirty = true;
            continue;
        }

        // Page is in Tier 3 (NVMe): promote NVMe -> RAM first
        if (d.state == KvPageState::Nvme) {
            int32_t rf = d.ram_frame;
            const bool new_rf = (rf < 0);
            if (new_rf) {
                rf = alloc_ram_frame(compute_stream);
                if (rf < 0) {
                    ok = false;
                    break;
                }
            }
            // Ensure any in-flight async DMA on this RAM frame finishes before CPU pread overwrites it.
            if (!sync_dma_for_ram_frame(rf, compute_stream)) {
                if (new_rf) free_ram_frame(rf);
                ok = false;
                break;
            }
            if (!nvme_read_frame(d.nvme_slot, ram_frame_ptr(rf))) {
                if (new_rf) free_ram_frame(rf);
                ok = false;
                break;
            }
            d.ram_frame = rf;
            d.ram_dirty = 0;
            d.state = KvPageState::Ram;
            ram_owner_[rf] = {static_cast<int16_t>(slot), static_cast<int16_t>(p)};
            ++promo_n2r_;
        }

        // Page is in Tier 2 (RAM): promote RAM -> VRAM
        if (d.state == KvPageState::Ram) {
            pinned_ram_frame_ = d.ram_frame;
            const int32_t vf = alloc_vram_frame(compute_stream, &dma_used);
            pinned_ram_frame_ = -1;
            if (vf < 0) {
                ok = false;
                break;
            }
            if (!dma_page_r2v(d.ram_frame, vf, compute_stream, &dma_used)) {
                free_vram_frame(vf);
                ok = false;
                break;
            }
            d.vram_frame = vf;
            d.vram_dirty = 0; // clean vs RAM shadow copy until written!
            d.state = KvPageState::Vram;
            ++slot_vram_pages_[slot];
            vram_owner_[vf] = {static_cast<int16_t>(slot), static_cast<int16_t>(p)};
            slot_pages_out[p] = vf;
            pt_dirty = true;
            promoted = true;
            ++promo_r2v_;
        }
    }

    // Order compute_stream after dma_stream if any H2D/D2H ran on dma_stream (even on partial failure).
    if (dma_used && dma_stream_ && dma_event_ && ops_.event_record && ops_.stream_wait_event) {
        if (ops_.event_record(dma_event_, dma_stream_) != 0 ||
            ops_.stream_wait_event(compute_stream, dma_event_) != 0) {
            ok = false;
        }
    }

    pinned_mask_ = saved_pin;
    if (slot_num_pages_out) *slot_num_pages_out = slot_pages_count_[slot];
    if (out_pt_dirty) *out_pt_dirty = pt_dirty;
    if (out_promoted) *out_promoted = promoted;
    if (!ok || pt_dirty || dma_used || promoted) publish_stats();
    return ok;
}

void KvPager::mark_dirty_range(int slot, uint32_t start_page, uint32_t end_page) {
    if (!active_ || slot < 0 || static_cast<uint32_t>(slot) >= max_slots_) return;
    const uint32_t lim = std::min(end_page, slot_pages_count_[slot]);
    for (uint32_t p = start_page; p < lim; ++p) {
        KvPageDesc& d = desc(slot, p);
        if (d.state == KvPageState::Vram) {
            d.vram_dirty = 1;
            // Invalidate stale shadow copies in RAM/NVMe if any? Keep frame for fast reuse,
            // marking vram_dirty=1 ensures next eviction overwrites it.
        }
    }
}

void KvPager::release_slot(int slot) {
    if (!active_ || slot < 0 || static_cast<uint32_t>(slot) >= max_slots_) return;
    const uint32_t n = slot_pages_count_[slot];
    if (n > 0 && dma_pending_) {
        if (ops_.stream_sync) {
            void* s = dma_stream_ ? dma_stream_ : last_dma_stream_;
            (void)ops_.stream_sync(s);
        }
        dma_pending_ = false;
        last_dma_stream_ = nullptr;
        ++dma_gen_;
    }
    for (uint32_t p = 0; p < n; ++p) {
        KvPageDesc& d = desc(slot, p);
        if (d.vram_frame >= 0) free_vram_frame(d.vram_frame);
        if (d.ram_frame >= 0) free_ram_frame(d.ram_frame);
        if (d.nvme_slot >= 0) free_nvme_slot(d.nvme_slot);
        d = KvPageDesc{};
    }
    slot_pages_count_[slot] = 0;
    slot_vram_pages_[slot] = 0;
    slot_lru_tick_[slot] = 0;
    pinned_mask_ &= ~(1u << slot);
    publish_stats();
}

int KvPager::sched_filter_slots(const int* candidates,
                                int n_cand,
                                const uint32_t* slot_needed_pages,
                                int* out_selected,
                                bool advance_quantum) {
    if (n_cand <= 0 || !candidates || !out_selected) return 0;
    if (!active_) {
        for (int i = 0; i < n_cand; ++i) out_selected[i] = candidates[i];
        return n_cand;
    }

    // Fast path: if all valid candidates fit in VRAM together, run all of them!
    uint64_t total_need = 0;
    bool all_valid = true;
    for (int i = 0; i < n_cand; ++i) {
        const int s = candidates[i];
        if (s < 0 || s >= MAX_BATCH_SLOTS) {
            all_valid = false;
            continue;
        }
        total_need += slot_needed_pages[s];
    }
    if (all_valid && total_need <= vram_pages_) {
        for (int i = 0; i < n_cand; ++i) out_selected[i] = candidates[i];
        return n_cand;
    }

    // Oversubscribed: anchor quantum_head_ by slot_id (0..MAX_BATCH_SLOTS-1) so adding/finishing
    // another candidate does not shift the active quantum mid-window.
    const uint32_t head_slot = quantum_head_ % static_cast<uint32_t>(MAX_BATCH_SLOTS);
    int start = 0;
    uint32_t best_dist = static_cast<uint32_t>(MAX_BATCH_SLOTS) + 1u;
    for (int i = 0; i < n_cand; ++i) {
        const int s = candidates[i];
        if (s < 0 || s >= MAX_BATCH_SLOTS) continue;
        const uint32_t sid = static_cast<uint32_t>(s);
        const uint32_t dist = (sid + static_cast<uint32_t>(MAX_BATCH_SLOTS) - head_slot) %
                              static_cast<uint32_t>(MAX_BATCH_SLOTS);
        if (dist < best_dist) {
            best_dist = dist;
            start = i;
        }
    }
    if (advance_quantum) {
        const int s0 = candidates[start];
        if (s0 >= 0 && s0 < MAX_BATCH_SLOTS) {
            quantum_head_ = static_cast<uint32_t>(s0);
        }
        if (++quantum_tick_ >= cfg_.quantum_steps) {
            quantum_tick_ = 0;
            const int s_next = candidates[(start + 1) % n_cand];
            if (s_next >= 0 && s_next < MAX_BATCH_SLOTS) {
                quantum_head_ = static_cast<uint32_t>(s_next);
            }
        }
    }
    uint32_t used = 0;
    int n_sel = 0;
    for (int k = 0; k < n_cand; ++k) {
        const int s = candidates[(start + k) % n_cand];
        if (s < 0 || s >= MAX_BATCH_SLOTS) continue;
        const uint32_t need = slot_needed_pages[s];
        if (need > vram_pages_) continue;
        if (used + need <= vram_pages_) {
            out_selected[n_sel++] = s;
            used += need;
        }
    }
    return n_sel;
}

KvPagerStats KvPager::get_stats() const {
    std::lock_guard<std::mutex> lk(stats_mu_);
    return stats_;
}

} // namespace squid
