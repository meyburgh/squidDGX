#pragma once

// Zero-dependency raw-syscall Linux io_uring + O_DIRECT double-buffered async I/O
// with <= 4 MiB registered fixed buffers (safe under default RLIMIT_MEMLOCK),
// transparent fallback to pread/pwrite + POSIX_FADV_DONTNEED, streaming SHA-256,
// and atomic persistent ParkedSession manifest/data storage with fail-closed verification.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace squid {

constexpr size_t kDirectIoSectorSize = 4096ULL;
constexpr uint32_t kDirectIoFixedSlots = 4U;
constexpr size_t kDirectIoFixedChunkBytes = 1024ULL * 1024ULL; // 4 x 1 MiB = 4 MiB <= RLIMIT_MEMLOCK
constexpr size_t kDirectIoMaxAsyncReadBytes = kDirectIoFixedChunkBytes - kDirectIoSectorSize;
constexpr uint32_t kDirectIoQueueDepth = 32U;

struct Sha256State {
    uint32_t state[8]{};
    uint64_t bit_count = 0;
    uint8_t buf[64]{};
    size_t buf_len = 0;

    void init();
    void update(const void* data, size_t len);
    void finish(uint8_t out[32]);
};

void sha256_bytes(const void* data, size_t len, uint8_t out[32]);

// Hashing uses the CPU's SHA-256 instructions (x86 SHA-NI, ARMv8 SHA2) when it has them.
const char* sha256_implementation();         // "sha-ni", "armv8" or "scalar"
void sha256_force_scalar_for_test(bool on);

class DirectIoRing;

// Page-aligned O_DIRECT file wrapper with transparent fallback to buffered I/O + POSIX_FADV_DONTNEED.
class DirectIoFile {
public:
    DirectIoFile() = default;
    ~DirectIoFile() { close(); }

    DirectIoFile(const DirectIoFile&) = delete;
    DirectIoFile& operator=(const DirectIoFile&) = delete;
    DirectIoFile(DirectIoFile&& other) noexcept;
    DirectIoFile& operator=(DirectIoFile&& other) noexcept;

    bool open(const char* path, bool read_only, bool truncate, bool try_o_direct = true, unsigned mode = 0600);
    bool open_unlinked_temp(const char* dir = nullptr, bool try_o_direct = true);
    bool adopt_fd(int fd, bool read_only, bool is_o_direct);

    void close();
    bool sync_logical_size();
    bool fdatasync();
    void drop_cache() const;
    bool fallback_to_buffered();

    bool pread_exact(DirectIoRing& ring, void* dst, size_t len, uint64_t offset);
    bool pwrite_exact(DirectIoRing& ring, const void* src, size_t len, uint64_t offset);

    int fd() const { return fd_; }
    bool is_open() const { return fd_ >= 0; }
    bool is_o_direct() const { return o_direct_; }
    bool is_read_only() const { return read_only_; }
    uint64_t logical_size() const { return logical_size_; }
    void set_logical_size(uint64_t sz) { logical_size_ = sz; }

private:
    int fd_ = -1;
    bool o_direct_ = false;
    bool read_only_ = false;
    uint64_t logical_size_ = 0;
};

struct DirectIoAsyncRead {
    uint32_t slot = 0;
    uint64_t aligned_off = 0;
    uint32_t aligned_len = 0;
    uint32_t lead = 0;
    uint32_t len = 0;
    bool active = false;
    bool used_uring = false;
    bool was_o_direct = false;
    int32_t sync_res = 0;
};

// Reusable raw-syscall Linux io_uring instance with 4 x 1 MiB (4 MiB total) 4 KiB-aligned
// registered fixed buffers and transparent pread/pwrite fallback.
class DirectIoRing {
public:
    DirectIoRing() = default;
    ~DirectIoRing() { deinit(); }

    DirectIoRing(const DirectIoRing&) = delete;
    DirectIoRing& operator=(const DirectIoRing&) = delete;
    DirectIoRing(DirectIoRing&& other) noexcept;
    DirectIoRing& operator=(DirectIoRing&& other) noexcept;

    // Initializes fixed slabs and attempts io_uring_setup (unless allow_iouring == false).
    // Always returns true if 4 KiB-aligned slabs could be allocated; iouring_active()
    // reports whether io_uring is live or running in pread/pwrite fallback mode.
    bool init(bool allow_iouring = true);
    void deinit();

    bool is_initialized() const { return initialized_; }
    bool iouring_active() const { return iouring_active_; }
    bool fixed_bufs_active() const { return fixed_bufs_registered_; }

    uint8_t* fixed_slab(uint32_t slot) const {
        return (slot < kDirectIoFixedSlots) ? fixed_slab_[slot] : nullptr;
    }

    // Double-buffered async read API:
    // Submit up to kDirectIoFixedSlots concurrent reads (each len <= kDirectIoMaxAsyncReadBytes,
    // or <= kDirectIoFixedChunkBytes when offset is 4 KiB-aligned) and overlap with GPU H2D copies.
    bool begin_read(DirectIoFile& file, uint32_t slot, uint64_t offset, uint32_t len, DirectIoAsyncRead* out_op);
    bool finish_read(DirectIoFile& file, DirectIoAsyncRead& op, void* dst);

    // Synchronous-to-caller exact pread / pwrite using pipelined io_uring fixed buffers (or fallback).
    // When `out_sha` is non-null, pwrite_exact hashes every byte in [0, len) in sequential order
    // inline while each chunk is hot in CPU cache (single DRAM pass).
    bool pread_exact(DirectIoFile& file, void* dst, size_t len, uint64_t offset);
    bool pwrite_exact(DirectIoFile& file, const void* src, size_t len, uint64_t offset,
                      Sha256State* out_sha = nullptr);

    // Stats & test hooks for diagnostics and unit tests
    uint64_t total_reads() const { return total_reads_; }
    uint64_t total_writes() const { return total_writes_; }
    uint64_t fixed_ops() const { return fixed_ops_; }
    uint64_t enter_calls() const { return enter_calls_; }
    void set_test_short_write_cap(uint32_t cap_bytes) { test_short_write_cap_ = cap_bytes; }
    void force_fallback_for_test() { reset_ring_to_fallback(); }
    // The next `count` io_uring_enter calls fail with `err` without reaching the kernel.
    void set_test_enter_error(int err, uint32_t count) { test_enter_err_ = err; test_enter_err_count_ = count; }

private:
    void reset_ring_to_fallback();
    bool submit_sqe(uint8_t opcode, int fd, void* buf, uint32_t len, uint64_t offset,
                    uint64_t user_data, int fixed_slot);
    int enter_ring(uint32_t to_submit, uint32_t min_complete, unsigned flags);
    bool submit_queued(uint32_t wait_for = 0);  // optionally waits for completions in the same call
    bool wait_any(const bool busy[kDirectIoFixedSlots]);
    bool drain_inflight();
    int reap_cqes();
    bool wait_slot(uint32_t slot, int32_t* out_res);

    bool initialized_ = false;
    bool iouring_active_ = false;
    bool fixed_bufs_registered_ = false;

    int ring_fd_ = -1;
    uint32_t sq_entries_ = 0;
    uint32_t cq_entries_ = 0;
    void* sq_ring_ptr_ = nullptr;
    size_t sq_ring_sz_ = 0;
    void* cq_ring_ptr_ = nullptr;
    size_t cq_ring_sz_ = 0;
    void* sqes_ptr_ = nullptr;
    size_t sqes_sz_ = 0;

    uint32_t* sq_head_ = nullptr;
    uint32_t* sq_tail_ = nullptr;
    uint32_t* sq_ring_mask_ = nullptr;
    uint32_t* sq_array_ = nullptr;

    uint32_t* cq_head_ = nullptr;
    uint32_t* cq_tail_ = nullptr;
    uint32_t* cq_ring_mask_ = nullptr;
    void* cqes_ptr_ = nullptr;

    uint32_t inflight_ = 0;
    uint8_t* fixed_slab_[kDirectIoFixedSlots]{};
    bool slot_completed_[kDirectIoFixedSlots]{};
    int32_t slot_cqe_res_[kDirectIoFixedSlots]{};

    uint64_t total_reads_ = 0;
    uint64_t total_writes_ = 0;
    uint64_t fixed_ops_ = 0;
    uint64_t enter_calls_ = 0;
    uint32_t test_short_write_cap_ = 0;
    int test_enter_err_ = 0;
    uint32_t test_enter_err_count_ = 0;
};

// ============================================================================
// Persistent ParkedSession manifest & atomic save / fail-closed reload
// ============================================================================

constexpr uint32_t kSessionManifestVersion = 3U;
constexpr size_t kSessionCheckpointSlots = 4U;
constexpr size_t kSessionModelIdBytes = 256U;
constexpr size_t kSessionAdapterNameBytes = 136U;

struct SessionManifest {
    char magic[8];                                  // "SQDSESS1"
    uint32_t version = kSessionManifestVersion;
    uint8_t kv_format = 0;                          // KVFormat enum value
    uint8_t use_mtp = 0;
    uint8_t has_dspark = 0;
    uint8_t has_adapter = 0;                        // 1 if computed under a LoRA adapter
    uint32_t num_tokens = 0;
    uint32_t checkpoint_count = kSessionCheckpointSlots;
    uint64_t data_generation = 0;                   // monotonic generation tagging session_<slot>_<gen>.data
    uint64_t adapter_uid = 0;                       // informational process-local uid (not trusted across restarts)
    uint64_t global_kv_bytes = 0;
    uint64_t local_state_bytes = 0;
    uint64_t data_total_bytes = 0;
    uint64_t last_used = 0;
    uint32_t checkpoint_pos[kSessionCheckpointSlots]{};
    uint8_t checkpoint_valid[kSessionCheckpointSlots]{};
    uint8_t reserved1[4]{};
    char model_id[kSessionModelIdBytes]{};
    char adapter_name[kSessionAdapterNameBytes]{};
    uint8_t adapter_fingerprint[32]{};
    uint8_t data_sha256[32]{};
    uint8_t manifest_sha256[32]{};
};

struct SessionAdapterIdentity {
    std::string_view name;
    const uint8_t* fingerprint = nullptr;           // 32-byte SHA-256 weight/config fingerprint
    uint64_t live_uid = 0;                          // live process adapter_uid to bind on match
};

struct SessionExpectedMeta {
    uint8_t kv_format = 0;
    std::string_view model_id;
    bool has_dspark = false;
    uint64_t local_state_bytes = 0;
    uint32_t context_tokens_max = 0;
    uint32_t min_tokens = 1;
    bool check_adapter_uid = false;
    uint64_t expected_adapter_uid = 0;
    bool allow_nonzero_adapter = true;
    const SessionAdapterIdentity* loaded_adapters = nullptr;
    size_t loaded_adapter_count = 0;
};

// Computes manifest_sha256 over the manifest header (excluding manifest_sha256 itself) + tokens.
void compute_session_manifest_sha256(const SessionManifest& m, const int32_t* tokens, uint8_t out[32]);

// Atomically persists data + manifest for `slot` in `session_dir` (generation-tagged data file +
// fdatasync + atomic manifest rename commit point + dir fsync + unlink superseded data file).
// Computes streaming SHA-256 of the data payload and embeds it in the manifest.
bool save_session_atomic(
    DirectIoRing& ring,
    const char* session_dir,
    uint32_t slot,
    const SessionManifest& meta_in,
    const int32_t* tokens,
    const uint8_t* global_kv,
    const uint8_t* const* ckpt_ptrs,
    uint8_t out_data_sha256[32] = nullptr,
    std::string* out_data_path = nullptr);

// Loads and verifies manifest + data file integrity for `slot` in `session_dir`.
// Fails closed on any corruption, truncation, bad magic/version, kv_format/model_id/adapter_uid mismatch,
// or SHA-256 mismatch. On success, opens `out_data_file` read-only for subsequent streaming restores.
bool load_and_verify_session(
    DirectIoRing& ring,
    const char* session_dir,
    uint32_t slot,
    const SessionExpectedMeta& expected,
    uint64_t expected_global_kv_bytes,
    SessionManifest* out_manifest,
    std::vector<int32_t>* out_tokens,
    DirectIoFile* out_data_file,
    std::string* out_err = nullptr,
    uint64_t* out_matched_adapter_uid = nullptr);

// Removes persistent manifest and data files for `slot` in `session_dir`.
bool remove_session_files(const char* session_dir, uint32_t slot);

// Deletes temporary files (".session_<slot>_<gen>.{data,manifest}.tmp.<pid>") that a crash during a
// save left in `session_dir`, for any slot. Files of a running process are kept: writers hold a
// lock on theirs, and a file is also kept while another process with its pid exists. Saved sessions
// are never touched. Returns the number deleted. The first save or load of a directory in a
// process does this by itself.
uint32_t sweep_session_temp_files(const char* session_dir);

// Streaming SHA-256 verification of an open DirectIoFile.
bool verify_file_sha256(DirectIoRing& ring, DirectIoFile& file, uint64_t expected_bytes, const uint8_t expected_sha256[32]);

} // namespace squid
