#include "direct_io_uring.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__)
#include <linux/io_uring.h>
#endif

#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace squid {

namespace {

#define SQUID_IO_CHECK(cond) \
    do { if (!(cond)) { std::fprintf(stderr, "[direct_io] check failed: %s\n", #cond); std::abort(); } } while (0)

constexpr uint64_t align_down_sector(uint64_t v) {
    return v & ~(static_cast<uint64_t>(kDirectIoSectorSize) - 1ULL);
}

constexpr uint64_t align_up_sector(uint64_t v) {
    return (v + static_cast<uint64_t>(kDirectIoSectorSize) - 1ULL) &
           ~(static_cast<uint64_t>(kDirectIoSectorSize) - 1ULL);
}

bool is_odirect_unsupported_errno(int err) {
    return err == EINVAL || err == EOPNOTSUPP || err == EPERM;
}

#if defined(__linux__) && defined(__NR_io_uring_setup) && defined(__NR_io_uring_enter) && defined(__NR_io_uring_register)
#define SQUID_HAS_IO_URING 1

inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
    return static_cast<int>(::syscall(__NR_io_uring_setup, entries, p));
}

inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
    return static_cast<int>(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}

inline int sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
    return static_cast<int>(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}
#else
#define SQUID_HAS_IO_URING 0
#endif

bool pread_buffered_exact(int fd, uint8_t* dst, size_t len, uint64_t offset, bool drop_cache) {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    if (drop_cache && len > 0) {
        (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
    return true;
}

bool pwrite_buffered_exact(int fd, const uint8_t* src, size_t len, uint64_t offset, bool drop_cache) {
    size_t done = 0;
    while (done < len) {
        const ssize_t w = ::pwrite(fd, src + done, len - done, static_cast<off_t>(offset + done));
        if (w < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (w == 0) return false;
        done += static_cast<size_t>(w);
    }
    if (drop_cache && len > 0) {
        (void)::posix_fadvise(fd, static_cast<off_t>(offset), static_cast<off_t>(len), POSIX_FADV_DONTNEED);
    }
    return true;
}

bool fsync_fd(int fd) {
    int rc = 0;
    do {
        rc = ::fsync(fd);
    } while (rc != 0 && errno == EINTR);
    return rc == 0;
}

bool fsync_directory(const char* dir) {
    if (!dir || !*dir) return false;
    const int dfd = ::open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (dfd < 0) return false;
    const bool ok = fsync_fd(dfd);
    ::close(dfd);
    return ok;
}

bool ensure_directory(const char* dir) {
    if (!dir || !*dir) return false;
    struct stat st{};
    if (::stat(dir, &st) == 0) return S_ISDIR(st.st_mode);
    if (::mkdir(dir, 0755) == 0) return true;
    return errno == EEXIST;
}

// ============================================================================
// FIPS 180-4 SHA-256
// ============================================================================

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr32(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
}

void sha256_block_scalar(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8)  |
               (static_cast<uint32_t>(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + kSha256K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;

        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }

    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

void sha256_blocks_scalar(uint32_t state[8], const uint8_t* p, size_t n) {
    for (; n > 0; --n, p += 64) sha256_block_scalar(state, p);
}

#if defined(__x86_64__)
bool cpu_has_sha256() {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || !(b & (1u << 29))) return false;  // SHA
    return __get_cpuid(1, &a, &b, &c, &d) && (c & (1u << 19)) && (c & (1u << 9));     // SSE4.1, SSSE3
}

constexpr const char* kSha256HwName = "sha-ni";

__attribute__((target("sha,sse4.1,ssse3")))
void sha256_blocks_hw(uint32_t state[8], const uint8_t* p, size_t n) {
    const __m128i bswap = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    // The instructions want the state as ABEF / CDGH.
    __m128i t = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state)), 0xB1);
    __m128i s1 = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state + 4)), 0x1B);
    __m128i s0 = _mm_alignr_epi8(t, s1, 8);
    s1 = _mm_blend_epi16(s1, t, 0xF0);
    for (; n > 0; --n, p += 64) {
        const __m128i save0 = s0, save1 = s1;
        __m128i w[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16 * i)), bswap);
        }
        for (int i = 0; i < 16; ++i) {
            const __m128i k = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kSha256K + 4 * i));
            const __m128i wk = _mm_add_epi32(w[i & 3], k);
            s1 = _mm_sha256rnds2_epu32(s1, s0, wk);
            s0 = _mm_sha256rnds2_epu32(s0, s1, _mm_shuffle_epi32(wk, 0x0E));
            if (i < 12) {  // words for round group i + 4
                const __m128i x = _mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]),
                                                _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4));
                w[i & 3] = _mm_sha256msg2_epu32(x, w[(i + 3) & 3]);
            }
        }
        s0 = _mm_add_epi32(s0, save0);
        s1 = _mm_add_epi32(s1, save1);
    }
    t = _mm_shuffle_epi32(s0, 0x1B);
    s1 = _mm_shuffle_epi32(s1, 0xB1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state), _mm_blend_epi16(t, s1, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state + 4), _mm_alignr_epi8(s1, t, 8));
}
#elif defined(__aarch64__)
bool cpu_has_sha256() { return (::getauxval(AT_HWCAP) & HWCAP_SHA2) != 0; }

constexpr const char* kSha256HwName = "armv8";

#if defined(__clang__)
__attribute__((target("sha2")))
#else
__attribute__((target("+sha2")))
#endif
void sha256_blocks_hw(uint32_t state[8], const uint8_t* p, size_t n) {
    uint32x4_t abcd = vld1q_u32(state);
    uint32x4_t efgh = vld1q_u32(state + 4);
    for (; n > 0; --n, p += 64) {
        const uint32x4_t save0 = abcd, save1 = efgh;
        uint32x4_t w[4];
        for (int i = 0; i < 4; ++i) w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16 * i)));
        for (int i = 0; i < 16; ++i) {
            const uint32x4_t wk = vaddq_u32(w[i & 3], vld1q_u32(kSha256K + 4 * i));
            if (i < 12) {  // words for round group i + 4
                w[i & 3] = vsha256su1q_u32(vsha256su0q_u32(w[i & 3], w[(i + 1) & 3]), w[(i + 2) & 3], w[(i + 3) & 3]);
            }
            const uint32x4_t prev = abcd;
            abcd = vsha256hq_u32(abcd, efgh, wk);
            efgh = vsha256h2q_u32(efgh, prev, wk);
        }
        abcd = vaddq_u32(abcd, save0);
        efgh = vaddq_u32(efgh, save1);
    }
    vst1q_u32(state, abcd);
    vst1q_u32(state + 4, efgh);
}
#else
bool cpu_has_sha256() { return false; }
constexpr const char* kSha256HwName = "scalar";
void sha256_blocks_hw(uint32_t state[8], const uint8_t* p, size_t n) { sha256_blocks_scalar(state, p, n); }
#endif

std::atomic<bool> g_sha256_force_scalar{false};
bool sha256_use_hw() {
    static const bool has = cpu_has_sha256();
    return has && !g_sha256_force_scalar.load(std::memory_order_relaxed);
}

void sha256_blocks(uint32_t state[8], const uint8_t* p, size_t n) {
    if (sha256_use_hw()) sha256_blocks_hw(state, p, n);
    else sha256_blocks_scalar(state, p, n);
}

} // namespace

const char* sha256_implementation() { return sha256_use_hw() ? kSha256HwName : "scalar"; }
void sha256_force_scalar_for_test(bool on) { g_sha256_force_scalar.store(on, std::memory_order_relaxed); }

void Sha256State::init() {
    state[0] = 0x6a09e667u;
    state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u;
    state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu;
    state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu;
    state[7] = 0x5be0cd19u;
    bit_count = 0;
    buf_len = 0;
}

void Sha256State::update(const void* data, size_t len) {
    if (!data || len == 0) return;
    const auto* p = static_cast<const uint8_t*>(data);
    bit_count += static_cast<uint64_t>(len) * 8ULL;

    if (buf_len > 0) {
        const size_t take = std::min(len, sizeof(buf) - buf_len);
        std::memcpy(buf + buf_len, p, take);
        buf_len += take;
        p += take;
        len -= take;
        if (buf_len == sizeof(buf)) {
            sha256_blocks(state, buf, 1);
            buf_len = 0;
        }
    }
    if (const size_t blocks = len / sizeof(buf)) {
        sha256_blocks(state, p, blocks);
        p += blocks * sizeof(buf);
        len -= blocks * sizeof(buf);
    }
    if (len > 0) {
        std::memcpy(buf, p, len);
        buf_len = len;
    }
}

void Sha256State::finish(uint8_t out[32]) {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
        std::memset(buf + buf_len, 0, sizeof(buf) - buf_len);
        sha256_blocks(state, buf, 1);
        buf_len = 0;
    }
    std::memset(buf + buf_len, 0, 56 - buf_len);
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = static_cast<uint8_t>(bit_count >> (56 - i * 8));
    }
    sha256_blocks(state, buf, 1);
    for (int i = 0; i < 8; ++i) {
        out[i * 4 + 0] = static_cast<uint8_t>(state[i] >> 24);
        out[i * 4 + 1] = static_cast<uint8_t>(state[i] >> 16);
        out[i * 4 + 2] = static_cast<uint8_t>(state[i] >> 8);
        out[i * 4 + 3] = static_cast<uint8_t>(state[i]);
    }
    buf_len = 0;
}

void sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
    Sha256State s;
    s.init();
    s.update(data, len);
    s.finish(out);
}

// ============================================================================
// DirectIoFile
// ============================================================================

DirectIoFile::DirectIoFile(DirectIoFile&& other) noexcept
    : fd_(other.fd_), o_direct_(other.o_direct_), read_only_(other.read_only_), logical_size_(other.logical_size_) {
    other.fd_ = -1;
    other.o_direct_ = false;
    other.read_only_ = false;
    other.logical_size_ = 0;
}

DirectIoFile& DirectIoFile::operator=(DirectIoFile&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = other.fd_;
        o_direct_ = other.o_direct_;
        read_only_ = other.read_only_;
        logical_size_ = other.logical_size_;
        other.fd_ = -1;
        other.o_direct_ = false;
        other.read_only_ = false;
        other.logical_size_ = 0;
    }
    return *this;
}

bool DirectIoFile::open(const char* path, bool read_only, bool truncate, bool try_o_direct, unsigned mode) {
    close();
    if (!path || !*path) return false;
    read_only_ = read_only;
    int flags = (read_only ? O_RDONLY : (O_RDWR | O_CREAT)) | O_CLOEXEC;
    if (truncate && !read_only) flags |= O_TRUNC;

#ifdef O_DIRECT
    if (try_o_direct) {
        fd_ = ::open(path, flags | O_DIRECT, static_cast<mode_t>(mode));
        if (fd_ >= 0) {
            o_direct_ = true;
        } else if (is_odirect_unsupported_errno(errno)) {
            fd_ = ::open(path, flags, static_cast<mode_t>(mode));
            o_direct_ = false;
        }
    } else
#endif
    {
        (void)try_o_direct;
        fd_ = ::open(path, flags, static_cast<mode_t>(mode));
        o_direct_ = false;
    }
    if (fd_ < 0) return false;

    struct stat st{};
    if (::fstat(fd_, &st) != 0) {
        ::close(fd_);
        fd_ = -1;
        o_direct_ = false;
        return false;
    }
    logical_size_ = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
    return true;
}

bool DirectIoFile::open_unlinked_temp(const char* dir, bool try_o_direct) {
    close();
    if (!dir || !*dir) {
        dir = std::getenv("TMPDIR");
        if (!dir || !*dir) dir = "/tmp";
    }
    read_only_ = false;
    logical_size_ = 0;

#ifdef O_TMPFILE
    {
        int flags = O_TMPFILE | O_RDWR | O_CLOEXEC;
#ifdef O_DIRECT
        if (try_o_direct) {
            fd_ = ::open(dir, flags | O_DIRECT, 0600);
            if (fd_ >= 0) {
                o_direct_ = true;
                return true;
            }
        }
#endif
        fd_ = ::open(dir, flags, 0600);
        if (fd_ >= 0) {
            o_direct_ = false;
            return true;
        }
    }
#endif
    char tmpl[512];
    const int n = std::snprintf(tmpl, sizeof(tmpl), "%s/squiddgx-park-XXXXXX", dir);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(tmpl)) return false;
    fd_ = ::mkostemp(tmpl, O_CLOEXEC);
    if (fd_ < 0) return false;
    (void)::unlink(tmpl);
    o_direct_ = false;
#ifdef O_DIRECT
    if (try_o_direct) {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0) {
            o_direct_ = true;
        }
    }
#endif
    return true;
}

bool DirectIoFile::adopt_fd(int fd, bool read_only, bool is_o_direct) {
    close();
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0) return false;
    fd_ = fd;
    read_only_ = read_only;
    o_direct_ = is_o_direct;
    logical_size_ = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0ULL;
    return true;
}

bool DirectIoFile::sync_logical_size() {
    if (fd_ < 0 || read_only_ || !o_direct_) return true;
    struct stat st{};
    if (::fstat(fd_, &st) != 0) return false;
    if (st.st_size > 0 && static_cast<uint64_t>(st.st_size) > logical_size_) {
        if (::ftruncate(fd_, static_cast<off_t>(logical_size_)) != 0) return false;
    }
    return true;
}

bool DirectIoFile::fdatasync() {
    if (fd_ < 0) return false;
    if (!sync_logical_size()) return false;
    int rc = 0;
    do {
        rc = ::fdatasync(fd_);
    } while (rc != 0 && errno == EINTR);
    return rc == 0;
}

void DirectIoFile::drop_cache() const {
    if (fd_ >= 0 && !o_direct_) {
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
    }
}

bool DirectIoFile::fallback_to_buffered() {
    if (!o_direct_) return true;
    (void)sync_logical_size();
#ifdef O_DIRECT
    if (fd_ >= 0) {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) {
            (void)::fcntl(fd_, F_SETFL, fl & ~O_DIRECT);
        }
    }
#endif
    o_direct_ = false;
    return true;
}

void DirectIoFile::close() {
    if (fd_ >= 0) {
        (void)sync_logical_size();
        ::close(fd_);
        fd_ = -1;
    }
    o_direct_ = false;
    read_only_ = false;
    logical_size_ = 0;
}

bool DirectIoFile::pread_exact(DirectIoRing& ring, void* dst, size_t len, uint64_t offset) {
    return ring.pread_exact(*this, dst, len, offset);
}

bool DirectIoFile::pwrite_exact(DirectIoRing& ring, const void* src, size_t len, uint64_t offset) {
    return ring.pwrite_exact(*this, src, len, offset);
}

// ============================================================================
// DirectIoRing
// ============================================================================

DirectIoRing::DirectIoRing(DirectIoRing&& other) noexcept
    : initialized_(other.initialized_),
      iouring_active_(other.iouring_active_),
      fixed_bufs_registered_(other.fixed_bufs_registered_),
      ring_fd_(other.ring_fd_),
      sq_entries_(other.sq_entries_),
      cq_entries_(other.cq_entries_),
      sq_ring_ptr_(other.sq_ring_ptr_),
      sq_ring_sz_(other.sq_ring_sz_),
      cq_ring_ptr_(other.cq_ring_ptr_),
      cq_ring_sz_(other.cq_ring_sz_),
      sqes_ptr_(other.sqes_ptr_),
      sqes_sz_(other.sqes_sz_),
      sq_head_(other.sq_head_),
      sq_tail_(other.sq_tail_),
      sq_ring_mask_(other.sq_ring_mask_),
      sq_array_(other.sq_array_),
      cq_head_(other.cq_head_),
      cq_tail_(other.cq_tail_),
      cq_ring_mask_(other.cq_ring_mask_),
      cqes_ptr_(other.cqes_ptr_),
      inflight_(other.inflight_),
      total_reads_(other.total_reads_),
      total_writes_(other.total_writes_),
      fixed_ops_(other.fixed_ops_),
      enter_calls_(other.enter_calls_),
      test_short_write_cap_(other.test_short_write_cap_),
      test_enter_err_(other.test_enter_err_),
      test_enter_err_count_(other.test_enter_err_count_) {
    for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
        fixed_slab_[i] = other.fixed_slab_[i];
        slot_completed_[i] = other.slot_completed_[i];
        slot_cqe_res_[i] = other.slot_cqe_res_[i];
        other.fixed_slab_[i] = nullptr;
        other.slot_completed_[i] = false;
        other.slot_cqe_res_[i] = 0;
    }
    other.initialized_ = false;
    other.iouring_active_ = false;
    other.fixed_bufs_registered_ = false;
    other.ring_fd_ = -1;
    other.sq_entries_ = other.cq_entries_ = 0;
    other.sq_ring_ptr_ = other.cq_ring_ptr_ = other.sqes_ptr_ = other.cqes_ptr_ = nullptr;
    other.sq_ring_sz_ = other.cq_ring_sz_ = other.sqes_sz_ = 0;
    other.sq_head_ = other.sq_tail_ = other.sq_ring_mask_ = other.sq_array_ = nullptr;
    other.cq_head_ = other.cq_tail_ = other.cq_ring_mask_ = nullptr;
    other.inflight_ = 0;
    other.test_enter_err_ = 0;
    other.test_enter_err_count_ = 0;
}

DirectIoRing& DirectIoRing::operator=(DirectIoRing&& other) noexcept {
    if (this != &other) {
        deinit();
        initialized_ = other.initialized_;
        iouring_active_ = other.iouring_active_;
        fixed_bufs_registered_ = other.fixed_bufs_registered_;
        ring_fd_ = other.ring_fd_;
        sq_entries_ = other.sq_entries_;
        cq_entries_ = other.cq_entries_;
        sq_ring_ptr_ = other.sq_ring_ptr_;
        sq_ring_sz_ = other.sq_ring_sz_;
        cq_ring_ptr_ = other.cq_ring_ptr_;
        cq_ring_sz_ = other.cq_ring_sz_;
        sqes_ptr_ = other.sqes_ptr_;
        sqes_sz_ = other.sqes_sz_;
        sq_head_ = other.sq_head_;
        sq_tail_ = other.sq_tail_;
        sq_ring_mask_ = other.sq_ring_mask_;
        sq_array_ = other.sq_array_;
        cq_head_ = other.cq_head_;
        cq_tail_ = other.cq_tail_;
        cq_ring_mask_ = other.cq_ring_mask_;
        cqes_ptr_ = other.cqes_ptr_;
        inflight_ = other.inflight_;
        total_reads_ = other.total_reads_;
        total_writes_ = other.total_writes_;
        fixed_ops_ = other.fixed_ops_;
        enter_calls_ = other.enter_calls_;
        test_short_write_cap_ = other.test_short_write_cap_;
        test_enter_err_ = other.test_enter_err_;
        test_enter_err_count_ = other.test_enter_err_count_;
        for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
            fixed_slab_[i] = other.fixed_slab_[i];
            slot_completed_[i] = other.slot_completed_[i];
            slot_cqe_res_[i] = other.slot_cqe_res_[i];
            other.fixed_slab_[i] = nullptr;
            other.slot_completed_[i] = false;
            other.slot_cqe_res_[i] = 0;
        }
        other.initialized_ = false;
        other.iouring_active_ = false;
        other.fixed_bufs_registered_ = false;
        other.ring_fd_ = -1;
        other.sq_entries_ = other.cq_entries_ = 0;
        other.sq_ring_ptr_ = other.cq_ring_ptr_ = other.sqes_ptr_ = other.cqes_ptr_ = nullptr;
        other.sq_ring_sz_ = other.cq_ring_sz_ = other.sqes_sz_ = 0;
        other.sq_head_ = other.sq_tail_ = other.sq_ring_mask_ = other.sq_array_ = nullptr;
        other.cq_head_ = other.cq_tail_ = other.cq_ring_mask_ = nullptr;
        other.inflight_ = 0;
        other.test_enter_err_ = 0;
        other.test_enter_err_count_ = 0;
    }
    return *this;
}

bool DirectIoRing::init(bool allow_iouring) {
    if (initialized_) return true;

    for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
        void* ptr = nullptr;
        if (::posix_memalign(&ptr, kDirectIoSectorSize, kDirectIoFixedChunkBytes) != 0 || !ptr) {
            deinit();
            return false;
        }
        std::memset(ptr, 0, kDirectIoFixedChunkBytes);
        fixed_slab_[i] = static_cast<uint8_t*>(ptr);
        slot_completed_[i] = false;
        slot_cqe_res_[i] = 0;
    }

    initialized_ = true;
    iouring_active_ = false;
    fixed_bufs_registered_ = false;

#if SQUID_HAS_IO_URING
    if (allow_iouring) {
        struct io_uring_params p{};
        const int rfd = sys_io_uring_setup(kDirectIoQueueDepth, &p);
        if (rfd >= 0) {
            size_t sring_sz = p.sq_off.array + static_cast<size_t>(p.sq_entries) * sizeof(uint32_t);
            size_t cring_sz = p.cq_off.cqes + static_cast<size_t>(p.cq_entries) * sizeof(struct io_uring_cqe);
            if (p.features & IORING_FEAT_SINGLE_MMAP) {
                if (cring_sz > sring_sz) sring_sz = cring_sz;
                cring_sz = sring_sz;
            }
            void* sq_ptr = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE,
                                  MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
            if (sq_ptr != MAP_FAILED) {
                void* cq_ptr = sq_ptr;
                bool cq_ok = true;
                if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
                    cq_ptr = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE,
                                    MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
                    if (cq_ptr == MAP_FAILED) cq_ok = false;
                }
                if (cq_ok) {
                    const size_t sqes_sz = static_cast<size_t>(p.sq_entries) * sizeof(struct io_uring_sqe);
                    void* sqes = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE,
                                        MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
                    if (sqes != MAP_FAILED) {
                        ring_fd_ = rfd;
                        sq_entries_ = p.sq_entries;
                        cq_entries_ = p.cq_entries;
                        sq_ring_ptr_ = sq_ptr;
                        sq_ring_sz_ = sring_sz;
                        cq_ring_ptr_ = cq_ptr;
                        cq_ring_sz_ = cring_sz;
                        sqes_ptr_ = sqes;
                        sqes_sz_ = sqes_sz;

                        auto* sb = static_cast<uint8_t*>(sq_ptr);
                        auto* cb = static_cast<uint8_t*>(cq_ptr);
                        sq_head_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
                        sq_tail_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
                        sq_ring_mask_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
                        sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);

                        cq_head_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
                        cq_tail_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
                        cq_ring_mask_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
                        cqes_ptr_ = static_cast<void*>(cb + p.cq_off.cqes);

                        iouring_active_ = true;

                        // Register 4 x 1 MiB = 4 MiB fixed buffers (safe under default 8 MiB RLIMIT_MEMLOCK)
                        struct iovec iovs[kDirectIoFixedSlots];
                        for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
                            iovs[i].iov_base = fixed_slab_[i];
                            iovs[i].iov_len = kDirectIoFixedChunkBytes;
                        }
                        if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs, kDirectIoFixedSlots) == 0) {
                            fixed_bufs_registered_ = true;
                        }
                    } else {
                        if (cq_ptr != sq_ptr) ::munmap(cq_ptr, cring_sz);
                        ::munmap(sq_ptr, sring_sz);
                        ::close(rfd);
                    }
                } else {
                    ::munmap(sq_ptr, sring_sz);
                    ::close(rfd);
                }
            } else {
                ::close(rfd);
            }
        }
    }
#else
    (void)allow_iouring;
#endif
    return true;
}

// Submits everything queued. Returns false, with nothing queued by this caller taken by the kernel,
// if that keeps failing.
bool DirectIoRing::submit_queued(uint32_t wait_for) {
#if SQUID_HAS_IO_URING
    for (int attempt = 0; attempt < 200; ++attempt) {
        const uint32_t queued = *sq_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (queued == 0) return true;
        const int r = enter_ring(queued, wait_for, wait_for > 0 ? IORING_ENTER_GETEVENTS : 0U);
        if (r > 0) continue;  // usually all of them; if not, go again
        if (r < 0 && errno != EAGAIN && errno != EBUSY) return false;
        (void)reap_cqes();    // out of request memory, or completions are backed up
        ::usleep(500);
    }
#else
    (void)wait_for;
#endif
    return false;
}

// Waits (at most about 2 s) until the kernel no longer uses any slab.
bool DirectIoRing::drain_inflight() {
#if SQUID_HAS_IO_URING
    if (!iouring_active_) return true;
    for (int attempt = 0; attempt < 4000; ++attempt) {
        (void)reap_cqes();
        const uint32_t queued = *sq_tail_ - __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
        if (inflight_ <= queued) return true;
        (void)enter_ring(0U, 0U, IORING_ENTER_GETEVENTS);
        ::usleep(500);
    }
    return false;
#else
    return true;
#endif
}

void DirectIoRing::reset_ring_to_fallback() {
    // The slabs are reused by the pread/pwrite path (or freed), so no operation may still be
    // using them. Results that arrive here stay available to wait_slot().
    const bool drained = drain_inflight();
    if (!drained) {
        // Leave the old slabs to the stuck operations for good.
        for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
            void* ptr = nullptr;
            SQUID_IO_CHECK(::posix_memalign(&ptr, kDirectIoSectorSize, kDirectIoFixedChunkBytes) == 0 && ptr);
            fixed_slab_[i] = static_cast<uint8_t*>(ptr);
            slot_completed_[i] = false;
        }
    }
#if SQUID_HAS_IO_URING
    if (ring_fd_ >= 0) {
        if (fixed_bufs_registered_ && drained) {
            (void)sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
        }
        if (sqes_ptr_ && sqes_ptr_ != MAP_FAILED) ::munmap(sqes_ptr_, sqes_sz_);
        if (cq_ring_ptr_ && cq_ring_ptr_ != sq_ring_ptr_ && cq_ring_ptr_ != MAP_FAILED) {
            ::munmap(cq_ring_ptr_, cq_ring_sz_);
        }
        if (sq_ring_ptr_ && sq_ring_ptr_ != MAP_FAILED) ::munmap(sq_ring_ptr_, sq_ring_sz_);
        ::close(ring_fd_);
    }
#endif
    ring_fd_ = -1;
    sq_entries_ = cq_entries_ = 0;
    sq_ring_ptr_ = cq_ring_ptr_ = sqes_ptr_ = cqes_ptr_ = nullptr;
    sq_ring_sz_ = cq_ring_sz_ = sqes_sz_ = 0;
    sq_head_ = sq_tail_ = sq_ring_mask_ = sq_array_ = nullptr;
    cq_head_ = cq_tail_ = cq_ring_mask_ = nullptr;
    inflight_ = 0;
    iouring_active_ = false;
    fixed_bufs_registered_ = false;
}

void DirectIoRing::deinit() {
    reset_ring_to_fallback();
    for (uint32_t i = 0; i < kDirectIoFixedSlots; ++i) {
        std::free(fixed_slab_[i]);
        fixed_slab_[i] = nullptr;
        slot_completed_[i] = false;
    }
    initialized_ = false;
}

bool DirectIoRing::submit_sqe(uint8_t opcode, int fd, void* buf, uint32_t len, uint64_t offset,
                              uint64_t user_data, int fixed_slot) {
#if SQUID_HAS_IO_URING
    if (!iouring_active_) return false;
    const uint32_t mask = *sq_ring_mask_;
    const uint32_t tail = *sq_tail_;
    const uint32_t head = __atomic_load_n(sq_head_, __ATOMIC_ACQUIRE);
    if ((tail - head) >= sq_entries_) return false;

    const uint32_t idx = tail & mask;
    auto* sqes = static_cast<struct io_uring_sqe*>(sqes_ptr_);
    struct io_uring_sqe* sqe = &sqes[idx];
    std::memset(sqe, 0, sizeof(*sqe));

    sqe->opcode = opcode;
    sqe->fd = fd;
    sqe->off = offset;
    sqe->addr = reinterpret_cast<uint64_t>(buf);
    sqe->len = len;
    sqe->user_data = user_data;
    if (fixed_slot >= 0) {
        sqe->buf_index = static_cast<uint16_t>(fixed_slot);
    }

    sq_array_[idx] = idx;
    __atomic_store_n(sq_tail_, tail + 1U, __ATOMIC_RELEASE);
    ++inflight_;
    return true;
#else
    (void)opcode; (void)fd; (void)buf; (void)len; (void)offset; (void)user_data; (void)fixed_slot;
    return false;
#endif
}

int DirectIoRing::enter_ring(uint32_t to_submit, uint32_t min_complete, unsigned flags) {
#if SQUID_HAS_IO_URING
    if (!iouring_active_) return -1;
    int r = 0;
    do {
        ++enter_calls_;
        if (test_enter_err_count_ > 0) {
            --test_enter_err_count_;
            errno = test_enter_err_;
            return -1;
        }
        r = sys_io_uring_enter(ring_fd_, to_submit, min_complete, flags);
    } while (r < 0 && errno == EINTR);
    return r;
#else
    (void)to_submit; (void)min_complete; (void)flags;
    return -1;
#endif
}

int DirectIoRing::reap_cqes() {
#if SQUID_HAS_IO_URING
    if (!iouring_active_) return 0;
    const uint32_t mask = *cq_ring_mask_;
    uint32_t head = *cq_head_;
    const uint32_t tail = __atomic_load_n(cq_tail_, __ATOMIC_ACQUIRE);
    auto* cqes = static_cast<struct io_uring_cqe*>(cqes_ptr_);

    int reaped = 0;
    while (head != tail) {
        const struct io_uring_cqe* cqe = &cqes[head & mask];
        const uint64_t tag = cqe->user_data;
        if (tag < kDirectIoFixedSlots) {
            slot_cqe_res_[tag] = cqe->res;
            slot_completed_[tag] = true;
        }
        if (inflight_ > 0) --inflight_;
        ++head;
        ++reaped;
    }
    __atomic_store_n(cq_head_, head, __ATOMIC_RELEASE);
    return reaped;
#else
    return 0;
#endif
}

bool DirectIoRing::wait_slot(uint32_t slot, int32_t* out_res) {
    if (slot >= kDirectIoFixedSlots) return false;
#if SQUID_HAS_IO_URING
    int retries = 0;
    while (iouring_active_ && !slot_completed_[slot]) {
        if (reap_cqes() > 0) continue;
        if (enter_ring(0U, 1U, IORING_ENTER_GETEVENTS) >= 0) continue;
        if ((errno == EAGAIN || errno == EBUSY) && ++retries < 200) { ::usleep(500); continue; }
        reset_ring_to_fallback();
    }
#endif
    // Also after a reset, which waits for what was in flight.
    if (!slot_completed_[slot]) return false;
    *out_res = slot_cqe_res_[slot];
    slot_completed_[slot] = false;
    return true;
}

// Waits until an operation on one of the `busy` slots has completed.
bool DirectIoRing::wait_any(const bool busy[kDirectIoFixedSlots]) {
#if SQUID_HAS_IO_URING
    for (int retries = 0; iouring_active_;) {
        (void)reap_cqes();
        for (uint32_t s = 0; s < kDirectIoFixedSlots; ++s) if (busy[s] && slot_completed_[s]) return true;
        if (enter_ring(0U, 1U, IORING_ENTER_GETEVENTS) >= 0) continue;
        if ((errno != EAGAIN && errno != EBUSY) || ++retries >= 200) return false;
        ::usleep(500);
    }
#else
    (void)busy;
#endif
    return false;
}

bool DirectIoRing::begin_read(DirectIoFile& file, uint32_t slot, uint64_t offset, uint32_t len, DirectIoAsyncRead* out_op) {
    if (!initialized_ || !file.is_open() || !out_op || slot >= kDirectIoFixedSlots) return false;
    *out_op = DirectIoAsyncRead{};
    if (len == 0) {
        out_op->slot = slot;
        out_op->active = true;
        return true;
    }
    if (offset > file.logical_size() || len > file.logical_size() - offset) return false;

    uint64_t req_off = offset;
    uint32_t lead = 0;
    uint32_t req_len = len;
    if (file.is_o_direct()) {
        req_off = align_down_sector(offset);
        lead = static_cast<uint32_t>(offset - req_off);
        const uint64_t aligned = align_up_sector(static_cast<uint64_t>(lead) + len);
        if (aligned > kDirectIoFixedChunkBytes) return false;
        req_len = static_cast<uint32_t>(aligned);
    } else {
        if (len > kDirectIoFixedChunkBytes) return false;
    }

    out_op->slot = slot;
    out_op->aligned_off = req_off;
    out_op->aligned_len = req_len;
    out_op->lead = lead;
    out_op->len = len;
    out_op->active = true;
    out_op->was_o_direct = file.is_o_direct();

#if SQUID_HAS_IO_URING
    if (iouring_active_) {
        slot_completed_[slot] = false;
        const uint8_t op = fixed_bufs_registered_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
        const int fslot = fixed_bufs_registered_ ? static_cast<int>(slot) : -1;
        if (submit_sqe(op, file.fd(), fixed_slab_[slot], req_len, req_off, slot, fslot) && submit_queued()) {
            out_op->used_uring = true;
            ++total_reads_;
            if (fixed_bufs_registered_) ++fixed_ops_;
            return true;
        }
        // Drop the queued SQE along with the ring, and read synchronously from here on.
        reset_ring_to_fallback();
    }
#endif
    // Fallback: synchronous pread into 4 KiB-aligned slab
    ssize_t r = 0;
    do {
        r = ::pread(file.fd(), fixed_slab_[slot], req_len, static_cast<off_t>(req_off));
    } while (r < 0 && errno == EINTR);
    out_op->used_uring = false;
    out_op->sync_res = (r < 0) ? -errno : static_cast<int32_t>(r);
    ++total_reads_;
    return true;
}

bool DirectIoRing::finish_read(DirectIoFile& file, DirectIoAsyncRead& op, void* dst) {
    if (!op.active) return false;
    op.active = false;
    if (op.len == 0) return true;
    if (!dst) return false;

    int32_t res = 0;
    if (op.used_uring) {
        if (!wait_slot(op.slot, &res)) return false;
    } else {
        res = op.sync_res;
    }

    const bool op_o_direct = file.is_o_direct() || op.was_o_direct;
    if (res < 0 && op_o_direct && is_odirect_unsupported_errno(-res)) {
        file.fallback_to_buffered();
        return pread_buffered_exact(file.fd(), static_cast<uint8_t*>(dst), op.len, op.aligned_off + op.lead, true);
    }
    if (res < 0) return false;

    uint32_t got = static_cast<uint32_t>(res);
    const uint32_t need_min = op.lead + op.len;
    while (got < need_min) {
        if ((file.is_o_direct() || op.was_o_direct) && (got % kDirectIoSectorSize) != 0) {
            file.fallback_to_buffered();
            return pread_buffered_exact(file.fd(), static_cast<uint8_t*>(dst), op.len, op.aligned_off + op.lead, true);
        }
        ssize_t r = 0;
        do {
            r = ::pread(file.fd(), fixed_slab_[op.slot] + got, op.aligned_len - got,
                        static_cast<off_t>(op.aligned_off + got));
        } while (r < 0 && errno == EINTR);
        if (r < 0 && (file.is_o_direct() || op.was_o_direct) && is_odirect_unsupported_errno(errno)) {
            file.fallback_to_buffered();
            return pread_buffered_exact(file.fd(), static_cast<uint8_t*>(dst), op.len, op.aligned_off + op.lead, true);
        }
        if (r <= 0) return false;
        got += static_cast<uint32_t>(r);
    }

    uint8_t* const src_ptr = fixed_slab_[op.slot] + op.lead;
    if (dst != src_ptr) {
        std::memmove(dst, src_ptr, op.len);
    }
    if (!file.is_o_direct()) {
        (void)::posix_fadvise(file.fd(), static_cast<off_t>(op.aligned_off + op.lead),
                              static_cast<off_t>(op.len), POSIX_FADV_DONTNEED);
    }
    return true;
}

bool DirectIoRing::pread_exact(DirectIoFile& file, void* dst, size_t len, uint64_t offset) {
    if (!initialized_ || !file.is_open()) return false;
    if (len == 0) return true;
    if (!dst || offset > file.logical_size() || len > file.logical_size() - offset) return false;

    auto* out = static_cast<uint8_t*>(dst);
    size_t done = 0;

    // Double-buffered loop over fixed slots 0 and 1
    DirectIoAsyncRead ops[2]{};
    uint8_t* dsts[2]{};
    int cur = 0;

    auto next_chunk = [&](uint64_t off, size_t rem) -> uint32_t {
        const size_t cap = (file.is_o_direct() && (off & (kDirectIoSectorSize - 1)) != 0)
                               ? kDirectIoMaxAsyncReadBytes
                               : kDirectIoFixedChunkBytes;
        return static_cast<uint32_t>(std::min(rem, cap));
    };

    uint32_t c0 = next_chunk(offset, len);
    if (!begin_read(file, 0, offset, c0, &ops[0])) return false;
    dsts[0] = out;
    done += c0;

    while (ops[cur].active) {
        const int nxt = cur ^ 1;
        if (done < len) {
            const uint32_t cn = next_chunk(offset + done, len - done);
            if (!begin_read(file, static_cast<uint32_t>(nxt), offset + done, cn, &ops[nxt])) {
                // Drain in-flight cur before returning error
                (void)finish_read(file, ops[cur], fixed_slab_[ops[cur].slot]);
                return false;
            }
            dsts[nxt] = out + done;
            done += cn;
        }
        if (!finish_read(file, ops[cur], dsts[cur])) {
            if (ops[nxt].active) {
                (void)finish_read(file, ops[nxt], fixed_slab_[ops[nxt].slot]);
            }
            return false;
        }
        cur = nxt;
    }
    return true;
}

bool DirectIoRing::pwrite_exact(DirectIoFile& file, const void* src, size_t len, uint64_t offset,
                                Sha256State* out_sha) {
    if (!initialized_ || !file.is_open() || file.is_read_only()) return false;
    if (len == 0) return true;
    if (!src) return false;

    const auto* in = static_cast<const uint8_t*>(src);
    size_t hashed = 0;
    auto hash_up_to = [&](size_t pos) {
        if (out_sha && pos > hashed) {
            out_sha->update(in + hashed, pos - hashed);
            hashed = pos;
        }
    };

    // Helper: write a single 4 KiB-aligned buffer already copied into fixed_slab_[slot],
    // retrying positive short writes on both io_uring and pwrite paths.
    auto write_aligned_slab_exact = [&](uint32_t slot, uint64_t aligned_off, uint32_t aligned_len,
                                        bool* out_need_fallback) -> bool {
        if (out_need_fallback) *out_need_fallback = false;
        uint32_t written = 0;
        while (written < aligned_len) {
            uint32_t step = aligned_len - written;
            if (test_short_write_cap_ > 0 && step > test_short_write_cap_) {
                step = test_short_write_cap_;
            }
            int32_t res = 0;
#if SQUID_HAS_IO_URING
            if (iouring_active_) {
                slot_completed_[slot] = false;
                const uint8_t op = fixed_bufs_registered_ ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
                const int fslot = fixed_bufs_registered_ ? static_cast<int>(slot) : -1;
                if (!submit_sqe(op, file.fd(), fixed_slab_[slot] + written, step, aligned_off + written, slot, fslot) ||
                    !submit_queued(1U)) {
                    const uint8_t* slab = fixed_slab_[slot];
                    reset_ring_to_fallback();
                    if (fixed_slab_[slot] != slab) return false;
                    continue;  // not submitted: write it with pwrite instead
                }
                if (!wait_slot(slot, &res)) return false;
                ++total_writes_;
                if (fixed_bufs_registered_) ++fixed_ops_;
            } else
#endif
            {
                ssize_t w = 0;
                do {
                    w = ::pwrite(file.fd(), fixed_slab_[slot] + written, step,
                                 static_cast<off_t>(aligned_off + written));
                } while (w < 0 && errno == EINTR);
                ++total_writes_;
                res = (w < 0) ? -errno : static_cast<int32_t>(w);
            }

            if (res < 0) {
                if (file.is_o_direct() && is_odirect_unsupported_errno(-res)) {
                    if (out_need_fallback) *out_need_fallback = true;
                }
                return false;
            }
            if (res == 0) return false;
            written += static_cast<uint32_t>(res);
            if (written < aligned_len && file.is_o_direct() && (written % kDirectIoSectorSize) != 0) {
                if (out_need_fallback) *out_need_fallback = true;
                return false;
            }
        }
        return true;
    };

    // Helper: RMW a single partial 4 KiB sector under O_DIRECT.
    // Uses slot 2 so pread_exact (which uses slots 0..1) never aliases the destination slab.
    auto write_partial_sector = [&](uint64_t sec_off, uint32_t lead, const uint8_t* data, uint32_t nbytes) -> bool {
        constexpr uint32_t kRmwSlot = 2U;
        uint8_t* slab = fixed_slab_[kRmwSlot];
        std::memset(slab, 0, kDirectIoSectorSize);
        if (sec_off < file.logical_size()) {
            const uint64_t existing = std::min<uint64_t>(kDirectIoSectorSize, file.logical_size() - sec_off);
            if (!pread_exact(file, slab, static_cast<size_t>(existing), sec_off)) return false;
            if (!file.is_o_direct()) {
                // pread_exact fell back to buffered
                if (!pwrite_buffered_exact(file.fd(), data, nbytes, sec_off + lead, true)) return false;
                file.set_logical_size(std::max(file.logical_size(), sec_off + lead + nbytes));
                return true;
            }
        }
        std::memcpy(slab + lead, data, nbytes);
        bool need_fallback = false;
        if (!write_aligned_slab_exact(kRmwSlot, sec_off, static_cast<uint32_t>(kDirectIoSectorSize), &need_fallback)) {
            if (need_fallback) {
                file.fallback_to_buffered();
                if (!pwrite_buffered_exact(file.fd(), data, nbytes, sec_off + lead, true)) return false;
                file.set_logical_size(std::max(file.logical_size(), sec_off + lead + nbytes));
                return true;
            }
            return false;
        }
        file.set_logical_size(std::max(file.logical_size(), sec_off + lead + nbytes));
        return true;
    };

    if (!file.is_o_direct()) {
        // Buffered mode: still pipeline via io_uring fixed slabs if active, else pwrite + fadvise
        size_t done = 0;
#if SQUID_HAS_IO_URING
        if (iouring_active_) {
            bool busy[kDirectIoFixedSlots]{};
            uint32_t expect_len[kDirectIoFixedSlots]{};
            uint64_t chunk_off[kDirectIoFixedSlots]{};
            uint32_t pending_submit = 0;
            bool io_err = false;
            bool ring_lost = false;

            auto drain_one = [&](uint32_t to_submit) -> bool {
                if ((to_submit > 0 && !submit_queued(1U)) || !wait_any(busy)) {
                    reset_ring_to_fallback();
                    ring_lost = true;  // everything is written again below
                    return false;
                }
                for (uint32_t s = 0; s < kDirectIoFixedSlots; ++s) {
                    if (busy[s] && slot_completed_[s]) {
                        slot_completed_[s] = false;
                        busy[s] = false;
                        const int32_t res = slot_cqe_res_[s];
                        if (res <= 0) {
                            io_err = true;
                        } else if (static_cast<uint32_t>(res) < expect_len[s]) {
                            const uint32_t got = static_cast<uint32_t>(res);
                            if (!pwrite_buffered_exact(file.fd(), fixed_slab_[s] + got,
                                                       expect_len[s] - got, chunk_off[s] + got, false)) {
                                io_err = true;
                            } else {
                                (void)::posix_fadvise(file.fd(), static_cast<off_t>(chunk_off[s]),
                                                      static_cast<off_t>(expect_len[s]), POSIX_FADV_DONTNEED);
                            }
                        } else {
                            (void)::posix_fadvise(file.fd(), static_cast<off_t>(chunk_off[s]),
                                                  static_cast<off_t>(expect_len[s]), POSIX_FADV_DONTNEED);
                        }
                    }
                }
                return true;
            };

            while (done < len && !io_err) {
                for (uint32_t s = 0; s < kDirectIoFixedSlots && done < len && !io_err; ++s) {
                    if (busy[s]) continue;
                    const uint32_t n = static_cast<uint32_t>(std::min(len - done, kDirectIoFixedChunkBytes));
                    std::memcpy(fixed_slab_[s], in + done, n);
                    hash_up_to(done + n);
                    slot_completed_[s] = false;
                    const uint32_t req_n = (test_short_write_cap_ > 0 && n > test_short_write_cap_)
                                               ? test_short_write_cap_ : n;
                    const uint8_t op = fixed_bufs_registered_ ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
                    const int fslot = fixed_bufs_registered_ ? static_cast<int>(s) : -1;
                    if (!submit_sqe(op, file.fd(), fixed_slab_[s], req_n, offset + done,
                                    static_cast<uint64_t>(s), fslot)) {
                        reset_ring_to_fallback();
                        ring_lost = true;
                        break;
                    }
                    busy[s] = true;
                    expect_len[s] = n;
                    chunk_off[s] = offset + done;
                    ++pending_submit;
                    ++total_writes_;
                    if (fixed_bufs_registered_) ++fixed_ops_;
                    done += n;
                }
                if (io_err || ring_lost) break;
                const uint32_t sub = pending_submit;
                pending_submit = 0;
                if (!drain_one(sub)) break;
            }
            while (iouring_active_ && (busy[0] || busy[1] || busy[2] || busy[3])) {
                const uint32_t sub = pending_submit;
                pending_submit = 0;
                if (!drain_one(sub)) break;
            }
            if (io_err) return false;
            if (!ring_lost) {
                hash_up_to(len);
                file.set_logical_size(std::max(file.logical_size(), offset + len));
                return true;
            }
            done = 0;
        }
#endif
        while (done < len) {
            const size_t n = std::min(len - done, kDirectIoFixedChunkBytes);
            hash_up_to(done + n);
            if (!pwrite_buffered_exact(file.fd(), in + done, n, offset + done, true)) return false;
            done += n;
            ++total_writes_;
        }
        file.set_logical_size(std::max(file.logical_size(), offset + len));
        return true;
    }

    // O_DIRECT path:
    size_t done = 0;
    // 1. Leading partial sector (if offset is not 4 KiB-aligned)
    const uint32_t lead = static_cast<uint32_t>(offset & (kDirectIoSectorSize - 1));
    if (lead != 0) {
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>(len, kDirectIoSectorSize - lead));
        hash_up_to(n);
        if (!write_partial_sector(align_down_sector(offset), lead, in, n)) return false;
        done += n;
        if (!file.is_o_direct() && done < len) {
            hash_up_to(len);
            if (!pwrite_buffered_exact(file.fd(), in + done, len - done, offset + done, true)) return false;
            file.set_logical_size(std::max(file.logical_size(), offset + len));
            return true;
        }
    }

    // 2. Aligned middle region (multiple of 4 KiB): pipeline up to 4 x 1 MiB io_uring fixed writes
    const size_t aligned_rem = (len - done) & ~(kDirectIoSectorSize - 1);
    if (aligned_rem > 0) {
        size_t adone = 0;
#if SQUID_HAS_IO_URING
        if (iouring_active_) {
            bool busy[kDirectIoFixedSlots]{};
            uint32_t expect_len[kDirectIoFixedSlots]{};
            uint64_t chunk_off[kDirectIoFixedSlots]{};
            uint32_t pending_submit = 0;
            bool fallback_needed = false;
            bool io_err = false;
            bool ring_lost = false;

            auto drain_one = [&](uint32_t to_submit) -> bool {
                if ((to_submit > 0 && !submit_queued(1U)) || !wait_any(busy)) {
                    reset_ring_to_fallback();
                    ring_lost = true;  // everything is written again below
                    return false;
                }
                for (uint32_t s = 0; s < kDirectIoFixedSlots; ++s) {
                    if (busy[s] && slot_completed_[s]) {
                        slot_completed_[s] = false;
                        busy[s] = false;
                        const int32_t res = slot_cqe_res_[s];
                        if (res < 0 && is_odirect_unsupported_errno(-res)) {
                            fallback_needed = true;
                        } else if (res <= 0) {
                            io_err = true;
                        } else if (static_cast<uint32_t>(res) < expect_len[s]) {
                            uint32_t got = static_cast<uint32_t>(res);
                            while (got < expect_len[s]) {
                                if ((got % kDirectIoSectorSize) != 0) {
                                    fallback_needed = true;
                                    break;
                                }
                                uint32_t step = expect_len[s] - got;
                                if (test_short_write_cap_ > 0 && step > test_short_write_cap_) {
                                    step = test_short_write_cap_;
                                }
                                ssize_t w = 0;
                                do {
                                    w = ::pwrite(file.fd(), fixed_slab_[s] + got, step,
                                                 static_cast<off_t>(chunk_off[s] + got));
                                } while (w < 0 && errno == EINTR);
                                if (w < 0 && is_odirect_unsupported_errno(errno)) {
                                    fallback_needed = true;
                                    break;
                                }
                                if (w <= 0) {
                                    io_err = true;
                                    break;
                                }
                                got += static_cast<uint32_t>(w);
                            }
                        }
                    }
                }
                return true;
            };

            while (adone < aligned_rem && !fallback_needed && !io_err) {
                for (uint32_t s = 0; s < kDirectIoFixedSlots && adone < aligned_rem && !fallback_needed && !io_err; ++s) {
                    if (busy[s]) continue;
                    const uint32_t n = static_cast<uint32_t>(std::min(aligned_rem - adone, kDirectIoFixedChunkBytes));
                    std::memcpy(fixed_slab_[s], in + done + adone, n);
                    hash_up_to(done + adone + n);
                    slot_completed_[s] = false;
                    const uint32_t req_n = (test_short_write_cap_ > 0 && n > test_short_write_cap_)
                                               ? test_short_write_cap_ : n;
                    const uint8_t op = fixed_bufs_registered_ ? IORING_OP_WRITE_FIXED : IORING_OP_WRITE;
                    const int fslot = fixed_bufs_registered_ ? static_cast<int>(s) : -1;
                    if (!submit_sqe(op, file.fd(), fixed_slab_[s], req_n, offset + done + adone,
                                    static_cast<uint64_t>(s), fslot)) {
                        reset_ring_to_fallback();
                        ring_lost = true;
                        break;
                    }
                    busy[s] = true;
                    expect_len[s] = n;
                    chunk_off[s] = offset + done + adone;
                    ++pending_submit;
                    ++total_writes_;
                    if (fixed_bufs_registered_) ++fixed_ops_;
                    adone += n;
                }
                if (io_err || ring_lost) break;
                const uint32_t sub = pending_submit;
                pending_submit = 0;
                if (!drain_one(sub)) break;
            }
            while (iouring_active_ && (busy[0] || busy[1] || busy[2] || busy[3])) {
                const uint32_t sub = pending_submit;
                pending_submit = 0;
                if (!drain_one(sub)) break;
            }
            if (fallback_needed) {
                file.fallback_to_buffered();
                hash_up_to(len);
                if (!pwrite_buffered_exact(file.fd(), in + done, len - done, offset + done, true)) return false;
                file.set_logical_size(std::max(file.logical_size(), offset + len));
                return true;
            }
            if (io_err) return false;
            adone = ring_lost ? 0 : aligned_rem;
        }
#endif
        {
            while (adone < aligned_rem) {
                const uint32_t n = static_cast<uint32_t>(std::min(aligned_rem - adone, kDirectIoFixedChunkBytes));
                std::memcpy(fixed_slab_[0], in + done + adone, n);
                hash_up_to(done + adone + n);
                bool need_fallback = false;
                if (!write_aligned_slab_exact(0, offset + done + adone, n, &need_fallback)) {
                    if (need_fallback) {
                        file.fallback_to_buffered();
                        hash_up_to(len);
                        if (!pwrite_buffered_exact(file.fd(), in + done + adone, len - (done + adone),
                                                   offset + done + adone, true)) return false;
                        file.set_logical_size(std::max(file.logical_size(), offset + len));
                        return true;
                    }
                    return false;
                }
                adone += n;
            }
            done += aligned_rem;
            file.set_logical_size(std::max(file.logical_size(), offset + done));
        }
    }

    // 3. Trailing partial sector (< 4 KiB)
    if (done < len) {
        const uint32_t rem = static_cast<uint32_t>(len - done);
        hash_up_to(len);
        if (!write_partial_sector(offset + done, 0, in + done, rem)) return false;
        done += rem;
    }

    return done == len;
}

// ============================================================================
// Persistent ParkedSession manifest & atomic save / fail-closed reload
// ============================================================================

namespace {

constexpr char kSessionMagic[8] = {'S', 'Q', 'D', 'S', 'E', 'S', 'S', '1'};

bool format_session_manifest_path(const char* dir, uint32_t slot, char* manifest_path, size_t manifest_cap) {
    const int n = std::snprintf(manifest_path, manifest_cap, "%s/session_%u.manifest", dir, slot);
    return n > 0 && static_cast<size_t>(n) < manifest_cap;
}

bool format_session_data_path(const char* dir, uint32_t slot, uint64_t generation, char* data_path, size_t data_cap) {
    const int n = (generation == 0)
        ? std::snprintf(data_path, data_cap, "%s/session_%u.data", dir, slot)
        : std::snprintf(data_path, data_cap, "%s/session_%u_%llu.data",
                        dir, slot, static_cast<unsigned long long>(generation));
    return n > 0 && static_cast<size_t>(n) < data_cap;
}

bool read_existing_manifest_generation(const char* manifest_path, uint64_t* out_gen) {
    const int fd = ::open(manifest_path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    SessionManifest old_m{};
    const bool ok = pread_buffered_exact(fd, reinterpret_cast<uint8_t*>(&old_m), sizeof(old_m), 0, false) &&
                    std::memcmp(old_m.magic, kSessionMagic, sizeof(kSessionMagic)) == 0 &&
                    old_m.version == kSessionManifestVersion;
    ::close(fd);
    if (!ok) return false;
    *out_gen = old_m.data_generation;
    return true;
}

// ".session_<slot>_<gen>.{data,manifest}.tmp.<pid>", as written by save_session_atomic.
bool parse_session_temp_name(std::string_view name, pid_t* out_pid) {
    auto eat = [&](std::string_view lit) {
        if (name.substr(0, lit.size()) != lit) return false;
        name.remove_prefix(lit.size());
        return true;
    };
    auto digits = [&](uint64_t* out) {
        size_t n = 0;
        *out = 0;
        while (n < name.size() && n < 20 && name[n] >= '0' && name[n] <= '9') *out = *out * 10 + static_cast<uint64_t>(name[n++] - '0');
        name.remove_prefix(n);
        return n > 0;
    };
    uint64_t slot = 0, gen = 0, pid = 0;
    if (!eat(".session_") || !digits(&slot) || !eat("_") || !digits(&gen)) return false;
    if (!eat(".data.tmp.") && !eat(".manifest.tmp.")) return false;
    if (!digits(&pid) || !name.empty() || pid == 0 || pid > INT32_MAX) return false;
    *out_pid = static_cast<pid_t>(pid);
    return true;
}

// Once per directory and process, before this process writes any temporary file there.
void sweep_session_dir_once(const char* dir) {
    static std::mutex mu;
    static std::vector<std::string> done;
    std::lock_guard<std::mutex> lk(mu);
    if (std::find(done.begin(), done.end(), dir) != done.end()) return;
    done.emplace_back(dir);
    if (const uint32_t n = sweep_session_temp_files(dir)) {
        std::fprintf(stderr, "[direct_io] Removed %u temporary session file(s) left by an interrupted save in %s\n", n, dir);
    }
}

struct ScopedFd {
    int fd = -1;
    ~ScopedFd() { if (fd >= 0) ::close(fd); }
};

} // namespace

uint32_t sweep_session_temp_files(const char* session_dir) {
    if (!session_dir || !*session_dir) return 0;
    DIR* dp = ::opendir(session_dir);
    if (!dp) return 0;
    const int dfd = ::dirfd(dp);
    uint32_t removed = 0;
    while (struct dirent* de = ::readdir(dp)) {
        pid_t pid = 0;
        if (!parse_session_temp_name(de->d_name, &pid)) continue;
        if (pid != ::getpid() && (::kill(pid, 0) == 0 || errno != ESRCH)) continue;
        // Pids do not identify a process across containers; the writer's lock does.
        ScopedFd f{::openat(dfd, de->d_name, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)};
        struct stat st{};
        if (f.fd < 0 || ::fstat(f.fd, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        if (::flock(f.fd, LOCK_EX | LOCK_NB) != 0) continue;
        if (::unlinkat(dfd, de->d_name, 0) == 0) ++removed;
    }
    ::closedir(dp);
    return removed;
}

void compute_session_manifest_sha256(const SessionManifest& m, const int32_t* tokens, uint8_t out[32]) {
    Sha256State s;
    s.init();
    s.update(&m, offsetof(SessionManifest, manifest_sha256));
    if (tokens && m.num_tokens > 0) {
        s.update(tokens, static_cast<size_t>(m.num_tokens) * sizeof(int32_t));
    }
    s.finish(out);
}

bool verify_file_sha256(DirectIoRing& ring, DirectIoFile& file, uint64_t expected_bytes, const uint8_t expected_sha256[32]) {
    if (!file.is_open() || file.logical_size() != expected_bytes) return false;
    Sha256State sha;
    sha.init();
    if (expected_bytes > 0) {
        // Double-buffered async reads directly into fixed_slab_[0..1] (offset is always 1 MiB-aligned,
        // so op.lead == 0 -> zero memmove and zero heap buffer, overlapping read N+1 with SHA-256 of N).
        DirectIoAsyncRead ops[2]{};
        uint64_t off = 0;
        uint32_t c0 = static_cast<uint32_t>(std::min<uint64_t>(expected_bytes, kDirectIoFixedChunkBytes));
        if (!ring.begin_read(file, 0U, 0ULL, c0, &ops[0])) return false;
        off += c0;
        uint32_t cur = 0U;
        while (ops[cur].active) {
            const uint32_t nxt = cur ^ 1U;
            if (off < expected_bytes) {
                const uint32_t cn = static_cast<uint32_t>(std::min<uint64_t>(expected_bytes - off, kDirectIoFixedChunkBytes));
                if (!ring.begin_read(file, nxt, off, cn, &ops[nxt])) {
                    (void)ring.finish_read(file, ops[cur], ring.fixed_slab(cur));
                    return false;
                }
                off += cn;
            }
            const uint32_t clen = ops[cur].len;
            if (!ring.finish_read(file, ops[cur], ring.fixed_slab(cur))) {
                if (ops[nxt].active) (void)ring.finish_read(file, ops[nxt], ring.fixed_slab(nxt));
                return false;
            }
            sha.update(ring.fixed_slab(cur), clen);
            cur = nxt;
        }
    }
    uint8_t got[32]{};
    sha.finish(got);
    return std::memcmp(got, expected_sha256, 32) == 0;
}

bool save_session_atomic(
    DirectIoRing& ring,
    const char* session_dir,
    uint32_t slot,
    const SessionManifest& meta_in,
    const int32_t* tokens,
    const uint8_t* global_kv,
    const uint8_t* const* ckpt_ptrs,
    uint8_t out_data_sha256[32],
    std::string* out_data_path) {
    if (!session_dir || !*session_dir || !tokens || !global_kv || meta_in.num_tokens == 0 || meta_in.global_kv_bytes == 0) {
        return false;
    }
    if (!ensure_directory(session_dir)) return false;
    sweep_session_dir_once(session_dir);

    char manifest_path[1024], new_data_path[1024];
    char tmp_data[1088], tmp_manifest[1088];
    if (!format_session_manifest_path(session_dir, slot, manifest_path, sizeof(manifest_path))) return false;

    uint64_t prev_gen = 0;
    const bool has_prev = read_existing_manifest_generation(manifest_path, &prev_gen);
    const uint64_t new_gen = std::max<uint64_t>(has_prev ? (prev_gen + 1ULL) : 1ULL,
                                                meta_in.data_generation > prev_gen ? meta_in.data_generation : 1ULL);
    if (!format_session_data_path(session_dir, slot, new_gen, new_data_path, sizeof(new_data_path))) return false;

    const unsigned long pid = static_cast<unsigned long>(::getpid());
    const int td_n = std::snprintf(tmp_data, sizeof(tmp_data), "%s/.session_%u_%llu.data.tmp.%lu",
                                   session_dir, slot, static_cast<unsigned long long>(new_gen), pid);
    const int tm_n = std::snprintf(tmp_manifest, sizeof(tmp_manifest), "%s/.session_%u_%llu.manifest.tmp.%lu",
                                   session_dir, slot, static_cast<unsigned long long>(new_gen), pid);
    if (td_n <= 0 || static_cast<size_t>(td_n) >= sizeof(tmp_data) ||
        tm_n <= 0 || static_cast<size_t>(tm_n) >= sizeof(tmp_manifest)) {
        return false;
    }

    // 1. Write data payload (global_kv + valid checkpoints) to a generation-tagged temp file via
    //    DirectIoFile + DirectIoRing, hashing chunks inline during pwrite_exact (single DRAM pass).
    DirectIoFile df;
    if (!df.open(tmp_data, false, true, true, 0600)) return false;
    // Marks the file as in use (see sweep_session_temp_files) until it has its final name.
    (void)::flock(df.fd(), LOCK_EX | LOCK_NB);
    const ScopedFd data_lock{::fcntl(df.fd(), F_DUPFD_CLOEXEC, 0)};

    Sha256State data_sha;
    data_sha.init();
    uint64_t off = 0;
    if (!ring.pwrite_exact(df, global_kv, static_cast<size_t>(meta_in.global_kv_bytes), off, &data_sha)) {
        df.close();
        (void)::unlink(tmp_data);
        return false;
    }
    off += meta_in.global_kv_bytes;

    for (size_t c = 0; c < kSessionCheckpointSlots; ++c) {
        if (!meta_in.checkpoint_valid[c]) continue;
        if (!ckpt_ptrs || !ckpt_ptrs[c] || meta_in.local_state_bytes == 0) {
            df.close();
            (void)::unlink(tmp_data);
            return false;
        }
        if (!ring.pwrite_exact(df, ckpt_ptrs[c], static_cast<size_t>(meta_in.local_state_bytes), off, &data_sha)) {
            df.close();
            (void)::unlink(tmp_data);
            return false;
        }
        off += meta_in.local_state_bytes;
    }

    if (!df.fdatasync()) {
        df.close();
        (void)::unlink(tmp_data);
        return false;
    }
    df.drop_cache();
    df.close();

    // 2. Build manifest referencing new_gen with data_sha256 and manifest_sha256
    SessionManifest m = meta_in;
    std::memcpy(m.magic, kSessionMagic, sizeof(kSessionMagic));
    m.version = kSessionManifestVersion;
    m.checkpoint_count = kSessionCheckpointSlots;
    m.data_generation = new_gen;
    m.data_total_bytes = off;
    data_sha.finish(m.data_sha256);
    if (out_data_sha256) std::memcpy(out_data_sha256, m.data_sha256, 32);
    compute_session_manifest_sha256(m, tokens, m.manifest_sha256);

    // 3. Write manifest to temp file + fsync
    const int mfd = ::open(tmp_manifest, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (mfd < 0) {
        (void)::unlink(tmp_data);
        return false;
    }
    (void)::flock(mfd, LOCK_EX | LOCK_NB);
    const ScopedFd manifest_lock{mfd};
    const size_t tok_bytes = static_cast<size_t>(m.num_tokens) * sizeof(int32_t);
    const bool m_ok =
        pwrite_buffered_exact(mfd, reinterpret_cast<const uint8_t*>(&m), sizeof(m), 0, false) &&
        pwrite_buffered_exact(mfd, reinterpret_cast<const uint8_t*>(tokens), tok_bytes, sizeof(m), false) &&
        fsync_fd(mfd);
    if (!m_ok) {
        (void)::unlink(tmp_manifest);
        (void)::unlink(tmp_data);
        return false;
    }

    // 4. Move new data file into its generation-tagged name (never overwrites live data file),
    //    fsync the directory so the data entry is durable before the manifest points to it,
    //    then atomically rename tmp_manifest -> manifest_path as the sole commit point.
    if (::rename(tmp_data, new_data_path) != 0) {
        (void)::unlink(tmp_manifest);
        (void)::unlink(tmp_data);
        return false;
    }
    if (!fsync_directory(session_dir)) {
        (void)::unlink(tmp_manifest);
        (void)::unlink(new_data_path);
        return false;
    }
    if (::rename(tmp_manifest, manifest_path) != 0) {
        (void)::unlink(tmp_manifest);
        (void)::unlink(new_data_path);
        return false;
    }
    if (!fsync_directory(session_dir)) {
        return false;
    }

    // 5. Unlink superseded data file now that the new manifest is durably committed.
    if (has_prev && prev_gen != new_gen) {
        char old_data_path[1024];
        if (format_session_data_path(session_dir, slot, prev_gen, old_data_path, sizeof(old_data_path))) {
            (void)::unlink(old_data_path);
        }
    }
    if (out_data_path) *out_data_path = new_data_path;
    return true;
}

bool load_and_verify_session(
    DirectIoRing& ring,
    const char* session_dir,
    uint32_t slot,
    const SessionExpectedMeta& expected,
    uint64_t expected_global_kv_bytes,
    SessionManifest* out_manifest,
    std::vector<int32_t>* out_tokens,
    DirectIoFile* out_data_file,
    std::string* out_err,
    uint64_t* out_matched_adapter_uid) {
    auto fail = [&](const char* reason) -> bool {
        if (out_err) *out_err = reason;
        return false;
    };
    if (!session_dir || !*session_dir || !out_manifest || !out_tokens || !out_data_file) {
        return fail("invalid arguments");
    }
    sweep_session_dir_once(session_dir);

    char manifest_path[1024];
    if (!format_session_manifest_path(session_dir, slot, manifest_path, sizeof(manifest_path))) {
        return fail("manifest path too long");
    }

    const int mfd = ::open(manifest_path, O_RDONLY | O_CLOEXEC);
    if (mfd < 0) return fail("manifest not found");

    struct stat mst{};
    if (::fstat(mfd, &mst) != 0 || mst.st_size < static_cast<off_t>(sizeof(SessionManifest))) {
        ::close(mfd);
        return fail("manifest truncated");
    }

    SessionManifest m{};
    if (!pread_buffered_exact(mfd, reinterpret_cast<uint8_t*>(&m), sizeof(m), 0, false)) {
        ::close(mfd);
        return fail("manifest read error");
    }
    if (std::memcmp(m.magic, kSessionMagic, sizeof(kSessionMagic)) != 0) {
        ::close(mfd);
        return fail("manifest magic mismatch");
    }
    if (m.version != kSessionManifestVersion) {
        ::close(mfd);
        return fail("manifest version mismatch");
    }
    if (m.checkpoint_count != kSessionCheckpointSlots) {
        ::close(mfd);
        return fail("manifest checkpoint_count mismatch");
    }
    if (m.num_tokens < expected.min_tokens ||
        (expected.context_tokens_max > 0 && m.num_tokens > expected.context_tokens_max)) {
        ::close(mfd);
        return fail("manifest num_tokens out of range");
    }

    const uint64_t expected_msize = sizeof(SessionManifest) + static_cast<uint64_t>(m.num_tokens) * sizeof(int32_t);
    if (static_cast<uint64_t>(mst.st_size) != expected_msize) {
        ::close(mfd);
        return fail("manifest file size mismatch");
    }

    std::vector<int32_t> tokens(m.num_tokens);
    if (!pread_buffered_exact(mfd, reinterpret_cast<uint8_t*>(tokens.data()),
                              static_cast<size_t>(m.num_tokens) * sizeof(int32_t), sizeof(m), false)) {
        ::close(mfd);
        return fail("manifest tokens read error");
    }
    ::close(mfd);

    // Verify manifest SHA-256
    uint8_t got_msha[32]{};
    compute_session_manifest_sha256(m, tokens.data(), got_msha);
    if (std::memcmp(got_msha, m.manifest_sha256, 32) != 0) {
        return fail("manifest checksum mismatch");
    }

    // Verify metadata compatibility (fail-closed)
    if (m.kv_format != expected.kv_format) {
        return fail("kv_format mismatch");
    }
    if ((m.has_dspark != 0) != expected.has_dspark) {
        return fail("dspark configuration mismatch");
    }
    if (m.local_state_bytes != expected.local_state_bytes) {
        return fail("local_state_bytes mismatch");
    }
    if (expected.model_id.empty()) {
        return fail("expected model_id is empty");
    }
    {
        // Ensure null termination within fixed array and non-empty exact match
        const size_t mlen = ::strnlen(m.model_id, kSessionModelIdBytes);
        if (mlen == 0 || mlen == kSessionModelIdBytes ||
            std::string_view(m.model_id, mlen) != expected.model_id) {
            return fail("model_id mismatch");
        }
    }

    // Verify LoRA adapter identity (fail-closed across restarts: never trust process-local adapter_uid)
    uint64_t matched_uid = 0;
    if (m.has_adapter != 0) {
        if (!expected.allow_nonzero_adapter) {
            return fail("nonzero adapter when LoRA is disabled");
        }
        const size_t alen = ::strnlen(m.adapter_name, kSessionAdapterNameBytes);
        bool fp_nonzero = false;
        for (size_t i = 0; i < 32; ++i) {
            if (m.adapter_fingerprint[i] != 0) { fp_nonzero = true; break; }
        }
        if (alen == 0 || alen == kSessionAdapterNameBytes || !fp_nonzero) {
            return fail("missing adapter identity in manifest");
        }
        const std::string_view m_aname(m.adapter_name, alen);
        bool found = false;
        for (size_t i = 0; i < expected.loaded_adapter_count; ++i) {
            const SessionAdapterIdentity& cand = expected.loaded_adapters[i];
            if (cand.fingerprint && cand.name == m_aname &&
                std::memcmp(cand.fingerprint, m.adapter_fingerprint, 32) == 0) {
                matched_uid = cand.live_uid;
                found = true;
                break;
            }
        }
        if (!found) {
            return fail("adapter identity mismatch or not loaded");
        }
        if (expected.check_adapter_uid && matched_uid != expected.expected_adapter_uid) {
            return fail("adapter_uid mismatch");
        }
    } else {
        if (m.adapter_uid != 0) {
            return fail("inconsistent adapter metadata");
        }
        if (expected.check_adapter_uid && expected.expected_adapter_uid != 0) {
            return fail("adapter_uid mismatch");
        }
    }

    if (expected_global_kv_bytes > 0 && m.global_kv_bytes != expected_global_kv_bytes) {
        return fail("global_kv_bytes mismatch");
    }

    uint64_t valid_ckpts = 0;
    for (size_t c = 0; c < kSessionCheckpointSlots; ++c) {
        if (m.checkpoint_valid[c]) ++valid_ckpts;
    }
    if (m.data_total_bytes != m.global_kv_bytes + valid_ckpts * m.local_state_bytes) {
        return fail("data_total_bytes inconsistent with manifest");
    }

    // Open and verify generation-tagged data file SHA-256
    char data_path[1024];
    if (!format_session_data_path(session_dir, slot, m.data_generation, data_path, sizeof(data_path))) {
        return fail("data path too long");
    }
    DirectIoFile df;
    if (!df.open(data_path, true, false, true, 0600)) {
        return fail("data file missing or unreadable");
    }
    if (df.logical_size() != m.data_total_bytes) {
        df.close();
        return fail("data file size mismatch");
    }
    if (!verify_file_sha256(ring, df, m.data_total_bytes, m.data_sha256)) {
        df.close();
        return fail("data file checksum mismatch");
    }
    df.drop_cache();

    *out_manifest = m;
    *out_tokens = std::move(tokens);
    *out_data_file = std::move(df);
    if (out_matched_adapter_uid) *out_matched_adapter_uid = matched_uid;
    return true;
}

bool remove_session_files(const char* session_dir, uint32_t slot) {
    if (!session_dir || !*session_dir) return false;
    char manifest_path[1024];
    if (!format_session_manifest_path(session_dir, slot, manifest_path, sizeof(manifest_path))) return false;

    uint64_t gen = 0;
    const bool has_gen = read_existing_manifest_generation(manifest_path, &gen);
    const int r1 = ::unlink(manifest_path);
    bool ok = (r1 == 0 || errno == ENOENT);

    if (has_gen) {
        char data_path[1024];
        if (!format_session_data_path(session_dir, slot, gen, data_path, sizeof(data_path))) {
            ok = false;
        } else {
            const int r2 = ::unlink(data_path);
            ok = ok && (r2 == 0 || errno == ENOENT);
        }
    }

    // Also unlink any legacy or orphan generation-tagged data files for this slot
    char legacy_data[1024];
    if (!format_session_data_path(session_dir, slot, 0, legacy_data, sizeof(legacy_data))) {
        ok = false;
    } else {
        const int r_leg = ::unlink(legacy_data);
        ok = ok && (r_leg == 0 || errno == ENOENT);
    }

    char prefix[64];
    const int plen = std::snprintf(prefix, sizeof(prefix), "session_%u_", slot);
    if (plen > 0 && static_cast<size_t>(plen) < sizeof(prefix)) {
        if (DIR* dp = ::opendir(session_dir)) {
            while (struct dirent* de = ::readdir(dp)) {
                const std::string_view name(de->d_name);
                if (name.size() > static_cast<size_t>(plen) + 5 &&
                    name.compare(0, static_cast<size_t>(plen), prefix) == 0 &&
                    name.compare(name.size() - 5, 5, ".data") == 0) {
                    char full[1024];
                    const int n = std::snprintf(full, sizeof(full), "%s/%s", session_dir, de->d_name);
                    if (n > 0 && static_cast<size_t>(n) < sizeof(full)) {
                        const int rc = ::unlink(full);
                        ok = ok && (rc == 0 || errno == ENOENT);
                    }
                }
            }
            ::closedir(dp);
        }
    }
    return ok;
}

} // namespace squid
