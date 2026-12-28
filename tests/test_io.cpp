// SHA-256 implementations, io_uring error handling, and cleanup of interrupted session saves.
#include "direct_io_uring.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

static std::string sha_hex(const uint8_t d[32]) {
    char out[65];
    for (int i = 0; i < 32; ++i) std::snprintf(out + 2 * i, 3, "%02x", d[i]);
    return out;
}
static std::string sha(const std::string& s) {
    uint8_t d[32];
    squid::sha256_bytes(s.data(), s.size(), d);
    return sha_hex(d);
}

static void test_sha256() {
    const std::string native = squid::sha256_implementation();
    for (const bool scalar : {true, false}) {
        squid::sha256_force_scalar_for_test(scalar);
        CHECK(sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        CHECK(sha("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
        CHECK(sha("abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu") ==
              "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
        CHECK(sha(std::string(1000000, 'a')) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
    }
    // The two agree at every length around the block size, however the input is split and aligned.
    std::vector<uint8_t> data(4200);
    uint32_t x = 1;
    for (auto& b : data) { x = x * 1664525u + 1013904223u; b = static_cast<uint8_t>(x >> 24); }
    for (size_t len = 0; len < 4100; len += (len < 300 ? 1 : 97)) {
        uint8_t want[32], got[32];
        squid::sha256_force_scalar_for_test(true);
        squid::sha256_bytes(data.data() + 1, len, want);
        squid::sha256_force_scalar_for_test(false);
        squid::sha256_bytes(data.data() + 1, len, got);
        CHECK(!std::memcmp(want, got, 32));
        for (const size_t step : {1, 7, 63, 64, 65, 200}) {
            squid::Sha256State s;
            s.init();
            for (size_t off = 0; off < len; off += step) s.update(data.data() + 1 + off, std::min(step, len - off));
            s.finish(got);
            CHECK(!std::memcmp(want, got, 32));
        }
    }
    std::vector<uint8_t> big(64u << 20, 7);
    double mbs[2];
    for (int hw = 0; hw < 2; ++hw) {
        squid::sha256_force_scalar_for_test(hw == 0);
        uint8_t d[32];
        const auto t0 = std::chrono::steady_clock::now();
        squid::sha256_bytes(big.data(), big.size(), d);
        mbs[hw] = static_cast<double>(big.size()) / 1e6 / std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    printf("[test_io] sha256: scalar %.0f MB/s, %s %.0f MB/s\n", mbs[0], native.c_str(), mbs[1]);
}

static std::string make_dir() {
    char tmpl[] = "/tmp/squid_test_io_XXXXXX";
    CHECK(::mkdtemp(tmpl) != nullptr);
    return tmpl;
}
static bool exists(const std::string& p) { struct stat st{}; return ::lstat(p.c_str(), &st) == 0; }
static void touch(const std::string& p) {
    const int fd = ::open(p.c_str(), O_CREAT | O_WRONLY, 0600);
    CHECK(fd >= 0);
    ::close(fd);
}

static void test_ring_errors() {
    const std::string dir = make_dir(), path = dir + "/data";
    std::vector<uint8_t> want(3 * 1024 * 1024 + 777), got(want.size());
    for (size_t i = 0; i < want.size(); ++i) want[i] = static_cast<uint8_t>(i * 31 + (i >> 12));
    {
        squid::DirectIoRing ring;
        CHECK(ring.init(true));
        if (!ring.iouring_active()) { printf("[test_io] io_uring unavailable here; ring error tests skipped\n"); ::rmdir(dir.c_str()); return; }
        squid::DirectIoFile f;
        CHECK(f.open(path.c_str(), false, true));
        // Transient errors are retried on the ring; persistent ones move to pwrite without losing data.
        ring.set_test_enter_error(EAGAIN, 3);
        CHECK(ring.pwrite_exact(f, want.data(), 1 << 20, 0));
        CHECK(ring.iouring_active());
        ring.set_test_enter_error(EIO, 1);
        CHECK(ring.pwrite_exact(f, want.data() + (1 << 20), want.size() - (1 << 20), 1 << 20));
        CHECK(!ring.iouring_active());
        CHECK(f.fdatasync());
    }
    for (const int err : {EBUSY, EIO}) {
        squid::DirectIoRing ring;
        CHECK(ring.init(true));
        squid::DirectIoFile f;
        CHECK(f.open(path.c_str(), true, false));
        // One read is in flight when the next submission fails: both still deliver their data.
        squid::DirectIoAsyncRead a, b;
        CHECK(ring.begin_read(f, 0, 0, 1 << 20, &a));
        ring.set_test_enter_error(err, 2);
        CHECK(ring.begin_read(f, 1, 1 << 20, 1 << 20, &b));
        ring.set_test_enter_error(0, 0);
        CHECK(ring.iouring_active() == (err == EBUSY));
        CHECK(ring.finish_read(f, a, got.data()) && ring.finish_read(f, b, got.data() + (1 << 20)));
        CHECK(!std::memcmp(got.data(), want.data(), 2 << 20));
        std::fill(got.begin(), got.end(), uint8_t{0});
        CHECK(ring.pread_exact(f, got.data(), got.size(), 0) && got == want);
    }
    {
        // A read that never completes keeps its buffer: the slab it targets must not be reused.
        squid::DirectIoRing ring;
        CHECK(ring.init(true));
        int p[2];
        CHECK(::pipe(p) == 0);
        squid::DirectIoFile f;
        CHECK(f.adopt_fd(p[0], true, false));
        f.set_logical_size(4096);
        squid::DirectIoAsyncRead op;
        CHECK(ring.begin_read(f, 0, 0, 4096, &op));
        const uint8_t* slab = ring.fixed_slab(0);
        ring.force_fallback_for_test();
        CHECK(ring.fixed_slab(0) != slab);
        CHECK(!ring.finish_read(f, op, got.data()));
        ::close(p[1]);
    }
    ::unlink(path.c_str());
    ::rmdir(dir.c_str());
}

static bool save(squid::DirectIoRing& ring, const std::string& dir, uint32_t slot) {
    std::vector<int32_t> tokens(16, 5);
    std::vector<uint8_t> kv(8192, 9);
    squid::SessionManifest m{};
    m.num_tokens = 16;
    m.global_kv_bytes = kv.size();
    std::snprintf(m.model_id, sizeof(m.model_id), "test");
    const uint8_t* ckpt[squid::kSessionCheckpointSlots]{};
    return squid::save_session_atomic(ring, dir.c_str(), slot, m, tokens.data(), kv.data(), ckpt);
}

static void test_sweep() {
    const std::string dir = make_dir();
    const pid_t dead = ::fork();
    if (dead == 0) ::_exit(0);
    CHECK(::waitpid(dead, nullptr, 0) == dead);
    int hold[2];
    CHECK(::pipe(hold) == 0);
    const pid_t live = ::fork();
    if (live == 0) { char c; ::close(hold[1]); (void)!::read(hold[0], &c, 1); ::_exit(0); }
    ::close(hold[0]);

    const std::string d = std::to_string(dead), me = std::to_string(::getpid());
    const std::vector<std::string> gone = {".session_0_7.data.tmp." + d, ".session_31_12.manifest.tmp." + d, ".session_2_1.data.tmp." + me};
    std::vector<std::string> kept = {
        ".session_0_8.data.tmp." + std::to_string(live), "session_9_3.data", "session_9.manifest", ".session_0_7.data.tmp." + d + "x",
        ".session_0_7.data.tmp.", ".session_a_7.data.tmp." + d, "session_0_7.data.tmp." + d, ".session_0_7.other.tmp." + d, "notes.txt"};
    for (const auto& f : gone) touch(dir + "/" + f);
    for (const auto& f : kept) touch(dir + "/" + f);
    const std::string link = ".session_5_5.data.tmp." + d, locked = ".session_6_6.data.tmp." + d;
    CHECK(::symlink("notes.txt", (dir + "/" + link).c_str()) == 0);
    touch(dir + "/" + locked);
    const int lfd = ::open((dir + "/" + locked).c_str(), O_RDONLY);
    CHECK(lfd >= 0 && ::flock(lfd, LOCK_EX) == 0);
    kept.push_back(link);
    kept.push_back(locked);

    // The first save in a directory sweeps it.
    squid::DirectIoRing ring;
    CHECK(ring.init(true));
    CHECK(save(ring, dir, 1));
    for (const auto& f : gone) CHECK(!exists(dir + "/" + f));
    for (const auto& f : kept) CHECK(exists(dir + "/" + f));
    CHECK(exists(dir + "/session_1.manifest") && exists(dir + "/session_1_1.data"));
    ::close(lfd);
    CHECK(squid::sweep_session_temp_files(dir.c_str()) == 1);
    CHECK(!exists(dir + "/" + locked));
    CHECK(save(ring, dir, 1) && exists(dir + "/session_1_2.data") && !exists(dir + "/session_1_1.data"));

    ::close(hold[1]);
    CHECK(::waitpid(live, nullptr, 0) == live);
    CHECK(squid::remove_session_files(dir.c_str(), 1));
    kept.pop_back();
    for (const auto& f : kept) CHECK(::unlink((dir + "/" + f).c_str()) == 0);
    CHECK(::rmdir(dir.c_str()) == 0);
}

int main() {
    test_sha256();
    test_ring_errors();
    test_sweep();
    printf("[test_io] all passed\n");
}
