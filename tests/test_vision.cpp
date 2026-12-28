// Image preprocessing without a GPU: antialiased downscale, EXIF orientation, download limits.
#include "vision.hpp"
#include "tiger.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "%s:%d: failed: %s\n", __FILE__, __LINE__, #x); std::abort(); } } while (0)

// Replaces libc's resolver, for libcurl too: "slow.*" takes 5 s, anything else is `g_resolve_to`.
static const char* g_resolve_to = "127.0.0.1";
extern "C" int getaddrinfo(const char* node, const char* service, const struct addrinfo* hints, struct addrinfo** res) {
    if (std::strncmp(node, "slow", 4) == 0) ::sleep(5);
    const int family = std::strchr(g_resolve_to, ':') ? AF_INET6 : AF_INET;
    if (hints && hints->ai_family != AF_UNSPEC && hints->ai_family != family) return EAI_NONAME;
    struct Result { struct addrinfo ai; union { sockaddr_in v4; sockaddr_in6 v6; } sa; };
    auto* r = static_cast<Result*>(std::calloc(1, sizeof(Result)));
    const uint16_t port = htons(static_cast<uint16_t>(service ? std::atoi(service) : 0));
    if (family == AF_INET) {
        r->sa.v4.sin_family = AF_INET; r->sa.v4.sin_port = port;
        ::inet_pton(AF_INET, g_resolve_to, &r->sa.v4.sin_addr);
        r->ai.ai_addrlen = sizeof(sockaddr_in);
    } else {
        r->sa.v6.sin6_family = AF_INET6; r->sa.v6.sin6_port = port;
        ::inet_pton(AF_INET6, g_resolve_to, &r->sa.v6.sin6_addr);
        r->ai.ai_addrlen = sizeof(sockaddr_in6);
    }
    r->ai.ai_family = family;
    r->ai.ai_socktype = SOCK_STREAM;
    r->ai.ai_addr = reinterpret_cast<sockaddr*>(&r->sa);
    *res = &r->ai;
    return 0;
}
extern "C" void freeaddrinfo(struct addrinfo* ai) { std::free(ai); }

static float bf16(__nv_bfloat16 v) {
    uint16_t bits;
    std::memcpy(&bits, &v, 2);
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
// Channel c of pixel (x, y), back on the 0..255 scale.
static float pixel(const squid::PreprocessedImage& im, int x, int y, int c) {
    const int tile = squid::VIS_TILE_SIZE, ps = squid::VIS_PATCH_SIZE;
    const int patch = ((y / tile) * im.grid_cols + x / tile) * 4 + (y % tile / ps) * 2 + x % tile / ps;
    return (bf16(im.patches[static_cast<size_t>(patch) * squid::VIS_PATCH_DIM + static_cast<size_t>((y % ps * ps + x % ps) * 3 + c)]) + 1.0f) * 127.5f;
}

static std::vector<uint8_t> pnm(int w, int h, int channels, uint8_t (*f)(int x, int y, int c)) {
    const std::string head = (channels == 1 ? "P5\n" : "P6\n") + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    std::vector<uint8_t> out(head.begin(), head.end());
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) for (int c = 0; c < channels; ++c) out.push_back(f(x, y, c));
    return out;
}

static void test_downscale() {
    // Detail too fine for the output averages out instead of aliasing into bands.
    struct { int size; float flat; uint8_t (*f)(int, int, int); } cases[] = {
        {5600, 127.5f, [](int x, int, int) -> uint8_t { return static_cast<uint8_t>(x % 2 * 255); }},
        {5600, 85.0f, [](int, int y, int) -> uint8_t { return static_cast<uint8_t>((y % 3 == 0) * 255); }},
        {5600, 127.5f, [](int x, int y, int) -> uint8_t { return static_cast<uint8_t>((x + y) % 2 * 255); }},
    };
    squid::PreprocessedImage im;
    for (const auto& t : cases) {
        const std::vector<uint8_t> f = pnm(t.size, t.size, 1, t.f);
        const auto t0 = std::chrono::steady_clock::now();
        CHECK(squid::preprocess_image_bytes(f.data(), f.size(), im));
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        CHECK(im.num_tokens <= squid::VIS_MAX_TOKENS_PER_IMG && im.num_tokens > squid::VIS_MAX_TOKENS_PER_IMG * 9 / 10);
        float worst = 0.0f;
        for (int y = 100; y < 400; ++y) for (int x = 100; x < 400; ++x) worst = std::max(worst, std::abs(pixel(im, x, y, 0) - t.flat));
        printf("[test_vision] 31 MP downscale: %.0f ms, worst deviation from flat %.1f / 255\n", ms, worst);
        CHECK(worst < 30.0f);
        im.deinit();
    }
    // Position is preserved: a horizontal ramp stays one.
    std::vector<uint8_t> f = pnm(6400, 4000, 1, [](int x, int, int) -> uint8_t { return static_cast<uint8_t>(x / 25); });
    CHECK(squid::preprocess_image_bytes(f.data(), f.size(), im));
    const int w = static_cast<int>(6400 * std::sqrt(4096.0 / 16000.0));
    for (int x = 20; x < w - 20; x += 50) CHECK(std::abs(pixel(im, x, 700, 1) - 256.0f * static_cast<float>(x) / static_cast<float>(w)) < 3.0f);
    im.deinit();
    // At or under the limit pixels are untouched.
    f = pnm(41, 39, 3, [](int x, int y, int c) -> uint8_t { return static_cast<uint8_t>(x * 5 + y + c); });
    CHECK(squid::preprocess_image_bytes(f.data(), f.size(), im) && im.grid_cols == 2 && im.grid_rows == 1);
    CHECK(std::abs(pixel(im, 40, 38, 2) - 240.0f) < 1.0f && std::abs(pixel(im, 41, 0, 0) + 1.0f) < 1.0f);
    im.deinit();
}

// 80x40 JPEG: left half red with a green top-left corner, right half blue. Byte 40 is the EXIF orientation tag.
static const char kJpeg[] =
    "/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/2wBDAA0JCgsKCA0LCgsODg0PEyAVExISEyccHhcgLikx"
    "MC4pLSwzOko+MzZGNywtQFdBRkxOUlNSMj5aYVpQYEpRUk//2wBDAQ4ODhMREyYVFSZPNS01T09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09PT09P"
    "T09PT09PT09PT09PT0//wAARCAAoAFADASIAAhEBAxEB/8QAFwABAQEBAAAAAAAAAAAAAAAAAAUEBv/EABQQAQAAAAAAAAAAAAAAAAAAAAD/xAAYAQEBAQEB"
    "AAAAAAAAAAAAAAAGAAcFCP/EABkRAQADAQEAAAAAAAAAAAAAAAAGQ4LBwv/aAAwDAQACEQMRAD8A3AB4E5EB13oYQl1CMYndn0KSarXAAxFQBJdAY61UASEJ"
    "dQjGJ3Z9Ckmq1wAMRUASXQGOtVAEhCAxid2fQpJqtcADEVAEn//Z";

static void test_orientation() {
    std::vector<uint8_t> jpg;
    uint32_t acc = 0;
    int bits = 0;
    for (const char* p = kJpeg; *p && *p != '='; ++p) {
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        acc = acc << 6 | static_cast<uint32_t>(std::strchr(a, *p) - a);
        if ((bits += 6) >= 8) jpg.push_back(static_cast<uint8_t>(acc >> (bits -= 8)));
    }
    CHECK(jpg.size() == 399 && jpg[40] == 0x01 && jpg[41] == 0x12 && jpg[49] == 6);
    // Corners (top-left, top-right, bottom-left, bottom-right) as PIL's ImageOps.exif_transpose gives them.
    const char* want[9] = {"GBRB", "GBRB", "BGBR", "BRBG", "RBGB", "GRBB", "RGBB", "BBRG", "BBGR"};
    for (int o = 0; o <= 8; ++o) {
        jpg[49] = static_cast<uint8_t>(o);
        squid::PreprocessedImage im;
        CHECK(squid::preprocess_image_bytes(jpg.data(), jpg.size(), im));
        const int w = im.grid_cols * 40, h = im.grid_rows * 40;
        CHECK((o >= 5) ? (w == 40 && h == 80) : (w == 80 && h == 40));
        std::string got;
        for (const auto& [x, y] : {std::pair{4, 4}, {w - 5, 4}, {4, h - 5}, {w - 5, h - 5}}) {
            const float r = pixel(im, x, y, 0), g = pixel(im, x, y, 1), b = pixel(im, x, y, 2);
            got.push_back(r > g && r > b ? 'R' : g > b ? 'G' : 'B');
        }
        CHECK(got == want[o]);
        im.deinit();
    }
    // Damaged headers are ignored or rejected, never read out of bounds (run under ASan).
    for (size_t cut = 0; cut < 80; ++cut) {
        for (const uint8_t v : {0x00, 0x7F, 0xFF}) {
            std::vector<uint8_t> bad(jpg.begin(), jpg.end());
            bad[cut] = v;
            squid::PreprocessedImage im;
            (void)squid::preprocess_image_bytes(bad.data(), bad.size(), im);
            im.deinit();
            bad.resize(cut + 1);
            (void)squid::preprocess_image_bytes(bad.data(), bad.size(), im);
            im.deinit();
        }
    }
}

static double ms_since(uint64_t t0) { return static_cast<double>(squid::clock_monotonic_ns() - t0) / 1e6; }

static void test_download() {
    squid::PreprocessedImage im;
    // Slow DNS ends at the deadline, which several images can share; once it has passed nothing starts.
    uint64_t t0 = squid::clock_monotonic_ns();
    const uint64_t deadline = t0 + 400000000ULL;
    for (int i = 0; i < 5; ++i) CHECK(!squid::preprocess_image_source("http://slow.example/a.png", im, deadline));
    printf("[test_vision] 5 images behind a 5 s resolver, 400 ms deadline: %.0f ms\n", ms_since(t0));
    CHECK(ms_since(t0) > 350.0 && ms_since(t0) < 1500.0);
    CHECK(!squid::preprocess_image_source("data:image/png;base64,AAAA", im, uint64_t{1}));
    CHECK(!squid::preprocess_image_source("/etc/hostname", im, uint64_t{0}) && !squid::preprocess_image_source("file:///etc/hostname", im, uint64_t{0}));
    const std::string uri = "data:image/jpeg;base64," + std::string(kJpeg);
    CHECK(squid::preprocess_image_source(uri, im, uint64_t{squid::clock_monotonic_ns() + 10000000000ULL}) && im.num_tokens == 2);
    im.deinit();
    CHECK(squid::preprocess_image_source(uri, im, uint64_t{0}) && im.num_tokens == 2);
    im.deinit();

    // Names and literals that lead to private addresses are never connected to, with or without a proxy.
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    socklen_t len = sizeof(sa);
    CHECK(::bind(lfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0 && ::listen(lfd, 8) == 0);
    CHECK(::getsockname(lfd, reinterpret_cast<sockaddr*>(&sa), &len) == 0);
    CHECK(::fcntl(lfd, F_SETFL, O_NONBLOCK) == 0);
    const std::string port = std::to_string(ntohs(sa.sin_port));
    for (const bool proxy : {false, true}) {
        if (proxy) ::setenv("http_proxy", ("http://127.0.0.1:" + port).c_str(), 1);
        for (const char* to : {"127.0.0.1", "::ffff:127.0.0.1"}) {
            g_resolve_to = to;
            for (const char* host : {"public.example", "127.0.0.1", "2130706433", "[::ffff:127.0.0.1]", "localhost", "user@127.0.0.1"}) {
                t0 = squid::clock_monotonic_ns();
                CHECK(!squid::preprocess_image_source("http://" + std::string(host) + ":" + port + "/a.png", im, uint64_t{t0 + 2000000000ULL}));
            }
        }
    }
    CHECK(::accept(lfd, nullptr, nullptr) < 0);
    ::close(lfd);
}

int main() {
    test_downscale();
    test_orientation();
    test_download();
    printf("[test_vision] all passed\n");
    std::fflush(stdout);
    ::_exit(0);  // a resolver thread may still be asleep
}
