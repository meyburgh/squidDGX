#include "vision.hpp"
#include "tiger.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wunused-value"
#endif
#include "stb_image.h"
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <arpa/inet.h>
#include <curl/curl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <webp/decode.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace squid {

void PreprocessedImage::deinit() {
    if (patches) {
        free_host(patches);
        patches = nullptr;
    }
    grid_rows = 0;
    grid_cols = 0;
    num_tokens = 0;
    num_patches = 0;
}

namespace {

constexpr size_t kMaxImageFileBytes = 32 * 1024 * 1024;
constexpr int kMaxImageDim = 16384;
constexpr uint64_t kMaxImagePixels = 32ULL * 1024 * 1024;

inline uint16_t float_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even (matches CUDA __float2bfloat16)
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

bool is_webp_header(const uint8_t* data, size_t len) {
    return len >= 12 &&
           data[0] == 'R' && data[1] == 'I' && data[2] == 'F' && data[3] == 'F' &&
           data[8] == 'W' && data[9] == 'E' && data[10] == 'B' && data[11] == 'P';
}

bool decode_base64(std::string_view in, uint8_t** out_buf, size_t* out_len) {
    static constexpr int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,62,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,63,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    const size_t max_out = (in.size() / 4) * 3 + 4;
    if (max_out > kMaxImageFileBytes) return false;
    auto* dst = static_cast<uint8_t*>(std::malloc(max_out));
    if (!dst) return false;
    size_t len = 0;
    uint32_t acc = 0;
    int bits = 0;
    for (char ch : in) {
        const int8_t v = kDec[static_cast<uint8_t>(ch)];
        if (v < 0) continue; // ignore whitespace and '=' padding
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            dst[len++] = static_cast<uint8_t>((acc >> bits) & 0xFFu);
        }
    }
    if (len == 0) {
        free_host(dst);
        return false;
    }
    *out_buf = dst;
    *out_len = len;
    return true;
}

bool is_blocked_ipv4(uint32_t ip) {
    if ((ip & 0xFF000000u) == 0x00000000u) return true; // 0.0.0.0/8
    if ((ip & 0xFF000000u) == 0x0A000000u) return true; // 10.0.0.0/8
    if ((ip & 0xFFC00000u) == 0x64400000u) return true; // 100.64.0.0/10 (CGNAT)
    if ((ip & 0xFF000000u) == 0x7F000000u) return true; // 127.0.0.0/8 (loopback)
    if ((ip & 0xFFFF0000u) == 0xA9FE0000u) return true; // 169.254.0.0/16 (link-local / metadata)
    if ((ip & 0xFFF00000u) == 0xAC100000u) return true; // 172.16.0.0/12
    if ((ip & 0xFFFF0000u) == 0xC0A80000u) return true; // 192.168.0.0/16
    if ((ip & 0xE0000000u) == 0xE0000000u) return true; // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved
    return false;
}

bool is_blocked_sockaddr(const struct sockaddr* sa) {
    if (!sa) return true;
    if (sa->sa_family == AF_INET) {
        const auto* sin = reinterpret_cast<const struct sockaddr_in*>(sa);
        return is_blocked_ipv4(ntohl(sin->sin_addr.s_addr));
    }
    if (sa->sa_family == AF_INET6) {
        const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(sa);
        const uint8_t* b = sin6->sin6_addr.s6_addr;
        // ::/96 (includes ::, ::1, and deprecated IPv4-compatible IPv6 addresses)
        bool top96_zero = true;
        for (int i = 0; i < 12; ++i) {
            if (b[i] != 0) { top96_zero = false; break; }
        }
        if (top96_zero) return true;
        if ((b[0] & 0xFEu) == 0xFCu) return true;                      // fc00::/7 (ULA)
        if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0x80u) return true;     // fe80::/10 (link-local)
        if (b[0] == 0xFEu && (b[1] & 0xC0u) == 0xC0u) return true;     // fec0::/10 (deprecated site-local)
        if (b[0] == 0xFFu) return true;                                // ff00::/8 (multicast)
        if (b[0] == 0x20u && b[1] == 0x02u) return true;               // 2002::/16 (6to4)
        if (b[0] == 0x20u && b[1] == 0x01u && b[2] == 0x00u && b[3] == 0x00u) return true; // 2001:0000::/32 (Teredo)
        if (b[0] == 0x01u && b[1] == 0x00u && b[2] == 0x00u && b[3] == 0x00u &&
            b[4] == 0x00u && b[5] == 0x00u && b[6] == 0x00u && b[7] == 0x00u) return true; // 100::/64 (RFC 6666 discard)
        // NAT64: 64:ff9b::/96 (RFC 6052) and 64:ff9b:1::/48 (RFC 8215)
        if (b[0] == 0x00u && b[1] == 0x64u && b[2] == 0xFFu && b[3] == 0x9Bu) {
            if (b[4] == 0x00u && b[5] == 0x01u) return true;           // 64:ff9b:1::/48
            bool nat64_wk = true;
            for (int i = 4; i < 12; ++i) {
                if (b[i] != 0) { nat64_wk = false; break; }
            }
            if (nat64_wk) return true;                                 // 64:ff9b::/96
        }
        // IPv4-translated IPv6 ::ffff:0:0:0/96 (RFC 2765)
        bool v4_translated = (b[8] == 0xFFu && b[9] == 0xFFu && b[10] == 0x00u && b[11] == 0x00u);
        for (int i = 0; i < 8 && v4_translated; ++i) {
            if (b[i] != 0) v4_translated = false;
        }
        if (v4_translated) return true;
        // IPv4-mapped IPv6 ::ffff:w.x.y.z
        bool v4_mapped = (b[10] == 0xFFu && b[11] == 0xFFu);
        for (int i = 0; i < 10 && v4_mapped; ++i) {
            if (b[i] != 0) v4_mapped = false;
        }
        if (v4_mapped) {
            const uint32_t ip4 = (static_cast<uint32_t>(b[12]) << 24) |
                                 (static_cast<uint32_t>(b[13]) << 16) |
                                 (static_cast<uint32_t>(b[14]) << 8) |
                                 static_cast<uint32_t>(b[15]);
            return is_blocked_ipv4(ip4);
        }
        return false;
    }
    return true;
}

bool ends_with_sv(std::string_view s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool is_url_host_allowed(std::string_view url) {
    size_t pos = 0;
    if (url.size() > 7 && url.substr(0, 7) == "http://") pos = 7;
    else if (url.size() > 8 && url.substr(0, 8) == "https://") pos = 8;
    else return false;

    size_t auth_end = url.find_first_of("/?#", pos);
    if (auth_end == std::string_view::npos) auth_end = url.size();
    std::string_view auth = url.substr(pos, auth_end - pos);
    const size_t at = auth.rfind('@');
    if (at != std::string_view::npos) auth = auth.substr(at + 1);
    if (auth.empty()) return false;

    std::string_view host;
    if (auth.front() == '[') {
        const size_t rb = auth.find(']');
        if (rb == std::string_view::npos || rb <= 1) return false;
        host = auth.substr(1, rb - 1);
    } else {
        const size_t colon = auth.find(':');
        host = (colon == std::string_view::npos) ? auth : auth.substr(0, colon);
    }
    if (host.empty() || host.size() >= 256) return false;

    char host_lower[256];
    for (size_t i = 0; i < host.size(); ++i) {
        host_lower[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(host[i])));
    }
    host_lower[host.size()] = '\0';
    std::string_view hl(host_lower, host.size());
    while (!hl.empty() && hl.back() == '.') hl.remove_suffix(1);
    if (hl.empty() || hl == "localhost" || ends_with_sv(hl, ".localhost") ||
        ends_with_sv(hl, ".local") || ends_with_sv(hl, ".internal")) {
        return false;
    }

    // Names are resolved by curl, within its timeout, and every address it is about to connect to
    // (redirects included) goes through curl_opensocket_cb.
    return true;
}

curl_socket_t curl_opensocket_cb(void* /*clientp*/, curlsocktype /*purpose*/, struct curl_sockaddr* address) {
    if (!address || is_blocked_sockaddr(&address->addr)) return CURL_SOCKET_BAD;
    return ::socket(address->family, address->socktype, address->protocol);
}

struct CurlDownloadBuf {
    uint8_t* data = nullptr;
    size_t len = 0;
    size_t cap = 0;
    bool overflow = false;
};

size_t curl_write_cb(char* ptr, size_t size, size_t nmemb, void* userdata) {
    auto* b = static_cast<CurlDownloadBuf*>(userdata);
    if (b->overflow) return 0;
    if (size != 0 && nmemb > kMaxImageFileBytes / size) {
        b->overflow = true;
        return 0;
    }
    const size_t bytes = size * nmemb;
    if (bytes == 0) return 0;
    if (bytes > kMaxImageFileBytes - b->len) {
        b->overflow = true;
        return 0;
    }
    const size_t needed = b->len + bytes;
    if (needed > b->cap) {
        size_t new_cap = (b->cap == 0) ? 65536u : b->cap;
        while (new_cap < needed) {
            new_cap = (new_cap > kMaxImageFileBytes / 2) ? kMaxImageFileBytes : (new_cap * 2);
        }
        auto* grown = static_cast<uint8_t*>(std::realloc(b->data, new_cap));
        if (!grown) {
            b->overflow = true;
            return 0;
        }
        b->data = grown;
        b->cap = new_cap;
    }
    std::memcpy(b->data + b->len, ptr, bytes);
    b->len += bytes;
    return bytes;
}

// Milliseconds left until deadline_ns, at most `cap_ms`; 0 = none left. No deadline: cap_ms.
long remaining_ms(uint64_t deadline_ns, long cap_ms) {
    if (deadline_ns == 0) return cap_ms;
    const uint64_t now = clock_monotonic_ns();
    if (now >= deadline_ns) return 0;
    return static_cast<long>(std::min<uint64_t>((deadline_ns - now + 999999ULL) / 1000000ULL, static_cast<uint64_t>(cap_ms)));
}

bool init_curl() {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != CURLE_OK) return false;
    if (!(curl_version_info(CURLVERSION_NOW)->features & CURL_VERSION_ASYNCHDNS)) {
        fprintf(stderr, "[vision] libcurl has no asynchronous resolver: slow DNS can exceed image download timeouts\n");
    }
    return true;
}

bool fetch_http_url(std::string_view url, uint8_t** out_buf, size_t* out_len, uint64_t deadline_ns) {
    static const bool curl_inited = init_curl();
    if (!curl_inited || url.size() >= 4096) return false;
    const long timeout_ms = remaining_ms(deadline_ns, 15000L);
    if (timeout_ms <= 0) return false;
    if (!is_url_host_allowed(url)) return false;

    char url_z[4096];
    std::memcpy(url_z, url.data(), url.size());
    url_z[url.size()] = '\0';

    CURL* curl = curl_easy_init();
    if (!curl) return false;

    CurlDownloadBuf dbuf{};

    curl_easy_setopt(curl, CURLOPT_URL, url_z);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_MAXREDIRS, 5L);
    curl_easy_setopt(curl, CURLOPT_TIMEOUT_MS, timeout_ms);
    curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, std::min(timeout_ms, 5000L));  // includes DNS
    curl_easy_setopt(curl, CURLOPT_QUICK_EXIT, 1L);  // on timeout, do not wait for the resolver thread
    curl_easy_setopt(curl, CURLOPT_PROXY, "");       // a proxy would connect where the address check cannot see
    curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, curl_write_cb);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &dbuf);
    curl_easy_setopt(curl, CURLOPT_OPENSOCKETFUNCTION, curl_opensocket_cb);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "squidDGX/1.0");
    curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
    curl_easy_setopt(curl, CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(kMaxImageFileBytes));

    CURLcode res = curl_easy_perform(curl);
    long http_code = 0;
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http_code);
    curl_easy_cleanup(curl);

    if (res != CURLE_OK || dbuf.overflow || dbuf.len == 0 || !dbuf.data || http_code < 200 || http_code >= 300) {
        free_host(dbuf.data);
        return false;
    }
    *out_buf = dbuf.data;
    *out_len = dbuf.len;
    return true;
}

bool read_local_file(std::string_view path, uint8_t** out_buf, size_t* out_len) {
    if (path.size() >= 1024) return false;
    char pz[1024];
    std::memcpy(pz, path.data(), path.size());
    pz[path.size()] = '\0';

    int fd = ::open(pz, O_RDONLY | O_NONBLOCK);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
        st.st_size <= 0 || static_cast<size_t>(st.st_size) > kMaxImageFileBytes) {
        ::close(fd);
        return false;
    }
    const size_t nbytes = static_cast<size_t>(st.st_size);
    auto* buf = static_cast<uint8_t*>(std::malloc(nbytes));
    if (!buf) {
        ::close(fd);
        return false;
    }
    size_t got = 0;
    while (got < nbytes) {
        ssize_t r = ::read(fd, buf + got, nbytes - got);
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) {
            free_host(buf);
            ::close(fd);
            return false;
        }
        got += static_cast<size_t>(r);
    }
    ::close(fd);
    *out_buf = buf;
    *out_len = nbytes;
    return true;
}

// Antialiased downscale of an RGB uint8 image: a triangle filter as wide as the scale factor, so
// every source pixel contributes (what PIL and torchvision do for "bilinear").
uint8_t* downscale_rgb(const uint8_t* src, int sw, int sh, int dw, int dh) {
    struct Axis {
        std::vector<int> first, count;
        std::vector<float> weight;  // `taps` per output position
        int taps = 0;
        Axis(int in, int out) {
            const double scale = std::max(1.0, static_cast<double>(in) / out);
            taps = static_cast<int>(std::ceil(scale)) * 2 + 1;
            first.resize(static_cast<size_t>(out));
            count.resize(static_cast<size_t>(out));
            weight.assign(static_cast<size_t>(out) * static_cast<size_t>(taps), 0.0f);
            for (int o = 0; o < out; ++o) {
                const double center = (o + 0.5) * in / out;
                const int lo = std::max(0, static_cast<int>(center - scale + 0.5));
                const int hi = std::min({in, static_cast<int>(center + scale + 0.5), lo + taps});
                float* w = &weight[static_cast<size_t>(o) * static_cast<size_t>(taps)];
                double sum = 0.0;
                for (int i = lo; i < hi; ++i) sum += std::max(0.0, 1.0 - std::abs((i + 0.5 - center) / scale));
                for (int i = lo; i < hi; ++i) w[i - lo] = static_cast<float>(std::max(0.0, 1.0 - std::abs((i + 0.5 - center) / scale)) / sum);
                first[static_cast<size_t>(o)] = lo;
                count[static_cast<size_t>(o)] = hi - lo;
            }
        }
    };
    const Axis ax(sw, dw), ay(sh, dh);
    const size_t row = static_cast<size_t>(dw) * 3;
    auto* dst = static_cast<uint8_t*>(std::malloc(row * static_cast<size_t>(dh)));
    // Horizontally filtered source rows, kept while a later output row may need them.
    auto* ring = static_cast<float*>(std::malloc(row * static_cast<size_t>(ay.taps) * sizeof(float)));
    auto* acc = static_cast<float*>(std::malloc(row * sizeof(float)));
    if (!dst || !ring || !acc) { free_host(dst); std::free(ring); std::free(acc); return nullptr; }
    int next_row = 0;  // source rows below this one have been filtered
    for (int y = 0; y < dh; ++y) {
        const int y0 = ay.first[static_cast<size_t>(y)], ny = ay.count[static_cast<size_t>(y)];
        for (next_row = std::max(next_row, y0); next_row < y0 + ny; ++next_row) {
            const uint8_t* in = src + static_cast<size_t>(next_row) * static_cast<size_t>(sw) * 3;
            float* out = ring + static_cast<size_t>(next_row % ay.taps) * row;
            for (int x = 0; x < dw; ++x, out += 3) {
                const float* w = &ax.weight[static_cast<size_t>(x) * static_cast<size_t>(ax.taps)];
                const uint8_t* p = in + static_cast<size_t>(ax.first[static_cast<size_t>(x)]) * 3;
                float r = 0.0f, g = 0.0f, b = 0.0f;
                for (int i = 0; i < ax.count[static_cast<size_t>(x)]; ++i, p += 3) { r += w[i] * p[0]; g += w[i] * p[1]; b += w[i] * p[2]; }
                out[0] = r; out[1] = g; out[2] = b;
            }
        }
        std::fill(acc, acc + row, 0.5f);  // rounds to nearest
        const float* w = &ay.weight[static_cast<size_t>(y) * static_cast<size_t>(ay.taps)];
        for (int i = 0; i < ny; ++i) {
            const float* in = ring + static_cast<size_t>((y0 + i) % ay.taps) * row;
            for (size_t k = 0; k < row; ++k) acc[k] += w[i] * in[k];
        }
        uint8_t* out = dst + static_cast<size_t>(y) * row;
        for (size_t k = 0; k < row; ++k) out[k] = static_cast<uint8_t>(std::min(acc[k], 255.0f));
    }
    std::free(ring);
    std::free(acc);
    return dst;
}

// EXIF orientation (1..8) of a JPEG file; 1 if it has none.
int jpeg_orientation(const uint8_t* d, size_t len) {
    if (len < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
    size_t p = 2;
    while (p + 2 <= len && d[p] == 0xFF) {
        const uint8_t marker = d[p + 1];
        if (marker == 0xFF) { ++p; continue; }              // fill byte
        if (marker == 0xDA || marker == 0xD9) break;        // image data: no more headers
        if (marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) { p += 2; continue; } // standalone markers (TEM, RST0..RST7)
        if (p + 4 > len) break;
        const size_t seg = (static_cast<size_t>(d[p + 2]) << 8) | d[p + 3];
        if (seg < 2 || p + 2 + seg > len) break;
        const uint8_t* t = d + p + 4;                        // "Exif\0\0", then a TIFF header
        const size_t n = seg - 2;
        p += 2 + seg;
        if (marker != 0xE1 || n < 14 || std::memcmp(t, "Exif\0\0", 6) != 0) continue;
        t += 6;
        const size_t tn = n - 6;
        if (!((t[0] == 'I' && t[1] == 'I') || (t[0] == 'M' && t[1] == 'M'))) continue;
        const bool le = (t[0] == 'I');
        auto u16 = [&](size_t o) -> uint32_t { return le ? (t[o] | t[o + 1] << 8) : (t[o] << 8 | t[o + 1]); };
        auto u32 = [&](size_t o) -> uint32_t { return le ? (u16(o) | u16(o + 2) << 16) : (u16(o) << 16 | u16(o + 2)); };
        if (u16(2) != 42) continue;
        const size_t ifd = u32(4);
        if (ifd > tn || tn - ifd < 2) return 1;
        const size_t entries = u16(ifd);
        for (size_t e = 0; e < entries && ifd + 2 + (e + 1) * 12 <= tn; ++e) {
            const size_t o = ifd + 2 + e * 12;
            if (u16(o) != 0x0112) continue;
            const uint32_t v = u16(o + 8);
            return (v >= 1 && v <= 8) ? static_cast<int>(v) : 1;
        }
        return 1;
    }
    return 1;
}

// Turns an RGB image upright. Orientations 5..8 swap width and height.
uint8_t* orient_rgb(const uint8_t* src, int* width, int* height, int orientation) {
    const int w = *width, h = *height;
    const bool swap = orientation >= 5;
    const int ow = swap ? h : w, oh = swap ? w : h;
    auto* dst = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(w) * static_cast<size_t>(h) * 3));
    if (!dst) return nullptr;
    const bool flip_x = orientation == 2 || orientation == 3 || orientation == 7 || orientation == 8;  // in the source
    const bool flip_y = orientation == 3 || orientation == 4 || orientation == 6 || orientation == 7;
    for (int y = 0; y < oh; ++y) {
        for (int x = 0; x < ow; ++x) {
            int sx = swap ? y : x, sy = swap ? x : y;
            if (flip_x) sx = w - 1 - sx;
            if (flip_y) sy = h - 1 - sy;
            std::memcpy(dst + (static_cast<size_t>(y) * static_cast<size_t>(ow) + static_cast<size_t>(x)) * 3,
                        src + (static_cast<size_t>(sy) * static_cast<size_t>(w) + static_cast<size_t>(sx)) * 3, 3);
        }
    }
    *width = ow;
    *height = oh;
    return dst;
}

} // namespace

bool preprocess_image_bytes(const uint8_t* data, size_t len, PreprocessedImage& out) {
    out.deinit();
    if (!data || len == 0 || len > kMaxImageFileBytes) return false;

    int width = 0, height = 0, orig_comp = 0;
    bool from_webp = false;
    bool has_alpha = true;

    // Probe dimensions BEFORE full decode to block decompression bombs.
    if (is_webp_header(data, len)) {
        WebPBitstreamFeatures features{};
        if (WebPGetFeatures(data, len, &features) != VP8_STATUS_OK) return false;
        width = features.width;
        height = features.height;
        has_alpha = (features.has_alpha != 0);
        from_webp = true;
    } else {
        if (len > static_cast<size_t>(INT_MAX)) return false;
        if (!stbi_info_from_memory(data, static_cast<int>(len), &width, &height, &orig_comp)) return false;
        // stbi_info_from_memory does not inspect PNG tRNS chunks or GIF transparency; only
        // take the RGB-only fast path for JPEG, which has no alpha or tRNS transparency.
        const bool is_jpeg = (len >= 2 && data[0] == 0xFF && data[1] == 0xD8);
        has_alpha = !(is_jpeg && (orig_comp == 1 || orig_comp == 3));
    }
    if (width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim ||
        static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels) {
        return false;
    }

    enum class RgbOwner { Heap, Stbi, Webp };
    auto free_rgb = [](uint8_t* ptr, RgbOwner owner) {
        if (!ptr) return;
        if (owner == RgbOwner::Webp) WebPFree(ptr);
        else if (owner == RgbOwner::Stbi) stbi_image_free(ptr);
        else free_host(ptr);
    };

    uint8_t* rgb = nullptr;
    RgbOwner rgb_owner = RgbOwner::Heap;
    if (!has_alpha) {
        if (from_webp) {
            rgb = WebPDecodeRGB(data, len, &width, &height);
            rgb_owner = RgbOwner::Webp;
        } else {
            rgb = stbi_load_from_memory(data, static_cast<int>(len), &width, &height, &orig_comp, 3);
            rgb_owner = RgbOwner::Stbi;
        }
        if (!rgb || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim ||
            static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels) {
            free_rgb(rgb, rgb_owner);
            return false;
        }
    } else {
        uint8_t* rgba = nullptr;
        if (from_webp) {
            rgba = WebPDecodeRGBA(data, len, &width, &height);
        } else {
            rgba = stbi_load_from_memory(data, static_cast<int>(len), &width, &height, &orig_comp, 4);
        }

        if (!rgba || width <= 0 || height <= 0 || width > kMaxImageDim || height > kMaxImageDim ||
            static_cast<uint64_t>(width) * static_cast<uint64_t>(height) > kMaxImagePixels) {
            if (rgba) {
                if (from_webp) WebPFree(rgba);
                else stbi_image_free(rgba);
            }
            return false;
        }

        // Exact Inkling2ImageProcessor alpha compositing onto 8x8 checkerboard (204 / 153):
        // rgb = (rgba[:3] * alpha + bg * (255 - alpha) + 127) // 255
        rgb = static_cast<uint8_t*>(std::malloc(static_cast<size_t>(width) * height * 3));
        if (!rgb) {
            if (from_webp) WebPFree(rgba);
            else stbi_image_free(rgba);
            return false;
        }
        for (int y = 0; y < height; ++y) {
            const int yr = y / 8;
            for (int x = 0; x < width; ++x) {
                const size_t si = (static_cast<size_t>(y) * width + x) * 4;
                const size_t di = (static_cast<size_t>(y) * width + x) * 3;
                const int a = rgba[si + 3];
                if (a == 255) {
                    rgb[di + 0] = rgba[si + 0];
                    rgb[di + 1] = rgba[si + 1];
                    rgb[di + 2] = rgba[si + 2];
                } else {
                    const int bg = (((yr + x / 8) & 1) == 0) ? 204 : 153;
                    const int inv_a = 255 - a;
                    rgb[di + 0] = static_cast<uint8_t>((rgba[si + 0] * a + bg * inv_a + 127) / 255);
                    rgb[di + 1] = static_cast<uint8_t>((rgba[si + 1] * a + bg * inv_a + 127) / 255);
                    rgb[di + 2] = static_cast<uint8_t>((rgba[si + 2] * a + bg * inv_a + 127) / 255);
                }
            }
        }

        if (from_webp) WebPFree(rgba);
        else stbi_image_free(rgba);
    }

    // Cap grid tokens to VIS_MAX_TOKENS_PER_IMG before orienting (rows*cols is symmetric in w/h).
    int rows = (height + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;
    int cols = (width + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;
    if (rows * cols > VIS_MAX_TOKENS_PER_IMG) {
        const double ratio = std::sqrt(static_cast<double>(VIS_MAX_TOKENS_PER_IMG) / static_cast<double>(rows * cols));
        int nw = std::max(1, static_cast<int>(std::floor(width * ratio)));
        int nh = std::max(1, static_cast<int>(std::floor(height * ratio)));
        while (((nh + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE) * ((nw + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE) > VIS_MAX_TOKENS_PER_IMG) {
            if (nw >= nh && nw > 1) {
                const int c = (nw + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;
                nw = std::max(1, (c - 1) * VIS_TILE_SIZE);
            } else if (nh > 1) {
                const int r = (nh + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;
                nh = std::max(1, (r - 1) * VIS_TILE_SIZE);
            } else {
                break;
            }
        }
        uint8_t* scaled = downscale_rgb(rgb, width, height, nw, nh);
        free_rgb(rgb, rgb_owner);
        if (!scaled) return false;
        rgb = scaled;
        rgb_owner = RgbOwner::Heap;
        width = nw;
        height = nh;
    }

    if (const int orientation = from_webp ? 1 : jpeg_orientation(data, len); orientation != 1) {
        uint8_t* upright = orient_rgb(rgb, &width, &height, orientation);
        free_rgb(rgb, rgb_owner);
        if (!upright) return false;
        rgb = upright;
        rgb_owner = RgbOwner::Heap;
    }

    rows = (height + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;
    cols = (width + VIS_TILE_SIZE - 1) / VIS_TILE_SIZE;

    const int n_tok = rows * cols;
    const int n_patch = n_tok * VIS_MERGE_SIZE * VIS_MERGE_SIZE;
    auto* patches = static_cast<__nv_bfloat16*>(std::malloc(static_cast<size_t>(n_patch) * VIS_PATCH_DIM * sizeof(__nv_bfloat16)));
    if (!patches) {
        free_rgb(rgb, rgb_owner);
        return false;
    }
    auto* patches_u16 = reinterpret_cast<uint16_t*>(patches);

    // Precompute BF16 LUT for uint8 [0..255] and padded fill_value=-1.0f:
    // norm(p) = (p / 255.0f - 0.5f) / 0.5f = p * (2.0f / 255.0f) - 1.0f
    uint16_t lut_bf16[256];
    for (int v = 0; v < 256; ++v) {
        lut_bf16[v] = float_to_bf16_bits(static_cast<float>(v) * (2.0f / 255.0f) - 1.0f);
    }
    const uint16_t pad_bf16 = float_to_bf16_bits((-1.0f / 255.0f - 0.5f) / 0.5f);

    // Pack directly in spatial-merge-block order:
    // for each token (br, bc), sub-patch (in_r, in_c) in 2x2, pixel (py, px) in 20x20, channel (0..2).
    for (int br = 0; br < rows; ++br) {
        for (int bc = 0; bc < cols; ++bc) {
            const int tok = br * cols + bc;
            for (int in_r = 0; in_r < VIS_MERGE_SIZE; ++in_r) {
                for (int in_c = 0; in_c < VIS_MERGE_SIZE; ++in_c) {
                    const int p_idx = tok * 4 + in_r * 2 + in_c;
                    uint16_t* dst = patches_u16 + static_cast<size_t>(p_idx) * VIS_PATCH_DIM;
                    const int y_base = br * VIS_TILE_SIZE + in_r * VIS_PATCH_SIZE;
                    const int x_base = bc * VIS_TILE_SIZE + in_c * VIS_PATCH_SIZE;
                    size_t off = 0;
                    for (int py = 0; py < VIS_PATCH_SIZE; ++py) {
                        const int y = y_base + py;
                        const bool y_in = (y < height);
                        const uint8_t* row_ptr = y_in ? (rgb + static_cast<size_t>(y) * width * 3) : nullptr;
                        for (int px = 0; px < VIS_PATCH_SIZE; ++px) {
                            const int x = x_base + px;
                            if (y_in && x < width) {
                                const uint8_t* pix = row_ptr + static_cast<size_t>(x) * 3;
                                dst[off + 0] = lut_bf16[pix[0]];
                                dst[off + 1] = lut_bf16[pix[1]];
                                dst[off + 2] = lut_bf16[pix[2]];
                            } else {
                                dst[off + 0] = pad_bf16;
                                dst[off + 1] = pad_bf16;
                                dst[off + 2] = pad_bf16;
                            }
                            off += 3;
                        }
                    }
                }
            }
        }
    }

    free_rgb(rgb, rgb_owner);
    out.grid_rows = rows;
    out.grid_cols = cols;
    out.num_tokens = n_tok;
    out.num_patches = n_patch;
    out.patches = patches;
    return true;
}

namespace {

bool preprocess_source(std::string_view src, PreprocessedImage& out, bool allow_local_files, uint64_t deadline_ns) {
    out.deinit();
    if (src.empty()) return false;

    uint8_t* raw = nullptr;
    size_t raw_len = 0;
    bool ok = false;

    if (src.size() > 5 && src.substr(0, 5) == "data:") {
        const size_t comma = src.find(',');
        if (comma == std::string_view::npos) return false;
        const std::string_view meta = src.substr(5, comma - 5);
        const std::string_view payload = src.substr(comma + 1);
        if (meta.find(";base64") != std::string_view::npos) {
            ok = decode_base64(payload, &raw, &raw_len);
        }
    } else if ((src.size() > 7 && src.substr(0, 7) == "http://") ||
               (src.size() > 8 && src.substr(0, 8) == "https://")) {
        ok = fetch_http_url(src, &raw, &raw_len, deadline_ns);
    } else if (src.size() > 7 && src.substr(0, 7) == "file://") {
        if (!allow_local_files) return false;
        ok = read_local_file(src.substr(7), &raw, &raw_len);
    } else {
        if (!allow_local_files) return false;
        ok = read_local_file(src, &raw, &raw_len);
    }

    if (!ok || !raw) return false;
    const bool decoded = remaining_ms(deadline_ns, 1) > 0 && preprocess_image_bytes(raw, raw_len, out);
    free_host(raw);
    return decoded;
}

} // namespace

bool preprocess_image_source(std::string_view src, PreprocessedImage& out, bool allow_local_files) {
    return preprocess_source(src, out, allow_local_files, 0);
}

bool preprocess_image_source(std::string_view src, PreprocessedImage& out, uint64_t deadline_ns) {
    return preprocess_source(src, out, /*allow_local_files=*/false, deadline_ns);
}

} // namespace squid
