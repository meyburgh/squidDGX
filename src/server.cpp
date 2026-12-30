#include "server.hpp"
#include "json_constraint.hpp"

#include "tiger.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <climits>
#include <string>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <condition_variable>
#include <memory>
#include <thread>
#include <unordered_map>
#include <vector>

namespace squid {

namespace {

constexpr size_t kRequestBufferBytes = 32 * 1024 * 1024;
constexpr size_t kPromptRenderBytes = 32 * 1024 * 1024;
constexpr size_t kResponseBufferBytes = 16 * 1024 * 1024;
constexpr size_t kScratchStringBytes = 32 * 1024 * 1024;
constexpr size_t kSseFrameBytes = 64 * 1024;
constexpr size_t kPromptTokensMax = 1048576;
constexpr size_t kStopSequencesMax = 64;
constexpr size_t kStopSequenceMaxBytes = 4096;
constexpr size_t kMaxImagesPerRequest = 16;
// Requests that may hold decoded images at once (up to 16 x ~39 MiB of patches each).
constexpr int kMaxImageRequests = 4;
constexpr size_t kSseTextChunkBytes = 4096;

std::atomic<bool> g_stop_requested{false};
std::atomic<int> g_stop_efd{-1};
static_assert(std::atomic<bool>::is_always_lock_free, "g_stop_requested must be lock-free for signal handler");
static_assert(std::atomic<int>::is_always_lock_free, "g_stop_efd must be lock-free for signal handler");

void handle_signal(int) {
    g_stop_requested.store(true, std::memory_order_release);
    const int efd = g_stop_efd.load(std::memory_order_acquire);
    if (efd >= 0) {
        const uint64_t one = 1;
        const ssize_t r = ::write(efd, &one, sizeof(one));
        (void)r;
    }
}

void fill_random_hex(uint64_t& state, char* out, size_t len) {
    if (state == 0) state = 0x9e3779b97f4a7c15ULL;
    static constexpr char kHex[] = "0123456789abcdef";
    for (size_t i = 0; i < len; ++i) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        const uint64_t v = state * 0x2545F4914F6CDD1DULL;
        out[i] = kHex[(v >> 60) & 0x0f];
    }
}

Engine* g_engine_ptr = nullptr;
// LoRA adapter selected by the request this connection thread is serving (-1 = base model).
thread_local int t_req_adapter = -1;

// " lora=NAME" for request log lines served by an adapter, "" for the base model.
std::string adapter_log_tag() {
    if (t_req_adapter < 0 || g_engine_ptr == nullptr) return {};
    return " lora=" + g_engine_ptr->lora_slots[t_req_adapter].name;
}

bool constant_time_eql(std::string_view a, std::string_view b) {
    volatile uint8_t diff = (a.size() == b.size()) ? 0 : 1;
    const size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0;
        diff = static_cast<uint8_t>(diff | (ca ^ cb));
    }
    return diff == 0;
}

std::string_view trim_ascii_ws(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

bool eql_ignore_case(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        unsigned char ca = static_cast<unsigned char>(a[i]);
        unsigned char cb = static_cast<unsigned char>(b[i]);
        if (ca >= 'A' && ca <= 'Z') ca += 32;
        if (cb >= 'A' && cb <= 'Z') cb += 32;
        if (ca != cb) return false;
    }
    return true;
}

int32_t clamp_i64_to_i32(int64_t v, int32_t lo, int32_t hi) {
    if (v < static_cast<int64_t>(lo)) return lo;
    if (v > static_cast<int64_t>(hi)) return hi;
    return static_cast<int32_t>(v);
}

bool send_all(int fd, std::string_view data) {
    size_t sent = 0;
    const size_t max_iter = data.size() + 64;
    for (size_t iter = 0; sent < data.size() && iter < max_iter; ++iter) {
        ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return sent == data.size();
}

// True once the peer has closed (or half-closed) the connection: nobody is waiting for the answer.
// One zero-timeout poll(), cheap enough to call per token.
bool client_gone(int fd) {
    if (fd < 0) return false;
    pollfd pfd{fd, POLLRDHUP | POLLERR, 0};
    return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLERR | POLLHUP | POLLNVAL)) != 0;
}

bool request_abandoned(int fd) {
    return g_stop_requested.load(std::memory_order_acquire) || client_gone(fd);
}

// After an early error reply, the client may still be sending its body. Closing with unread data
// resets the connection and usually destroys the reply, so discard input for a short while first.
void drain_before_close(int fd) {
    constexpr uint64_t kTotalNs = 5ULL * 1000000000ULL;
    constexpr int kIdleMs = 1000;
    (void)::shutdown(fd, SHUT_WR);
    char sink[16384];
    const uint64_t t0 = clock_monotonic_ns();
    while (!g_stop_requested.load(std::memory_order_acquire) && clock_monotonic_ns() - t0 < kTotalNs) {
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, kIdleMs);
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) return;
        const ssize_t n = ::recv(fd, sink, sizeof(sink), MSG_DONTWAIT);
        if (n == 0) return;
        if (n < 0 && errno != EINTR && errno != EAGAIN) return;
    }
}

bool send_all_2(int fd, std::string_view a, std::string_view b) {
    const size_t total = a.size() + b.size();
    if (total == 0) return true;
    size_t sent = 0;
    const size_t max_iter = total + 64;
    for (size_t iter = 0; sent < total && iter < max_iter; ++iter) {
        iovec iov[2];
        int iovcnt = 0;
        if (sent < a.size()) {
            iov[iovcnt].iov_base = const_cast<char*>(a.data() + sent);
            iov[iovcnt].iov_len = a.size() - sent;
            ++iovcnt;
            if (!b.empty()) {
                iov[iovcnt].iov_base = const_cast<char*>(b.data());
                iov[iovcnt].iov_len = b.size();
                ++iovcnt;
            }
        } else {
            const size_t boff = sent - a.size();
            iov[iovcnt].iov_base = const_cast<char*>(b.data() + boff);
            iov[iovcnt].iov_len = b.size() - boff;
            ++iovcnt;
        }
        msghdr msg{};
        msg.msg_iov = iov;
        msg.msg_iovlen = static_cast<size_t>(iovcnt);
        const ssize_t n = ::sendmsg(fd, &msg, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(n);
    }
    return sent == total;
}

void send_json_response(int fd, uint16_t status_code, std::string_view body) {
    const char* status_text = "OK";
    switch (status_code) {
        case 200: status_text = "OK"; break;
        case 400: status_text = "Bad Request"; break;
        case 401: status_text = "Unauthorized"; break;
        case 403: status_text = "Forbidden"; break;
        case 404: status_text = "Not Found"; break;
        case 409: status_text = "Conflict"; break;
        case 413: status_text = "Payload Too Large"; break;
        case 431: status_text = "Request Header Fields Too Large"; break;
        case 500: status_text = "Internal Server Error"; break;
        case 501: status_text = "Not Implemented"; break;
        case 503: status_text = "Service Unavailable"; break;
        default: break;
    }
    char hdr[512];
    int n = std::snprintf(
        hdr, sizeof(hdr),
        "HTTP/1.1 %u %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Content-Length: %zu\r\nConnection: close\r\n\r\n",
        status_code, status_text, body.size());
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(hdr)) return;
    (void)send_all_2(fd, std::string_view(hdr, static_cast<size_t>(n)), body);
}

void send_error_json(int fd, uint16_t status_code, std::string_view message, std::string_view err_type, char* buf, size_t buf_cap) {
    message = message.substr(0, 1000);  // messages may quote client input of any length
    message = message.substr(0, valid_utf8_prefix_len(message));
    ByteWriter bw(buf, buf_cap);
    bw.append_slice("{\"error\":{\"message\":");
    bw.append_json_escaped(message);
    bw.append_slice(",\"type\":");
    bw.append_json_escaped(err_type);
    bw.append_slice("}}");
    send_json_response(fd, status_code, bw.slice());
}

bool send_sse_headers(int fd) {
    return send_all(fd,
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Connection: close\r\n\r\n");
}

bool parse_json_i64_opt(std::string_view data, size_t& pos, int64_t* out) {
    skip_ws(data, pos);
    if (pos + 4 <= data.size() && data.substr(pos, 4) == "null") {
        pos += 4;
        return false;
    }
    const size_t start = pos;
    skip_json_value(data, pos);
    const std::string_view raw = trim_ascii_ws(data.substr(start, pos - start));
    if (raw.empty() || raw.size() >= 64) return false;
    char tmp[64];
    std::memcpy(tmp, raw.data(), raw.size());
    tmp[raw.size()] = '\0';
    char* endp = nullptr;
    long long iv = std::strtoll(tmp, &endp, 10);
    if (endp == tmp + raw.size()) {
        *out = static_cast<int64_t>(iv);
        return true;
    }
    endp = nullptr;
    double dv = std::strtod(tmp, &endp);
    if (endp == tmp + raw.size() && std::isfinite(dv)) {
        if (dv >= 9.0e18) *out = INT64_MAX;
        else if (dv <= -9.0e18) *out = INT64_MIN;
        else *out = static_cast<int64_t>(dv);
        return true;
    }
    return false;
}

bool parse_json_f64_opt(std::string_view data, size_t& pos, double* out) {
    skip_ws(data, pos);
    if (pos + 4 <= data.size() && data.substr(pos, 4) == "null") {
        pos += 4;
        return false;
    }
    const size_t start = pos;
    skip_json_value(data, pos);
    const std::string_view raw = trim_ascii_ws(data.substr(start, pos - start));
    if (raw.empty() || raw.size() >= 64) return false;
    char tmp[64];
    std::memcpy(tmp, raw.data(), raw.size());
    tmp[raw.size()] = '\0';
    char* endp = nullptr;
    double dv = std::strtod(tmp, &endp);
    if (endp != tmp + raw.size() || !std::isfinite(dv)) return false;
    *out = dv;
    return true;
}

bool parse_json_bool_opt(std::string_view data, size_t& pos, bool* out) {
    skip_ws(data, pos);
    if (pos + 4 <= data.size() && data.substr(pos, 4) == "true") {
        pos += 4;
        *out = true;
        return true;
    }
    if (pos + 5 <= data.size() && data.substr(pos, 5) == "false") {
        pos += 5;
        *out = false;
        return true;
    }
    skip_json_value(data, pos);
    return false;
}

bool parse_json_bool(std::string_view data, size_t& pos) {
    bool v = false;
    return parse_json_bool_opt(data, pos, &v) ? v : false;
}

bool extract_raw_field(std::string_view obj, std::string_view target_key, std::string_view* out) {
    size_t pos = 0;
    skip_ws(obj, pos);
    if (pos >= obj.size() || obj[pos] != '{') return false;
    ++pos;
    char kbuf[128];
    while (pos < obj.size()) {
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] != '"') break;
        const size_t key_start = pos;
        std::string_view k;
        const bool key_ok = parse_json_string(obj, pos, kbuf, sizeof(kbuf), &k);
        if (!key_ok) {  // longer than any key looked up here, or bad escapes: skip the field
            pos = key_start;
            skip_json_value(obj, pos);
        }
        skip_ws(obj, pos);
        if (pos >= obj.size() || obj[pos] != ':') break;
        ++pos;
        skip_ws(obj, pos);
        const size_t start = pos;
        skip_json_value(obj, pos);
        if (key_ok && k == target_key) {
            *out = obj.substr(start, pos - start);
            return true;
        }
        skip_ws(obj, pos);
        if (pos < obj.size() && obj[pos] == ',') ++pos;
    }
    return false;
}

bool extract_string_field(std::string_view obj, std::string_view target_key, char* out_buf, size_t out_cap, std::string_view* out) {
    std::string_view raw;
    if (!extract_raw_field(obj, target_key, &raw)) return false;
    size_t p = 0;
    return parse_json_string(raw, p, out_buf, out_cap, out);
}

bool extract_bool_field(std::string_view obj, std::string_view target_key) {
    std::string_view raw;
    if (!extract_raw_field(obj, target_key, &raw)) return false;
    size_t p = 0;
    return parse_json_bool(raw, p);
}

// Like parse_json_string, but an unpaired \uD800-\uDFFF escape (clients that cut a string inside
// an emoji send these) decodes to U+FFFD instead of failing. Still false for invalid JSON.
bool parse_json_text(std::string_view data, size_t& pos, char* out_buf, size_t out_cap, std::string_view* out) {
    const size_t start = pos;
    if (parse_json_string(data, pos, out_buf, out_cap, out)) return true;
    pos = start;
    skip_ws(data, pos);
    if (pos >= data.size() || data[pos] != '"') return false;
    const size_t body_start = ++pos;
    auto surrogate_at = [&](size_t p) -> uint32_t {  // the \uXXXX escape at p if it is a surrogate, else 0
        if (p + 6 > data.size() || data[p] != '\\' || data[p + 1] != 'u') return 0;
        uint32_t v = 0;
        for (size_t i = p + 2; i < p + 6; ++i) {
            const char c = data[i];
            const int d = (c >= '0' && c <= '9') ? c - '0' : (c >= 'a' && c <= 'f') ? c - 'a' + 10
                        : (c >= 'A' && c <= 'F') ? c - 'A' + 10 : -1;
            if (d < 0) return 0;
            v = v * 16 + static_cast<uint32_t>(d);
        }
        return (v >= 0xD800 && v <= 0xDFFF) ? v : 0;
    };
    std::string fixed = "\"";
    size_t p = body_start;
    while (p < data.size() && data[p] != '"') {
        if (data[p] != '\\') { fixed.push_back(data[p++]); continue; }
        const uint32_t hi = surrogate_at(p);
        if (hi == 0) {
            const size_t n = std::min<size_t>(2, data.size() - p);
            fixed.append(data.data() + p, n);
            p += n;
            continue;
        }
        const uint32_t lo = (hi < 0xDC00) ? surrogate_at(p + 6) : 0;
        if (lo >= 0xDC00) {
            fixed.append(data.data() + p, 12);
            p += 12;
        } else {
            fixed += "\\uFFFD";
            p += 6;
        }
    }
    if (p >= data.size()) return false;
    fixed.push_back('"');
    pos = p + 1;
    size_t fp = 0;
    return parse_json_string(fixed, fp, out_buf, out_cap, out);
}

enum class TextField : uint8_t { Absent, Ok, Bad };  // Absent: missing or not a string

TextField extract_text_field(std::string_view obj, std::string_view key, char* out_buf, size_t out_cap, std::string_view* out) {
    std::string_view raw;
    if (!extract_raw_field(obj, key, &raw) || raw.empty() || raw[0] != '"') return TextField::Absent;
    size_t p = 0;
    return parse_json_text(raw, p, out_buf, out_cap, out) ? TextField::Ok : TextField::Bad;
}

// Appends `text` with every invalid UTF-8 sequence replaced by U+FFFD: JSON bodies must be valid
// UTF-8, and a model can emit any byte token. `Out` needs try_append_slice(string_view).
template <class Out>
bool append_utf8_clean(Out& out, std::string_view text) {
    size_t good = 0, i = 0;
    const auto at = [&](size_t k) { return static_cast<uint8_t>(text[k]); };
    while (i < text.size()) {
        const uint8_t c = at(i);
        if (c < 0x80) { ++i; continue; }
        const size_t n = (c >= 0xC2 && c <= 0xDF) ? 2 : (c >= 0xE0 && c <= 0xEF) ? 3 : (c >= 0xF0 && c <= 0xF4) ? 4 : 0;
        bool ok = n != 0 && i + n <= text.size();
        for (size_t k = 1; ok && k < n; ++k) ok = (at(i + k) & 0xC0) == 0x80;
        if (ok && n == 3) ok = !(c == 0xE0 && at(i + 1) < 0xA0) && !(c == 0xED && at(i + 1) > 0x9F);
        if (ok && n == 4) ok = !(c == 0xF0 && at(i + 1) < 0x90) && !(c == 0xF4 && at(i + 1) > 0x8F);
        if (ok) { i += n; continue; }
        if (!out.try_append_slice(text.substr(good, i - good)) || !out.try_append_slice("\xEF\xBF\xBD")) return false;
        good = ++i;
    }
    return out.try_append_slice(text.substr(good));
}

bool is_valid_utf8(std::string_view text) {
    struct Counter {
        size_t n = 0;
        bool replaced = false;
        bool try_append_slice(std::string_view s) { replaced = replaced || s == "\xEF\xBF\xBD"; n += s.size(); return true; }
    } c;
    (void)append_utf8_clean(c, text);
    return !c.replaced || text == "\xEF\xBF\xBD";
}

// Byte buffer that grows on demand, so a request pays for what it generates and output is never
// dropped for lack of room. Bounded by the output token cap.
struct GrowBuffer {
    char* buffer = nullptr;
    size_t capacity = 0;
    size_t length = 0;

    GrowBuffer() = default;
    GrowBuffer(const GrowBuffer&) = delete;
    GrowBuffer& operator=(const GrowBuffer&) = delete;
    ~GrowBuffer() { std::free(buffer); }

    void reset() { length = 0; }
    std::string_view slice() const { return std::string_view(buffer, length); }
    bool try_append_slice(std::string_view text) {
        if (text.empty()) return true;
        if (text.size() > capacity - length) {
            const size_t cap = std::max({capacity * 2, length + text.size(), size_t{4096}});
            void* grown = std::realloc(buffer, cap);
            SQUID_ASSERT(grown != nullptr);
            buffer = static_cast<char*>(grown);
            capacity = cap;
        }
        std::memcpy(buffer + length, text.data(), text.size());
        length += text.size();
        return true;
    }
};

// `fixed` when `need` fits in it, else a malloc'd block freed with this object. For replies that
// are almost always small but may legitimately be large.
struct ReplyBuffer {
    char* ptr;
    size_t cap;
    char* owned = nullptr;
    ReplyBuffer(char* fixed, size_t fixed_cap, size_t need) : ptr(fixed), cap(fixed_cap) {
        if (need <= fixed_cap) return;
        owned = static_cast<char*>(std::malloc(need));
        if (owned) { ptr = owned; cap = need; }
    }
    ReplyBuffer(const ReplyBuffer&) = delete;
    ReplyBuffer& operator=(const ReplyBuffer&) = delete;
    ~ReplyBuffer() { std::free(owned); }
};

struct StopList {
    size_t count = 0;
    std::vector<std::string> items;
    size_t max_len = 0;

    void add(std::string_view text) {
        if (text.empty()) return;
        items.emplace_back(text);
        max_len = std::max(max_len, text.size());
        ++count;
    }

    bool find_first(std::string_view haystack, size_t* out_pos) const {
        bool found = false;
        size_t best = 0;
        for (size_t i = 0; i < count; ++i) {
            const size_t p = haystack.find(items[i]);
            if (p != std::string_view::npos && (!found || p < best)) {
                best = p;
                found = true;
            }
        }
        if (found) *out_pos = best;
        return found;
    }
};

// False when a stop sequence cannot be honoured (invalid string, too long or too many).
bool parse_stop_field(std::string_view data, size_t& pos, StopList& stops) {
    skip_ws(data, pos);
    const size_t start = pos;
    skip_json_value(data, pos);
    const std::string_view raw = data.substr(start, pos - start);
    char tmp[kStopSequenceMaxBytes];
    std::string_view s;
    if (!raw.empty() && raw[0] == '"') {
        size_t p = 0;
        if (!parse_json_text(raw, p, tmp, sizeof(tmp), &s)) return false;
        stops.add(s);
    } else if (!raw.empty() && raw[0] == '[') {
        size_t p = 1;
        while (p < raw.size()) {
            skip_ws(raw, p);
            if (p >= raw.size() || raw[p] == ']') break;
            const size_t item = p;
            if (raw[p] == '"') {
                if (!parse_json_text(raw, p, tmp, sizeof(tmp), &s)) return false;
                stops.add(s);
            } else {
                skip_json_value(raw, p);
            }
            skip_ws(raw, p);
            if (p < raw.size() && raw[p] == ',') ++p;
            if (p == item) break;
        }
    }
    return stops.count <= kStopSequencesMax;
}

constexpr const char* kStopFieldError = "'stop' must be a string or an array of at most 64 strings of at most 4096 bytes";

struct ToolCallRecord {
    char id_hex[12]{};
    size_t name_offset = 0;
    size_t name_len = 0;
    size_t args_offset = 0;
    size_t args_len = 0;
};

struct ServerBuffers {
    char* render_buf = nullptr;
    char* response_buf = nullptr;
    char* scratch_str_buf = nullptr;
    int32_t* prompt_tokens = nullptr;
    float* logits_buf = nullptr;
    int32_t* order_buf = nullptr;   // [VOCAB_UNPADDED] candidate ordering for constrained decoding
    int32_t* gen_tokens = nullptr;  // [kPromptTokensMax] tokens generated by the current request
    TokenizerScratch tok_scratch{};

    void init() {
        render_buf = alloc_host_zeroed<char>(kPromptRenderBytes);
        response_buf = alloc_host_zeroed<char>(kResponseBufferBytes);
        scratch_str_buf = alloc_host_zeroed<char>(kScratchStringBytes);
        prompt_tokens = alloc_host_zeroed<int32_t>(kPromptTokensMax);
        logits_buf = alloc_host_zeroed<float>(VOCAB_UNPADDED);
        order_buf = alloc_host_zeroed<int32_t>(VOCAB_UNPADDED);
        gen_tokens = alloc_host_zeroed<int32_t>(kPromptTokensMax);
        tok_scratch.init();
    }

    void init_tokenize_only() {
        render_buf = alloc_host_zeroed<char>(kPromptRenderBytes);
        scratch_str_buf = alloc_host_zeroed<char>(kScratchStringBytes);
        prompt_tokens = alloc_host_zeroed<int32_t>(kPromptTokensMax);
        tok_scratch.init();
    }

    void deinit() {
        free_host(render_buf);
        free_host(response_buf);
        free_host(scratch_str_buf);
        free_host(prompt_tokens);
        free_host(logits_buf);
        free_host(order_buf);
        free_host(gen_tokens);
        tok_scratch.deinit();
    }
};

enum class InklingSection : uint8_t { None, Header, Thinking, Text, Tool };

struct InklingStreamParser {
    const Tokenizer* tokenizer = nullptr;
    bool raw_thinking = false;
    bool parse_tool_calls = true;
    InklingSection section = InklingSection::None;
    char pending_utf8[16]{};
    size_t pending_utf8_len = 0;
    GrowBuffer content_writer;
    GrowBuffer reasoning_writer;
    GrowBuffer tool_raw_writer;
    GrowBuffer tool_store_writer;
    std::vector<ToolCallRecord> tool_calls;
    size_t tool_call_count = 0;
    GrowBuffer lost_text;         // tool blocks that were not a complete call
    bool tool_call_lost = false;
    uint64_t prng_state = 0;

    struct FeedDelta {
        std::string_view reasoning;
        std::string_view content;
    };

    void init(const Tokenizer* tok, bool raw, uint64_t seed) {
        tokenizer = tok;
        raw_thinking = raw;
        parse_tool_calls = true;
        section = InklingSection::None;
        pending_utf8_len = 0;
        content_writer.reset();
        reasoning_writer.reset();
        tool_raw_writer.reset();
        tool_store_writer.reset();
        lost_text.reset();
        tool_calls.clear();
        tool_call_count = 0;
        tool_call_lost = false;
        prng_state = seed;
    }

    // Generation ended inside a tool call (token limit, loop guard): that call was not recorded.
    bool tool_call_unfinished() const { return section == InklingSection::Tool; }

    // "tool_calls" promises complete calls, so it is only used when none was cut off or lost.
    bool finished_with_tool_calls() const {
        return tool_call_count > 0 && !tool_call_lost && !tool_call_unfinished();
    }

    void end_tool_block() {
        section = InklingSection::None;
        if (tool_raw_writer.length > 0 && !parse_and_record_tool_call()) {
            tool_call_lost = true;
            (void)append_utf8_clean(lost_text, tool_raw_writer.slice());
        }
        tool_raw_writer.reset();
    }

    // Once generation is over, malformed tool blocks are handed to the client as plain content.
    void surface_lost_text() {
        (void)content_writer.try_append_slice(lost_text.slice());
        lost_text.reset();
    }

    FeedDelta feed(int32_t token_id) {
        if (token_id == tokenizer->id_eos) {
            if (!raw_thinking && section == InklingSection::Tool) end_tool_block();
            return {};
        }
        if (raw_thinking) {
            return push_utf8_bytes(tokenizer->decode_token_bytes(token_id, false), false);
        }
        if (section == InklingSection::Tool &&
            (token_id == tokenizer->id_message_model || token_id == tokenizer->id_thinking ||
             token_id == tokenizer->id_text || token_id == tokenizer->id_tool_json)) {
            end_tool_block();  // a new section interrupts the call
        }
        if (token_id == tokenizer->id_message_model) {
            section = InklingSection::Header;
            pending_utf8_len = 0;
            return {};
        }
        if (token_id == tokenizer->id_thinking) {
            section = InklingSection::Thinking;
            pending_utf8_len = 0;
            return {};
        }
        if (token_id == tokenizer->id_text) {
            section = InklingSection::Text;
            pending_utf8_len = 0;
            return {};
        }
        if (parse_tool_calls && tokenizer->id_tool_json >= 0 && token_id == tokenizer->id_tool_json) {
            section = InklingSection::Tool;
            tool_raw_writer.reset();
            return {};
        }
        if (token_id == tokenizer->id_end_message) {
            pending_utf8_len = 0;
            if (section == InklingSection::Tool) end_tool_block();
            section = InklingSection::None;
            return {};
        }
        if (section == InklingSection::Header) return {};
        if (section == InklingSection::Tool) {
            (void)tool_raw_writer.try_append_slice(tokenizer->decode_token_bytes(token_id, true));
            return {};
        }
        return push_utf8_bytes(tokenizer->decode_token_bytes(token_id, false), section == InklingSection::Thinking);
    }

    FeedDelta push_utf8_bytes(std::string_view bytes, bool is_reasoning) {
        if (bytes.empty()) return {};
        GrowBuffer& dst = is_reasoning ? reasoning_writer : content_writer;
        const size_t start = dst.length;
        char combined[256];
        size_t off = 0;
        while (off < bytes.size()) {
            std::string_view input;
            if (pending_utf8_len == 0) {
                const size_t take = std::min(bytes.size() - off, sizeof(combined));
                input = bytes.substr(off, take);
                off += take;
            } else {
                std::memcpy(combined, pending_utf8, pending_utf8_len);
                const size_t take = std::min(bytes.size() - off, sizeof(combined) - pending_utf8_len);
                std::memcpy(combined + pending_utf8_len, bytes.data() + off, take);
                input = std::string_view(combined, pending_utf8_len + take);
                off += take;
            }
            const size_t valid_len = valid_utf8_prefix_len(input);
            const size_t rem_len = input.size() - valid_len;
            if (rem_len <= sizeof(pending_utf8)) {
                if (rem_len > 0) std::memcpy(pending_utf8, input.data() + valid_len, rem_len);
                pending_utf8_len = rem_len;
            } else {
                pending_utf8_len = 0;
            }
            if (valid_len > 0) {
                (void)append_utf8_clean(dst, input.substr(0, valid_len));
            }
        }
        if (dst.length == start) return {};
        const std::string_view delta(dst.buffer + start, dst.length - start);
        return is_reasoning ? FeedDelta{delta, {}} : FeedDelta{{}, delta};
    }

    // False if the block is not one complete {"name": ..., "args": ...} object.
    bool parse_and_record_tool_call() {
        const std::string_view raw = tool_raw_writer.slice();
        size_t pos = 0;
        skip_ws(raw, pos);
        if (pos >= raw.size() || raw[pos] != '{') return false;
        ++pos;

        char key_buf[128];
        std::string name_buf;
        std::string_view name_slice;
        std::string_view args_slice = "{}";
        bool closed = false;
        while (pos < raw.size()) {
            skip_ws(raw, pos);
            if (pos < raw.size() && raw[pos] == '}') { closed = true; break; }
            std::string_view k;
            if (!parse_json_string(raw, pos, key_buf, sizeof(key_buf), &k)) break;
            skip_ws(raw, pos);
            if (pos >= raw.size() || raw[pos] != ':') break;
            ++pos;
            skip_ws(raw, pos);

            if (k == "name") {
                name_buf.resize(raw.size());
                if (!parse_json_text(raw, pos, name_buf.data(), name_buf.size(), &name_slice)) return false;
            } else if (k == "args" || k == "arguments") {
                const size_t start = pos;
                skip_json_value(raw, pos);
                args_slice = raw.substr(start, pos - start);
            } else {
                skip_json_value(raw, pos);
            }
            skip_ws(raw, pos);
            if (pos < raw.size() && raw[pos] == ',') ++pos;
        }
        if (!closed || name_slice.empty() || name_slice.size() > 1024) return false;

        ToolCallRecord rec{};
        rec.name_offset = tool_store_writer.length;
        (void)append_utf8_clean(tool_store_writer, name_slice);
        rec.name_len = tool_store_writer.length - rec.name_offset;
        rec.args_offset = tool_store_writer.length;
        (void)append_utf8_clean(tool_store_writer, args_slice);
        rec.args_len = tool_store_writer.length - rec.args_offset;
        fill_random_hex(prng_state, rec.id_hex, sizeof(rec.id_hex));
        tool_calls.push_back(rec);
        ++tool_call_count;
        return true;
    }
};

// Derived numbers shared by the response body, the SSE usage chunk and the log line.
struct Timings {
    double tps = 0.0;
    double acc_pct = 0.0;
    double dl = 1.0;   // tokens per speculative step
};

Timings derive_timings(const GenerateStats& st) {
    Timings t;
    const double dec_toks = static_cast<double>(st.generated_tokens > 0 ? st.generated_tokens - 1 : 0);
    if (st.decode_ms > 0.0) t.tps = dec_toks * 1000.0 / st.decode_ms;
    if (st.total_drafts > 0) t.acc_pct = 100.0 * static_cast<double>(st.total_accepted) / st.total_drafts;
    if (st.spec_steps > 0) t.dl = 1.0 + static_cast<double>(st.total_accepted) / st.spec_steps;
    return t;
}

// Folds a continuation pass into `st`: `kept` tokens of the earlier output remain before it.
void add_continuation_stats(GenerateStats& st, uint32_t kept, const GenerateStats& s2) {
    st.generated_tokens = kept + s2.generated_tokens;
    st.last_token_id = s2.last_token_id;
    st.decode_ms += s2.prefill_ms + s2.decode_ms;
    st.spec_steps += s2.spec_steps;
    st.lookup_steps += s2.lookup_steps;
    st.total_drafts += s2.total_drafts;
    st.total_accepted += s2.total_accepted;
}

enum class DeltaKind { Role, Content, Reasoning, Empty };

ByteWriter chat_sse_frame_prefix(char* sse_buf, std::string_view req_id, int64_t created, std::string_view req_model) {
    ByteWriter bw(sse_buf, kSseFrameBytes);
    bw.append_slice("data: {\"id\":");
    bw.append_json_escaped(req_id);
    bw.append_fmt(",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":", static_cast<long long>(created));
    bw.append_json_escaped(req_model);
    bw.append_slice(",\"choices\":[{\"index\":0,\"delta\":{");
    return bw;
}

bool send_chat_sse_delta(
    int fd, ByteWriter frame_prefix, DeltaKind kind, std::string_view text,
    const char* finish_reason) {
    // Frames live in a fixed buffer: split long text at UTF-8 boundaries.
    while (text.size() > kSseTextChunkBytes) {
        size_t end = kSseTextChunkBytes;
        for (size_t back = 0; back < 3 && (static_cast<uint8_t>(text[end]) & 0xC0) == 0x80; ++back) --end;
        if (!send_chat_sse_delta(fd, frame_prefix, kind, text.substr(0, end), nullptr)) return false;
        text.remove_prefix(end);
    }
    ByteWriter bw = frame_prefix;
    switch (kind) {
        case DeltaKind::Role:
            bw.append_slice("\"role\":"); bw.append_json_escaped(text); break;
        case DeltaKind::Content:
            bw.append_slice("\"content\":"); bw.append_json_escaped(text); break;
        case DeltaKind::Reasoning:
            bw.append_slice("\"reasoning_content\":"); bw.append_json_escaped(text); break;
        case DeltaKind::Empty:
            break;
    }
    bw.append_slice("},\"finish_reason\":");
    if (finish_reason) bw.append_json_escaped(finish_reason);
    else bw.append_slice("null");
    bw.append_slice("}]}\n\n");
    return send_all(fd, bw.slice());
}

bool send_chat_sse_usage(int fd, ByteWriter frame_prefix, const GenerateStats& usage) {
    static constexpr std::string_view kChoicesSuffix = ",\"choices\":[{\"index\":0,\"delta\":{";
    ByteWriter bw = frame_prefix;
    if (bw.length >= kChoicesSuffix.size()) bw.length -= kChoicesSuffix.size();
    const Timings t = derive_timings(usage);
    bw.append_fmt(
        ",\"choices\":[],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
        "\"timings\":{\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.2f,\"cached_tokens\":%u,\"spec_acc_pct\":%.1f,\"spec_dl\":%.2f}}\n\n",
        usage.prompt_tokens, usage.generated_tokens,
        usage.prompt_tokens + usage.generated_tokens, usage.cached_tokens,
        usage.prefill_ms, usage.decode_ms, t.tps, usage.cached_tokens, t.acc_pct, t.dl);
    return send_all(fd, bw.slice());
}

// Ends a stream that already sent its 200 with an OpenAI-style error event.
void send_sse_error(int fd, std::string_view message) {
    char buf[1024];
    ByteWriter bw(buf, sizeof(buf));
    bw.append_slice("data: {\"error\":{\"message\":");
    bw.append_json_escaped(message);
    bw.append_slice(",\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n");
    (void)send_all(fd, bw.slice());
}

// SSE comments that keep idle connections open while tokens produce no visible output (tool
// arguments are sent only once the call is complete). Clients ignore comment lines.
struct SseKeepalive {
    int fd;
    uint64_t interval_ns;
    uint64_t last_ns = clock_monotonic_ns();

    void sent() { last_ns = clock_monotonic_ns(); }
    bool tick() {
        const uint64_t now = clock_monotonic_ns();
        if (interval_ns == 0 || now - last_ns < interval_ns) return true;
        last_ns = now;
        return send_all(fd, ": keep-alive\n\n");
    }
};

constexpr const char* kConstraintDeadEnd = "Constrained decoding reached a state no token can continue";

// The non-streaming chat.completion reply, for both the batched and the exclusive path.
void send_chat_response(int fd, const InklingStreamParser& parser, std::string_view req_id, int64_t created,
                        std::string_view req_model, const char* finish_reason, const GenerateStats& stats,
                        char* fixed_buf, size_t fixed_cap) {
    const size_t text_bytes = parser.content_writer.length + parser.reasoning_writer.length + parser.tool_store_writer.length;
    ReplyBuffer reply(fixed_buf, fixed_cap, 6 * text_bytes + 128 * parser.tool_call_count + 8192);
    ByteWriter bw(reply.ptr, reply.cap);
    bool ok = true;
    ok = ok && bw.try_append_slice("{\"id\":");
    ok = ok && bw.try_append_json_escaped(req_id);
    ok = ok && bw.try_append_fmt(",\"object\":\"chat.completion\",\"created\":%lld,\"model\":", static_cast<long long>(created));
    ok = ok && bw.try_append_json_escaped(req_model);
    ok = ok && bw.try_append_slice(",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
    if (parser.content_writer.length > 0 || parser.tool_call_count == 0) {
        ok = ok && bw.try_append_json_escaped(parser.content_writer.slice());
    } else {
        ok = ok && bw.try_append_slice("null");
    }
    if (parser.reasoning_writer.length > 0) {
        ok = ok && bw.try_append_slice(",\"reasoning_content\":");
        ok = ok && bw.try_append_json_escaped(parser.reasoning_writer.slice());
    }
    if (parser.tool_call_count > 0) {
        ok = ok && bw.try_append_slice(",\"tool_calls\":[");
        for (size_t ti = 0; ti < parser.tool_call_count && ok; ++ti) {
            if (ti > 0) ok = ok && bw.try_append_byte(',');
            const ToolCallRecord& tc = parser.tool_calls[ti];
            ok = ok && bw.try_append_slice("{\"id\":\"call_");
            ok = ok && bw.try_append_slice(std::string_view(tc.id_hex, sizeof(tc.id_hex)));
            ok = ok && bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":");
            ok = ok && bw.try_append_json_escaped(parser.tool_store_writer.slice().substr(tc.name_offset, tc.name_len));
            ok = ok && bw.try_append_slice(",\"arguments\":");
            ok = ok && bw.try_append_json_escaped(parser.tool_store_writer.slice().substr(tc.args_offset, tc.args_len));
            ok = ok && bw.try_append_slice("}}");
        }
        ok = ok && bw.try_append_byte(']');
    }
    const Timings t = derive_timings(stats);
    ok = ok && bw.try_append_slice("},\"finish_reason\":");
    ok = ok && bw.try_append_json_escaped(finish_reason);
    ok = ok && bw.try_append_fmt(
        "}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,\"prompt_tokens_details\":{\"cached_tokens\":%u}},"
        "\"timings\":{\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.2f,\"cached_tokens\":%u,\"spec_acc_pct\":%.1f,\"spec_dl\":%.2f}}",
        stats.prompt_tokens, stats.generated_tokens, stats.prompt_tokens + stats.generated_tokens, stats.cached_tokens,
        stats.prefill_ms, stats.decode_ms, t.tps, stats.cached_tokens, t.acc_pct, t.dl);
    if (!ok) {
        send_error_json(fd, 500, "Response exceeded available memory", "server_error", fixed_buf, fixed_cap);
        return;
    }
    send_json_response(fd, 200, bw.slice());
}

bool send_chat_sse_tool_calls(int fd, ByteWriter frame_prefix, const InklingStreamParser& parser) {
    constexpr size_t kArgChunkBytes = 4096;
    for (size_t ti = 0; ti < parser.tool_call_count; ++ti) {
        const ToolCallRecord& tc = parser.tool_calls[ti];
        const std::string_view tname(parser.tool_store_writer.buffer + tc.name_offset, tc.name_len);
        const std::string_view targs(parser.tool_store_writer.buffer + tc.args_offset, tc.args_len);

        size_t first_end = std::min(targs.size(), kArgChunkBytes);
        if (first_end < targs.size()) {
            for (size_t back = 0; back < 4 && first_end > 1 && (static_cast<uint8_t>(targs[first_end]) & 0xC0) == 0x80; ++back) --first_end;
        }
        ByteWriter bw = frame_prefix;
        bool ok = true;
        ok = ok && bw.try_append_fmt("\"tool_calls\":[{\"index\":%zu,\"id\":\"call_", ti);
        ok = ok && bw.try_append_slice(std::string_view(tc.id_hex, sizeof(tc.id_hex)));
        ok = ok && bw.try_append_slice("\",\"type\":\"function\",\"function\":{\"name\":");
        ok = ok && bw.try_append_json_escaped(tname);
        ok = ok && bw.try_append_slice(",\"arguments\":");
        ok = ok && bw.try_append_json_escaped(targs.substr(0, first_end));
        ok = ok && bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
        if (!ok || !send_all(fd, bw.slice())) return false;

        size_t off = first_end;
        while (off < targs.size()) {
            size_t end = std::min(targs.size(), off + kArgChunkBytes);
            if (end < targs.size()) {
                for (size_t back = 0; back < 4 && end > off + 1 && (static_cast<uint8_t>(targs[end]) & 0xC0) == 0x80; ++back) --end;
            }
            bw = frame_prefix;
            ok = true;
            ok = ok && bw.try_append_fmt("\"tool_calls\":[{\"index\":%zu,\"function\":{\"arguments\":", ti);
            ok = ok && bw.try_append_json_escaped(targs.substr(off, end - off));
            ok = ok && bw.try_append_slice("}}]},\"finish_reason\":null}]}\n\n");
            if (!ok || !send_all(fd, bw.slice())) return false;
            off = end;
        }
    }
    return true;
}

inline size_t utf8_safe_holdback_end(std::string_view full, size_t emitted_len, size_t hold) {
    if (full.size() <= emitted_len + hold) return emitted_len;
    size_t send_end = full.size() - hold;
    if (hold > 0) {
        while (send_end > emitted_len && (static_cast<uint8_t>(full[send_end]) & 0xC0u) == 0x80u) {
            --send_end;
        }
    }
    return send_end;
}

enum class ToolChoiceMode : uint8_t { Auto, None, Required };

bool parse_tool_choice(std::string_view body, size_t& pos, ToolChoiceMode* out,
                       char* forced_name_buf = nullptr, size_t forced_name_cap = 0,
                       std::string_view* forced_name_out = nullptr) {
    if (forced_name_out) *forced_name_out = {};
    skip_ws(body, pos);
    if (pos >= body.size()) return false;
    if (body[pos] == '"') {
        char tc_buf[32];
        std::string_view s;
        if (!parse_json_string(body, pos, tc_buf, sizeof(tc_buf), &s)) return false;
        if (s == "auto") { *out = ToolChoiceMode::Auto; return true; }
        if (s == "none") { *out = ToolChoiceMode::None; return true; }
        if (s == "required") { *out = ToolChoiceMode::Required; return true; }
        return false;
    }
    const size_t start = pos;
    skip_json_value(body, pos);
    const std::string_view raw = trim_ascii_ws(body.substr(start, pos - start));
    if (raw == "null") { *out = ToolChoiceMode::Auto; return true; }
    if (raw.size() >= 2 && raw.front() == '{' && raw.back() == '}') {
        char type_buf[32];
        std::string_view tc_type;
        if (!extract_string_field(raw, "type", type_buf, sizeof(type_buf), &tc_type) || tc_type != "function") {
            return false;
        }
        std::string_view fn_raw;
        if (!extract_raw_field(raw, "function", &fn_raw)) return false;
        fn_raw = trim_ascii_ws(fn_raw);
        if (fn_raw.size() < 2 || fn_raw.front() != '{' || fn_raw.back() != '}') return false;
        char local_name_buf[256];
        char* dst_buf = (forced_name_buf && forced_name_cap > 0) ? forced_name_buf : local_name_buf;
        const size_t dst_cap = (forced_name_buf && forced_name_cap > 0) ? forced_name_cap : sizeof(local_name_buf);
        std::string_view fn_name;
        if (!extract_string_field(fn_raw, "name", dst_buf, dst_cap, &fn_name) || fn_name.empty()) {
            return false;
        }
        *out = ToolChoiceMode::Required;
        if (forced_name_out) *forced_name_out = fn_name;
        return true;
    }
    return false;
}

bool filter_tools_by_name(std::string_view tools_json, std::string_view target_name, std::string* out_filtered) {
    tools_json = trim_ascii_ws(tools_json);
    if (tools_json.size() < 2 || tools_json.front() != '[' || target_name.empty()) return false;
    size_t tp = 1;
    while (tp < tools_json.size()) {
        skip_ws(tools_json, tp);
        if (tp >= tools_json.size() || tools_json[tp] == ']') break;
        const size_t t_start = tp;
        skip_json_value(tools_json, tp);
        if (tp == t_start && tools_json[tp] != ',') break;
        const std::string_view tool_obj = trim_ascii_ws(tools_json.substr(t_start, tp - t_start));
        if (tool_obj.size() >= 2 && tool_obj.front() == '{') {
            std::string_view fn_obj = tool_obj;
            (void)extract_raw_field(tool_obj, "function", &fn_obj);
            char tname_buf[256];
            std::string_view tname;
            if (extract_string_field(fn_obj, "name", tname_buf, sizeof(tname_buf), &tname) && tname == target_name) {
                if (out_filtered) {
                    out_filtered->clear();
                    out_filtered->reserve(tool_obj.size() + 2);
                    out_filtered->push_back('[');
                    out_filtered->append(tool_obj.data(), tool_obj.size());
                    out_filtered->push_back(']');
                }
                return true;
            }
        }
        skip_ws(tools_json, tp);
        if (tp < tools_json.size() && tools_json[tp] == ',') ++tp;
    }
    return false;
}

bool json_array_has_items(std::string_view arr) {
    if (arr.size() < 2 || arr[0] != '[') return false;
    size_t p = 1;
    skip_ws(arr, p);
    return p < arr.size() && arr[p] != ']';
}

void append_encoded_segment(
    const Tokenizer& tokenizer, std::string_view text, bool parse_special,
    ServerBuffers& buffers, size_t& out_len, bool& overflow) {
    if (text.empty() || overflow) return;
    if (out_len >= kPromptTokensMax) { overflow = true; return; }
    const size_t added = tokenizer.encode_into(text, parse_special, buffers.tok_scratch,
                                               buffers.prompt_tokens + out_len, kPromptTokensMax - out_len);
    out_len += added;
    if (out_len >= kPromptTokensMax) overflow = true;
}

std::mutex g_image_gate_mu;
std::condition_variable g_image_gate_cv;
int g_image_gate_used = 0;

// Decoded images of one request, in prompt order. Holds a place in the image gate, which bounds
// the host memory of concurrent image requests, until release().
struct RequestImages {
    PreprocessedImage items[kMaxImagesPerRequest]{};
    size_t count = 0;
    bool gated = false;

    RequestImages() = default;
    RequestImages(const RequestImages&) = delete;
    RequestImages& operator=(const RequestImages&) = delete;
    ~RequestImages() { release(); }

    void release() {
        for (size_t i = 0; i < count; ++i) items[i].deinit();
        count = 0;
        if (!gated) return;
        gated = false;
        std::lock_guard<std::mutex> lk(g_image_gate_mu);
        --g_image_gate_used;
        g_image_gate_cv.notify_one();
    }
};

struct ChatEncodeResult {
    size_t prompt_len = 0;
    uint32_t system_prefix_tokens = 0;
    bool overflow = false;
    const char* error = nullptr;  // the request is unusable: answer 400 with this message
};

bool is_image_part(std::string_view part_obj) {
    char ptype_buf[32];
    std::string_view ptype;
    return extract_string_field(part_obj, "type", ptype_buf, sizeof(ptype_buf), &ptype) &&
           (ptype == "image_url" || ptype == "image" || ptype == "input_image");
}

// Image parts of all messages, in the order encode_chat_template_zero_alloc visits them.
void collect_image_parts(std::string_view messages_json, std::vector<std::string_view>& out) {
    if (messages_json.size() < 2 || messages_json[0] != '[') return;
    size_t pos = 1;
    while (pos < messages_json.size()) {
        skip_ws(messages_json, pos);
        if (pos >= messages_json.size() || messages_json[pos] != '{') return;
        const size_t start = pos;
        skip_json_value(messages_json, pos);
        std::string_view content;
        if (extract_raw_field(messages_json.substr(start, pos - start), "content", &content) &&
            !content.empty() && content[0] == '[') {
            size_t cp = 1;
            while (cp < content.size()) {
                skip_ws(content, cp);
                if (cp >= content.size() || content[cp] == ']') break;
                const size_t ps = cp;
                skip_json_value(content, cp);
                const std::string_view part = content.substr(ps, cp - ps);
                if (!part.empty() && part[0] == '{' && is_image_part(part)) out.push_back(part);
                skip_ws(content, cp);
                if (cp < content.size() && content[cp] == ',') ++cp;
                if (cp == ps) break;
            }
        }
        skip_ws(messages_json, pos);
        if (pos < messages_json.size() && messages_json[pos] == ',') ++pos;
    }
}

std::string_view image_part_source(std::string_view part_obj, char* buf, size_t cap) {
    std::string_view src, iu_raw;
    if (extract_raw_field(part_obj, "image_url", &iu_raw)) {
        if (!iu_raw.empty() && iu_raw[0] == '{') {
            (void)extract_string_field(iu_raw, "url", buf, cap, &src);
        } else if (!iu_raw.empty() && iu_raw[0] == '"') {
            size_t ip = 0;
            (void)parse_json_string(iu_raw, ip, buf, cap, &src);
        }
    }
    if (src.empty()) (void)extract_string_field(part_obj, "image", buf, cap, &src);
    if (src.empty()) (void)extract_string_field(part_obj, "url", buf, cap, &src);
    return src;
}

// Downloads and decodes a request's images. Runs before any engine lock is taken, so a slow image
// host delays only its own request. Returns false once an error was sent (or nobody is waiting).
bool prepare_request_images(int fd, const std::vector<std::string_view>& parts, const ServerConfig& config,
                            RequestImages& images, char* err_buf, size_t err_cap) {
    if (parts.empty()) return true;
    if (parts.size() > kMaxImagesPerRequest) {
        send_error_json(fd, 400, "Too many images (at most 16 per request)", "invalid_request_error", err_buf, err_cap);
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(g_image_gate_mu);
        while (g_image_gate_used >= kMaxImageRequests) {
            g_image_gate_cv.wait_for(lk, std::chrono::milliseconds(200));
            if (request_abandoned(fd)) return false;
        }
        ++g_image_gate_used;
        images.gated = true;
    }
    const uint64_t deadline_ns = clock_monotonic_ns() + static_cast<uint64_t>(config.image_timeout_ms) * 1000000ULL;
    for (const std::string_view part : parts) {
        if (request_abandoned(fd)) return false;
        std::unique_ptr<char[]> src_buf(new char[part.size() + 1]);
        const std::string_view src = image_part_source(part, src_buf.get(), part.size() + 1);
        if (src.empty() || clock_monotonic_ns() >= deadline_ns ||
            !preprocess_image_source(src, images.items[images.count], deadline_ns)) {
            images.release();
            send_error_json(fd, 400, "Failed to fetch or decode image input", "invalid_request_error", err_buf, err_cap);
            return false;
        }
        ++images.count;
    }
    return true;
}

ChatEncodeResult encode_chat_template_zero_alloc(
    const Tokenizer& tokenizer,
    std::string_view messages_json,
    std::string_view tools_json,
    std::string_view effort,
    bool keep_history_thinking,
    bool enable_thinking,
    ServerBuffers& buffers,
    RequestImages* images) {
    size_t out_len = 0;
    size_t next_image = 0;
    bool overflow = false;
    const char* error = nullptr;
    char* scratch = buffers.scratch_str_buf;
    std::unordered_map<std::string, std::string> tool_name_by_id;  // latest call wins: ids may be reused

    if (json_array_has_items(tools_json)) {
        append_encoded_segment(tokenizer, "<|message_system|>tool_declare<|content_xml|>", true, buffers, out_len, overflow);
        ByteWriter rw(buffers.render_buf, kPromptRenderBytes);
        bool ok = rw.try_append_byte('[');
        size_t tp = 1;
        uint32_t emitted_tools = 0;
        while (tp < tools_json.size() && ok) {
            skip_ws(tools_json, tp);
            if (tp >= tools_json.size() || tools_json[tp] == ']') break;
            const size_t t_start = tp;
            skip_json_value(tools_json, tp);
            if (tp == t_start && tools_json[tp] != ',') break;
            const std::string_view tool_obj = tools_json.substr(t_start, tp - t_start);
            if (tool_obj.size() >= 2 && tool_obj[0] == '{') {
                std::string_view fn_obj = tool_obj;
                (void)extract_raw_field(tool_obj, "function", &fn_obj);
                char type_buf[64], tname_buf[256];
                std::string_view ttype = "function", tname = "", tdesc = "", tparams = "{}";
                (void)extract_string_field(tool_obj, "type", type_buf, sizeof(type_buf), &ttype);
                (void)extract_string_field(fn_obj, "name", tname_buf, sizeof(tname_buf), &tname);
                if (extract_text_field(fn_obj, "description", scratch, kScratchStringBytes, &tdesc) == TextField::Bad) {
                    error = "A tool description is not a valid JSON string";
                }
                (void)extract_raw_field(fn_obj, "parameters", &tparams);

                if (emitted_tools > 0) ok = ok && rw.try_append_byte(',');
                ok = ok && rw.try_append_slice("{\"description\":");
                ok = ok && rw.try_append_json_escaped(tdesc);
                ok = ok && rw.try_append_slice(",\"name\":");
                ok = ok && rw.try_append_json_escaped(tname);
                ok = ok && rw.try_append_slice(",\"parameters\":");
                ok = ok && rw.try_append_slice(tparams);
                ok = ok && rw.try_append_slice(",\"type\":");
                ok = ok && rw.try_append_json_escaped(ttype);
                ok = ok && rw.try_append_byte('}');
                ++emitted_tools;
            }
            skip_ws(tools_json, tp);
            if (tp < tools_json.size() && tools_json[tp] == ',') ++tp;
        }
        ok = ok && rw.try_append_byte(']');
        if (!ok) overflow = true;
        else append_encoded_segment(tokenizer, rw.slice(), false, buffers, out_len, overflow);
        append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
    }

    uint32_t system_prefix_tokens = static_cast<uint32_t>(std::min<size_t>(out_len, UINT32_MAX));
    bool effort_emitted = false;
    char effort_render[128];
    size_t pos = 1;
    while (pos < messages_json.size() && !overflow && !error) {
        skip_ws(messages_json, pos);
        if (pos >= messages_json.size() || messages_json[pos] == ']') break;
        if (messages_json[pos] != '{') {
            error = "Each entry of 'messages' must be an object";
            break;
        }
        const size_t obj_start = pos;
        skip_json_value(messages_json, pos);
        const std::string_view msg_obj = messages_json.substr(obj_start, pos - obj_start);

        std::string_view role_raw, name_raw, tcid_raw, rc_raw, tc_arr, c_raw;
        bool has_content = false;
        {
            size_t mp = 1;  // msg_obj[0] == '{'
            char mk_buf[64];
            while (mp < msg_obj.size()) {
                skip_ws(msg_obj, mp);
                if (mp >= msg_obj.size() || msg_obj[mp] != '"') break;
                const size_t ks = mp;
                std::string_view mk;
                const bool mk_ok = parse_json_string(msg_obj, mp, mk_buf, sizeof(mk_buf), &mk);
                if (!mk_ok) { mp = ks; skip_json_value(msg_obj, mp); }
                skip_ws(msg_obj, mp);
                if (mp >= msg_obj.size() || msg_obj[mp] != ':') break;
                ++mp;
                skip_ws(msg_obj, mp);
                const size_t vs = mp;
                skip_json_value(msg_obj, mp);
                if (mk_ok) {
                    const std::string_view val = msg_obj.substr(vs, mp - vs);
                    if (mk == "role" && role_raw.empty()) role_raw = val;
                    else if (mk == "name" && name_raw.empty()) name_raw = val;
                    else if (mk == "tool_call_id" && tcid_raw.empty()) tcid_raw = val;
                    else if (mk == "reasoning_content" && rc_raw.empty()) rc_raw = val;
                    else if (mk == "tool_calls" && tc_arr.empty()) tc_arr = val;
                    else if (mk == "content" && !has_content) { c_raw = val; has_content = true; }
                }
                skip_ws(msg_obj, mp);
                if (mp < msg_obj.size() && msg_obj[mp] == ',') ++mp;
            }
        }

        char role_buf[32];
        std::string_view role = "user";
        if (!role_raw.empty()) {
            size_t rp = 0;
            (void)parse_json_string(role_raw, rp, role_buf, sizeof(role_buf), &role);
        }
        const bool is_sys = (role == "system" || role == "developer");
        if (!effort_emitted && !is_sys) {
            ByteWriter ew(effort_render, sizeof(effort_render));
            (void)Tokenizer::try_emit_thinking_effort(ew, effort);
            append_encoded_segment(tokenizer, ew.slice(), true, buffers, out_len, overflow);
            effort_emitted = true;
            system_prefix_tokens = static_cast<uint32_t>(std::min<size_t>(out_len, UINT32_MAX));
        }

        const std::string_view role_tok = (role == "user")      ? "<|message_user|>"
                                        : (role == "assistant") ? "<|message_model|>"
                                        : is_sys                ? "<|message_system|>"
                                        : (role == "tool")      ? "<|message_tool|>"
                                                                : "<|message_user|>";

        char name_buf[256];
        std::string_view resolved_name;
        bool has_resolved_name = false;
        if (!name_raw.empty()) {
            size_t np = 0;
            has_resolved_name = parse_json_string(name_raw, np, name_buf, sizeof(name_buf), &resolved_name);
        }
        if (role == "tool" && (!has_resolved_name || resolved_name.empty()) && !tcid_raw.empty() && tcid_raw[0] == '"') {
            std::string_view tcid;
            size_t tp2 = 0;
            if (parse_json_text(tcid_raw, tp2, scratch, kScratchStringBytes, &tcid)) {
                const auto it = tool_name_by_id.find(std::string(tcid));
                if (it != tool_name_by_id.end()) {
                    has_resolved_name = true;
                    resolved_name = it->second;
                }
            }
        }

        const bool is_assistant = (role == "assistant");
        bool emitted_assistant_block = false;
        bool has_reasoning = false;
        if (is_assistant && keep_history_thinking && !rc_raw.empty() && rc_raw[0] == '"') {
            std::string_view rc;
            size_t rcp = 0;
            if (!parse_json_text(rc_raw, rcp, scratch, kScratchStringBytes, &rc)) {
                error = "A message has reasoning_content that is not a valid JSON string";
            } else if (!rc.empty()) {
                has_reasoning = true;
                emitted_assistant_block = true;
                append_encoded_segment(tokenizer, role_tok, true, buffers, out_len, overflow);
                if (has_resolved_name) append_encoded_segment(tokenizer, resolved_name, false, buffers, out_len, overflow);
                append_encoded_segment(tokenizer, "<|content_thinking|>", true, buffers, out_len, overflow);
                append_encoded_segment(tokenizer, rc, false, buffers, out_len, overflow);
                append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
            }
        }

        const bool has_tool_calls = is_assistant && !tc_arr.empty() && json_array_has_items(tc_arr);

        if (has_content) {
            if (!c_raw.empty() && c_raw[0] == '"') {
                size_t cp = 0;
                std::string_view cs;
                if (!parse_json_text(c_raw, cp, scratch, kScratchStringBytes, &cs)) {
                    error = "A message has content that is not a valid JSON string";
                } else {
                    if (!cs.empty() || !(is_assistant && (has_tool_calls || has_reasoning))) {
                        emitted_assistant_block = true;
                        append_encoded_segment(tokenizer, role_tok, true, buffers, out_len, overflow);
                        if (has_resolved_name) append_encoded_segment(tokenizer, resolved_name, false, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, "<|content_text|>", true, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, cs, false, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
                    }
                }
            } else if (!c_raw.empty() && c_raw[0] == '[') {
                size_t ap = 1;
                while (ap < c_raw.size() && !overflow && !error) {
                    skip_ws(c_raw, ap);
                    if (ap >= c_raw.size() || c_raw[ap] == ']') break;
                    const size_t part_start = ap;
                    if (c_raw[ap] == '"') {
                        std::string_view ps;
                        if (!parse_json_text(c_raw, ap, scratch, kScratchStringBytes, &ps)) {
                            error = "A message has a content part that is not a valid JSON string";
                        } else {
                            emitted_assistant_block = true;
                            append_encoded_segment(tokenizer, role_tok, true, buffers, out_len, overflow);
                            if (has_resolved_name) append_encoded_segment(tokenizer, resolved_name, false, buffers, out_len, overflow);
                            append_encoded_segment(tokenizer, "<|content_text|>", true, buffers, out_len, overflow);
                            append_encoded_segment(tokenizer, ps, false, buffers, out_len, overflow);
                            append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
                        }
                    } else if (c_raw[ap] == '{') {
                        const size_t ps_start = ap;
                        skip_json_value(c_raw, ap);
                        const std::string_view part_obj = c_raw.substr(ps_start, ap - ps_start);
                        if (is_image_part(part_obj)) {
                            // Decoded beforehand by prepare_request_images, in this same order.
                            if (images == nullptr || next_image >= images->count) {
                                error = "Image input is not supported here";
                                break;
                            }
                            const int n_img_toks = images->items[next_image++].num_tokens;
                            emitted_assistant_block = true;
                            append_encoded_segment(tokenizer, role_tok, true, buffers, out_len, overflow);
                            if (has_resolved_name) append_encoded_segment(tokenizer, resolved_name, false, buffers, out_len, overflow);
                            append_encoded_segment(tokenizer, "<|content_image|>", true, buffers, out_len, overflow);
                            if (out_len + static_cast<size_t>(n_img_toks) > kPromptTokensMax) {
                                overflow = true;
                            } else {
                                for (int it = 0; it < n_img_toks; ++it) {
                                    buffers.prompt_tokens[out_len++] = IMAGE_TOKEN_ID;
                                }
                            }
                            append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
                        } else {
                            std::string_view ts;
                            const TextField tf = extract_text_field(part_obj, "text", scratch, kScratchStringBytes, &ts);
                            if (tf == TextField::Bad) error = "A message has a text part that is not a valid JSON string";
                            if (tf == TextField::Ok) {
                                emitted_assistant_block = true;
                                append_encoded_segment(tokenizer, role_tok, true, buffers, out_len, overflow);
                                if (has_resolved_name) append_encoded_segment(tokenizer, resolved_name, false, buffers, out_len, overflow);
                                append_encoded_segment(tokenizer, "<|content_text|>", true, buffers, out_len, overflow);
                                append_encoded_segment(tokenizer, ts, false, buffers, out_len, overflow);
                                append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
                            }
                        }
                    } else {
                        skip_json_value(c_raw, ap);
                    }
                    skip_ws(c_raw, ap);
                    if (ap < c_raw.size() && c_raw[ap] == ',') ++ap;
                    if (ap == part_start) break;
                }
            } else if (!c_raw.empty() && c_raw != "null") {
                error = "Message content must be a string, an array of parts or null";
            }
        }

        if (has_tool_calls) {
            size_t tcp = 1;
            while (tcp < tc_arr.size() && !overflow && !error) {
                skip_ws(tc_arr, tcp);
                if (tcp >= tc_arr.size() || tc_arr[tcp] == ']') break;
                const size_t tc_start = tcp;
                skip_json_value(tc_arr, tcp);
                if (tcp == tc_start && tc_arr[tcp] != ',') break;
                const std::string_view tc_obj = tc_arr.substr(tc_start, tcp - tc_start);
                std::string_view fn_obj;
                if (extract_raw_field(tc_obj, "function", &fn_obj)) {
                    char fname_buf[256];
                    std::string_view fname;
                    if (extract_string_field(fn_obj, "name", fname_buf, sizeof(fname_buf), &fname)) {
                        std::string_view call_id;
                        if (extract_text_field(tc_obj, "id", scratch, kScratchStringBytes, &call_id) == TextField::Ok && !call_id.empty()) {
                            tool_name_by_id[std::string(call_id)] = std::string(fname);
                        }
                        emitted_assistant_block = true;
                        append_encoded_segment(tokenizer, "<|message_model|>", true, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, fname, false, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, "<|content_invoke_tool_json|>", true, buffers, out_len, overflow);
                        ByteWriter tw(buffers.render_buf, kPromptRenderBytes);
                        bool tok_ok = tw.try_append_slice("{\"name\":");
                        tok_ok = tok_ok && tw.try_append_json_escaped(fname);
                        tok_ok = tok_ok && tw.try_append_slice(",\"args\":");
                        std::string_view args_raw;
                        if (extract_raw_field(fn_obj, "arguments", &args_raw)) {
                            if (!args_raw.empty() && args_raw[0] == '"') {
                                size_t ap2 = 0;
                                std::string_view args_str;
                                if (parse_json_text(args_raw, ap2, scratch, kScratchStringBytes, &args_str)) {
                                    const std::string_view trimmed = trim_ascii_ws(args_str);
                                    tok_ok = tok_ok && tw.try_append_slice(trimmed.empty() ? "{}" : trimmed);
                                } else {
                                    error = "A tool call has arguments that are not a valid JSON string";
                                }
                            } else {
                                tok_ok = tok_ok && tw.try_append_slice(args_raw);
                            }
                        } else {
                            tok_ok = tok_ok && tw.try_append_slice("{}");
                        }
                        tok_ok = tok_ok && tw.try_append_byte('}');
                        if (!tok_ok) overflow = true;
                        else append_encoded_segment(tokenizer, tw.slice(), false, buffers, out_len, overflow);
                        append_encoded_segment(tokenizer, "<|end_message|>", true, buffers, out_len, overflow);
                    }
                }
                skip_ws(tc_arr, tcp);
                if (tcp < tc_arr.size() && tc_arr[tcp] == ',') ++tcp;
            }
        }

        if (is_assistant && emitted_assistant_block) {
            append_encoded_segment(tokenizer, "<|content_model_end_sampling|>", true, buffers, out_len, overflow);
        }
        if (is_sys && !effort_emitted) {
            system_prefix_tokens = static_cast<uint32_t>(std::min<size_t>(out_len, UINT32_MAX));
        }

        skip_ws(messages_json, pos);
        if (pos < messages_json.size() && messages_json[pos] == ',') ++pos;
    }

    if (error) return {out_len, system_prefix_tokens, overflow, error};
    if (!effort_emitted && !overflow) {
        ByteWriter ew(effort_render, sizeof(effort_render));
        (void)Tokenizer::try_emit_thinking_effort(ew, effort);
        append_encoded_segment(tokenizer, ew.slice(), true, buffers, out_len, overflow);
        system_prefix_tokens = static_cast<uint32_t>(std::min<size_t>(out_len, UINT32_MAX));
    }
    if (!enable_thinking && !overflow) {
        append_encoded_segment(tokenizer, "<|message_model|><|content_text|>", true, buffers, out_len, overflow);
    }
    return {out_len, system_prefix_tokens, overflow, nullptr};
}

struct ParsedHttp {
    std::string_view method;
    std::string_view path;
    std::string_view auth_header;
    std::string_view body;
};

// Without a configured key every request is accepted (an Authorization header is ignored).
bool auth_header_authorized(std::string_view auth_header, std::string_view api_key) {
    if (api_key.empty()) return true;
    static constexpr std::string_view kPrefix = "Bearer ";
    return auth_header.size() >= kPrefix.size() &&
           eql_ignore_case(auth_header.substr(0, kPrefix.size()), kPrefix) &&
           constant_time_eql(auth_header.substr(kPrefix.size()), api_key);
}

bool request_authorized(const ParsedHttp& req, const ServerConfig& config) {
    return auth_header_authorized(req.auth_header, config.api_key);
}

enum class HttpReadStatus { Ok, Unauthorized, BadRequest, PayloadTooLarge, HeaderFieldsTooLarge, NotImplemented, Busy, Closed };

// Connections beyond kMaxWorkRequests are kept for reading headers and answering GETs, so
// /health still works while every request slot is taken.
constexpr int kMaxWorkRequests = 16;
constexpr int kReservedConns = 8;
std::atomic<int> g_work_requests{0};

struct WorkPermit {
    bool held = false;
    bool acquire() {
        if (g_work_requests.fetch_add(1, std::memory_order_acq_rel) >= kMaxWorkRequests) {
            g_work_requests.fetch_sub(1, std::memory_order_acq_rel);
            return false;
        }
        return held = true;
    }
    ~WorkPermit() { if (held) g_work_requests.fetch_sub(1, std::memory_order_acq_rel); }
};

// recv() that gives up (returns 0) after 30 s of silence or once deadline_ns has passed.
ssize_t recv_until(int fd, char* dst, size_t n, uint64_t deadline_ns) {
    constexpr uint64_t kIdleMs = 30000;
    for (;;) {
        const uint64_t now = clock_monotonic_ns();
        if (now >= deadline_ns) return 0;
        pollfd pfd{fd, POLLIN, 0};
        const int pr = ::poll(&pfd, 1, static_cast<int>(std::min<uint64_t>(kIdleMs, (deadline_ns - now) / 1000000ULL + 1)));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) return pr;
        const ssize_t got = ::recv(fd, dst, n, 0);
        if (got < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
        return got;
    }
}

struct HttpReadResult {
    HttpReadStatus status = HttpReadStatus::Closed;
    ParsedHttp req{};
    const char* err_msg = "";
};

HttpReadResult read_http_request(
    int fd, char* buffer, size_t buf_cap, uint32_t header_timeout_ms,
    std::string_view api_key, WorkPermit& permit) {
    SQUID_ASSERT(fd >= 0 && buf_cap > 4096);
    size_t received = 0;
    size_t header_end = SIZE_MAX;

    const uint64_t header_deadline = clock_monotonic_ns() + static_cast<uint64_t>(header_timeout_ms) * 1000000ULL;
    while (header_end == SIZE_MAX) {
        if (received >= 65536) return {HttpReadStatus::HeaderFieldsTooLarge, {}, "HTTP headers exceed 64 KiB limit"};
        const size_t want = std::min<size_t>(8192, buf_cap - received);
        const ssize_t n = recv_until(fd, buffer + received, want, header_deadline);
        if (n <= 0) return {HttpReadStatus::Closed, {}, ""};
        const size_t scan_start = (received >= 3) ? (received - 3) : 0;
        received += static_cast<size_t>(n);
        const std::string_view seg(buffer + scan_start, received - scan_start);
        const size_t off = seg.find("\r\n\r\n");
        if (off != std::string_view::npos) header_end = scan_start + off;
    }
    if (header_end > 65536) return {HttpReadStatus::HeaderFieldsTooLarge, {}, "HTTP headers exceed 64 KiB limit"};

    const std::string_view hdr_block(buffer, header_end);
    const size_t line_end_pos = hdr_block.find("\r\n");
    const size_t line_end = (line_end_pos == std::string_view::npos) ? hdr_block.size() : line_end_pos;
    const std::string_view req_line = hdr_block.substr(0, line_end);
    const size_t sp1 = req_line.find(' ');
    if (sp1 == std::string_view::npos) return {HttpReadStatus::BadRequest, {}, "Malformed HTTP request line"};
    const size_t sp2 = req_line.find(' ', sp1 + 1);
    if (sp2 == std::string_view::npos) return {HttpReadStatus::BadRequest, {}, "Malformed HTTP request line"};

    const std::string_view method = req_line.substr(0, sp1);
    const std::string_view full_path = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    const size_t q = full_path.find('?');
    const std::string_view path = (q == std::string_view::npos) ? full_path : full_path.substr(0, q);

    size_t content_len = 0;
    bool has_content_len = false;
    std::string_view auth_header;
    bool expect_continue = false;
    bool has_te = false;

    size_t pos = (line_end + 2 <= hdr_block.size()) ? (line_end + 2) : hdr_block.size();
    uint32_t header_count = 0;
    while (pos < hdr_block.size()) {
        if (header_count >= 128) {
            return {HttpReadStatus::HeaderFieldsTooLarge, {}, "Too many HTTP headers (limit 128)"};
        }
        ++header_count;
        const size_t nr = hdr_block.find("\r\n", pos);
        const std::string_view line = (nr == std::string_view::npos) ? hdr_block.substr(pos) : hdr_block.substr(pos, nr - pos);
        const size_t colon = line.find(':');
        if (colon != std::string_view::npos) {
            const std::string_view hname = trim_ascii_ws(line.substr(0, colon));
            const std::string_view hval = trim_ascii_ws(line.substr(colon + 1));
            if (eql_ignore_case(hname, "content-length")) {
                if (hval.empty() || hval.size() >= 32) return {HttpReadStatus::BadRequest, {}, "Invalid Content-Length header"};
                for (char c : hval) {
                    if (c < '0' || c > '9') return {HttpReadStatus::BadRequest, {}, "Invalid Content-Length header"};
                }
                char tmp[32];
                std::memcpy(tmp, hval.data(), hval.size());
                tmp[hval.size()] = '\0';
                char* endp = nullptr;
                errno = 0;
                unsigned long long parsed = std::strtoull(tmp, &endp, 10);
                if (errno == ERANGE || endp != tmp + hval.size()) return {HttpReadStatus::BadRequest, {}, "Invalid Content-Length header"};
                if (has_content_len && static_cast<size_t>(parsed) != content_len) {
                    return {HttpReadStatus::BadRequest, {}, "Conflicting Content-Length headers"};
                }
                content_len = static_cast<size_t>(parsed);
                has_content_len = true;
            } else if (eql_ignore_case(hname, "transfer-encoding")) {
                has_te = true;
            } else if (eql_ignore_case(hname, "authorization")) {
                auth_header = hval;
            } else if (eql_ignore_case(hname, "expect") && eql_ignore_case(hval, "100-continue")) {
                expect_continue = true;
            }
        }
        if (nr == std::string_view::npos) break;
        pos = nr + 2;
    }

    if (method != "OPTIONS" && !(method == "GET" && path == "/health") &&
        !auth_header_authorized(auth_header, api_key)) {
        return {HttpReadStatus::Unauthorized, {}, "Invalid API key"};
    }
    if (has_te) return {HttpReadStatus::NotImplemented, {}, "Transfer-Encoding is not supported"};
    const size_t body_start = header_end + 4;
    if (content_len > buf_cap - body_start) return {HttpReadStatus::PayloadTooLarge, {}, ""};
    if ((method == "POST" || content_len > 0) && !permit.acquire()) return {HttpReadStatus::Busy, {}, ""};
    if (expect_continue) (void)send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n");

    // 30 s plus the time the body takes at 64 KiB/s: slow uploads work, trickled ones do not.
    const uint64_t body_deadline = clock_monotonic_ns() + (30ULL + content_len / 65536) * 1000000000ULL;
    while (received < body_start + content_len) {
        const ssize_t n = recv_until(fd, buffer + received, body_start + content_len - received, body_deadline);
        if (n <= 0) return {HttpReadStatus::Closed, {}, ""};
        received += static_cast<size_t>(n);
    }

    return {HttpReadStatus::Ok, {method, path, auth_header, std::string_view(buffer + body_start, content_len)}, ""};
}

inline float safe_logit(float v) {
    return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v;
}

// Picks a token for which valid(t) holds, from one step's logits: greedy at temperature 0,
// otherwise sampled among the best valid candidates with temperature/top_p/top_k.
// `order` is [VOCAB_UNPADDED] scratch. Returns -1 if no token is valid.
template <class Valid>
int32_t pick_valid_token(const float* logits, int32_t* order, float temperature, float top_p, int32_t top_k,
                         uint64_t& rng, Valid&& valid) {
    const int32_t V = VOCAB_UNPADDED;
    const int32_t want = (temperature < 1e-4f) ? 1 : (top_k > 0 ? std::min(top_k, 64) : 64);
    constexpr int32_t kTop = 2048;
    auto by_logit = [logits](int32_t a, int32_t b) { return safe_logit(logits[a]) > safe_logit(logits[b]); };
    std::iota(order, order + V, 0);
    std::nth_element(order, order + kTop, order + V, by_logit);
    std::sort(order, order + kTop, by_logit);
    int32_t picked[64];
    int32_t n = 0;
    for (int32_t i = 0; i < kTop && n < want; ++i) {
        if (valid(order[i])) picked[n++] = order[i];
    }
    if (n == 0) {
        // Rare: nothing the model favours is valid here. Scan the rest of the vocabulary in O(V).
        if (want == 1) {
            int32_t best_id = -1;
            float best_val = -std::numeric_limits<float>::infinity();
            for (int32_t i = kTop; i < V; ++i) {
                const int32_t id = order[i];
                const float v = safe_logit(logits[id]);
                if ((best_id < 0 || v > best_val) && valid(id)) {
                    best_id = id;
                    best_val = v;
                }
            }
            if (best_id >= 0) picked[n++] = best_id;
        } else {
            // Min-heap of size <= want (smallest logit at picked[0]).
            auto min_cmp = [logits](int32_t a, int32_t b) { return safe_logit(logits[a]) > safe_logit(logits[b]); };
            for (int32_t i = kTop; i < V; ++i) {
                const int32_t id = order[i];
                if (n < want) {
                    if (valid(id)) {
                        picked[n++] = id;
                        if (n == want) std::make_heap(picked, picked + n, min_cmp);
                    }
                } else if (safe_logit(logits[id]) > safe_logit(logits[picked[0]]) && valid(id)) {
                    std::pop_heap(picked, picked + n, min_cmp);
                    picked[n - 1] = id;
                    std::push_heap(picked, picked + n, min_cmp);
                }
            }
            std::sort(picked, picked + n, by_logit);
        }
    }
    if (n == 0) return -1;
    if (n == 1) return picked[0];
    double w[64];
    double z = 0.0;
    const double mx = safe_logit(logits[picked[0]]);
    if (!std::isfinite(mx)) return picked[0];
    for (int32_t i = 0; i < n; ++i) {
        const double li = safe_logit(logits[picked[i]]);
        w[i] = std::isfinite(li) ? std::exp((li - mx) / temperature) : 0.0;
        z += w[i];
    }
    if (!(z > 0.0) || !std::isfinite(z)) return picked[0];
    int32_t keep = n;
    double cum = 0.0;
    for (int32_t i = 0; i < n; ++i) {
        cum += w[i] / z;
        if (cum >= top_p) { keep = i + 1; break; }
    }
    double zk = 0.0;
    for (int32_t i = 0; i < keep; ++i) zk += w[i];
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    double r = static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0) * zk;
    for (int32_t i = 0; i < keep; ++i) {
        r -= w[i];
        if (r <= 0.0) return picked[i];
    }
    return picked[keep - 1];
}

// response_format: picks every generated token so the final text is JSON (json_object) or
// matches a JSON Schema (json_schema). Thinking, if enabled, is left free; only the text section
// is constrained, and tool calls are not allowed.
struct JsonConstraintCtx {
    enum Phase : uint8_t { Pre, Text, Post };
    const Tokenizer* tok = nullptr;
    JsonMatcher matcher;
    Phase phase = Pre;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    int32_t* order = nullptr;
    uint32_t replaced = 0;
    bool dead_end = false;  // no token is valid: generation must stop with an error

    void init(const Tokenizer* t, const JsonSchema* schema, bool thinking, const SampleParams& sp, int32_t* order_buf) {
        tok = t;
        matcher.init(schema);
        phase = thinking ? Pre : Text;
        temperature = sp.temperature;
        top_p = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
        top_k = sp.top_k;
        rng = sp.seed ? sp.seed : 0x9e3779b97f4a7c15ULL;
        order = order_buf;
        replaced = 0;
        dead_end = false;
    }

    bool valid(int32_t t) const {
        switch (phase) {
            case Pre:
                return t != tok->id_eos && t != tok->id_tool_json;
            case Text: {
                if (t == tok->id_end_message || t == tok->id_eos) return matcher.can_end();
                const std::string_view b = tok->decode_token_bytes(t, true);
                return !b.empty() && matcher.accepts(b);
            }
            case Post:
                return t == tok->id_eos;
        }
        return false;
    }

    void accept(int32_t t) {
        if (phase == Pre) {
            if (t == tok->id_text) phase = Text;
            return;
        }
        if (phase == Text) {
            if (t == tok->id_end_message || t == tok->id_eos) { phase = Post; return; }
            (void)matcher.advance(tok->decode_token_bytes(t, true));
        }
    }

    int32_t choose(int32_t proposed, const float* logits) {
        if (valid(proposed)) { accept(proposed); return proposed; }
        if (phase == Post) { accept(tok->id_eos); return tok->id_eos; }
        if (logits == nullptr) return kConstraintNeedLogits;
        ++replaced;
        const int32_t choice = pick_valid_token(logits, order, temperature, top_p, top_k, rng,
                                                [this](int32_t t) { return valid(t); });
        if (choice < 0) { dead_end = true; return proposed; }  // the token callback stops here
        accept(choice);
        return choice;
    }

    static int32_t choose_cb(void* ctx, int32_t proposed, const float* logits) {
        return static_cast<JsonConstraintCtx*>(ctx)->choose(proposed, logits);
    }
};

// Tool calls: when a request has tools (and no response_format), the arguments JSON after
// <|content_invoke_tool_json|> must be {"name": <a tool>, "args": <that tool's parameters>}.
// The model names the tool in the message header first, so the matcher is rooted at that
// tool's schema; if the header is not a tool name, the name must still be one of the tools.
// Everything outside the arguments JSON is left to the model.

// One log line per request with what its lenient schemas leave unenforced. Quotes client input,
// so its length is bounded and control characters are replaced.
void log_schema_notes(const JsonSchema& schema) {
    std::string line = schema.error();
    for (const std::string& w : schema.warnings()) {
        if (line.size() > 500) break;
        if (!line.empty()) line += "; ";
        line += w;
    }
    if (line.empty()) return;
    if (line.size() > 500) line = line.substr(0, 500) + "...";
    for (char& c : line) if (static_cast<uint8_t>(c) < 0x20 || c == 0x7F) c = ' ';
    printf("[http] schema only partly enforced: %s\n", line.c_str());
}

struct ToolSchemas {
    JsonSchema schema;
    std::vector<std::string> names;
    std::vector<int32_t> entries;

    // tools_json is the request's "tools" array. A tool with "strict": true whose schema cannot be
    // enforced in full fails with *strict_err. Otherwise only the unsupported parts are ignored
    // (an unusable schema accepts any object).
    bool build(std::string_view tools_json, std::string* strict_err) {
        if (g_schema_compile_hook) g_schema_compile_hook();
        schema.init_empty();
        names.clear();
        entries.clear();
        size_t tp = 1;
        while (tp < tools_json.size()) {
            skip_ws(tools_json, tp);
            if (tp >= tools_json.size() || tools_json[tp] == ']') break;
            const size_t t_start = tp;
            skip_json_value(tools_json, tp);
            if (tp == t_start && tools_json[tp] != ',') break;
            const std::string_view tool_obj = tools_json.substr(t_start, tp - t_start);
            std::string_view fn_obj = tool_obj;
            (void)extract_raw_field(tool_obj, "function", &fn_obj);
            std::string_view tname, tparams;
            std::string name_buf(fn_obj.size(), '\0');
            if (extract_string_field(fn_obj, "name", name_buf.data(), name_buf.size(), &tname) && !tname.empty()) {
                const std::string name(tname);
                if (!extract_raw_field(fn_obj, "parameters", &tparams)) tparams = {};
                const bool strict = extract_bool_field(fn_obj, "strict");
                entries.push_back(schema.add_tool(name, trim_ascii_ws(tparams), strict));
                if (strict && !schema.last_error().empty()) {
                    *strict_err = schema.last_error();
                    return false;
                }
                names.push_back(name);
            }
            skip_ws(tools_json, tp);
            if (tp < tools_json.size() && tools_json[tp] == ',') ++tp;
        }
        if (names.empty()) return false;
        log_schema_notes(schema);
        schema.finish_tools(names);
        return true;
    }
};

struct ToolCallConstraintCtx {
    enum Phase : uint8_t { Free, Header, Args };
    const Tokenizer* tok = nullptr;
    const ToolSchemas* tools = nullptr;
    JsonMatcher matcher;
    Phase phase = Free;
    char header[256];
    size_t header_len = 0;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    int32_t* order = nullptr;
    uint32_t replaced = 0;
    bool dead_end = false;  // see JsonConstraintCtx
    bool require_tool_call = false;
    bool saw_tool_call = false;

    void init(const Tokenizer* t, const ToolSchemas* ts, const SampleParams& sp, int32_t* order_buf,
              bool require_call = false) {
        tok = t;
        tools = ts;
        phase = Free;
        header_len = 0;
        temperature = sp.temperature;
        top_p = (sp.top_p > 0.0f && sp.top_p <= 1.0f) ? sp.top_p : 1.0f;
        top_k = sp.top_k;
        rng = sp.seed ? sp.seed : 0x9e3779b97f4a7c15ULL;
        order = order_buf;
        replaced = 0;
        dead_end = false;
        require_tool_call = require_call;
        saw_tool_call = false;
    }

    bool valid(int32_t t) const {
        if (phase != Args) {
            if (require_tool_call && !saw_tool_call) {
                if (t == tok->id_eos || t == tok->id_text) return false;
            }
            return true;
        }
        if (t == tok->id_end_message) return matcher.can_end();
        const std::string_view b = tok->decode_token_bytes(t, true);
        return !b.empty() && matcher.accepts(b);
    }

    void accept(int32_t t) {
        if (phase == Args) {
            if (t == tok->id_end_message) phase = Free;
            else (void)matcher.advance(tok->decode_token_bytes(t, true));
            return;
        }
        if (t == tok->id_message_model) { phase = Header; header_len = 0; return; }
        if (tok->id_tool_json >= 0 && t == tok->id_tool_json) {
            saw_tool_call = true;
            const std::string_view h = trim_ascii_ws(std::string_view(header, header_len));
            int32_t root = tools->schema.root;
            for (size_t i = 0; i < tools->names.size(); ++i) {
                if (tools->names[i] == h) { root = tools->entries[i]; break; }
            }
            matcher.init(&tools->schema, root);
            phase = Args;
            return;
        }
        if (phase == Header) {
            const std::string_view b = tok->decode_token_bytes(t, true);
            if (b.empty()) { phase = Free; return; }  // e.g. <|content_text|>: an ordinary message
            const size_t n = std::min(b.size(), sizeof(header) - header_len);
            std::memcpy(header + header_len, b.data(), n);
            header_len += n;
        }
    }

    int32_t choose(int32_t proposed, const float* logits) {
        if (valid(proposed)) { accept(proposed); return proposed; }
        if (logits == nullptr) return kConstraintNeedLogits;
        ++replaced;
        const int32_t choice = pick_valid_token(logits, order, temperature, top_p, top_k, rng,
                                                [this](int32_t t) { return valid(t); });
        if (choice < 0) { dead_end = true; return proposed; }
        accept(choice);
        return choice;
    }

    static int32_t choose_cb(void* ctx, int32_t proposed, const float* logits) {
        return static_cast<ToolCallConstraintCtx*>(ctx)->choose(proposed, logits);
    }
};

// Degenerate-repetition guard. Watches generated tokens (gen[], written by the engine before
// each callback) for an exact cycle: the last 2*P tokens repeating the P before them (three
// copies, at least kMinSpan tokens) for some period P <= kMaxPeriod. In reasoning, and when
// reasoning exceeds max_reasoning tokens, it asks the caller to end the reasoning block and let
// the model answer; anywhere else it stops generation.
struct LoopGuard {
    enum Act : uint8_t { None, EndThinking, Stop };
    static constexpr uint32_t kMaxPeriod = 256;
    // Reasoning: three copies spanning >= 48 tokens. Answers and tool calls can repeat
    // legitimately (tables, arrays), so there: four copies spanning >= 200 tokens.
    static constexpr uint32_t kMinSpanThinking = 48;
    static constexpr uint32_t kMinSpanText = 200;
    bool enabled = true;        // repetition detection; the reasoning cap applies either way
    const int32_t* gen = nullptr;
    uint32_t base = 0;          // index in gen[] of the first token this guard has seen
    uint32_t n = 0;             // tokens seen since base
    uint32_t run[kMaxPeriod + 1];
    uint32_t reasoning_tokens = 0;
    uint32_t max_reasoning = 0; // 0 = no cap
    Act pending = None;
    uint32_t cut = 0;           // gen[] index to keep up to (exclusive) when acting
    uint32_t period = 0;
    bool stopped = false;

    void start(const int32_t* g, uint32_t at) {
        gen = g;
        base = at;
        n = 0;
        std::memset(run, 0, sizeof(run));
        pending = None;
    }

    Act observe(InklingSection sec) {
        const uint32_t i = base + n;  // index of the token just generated
        ++n;
        if (sec == InklingSection::Thinking) ++reasoning_tokens;
        const bool thinking = (sec == InklingSection::Thinking);
        const uint32_t copies = thinking ? 2 : 3;  // repeats after the first copy
        const uint32_t min_span = thinking ? kMinSpanThinking : kMinSpanText;
        const uint32_t pmax = enabled ? std::min<uint32_t>(kMaxPeriod, n - 1) : 0;
        for (uint32_t p = 1; p <= pmax; ++p) {
            run[p] = (gen[i] == gen[i - p]) ? run[p] + 1 : 0;
            if (run[p] >= copies * p && run[p] + p >= min_span) {
                period = p;
                cut = i + 1 - run[p];  // keep the first copy, drop the repeats
                pending = (sec == InklingSection::Thinking) ? EndThinking : Stop;
                return pending;
            }
        }
        if (max_reasoning > 0 && sec == InklingSection::Thinking && reasoning_tokens >= max_reasoning) {
            period = 0;
            cut = i + 1;
            pending = EndThinking;
            return pending;
        }
        return None;
    }
};

// Returns the index of the <|content_invoke_tool_json|> token of the first tool call in
// gen[0, n) whose arguments do not match the tool's schema, or -1 if all are valid (a call cut
// off by max_tokens counts as valid: constraining it again would not finish it either).
int64_t find_invalid_tool_call(const Tokenizer& tok, const ToolSchemas& ts, const int32_t* gen, size_t n,
                               int32_t* order_buf) {
    ToolCallConstraintCtx scan{};
    scan.init(&tok, &ts, SampleParams{}, order_buf);
    int64_t call_at = -1;
    for (size_t i = 0; i < n; ++i) {
        const int32_t t = gen[i];
        if (scan.phase == ToolCallConstraintCtx::Args && !scan.valid(t)) return call_at;
        if (tok.id_tool_json >= 0 && t == tok.id_tool_json) call_at = static_cast<int64_t>(i);
        scan.accept(t);
    }
    return -1;
}

// Reads OpenAI `response_format`. Returns false (with *err) on an unusable value.
bool parse_response_format(std::string_view raw, JsonSchema* schema, bool* active, std::string* err) {
    *active = false;
    raw = trim_ascii_ws(raw);
    if (raw.empty() || raw == "null") return true;
    std::string_view type_raw;
    if (raw[0] != '{' || !extract_raw_field(raw, "type", &type_raw)) { *err = "response_format must be an object with a type"; return false; }
    type_raw = trim_ascii_ws(type_raw);
    if (type_raw == "\"text\"") return true;
    if (type_raw == "\"json_object\"") { schema->init_any_object(); *active = true; return true; }
    if (type_raw == "\"json_schema\"") {
        std::string_view js_raw, schema_raw;
        if (!extract_raw_field(raw, "json_schema", &js_raw) || !extract_raw_field(trim_ascii_ws(js_raw), "schema", &schema_raw)) {
            *err = "response_format.json_schema.schema is required";
            return false;
        }
        std::string msg;
        const bool strict = extract_bool_field(trim_ascii_ws(js_raw), "strict");
        if (g_schema_compile_hook) g_schema_compile_hook();
        if (!schema->compile(trim_ascii_ws(schema_raw), &msg, strict)) { *err = "response_format.json_schema.schema: " + msg; return false; }
        log_schema_notes(*schema);
        *active = true;
        return true;
    }
    *err = "response_format.type must be text, json_object or json_schema";
    return false;
}

uint64_t next_prng_seed(std::atomic<uint64_t>& prng_state) {
    uint64_t cur = prng_state.load(std::memory_order_relaxed);
    uint64_t nxt = 0;
    do {
        nxt = cur * 6364136223846793005ULL + 1;
    } while (!prng_state.compare_exchange_weak(cur, nxt, std::memory_order_relaxed));
    return nxt ^ clock_monotonic_ns();
}

// Reads the fields of a request that ask for something this server cannot do. Returns the error to
// send with a 400, or nullptr. Values that ask for nothing (n=1, logprobs=false) are fine.
const char* unsupported_choice_field(std::string_view key, std::string_view raw, bool chat) {
    size_t p = 0;
    int64_t v = 0;
    if ((key == "n" || key == "best_of") && parse_json_i64_opt(raw, p, &v) && v > 1) {
        return key == "n" ? "'n' greater than 1 is not supported" : "'best_of' greater than 1 is not supported";
    }
    if (chat && key == "logprobs") {
        raw = trim_ascii_ws(raw);
        if (raw == "true" || (parse_json_i64_opt(raw, p, &v) && v > 0)) return "'logprobs' is not supported for chat completions";
    }
    return nullptr;
}

// Token callbacks of a chat request, for both the batched and the exclusive path.
struct ChatSink {
    InklingStreamParser* parser;
    const StopList* stops;
    LoopGuard* guard;
    int fd = -1;  // polled for disconnects when poll_disconnect is true
    bool poll_disconnect = true;  // false when the caller (run_batched) already polls client_fd
    const JsonConstraintCtx* json_ctx = nullptr;
    const ToolCallConstraintCtx* tool_ctx = nullptr;
    size_t scanned_len = 0;
    bool hit_stop = false;
    bool gone = false;

    bool abandoned() const {
        return poll_disconnect ? request_abandoned(fd) : g_stop_requested.load(std::memory_order_acquire);
    }

    bool dead_end() const { return (json_ctx && json_ctx->dead_end) || (tool_ctx && tool_ctx->dead_end); }

    // Looks for a stop sequence in content that arrived since the last call.
    bool find_stop(std::string_view full, size_t* out_idx) {
        const size_t overlap = (stops->max_len > 1) ? (stops->max_len - 1) : 0;
        const size_t scan_from = (scanned_len > overlap) ? (scanned_len - overlap) : 0;
        size_t rel = 0;
        if (stops->find_first(full.substr(scan_from), &rel)) {
            *out_idx = scan_from + rel;
            hit_stop = true;
            return true;
        }
        scanned_len = full.size();
        return false;
    }

    const char* finish_reason(const GenerateStats& stats) const {
        if (parser->finished_with_tool_calls()) return "tool_calls";
        if (guard->stopped || parser->tool_call_unfinished()) return "length";
        return (hit_stop || stats.last_token_id == EOS_TOKEN) ? "stop" : "length";
    }

    static bool on_token(void* p, int32_t tid) {
        auto* self = static_cast<ChatSink*>(p);
        if (self->abandoned()) { self->gone = true; return false; }
        if (self->dead_end()) return false;
        (void)self->parser->feed(tid);
        if (self->guard->observe(self->parser->section) != LoopGuard::None) return false;
        size_t idx = 0;
        if (self->stops->count > 0 && self->find_stop(self->parser->content_writer.slice(), &idx)) {
            self->parser->content_writer.length = idx;
            return false;
        }
        return true;
    }
};

struct ChatStreamSink : ChatSink {
    ByteWriter frame_prefix;
    SseKeepalive keepalive;
    size_t emitted_len = 0;
    bool coalesce_batches = false;
    DeltaKind pending_kind = DeltaKind::Empty;
    size_t pending_start = 0;
    size_t pending_end = 0;

    ChatStreamSink(ChatSink base, ByteWriter prefix, uint32_t keepalive_ms, bool coalesce = false)
        : ChatSink(base), frame_prefix(prefix),
          keepalive{base.fd, static_cast<uint64_t>(keepalive_ms) * 1000000ULL},
          coalesce_batches(coalesce) {}

    bool send(DeltaKind kind, std::string_view text) {
        keepalive.sent();
        if (send_chat_sse_delta(fd, frame_prefix, kind, text, nullptr)) return true;
        gone = true;
        return false;
    }

    bool flush() {
        if (pending_kind == DeltaKind::Empty) return true;
        const DeltaKind kind = pending_kind;
        const size_t start = pending_start;
        const size_t end = pending_end;
        pending_kind = DeltaKind::Empty;
        pending_start = 0;
        pending_end = 0;
        if (end <= start) return true;
        const std::string_view src = (kind == DeltaKind::Reasoning)
            ? parser->reasoning_writer.slice()
            : parser->content_writer.slice();
        if (end > src.size()) return true;
        return send(kind, src.substr(start, end - start));
    }

    bool queue_or_send(DeltaKind kind, size_t start, size_t end) {
        if (end <= start) return true;
        if (!coalesce_batches) {
            const std::string_view src = (kind == DeltaKind::Reasoning)
                ? parser->reasoning_writer.slice()
                : parser->content_writer.slice();
            return send(kind, src.substr(start, end - start));
        }
        if (pending_kind == kind && pending_end == start) {
            pending_end = end;
            return true;
        }
        if (!flush()) return false;
        pending_kind = kind;
        pending_start = start;
        pending_end = end;
        return true;
    }

    bool send_content_to(std::string_view full, size_t end) {
        if (end <= emitted_len) return true;
        const size_t start = emitted_len;
        emitted_len = end;
        (void)full;
        return queue_or_send(DeltaKind::Content, start, end);
    }

    static bool on_batch_end(void* p) {
        return static_cast<ChatStreamSink*>(p)->flush();
    }

    static bool on_token(void* p, int32_t tid) {
        auto* self = static_cast<ChatStreamSink*>(p);
        if (self->abandoned()) { self->gone = true; return false; }
        if (self->dead_end()) return false;
        const size_t reason_before = self->parser->reasoning_writer.length;
        const auto delta = self->parser->feed(tid);
        const bool loop_hit = self->guard->observe(self->parser->section) != LoopGuard::None;
        bool produced = false;
        if (!delta.reasoning.empty()) {
            produced = true;
            if (!self->queue_or_send(DeltaKind::Reasoning, reason_before, self->parser->reasoning_writer.length)) return false;
        }
        if (!delta.content.empty()) {
            const std::string_view full = self->parser->content_writer.slice();
            size_t end = full.size();
            if (self->stops->count > 0) {
                size_t idx = 0;
                if (self->find_stop(full, &idx)) {
                    (void)self->send_content_to(full, idx);
                    (void)self->flush();
                    return false;
                }
                const size_t hold = (self->stops->max_len > 1) ? (self->stops->max_len - 1) : 0;
                end = utf8_safe_holdback_end(full, self->emitted_len, hold);
            }
            if (end > self->emitted_len) {
                produced = true;
                if (!self->send_content_to(full, end)) return false;
            }
        }
        if (loop_hit) {
            (void)self->flush();
            return false;
        }
        if (!produced) {
            if (!self->keepalive.tick()) { self->gone = true; return false; }
        }
        return true;
    }
};

// Sends what is left after the last token: held-back text, tool calls, finish reason, usage.
bool finish_chat_stream(ChatStreamSink& s, const GenerateStats& stats, bool include_usage) {
    if (!s.flush()) return false;
    if (!s.hit_stop) {
        s.parser->surface_lost_text();
        const std::string_view full = s.parser->content_writer.slice();
        if (!s.send_content_to(full, full.size()) || !s.flush()) return false;
    }
    if (s.parser->tool_call_count > 0 && !send_chat_sse_tool_calls(s.fd, s.frame_prefix, *s.parser)) return false;
    if (!send_chat_sse_delta(s.fd, s.frame_prefix, DeltaKind::Empty, "", s.finish_reason(stats))) return false;
    if (include_usage && !send_chat_sse_usage(s.fd, s.frame_prefix, stats)) return false;
    return send_all(s.fd, "data: [DONE]\n\n");
}

struct TokBufferPool {
    static constexpr int kSlots = 4;
    ServerBuffers bufs[kSlots]{};
    bool in_use[kSlots]{};
    std::mutex mu;
    std::condition_variable cv;

    void init() {
        for (int i = 0; i < kSlots; ++i) bufs[i].init_tokenize_only();
    }
    void deinit() {
        for (int i = 0; i < kSlots; ++i) bufs[i].deinit();
    }
    int acquire() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] {
            for (int i = 0; i < kSlots; ++i) if (!in_use[i]) return true;
            return false;
        });
        for (int i = 0; i < kSlots; ++i) {
            if (!in_use[i]) { in_use[i] = true; return i; }
        }
        SQUID_ASSERT(false);
        return 0;
    }
    void release(int idx) {
        {
            std::lock_guard<std::mutex> lk(mu);
            in_use[idx] = false;
        }
        cv.notify_one();
    }
};

struct TokBufLease {
    TokBufferPool& pool;
    int idx;
    explicit TokBufLease(TokBufferPool& p) : pool(p), idx(p.acquire()) {}
    TokBufLease(const TokBufLease&) = delete;
    TokBufLease& operator=(const TokBufLease&) = delete;
    ~TokBufLease() { pool.release(idx); }
    ServerBuffers& get() { return pool.bufs[idx]; }
};

void handle_tokenize(
    int fd, std::string_view body, const Tokenizer& tokenizer,
    const ServerConfig& config, TokBufferPool& tok_pool, char* resp_buf, size_t resp_cap) {
    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", resp_buf, resp_cap);
        return;
    }
    ++pos;

    std::string_view messages_json, tools_json, prompt_raw;
    bool has_prompt = false;
    char effort_buf[32], key_buf[128];
    std::string_view effort = config.default_effort;

    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == '}') break;
        const size_t key_start = pos;
        if (pos >= body.size() || body[pos] != '"') break;
        std::string_view k;
        const bool key_ok = parse_json_string(body, pos, key_buf, sizeof(key_buf), &k);
        if (!key_ok) {
            pos = key_start;
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') break;
        ++pos;
        skip_ws(body, pos);

        if (!key_ok) {
            skip_json_value(body, pos);
        } else if (k == "messages") {
            const size_t start = pos; skip_json_value(body, pos);
            messages_json = body.substr(start, pos - start);
        } else if (k == "tools") {
            const size_t start = pos; skip_json_value(body, pos);
            tools_json = body.substr(start, pos - start);
        } else if (k == "prompt" || k == "content") {
            if (pos < body.size() && body[pos] == '"') {
                const size_t start = pos; skip_json_value(body, pos);
                prompt_raw = body.substr(start, pos - start);
                has_prompt = true;
            } else {
                skip_json_value(body, pos);
            }
        } else if (k == "chat_template_kwargs") {
            const size_t start = pos; skip_json_value(body, pos);
            const std::string_view kwargs_obj = body.substr(start, pos - start);
            std::string_view eff_raw;
            if (extract_raw_field(kwargs_obj, "reasoning_effort", &eff_raw)) {
                if (!eff_raw.empty() && eff_raw[0] == '"') {
                    size_t ep = 0;
                    std::string_view es;
                    if (parse_json_string(eff_raw, ep, effort_buf, sizeof(effort_buf), &es)) effort = es;
                } else {
                    const std::string_view rn = trim_ascii_ws(eff_raw);
                    if (!rn.empty() && rn.size() <= sizeof(effort_buf) && rn != "null") {
                        std::memcpy(effort_buf, rn.data(), rn.size());
                        effort = std::string_view(effort_buf, rn.size());
                    }
                }
            }
        } else {
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') ++pos;
    }

    const bool has_messages = (!messages_json.empty() && messages_json[0] == '[');
    if (!has_messages && !has_prompt) {
        send_error_json(fd, 400, "Missing 'prompt' or 'messages'", "invalid_request_error", resp_buf, resp_cap);
        return;
    }

    std::vector<int32_t> tokens;
    const char* tok_err = nullptr;
    {
        TokBufLease lease(tok_pool);
        ServerBuffers& tok_buffers = lease.get();
        if (has_messages) {
            const ChatEncodeResult enc = encode_chat_template_zero_alloc(
                tokenizer, messages_json, tools_json, effort, config.keep_history_thinking, true, tok_buffers, nullptr);
            if (enc.error) tok_err = enc.error;
            else if (enc.overflow) tok_err = "Failed to tokenize messages";
            else tokens.assign(tok_buffers.prompt_tokens, tok_buffers.prompt_tokens + enc.prompt_len);
        } else {
            size_t pp = 0;
            std::string_view prompt_str;
            if (!parse_json_text(prompt_raw, pp, tok_buffers.render_buf, kPromptRenderBytes, &prompt_str)) {
                tok_err = "'prompt' is not a valid JSON string";
            } else {
                const size_t n = tokenizer.encode_into(prompt_str, true, tok_buffers.tok_scratch, tok_buffers.prompt_tokens, kPromptTokensMax);
                tokens.assign(tok_buffers.prompt_tokens, tok_buffers.prompt_tokens + n);
            }
        }
    }
    if (tok_err) {
        send_error_json(fd, 400, tok_err, "invalid_request_error", resp_buf, resp_cap);
        return;
    }

    const size_t tok_count = tokens.size();
    auto format_tokenize = [&](char* dst, size_t cap, std::string_view* out) -> bool {
        ByteWriter bw(dst, cap);
        bool ok = bw.try_append_fmt("{\"count\":%zu,\"max_model_len\":%u,\"tokens\":[", tok_count, config.context_tokens_max);
        for (size_t i = 0; i < tok_count && ok; ++i) {
            if (i > 0) ok = ok && bw.try_append_byte(',');
            ok = ok && bw.try_append_fmt("%d", tokens[i]);
        }
        ok = ok && bw.try_append_slice("]}");
        if (ok) *out = bw.slice();
        return ok;
    };

    std::string_view resp_slice;
    std::vector<char> large_resp;
    bool ok = format_tokenize(resp_buf, resp_cap, &resp_slice);
    if (!ok && kResponseBufferBytes > resp_cap) {
        large_resp.resize(kResponseBufferBytes);
        ok = format_tokenize(large_resp.data(), large_resp.size(), &resp_slice);
    }
    if (!ok) {
        send_error_json(fd, 500, "Tokenize response exceeded 16 MiB buffer", "server_error", resp_buf, resp_cap);
        return;
    }
    send_json_response(fd, 200, resp_slice);
}

void handle_detokenize(
    int fd, std::string_view body, const Tokenizer& tokenizer, char* resp_buf, size_t resp_cap) {
    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", resp_buf, resp_cap);
        return;
    }
    ++pos;

    size_t tok_count = 0;
    bool has_tokens = false;
    char key_buf[128];
    bool too_many = false;
    GrowBuffer raw;
    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == '}') break;
        const size_t key_start = pos;
        if (pos >= body.size() || body[pos] != '"') break;
        std::string_view k;
        const bool key_ok = parse_json_string(body, pos, key_buf, sizeof(key_buf), &k);
        if (!key_ok) {
            pos = key_start;
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') break;
        ++pos;
        skip_ws(body, pos);

        if (key_ok && k == "tokens" && pos < body.size() && body[pos] == '[') {
            ++pos;
            has_tokens = true;
            while (pos < body.size()) {
                skip_ws(body, pos);
                if (pos >= body.size()) break;
                if (body[pos] == ']') { ++pos; break; }
                int64_t tid = 0;
                if (parse_json_i64_opt(body, pos, &tid) && tid >= 0 && tid < VOCAB_UNPADDED) {
                    if (tok_count < kPromptTokensMax) {
                        ++tok_count;
                        (void)raw.try_append_slice(tokenizer.decode_token_bytes(static_cast<int32_t>(tid), false));
                    } else {
                        too_many = true;
                    }
                }
                skip_ws(body, pos);
                if (pos < body.size() && body[pos] == ',') ++pos;
            }
        } else {
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') ++pos;
    }

    if (!has_tokens) {
        send_error_json(fd, 400, "Missing 'tokens' array", "invalid_request_error", resp_buf, resp_cap);
        return;
    }
    if (too_many) {
        send_error_json(fd, 400, "'tokens' is limited to 1048576 entries", "invalid_request_error", resp_buf, resp_cap);
        return;
    }

    GrowBuffer text;
    (void)append_utf8_clean(text, raw.slice());
    size_t escaped = 0;  // bytes the text can take in JSON
    for (const char c : text.slice()) {
        const uint8_t b = static_cast<uint8_t>(c);
        escaped += (b < 0x20 || b == 0x7F) ? 6 : (c == '"' || c == '\\') ? 2 : 1;
    }
    ReplyBuffer reply(resp_buf, resp_cap, 2 * escaped + 256);
    ByteWriter bw(reply.ptr, reply.cap);
    bool ok = bw.try_append_slice("{\"prompt\":");
    ok = ok && bw.try_append_json_escaped(text.slice());
    ok = ok && bw.try_append_slice(",\"content\":");
    ok = ok && bw.try_append_json_escaped(text.slice());
    ok = ok && bw.try_append_byte('}');
    if (!ok) {
        send_error_json(fd, 500, "Detokenize response exceeded available memory", "server_error", resp_buf, resp_cap);
        return;
    }
    send_json_response(fd, 200, bw.slice());
}

void sha256_hex(std::string_view data, char out_hex[65]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8)  |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const auto* ptr = reinterpret_cast<const uint8_t*>(data.data());
    const size_t len = data.size();
    size_t off = 0;
    while (len - off >= 64) {
        compress(ptr + off);
        off += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, ptr + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_len - 8 + i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
    }
    compress(tail);
    if (pad_len == 128) compress(tail + 64);

    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out_hex[i * 8 + j] = kHex[(h[i] >> (28 - j * 4)) & 0xFu];
        }
    }
    out_hex[64] = '\0';
}

struct PreparedSemifRow {
    std::string row_id;
    std::vector<std::string> opt_ids;
    std::vector<int32_t> prompt_tokens;
    char prompt_sha[65]{};
    uint64_t t_row_start = 0;
};

bool prepare_semif_row(
    std::string_view row_obj,
    const Tokenizer& tokenizer,
    const ServerConfig& config,
    ServerBuffers& tok_buffers,
    PreparedSemifRow& out,
    const char** err_out) {
    static constexpr std::string_view kDirectSystem =
        "Apply the supplied criterion to the supplied evidence. Choose exactly one listed option. "
        "Respond with only its uppercase letter, with no explanation or reasoning.";
    static constexpr char kLetters[17] = "ABCDEFGHIJKLMNOP";

    out.t_row_start = clock_monotonic_ns();
    std::vector<char> arena_mem(row_obj.size() + 64);
    ByteWriter arena(arena_mem.data(), arena_mem.size());

    auto alloc_str = [&](std::string_view src_raw, std::string_view* dst) -> bool {
        if (src_raw.empty() || src_raw[0] != '"') return false;
        size_t p = 0;
        if (!parse_json_text(src_raw, p, arena.buffer + arena.length, arena.remaining(), dst)) return false;
        arena.length += dst->size();
        return true;
    };

    std::string_view id_raw, q_raw, state_raw, opts_raw;
    if (!extract_raw_field(row_obj, "id", &id_raw) ||
        !extract_raw_field(row_obj, "question", &q_raw) ||
        !extract_raw_field(row_obj, "state", &state_raw) ||
        !extract_raw_field(row_obj, "options", &opts_raw)) {
        *err_out = "row needs id, state, question and options";
        return false;
    }

    std::string_view row_id, question;
    if (!alloc_str(id_raw, &row_id) || row_id.empty() || !alloc_str(q_raw, &question) || question.empty()) {
        *err_out = "id and question must be nonempty strings";
        return false;
    }

    state_raw = trim_ascii_ws(state_raw);
    std::string_view state_str;
    bool state_is_str = false;
    if (!state_raw.empty() && state_raw[0] == '"') {
        if (!alloc_str(state_raw, &state_str) || state_str.empty()) {
            *err_out = "state must be a nonempty string, object, or array";
            return false;
        }
        state_is_str = true;
    } else if (!state_raw.empty() && (state_raw[0] == '{' || state_raw[0] == '[')) {
        size_t sp = 1;
        skip_ws(state_raw, sp);
        const char close_ch = (state_raw[0] == '{') ? '}' : ']';
        if (sp >= state_raw.size() || state_raw[sp] == close_ch) {
            *err_out = "state must be a nonempty string, object, or array";
            return false;
        }
    } else {
        *err_out = "state must be a nonempty string, object, or array";
        return false;
    }

    opts_raw = trim_ascii_ws(opts_raw);
    if (opts_raw.empty() || opts_raw[0] != '[') {
        *err_out = "options must contain 2-16 entries";
        return false;
    }

    std::string_view opt_ids[16];
    std::string_view opt_descs[16];
    size_t n_opts = 0;
    size_t op = 1;
    while (op < opts_raw.size()) {
        skip_ws(opts_raw, op);
        if (op >= opts_raw.size() || opts_raw[op] == ']') break;
        if (opts_raw[op] != '{' || n_opts >= 16) {
            *err_out = "options must contain 2-16 entries";
            return false;
        }
        const size_t ostart = op;
        skip_json_value(opts_raw, op);
        const std::string_view oobj = opts_raw.substr(ostart, op - ostart);
        std::string_view oid_raw, odesc_raw;
        if (!extract_raw_field(oobj, "id", &oid_raw) || !extract_raw_field(oobj, "description", &odesc_raw) ||
            !alloc_str(oid_raw, &opt_ids[n_opts]) || !alloc_str(odesc_raw, &opt_descs[n_opts])) {
            *err_out = "Each option needs string id and description fields";
            return false;
        }
        for (size_t prev = 0; prev < n_opts; ++prev) {
            if (opt_ids[prev] == opt_ids[n_opts]) {
                *err_out = "Option IDs must be unique";
                return false;
            }
        }
        ++n_opts;
        skip_ws(opts_raw, op);
        if (op < opts_raw.size() && opts_raw[op] == ',') ++op;
    }
    if (n_opts < 2 || n_opts > 16) {
        *err_out = "options must contain 2-16 entries";
        return false;
    }

    // Render exact direct-options-v1 prompt into tok_buffers.render_buf (matches semif_bridge.py byte-for-byte)
    ByteWriter pw(tok_buffers.render_buf, kPromptRenderBytes);
    bool pok = true;
    pok = pok && pw.try_append_slice("<|message_system|><|content_text|>");
    pok = pok && pw.try_append_slice(kDirectSystem);
    pok = pok && pw.try_append_slice("<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>");
    const size_t header_len = pw.length;

    // Payload JSON (matching Python json.dumps(payload, ensure_ascii=False))
    ByteWriter payload_w(tok_buffers.scratch_str_buf, kScratchStringBytes);
    bool jok = true;
    jok = jok && payload_w.try_append_slice("{\"evidence\": ");
    if (state_is_str) {
        jok = jok && payload_w.try_append_json_escaped(state_str);
    } else {
        jok = jok && payload_w.try_append_slice(state_raw);
    }
    jok = jok && payload_w.try_append_slice(", \"criterion\": ");
    jok = jok && payload_w.try_append_json_escaped(question);
    jok = jok && payload_w.try_append_slice(", \"options\": [");
    for (size_t i = 0; i < n_opts && jok; ++i) {
        if (i > 0) jok = jok && payload_w.try_append_slice(", ");
        jok = jok && payload_w.try_append_slice("{\"letter\": \"");
        jok = jok && payload_w.try_append_byte(kLetters[i]);
        jok = jok && payload_w.try_append_slice("\", \"description\": ");
        jok = jok && payload_w.try_append_json_escaped(opt_descs[i]);
        jok = jok && payload_w.try_append_byte('}');
    }
    jok = jok && payload_w.try_append_slice("]}");

    pok = pok && jok && pw.try_append_slice(payload_w.slice());
    const size_t payload_end = pw.length;
    pok = pok && pw.try_append_slice("<|end_message|><|message_model|><|content_text|>");
    if (!pok) {
        *err_out = "Rendered SemIf prompt exceeded buffer";
        return false;
    }

    const std::string_view prompt_sv = pw.slice();
    sha256_hex(prompt_sv, out.prompt_sha);

    const std::string_view header_sv = prompt_sv.substr(0, header_len);
    const std::string_view payload_sv = prompt_sv.substr(header_len, payload_end - header_len);
    const std::string_view footer_sv = prompt_sv.substr(payload_end);

    size_t tok_count = 0;
    tok_count += tokenizer.encode_into(header_sv, true, tok_buffers.tok_scratch,
                                       tok_buffers.prompt_tokens + tok_count, kPromptTokensMax - tok_count);
    tok_count += tokenizer.encode_into(payload_sv, false, tok_buffers.tok_scratch,
                                       tok_buffers.prompt_tokens + tok_count, kPromptTokensMax - tok_count);
    tok_count += tokenizer.encode_into(footer_sv, true, tok_buffers.tok_scratch,
                                       tok_buffers.prompt_tokens + tok_count, kPromptTokensMax - tok_count);
    const uint32_t max_toks = std::min(config.semif_max_tokens, config.context_tokens_max - 1u);
    if (tok_count == 0 || tok_count > max_toks) {
        *err_out = "Input tokens exceed semif max_prompt_tokens limit; no truncation allowed";
        return false;
    }
    if (tok_buffers.prompt_tokens[tok_count - 1] != tokenizer.id_text) {
        *err_out = "Answer boundary does not end on content_text token";
        return false;
    }

    out.row_id.assign(row_id.data(), row_id.size());
    out.opt_ids.clear();
    out.opt_ids.reserve(n_opts);
    for (size_t i = 0; i < n_opts; ++i) out.opt_ids.emplace_back(opt_ids[i]);
    out.prompt_tokens.assign(tok_buffers.prompt_tokens, tok_buffers.prompt_tokens + tok_count);
    return true;
}

bool execute_semif_row(
    const PreparedSemifRow& row,
    Engine& engine,
    const ServerConfig& config,
    ServerBuffers& buffers,
    const int32_t slot_tids[16],
    ByteWriter& out_bw,
    const char** err_out) {
    const size_t n_opts = row.opt_ids.size();
    const size_t tok_count = row.prompt_tokens.size();

    const uint64_t t_fwd_start = clock_monotonic_ns();
    engine.sample_params = {1.0f, 1.0f, 0, 1};
    const GenerateStats stats = engine.generate_with_hint(
        row.prompt_tokens.data(), tok_count, 0, 1, 0, nullptr, 0, nullptr, nullptr, VisionInput{}, buffers.logits_buf);
    const double forward_seconds = static_cast<double>(clock_monotonic_ns() - t_fwd_start) / 1e9;

    const float* logits = buffers.logits_buf;
    double max_l = -1e300;
    for (size_t i = 0; i < n_opts; ++i) {
        const double lv = static_cast<double>(logits[slot_tids[i]]);
        if (!std::isfinite(lv)) {
            *err_out = "Non-finite answer slot logit";
            return false;
        }
        if (lv > max_l) max_l = lv;
    }
    double probs[16];
    double sum_e = 0.0;
    for (size_t i = 0; i < n_opts; ++i) {
        probs[i] = std::exp(static_cast<double>(logits[slot_tids[i]]) - max_l);
        sum_e += probs[i];
    }
    if (!std::isfinite(sum_e) || sum_e <= 0.0) {
        *err_out = "answer slots carry no probability";
        return false;
    }
    for (size_t i = 0; i < n_opts; ++i) probs[i] /= sum_e;
    const double total_seconds = static_cast<double>(clock_monotonic_ns() - row.t_row_start) / 1e9;

    bool ok = true;
    ok = ok && out_bw.try_append_slice("{\"id\":");
    ok = ok && out_bw.try_append_json_escaped(row.row_id);
    ok = ok && out_bw.try_append_slice(",\"option_ids\":[");
    for (size_t i = 0; i < n_opts && ok; ++i) {
        if (i > 0) ok = ok && out_bw.try_append_byte(',');
        ok = ok && out_bw.try_append_json_escaped(row.opt_ids[i]);
    }
    ok = ok && out_bw.try_append_slice("],\"probabilities\":[");
    for (size_t i = 0; i < n_opts && ok; ++i) {
        if (i > 0) ok = ok && out_bw.try_append_byte(',');
        ok = ok && out_bw.try_append_fmt("%.17g", probs[i]);
    }
    ok = ok && out_bw.try_append_fmt(
        "],\"input_tokens\":%zu,\"forward_seconds\":%.9f,\"total_seconds\":%.9f,\"prompt_sha256\":\"%s\","
        "\"prompt_version\":\"direct-options-v1\",\"model\":{\"native_model\":\"Inkling-2-Mini\",\"weights_id\":",
        tok_count, forward_seconds, total_seconds, row.prompt_sha);
    ok = ok && out_bw.try_append_json_escaped(config.weights_id);
    ok = ok && out_bw.try_append_fmt(
        ",\"backend\":\"squidDGX\",\"max_prompt_tokens\":%u},"
        "\"readout\":\"squidDGX last-position probabilities restricted to declared answer slots\","
        "\"probability_status\":\"conditional option score over quantized weights; uncalibrated as decision confidence\"}",
        config.semif_max_tokens);
    if (!ok) {
        *err_out = "Score response exceeded buffer";
        return false;
    }

    printf("[http] POST /score id=%s prompt=%zu (cached=%u) fwd=%.1fms\n",
           row.row_id.c_str(), tok_count, stats.cached_tokens, forward_seconds * 1000.0);
    std::fflush(stdout);
    return true;
}

// --- Continuous Batching Scheduler & Connection Handling --------------------------------------
constexpr int kConnSlots = kMaxWorkRequests + kReservedConns;
constexpr size_t kSmallBufBytes = 64 * 1024;
constexpr size_t kConnResponseBytes = 2 * 1024 * 1024;
constexpr size_t kConnGenTokensMax = 65536;

struct ConnSlot {
    char* request_buf = nullptr;
    char* small_buf = nullptr;
    char* response_buf = nullptr;
    char* sse_buf = nullptr;
    int32_t* gen_tokens = nullptr;
    bool in_use = false;
    int client_fd = -1; // Guarded by slots_mu

    void init() {
        request_buf = alloc_host_zeroed<char>(kRequestBufferBytes);
        small_buf = alloc_host_zeroed<char>(kSmallBufBytes);
        response_buf = alloc_host_zeroed<char>(kConnResponseBytes);
        sse_buf = alloc_host_zeroed<char>(kSseFrameBytes);
        gen_tokens = alloc_host_zeroed<int32_t>(kConnGenTokensMax);
    }

    void deinit() {
        free_host(request_buf);
        free_host(small_buf);
        free_host(response_buf);
        free_host(sse_buf);
        free_host(gen_tokens);
    }
};

std::mutex g_engine_mutex;
std::atomic<bool> g_engine_busy{false};
std::atomic<int> g_engine_active{0};
std::atomic<int> g_engine_waiting{0};
std::atomic<int> g_sched_waiting{0};

struct BatchJob {
    static constexpr uint32_t kRingCap = 1024;
    static constexpr uint32_t kRingMask = kRingCap - 1;

    const int32_t* prompt_ptr = nullptr;
    size_t prompt_len = 0;
    uint32_t max_new_tokens = 1;
    uint32_t req_mtp = 0;
    int adapter = -1;
    uint32_t system_prefix_tokens = 0;
    SampleParams sample{};
    GenerateStats stats{};
    uint64_t t_prefill_start = 0;
    uint64_t t_decode_start = 0;

    std::mutex mu;
    std::condition_variable cv;
    int32_t ring[kRingCap]{};
    uint32_t head = 0;
    uint32_t tail = 0;
    bool done = false;
    bool overflowed = false;
    std::atomic<bool> cancelled{false};

    bool push_token(int32_t tok) {
        std::unique_lock<std::mutex> lk(mu);
        if (tail - head < kRingCap) {
            ring[tail & kRingMask] = tok;
            ++tail;
            cv.notify_one();
            return true;
        }
        // Backpressure overflow: cancel instead of silently dropping tokens.
        overflowed = true;
        cancelled.store(true, std::memory_order_release);
        cv.notify_one();
        return false;
    }

    void mark_done() {
        std::unique_lock<std::mutex> lk(mu);
        done = true;
        cv.notify_one();
    }
};

struct ContinuousScheduler {
    Engine* engine = nullptr;
    const ServerConfig* config = nullptr;
    bool enabled = false;

    std::mutex mu;
    std::condition_variable cv;
    std::condition_variable excl_cv;
    std::vector<BatchJob*> pending;
    int exclusive_waiters = 0;
    bool exclusive_active = false;
    std::atomic<bool> stop_flag{false};
    std::thread worker;

    struct ActiveSlot {
        bool in_use = false;
        bool prefilling = false;
        uint32_t prefill_done = 0;
        uint32_t park_split = 0;  // system-prefix position to park on the way (0 = none)
        int32_t pos = 0;
        int32_t anchor = 0;
        uint32_t generated = 0;
        bool ds_valid = false;
        BatchJob* job = nullptr;
        PromptLookupIndex lookup{};
    };
    ActiveSlot slots[MAX_BATCH_SLOTS]{};

    void start(Engine& eng, const ServerConfig& cfg) {
        engine = &eng;
        config = &cfg;
        enabled = (cfg.max_batch_slots > 1 && eng.max_batch_slots > 1);
        stop_flag.store(false, std::memory_order_release);
        if (enabled) {
            worker = std::thread([this] { run_loop(); });
        }
    }

    void stop() {
        if (!enabled) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop_flag.store(true, std::memory_order_release);
            for (BatchJob* j : pending) {
                j->cancelled.store(true, std::memory_order_release);
                j->mark_done();
            }
            pending.clear();
            g_sched_waiting.store(0, std::memory_order_relaxed);
            cv.notify_all();
            excl_cv.notify_all();
        }
        if (worker.joinable()) worker.join();
        enabled = false;
    }

    void acquire_exclusive() {
        if (!enabled) return;
        std::unique_lock<std::mutex> lk(mu);
        ++exclusive_waiters;
        cv.notify_all();
        excl_cv.wait(lk, [&] { return exclusive_active || stop_flag.load(std::memory_order_acquire); });
    }

    void release_exclusive() {
        if (!enabled) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            --exclusive_waiters;
            exclusive_active = false;
        }
        cv.notify_all();
        excl_cv.notify_all();
    }

    using BatchEndFn = bool (*)(void*);

    GenerateStats run_batched(
        int client_fd,
        const int32_t* prompt_ptr, size_t prompt_len,
        uint32_t max_new_tokens, uint32_t req_mtp,
        const SampleParams& sp,
        int32_t* out_tokens, size_t out_cap,
        TokenCallbackFn on_token, void* cb_ctx,
        bool* out_overflowed = nullptr,
        uint32_t system_prefix_tokens = 0,
        BatchEndFn on_batch_end = nullptr) {
        BatchJob job{};
        job.system_prefix_tokens = system_prefix_tokens;
        job.prompt_ptr = prompt_ptr;
        job.prompt_len = prompt_len;
        job.max_new_tokens = max_new_tokens;
        job.req_mtp = req_mtp;
        job.adapter = t_req_adapter;
        job.sample = sp;
        job.stats.prompt_tokens = static_cast<uint32_t>(prompt_len);

        {
            std::lock_guard<std::mutex> lk(mu);
            if (stop_flag.load(std::memory_order_acquire) || g_stop_requested.load(std::memory_order_acquire)) {
                job.mark_done();
                return job.stats;
            }
            pending.push_back(&job);
            g_sched_waiting.store(static_cast<int>(pending.size()), std::memory_order_relaxed);
            cv.notify_one();
        }

        // A cancelled job that is still queued leaves at once instead of waiting for a free slot.
        auto cancel = [&] {
            job.cancelled.store(true, std::memory_order_release);
            std::lock_guard<std::mutex> lk(mu);
            const auto it = std::find(pending.begin(), pending.end(), &job);
            if (it == pending.end()) return;
            pending.erase(it);
            g_sched_waiting.store(static_cast<int>(pending.size()), std::memory_order_relaxed);
            job.mark_done();
        };

        uint32_t consumed_tokens = 0;
        int32_t last_consumed_tok = -1;
        bool stop_cb = false;
        bool early_stopped = false;
        for (;;) {
            int32_t local_buf[64];
            uint32_t n_pop = 0;
            bool is_done = false;
            {
                std::unique_lock<std::mutex> lk(job.mu);
                job.cv.wait_for(lk, std::chrono::milliseconds(50), [&] { return job.head < job.tail || job.done; });
                while (job.head < job.tail && n_pop < 64) {
                    local_buf[n_pop++] = job.ring[job.head & BatchJob::kRingMask];
                    ++job.head;
                }
                is_done = job.done && (job.head == job.tail);
            }
            if (!stop_cb && !is_done) {
                if (g_stop_requested.load(std::memory_order_acquire)) {
                    stop_cb = true;
                    early_stopped = true;
                    cancel();
                } else if (client_fd >= 0) {
                    pollfd pfd{client_fd, POLLRDHUP | POLLERR, 0};
                    if (::poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLRDHUP | POLLERR | POLLHUP | POLLNVAL))) {
                        stop_cb = true;
                        early_stopped = true;
                        cancel();
                    }
                }
            }
            for (uint32_t i = 0; i < n_pop; ++i) {
                const int32_t tok = local_buf[i];
                if (!stop_cb) {
                    if (out_tokens && consumed_tokens < out_cap) out_tokens[consumed_tokens] = tok;
                    ++consumed_tokens;
                    last_consumed_tok = tok;
                    if (on_token && !on_token(cb_ctx, tok)) {
                        stop_cb = true;
                        early_stopped = true;
                        cancel();
                    }
                }
            }
            if (!stop_cb && n_pop > 0 && on_batch_end && !on_batch_end(cb_ctx)) {
                stop_cb = true;
                early_stopped = true;
                cancel();
            }
            if (is_done) break;
        }
        if (early_stopped) {
            job.stats.generated_tokens = consumed_tokens;
            job.stats.last_token_id = last_consumed_tok;
        }
        if (out_overflowed) {
            std::lock_guard<std::mutex> lk(job.mu);
            *out_overflowed = job.overflowed;
        }
        return job.stats;
    }

    void finish_slot(int s) {
        ActiveSlot& sl = slots[s];
        if (!sl.in_use) return;
        BatchJob* job = sl.job;
        if (job && job->t_decode_start > 0) {
            job->stats.decode_ms = static_cast<double>(clock_monotonic_ns() - job->t_decode_start) / 1e6;
        }
        engine->release_slot_kv(s);
        engine->set_slot_adapter(s, -1);
        sl.in_use = false;
        sl.prefilling = false;
        sl.job = nullptr;
        if (job) job->mark_done();
    }

    void run_loop() {
        const uint32_t max_slots = std::min<uint32_t>(config->max_batch_slots, engine->max_batch_slots);
        bool slot0_draft_in_flight = false;
        bool slot0_cfg_uploaded = false;

        auto drop_slot0_adaptive = [&] {
            if (slot0_draft_in_flight) {
                engine->sync_stream_for_batch();
                slot0_draft_in_flight = false;
            }
            slot0_cfg_uploaded = false;
        };

        bool prefer_pending = false;
        for (;;) {
            int active_cnt = 0;
            for (uint32_t s = 0; s < max_slots; ++s) {
                if (slots[s].in_use) ++active_cnt;
            }

            {
                std::unique_lock<std::mutex> lk(mu);
                g_engine_active.store(active_cnt, std::memory_order_relaxed);
                g_engine_busy.store(active_cnt > 0 || exclusive_active, std::memory_order_relaxed);
                g_sched_waiting.store(static_cast<int>(pending.size()), std::memory_order_relaxed);

                if (stop_flag.load(std::memory_order_acquire)) {
                    for (BatchJob* j : pending) {
                        j->cancelled.store(true, std::memory_order_release);
                        j->mark_done();
                    }
                    pending.clear();
                    g_sched_waiting.store(0, std::memory_order_relaxed);
                    if (active_cnt == 0 && !exclusive_active) break;
                }

                // Fairness: after an exclusive turn finishes while batched requests are queued,
                // admit one batch before granting the next exclusive waiter so back-to-back
                // exclusive requests cannot starve batched requests (and vice versa).
                const bool yield_to_pending = (prefer_pending && active_cnt == 0 && !pending.empty());

                if (exclusive_waiters > 0 && active_cnt == 0 && !yield_to_pending) {
                    lk.unlock();
                    drop_slot0_adaptive();
                    lk.lock();
                    exclusive_active = true;
                    g_engine_busy.store(true, std::memory_order_relaxed);
                    excl_cv.notify_all();
                    cv.wait(lk, [&] { return !exclusive_active; });
                    prefer_pending = !pending.empty();
                    continue;
                }

                if (active_cnt == 0 && pending.empty() && exclusive_waiters == 0) {
                    prefer_pending = false;
                    lk.unlock();
                    drop_slot0_adaptive();
                    lk.lock();
                    const bool woke = cv.wait_for(lk, std::chrono::seconds(5), [&] {
                        return !pending.empty() || exclusive_waiters > 0 || stop_flag.load(std::memory_order_acquire);
                    });
                    if (!woke && !stop_flag.load(std::memory_order_acquire) && pending.empty() && exclusive_waiters == 0) {
                        lk.unlock();
                        engine->spill_stale_parked_sessions();
                        lk.lock();
                    }
                    continue;
                }

                // Brief 1.5ms burst coalesce when idle so concurrent arriving requests pack into ONE prefill
                if (active_cnt == 0 && !pending.empty() && pending.size() < max_slots &&
                    (exclusive_waiters == 0 || yield_to_pending)) {
                    cv.wait_for(lk, std::chrono::microseconds(1500), [&] {
                        return pending.size() >= max_slots || stop_flag.load(std::memory_order_acquire) || (!yield_to_pending && exclusive_waiters > 0);
                    });
                }

                // Admit queued requests into free slots (when no exclusive waiter is draining, or once on fairness yield)
                if (!stop_flag.load(std::memory_order_acquire) && (exclusive_waiters == 0 || yield_to_pending)) {
                    if (yield_to_pending) prefer_pending = false;
                    while (!pending.empty()) {
                        int free_s = -1;
                        for (uint32_t s = 0; s < max_slots; ++s) {
                            if (!slots[s].in_use) { free_s = static_cast<int>(s); break; }
                        }
                        if (free_s < 0) break;
                        BatchJob* next_job = pending.front();
                        if (next_job->cancelled.load(std::memory_order_acquire)) {
                            pending.erase(pending.begin());
                            next_job->mark_done();
                            continue;
                        }
                        const uint32_t p_len = static_cast<uint32_t>(next_job->prompt_len);
                        const uint32_t desired_kv = std::min<uint32_t>(p_len + 256u, engine->context_tokens_max);
                        const uint32_t min_kv = std::min<uint32_t>(p_len + 16u, engine->context_tokens_max);
                        if (!engine->can_admit_slot_kv(free_s, desired_kv)) {
                            // Wait for active slots to free pages (unless no slots active -> admit anyway if fits ctx)
                            if (active_cnt > 0) break;
                            if (!engine->can_admit_slot_kv(free_s, min_kv)) {
                                pending.erase(pending.begin());
                                g_sched_waiting.store(static_cast<int>(pending.size()), std::memory_order_relaxed);
                                next_job->mark_done();
                                continue;
                            }
                        }
                        pending.erase(pending.begin());
                        g_sched_waiting.store(static_cast<int>(pending.size()), std::memory_order_relaxed);
                        lk.unlock();

                        if (free_s == 0 || active_cnt > 0) drop_slot0_adaptive();
                        const bool ds_valid = (next_job->req_mtp > 0 &&
                                               static_cast<uint32_t>(free_s) < engine->max_dspark_slots &&
                                               engine->model->mw.dspark.loaded);
                        next_job->t_prefill_start = clock_monotonic_ns();
                        engine->set_slot_adapter(free_s, next_job->adapter);
                        const int32_t keep = engine->protect_parked_match(free_s, next_job->prompt_ptr, p_len, ds_valid);
                        engine->reset_slot(free_s, keep);
                        // Reserve KV pages immediately at admission so subsequent admissions see updated free_count.
                        if (!engine->ensure_slot_kv(free_s, min_kv)) {
                            engine->release_slot_kv(free_s);
                            engine->set_slot_adapter(free_s, -1);
                            next_job->mark_done();
                            lk.lock();
                            continue;
                        }
                        const uint32_t reused = engine->restore_slot_prefix(free_s, next_job->prompt_ptr, p_len, ds_valid);
                        next_job->stats.cached_tokens = reused;
                        ActiveSlot& sl = slots[free_s];
                        sl.in_use = true;
                        sl.prefilling = true;
                        sl.prefill_done = reused;
                        // Conversations sharing a long system prompt reuse it from their own checkpoint.
                        const uint32_t sys = next_job->system_prefix_tokens & ~7u;
                        sl.park_split = (sys < p_len && sys >= reused + PARK_MIN_TOKENS) ? sys : 0u;
                        sl.pos = 0;
                        sl.anchor = 0;
                        sl.generated = 0;
                        sl.ds_valid = ds_valid;
                        sl.job = next_job;
                        ++active_cnt;

                        lk.lock();
                    }
                }
            }

            // Reap cancelled slots (and all active slots on stop_flag)
            for (uint32_t s = 0; s < max_slots; ++s) {
                if (slots[s].in_use && (stop_flag.load(std::memory_order_acquire) || slots[s].job->cancelled.load(std::memory_order_acquire))) {
                    if (s == 0) drop_slot0_adaptive();
                    finish_slot(static_cast<int>(s));
                }
            }

            // Count prefilling and decoding slots
            int prefill_slots[MAX_BATCH_SLOTS];
            int num_prefill = 0;
            int decode_slots[MAX_BATCH_SLOTS];
            int num_decode = 0;
            for (uint32_t s = 0; s < max_slots; ++s) {
                if (!slots[s].in_use) continue;
                if (slots[s].prefilling) {
                    prefill_slots[num_prefill++] = static_cast<int>(s);
                } else {
                    decode_slots[num_decode++] = static_cast<int>(s);
                }
            }

            // Step 1: Packed Multi-Sequence Prefill (batches multiple arriving prompts into ONE GPU pass!)
            if (num_prefill > 0) {
                if (engine->kv_pager.is_active() && num_prefill > 1) {
                    uint32_t need_pages[MAX_BATCH_SLOTS]{};
                    for (int pi = 0; pi < num_prefill; ++pi) {
                        const int s = prefill_slots[pi];
                        const uint32_t p_len = static_cast<uint32_t>(slots[s].job->prompt_len);
                        const uint32_t tok_end = std::min<uint32_t>(p_len + 16u, engine->context_tokens_max);
                        need_pages[s] = std::max(engine->kv_pager.slot_num_pages(s),
                                                 engine->kv_pool.needed_pages_for(tok_end));
                    }
                    int filtered[MAX_BATCH_SLOTS]{};
                    num_prefill = engine->kv_pager.sched_filter_slots(prefill_slots, num_prefill, need_pages, filtered, false);
                    for (int pi = 0; pi < num_prefill; ++pi) prefill_slots[pi] = filtered[pi];
                }
                drop_slot0_adaptive();
                const uint32_t chunk_budget = (num_decode == 0)
                    ? PREFILL_BATCH_MAX
                    : std::min<uint32_t>(PREFILL_BATCH_MAX, config->mtp_ramp.prefill_chunk_tokens);
                PrefillSlotChunk pf_chunks[MAX_BATCH_SLOTS]{};
                int32_t pf_first_toks[MAX_BATCH_SLOTS]{};
                int n_pf = 0;
                uint32_t used_toks = 0;
                for (int pi = 0; pi < num_prefill && used_toks < chunk_budget; ++pi) {
                    const int s = prefill_slots[pi];
                    ActiveSlot& sl = slots[s];
                    BatchJob* job = sl.job;
                    const uint32_t p_len = static_cast<uint32_t>(job->prompt_len);
                    const uint32_t rem = p_len - sl.prefill_done;
                    const uint32_t avail = chunk_budget - used_toks;
                    uint32_t chunk = std::min(rem, avail);
                    if (sl.park_split > sl.prefill_done) chunk = std::min(chunk, sl.park_split - sl.prefill_done);
                    if (chunk < rem && chunk >= 8) chunk &= ~7u;
                    if (chunk == 0) break;
                    const bool is_final = (sl.prefill_done + chunk == p_len);
                    pf_chunks[n_pf++] = {
                        s,
                        job->prompt_ptr + sl.prefill_done,
                        sl.prefill_done,
                        chunk,
                        is_final,
                        sl.ds_valid,
                        job->sample
                    };
                    used_toks += chunk;
                }

                if (n_pf > 0) {
                    engine->prefill_multi_slot_chunk(pf_chunks, n_pf, pf_first_toks);
                    bool finished[MAX_BATCH_SLOTS]{};
                    for (int ci = 0; ci < n_pf; ++ci) {
                        const int s = pf_chunks[ci].slot_id;
                        ActiveSlot& sl = slots[s];
                        BatchJob* job = sl.job;
                        const uint32_t p_len = static_cast<uint32_t>(job->prompt_len);
                        sl.prefill_done += pf_chunks[ci].chunk_len;
                        if (pf_chunks[ci].is_final) {
                            const int32_t first_tok = pf_first_toks[ci];
                            sl.prefilling = false;
                            sl.pos = static_cast<int32_t>(p_len);
                            sl.anchor = first_tok;
                            sl.generated = 1;
                            job->stats.prefill_ms = static_cast<double>(clock_monotonic_ns() - job->t_prefill_start) / 1e6;
                            job->stats.generated_tokens = 1;
                            job->stats.last_token_id = first_tok;
                            const bool pushed = job->push_token(first_tok);
                            if (s == 0 && engine->use_prompt_lookup) {
                                sl.lookup.reset();
                                const size_t seed_st = (p_len > PromptLookupIndex::kHistCap) ? (p_len - PromptLookupIndex::kHistCap) : 0;
                                for (size_t pi = seed_st; pi < p_len; ++pi) sl.lookup.push(job->prompt_ptr[pi]);
                                sl.lookup.push(first_tok);
                            }
                            finished[ci] = (!pushed || first_tok == EOS_TOKEN || sl.generated >= job->max_new_tokens ||
                                            static_cast<uint32_t>(sl.pos) >= engine->context_tokens_max);
                        }
                    }
                    // Park finished prompts for the next turn, after every first token is delivered.
                    for (int ci = 0; ci < n_pf; ++ci) {
                        const int s = pf_chunks[ci].slot_id;
                        ActiveSlot& sl = slots[s];
                        BatchJob* job = sl.job;
                        const bool at_split = (sl.park_split > 0 && sl.prefill_done == sl.park_split);
                        if ((pf_chunks[ci].is_final || at_split) && !job->cancelled.load(std::memory_order_acquire)) {
                            engine->park_slot_prefix(s, job->prompt_ptr, sl.prefill_done, sl.ds_valid, at_split);
                        }
                        if (at_split) sl.park_split = 0;
                        if (pf_chunks[ci].is_final) job->t_decode_start = clock_monotonic_ns();
                        if (finished[ci]) finish_slot(s);
                    }
                }
                if (num_decode == 0) continue;
            }

            if (num_decode == 0) continue;

            // Step 2A: C=1 adaptive CUDA Graph fast path on slot 0 (zero regression vs baseline!)
            bool has_pending_or_prefill = false;
            {
                std::lock_guard<std::mutex> lk(mu);
                has_pending_or_prefill = !pending.empty() || exclusive_waiters > 0;
            }
            for (uint32_t s = 0; s < max_slots; ++s) {
                if (slots[s].in_use && slots[s].prefilling) has_pending_or_prefill = true;
            }

            if (num_decode == 1 && decode_slots[0] == 0 && !has_pending_or_prefill) {
                ActiveSlot& sl = slots[0];
                BatchJob* job = sl.job;
                const uint32_t max_rem = job->max_new_tokens - sl.generated;
                const bool can_adaptive = sl.ds_valid &&
                                          job->req_mtp == static_cast<uint32_t>(MTP_MAX_DRAFTS) &&
                                          config->mtp_ramp.drafts_by_c[1] == static_cast<uint32_t>(MTP_MAX_DRAFTS) &&
                                          engine->use_graphs && engine->spec_threshold > 0.0f &&
                                          static_cast<uint32_t>(sl.pos) + MTP_BLOCK_SIZE <= engine->context_tokens_max &&
                                          engine->can_admit_slot_kv(0, std::min<uint32_t>(static_cast<uint32_t>(sl.pos) + MTP_BLOCK_SIZE + 8u, engine->context_tokens_max));
                if (can_adaptive) {
                    const SingleAdaptiveStepOut out = engine->step_single_adaptive_slot0(
                        sl.pos, sl.anchor, max_rem, job->sample,
                        engine->use_prompt_lookup ? &sl.lookup : nullptr,
                        &slot0_draft_in_flight, &slot0_cfg_uploaded);
                    sl.pos += static_cast<int32_t>(out.count);
                    sl.anchor = out.tokens[out.count - 1];
                    job->stats.spec_steps += 1;
                    if (out.used_lookup) job->stats.lookup_steps += 1;
                    job->stats.total_drafts += out.drafts;
                    job->stats.total_accepted += out.accepted;
                    bool done_now = false;
                    for (uint32_t i = 0; i < out.count && sl.generated < job->max_new_tokens; ++i) {
                        const int32_t tok = out.tokens[i];
                        if (engine->use_prompt_lookup) sl.lookup.push(tok);
                        sl.generated += 1;
                        job->stats.generated_tokens = sl.generated;
                        job->stats.last_token_id = tok;
                        if (!job->push_token(tok) || tok == EOS_TOKEN || sl.generated >= job->max_new_tokens) { done_now = true; break; }
                    }
                    if (done_now || job->cancelled.load(std::memory_order_acquire) ||
                        static_cast<uint32_t>(sl.pos) >= engine->context_tokens_max) {
                        drop_slot0_adaptive();
                        finish_slot(0);
                    }
                    continue;
                }
            }

            // Step 2B: General Continuous Batching Step (C = 1..max_slots) with adaptive MTP ramp-down
            drop_slot0_adaptive();
            const bool pager_on = engine->kv_pager.is_active();
            if (pager_on && num_decode > 1) {
                uint32_t need_pages[MAX_BATCH_SLOTS]{};
                for (int si = 0; si < num_decode; ++si) {
                    const int s = decode_slots[si];
                    const uint32_t tok_end = std::min<uint32_t>(static_cast<uint32_t>(slots[s].pos) + MTP_BLOCK_SIZE + 8u, engine->context_tokens_max);
                    need_pages[s] = std::max(engine->kv_pager.slot_num_pages(s),
                                             engine->kv_pool.needed_pages_for(tok_end));
                }
                int filtered[MAX_BATCH_SLOTS]{};
                num_decode = engine->kv_pager.sched_filter_slots(decode_slots, num_decode, need_pages, filtered, true);
                for (int si = 0; si < num_decode; ++si) decode_slots[si] = filtered[si];
            }
            const uint32_t target_k = config->mtp_ramp.drafts_by_c[num_decode];
            uint32_t draft_budget = static_cast<uint32_t>(MTP_BLOCK_SIZE - num_decode);

            BatchSlotStepIn step_in[MAX_BATCH_SLOTS]{};
            BatchSlotStepOut step_out[MAX_BATCH_SLOTS]{};
            bool any_k = false;
            uint32_t reserved_in_step = 0;
            uint32_t total_pool_free = engine->kv_pool.free_count;
            uint32_t max_slot_pages = static_cast<uint32_t>(MAX_KV_PAGES);
            if (pager_on) {
                const KvPagerStats ps = engine->kv_pager.get_stats();
                total_pool_free = (ps.logical_free > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(ps.logical_free);
                max_slot_pages = static_cast<uint32_t>(std::min<uint64_t>(ps.vram_pages, static_cast<uint64_t>(MAX_KV_PAGES)));
            }
            auto slot_delta_pages = [&](int slot_id, uint32_t needed_tokens) -> uint32_t {
                const uint32_t clamped = std::min<uint32_t>(needed_tokens, engine->context_tokens_max);
                const uint32_t np = engine->kv_pool.needed_pages_for(clamped);
                if (np > max_slot_pages) return UINT32_MAX;
                const uint32_t cur = engine->kv_pool.slot_num_pages[slot_id];
                return (np > cur) ? (np - cur) : 0u;
            };
            for (int si = 0; si < num_decode; ++si) {
                const int s = decode_slots[si];
                ActiveSlot& sl = slots[s];
                BatchJob* job = sl.job;
                const uint32_t rem_gen = job->max_new_tokens - sl.generated;
                const uint32_t rem_ctx = (static_cast<uint32_t>(sl.pos) < engine->context_tokens_max)
                                             ? (engine->context_tokens_max - static_cast<uint32_t>(sl.pos))
                                             : 0u;
                const uint32_t avail_free = (total_pool_free >= reserved_in_step)
                                                ? (total_pool_free - reserved_in_step)
                                                : 0u;
                uint32_t k = 0;
                if (target_k > 0 && sl.ds_valid && job->req_mtp > 0 && rem_gen > 1 && rem_ctx > 1 && draft_budget > 0) {
                    k = std::min({target_k, job->req_mtp, rem_gen - 1u, rem_ctx - 1u, draft_budget});
                    while (k > 0 && slot_delta_pages(s, static_cast<uint32_t>(sl.pos) + 1u + k + 8u) > avail_free) --k;
                    draft_budget -= k;
                }
                if (k > 0) any_k = true;
                // Check KV page room for at least 1 token against remaining free pages after earlier accepted slots
                const uint32_t need_pages = slot_delta_pages(s, static_cast<uint32_t>(sl.pos) + 1u + k + 8u);
                if (need_pages > avail_free) {
                    // Out of KV pool pages for this sequence -> terminate cleanly as length limit
                    finish_slot(s);
                    // Compact remaining decode_slots
                    for (int m = si + 1; m < num_decode; ++m) decode_slots[m - 1] = decode_slots[m];
                    --num_decode;
                    --si;
                    continue;
                }
                reserved_in_step += need_pages;
                step_in[si] = {s, sl.pos, sl.anchor, k, sl.ds_valid, job->sample};
            }
            if (num_decode == 0) continue;

            const bool commit_ds_k0 = config->mtp_ramp.commit_dspark_in_batch;
            engine->step_batch_decode(step_in, num_decode, commit_ds_k0, step_out);

            for (int si = 0; si < num_decode; ++si) {
                const int s = decode_slots[si];
                ActiveSlot& sl = slots[s];
                BatchJob* job = sl.job;
                if (!any_k && !commit_ds_k0) sl.ds_valid = false;
                const auto& r = step_out[si];
                sl.pos += static_cast<int32_t>(r.count);
                sl.anchor = r.tokens[r.count - 1];
                job->stats.spec_steps += 1;  // draft-free steps count too, or spec_dl is inflated
                if (r.drafts > 0) {
                    job->stats.total_drafts += r.drafts;
                    job->stats.total_accepted += r.accepted;
                }
                bool done_now = false;
                for (uint32_t i = 0; i < r.count && sl.generated < job->max_new_tokens; ++i) {
                    const int32_t tok = r.tokens[i];
                    if (s == 0 && engine->use_prompt_lookup) sl.lookup.push(tok);
                    sl.generated += 1;
                    job->stats.generated_tokens = sl.generated;
                    job->stats.last_token_id = tok;
                    if (!job->push_token(tok) || tok == EOS_TOKEN || sl.generated >= job->max_new_tokens) { done_now = true; break; }
                }
                if (done_now || job->cancelled.load(std::memory_order_acquire) ||
                    static_cast<uint32_t>(sl.pos) >= engine->context_tokens_max) {
                    finish_slot(s);
                }
            }
        }
        drop_slot0_adaptive();
    }
};

ContinuousScheduler g_scheduler{};

// Exclusive use of the engine for one request. The wait can be long, so callers check
// `abandoned` afterwards: if set, the client has left (or the server is stopping), batched work
// was not interrupted and the engine must not be used.
struct EngineLock {
    std::unique_lock<std::mutex> lk;
    bool exclusive = false;
    bool abandoned = false;
    explicit EngineLock(int fd) {
        g_engine_waiting.fetch_add(1, std::memory_order_relaxed);
        lk = std::unique_lock<std::mutex>(g_engine_mutex);
        abandoned = request_abandoned(fd);
        if (!abandoned) {
            g_scheduler.acquire_exclusive();
            exclusive = true;
            abandoned = request_abandoned(fd);
        }
        g_engine_waiting.fetch_sub(1, std::memory_order_relaxed);
        if (!exclusive) return;
        g_engine_busy.store(true, std::memory_order_relaxed);
        if (g_engine_ptr) g_engine_ptr->set_slot_adapter(0, t_req_adapter);
    }
    ~EngineLock() { release(); }
    void release() {
        if (exclusive) {
            if (g_engine_ptr) g_engine_ptr->set_slot_adapter(0, -1);
            g_engine_busy.store(false, std::memory_order_relaxed);
            g_scheduler.release_exclusive();
            exclusive = false;
        }
        if (lk.owns_lock()) lk.unlock();
    }
};

void handle_semif_score(
    int fd, std::string_view body, Engine& engine, const Tokenizer& tokenizer,
    const ServerConfig& config, ServerBuffers& buffers, TokBufferPool& tok_pool, ConnSlot& slot) {
    static constexpr char kLetters[17] = "ABCDEFGHIJKLMNOP";
    int32_t slot_tids[16]{};

    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || (body[pos] != '{' && body[pos] != '[')) {
        ByteWriter eb(slot.small_buf, kSmallBufBytes);
        eb.append_slice("{\"error\":\"ValueError: body must be a JSON object or array\"}");
        send_json_response(fd, 400, eb.slice());
        return;
    }

    const bool is_batch = (body[pos] == '[');
    std::vector<PreparedSemifRow> prepared;
    const char* err = nullptr;
    int phase1_err_status = 0;
    bool phase1_abandoned = false;

    // Phase 1: parse, validate, hash, and tokenize all rows BEFORE acquiring EngineLock.
    {
        TokBufLease lease(tok_pool);
        ServerBuffers& tok_buffers = lease.get();
        for (int i = 0; i < 16; ++i) {
            int32_t tmp[4];
            const std::string_view letter(&kLetters[i], 1);
            const size_t n = tokenizer.encode_into(letter, false, tok_buffers.tok_scratch, tmp, 4);
            if (n != 1 || tokenizer.decode_token_bytes(tmp[0], false) != letter) {
                err = "Answer slot letter is not a single exact round-trip token";
                phase1_err_status = 500;
                break;
            }
            slot_tids[i] = tmp[0];
        }

        if (phase1_err_status == 0) {
            if (!is_batch) {
                const size_t rstart = pos;
                skip_json_value(body, pos);
                PreparedSemifRow row;
                if (!prepare_semif_row(body.substr(rstart, pos - rstart), tokenizer, config, tok_buffers, row, &err)) {
                    if (!err) err = "Invalid score row";
                    phase1_err_status = 400;
                } else {
                    prepared.push_back(std::move(row));
                }
            } else {
                constexpr size_t kMaxScoreBatchRows = 1024;
                ++pos;
                bool ok = true;
                while (pos < body.size() && ok) {
                    if (request_abandoned(fd)) { phase1_abandoned = true; break; }
                    skip_ws(body, pos);
                    if (pos >= body.size() || body[pos] == ']') break;
                    if (prepared.size() >= kMaxScoreBatchRows) {
                        err = "Score batch exceeds maximum of 1024 rows";
                        ok = false;
                        break;
                    }
                    if (body[pos] != '{') {
                        err = "Each element in score batch must be a JSON object";
                        ok = false;
                        break;
                    }
                    const size_t rstart = pos;
                    skip_json_value(body, pos);
                    PreparedSemifRow row;
                    if (!prepare_semif_row(body.substr(rstart, pos - rstart), tokenizer, config, tok_buffers, row, &err)) {
                        ok = false;
                        break;
                    }
                    prepared.push_back(std::move(row));
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ',') ++pos;
                }
                if (!phase1_abandoned && !ok) {
                    if (!err) err = "Invalid score batch";
                    phase1_err_status = 400;
                }
            }
        }
    }
    if (phase1_abandoned) return;
    if (phase1_err_status != 0) {
        ByteWriter eb(slot.small_buf, kSmallBufBytes);
        eb.append_slice("{\"error\":");
        eb.append_json_escaped(err);
        eb.append_byte('}');
        send_json_response(fd, phase1_err_status, eb.slice());
        return;
    }

    // Phase 2: acquire EngineLock and score prepared rows into per-connection reply buffer.
    size_t reply_need = 64;
    for (const PreparedSemifRow& r : prepared) {
        size_t opt_bytes = 0;
        for (const std::string& oid : r.opt_ids) opt_bytes += oid.size() + 32;
        reply_need += 6 * (r.row_id.size() + opt_bytes + config.weights_id.size()) + 1024;
    }
    ReplyBuffer reply(slot.response_buf, kConnResponseBytes, reply_need);
    ByteWriter bw(reply.ptr, reply.cap);
    EngineLock engine_lock(fd);
    if (engine_lock.abandoned) return;

    if (!is_batch) {
        if (!execute_semif_row(prepared[0], engine, config, buffers, slot_tids, bw, &err)) {
            engine_lock.release();
            ByteWriter eb(slot.small_buf, kSmallBufBytes);
            eb.append_slice("{\"error\":");
            eb.append_json_escaped(err ? std::string_view(err) : std::string_view("Invalid score row"));
            eb.append_byte('}');
            send_json_response(fd, 400, eb.slice());
            return;
        }
        engine_lock.release();
        send_json_response(fd, 200, bw.slice());
        return;
    }

    bool ok = bw.try_append_byte('[');
    for (size_t i = 0; i < prepared.size() && ok; ++i) {
        if (request_abandoned(fd)) return;
        if (i > 0) ok = ok && bw.try_append_byte(',');
        if (!ok || !execute_semif_row(prepared[i], engine, config, buffers, slot_tids, bw, &err)) {
            ok = false;
            break;
        }
    }
    ok = ok && bw.try_append_byte(']');
    engine_lock.release();
    if (!ok) {
        ByteWriter eb(slot.small_buf, kSmallBufBytes);
        eb.append_slice("{\"error\":");
        eb.append_json_escaped(err ? std::string_view(err) : std::string_view("Invalid score batch"));
        eb.append_byte('}');
        send_json_response(fd, 400, eb.slice());
        return;
    }
    send_json_response(fd, 200, bw.slice());
}

// Holds the adapter a request selected via "model" for the request's lifetime.
struct AdapterScope {
    Engine& engine;
    int adapter = -1;
    explicit AdapterScope(Engine& e) : engine(e) {}
    ~AdapterScope() {
        t_req_adapter = -1;
        engine.lora_release(adapter);
    }
};

bool contains_ci(std::string_view hay, std::string_view needle) {
    if (needle.size() > hay.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        size_t j = 0;
        while (j < needle.size() && std::tolower(static_cast<unsigned char>(hay[i + j])) == needle[j]) ++j;
        if (j == needle.size()) return true;
    }
    return false;
}

// Resolves the request's "model": a loaded adapter name selects that adapter; the base name or
// any other id serves the base model, except ids that look like adapters ("lora") but are not
// loaded, which fail so an A/B arm never silently falls back to the base model.
bool resolve_request_adapter_model(int fd, std::string_view model, Engine& engine, const ServerConfig& config,
                                   AdapterScope& scope, char* small_buf) {
    if (model.empty() || model == config.model_name) return true;
    if (engine.lora_max > 0) {
        scope.adapter = engine.lora_acquire(std::string(model));
        if (scope.adapter >= 0) {
            t_req_adapter = scope.adapter;
            return true;
        }
    }
    if (contains_ci(model, "lora")) {
        char msg[256];
        std::snprintf(msg, sizeof(msg), "The model '%.*s' does not exist (LoRA adapter not loaded)",
                      static_cast<int>(std::min<size_t>(model.size(), 160)), model.data());
        send_error_json(fd, 404, msg, "invalid_request_error", small_buf, kSmallBufBytes);
        return false;
    }
    return true;
}

// A parsed and validated /v1/chat/completions request with its schemas compiled. All of this can be
// slow for large requests, so it happens before the engine is taken.
struct ChatRequest {
    std::string_view messages_json, effective_tools_json;  // the latter without tools ruled out by tool_choice
    std::string_view req_model, effort;
    int32_t max_tokens = 1;
    float req_temp = 0.0f, req_top_p = 1.0f;
    int32_t req_top_k = 0, req_mtp = 0;
    bool has_seed = false;
    uint64_t req_seed = 0;
    bool stream = false, include_usage = false, enable_thinking = true;
    uint32_t max_reasoning_tokens = 0;
    ToolChoiceMode tool_choice = ToolChoiceMode::Auto;
    bool forced_tool = false;
    bool has_tools = false, require_tool_call = false, allow_tool_calls = true;
    StopList stops;
    std::vector<std::string_view> image_parts;
    JsonSchema json_schema;  // response_format, if json_constrained
    bool json_constrained = false;
    ToolSchemas tool_schemas;
    bool tool_schemas_built = false;

    // Storage behind the views above.
    char req_model_buf[160], effort_buf[32];
    std::string filtered_tools;

    ChatRequest() = default;
    ChatRequest(const ChatRequest&) = delete;
    ChatRequest& operator=(const ChatRequest&) = delete;
};

// Returns false once an error was sent.
bool parse_chat_request(int fd, std::string_view body, const ServerConfig& config, ChatRequest& r,
                        char* err_buf, size_t err_cap) {
    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", err_buf, err_cap);
        return false;
    }
    ++pos;

    std::string_view tools_json, response_format_raw, forced_tool_name;
    char key_buf[128], forced_tool_buf[256];
    const int32_t output_cap = static_cast<int32_t>(std::min(config.max_output_tokens, config.context_tokens_max));
    bool has_max_completion_tokens = false;
    bool has_max_reasoning = false;
    bool invalid_tool_choice = false;
    const char* field_error = nullptr;
    r.req_model = config.model_name;
    r.effort = config.default_effort;
    r.max_tokens = output_cap;
    r.req_temp = config.default_temperature;
    r.req_top_p = config.default_top_p;
    r.req_top_k = config.default_top_k;
    r.max_reasoning_tokens = config.max_reasoning_tokens;
    r.req_mtp = static_cast<int32_t>(config.default_mtp);

    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == '}') break;
        const size_t key_start = pos;
        if (pos >= body.size() || body[pos] != '"') {
            send_error_json(fd, 400, "Malformed JSON key", "invalid_request_error", err_buf, err_cap);
            return false;
        }
        std::string_view k;
        const bool key_ok = parse_json_string(body, pos, key_buf, sizeof(key_buf), &k);
        if (!key_ok) {
            pos = key_start;
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') {
            send_error_json(fd, 400, "Expected ':' in JSON", "invalid_request_error", err_buf, err_cap);
            return false;
        }
        ++pos;
        skip_ws(body, pos);

        int64_t iv = 0;
        double dv = 0.0;
        bool bv = false;
        if (!key_ok) {
            skip_json_value(body, pos);
        } else if (k == "messages") {
            const size_t start = pos; skip_json_value(body, pos); r.messages_json = body.substr(start, pos - start);
        } else if (k == "tools") {
            const size_t start = pos; skip_json_value(body, pos); tools_json = body.substr(start, pos - start);
        } else if (k == "tool_choice") {
            if (!parse_tool_choice(body, pos, &r.tool_choice, forced_tool_buf, sizeof(forced_tool_buf), &forced_tool_name)) invalid_tool_choice = true;
        } else if (k == "model") {
            const size_t val_start = pos;
            std::string_view ms;
            if (parse_json_string(body, pos, r.req_model_buf, sizeof(r.req_model_buf), &ms)) r.req_model = ms;
            else { pos = val_start; skip_json_value(body, pos); }
        } else if (k == "reasoning_effort") {
            if (pos < body.size() && body[pos] == '"') {
                const size_t val_start = pos;
                std::string_view es;
                if (parse_json_string(body, pos, r.effort_buf, sizeof(r.effort_buf), &es)) r.effort = es;
                else { pos = val_start; skip_json_value(body, pos); }
            } else {
                const size_t start = pos; skip_json_value(body, pos);
                const std::string_view rn = trim_ascii_ws(body.substr(start, pos - start));
                if (!rn.empty() && rn.size() <= sizeof(r.effort_buf) && rn != "null") {
                    std::memcpy(r.effort_buf, rn.data(), rn.size());
                    r.effort = std::string_view(r.effort_buf, rn.size());
                }
            }
        } else if (k == "max_completion_tokens") {
            if (parse_json_i64_opt(body, pos, &iv)) { r.max_tokens = clamp_i64_to_i32(iv, 1, output_cap); has_max_completion_tokens = true; }
        } else if (k == "max_tokens") {
            if (parse_json_i64_opt(body, pos, &iv) && !has_max_completion_tokens) r.max_tokens = clamp_i64_to_i32(iv, 1, output_cap);
        } else if (k == "temperature") {
            if (parse_json_f64_opt(body, pos, &dv)) r.req_temp = static_cast<float>(dv);
        } else if (k == "top_p") {
            if (parse_json_f64_opt(body, pos, &dv)) r.req_top_p = static_cast<float>(dv);
        } else if (k == "top_k") {
            if (parse_json_i64_opt(body, pos, &iv)) r.req_top_k = clamp_i64_to_i32(iv, 0, VOCAB_UNPADDED);
        } else if (k == "seed") {
            if (parse_json_i64_opt(body, pos, &iv)) { r.req_seed = static_cast<uint64_t>(iv); r.has_seed = true; }
        } else if (k == "stream") {
            r.stream = parse_json_bool(body, pos);
        } else if (k == "enable_thinking") {
            if (parse_json_bool_opt(body, pos, &bv)) r.enable_thinking = bv;
        } else if (k == "chat_template_kwargs") {
            const size_t start = pos; skip_json_value(body, pos);
            std::string_view et;
            if (extract_raw_field(body.substr(start, pos - start), "enable_thinking", &et)) {
                et = trim_ascii_ws(et);
                if (et == "false") r.enable_thinking = false;
                else if (et == "true") r.enable_thinking = true;
            }
        } else if (k == "max_reasoning_tokens") {
            if (parse_json_i64_opt(body, pos, &iv)) {
                r.max_reasoning_tokens = static_cast<uint32_t>(std::clamp<int64_t>(iv, 0, INT32_MAX));
                has_max_reasoning = true;
            }
        } else if (k == "response_format") {
            const size_t start = pos; skip_json_value(body, pos);
            response_format_raw = body.substr(start, pos - start);
        } else if (k == "stream_options") {
            const size_t start = pos; skip_json_value(body, pos);
            r.include_usage = extract_bool_field(body.substr(start, pos - start), "include_usage");
        } else if (k == "mtp") {
            if (parse_json_i64_opt(body, pos, &iv)) r.req_mtp = clamp_i64_to_i32(iv, 0, MTP_MAX_DRAFTS);
        } else if (k == "stop") {
            if (!parse_stop_field(body, pos, r.stops)) field_error = kStopFieldError;
        } else {
            const size_t start = pos; skip_json_value(body, pos);
            const char* unsupported = unsupported_choice_field(k, body.substr(start, pos - start), /*chat=*/true);
            if (unsupported) field_error = unsupported;
        }
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') ++pos;
    }

    if (invalid_tool_choice) {
        send_error_json(fd, 400, "Invalid 'tool_choice' (expected 'none', 'auto', 'required', or function object)", "invalid_request_error", err_buf, err_cap);
        return false;
    }
    if (field_error) {
        send_error_json(fd, 400, field_error, "invalid_request_error", err_buf, err_cap);
        return false;
    }

    if (r.messages_json.size() < 2 || r.messages_json[0] != '[') {
        send_error_json(fd, 400, "'messages' must be a non-empty array", "invalid_request_error", err_buf, err_cap);
        return false;
    }
    if (r.max_tokens < 1) r.max_tokens = 1;
    if (!std::isfinite(r.req_temp) || r.req_temp < 0.0f) r.req_temp = 0.0f;
    if (!std::isfinite(r.req_top_p) || r.req_top_p <= 0.0f || r.req_top_p > 1.0f) r.req_top_p = 1.0f;
    if (r.req_top_k < 0) r.req_top_k = 0;
    r.req_mtp = std::clamp(r.req_mtp, 0, MTP_MAX_DRAFTS);
    // Default reasoning budget: the server's for low effort, four times that for medium and up.
    if (!has_max_reasoning && !(r.effort == "none" || r.effort == "minimal" || r.effort == "low")) {
        r.max_reasoning_tokens = static_cast<uint32_t>(std::min<uint64_t>(4ULL * r.max_reasoning_tokens, INT32_MAX));
    }

    r.effective_tools_json = (r.tool_choice == ToolChoiceMode::None) ? std::string_view{} : tools_json;
    if (!forced_tool_name.empty()) {
        if (!filter_tools_by_name(tools_json, forced_tool_name, &r.filtered_tools)) {
            send_error_json(fd, 400, "Requested 'tool_choice' function not found in 'tools'", "invalid_request_error", err_buf, err_cap);
            return false;
        }
        r.effective_tools_json = r.filtered_tools;
        r.forced_tool = true;
    }

    std::string schema_err;
    bool ok = parse_response_format(response_format_raw, &r.json_schema, &r.json_constrained, &schema_err);
    r.has_tools = json_array_has_items(r.effective_tools_json);
    r.require_tool_call = (r.tool_choice == ToolChoiceMode::Required && r.has_tools && !r.json_constrained);
    r.allow_tool_calls = (r.tool_choice != ToolChoiceMode::None);
    if (ok && !r.json_constrained && r.has_tools && (config.constrain_tool_calls || r.require_tool_call)) {
        r.tool_schemas_built = r.tool_schemas.build(r.effective_tools_json, &schema_err);
        ok = schema_err.empty();
    }
    if (!ok) {
        send_error_json(fd, 400, schema_err, "invalid_request_error", err_buf, err_cap);
        return false;
    }
    collect_image_parts(r.messages_json, r.image_parts);
    return true;
}

// Renders and tokenizes the request's prompt. `images` are its decoded images, if it has any.
// Returns false once an error was sent.
bool encode_chat_prompt(int fd, const ChatRequest& r, const Tokenizer& tokenizer, const ServerConfig& config,
                        TokBufferPool& tok_pool, RequestImages* images, std::vector<int32_t>& prompt,
                        uint32_t* system_prefix_tokens, char* err_buf, size_t err_cap) {
    const char* error = nullptr;
    uint16_t status = 400;
    {
        TokBufLease lease(tok_pool);
        ServerBuffers& tok_buffers = lease.get();
        const ChatEncodeResult enc = encode_chat_template_zero_alloc(
            tokenizer, r.messages_json, r.effective_tools_json, r.effort, config.keep_history_thinking,
            r.enable_thinking || r.require_tool_call, tok_buffers, images);
        if (enc.error) {
            error = enc.error;
        } else if (enc.overflow) {
            status = 413;
            error = "Rendered prompt exceeds static buffer or max_context";
        } else if (enc.prompt_len == 0 || enc.prompt_len >= config.context_tokens_max) {
            error = "Prompt empty or exceeds max_context";
        } else {
            prompt.assign(tok_buffers.prompt_tokens, tok_buffers.prompt_tokens + enc.prompt_len);
            *system_prefix_tokens = enc.system_prefix_tokens;
        }
    }
    if (error) send_error_json(fd, status, error, "invalid_request_error", err_buf, err_cap);
    return error == nullptr;
}

// Exclusive use of the engine for one generation, with what must be undone before giving it back.
struct ExclusiveRun {
    Engine& engine;
    EngineLock lock;
    float* vision = nullptr;  // image embeddings on the GPU

    ExclusiveRun(Engine& e, int fd) : engine(e), lock(fd) {}
    ExclusiveRun(const ExclusiveRun&) = delete;
    ExclusiveRun& operator=(const ExclusiveRun&) = delete;
    ~ExclusiveRun() { end(); }

    // Call as soon as generation is over: the reply may take long to build and send.
    void end() {
        if (lock.exclusive) {
            engine.constraint = {};
            if (vision) CUDA_CHECK(cudaFree(vision));
            vision = nullptr;
        }
        lock.release();
    }
};

// Requests with images, constrained output or checked tool calls: one at a time.
void run_chat_exclusive(
    int fd, ChatRequest& r, Engine& engine, const Tokenizer& tokenizer, const ServerConfig& config,
    ServerBuffers& buffers, TokBufferPool& tok_pool, ConnSlot& slot, std::atomic<uint64_t>& prng_state) {
    if (!r.image_parts.empty() && (!engine.model || !engine.model->mw.vision.loaded)) {
        send_error_json(fd, 400, "Loaded checkpoint does not include vision encoder weights", "invalid_request_error", slot.small_buf, kSmallBufBytes);
        return;
    }
    RequestImages images;
    if (!prepare_request_images(fd, r.image_parts, config, images, slot.small_buf, kSmallBufBytes)) return;
    std::vector<int32_t> prompt;
    uint32_t system_prefix_tokens = 0;
    if (!encode_chat_prompt(fd, r, tokenizer, config, tok_pool, &images, prompt, &system_prefix_tokens, slot.small_buf, kSmallBufBytes)) return;
    const uint32_t prompt_len = static_cast<uint32_t>(prompt.size());
    const uint32_t gen_limit = std::min<uint32_t>(static_cast<uint32_t>(r.max_tokens),
                                                  config.context_tokens_max - prompt_len);

    uint64_t local_prng = next_prng_seed(prng_state);
    char req_id_buf[33];
    std::memcpy(req_id_buf, "chatcmpl-", 9);
    fill_random_hex(local_prng, req_id_buf + 9, 24);
    const std::string_view req_id(req_id_buf, 33);
    const int64_t created = epoch_seconds();

    InklingStreamParser parser{};
    parser.init(&tokenizer, config.raw_thinking, local_prng);
    if (!r.enable_thinking && !r.require_tool_call) parser.section = InklingSection::Text;
    parser.parse_tool_calls = r.allow_tool_calls;
    local_prng = local_prng * 6364136223846793005ULL + 1;
    if (!r.has_seed) {
        r.req_seed = local_prng ^ clock_monotonic_ns();
        local_prng = local_prng * 6364136223846793005ULL + 1;
    }

    ExclusiveRun run(engine, fd);
    if (run.lock.abandoned) return;
    engine.sample_params = {r.req_temp, r.req_top_p, r.req_top_k, r.req_seed};
    Engine::VisionInput vision_in{};
    if (images.count > 0) {
        size_t total_vis_toks = 0;
        run.vision = engine.encode_images(images.items, images.count, &total_vis_toks);
        if (!run.vision || total_vis_toks == 0) {
            run.end();
            send_error_json(fd, 503, "Not enough GPU memory to encode the images; retry later or send fewer or smaller images", "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        images.release();  // the pixels are on the GPU now; let the next image request decode
        vision_in = {run.vision, total_vis_toks};
    }

    JsonConstraintCtx json_ctx{};
    ToolCallConstraintCtx tool_ctx{};
    if (r.json_constrained) {
        json_ctx.init(&tokenizer, &r.json_schema, r.enable_thinking, engine.sample_params, buffers.order_buf);
        engine.constraint = {&JsonConstraintCtx::choose_cb, &json_ctx, buffers.logits_buf};
        r.req_mtp = 0;
    }
    // Tool calls are generated freely (with speculative drafts); a call whose arguments miss
    // its schema is regenerated from its <|content_invoke_tool_json|> token with the schema
    // enforced (see repair_tool_call below).
    LoopGuard loop_guard{};
    loop_guard.enabled = config.loop_guard;
    loop_guard.max_reasoning = r.max_reasoning_tokens;
    loop_guard.start(buffers.gen_tokens, 0);
    const bool check_tool_calls = r.tool_schemas_built && config.constrain_tool_calls;
    if (r.require_tool_call && r.tool_schemas_built) {
        tool_ctx.init(&tokenizer, &r.tool_schemas, engine.sample_params, buffers.order_buf, /*require_call=*/true);
        engine.constraint = {&ToolCallConstraintCtx::choose_cb, &tool_ctx, buffers.logits_buf};
        r.req_mtp = 0;
    }
    // Returns false if no repair was needed or possible. `reset_ctx` re-syncs the caller's
    // token callback after the parser is rebuilt from the kept tokens.
    auto repair_tool_call = [&](GenerateStats& stats, TokenCallbackFn cb, void* cb_ctx, auto&& reset_ctx) -> bool {
        if (!check_tool_calls) return false;
        const int64_t bad = find_invalid_tool_call(tokenizer, r.tool_schemas, buffers.gen_tokens,
                                                   stats.generated_tokens, buffers.order_buf);
        if (bad < 0) return false;
        const uint32_t keep = static_cast<uint32_t>(bad) + 1;
        const uint32_t len2 = prompt_len + keep;
        if (keep >= gen_limit || len2 >= config.context_tokens_max) return false;
        prompt.resize(prompt_len);
        prompt.insert(prompt.end(), buffers.gen_tokens, buffers.gen_tokens + keep);
        tool_ctx.init(&tokenizer, &r.tool_schemas, engine.sample_params, buffers.order_buf);
        for (uint32_t i = 0; i < keep; ++i) tool_ctx.accept(buffers.gen_tokens[i]);
        parser.init(&tokenizer, config.raw_thinking, local_prng);
        if (!r.enable_thinking && !r.require_tool_call) parser.section = InklingSection::Text;
        parser.parse_tool_calls = r.allow_tool_calls;
        for (uint32_t i = 0; i < keep; ++i) (void)parser.feed(buffers.gen_tokens[i]);
        reset_ctx();
        engine.constraint = {&ToolCallConstraintCtx::choose_cb, &tool_ctx, buffers.logits_buf};
        loop_guard.start(buffers.gen_tokens, keep);
        loop_guard.max_reasoning = 0;
        const GenerateStats s2 = engine.generate_with_hint(
            prompt.data(), len2, system_prefix_tokens, gen_limit - keep, 0,
            buffers.gen_tokens + keep, gen_limit - keep, cb, cb_ctx, vision_in);
        engine.constraint = {};
        if (loop_guard.pending != LoopGuard::None) { loop_guard.stopped = true; loop_guard.pending = LoopGuard::None; }
        printf("[http] tool call arguments for '%.*s' missed their schema; regenerated %u tokens from token %u (%u replaced)\n",
               static_cast<int>(tool_ctx.header_len), tool_ctx.header, s2.generated_tokens, keep, tool_ctx.replaced);
        add_continuation_stats(stats, keep, s2);
        return true;
    };

    // After the guard stopped generation: in reasoning, drop the repeats, close the reasoning
    // block and let the model go on (at most twice); otherwise the generation ends as "length".
    auto resolve_loops = [&](GenerateStats& stats, TokenCallbackFn cb, void* cb_ctx, auto&& reset_ctx) {
        for (int round = 0; loop_guard.pending != LoopGuard::None; ++round) {
            const LoopGuard::Act act = loop_guard.pending;
            const uint32_t keep = loop_guard.cut;
            printf("[http] %s: %s at token %u (period %u, reasoning %u tokens)\n",
                   act == LoopGuard::EndThinking && round < 2 ? "closing reasoning" : "stopping",
                   loop_guard.period > 0 ? "repetition loop" : "reasoning budget reached",
                   keep, loop_guard.period, loop_guard.reasoning_tokens);
            if (act != LoopGuard::EndThinking || round >= 2) { loop_guard.stopped = true; loop_guard.pending = LoopGuard::None; break; }
            const uint32_t len2 = prompt_len + keep + 1;
            if (keep + 1 >= gen_limit || len2 >= config.context_tokens_max) {
                loop_guard.stopped = true; loop_guard.pending = LoopGuard::None; break;
            }
            buffers.gen_tokens[keep] = tokenizer.id_end_message;
            prompt.resize(prompt_len);
            prompt.insert(prompt.end(), buffers.gen_tokens, buffers.gen_tokens + keep + 1);
            parser.init(&tokenizer, config.raw_thinking, local_prng);
            if (!r.enable_thinking && !r.require_tool_call) parser.section = InklingSection::Text;
            parser.parse_tool_calls = r.allow_tool_calls;
            for (uint32_t i = 0; i <= keep; ++i) (void)parser.feed(buffers.gen_tokens[i]);
            if (r.require_tool_call && r.tool_schemas_built) {
                tool_ctx.init(&tokenizer, &r.tool_schemas, engine.sample_params, buffers.order_buf, /*require_call=*/true);
                for (uint32_t i = 0; i <= keep; ++i) tool_ctx.accept(buffers.gen_tokens[i]);
                engine.constraint = {&ToolCallConstraintCtx::choose_cb, &tool_ctx, buffers.logits_buf};
            }
            reset_ctx();
            loop_guard.start(buffers.gen_tokens, keep + 1);
            loop_guard.reasoning_tokens = 0;
            loop_guard.max_reasoning = (round == 0 && r.max_reasoning_tokens > 0) ? std::max(1u, r.max_reasoning_tokens / 2) : r.max_reasoning_tokens;
            const GenerateStats s2 = engine.generate_with_hint(
                prompt.data(), len2, system_prefix_tokens, gen_limit - keep - 1, static_cast<uint32_t>(r.req_mtp),
                buffers.gen_tokens + keep + 1, gen_limit - keep - 1, cb, cb_ctx, vision_in);
            add_continuation_stats(stats, keep + 1, s2);
        }
    };

    ChatSink base{&parser, &r.stops, &loop_guard};
    base.fd = fd;
    base.json_ctx = &json_ctx;
    base.tool_ctx = &tool_ctx;
    auto log_request = [&](const GenerateStats& st, const char* kind) {
        const Timings t = derive_timings(st);
        printf("[http] POST /v1/chat/completions%s prompt=%u (cached=%u) gen=%u temp=%.2f prefill=%.1fms decode=%.1fms (%.1f tok/s, dl=%.2f)%s\n",
               kind, st.prompt_tokens, st.cached_tokens, st.generated_tokens, r.req_temp, st.prefill_ms, st.decode_ms, t.tps, t.dl, adapter_log_tag().c_str());
        std::fflush(stdout);
    };

    if (!r.stream) {
        ChatSink& ctx = base;
        GenerateStats stats = engine.generate_with_hint(
            prompt.data(), prompt_len, system_prefix_tokens,
            gen_limit, static_cast<uint32_t>(r.req_mtp), buffers.gen_tokens, gen_limit, ChatSink::on_token, &ctx, vision_in);
        auto proceed = [&] { return !ctx.gone && !ctx.hit_stop && !ctx.dead_end(); };
        auto resync = [&] { ctx.scanned_len = 0; };
        if (proceed()) resolve_loops(stats, ChatSink::on_token, &ctx, resync);
        if (proceed() && !loop_guard.stopped) (void)repair_tool_call(stats, ChatSink::on_token, &ctx, resync);
        run.end();
        if (ctx.gone) return;
        if (ctx.dead_end()) {
            send_error_json(fd, 500, kConstraintDeadEnd, "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        if (!ctx.hit_stop) parser.surface_lost_text();
        log_request(stats, "");
        send_chat_response(fd, parser, req_id, created, r.req_model, ctx.finish_reason(stats), stats,
                           slot.response_buf, kConnResponseBytes);
        return;
    }

    // --- STREAMING SSE ---
    if (!send_sse_headers(fd)) return;
    const ByteWriter frame_prefix = chat_sse_frame_prefix(slot.sse_buf, req_id, created, r.req_model);
    if (!send_chat_sse_delta(fd, frame_prefix, DeltaKind::Role, "assistant", nullptr)) return;
    ChatStreamSink sctx(base, frame_prefix, config.sse_keepalive_ms);

    GenerateStats stats = engine.generate_with_hint(
        prompt.data(), prompt_len, system_prefix_tokens,
        gen_limit, static_cast<uint32_t>(r.req_mtp), buffers.gen_tokens, gen_limit, ChatStreamSink::on_token, &sctx, vision_in);
    // Text already streamed stays sent; the rebuilt parser resumes after it.
    auto proceed = [&] { return !sctx.gone && !sctx.hit_stop && !sctx.dead_end(); };
    auto resync = [&] {
        sctx.emitted_len = std::min(sctx.emitted_len, parser.content_writer.length);
        sctx.scanned_len = std::min(sctx.scanned_len, parser.content_writer.length);
    };
    if (proceed()) resolve_loops(stats, ChatStreamSink::on_token, &sctx, resync);
    if (proceed() && !loop_guard.stopped) (void)repair_tool_call(stats, ChatStreamSink::on_token, &sctx, resync);
    run.end();
    if (sctx.gone) return;
    if (sctx.dead_end()) { send_sse_error(fd, kConstraintDeadEnd); return; }
    if (!finish_chat_stream(sctx, stats, r.include_usage)) return;
    log_request(stats, " (stream)");
}

void run_chat_batched(
    int fd, ChatRequest& r, const Tokenizer& tokenizer, const ServerConfig& config,
    TokBufferPool& tok_pool, ConnSlot& slot, std::atomic<uint64_t>& prng_state) {
    std::vector<int32_t> local_prompt;
    uint32_t system_prefix_tokens = 0;
    if (!encode_chat_prompt(fd, r, tokenizer, config, tok_pool, nullptr, local_prompt, &system_prefix_tokens, slot.small_buf, kSmallBufBytes)) return;
    uint64_t local_prng = next_prng_seed(prng_state);
    if (!r.has_seed) r.req_seed = local_prng;

    const uint32_t gen_limit = std::min<uint32_t>(
        static_cast<uint32_t>(r.max_tokens),
        std::min<uint32_t>(static_cast<uint32_t>(kConnGenTokensMax),
                           config.context_tokens_max - static_cast<uint32_t>(local_prompt.size())));

    char req_id_buf[33];
    std::memcpy(req_id_buf, "chatcmpl-", 9);
    fill_random_hex(local_prng, req_id_buf + 9, 24);
    const std::string_view req_id(req_id_buf, 33);
    const int64_t created = epoch_seconds();

    InklingStreamParser parser{};
    parser.init(&tokenizer, config.raw_thinking, local_prng);
    if (!r.enable_thinking) parser.section = InklingSection::Text;
    parser.parse_tool_calls = r.allow_tool_calls;

    LoopGuard loop_guard{};
    loop_guard.enabled = config.loop_guard;
    loop_guard.max_reasoning = r.max_reasoning_tokens;
    loop_guard.start(slot.gen_tokens, 0);

    const SampleParams sp{r.req_temp, r.req_top_p, r.req_top_k, r.req_seed};
    const size_t orig_prompt_len = local_prompt.size();

    // Matches handle_chat_completions::resolve_loops(): on LoopGuard::EndThinking, trim repeated
    // reasoning tokens, append <|end_message|>, and run a continuation batched pass so the model
    // emits its final answer (at most twice).
    auto resolve_loops_batched = [&](GenerateStats& stats, bool& ring_overflowed, const bool* gone,
                                     TokenCallbackFn cb, void* cb_ctx, ContinuousScheduler::BatchEndFn batch_end, auto&& reset_ctx) {
        for (int round = 0; loop_guard.pending != LoopGuard::None; ++round) {
            if (g_stop_requested.load(std::memory_order_acquire) || *gone) break;
            const LoopGuard::Act act = loop_guard.pending;
            const uint32_t keep = loop_guard.cut;
            printf("[http] %s: %s at token %u (period %u, reasoning %u tokens)\n",
                   act == LoopGuard::EndThinking && round < 2 ? "closing reasoning" : "stopping",
                   loop_guard.period > 0 ? "repetition loop" : "reasoning budget reached",
                   keep, loop_guard.period, loop_guard.reasoning_tokens);
            if (act != LoopGuard::EndThinking || round >= 2) {
                loop_guard.stopped = true;
                loop_guard.pending = LoopGuard::None;
                break;
            }
            const uint32_t len2 = static_cast<uint32_t>(orig_prompt_len) + keep + 1;
            if (keep + 1 >= gen_limit || len2 >= config.context_tokens_max) {
                loop_guard.stopped = true;
                loop_guard.pending = LoopGuard::None;
                break;
            }
            slot.gen_tokens[keep] = tokenizer.id_end_message;
            local_prompt.resize(orig_prompt_len);
            local_prompt.insert(local_prompt.end(), slot.gen_tokens, slot.gen_tokens + keep + 1);
            parser.init(&tokenizer, config.raw_thinking, local_prng);
            if (!r.enable_thinking) parser.section = InklingSection::Text;
            parser.parse_tool_calls = r.allow_tool_calls;
            for (uint32_t i = 0; i <= keep; ++i) (void)parser.feed(slot.gen_tokens[i]);
            reset_ctx();
            loop_guard.start(slot.gen_tokens, keep + 1);
            loop_guard.reasoning_tokens = 0;
            loop_guard.max_reasoning = (round == 0 && r.max_reasoning_tokens > 0) ? std::max(1u, r.max_reasoning_tokens / 2) : r.max_reasoning_tokens;
            bool ovf2 = false;
            const GenerateStats s2 = g_scheduler.run_batched(
                fd, local_prompt.data(), local_prompt.size(), gen_limit - keep - 1, static_cast<uint32_t>(r.req_mtp),
                sp, slot.gen_tokens + keep + 1, gen_limit - keep - 1, cb, cb_ctx, &ovf2, system_prefix_tokens, batch_end);
            if (ovf2) {
                ring_overflowed = true;
                break;
            }
            add_continuation_stats(stats, keep + 1, s2);
        }
    };

    ChatSink base{&parser, &r.stops, &loop_guard};
    base.poll_disconnect = false;  // run_batched already polls client_fd per batch pop
    auto log_request = [&](const GenerateStats& st, const char* kind) {
        const Timings t = derive_timings(st);
        printf("[http] POST /v1/chat/completions (%s) prompt=%u (cached=%u) gen=%u temp=%.2f prefill=%.1fms decode=%.1fms (%.1f tok/s, dl=%.2f)%s\n",
               kind, st.prompt_tokens, st.cached_tokens, st.generated_tokens, r.req_temp, st.prefill_ms, st.decode_ms, t.tps, t.dl, adapter_log_tag().c_str());
        std::fflush(stdout);
    };
    bool ring_overflowed = false;

    if (!r.stream) {
        ChatSink& ctx = base;  // run_batched watches the connection
        GenerateStats stats = g_scheduler.run_batched(
            fd, local_prompt.data(), local_prompt.size(), gen_limit, static_cast<uint32_t>(r.req_mtp),
            sp, slot.gen_tokens, gen_limit, ChatSink::on_token, &ctx, &ring_overflowed, system_prefix_tokens);
        if (!ring_overflowed && !ctx.gone && !ctx.hit_stop) {
            resolve_loops_batched(stats, ring_overflowed, &ctx.gone, ChatSink::on_token, &ctx, nullptr, [&] { ctx.scanned_len = 0; });
        }
        if (request_abandoned(fd)) return;
        if (ring_overflowed || stats.generated_tokens == 0) {
            const char* msg = ring_overflowed ? "Output token ring overflow" : "The request could not be scheduled";
            send_error_json(fd, 500, msg, "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        if (!ctx.hit_stop) parser.surface_lost_text();
        log_request(stats, "batched");
        send_chat_response(fd, parser, req_id, created, r.req_model, ctx.finish_reason(stats), stats,
                           slot.response_buf, kConnResponseBytes);
        return;
    }

    // --- STREAMING SSE ---
    if (!send_sse_headers(fd)) return;
    const ByteWriter frame_prefix = chat_sse_frame_prefix(slot.sse_buf, req_id, created, r.req_model);
    if (!send_chat_sse_delta(fd, frame_prefix, DeltaKind::Role, "assistant", nullptr)) return;
    base.fd = fd;
    ChatStreamSink sctx(base, frame_prefix, config.sse_keepalive_ms, /*coalesce=*/true);

    GenerateStats stats = g_scheduler.run_batched(
        fd, local_prompt.data(), local_prompt.size(), gen_limit, static_cast<uint32_t>(r.req_mtp),
        sp, slot.gen_tokens, gen_limit, ChatStreamSink::on_token, &sctx, &ring_overflowed, system_prefix_tokens,
        ChatStreamSink::on_batch_end);
    if (!ring_overflowed && !sctx.gone && !sctx.hit_stop) {
        auto resync = [&] {
            sctx.pending_kind = DeltaKind::Empty;
            sctx.pending_start = 0;
            sctx.pending_end = 0;
            sctx.emitted_len = std::min(sctx.emitted_len, parser.content_writer.length);
            sctx.scanned_len = std::min(sctx.scanned_len, parser.content_writer.length);
        };
        resolve_loops_batched(stats, ring_overflowed, &sctx.gone, ChatStreamSink::on_token, &sctx,
                              ChatStreamSink::on_batch_end, resync);
    }
    if (sctx.gone) return;
    if (ring_overflowed || stats.generated_tokens == 0) {
        send_sse_error(fd, ring_overflowed ? "Client reads too slowly; output was cut off" : "The request could not be scheduled");
        return;
    }
    if (!finish_chat_stream(sctx, stats, r.include_usage)) return;
    log_request(stats, "batched, stream");
}

void handle_chat_completions(
    int fd, std::string_view body, Engine& engine, const Tokenizer& tokenizer,
    const ServerConfig& config, ServerBuffers& buffers, TokBufferPool& tok_pool,
    ConnSlot& slot, std::atomic<uint64_t>& prng_state) {
    ChatRequest r;
    if (!parse_chat_request(fd, body, config, r, slot.small_buf, kSmallBufBytes)) return;
    AdapterScope adapter_scope(engine);
    if (!resolve_request_adapter_model(fd, r.req_model, engine, config, adapter_scope, slot.small_buf)) return;
    const bool exclusive = !g_scheduler.enabled || r.json_constrained || !r.image_parts.empty() || r.forced_tool ||
                           (r.has_tools && (config.constrain_tool_calls || r.tool_choice == ToolChoiceMode::Required));
    if (exclusive) {
        run_chat_exclusive(fd, r, engine, tokenizer, config, buffers, tok_pool, slot, prng_state);
    } else {
        run_chat_batched(fd, r, tokenizer, config, tok_pool, slot, prng_state);
    }
}

void handle_text_completions(
    int fd, std::string_view body, Engine& engine, const Tokenizer& tokenizer,
    const ServerConfig& config, TokBufferPool& tok_pool, ConnSlot& slot, std::atomic<uint64_t>& prng_state) {
    size_t pos = 0;
    skip_ws(body, pos);
    if (pos >= body.size() || body[pos] != '{') {
        send_error_json(fd, 400, "Invalid JSON body", "invalid_request_error", slot.small_buf, kSmallBufBytes);
        return;
    }
    ++pos;

    std::string_view prompt;
    std::unique_ptr<char[]> prompt_text;
    std::vector<int32_t> prompt_tokens;
    bool has_token_prompt = false;
    const int32_t output_cap = static_cast<int32_t>(std::min(config.max_output_tokens, config.context_tokens_max));
    int32_t max_tokens = output_cap;
    float req_temp = config.default_temperature;
    float req_top_p = config.default_top_p;
    int32_t req_top_k = config.default_top_k;
    bool has_seed = false;
    uint64_t req_seed = 0;
    bool stream = false;
    bool echo = false;
    int32_t req_logprobs = 0;
    bool return_tokens_as_token_ids = false;
    struct LogitBiasEntry { int32_t token_id; float bias; };
    std::vector<LogitBiasEntry> logit_biases;
    int32_t req_mtp = static_cast<int32_t>(config.default_mtp);
    char req_model_buf[160], key_buf[128];
    std::string_view req_model = config.model_name;
    const char* field_error = nullptr;
    StopList stops{};

    while (pos < body.size()) {
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == '}') break;
        const size_t key_start = pos;
        if (pos >= body.size() || body[pos] != '"') break;
        std::string_view k;
        const bool key_ok = parse_json_string(body, pos, key_buf, sizeof(key_buf), &k);
        if (!key_ok) {
            pos = key_start;
            skip_json_value(body, pos);
        }
        skip_ws(body, pos);
        if (pos >= body.size() || body[pos] != ':') break;
        ++pos;
        skip_ws(body, pos);

        int64_t iv = 0;
        double dv = 0.0;
        bool bv = false;
        if (!key_ok) {
            skip_json_value(body, pos);
        } else if (k == "prompt") {
            if (pos < body.size() && body[pos] == '"') {
                const size_t start = pos; skip_json_value(body, pos);
                const std::string_view raw = body.substr(start, pos - start);
                prompt_text.reset(new char[raw.size() + 1]);
                size_t p = 0;
                if (!parse_json_text(raw, p, prompt_text.get(), raw.size() + 1, &prompt)) {
                    send_error_json(fd, 400, "'prompt' is not a valid JSON string", "invalid_request_error", slot.small_buf, kSmallBufBytes);
                    return;
                }
            } else if (pos < body.size() && body[pos] == '[') {
                ++pos;
                has_token_prompt = true;
                prompt_tokens.clear();
                while (pos < body.size()) {
                    skip_ws(body, pos);
                    if (pos >= body.size()) break;
                    if (body[pos] == ']') { ++pos; break; }
                    int64_t tid = 0;
                    if (parse_json_i64_opt(body, pos, &tid) && tid >= 0 && tid < VOCAB_UNPADDED) {
                        if (prompt_tokens.size() < kPromptTokensMax) {
                            prompt_tokens.push_back(static_cast<int32_t>(tid));
                        } else {
                            field_error = "Prompt exceeds max_context";
                        }
                    }
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ',') ++pos;
                }
            } else {
                skip_json_value(body, pos);
            }
        } else if (k == "model") {
            const size_t val_start = pos;
            std::string_view ms;
            if (parse_json_string(body, pos, req_model_buf, sizeof(req_model_buf), &ms)) req_model = ms;
            else { pos = val_start; skip_json_value(body, pos); }
        } else if (k == "max_tokens") {
            if (parse_json_i64_opt(body, pos, &iv)) max_tokens = clamp_i64_to_i32(iv, 1, output_cap);
        } else if (k == "temperature") {
            if (parse_json_f64_opt(body, pos, &dv)) req_temp = static_cast<float>(dv);
        } else if (k == "top_p") {
            if (parse_json_f64_opt(body, pos, &dv)) req_top_p = static_cast<float>(dv);
        } else if (k == "top_k") {
            if (parse_json_i64_opt(body, pos, &iv)) req_top_k = clamp_i64_to_i32(iv, 0, VOCAB_UNPADDED);
        } else if (k == "seed") {
            if (parse_json_i64_opt(body, pos, &iv)) { req_seed = static_cast<uint64_t>(iv); has_seed = true; }
        } else if (k == "stream") {
            stream = parse_json_bool(body, pos);
        } else if (k == "echo") {
            echo = parse_json_bool(body, pos);
        } else if (k == "logprobs") {
            if (pos < body.size() && (body[pos] == 't' || body[pos] == 'f')) {
                if (parse_json_bool_opt(body, pos, &bv)) req_logprobs = bv ? 1 : 0;
            } else if (parse_json_i64_opt(body, pos, &iv)) {
                req_logprobs = clamp_i64_to_i32(iv, 0, 64);
            }
        } else if (k == "return_tokens_as_token_ids") {
            return_tokens_as_token_ids = parse_json_bool(body, pos);
        } else if (k == "logit_bias") {
            if (pos < body.size() && body[pos] == '{') {
                ++pos;
                char bk_buf[32];
                while (pos < body.size()) {
                    skip_ws(body, pos);
                    if (pos >= body.size()) break;
                    if (body[pos] == '}') { ++pos; break; }
                    std::string_view bk;
                    if (!parse_json_string(body, pos, bk_buf, sizeof(bk_buf), &bk)) {
                        send_error_json(fd, 400, "'logit_bias' keys must be token IDs", "invalid_request_error", slot.small_buf, kSmallBufBytes);
                        return;
                    }
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ':') ++pos;
                    double bval = 0.0;
                    if (parse_json_f64_opt(body, pos, &bval) && std::isfinite(bval)) {
                        char tid_z[32];
                        if (!bk.empty() && bk.size() < sizeof(tid_z)) {
                            std::memcpy(tid_z, bk.data(), bk.size());
                            tid_z[bk.size()] = '\0';
                            char* endp = nullptr;
                            long long tid = std::strtoll(tid_z, &endp, 10);
                            if (endp == tid_z + bk.size() && tid >= 0 && tid < VOCAB_UNPADDED) {
                                const float clamped = static_cast<float>(std::clamp(bval, -100.0, 100.0));
                                logit_biases.push_back({static_cast<int32_t>(tid), clamped});
                            }
                        }
                    }
                    skip_ws(body, pos);
                    if (pos < body.size() && body[pos] == ',') ++pos;
                }
            } else {
                skip_json_value(body, pos);
            }
        } else if (k == "mtp") {
            if (parse_json_i64_opt(body, pos, &iv)) req_mtp = clamp_i64_to_i32(iv, 0, MTP_MAX_DRAFTS);
        } else if (k == "stop") {
            if (!parse_stop_field(body, pos, stops)) field_error = kStopFieldError;
        } else {
            const size_t start = pos; skip_json_value(body, pos);
            const char* unsupported = unsupported_choice_field(k, body.substr(start, pos - start), /*chat=*/false);
            if (unsupported) field_error = unsupported;
        }
        skip_ws(body, pos);
        if (pos < body.size() && body[pos] == ',') ++pos;
    }

    if (field_error) {
        send_error_json(fd, 400, field_error, "invalid_request_error", slot.small_buf, kSmallBufBytes);
        return;
    }

    AdapterScope adapter_scope(engine);
    if (!resolve_request_adapter_model(fd, req_model, engine, config, adapter_scope, slot.small_buf)) {
        return;
    }

    if (!has_token_prompt && !prompt.empty()) {
        TokBufLease lease(tok_pool);
        ServerBuffers& tok_buffers = lease.get();
        const size_t n = tokenizer.encode_into(prompt, true, tok_buffers.tok_scratch, tok_buffers.prompt_tokens, kPromptTokensMax);
        prompt_tokens.assign(tok_buffers.prompt_tokens, tok_buffers.prompt_tokens + n);
    }
    const size_t prompt_len = prompt_tokens.size();
    if (prompt_len == 0) {
        send_error_json(fd, 400, "'prompt' must be a non-empty string or token ID array", "invalid_request_error", slot.small_buf, kSmallBufBytes);
        return;
    }
    if (prompt_len >= config.context_tokens_max) {
        send_error_json(fd, 400, "Prompt exceeds max_context", "invalid_request_error", slot.small_buf, kSmallBufBytes);
        return;
    }
    GrowBuffer echo_prompt_buf;
    if (echo && has_token_prompt) {
        GrowBuffer raw_echo;
        for (int32_t tid : prompt_tokens) {
            (void)raw_echo.try_append_slice(tokenizer.decode_token_bytes(tid, false));
        }
        (void)append_utf8_clean(echo_prompt_buf, raw_echo.slice());
        prompt = echo_prompt_buf.slice();
    }
    if (max_tokens < 1) max_tokens = 1;
    if (!std::isfinite(req_temp) || req_temp < 0.0f) req_temp = 0.0f;
    if (!std::isfinite(req_top_p) || req_top_p <= 0.0f || req_top_p > 1.0f) req_top_p = 1.0f;
    if (req_top_k < 0) req_top_k = 0;
    req_mtp = std::clamp(req_mtp, 0, MTP_MAX_DRAFTS);
    const uint32_t gen_limit = std::min<uint32_t>(static_cast<uint32_t>(max_tokens),
                                                  config.context_tokens_max - static_cast<uint32_t>(prompt_len));

    uint64_t local_prng = next_prng_seed(prng_state);
    char req_id_buf[29];
    std::memcpy(req_id_buf, "cmpl-", 5);
    fill_random_hex(local_prng, req_id_buf + 5, 24);
    const std::string_view req_id(req_id_buf, 29);
    const int64_t created = epoch_seconds();

    InklingStreamParser parser{};
    parser.init(&tokenizer, true, local_prng);
    if (!has_seed) {
        req_seed = local_prng ^ clock_monotonic_ns();
        local_prng = local_prng * 6364136223846793005ULL + 1;
    }

    if (req_logprobs > 0 || !logit_biases.empty()) {
        if (stream || gen_limit != 1) {
            send_error_json(fd, 400, "'logprobs' and 'logit_bias' are only supported with max_tokens=1 and stream=false",
                            "invalid_request_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        std::vector<float> logits_row(VOCAB_UNPADDED);
        float* logits = logits_row.data();
        EngineLock engine_lock(fd);
        if (engine_lock.abandoned) return;
        engine.sample_params = {req_temp, req_top_p, req_top_k, req_seed};
        const GenerateStats stats = engine.generate_with_hint(
            prompt_tokens.data(), prompt_len, 0, 1, 0, nullptr, 0, nullptr, nullptr, VisionInput{}, logits);
        engine_lock.release();
        for (const LogitBiasEntry& lb : logit_biases) {
            if (std::isfinite(logits[lb.token_id])) logits[lb.token_id] += lb.bias;
        }
        const double inv_t = (req_temp >= 1e-4f) ? (1.0 / static_cast<double>(req_temp)) : 1.0;
        double max_l = -std::numeric_limits<double>::infinity();
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            const double lv = static_cast<double>(safe_logit(logits[v])) * inv_t;
            if (lv > max_l) max_l = lv;
        }
        double sum_exp = 0.0;
        if (std::isfinite(max_l)) {
            for (int v = 0; v < VOCAB_UNPADDED; ++v) {
                const double lv = static_cast<double>(safe_logit(logits[v])) * inv_t;
                if (std::isfinite(lv)) sum_exp += std::exp(lv - max_l);
            }
        }
        const double lse = (std::isfinite(max_l) && sum_exp > 0.0)
            ? (max_l + std::log(sum_exp))
            : std::numeric_limits<double>::quiet_NaN();
        if (!std::isfinite(lse)) {
            send_error_json(fd, 500, "Model produced non-finite logits", "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }

        const int k_top = std::clamp(req_logprobs > 0 ? req_logprobs : 1, 1, 64);
        int32_t top_ids[64];
        double top_vals[64];
        for (int i = 0; i < k_top; ++i) { top_ids[i] = -1; top_vals[i] = -std::numeric_limits<double>::infinity(); }
        for (int v = 0; v < VOCAB_UNPADDED; ++v) {
            const double lv = static_cast<double>(safe_logit(logits[v])) * inv_t;
            if (lv > top_vals[k_top - 1]) {
                int j = k_top - 1;
                while (j > 0 && lv > top_vals[j - 1]) {
                    top_vals[j] = top_vals[j - 1];
                    top_ids[j] = top_ids[j - 1];
                    --j;
                }
                top_vals[j] = lv;
                top_ids[j] = v;
            }
        }
        int32_t chosen_tid = (top_ids[0] >= 0) ? top_ids[0] : 0;
        if (req_temp >= 1e-4f) {
            uint64_t rng = req_seed ? req_seed : 0x9e3779b97f4a7c15ULL;
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            const double u = static_cast<double>(rng >> 11) * (1.0 / 9007199254740992.0);
            const int32_t V = VOCAB_UNPADDED;
            const int32_t k_lim = (req_top_k > 0 && req_top_k < V) ? req_top_k : V;
            if (k_lim == V && req_top_p >= 1.0f) {
                double r = u * sum_exp;
                chosen_tid = top_ids[0];
                for (int32_t v = 0; v < V; ++v) {
                    const double lv = static_cast<double>(safe_logit(logits[v])) * inv_t;
                    if (!std::isfinite(lv)) continue;
                    r -= std::exp(lv - max_l);
                    if (r <= 0.0) { chosen_tid = v; break; }
                }
            } else {
                std::vector<int32_t> order_ids(VOCAB_UNPADDED);
                int32_t* order = order_ids.data();
                auto by_logit = [logits](int32_t a, int32_t b) { return safe_logit(logits[a]) > safe_logit(logits[b]); };
                std::iota(order, order + V, 0);
                const int32_t k_scan = (req_top_p < 1.0f) ? std::min<int32_t>(k_lim, 2048) : k_lim;
                if (k_scan < V) std::nth_element(order, order + k_scan, order + V, by_logit);
                if (req_top_p < 1.0f) std::sort(order, order + k_scan, by_logit);
                auto weight_of = [&](int32_t tid) -> double {
                    const double lv = static_cast<double>(safe_logit(logits[tid])) * inv_t;
                    return std::isfinite(lv) ? std::exp(lv - max_l) : 0.0;
                };
                double z = 0.0;
                for (int32_t i = 0; i < k_scan; ++i) z += weight_of(order[i]);
                int32_t keep = k_scan;
                if (req_top_p < 1.0f && z > 0.0) {
                    double cum = 0.0;
                    for (int32_t i = 0; i < k_scan; ++i) {
                        cum += weight_of(order[i]) / z;
                        if (cum >= static_cast<double>(req_top_p)) { keep = i + 1; break; }
                    }
                }
                double zk = 0.0;
                for (int32_t i = 0; i < keep; ++i) zk += weight_of(order[i]);
                double r = u * zk;
                chosen_tid = order[0];
                for (int32_t i = 0; i < keep; ++i) {
                    const double wi = weight_of(order[i]);
                    if (!(wi > 0.0)) continue;
                    r -= wi;
                    if (r <= 0.0) { chosen_tid = order[i]; break; }
                }
            }
        }
        const double raw_chosen_lp = static_cast<double>(safe_logit(logits[chosen_tid])) * inv_t - lse;
        const double chosen_lp = std::isfinite(raw_chosen_lp) ? raw_chosen_lp : -1e9;
        GrowBuffer text;
        if (echo) (void)append_utf8_clean(text, prompt);
        (void)append_utf8_clean(text, tokenizer.decode_token_bytes(chosen_tid, false));

        auto format_tok_key = [&](int32_t tid, char* buf, size_t cap) -> std::string_view {
            if (return_tokens_as_token_ids) {
                int n = std::snprintf(buf, cap, "token_id:%d", tid);
                return (n > 0 && static_cast<size_t>(n) < cap) ? std::string_view(buf, static_cast<size_t>(n)) : std::string_view{};
            }
            const std::string_view piece = tokenizer.decode_token_bytes(tid, false);
            if (is_valid_utf8(piece)) return piece;
            // Part of a character: spelled "bytes:\\xe2" like OpenAI does, so keys stay distinct.
            static constexpr char kHex[] = "0123456789abcdef";
            ByteWriter kw(buf, cap);
            bool fits = kw.try_append_slice("bytes:");
            for (const char ch : piece) {
                const uint8_t b = static_cast<uint8_t>(ch);
                const char esc[4] = {'\\', 'x', kHex[b >> 4], kHex[b & 15]};
                fits = fits && kw.try_append_slice(std::string_view(esc, 4));
            }
            return kw.slice();
        };

        ReplyBuffer reply(slot.response_buf, kConnResponseBytes, 6 * text.length + 1024 * 1024);
        ByteWriter bw(reply.ptr, reply.cap);
        bool ok = true;
        ok = ok && bw.try_append_slice("{\"id\":");
        ok = ok && bw.try_append_json_escaped(req_id);
        ok = ok && bw.try_append_fmt(",\"object\":\"text_completion\",\"created\":%lld,\"model\":", static_cast<long long>(created));
        ok = ok && bw.try_append_json_escaped(req_model);
        ok = ok && bw.try_append_slice(",\"choices\":[{\"index\":0,\"text\":");
        ok = ok && bw.try_append_json_escaped(text.slice());
        if (req_logprobs > 0) {
            char tk_buf[1024];
            const size_t tok_off = echo ? prompt.size() : 0;
            ok = ok && bw.try_append_fmt(",\"logprobs\":{\"text_offset\":[%zu],\"token_logprobs\":[%.10f],\"tokens\":[",
                                         tok_off, chosen_lp);
            ok = ok && bw.try_append_json_escaped(format_tok_key(chosen_tid, tk_buf, sizeof(tk_buf)));
            ok = ok && bw.try_append_slice("],\"top_logprobs\":[{");
            bool first_top = true;
            for (int i = 0; i < k_top && ok; ++i) {
                if (top_ids[i] < 0) break;
                if (!first_top) ok = ok && bw.try_append_byte(',');
                first_top = false;
                ok = ok && bw.try_append_json_escaped(format_tok_key(top_ids[i], tk_buf, sizeof(tk_buf)));
                const double tlp = top_vals[i] - lse;
                ok = ok && bw.try_append_fmt(":%.10f", std::isfinite(tlp) ? tlp : -1e9);
            }
            ok = ok && bw.try_append_slice("}]}");
        } else {
            ok = ok && bw.try_append_slice(",\"logprobs\":null");
        }
        ok = ok && bw.try_append_slice(",\"finish_reason\":");
        ok = ok && bw.try_append_json_escaped((chosen_tid == EOS_TOKEN) ? "stop" : "length");
        ok = ok && bw.try_append_fmt(
            "}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":1,\"total_tokens\":%u},"
            "\"timings\":{\"prefill_ms\":%.2f,\"decode_ms\":0.00,\"tokens_per_second\":0.00}}",
            stats.prompt_tokens, stats.prompt_tokens + 1u, stats.prefill_ms);
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded available memory", "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        printf("[http] POST /v1/completions (logprobs=%d, bias=%zu) prompt=%u (cached=%u) prefill=%.1fms%s\n",
               req_logprobs, logit_biases.size(), stats.prompt_tokens, stats.cached_tokens, stats.prefill_ms, adapter_log_tag().c_str());
        std::fflush(stdout);
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (!stream) {
        struct CmplCtx {
            InklingStreamParser* parser;
            const StopList* stops;
            int fd;
            size_t scanned_len = 0;
            bool hit_stop = false;
            bool gone = false;
            static bool on_token(void* p, int32_t tid) {
                auto* self = static_cast<CmplCtx*>(p);
                if (request_abandoned(self->fd)) { self->gone = true; return false; }
                if (tid == self->parser->tokenizer->id_eos) return false;
                (void)self->parser->feed(tid);
                if (self->stops->count > 0) {
                    const std::string_view full = self->parser->content_writer.slice();
                    const size_t overlap = (self->stops->max_len > 1) ? (self->stops->max_len - 1) : 0;
                    const size_t scan_from = (self->scanned_len > overlap) ? (self->scanned_len - overlap) : 0;
                    size_t rel_idx = 0;
                    if (self->stops->find_first(full.substr(scan_from), &rel_idx)) {
                        self->parser->content_writer.length = scan_from + rel_idx;
                        self->hit_stop = true;
                        return false;
                    }
                    self->scanned_len = full.size();
                }
                return true;
            }
        } cctx{&parser, &stops, fd};

        EngineLock engine_lock(fd);
        if (engine_lock.abandoned) return;
        engine.sample_params = {req_temp, req_top_p, req_top_k, req_seed};
        const GenerateStats stats = engine.generate(
            prompt_tokens.data(), prompt_len, gen_limit, static_cast<uint32_t>(req_mtp), nullptr, 0, CmplCtx::on_token, &cctx);
        engine_lock.release();
        if (cctx.gone) return;
        const bool hit_eos = (stats.last_token_id == EOS_TOKEN);
        const double dec_toks = static_cast<double>(stats.generated_tokens > 0 ? stats.generated_tokens - 1 : 0);
        const double tps = (stats.decode_ms > 0.0) ? (dec_toks * 1000.0 / stats.decode_ms) : 0.0;

        GrowBuffer text;
        if (echo) (void)append_utf8_clean(text, prompt);
        (void)text.try_append_slice(parser.content_writer.slice());
        ReplyBuffer reply(slot.response_buf, kConnResponseBytes, 6 * text.length + 8192);
        ByteWriter bw(reply.ptr, reply.cap);
        bool ok = true;
        ok = ok && bw.try_append_slice("{\"id\":");
        ok = ok && bw.try_append_json_escaped(req_id);
        ok = ok && bw.try_append_fmt(",\"object\":\"text_completion\",\"created\":%lld,\"model\":", static_cast<long long>(created));
        ok = ok && bw.try_append_json_escaped(req_model);
        ok = ok && bw.try_append_slice(",\"choices\":[{\"index\":0,\"text\":");
        ok = ok && bw.try_append_json_escaped(text.slice());
        ok = ok && bw.try_append_slice(",\"logprobs\":null,\"finish_reason\":");
        ok = ok && bw.try_append_json_escaped((cctx.hit_stop || hit_eos) ? "stop" : "length");
        ok = ok && bw.try_append_fmt(
            "}],\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u},"
            "\"timings\":{\"prefill_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.2f}}",
            stats.prompt_tokens, stats.generated_tokens, stats.prompt_tokens + stats.generated_tokens,
            stats.prefill_ms, stats.decode_ms, tps);
        if (!ok) {
            send_error_json(fd, 500, "Response exceeded available memory", "server_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        send_json_response(fd, 200, bw.slice());
        return;
    }

    EngineLock engine_lock(fd);
    if (engine_lock.abandoned) return;
    engine.sample_params = {req_temp, req_top_p, req_top_k, req_seed};
    if (!send_sse_headers(fd)) return;
    ByteWriter frame_prefix(slot.sse_buf, kSseFrameBytes);
    frame_prefix.append_slice("data: {\"id\":");
    frame_prefix.append_json_escaped(req_id);
    frame_prefix.append_fmt(",\"object\":\"text_completion\",\"created\":%lld,\"model\":", static_cast<long long>(created));
    frame_prefix.append_json_escaped(req_model);
    frame_prefix.append_slice(",\"choices\":[{\"index\":0,\"text\":");

    if (echo && !prompt.empty()) {
        constexpr size_t kEchoChunkBytes = 4096;
        size_t off = 0;
        while (off < prompt.size()) {
            size_t end = std::min(prompt.size(), off + kEchoChunkBytes);
            if (end < prompt.size()) {
                for (size_t back = 0; back < 4 && end > off + 1 && (static_cast<uint8_t>(prompt[end]) & 0xC0u) == 0x80u; ++back) {
                    --end;
                }
            }
            ByteWriter eb = frame_prefix;
            if (!eb.try_append_json_escaped(prompt.substr(off, end - off)) ||
                !eb.try_append_slice(",\"logprobs\":null,\"finish_reason\":null}]}\n\n") ||
                !send_all(fd, eb.slice())) {
                return;
            }
            off = end;
        }
    }

    struct StreamCmplCtx {
        int fd;
        ByteWriter frame_prefix;
        InklingStreamParser* parser;
        const StopList* stops;
        size_t emitted_len = 0;
        size_t scanned_len = 0;
        bool hit_stop = false;
        bool conn_ok = true;

        bool send_text(std::string_view text) {
            ByteWriter bw = frame_prefix;
            if (!bw.try_append_json_escaped(text) ||
                !bw.try_append_slice(",\"logprobs\":null,\"finish_reason\":null}]}\n\n") ||
                !send_all(fd, bw.slice())) {
                conn_ok = false;
                return false;
            }
            return true;
        }

        static bool on_token(void* p, int32_t tid) {
            auto* self = static_cast<StreamCmplCtx*>(p);
            if (request_abandoned(self->fd)) {
                self->conn_ok = false;
                return false;
            }
            if (tid == self->parser->tokenizer->id_eos) return false;
            const auto d = self->parser->feed(tid);
            if (!d.content.empty()) {
                if (self->stops->count > 0) {
                    const std::string_view full = self->parser->content_writer.slice();
                    const size_t hold = (self->stops->max_len > 1) ? (self->stops->max_len - 1) : 0;
                    const size_t scan_from = (self->scanned_len > hold) ? (self->scanned_len - hold) : 0;
                    size_t rel_idx = 0;
                    if (self->stops->find_first(full.substr(scan_from), &rel_idx)) {
                        const size_t idx = scan_from + rel_idx;
                        if (idx > self->emitted_len) {
                            (void)self->send_text(full.substr(self->emitted_len, idx - self->emitted_len));
                        }
                        self->emitted_len = idx;
                        self->hit_stop = true;
                        return false;
                    }
                    self->scanned_len = full.size();
                    const size_t send_end = utf8_safe_holdback_end(full, self->emitted_len, hold);
                    if (send_end > self->emitted_len) {
                        if (!self->send_text(full.substr(self->emitted_len, send_end - self->emitted_len))) {
                            return false;
                        }
                        self->emitted_len = send_end;
                    }
                } else {
                    if (!self->send_text(d.content)) return false;
                    self->emitted_len = self->parser->content_writer.length;
                }
            }
            return true;
        }
    } scctx{fd, frame_prefix, &parser, &stops};

    const GenerateStats stats = engine.generate(
        prompt_tokens.data(), prompt_len, gen_limit, static_cast<uint32_t>(req_mtp), nullptr, 0, StreamCmplCtx::on_token, &scctx);
    engine_lock.release();
    if (!scctx.conn_ok) return;
    if (stops.count > 0 && !scctx.hit_stop && scctx.emitted_len < parser.content_writer.length) {
        const std::string_view rem = parser.content_writer.slice().substr(scctx.emitted_len);
        if (!scctx.send_text(rem)) return;
    }
    ByteWriter bw = frame_prefix;
    bw.append_slice("\"\",\"logprobs\":null,\"finish_reason\":");
    bw.append_json_escaped((scctx.hit_stop || stats.last_token_id == EOS_TOKEN) ? "stop" : "length");
    bw.append_slice("}]}\n\n");
    (void)send_all(fd, bw.slice());
    (void)send_all(fd, "data: [DONE]\n\n");
}

// --- LoRA adapter management -----------------------------------------------------------------

void append_lora_list(ByteWriter& bw, Engine& engine) {
    bw.append_slice("[");
    bool first = true;
    std::lock_guard<std::mutex> lk(lora_slots_mutex());
    for (int a = 0; a < engine.lora_max; ++a) {
        const LoraAdapterSlot& sl = engine.lora_slots[a];
        if (!sl.loaded) continue;
        if (!first) bw.append_slice(",");
        first = false;
        bw.append_slice("{\"name\":");
        bw.append_json_escaped(sl.name);
        bw.append_slice(",\"path\":");
        bw.append_json_escaped(sl.path);
        bw.append_fmt(",\"rank\":%d,\"alpha\":%g,\"active_requests\":%d}", sl.rank, static_cast<double>(sl.alpha), sl.refs);
    }
    bw.append_slice("]");
}

bool path_under_root(const std::string& path, std::string_view root, std::string* canonical_out = nullptr) {
    char rp[PATH_MAX];
    if (!::realpath(path.c_str(), rp)) return false;
    if (!root.empty()) {
        char rr[PATH_MAX];
        const std::string root_s(root);
        if (!::realpath(root_s.c_str(), rr)) return false;
        const size_t n = std::strlen(rr);
        const bool ok = std::strncmp(rp, rr, n) == 0 && (rp[n] == '/' || rp[n] == '\0' || (n == 1 && rr[0] == '/'));
        if (!ok) return false;
    }
    if (canonical_out) *canonical_out = rp;
    return true;
}

void handle_lora_load(int fd, std::string_view body, Engine& engine, const ServerConfig& config, char* small_buf) {
    char nbuf[160], pbuf[1024];
    std::string_view name, path;
    if (!extract_string_field(body, "lora_name", nbuf, sizeof(nbuf), &name) || name.empty() ||
        !extract_string_field(body, "lora_path", pbuf, sizeof(pbuf), &path) || path.empty()) {
        send_error_json(fd, 400, "lora_name and lora_path are required", "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    if (engine.lora_max == 0) {
        send_error_json(fd, 400, "LoRA is disabled on this server (start it with --max-loras N)", "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    if (name == config.model_name) {
        send_error_json(fd, 400, "lora_name must differ from the base model name", "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    if (config.lora_root.empty()) {
        send_error_json(fd, 403, "runtime adapter loading is disabled (start the server with --lora-root DIR)", "permission_error", small_buf, kSmallBufBytes);
        return;
    }
    std::string dir(path);
    if (dir[0] != '/') dir = std::string(config.lora_root) + "/" + dir;
    std::string canonical_dir;
    if (!path_under_root(dir, config.lora_root, &canonical_dir)) {
        send_error_json(fd, 400, "lora_path must be an existing directory under the server's --lora-root", "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    std::string err;
    if (engine.lora_load(std::string(name), canonical_dir, &err) < 0) {
        const int code = (err.find("already loaded") != std::string::npos) ? 409 : 400;
        send_error_json(fd, code, err.c_str(), "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    ByteWriter bw(small_buf, kSmallBufBytes);
    bw.append_slice("{\"status\":\"ok\",\"lora_name\":");
    bw.append_json_escaped(name);
    bw.append_slice("}");
    send_json_response(fd, 200, bw.slice());
}

void handle_lora_unload(int fd, std::string_view body, Engine& engine, const ServerConfig& config, char* small_buf) {
    if (config.lora_root.empty()) {
        send_error_json(fd, 403, "runtime adapter management is disabled (start the server with --lora-root DIR)", "permission_error", small_buf, kSmallBufBytes);
        return;
    }
    char nbuf[160];
    std::string_view name;
    if (!extract_string_field(body, "lora_name", nbuf, sizeof(nbuf), &name) || name.empty()) {
        send_error_json(fd, 400, "lora_name is required", "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    std::string err;
    if (!engine.lora_unload(std::string(name), &err)) {
        const int code = (err.find("in use") != std::string::npos) ? 409 : 404;
        send_error_json(fd, code, err.c_str(), "invalid_request_error", small_buf, kSmallBufBytes);
        return;
    }
    ByteWriter bw(small_buf, kSmallBufBytes);
    bw.append_slice("{\"status\":\"ok\",\"lora_name\":");
    bw.append_json_escaped(name);
    bw.append_slice("}");
    send_json_response(fd, 200, bw.slice());
}

constexpr std::string_view kBusyResponse =
    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 1\r\n"
    "Content-Length: 72\r\nConnection: close\r\n\r\n"
    "{\"error\":{\"message\":\"server busy\",\"type\":\"server_error\",\"code\":\"busy\"}}\n";

void handle_connection(
    int fd, Engine& engine, const Tokenizer& tokenizer,
    const ServerConfig& config, ServerBuffers& buffers, TokBufferPool& tok_pool,
    ConnSlot& slot, std::atomic<uint64_t>& prng_state, bool is_semif_port) {
    WorkPermit permit;
    const HttpReadResult rr = read_http_request(
        fd, slot.request_buf, kRequestBufferBytes, config.header_timeout_ms, config.api_key, permit);
    if (rr.status == HttpReadStatus::Closed) return;
    if (rr.status != HttpReadStatus::Ok) {
        switch (rr.status) {
            case HttpReadStatus::Unauthorized:
                send_error_json(fd, 401, "Invalid API key", "authentication_error", slot.small_buf, kSmallBufBytes);
                break;
            case HttpReadStatus::PayloadTooLarge:
                send_error_json(fd, 413, "Request body exceeds 32 MiB static HTTP buffer", "invalid_request_error", slot.small_buf, kSmallBufBytes);
                break;
            case HttpReadStatus::HeaderFieldsTooLarge:
                send_error_json(fd, 431, rr.err_msg, "invalid_request_error", slot.small_buf, kSmallBufBytes);
                break;
            case HttpReadStatus::NotImplemented:
                send_error_json(fd, 501, rr.err_msg, "invalid_request_error", slot.small_buf, kSmallBufBytes);
                break;
            case HttpReadStatus::Busy:
                (void)send_all(fd, kBusyResponse);
                break;
            default:
                send_error_json(fd, 400, rr.err_msg, "invalid_request_error", slot.small_buf, kSmallBufBytes);
                break;
        }
        drain_before_close(fd);
        return;
    }
    const ParsedHttp& req = rr.req;

    if (req.method == "OPTIONS") {
        (void)send_all(fd,
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Headers: Authorization, Content-Type\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Content-Length: 0\r\nConnection: close\r\n\r\n");
        return;
    }

    if (is_semif_port) {
        if (req.method == "GET" && req.path == "/health") {
            ByteWriter bw(slot.small_buf, kSmallBufBytes);
            bw.append_slice("{\"native_model\":\"Inkling-2-Mini\",\"weights_id\":");
            bw.append_json_escaped(config.weights_id);
            bw.append_fmt(",\"backend\":\"squidDGX\",\"port\":%u,"
                          "\"prompt_version\":\"direct-options-v1\",\"model\":{\"native_model\":\"Inkling-2-Mini\",\"weights_id\":",
                          config.semif_port);
            bw.append_json_escaped(config.weights_id);
            bw.append_slice(",\"backend\":\"squidDGX\"}}");
            send_json_response(fd, 200, bw.slice());
            return;
        }
        if (!request_authorized(req, config)) {
            send_error_json(fd, 401, "Invalid API key", "authentication_error", slot.small_buf, kSmallBufBytes);
            return;
        }
        if (req.method == "POST" && req.path == "/score") {
            handle_semif_score(fd, req.body, engine, tokenizer, config, buffers, tok_pool, slot);
            return;
        }
        ByteWriter bw(slot.small_buf, kSmallBufBytes);
        bw.append_slice("{\"error\":\"not found\"}");
        send_json_response(fd, 404, bw.slice());
        return;
    }

    if (req.method == "GET" && req.path == "/health") {
        ByteWriter bw(slot.small_buf, kSmallBufBytes);
        bw.append_slice("{\"status\":\"ok\",\"model\":");
        bw.append_json_escaped(config.model_name);
        bw.append_fmt(",\"max_context\":%u,\"max_output_tokens\":%u,\"mtp\":%u,\"max_batch\":%u,\"engine\":\"squidDGX\",\"busy\":%s,\"active\":%d,\"queued\":%d",
                      config.context_tokens_max, config.max_output_tokens, config.default_mtp, config.max_batch_slots,
                      g_engine_busy.load(std::memory_order_relaxed) ? "true" : "false",
                      g_engine_active.load(std::memory_order_relaxed),
                      g_engine_waiting.load(std::memory_order_relaxed) + g_sched_waiting.load(std::memory_order_relaxed));
        bw.append_fmt(",\"max_loras\":%d,\"max_lora_rank\":%d,\"loras\":", engine.lora_max, engine.lora_rank);
        // /health needs no key; adapter names are only shown to callers that could use them.
        if (request_authorized(req, config)) append_lora_list(bw, engine);
        else bw.append_slice("[]");
        if (engine.kv_pager.is_active()) {
            const KvPagerStats ps = engine.kv_pager.get_stats();
            const unsigned long long vram_used = (ps.vram_pages > ps.vram_free) ? static_cast<unsigned long long>(ps.vram_pages - ps.vram_free) : 0ULL;
            const unsigned long long ram_used = (ps.ram_pages > ps.ram_free) ? static_cast<unsigned long long>(ps.ram_pages - ps.ram_free) : 0ULL;
            const unsigned long long nvme_used = (ps.nvme_pages > ps.nvme_free) ? static_cast<unsigned long long>(ps.nvme_pages - ps.nvme_free) : 0ULL;
            bw.append_fmt(",\"kv_pager\":{\"vram_pages\":%llu,\"vram_used\":%llu,\"ram_pages\":%llu,\"ram_used\":%llu,\"ram_mb_alloc\":%.1f,\"nvme_pages\":%llu,\"nvme_used\":%llu,\"evict_v2r\":%llu,\"evict_r2n\":%llu,\"promo_r2v\":%llu,\"promo_n2r\":%llu,\"clean_drops\":%llu}",
                          static_cast<unsigned long long>(ps.vram_pages),
                          vram_used,
                          static_cast<unsigned long long>(ps.ram_pages),
                          ram_used,
                          static_cast<double>(ps.ram_bytes_allocated) / 1048576.0,
                          static_cast<unsigned long long>(ps.nvme_pages),
                          nvme_used,
                          static_cast<unsigned long long>(ps.evict_v2r),
                          static_cast<unsigned long long>(ps.evict_r2n),
                          static_cast<unsigned long long>(ps.promo_r2v),
                          static_cast<unsigned long long>(ps.promo_n2r),
                          static_cast<unsigned long long>(ps.clean_drops));
        }
        bw.append_slice("}");
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (!request_authorized(req, config)) {
        send_error_json(fd, 401, "Invalid API key", "authentication_error", slot.small_buf, kSmallBufBytes);
        return;
    }

    if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
        ByteWriter bw(slot.small_buf, kSmallBufBytes);
        bw.append_slice("{\"object\":\"list\",\"data\":[{\"id\":");
        bw.append_json_escaped(config.model_name);
        bw.append_fmt(",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"squidDGX\",\"max_model_len\":%u,\"max_output_tokens\":%u}",
                      static_cast<long long>(epoch_seconds()), config.context_tokens_max, config.max_output_tokens);
        {
            std::lock_guard<std::mutex> lk(lora_slots_mutex());
            for (int a = 0; a < engine.lora_max; ++a) {
                const LoraAdapterSlot& sl = engine.lora_slots[a];
                if (!sl.loaded) continue;
                bw.append_slice(",{\"id\":");
                bw.append_json_escaped(sl.name);
                bw.append_fmt(",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"squidDGX\",\"root\":",
                              static_cast<long long>(epoch_seconds()));
                bw.append_json_escaped(sl.path);
                bw.append_slice(",\"parent\":");
                bw.append_json_escaped(config.model_name);
                bw.append_fmt(",\"max_model_len\":%u,\"max_output_tokens\":%u,\"lora_rank\":%d}",
                              config.context_tokens_max, config.max_output_tokens, sl.rank);
            }
        }
        bw.append_slice("]}");
        send_json_response(fd, 200, bw.slice());
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/load_lora_adapter" || req.path == "/load_lora_adapter")) {
        handle_lora_load(fd, req.body, engine, config, slot.small_buf);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/unload_lora_adapter" || req.path == "/unload_lora_adapter")) {
        handle_lora_unload(fd, req.body, engine, config, slot.small_buf);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/chat/completions" || req.path == "/chat/completions")) {
        handle_chat_completions(fd, req.body, engine, tokenizer, config, buffers, tok_pool, slot, prng_state);
        return;
    }

    if (req.method == "POST" && (req.path == "/v1/completions" || req.path == "/completions")) {
        handle_text_completions(fd, req.body, engine, tokenizer, config, tok_pool, slot, prng_state);
        return;
    }

    if (req.method == "POST" && (req.path == "/tokenize" || req.path == "/v1/tokenize")) {
        handle_tokenize(fd, req.body, tokenizer, config, tok_pool, slot.response_buf, kConnResponseBytes);
        return;
    }

    if (req.method == "POST" && (req.path == "/detokenize" || req.path == "/v1/detokenize")) {
        handle_detokenize(fd, req.body, tokenizer, slot.response_buf, kConnResponseBytes);
        return;
    }

    if (req.method == "POST" && req.path == "/score") {
        handle_semif_score(fd, req.body, engine, tokenizer, config, buffers, tok_pool, slot);
        return;
    }

    send_error_json(fd, 404, "Unknown endpoint", "invalid_request_error", slot.small_buf, kSmallBufBytes);
}

} // namespace

namespace {

bool file_fingerprint_hex(const char* path_z, char out_hex[65]) {
    const int fd = ::open(path_z, O_RDONLY);
    if (fd < 0) return false;
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) { ::close(fd); return false; }
    const size_t bytes = static_cast<size_t>(st.st_size);
    void* map = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) return false;
    ::madvise(map, bytes, MADV_SEQUENTIAL);
    const char* base = static_cast<const char*>(map);

    constexpr size_t kChunk = 64ull << 20;
    const size_t n_chunks = (bytes + kChunk - 1) / kChunk;
    std::vector<char> digests(n_chunks * 64);
    std::atomic<size_t> next{0};
    const unsigned n_threads = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), 16u));
    std::vector<std::thread> workers;
    workers.reserve(n_threads);
    for (unsigned t = 0; t < n_threads; ++t) {
        workers.emplace_back([&] {
            char hex[65];
            for (size_t i = next.fetch_add(1); i < n_chunks; i = next.fetch_add(1)) {
                const size_t off = i * kChunk;
                sha256_hex(std::string_view(base + off, std::min(kChunk, bytes - off)), hex);
                std::memcpy(digests.data() + i * 64, hex, 64);
            }
        });
    }
    for (auto& w : workers) w.join();
    ::munmap(map, bytes);
    sha256_hex(std::string_view(digests.data(), digests.size()), out_hex);
    return true;
}

} // namespace

bool compute_weights_id(std::string_view model_directory, std::string_view ablation_path,
                        std::string_view mode, char* out, size_t out_cap) {
    char path_buf[4096];
    char main_hex[65];
    if (!file_fingerprint_hex(format_path_z(path_buf, sizeof(path_buf), model_directory, "/model-00001-of-00001.safetensors"), main_hex))
        return false;
    int n = std::snprintf(out, out_cap, "Inkling-2-Mini.sha256x64m-%.16s.%.*s", main_hex,
                          static_cast<int>(mode.size()), mode.data());
    if (n < 0 || static_cast<size_t>(n) >= out_cap) return false;
    if (!ablation_path.empty()) {
        char abl_hex[65];
        if (!file_fingerprint_hex(format_path_z(path_buf, sizeof(path_buf), ablation_path, ""), abl_hex)) return false;
        const int m = std::snprintf(out + n, out_cap - static_cast<size_t>(n), ".abl-sha256x64m-%.16s", abl_hex);
        if (m < 0 || static_cast<size_t>(n + m) >= out_cap) return false;
    }
    return true;
}

void (*g_schema_compile_hook)() = nullptr;

size_t valid_utf8_prefix_len(std::string_view s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    const size_t check = std::min<size_t>(n, 3);
    for (size_t back = 1; back <= check; ++back) {
        const uint8_t c = static_cast<uint8_t>(s[n - back]);
        if ((c & 0x80) == 0) return n;
        if ((c & 0xC0) == 0xC0) {
            const size_t expected = ((c & 0xE0) == 0xC0) ? 2
                                  : ((c & 0xF0) == 0xE0) ? 3
                                  : ((c & 0xF8) == 0xF0) ? 4 : 1;
            return (back < expected) ? (n - back) : n;
        }
    }
    return n;
}

int run_openai_server(Engine& engine, const Tokenizer& tokenizer, const ServerConfig& config) {
    SQUID_ASSERT(config.port > 0);
    SQUID_ASSERT(config.context_tokens_max >= 64);

    std::signal(SIGPIPE, SIG_IGN);

    auto bind_listener = [&](uint16_t bind_port) -> int {
        int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (sfd < 0) return -1;
        int reuse = 1;
        (void)::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(bind_port);
        addr.sin_addr.s_addr = INADDR_ANY;
        if (config.host != "0.0.0.0") {
            char host_z[128];
            SQUID_ASSERT(config.host.size() < sizeof(host_z));
            std::memcpy(host_z, config.host.data(), config.host.size());
            host_z[config.host.size()] = '\0';
            if (::inet_pton(AF_INET, host_z, &addr.sin_addr) != 1) {
                fprintf(stderr, "[server] Invalid bind host '%.*s'\n", static_cast<int>(config.host.size()), config.host.data());
                ::close(sfd);
                return -1;
            }
        }
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) < 0) {
            fprintf(stderr, "[server] Failed to bind %.*s:%u\n", static_cast<int>(config.host.size()), config.host.data(), bind_port);
            ::close(sfd);
            return -1;
        }
        if (::listen(sfd, 128) < 0) {
            fprintf(stderr, "[server] Failed to listen on port %u\n", bind_port);
            ::close(sfd);
            return -1;
        }
        return sfd;
    };

    int listen_fd = bind_listener(config.port);
    if (listen_fd < 0) return 1;

    int semif_fd = -1;
    if (config.semif_port > 0 && config.semif_port != config.port) {
        semif_fd = bind_listener(config.semif_port);
        if (semif_fd < 0) {
            ::close(listen_fd);
            return 1;
        }
    }

    int stop_efd = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (stop_efd < 0) {
        if (semif_fd >= 0) ::close(semif_fd);
        ::close(listen_fd);
        return 1;
    }

    g_stop_requested.store(false, std::memory_order_release);
    g_stop_efd.store(stop_efd, std::memory_order_release);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    engine.enable_prefix_cache(config.prefix_sessions, config.session_dir, config.weights_id);

    ServerBuffers buffers{};
    buffers.init();
    TokBufferPool tok_pool{};
    tok_pool.init();
    g_engine_ptr = &engine;
    g_scheduler.start(engine, config);

    uint64_t init_prng = clock_monotonic_ns() ^ 0x9e3779b97f4a7c15ULL;
    if (init_prng == 0) init_prng = 0x9e3779b97f4a7c15ULL;
    std::atomic<uint64_t> prng_state{init_prng};

    printf("[server] squidDGX C++20 OpenAI API listening on http://%.*s:%u/v1 (model=%.*s, ctx=%u, max_out=%u, mtp=%u, max_batch=%u, ramp=%u,%u,%u,%u,%u,%u,%u,%u, chunk=%u, ds_commit=%s)\n",
           static_cast<int>(config.host.size()), config.host.data(), config.port,
           static_cast<int>(config.model_name.size()), config.model_name.data(),
           config.context_tokens_max, config.max_output_tokens, config.default_mtp,
           config.max_batch_slots,
           config.mtp_ramp.drafts_by_c[1], config.mtp_ramp.drafts_by_c[2],
           config.mtp_ramp.drafts_by_c[3], config.mtp_ramp.drafts_by_c[4],
           config.mtp_ramp.drafts_by_c[5], config.mtp_ramp.drafts_by_c[6],
           config.mtp_ramp.drafts_by_c[7], config.mtp_ramp.drafts_by_c[8],
           config.mtp_ramp.prefill_chunk_tokens,
           config.mtp_ramp.commit_dspark_in_batch ? "on" : "off");
    if (semif_fd >= 0) {
        printf("[server] SemIf decision endpoint listening natively on http://%.*s:%u/score (max_prompt_tokens=%u, no sidecar)\n",
               static_cast<int>(config.host.size()), config.host.data(), config.semif_port, config.semif_max_tokens);
    }
    std::fflush(stdout);

    ConnSlot slots[kConnSlots];
    std::mutex slots_mu;
    std::atomic<int> active_conns{0};
    for (auto& sl : slots) sl.init();

    timeval sock_timeout{};
    sock_timeout.tv_sec = 30;
    sock_timeout.tv_usec = 0;

    while (!g_stop_requested.load(std::memory_order_acquire)) {
        pollfd pfds[3]{};
        nfds_t nfds = 0;
        pfds[nfds++] = {stop_efd, POLLIN, 0};
        pfds[nfds++] = {listen_fd, POLLIN, 0};
        if (semif_fd >= 0) pfds[nfds++] = {semif_fd, POLLIN, 0};

        const int poll_timeout_ms = g_scheduler.enabled ? -1 : 5000;
        int ready = ::poll(pfds, nfds, poll_timeout_ms);
        if (ready < 0) {
            if (g_stop_requested.load(std::memory_order_acquire)) break;
            if (errno == EINTR) continue;
            continue;
        }
        if (ready == 0) {
            if (!g_scheduler.enabled && active_conns.load(std::memory_order_acquire) == 0) {
                std::unique_lock<std::mutex> lk(g_engine_mutex, std::try_to_lock);
                if (lk.owns_lock()) {
                    engine.spill_stale_parked_sessions();
                }
            }
            continue;
        }
        if ((pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) ||
            g_stop_requested.load(std::memory_order_acquire)) {
            break;
        }
        for (nfds_t i = 1; i < nfds; ++i) {
            if (!(pfds[i].revents & POLLIN)) continue;
            int client_fd = ::accept(pfds[i].fd, nullptr, nullptr);
            if (client_fd < 0) continue;
            int nodelay = 1;
            (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            (void)::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &sock_timeout, sizeof(sock_timeout));
            (void)::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &sock_timeout, sizeof(sock_timeout));

            ConnSlot* slot = nullptr;
            {
                std::lock_guard<std::mutex> g(slots_mu);
                for (auto& sl : slots) {
                    if (!sl.in_use) {
                        sl.in_use = true;
                        sl.client_fd = client_fd;
                        slot = &sl;
                        break;
                    }
                }
            }
            if (!slot) {
                (void)send_all(client_fd, kBusyResponse);
                ::close(client_fd);
                continue;
            }
            const bool on_semif = (pfds[i].fd == semif_fd);
            active_conns.fetch_add(1, std::memory_order_acq_rel);
            std::thread([&, client_fd, slot, on_semif] {
                handle_connection(client_fd, engine, tokenizer, config, buffers, tok_pool, *slot, prng_state, on_semif);
                {
                    std::lock_guard<std::mutex> g(slots_mu);
                    const int cfd = slot->client_fd;
                    slot->client_fd = -1;
                    if (cfd >= 0) ::close(cfd);
                    slot->in_use = false;
                }
                active_conns.fetch_sub(1, std::memory_order_acq_rel);
            }).detach();
        }
    }

    // Wake any blocked client I/O and wait cleanly for all active connection threads to finish
    // before stopping the scheduler or freeing stack-local buffers (no shutdown UAF).
    {
        std::lock_guard<std::mutex> g(slots_mu);
        for (auto& sl : slots) {
            if (sl.client_fd >= 0) (void)::shutdown(sl.client_fd, SHUT_RDWR);
        }
    }
    while (active_conns.load(std::memory_order_acquire) > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    g_scheduler.stop();
    buffers.deinit();
    tok_pool.deinit();
    for (auto& sl : slots) sl.deinit();
    std::signal(SIGINT, SIG_DFL);
    std::signal(SIGTERM, SIG_DFL);
    const int efd = g_stop_efd.exchange(-1, std::memory_order_acq_rel);
    if (efd >= 0) ::close(efd);
    if (listen_fd >= 0) ::close(listen_fd);
    if (semif_fd >= 0) ::close(semif_fd);
    printf("[server] Shutdown complete.\n");
    std::fflush(stdout);
    return 0;
}

} // namespace squid
