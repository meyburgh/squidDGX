// CPU-only tests of the HTTP server (src/server.cpp) against the scripted engine in server_stub/.
// Needs no model files. `test_server [filter]` runs the tests whose name contains `filter`.

#include "server.hpp"
#include "server_stub/engine_stub.hpp"

#include <arpa/inet.h>
#include <csignal>
#include <functional>
#include <netinet/in.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

using namespace squid;

namespace {

int g_failures = 0;
int g_port = 0;

#define CHECK(cond)                                                        \
    do {                                                                   \
        if (!(cond)) {                                                     \
            std::printf("  FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                  \
        }                                                                  \
    } while (0)

double now_s() { return static_cast<double>(clock_monotonic_ns()) / 1e9; }
void sleep_ms(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }
bool has(const std::string& s, const std::string& needle) { return s.find(needle) != std::string::npos; }

// --- tokenizer: one token per byte (ids 0-255), 64 words of 64 letters, and the special tokens ---
constexpr int32_t kWordBase = 1000;
constexpr int32_t kMessageModel = 200001, kText = 200004, kThinking = 200008, kEndMessage = 200010, kToolJson = 200012;
constexpr int kMissingByte = 'Z';  // no token produces it, so {"const":"Z"} cannot be generated

std::string utf8(uint32_t cp) {
    if (cp < 0x80) return std::string(1, static_cast<char>(cp));
    return {static_cast<char>(0xC0 | (cp >> 6)), static_cast<char>(0x80 | (cp & 63))};
}

bool load_tokenizer() {
    char dir[] = "/tmp/squid_server_test_XXXXXX";
    if (!::mkdtemp(dir)) return false;
    const std::string path = std::string(dir) + "/tokenizer.json";
    const std::pair<int32_t, const char*> specials[] = {
        {200000, "<|message_user|>"}, {kMessageModel, "<|message_model|>"}, {200002, "<|message_system|>"},
        {200003, "<|message_tool|>"}, {kText, "<|content_text|>"}, {EOS_TOKEN, "<|content_model_end_sampling|>"},
        {kThinking, "<|content_thinking|>"}, {kEndMessage, "<|end_message|>"}, {kToolJson, "<|content_invoke_tool_json|>"},
        {200013, "<|content_xml|>"}, {200014, "<|content_image|>"}};
    std::string j = "{\"added_tokens\":[";
    for (const auto& [id, name] : specials) {
        if (j.back() == '}') j += ',';
        j += "{\"id\":" + std::to_string(id) + ",\"content\":\"" + name + "\",\"special\":true}";
    }
    j += "],\"model\":{\"vocab\":{";
    uint32_t remapped = 256;  // GPT-2 byte-level alphabet
    for (uint32_t b = 0; b < 256; ++b) {
        const bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        std::string key = utf8(printable ? b : remapped++);
        if (b == '"' || b == '\\') key = "\\" + key;
        if (b != kMissingByte) j += "\"" + key + "\":" + std::to_string(b) + ",";
    }
    for (int w = 0; w < 64; ++w) {
        std::string word(64, 'a');
        word[0] = static_cast<char>('a' + w % 26);
        word[1] = static_cast<char>('a' + w / 26);
        j += "\"" + word + "\":" + std::to_string(kWordBase + w) + (w < 63 ? "," : "");
    }
    j += "},\"merges\":[]}}";
    FILE* f = std::fopen(path.c_str(), "w");
    if (!f) return false;
    std::fwrite(j.data(), 1, j.size(), f);
    std::fclose(f);
    const bool ok = stub::tokenizer.load(dir);
    ::unlink(path.c_str());
    ::rmdir(dir);
    return ok;
}

// --- scripts ---
using Ids = std::vector<int32_t>;
Ids operator+(Ids a, const Ids& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
Ids bytes(const std::string& s) {
    Ids v;
    for (const char c : s) v.push_back(static_cast<uint8_t>(c));
    return v;
}
Ids words(int n) {  // 64 bytes each, in an order without repetition loops
    Ids v;
    uint32_t x = 12345;
    for (int i = 0; i < n; ++i) { x = x * 1103515245u + 12345u; v.push_back(kWordBase + static_cast<int32_t>((x >> 16) % 64)); }
    return v;
}
Ids text(const Ids& body) { return Ids{kText} + body + Ids{kEndMessage}; }
Ids tool(const std::string& name, const Ids& json) { return Ids{kMessageModel} + bytes(name) + Ids{kToolJson} + json + Ids{kEndMessage}; }
Ids call(const std::string& name, const Ids& value) {
    return tool(name, bytes("{\"name\":\"" + name + "\",\"args\":{\"x\":\"") + value + bytes("\"}}"));
}

void make_scripts() {
    auto& s = stub::scripts;
    s["hello"] = text(bytes("Hello there"));
    s["long"] = text(words(20000));
    s["bigtool"] = call("alpha", words(3200));  // 204,800 bytes of arguments
    s["cuttool"] = call("alpha", bytes("1")) + call("alpha", words(500));
    for (int i = 0; i < 20; ++i) s["manytools"] = s["manytools"] + call("alpha", bytes(std::to_string(i)));
    s["badtool"] = tool("alpha", bytes("{\"name\":\"alpha\",\"args\":{\"x\":"));
    s["badutf"] = text(bytes("ab") + Ids{0xE2} + bytes("cd"));
    s["think"] = Ids{kThinking} + words(3000) + Ids{kEndMessage} + text(bytes("done"));
    s["wrongtool"] = call("alpha", bytes("7"));
    s["stops"] = text(bytes("one two STOP three"));
}

// --- HTTP client ---
struct Reply { int status = 0; std::string body; };

int dial() {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(g_port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) != 0) { ::close(fd); return -1; }
    timeval tv{30, 0};
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    (void)::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    return fd;
}

bool send_text(int fd, const std::string& s) {
    size_t off = 0;
    while (off < s.size()) {
        const ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
        if (n <= 0) return false;
        off += static_cast<size_t>(n);
    }
    return true;
}

Reply receive(int fd) {
    std::string raw;
    char buf[65536];
    ssize_t n;
    while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) raw.append(buf, static_cast<size_t>(n));
    ::close(fd);
    Reply r;
    if (raw.size() > 12) r.status = std::atoi(raw.c_str() + 9);
    const size_t h = raw.find("\r\n\r\n");
    if (h != std::string::npos) r.body = raw.substr(h + 4);
    return r;
}

int start(const std::string& path, const std::string& body) {
    const int fd = dial();
    if (fd >= 0) {
        (void)send_text(fd, "POST " + path + " HTTP/1.1\r\nContent-Length: " + std::to_string(body.size()) + "\r\n\r\n" + body);
    }
    return fd;
}
Reply post(const std::string& path, const std::string& body) { return receive(start(path, body)); }
Reply get(const std::string& path) {
    const int fd = dial();
    if (fd < 0) return {};
    (void)send_text(fd, "GET " + path + " HTTP/1.1\r\n\r\n");
    return receive(fd);
}

std::string user(const std::string& content) { return "[{\"role\":\"user\",\"content\":\"" + content + "\"}]"; }
std::string body(const std::string& script, const std::string& extra = "") {
    return "{\"messages\":" + user("SCRIPT:" + script + " ") + (extra.empty() ? "" : "," + extra) + "}";
}
const std::string kTools =
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"alpha\",\"parameters\":{\"type\":\"object\"}}}]";
const std::string kChat = "/v1/chat/completions";
std::string last_prompt() { return std::string(stub::shared->prompt, stub::shared->prompt_len); }

size_t count(const std::string& s, const std::string& needle) {
    size_t n = 0;
    for (size_t p = s.find(needle); p != std::string::npos; p = s.find(needle, p + needle.size())) ++n;
    return n;
}

bool valid_utf8(const std::string& s) {
    for (size_t i = 0; i < s.size();) {
        const uint8_t c = static_cast<uint8_t>(s[i]);
        const size_t n = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (n == 0 || i + n > s.size()) return false;
        for (size_t k = 1; k < n; ++k) if ((static_cast<uint8_t>(s[i + k]) & 0xC0) != 0x80) return false;
        i += n;
    }
    return true;
}

// --- server process ---
int free_port() {  // below the ephemeral range, so no client socket takes it meanwhile
    static int next = 20000 + static_cast<int>(::getpid() % 400) * 30;  // apart from parallel runs
    for (;;) {
        next = next < 32000 ? next + 1 : 20000;
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<uint16_t>(next));
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        const bool ok = ::bind(fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0;
        ::close(fd);
        if (ok) return next;
    }
}

struct Server {
    pid_t pid = -1;
    explicit Server(const std::function<void(ServerConfig&)>& tweak = {}) {
        stub::shared->token_us = 20;  // the batched path's output ring needs a finite token rate
        stub::shared->prefill_ms = 0;
        stub::shared->image_ms = 0;
        stub::shared->tokens = 0;
        stub::shared->exclusive_calls = 0;
        stub::shared->images_made = 0;
        stub::shared->images_freed = 0;
        g_port = free_port();
        std::fflush(stdout);
        pid = ::fork();
        if (pid == 0) {
            (void)::prctl(PR_SET_PDEATHSIG, SIGKILL);
            if (!std::getenv("VERBOSE")) (void)!std::freopen("/dev/null", "w", stdout);
            auto* engine = new Engine{};
            auto* model = new LoadedModel{};
            model->mw.vision.loaded = true;
            engine->model = model;
            engine->context_tokens_max = 1048576;
            engine->max_batch_slots = 8;
            engine->max_dspark_slots = 0;
            engine->kv_pool.init(1048576);
            ServerConfig cfg;
            cfg.host = "127.0.0.1";
            cfg.port = static_cast<uint16_t>(g_port);
            cfg.semif_port = 0;
            cfg.context_tokens_max = 1048576;
            if (tweak) tweak(cfg);
            ::_exit(run_openai_server(*engine, stub::tokenizer, cfg));
        }
        for (int i = 0; i < 500 && get("/health").status != 200; ++i) sleep_ms(10);
    }
    double stop() {  // seconds until exit
        if (pid < 0) return 0.0;
        const double t0 = now_s();
        ::kill(pid, SIGTERM);
        int st = 0;
        while (::waitpid(pid, &st, WNOHANG) == 0) {
            if (now_s() - t0 > 20.0) { ::kill(pid, SIGKILL); ::waitpid(pid, &st, 0); break; }
            sleep_ms(5);
        }
        CHECK(WIFEXITED(st) && WEXITSTATUS(st) == 0);
        pid = -1;
        return now_s() - t0;
    }
    ~Server() { (void)stop(); }
};

// --- tests ---
void test_tool_calls() {
    for (const bool constrain : {true, false}) {  // exclusive and batched path
        Server srv([&](ServerConfig& c) { c.constrain_tool_calls = constrain; });
        for (const char* stream : {"\"stream\":false", "\"stream\":true"}) {
            const std::string extra = kTools + "," + stream;
            const Reply big = post(kChat, body("bigtool", extra));
            CHECK(has(big.body, "\"finish_reason\":\"tool_calls\""));
            CHECK(big.body.size() > 204800 && has(big.body, "\\\"}"));
            const Reply many = post(kChat, body("manytools", extra));
            CHECK(count(many.body, "\"id\":\"call_") == 20);
            const Reply cut = post(kChat, body("cuttool", extra + ",\"max_tokens\":300"));
            CHECK(has(cut.body, "\"finish_reason\":\"length\""));
            CHECK(count(cut.body, "\"id\":\"call_") == 1);
        }
    }
    Server srv([](ServerConfig& c) { c.constrain_tool_calls = false; });
    const Reply bad = post(kChat, body("badtool", kTools));
    CHECK(has(bad.body, "\"finish_reason\":\"stop\"") && has(bad.body, "\\\"args\\\":"));
}

void test_disconnect() {
    Server srv;
    stub::shared->token_us = 2000;  // "long" takes 40 s
    const std::vector<std::pair<std::string, std::string>> slow = {
        {kChat, body("long", kTools)},
        {kChat, body("long", kTools + ",\"stream\":true")},
        {"/v1/completions", "{\"prompt\":\"SCRIPT:long \"}"}};
    for (const auto& [path, b] : slow) {
        const int calls = stub::shared->exclusive_calls;
        const int fd = start(path, b);
        while (stub::shared->exclusive_calls == calls) sleep_ms(2);
        const int queued = start(path, b);
        sleep_ms(100);
        ::close(queued);
        ::close(fd);
        const double t0 = now_s();
        CHECK(post(kChat, body("hello", kTools)).status == 200);
        CHECK(now_s() - t0 < 2.0);
        CHECK(stub::shared->exclusive_calls == calls + 2);  // the queued one never reached the engine
    }
    const std::string row = "{\"id\":\"r\",\"question\":\"q\",\"state\":\"s\",\"options\":[{\"id\":\"a\",\"description\":\"a\"},{\"id\":\"b\",\"description\":\"b\"}]}";
    CHECK(post("/score", row).status == 200);
    std::string rows = "[" + row;
    for (int i = 0; i < 99; ++i) rows += "," + row;
    stub::shared->prefill_ms = 50;
    const int calls = stub::shared->exclusive_calls;
    const int fd = start("/score", rows + "]");
    while (stub::shared->exclusive_calls == calls) sleep_ms(2);
    ::close(fd);
    sleep_ms(300);
    const int seen = stub::shared->exclusive_calls;
    CHECK(seen < calls + 10);
    sleep_ms(200);
    CHECK(stub::shared->exclusive_calls == seen);
}

void test_shutdown() {
    Server srv;
    stub::shared->prefill_ms = 700;
    std::vector<int> fds;
    for (int i = 0; i < 6; ++i) fds.push_back(start(kChat, body("hello", kTools)));
    sleep_ms(200);
    CHECK(srv.stop() < 1.5);
    for (const int fd : fds) ::close(fd);
}

void test_message_content() {
    Server srv;
    const std::string fffd = "\xEF\xBF\xBD";
    CHECK(post(kChat, "{\"messages\":" + user("cut \\ud83d end") + "}").status == 200);
    CHECK(has(last_prompt(), "cut " + fffd + " end"));
    CHECK(post(kChat, "{\"messages\":" + user("\\udc00\\ud83d\\ude00 \\\\ud83d") + "}").status == 200);
    CHECK(has(last_prompt(), fffd + "\xF0\x9F\x98\x80 \\ud83d"));
    CHECK(post("/v1/completions", "{\"prompt\":\"cut \\ud83d end\",\"max_tokens\":1}").status == 200);
    CHECK(has(last_prompt(), "cut " + fffd + " end"));
    CHECK(post(kChat, "{\"messages\":" + user("bad \\q escape") + "}").status == 400);
    CHECK(post(kChat, "{\"messages\":[{\"role\":\"user\",\"content\":5}]}").status == 400);
    CHECK(post(kChat, "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"bad \\q\"}]}]}").status == 400);
    CHECK(post(kChat, "{\"messages\":[{\"role\":\"assistant\",\"content\":null},{\"role\":\"user\",\"content\":\"x\"}]}").status == 200);

    std::string msgs = "[", parts = "[{\"role\":\"user\",\"content\":[", tools = "\"tools\":[";
    for (int i = 0; i < 1100; ++i) msgs += (i ? ",{\"role\":\"user\",\"content\":\"msg" : "{\"role\":\"user\",\"content\":\"msg") + std::to_string(i) + ".\"}";
    for (int i = 0; i < 70; ++i) parts += (i ? ",{\"type\":\"text\",\"text\":\"part" : "{\"type\":\"text\",\"text\":\"part") + std::to_string(i) + ".\"}";
    for (int i = 0; i < 300; ++i) tools += (i ? ",{\"type\":\"function\",\"function\":{\"name\":\"tool" : "{\"type\":\"function\",\"function\":{\"name\":\"tool") + std::to_string(i) + "\"}}";
    CHECK(post(kChat, "{\"messages\":" + msgs + "]}").status == 200);
    CHECK(has(last_prompt(), "msg1099."));
    CHECK(post(kChat, "{\"messages\":" + parts + "]}]}").status == 200);
    CHECK(has(last_prompt(), "part69."));
    CHECK(post(kChat, body("hello", tools + "]")).status == 200);
    CHECK(has(last_prompt(), "tool299"));

    // More than 64 unknown fields before the one that matters.
    std::string many = "{";
    for (int i = 0; i < 80; ++i) many += "\"x" + std::to_string(i) + "\":0,";
    CHECK(post(kChat, many + body("hello").substr(1)).status == 200);

    // A reused id names the latest call.
    auto turn = [](const std::string& fn, const std::string& result) {
        return "{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{\"id\":\"call_0\",\"type\":\"function\",\"function\":{\"name\":\"" +
               fn + "\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_0\",\"content\":\"" + result + "\"}";
    };
    CHECK(post(kChat, "{\"messages\":[" + turn("alpha", "first") + "," + turn("beta", "second") + "]}").status == 200);
    const std::string p = last_prompt();
    CHECK(has(p, "<|message_tool|>alpha") && has(p, "<|message_tool|>beta"));
}

void test_utf8_output() {
    Server srv;
    for (const std::string& extra : {std::string("\"stream\":false"), std::string("\"stream\":true"), kTools}) {
        const Reply r = post(kChat, body("badutf", extra));
        CHECK(r.status == 200 && valid_utf8(r.body));
        CHECK(has(r.body, "\xEF\xBF\xBD"));
    }
    const Reply lp = post("/v1/completions", "{\"prompt\":\"x\",\"max_tokens\":1,\"logprobs\":3,\"temperature\":0}");
    CHECK(lp.status == 200 && valid_utf8(lp.body) && has(lp.body, "\"bytes:\\\\xe2\""));

    std::string toks = "{\"tokens\":[65";
    for (int i = 0; i < 200000; ++i) toks += "," + std::to_string(kWordBase + i % 64);
    const Reply dt = post("/detokenize", toks + "]}");
    CHECK(dt.status == 200 && dt.body.size() > 2 * 200000 * 64);
    CHECK(valid_utf8(post("/detokenize", "{\"tokens\":[226,65]}").body));
}

void test_unsupported_params() {
    Server srv;
    CHECK(post(kChat, body("hello", "\"n\":2")).status == 400);
    CHECK(post(kChat, body("hello", "\"logprobs\":true")).status == 400);
    CHECK(post(kChat, body("hello", "\"n\":1,\"logprobs\":false,\"top_logprobs\":0")).status == 200);
    CHECK(post(kChat, body("hello", "\"n\":null,\"logprobs\":null")).status == 200);
    const std::string c = "{\"prompt\":\"SCRIPT:hello \",";
    CHECK(post("/v1/completions", c + "\"n\":2}").status == 400);
    CHECK(post("/v1/completions", c + "\"max_tokens\":4,\"logprobs\":3}").status == 400);
    CHECK(post("/v1/completions", c + "\"max_tokens\":4,\"logit_bias\":{\"65\":5}}").status == 400);
    CHECK(post("/v1/completions", c + "\"max_tokens\":4,\"logprobs\":0,\"logit_bias\":{}}").status == 200);
    CHECK(post("/v1/completions", c + "\"max_tokens\":1,\"logit_bias\":{\"65\":5}}").status == 200);

    std::string stops = "\"stop\":[";
    for (int i = 0; i < 9; ++i) stops += "\"none" + std::to_string(i) + "\",";
    const Reply r = post(kChat, body("stops", "\"enable_thinking\":false," + stops + "\"STOP\"]"));
    CHECK(has(r.body, "one two ") && !has(r.body, "three"));
    const std::string long_stop = "\"enable_thinking\":false,\"stop\":\"" + std::string(100, 'q') + "\"";
    CHECK(has(post(kChat, body("stops", long_stop)).body, "three"));
    CHECK(post(kChat, body("hello", "\"stop\":\"" + std::string(5000, 'q') + "\"")).status == 400);
}

void test_busy_and_limits() {
    Server srv([](ServerConfig& c) { c.header_timeout_ms = 500; });
    stub::shared->token_us = 5000;
    std::vector<int> fds;
    for (int i = 0; i < 16; ++i) fds.push_back(start(kChat, body("long", kTools)));
    sleep_ms(200);
    for (int i = 0; i < 20; ++i) CHECK(get("/health").status == 200);
    CHECK(post(kChat, body("hello")).status == 503);
    for (const int fd : fds) ::close(fd);
    sleep_ms(200);

    const std::string huge(40 * 1024 * 1024, ' ');
    for (int i = 0; i < 5; ++i) CHECK(post(kChat, huge).status == 413);

    const int fd = dial();  // one header byte at a time never completes
    const double t0 = now_s();
    char c;
    CHECK(send_text(fd, "GET /health HTTP/1.1\r\nX: "));
    while (now_s() - t0 < 3.0 && ::recv(fd, &c, 1, MSG_DONTWAIT) != 0) { (void)send_text(fd, "x"); sleep_ms(50); }
    CHECK(now_s() - t0 < 2.0);
    ::close(fd);
}

void test_reasoning_cap() {
    for (const std::string& extra : {std::string("\"stream\":false"), kTools}) {  // batched, exclusive
        Server srv([](ServerConfig& c) { c.loop_guard = false; });
        const Reply r = post(kChat, body("think", "\"max_reasoning_tokens\":50," + extra));
        const size_t at = r.body.find("\"completion_tokens\":");
        CHECK(at != std::string::npos && std::atoi(r.body.c_str() + at + 20) < 1000);
        const Reply one = post(kChat, body("think", "\"max_reasoning_tokens\":1," + extra));
        const size_t at1 = one.body.find("\"completion_tokens\":");
        CHECK(at1 != std::string::npos && std::atoi(one.body.c_str() + at1 + 20) < 100);
    }
    // Statistics cover the continuations: the stub accepts 1, 2 and 3 drafts per step in calls of
    // 50, 25 and 50 tokens, so tokens per step are 1 + 250/125.
    Server srv;
    const Reply r = post(kChat, body("think", "\"max_reasoning_tokens\":50," + kTools));
    CHECK(has(r.body, "\"spec_dl\":3.00"));
}

void test_images() {
    Server srv([](ServerConfig& c) { c.image_timeout_ms = 1500; });
    auto images = [](int n) {
        std::string m = "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"SCRIPT:hello \"}";
        for (int i = 0; i < n; ++i) m += ",{\"type\":\"image_url\",\"image_url\":{\"url\":\"http://x/" + std::to_string(i) + "\"}}";
        return m + "]}]}";
    };
    stub::shared->image_ms = 1000;
    const int fd = start(kChat, images(1));
    sleep_ms(200);
    const double t0 = now_s();
    CHECK(post(kChat, body("hello", kTools)).status == 200);
    CHECK(now_s() - t0 < 0.5);  // a slow image host delays only its own request
    const Reply oom = receive(fd);
    CHECK(oom.status == 503);
    const double t1 = now_s();
    CHECK(post(kChat, images(16)).status == 400);  // one deadline for all images
    CHECK(now_s() - t1 < 2.5);
    stub::shared->image_ms = 0;
    CHECK(post(kChat, images(17)).status == 400);
    sleep_ms(50);
    CHECK(stub::shared->images_made > 0 && stub::shared->images_made == stub::shared->images_freed);

    stub::shared->image_ms = 400;  // more requests than may decode at once
    std::vector<int> fds;
    for (int i = 0; i < 10; ++i) fds.push_back(start(kChat, images(1)));
    for (const int f : fds) CHECK(receive(f).status == 503);
    CHECK(stub::shared->images_made == stub::shared->images_freed);
}

void test_schemas() {
    Server srv;
    auto format = [](const std::string& schema, const std::string& strict = "") {
        return "\"enable_thinking\":false,\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\"," + strict + "\"schema\":" + schema + "}}";
    };
    const std::string kStrict = "\"strict\":true,";
    const std::string huge_ref = "{\"$ref\":\"#/" + std::string(200000, 'x') + "\"}";
    CHECK(post(kChat, body("hello", format(huge_ref, kStrict))).status == 400);
    CHECK(post(kChat, body("hello", format("5"))).status == 400);

    // "if" is not supported: refused with "strict", otherwise the rest still applies.
    const std::string partial = "{\"type\":\"object\",\"properties\":{\"x\":{\"const\":\"good\"}},\"required\":[\"x\"],"
                                "\"additionalProperties\":false,\"if\":{\"required\":[\"y\"]}}";
    const Reply r = post(kChat, body("hello", format(partial, kStrict)));
    CHECK(r.status == 400 && has(r.body, "'if'"));
    CHECK(has(post(kChat, body("hello", "\"temperature\":0," + format(partial))).body, "\"content\":\"{\\\"x\\\":\\\"good\\\"}\""));
    auto tool_def = [&](const std::string& name, const std::string& strict) {
        return "{\"type\":\"function\",\"function\":{\"name\":\"" + name + "\"," + strict + "\"parameters\":" + partial + "}}";
    };
    // The error names the strict tool, not the lenient one before it.
    const Reply strict = post(kChat, body("hello", "\"tools\":[" + tool_def("first", "") + "," + tool_def("alpha", kStrict) + "]"));
    CHECK(strict.status == 400 && has(strict.body, "alpha") && !has(strict.body, "first"));
    // The scripted call has x = "7": it is regenerated under what can be enforced.
    const Reply fixed = post(kChat, body("wrongtool", "\"temperature\":0,\"tools\":[" + tool_def("alpha", "") + "]"));
    CHECK(fixed.status == 200 && has(fixed.body, "\"arguments\":\"{\\\"x\\\":\\\"good\\\"}\""));

    // No token can continue: an error, never an invalid document.
    CHECK(post(kChat, body("hello", format("{\"const\":\"Z\"}"))).status == 500);
    const Reply sse = post(kChat, body("hello", format("{\"const\":\"Z\"}") + ",\"stream\":true"));
    CHECK(has(sse.body, "data: {\"error\":") && !has(sse.body, "\"finish_reason\":\"stop\""));
}

void test_slow_schema() {
    // Compiling takes 1 s here. It happens once per request and holds up nobody else.
    const std::string format = "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"s\",\"schema\":{\"type\":\"object\"}}}";
    for (const uint32_t slots : {8u, 1u}) {  // with and without the batch scheduler
        g_schema_compile_hook = [] { sleep_ms(1000); };
        Server srv([&](ServerConfig& c) { c.max_batch_slots = slots; });
        g_schema_compile_hook = nullptr;
        for (const std::string& extra : {format, kTools}) {
            const double t0 = now_s();
            const int fd = start(kChat, body("hello", "\"enable_thinking\":false,\"temperature\":0,\"max_tokens\":8," + extra));
            sleep_ms(100);
            double worst = 0.0;
            while (now_s() - t0 < 1.8) {  // past the end of a second compilation
                const double t1 = now_s();
                CHECK(post(kChat, body("hello")).status == 200);
                CHECK(post("/v1/completions", "{\"prompt\":\"SCRIPT:hello \"}").status == 200);
                worst = std::max(worst, now_s() - t1);
            }
            CHECK(worst < 0.5);
            CHECK(receive(fd).status == 200);
        }
    }
}

void test_keepalive() {
    Server srv([](ServerConfig& c) { c.sse_keepalive_ms = 100; });
    stub::shared->token_us = 200;
    const Reply r = post(kChat, body("bigtool", kTools + ",\"stream\":true"));
    CHECK(count(r.body, ": keep-alive\n\n") >= 3);
    CHECK(has(r.body, "\"finish_reason\":\"tool_calls\"") && has(r.body, "data: [DONE]"));
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGPIPE, SIG_IGN);
    void* mem = ::mmap(nullptr, sizeof(stub::Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) return 2;
    stub::shared = new (mem) stub::Shared;
    if (!load_tokenizer()) { std::printf("could not load the synthetic tokenizer\n"); return 2; }
    make_scripts();

    const std::pair<const char*, void (*)()> tests[] = {
        {"tool_calls", test_tool_calls}, {"disconnect", test_disconnect}, {"shutdown", test_shutdown},
        {"message_content", test_message_content}, {"utf8_output", test_utf8_output},
        {"unsupported_params", test_unsupported_params}, {"busy_and_limits", test_busy_and_limits},
        {"reasoning_cap", test_reasoning_cap}, {"images", test_images}, {"schemas", test_schemas}, {"slow_schema", test_slow_schema},
        {"keepalive", test_keepalive}};
    for (const auto& [name, fn] : tests) {
        if (argc > 1 && !has(name, argv[1])) continue;
        const int before = g_failures;
        const double t0 = now_s();
        std::printf("[server] %s\n", name);
        fn();
        std::printf("[server] %s: %s (%.1f s)\n", name, g_failures == before ? "ok" : "FAILED", now_s() - t0);
    }
    std::printf(g_failures ? "%d server checks FAILED\n" : "All server tests passed\n", g_failures);
    return g_failures ? 1 : 0;
}
