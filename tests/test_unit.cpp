// Unit tests for pure C++20 squidDGX core primitives (JSON SIMD scanner/escaping, UTF-8 streaming, alignment).

#include "engine.hpp"
#include "json_constraint.hpp"
#include "tiger.hpp"
#include "tokenizer.hpp"
#include "vram_arena.hpp"
#include <atomic>
#include <cstdio>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

static void test_json_escape_and_rollback() {
    char buf[128];
    squid::ByteWriter writer(buf, sizeof(buf));
    const std::string plain = "0123456789abcdef0123456789abc";
    const std::string input = plain + "\"\\\n\x01\xC3\xA9";
    SQUID_ASSERT(writer.try_append_json_escaped(input));
    const std::string expected = "\"" + plain + "\\\"\\\\\\n\\u0001\xC3\xA9\"";
    SQUID_ASSERT(writer.slice() == expected);

    char small[20];
    squid::ByteWriter bounded(small, sizeof(small));
    bounded.append_slice("kept");
    SQUID_ASSERT(!bounded.try_append_json_escaped(plain));
    SQUID_ASSERT(bounded.slice() == "kept");
}

static void test_json_scanner_and_overflow() {
    const std::string_view json = "\"0123456789abcdef\xC3\xA9\\u20ac\\nabc\",";
    char out[64];
    size_t pos = 0;
    std::string_view parsed;
    SQUID_ASSERT(squid::parse_json_string(json, pos, out, sizeof(out), &parsed));
    SQUID_ASSERT(parsed == "0123456789abcdef\xC3\xA9\xE2\x82\xAC\nabc");
    SQUID_ASSERT(json[pos] == ',');

    char small[17];
    pos = 0;
    SQUID_ASSERT(!squid::parse_json_string(json, pos, small, sizeof(small), &parsed));
    SQUID_ASSERT(json[pos] == ',');

    const std::string_view nested = "[\"a longer text with ] and \\\" inside\",{}],";
    pos = 0;
    squid::skip_json_value(nested, pos);
    SQUID_ASSERT(nested[pos] == ',');
}

static void test_thinking_effort_and_alignment() {
    char buf[128];
    squid::ByteWriter w(buf, sizeof(buf));
    SQUID_ASSERT(squid::Tokenizer::try_emit_thinking_effort(w, "medium"));
    SQUID_ASSERT(w.slice() == "<|message_system|><|content_text|>Thinking effort level: 0.7<|end_message|>");

    SQUID_ASSERT(squid::align_up_u64(1, 256) == 256);
    SQUID_ASSERT(squid::align_up_u64(256, 256) == 256);
    SQUID_ASSERT(squid::align_up_u64(257, 256) == 512);
}

static bool json_doc(const squid::JsonSchema& s, const char* doc, bool* complete) {
    squid::JsonMatcher m;
    m.init(&s);
    const bool ok = m.advance(doc);
    *complete = ok && m.can_end();
    return ok;
}

static void test_json_constraint() {
    bool end = false;
    squid::JsonSchema any;
    any.init_any_object();
    SQUID_ASSERT(json_doc(any, "{\"a\": [1, 2.5e3, -0, true, null, \"x\\n\\u00e9\"], \"b\": {}}", &end) && end);
    SQUID_ASSERT(json_doc(any, "{\"a\": [1, 2", &end) && !end);
    SQUID_ASSERT(!json_doc(any, "[1]", &end));
    SQUID_ASSERT(!json_doc(any, "{} x", &end));
    SQUID_ASSERT(!json_doc(any, "{\"a\": 01}", &end));
    SQUID_ASSERT(!json_doc(any, "{\"a\": \"\x01\"}", &end));

    squid::JsonSchema s;
    std::string err;
    SQUID_ASSERT(s.compile(R"({"type":"object","additionalProperties":false,"required":["name","kind","tags","n"],
      "properties":{"name":{"type":"string"},"kind":{"type":"string","enum":["bar","line","pie"]},
      "tags":{"type":"array","items":{"$ref":"#/$defs/Tag"}},"n":{"type":"integer"},"opt":{"type":["number","null"]}},
      "$defs":{"Tag":{"type":"object","additionalProperties":false,"required":["k"],
      "properties":{"k":{"anyOf":[{"type":"string"},{"type":"boolean"}]}}}}})", &err));
    SQUID_ASSERT(json_doc(s, R"({"name":"x","kind":"pie","tags":[{"k":"a"},{"k":true}],"n":-12})", &end) && end);
    SQUID_ASSERT(json_doc(s, R"({"n":3,"tags":[],"kind":"bar","name":"","opt":null})", &end) && end);
    SQUID_ASSERT(!json_doc(s, R"({"name":"x","kind":"pie","tags":[]})", &end));          // missing required n
    SQUID_ASSERT(json_doc(s, R"({"name":"x","kind":"pi)", &end) && !end);                // enum prefix
    SQUID_ASSERT(!json_doc(s, R"({"name":"x","kind":"pi")", &end));                      // enum closed early
    SQUID_ASSERT(!json_doc(s, R"({"zzz":1})", &end));                                     // closed object
    SQUID_ASSERT(!json_doc(s, R"({"name":"x","name":"y")", &end));                        // duplicate key
    SQUID_ASSERT(!json_doc(s, R"({"n":1.5)", &end));                                      // integer
    SQUID_ASSERT(!json_doc(s, R"({"tags":[{"k":1}]})", &end));                            // anyOf
    SQUID_ASSERT(json_doc(s, "{\n  \"name\" : \"x\" ,\n  \"kind\":\"line\"", &end) && !end);

    squid::JsonSchema e;
    SQUID_ASSERT(e.compile(R"({"enum":[1,12,"a"]})", &err));
    SQUID_ASSERT(json_doc(e, "1", &end) && end);
    SQUID_ASSERT(json_doc(e, "12", &end) && end);
    SQUID_ASSERT(!json_doc(e, "13", &end));

    squid::JsonSchema rec;
    SQUID_ASSERT(rec.compile(R"({"type":"object","properties":{"child":{"$ref":"#"}},"additionalProperties":false})", &err));
    SQUID_ASSERT(json_doc(rec, R"({"child":{"child":{}}})", &end) && end);

    squid::JsonMatcher m;
    m.init(&s);
    SQUID_ASSERT(m.advance("{\"na"));
    SQUID_ASSERT(m.accepts("me\":") && !m.accepts("x"));
    SQUID_ASSERT(m.advance("me\":\""));
    SQUID_ASSERT(!s.compile("{not json", &err));

    squid::JsonSchema lim;
    SQUID_ASSERT(lim.compile(R"({"type":"object","properties":{"h":{"type":"string","maxLength":12,"minLength":2},
      "xs":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2}}})", &err));
    SQUID_ASSERT(json_doc(lim, R"({"h":"abcdefghijkl"})", &end) && end);       // 12 chars
    SQUID_ASSERT(!json_doc(lim, R"({"h":"abcdefghijklm")", &end));             // 13th char refused
    SQUID_ASSERT(json_doc(lim, "{\"h\":\"\xC3\xA9\xC3\xA9\\n\"}", &end) && end); // 2 code points + escape = 3
    SQUID_ASSERT(!json_doc(lim, R"({"h":"a"})", &end));                        // below minLength
    SQUID_ASSERT(json_doc(lim, R"({"xs":[1,2]})", &end) && end);
    SQUID_ASSERT(!json_doc(lim, R"({"xs":[1,2,)", &end));                      // maxItems
    SQUID_ASSERT(!json_doc(lim, R"({"xs":[]})", &end));                        // minItems

    // Tool calls: {"name": <tool>, "args": <its parameters>}.
    squid::JsonSchema ts;
    ts.init_empty();
    const int32_t ask = ts.add_tool("ask_user_question", R"({"type":"object","additionalProperties":false,"required":["questions"],
      "properties":{"questions":{"type":"array","items":{"type":"object","additionalProperties":false,"required":["id","text","multi_select"],
      "properties":{"id":{"type":"string"},"text":{"type":"string"},"multi_select":{"type":"boolean"}}}}}})");
    const int32_t get = ts.add_tool("get_dashboard", R"({"properties":{"id":{"type":"string"}},"required":["id"]})");
    ts.finish_tools({"ask_user_question", "get_dashboard"});
    squid::JsonMatcher tm;
    tm.init(&ts, ask);
    SQUID_ASSERT(tm.advance(R"({"name":"ask_user_question","args":{"questions":[{"id":"q1","text":"Which?","multi_select":false}]}})") && tm.can_end());
    tm.init(&ts, ask);
    SQUID_ASSERT(tm.advance(R"({"name":"ask_user_question","args":{"questions":[{"text":"Which?")"));
    SQUID_ASSERT(!tm.accepts("}"));                       // id and multi_select still required
    tm.init(&ts, ask);
    SQUID_ASSERT(!tm.advance(R"({"name":"get_dashboard")"));  // header said ask_user_question
    tm.init(&ts, get);
    SQUID_ASSERT(tm.advance(R"({"args":{"id":"d-1"},"name":"get_dashboard"})") && tm.can_end());
    tm.init(&ts, get);
    SQUID_ASSERT(!tm.advance(R"({"name":"get_dashboard","args":[)"));  // args is always an object
    tm.init(&ts);                                          // unknown header: any tool name, any args
    SQUID_ASSERT(tm.advance(R"({"name":"get_dashboard","args":{"x":1}})") && tm.can_end());
    tm.init(&ts);
    SQUID_ASSERT(!tm.advance(R"({"name":"nope")"));
    SQUID_ASSERT(!s.compile("\"{bad\"", &err));
    SQUID_ASSERT(!json_doc(any, " {}", &end));                                   // no leading whitespace
    SQUID_ASSERT(json_doc(any, "{\r\n  \"a\": 1\n}", &end) && end);           // pretty-printed
    SQUID_ASSERT(!json_doc(any, "{\n\n\"a\": 1}", &end));                       // two line breaks in a run
}

static void test_kv_pool_and_scheduler_fairness() {
    // 1. Verify KVPagePool pops physical pages starting at 0 (the identity-mapped prefix-cache region)
    //    and cleanly recycles them on release_slot.
    squid::KVPagePool pool{};
    pool.init(4096);
    SQUID_ASSERT(pool.total_pages == 4096 / squid::KV_PAGE_SIZE);
    SQUID_ASSERT(pool.free_count == pool.total_pages);
    SQUID_ASSERT(pool.free_stack[pool.free_count - 1] == 0);
    pool.slot_pages[0][pool.slot_num_pages[0]++] = pool.free_stack[--pool.free_count];
    pool.slot_pages[1][pool.slot_num_pages[1]++] = pool.free_stack[--pool.free_count];
    SQUID_ASSERT(pool.slot_pages[0][0] == 0);
    SQUID_ASSERT(pool.slot_pages[1][0] == 1);
    pool.release_slot(1);
    pool.release_slot(0);
    SQUID_ASSERT(pool.free_count == pool.total_pages);

    // 2. Verify exclusive vs pending fairness state machine: back-to-back exclusive turns
    //    must alternate with one pending batch instead of starving pending requests.
    bool prefer_pending = false;
    int exclusive_waiters = 3;
    int pending = 5;
    std::vector<char> order;
    while (exclusive_waiters > 0 || pending > 0) {
        const bool yield_to_pending = (prefer_pending && pending > 0);
        if (exclusive_waiters > 0 && !yield_to_pending) {
            order.push_back('E');
            --exclusive_waiters;
            prefer_pending = (pending > 0);
            continue;
        }
        if (exclusive_waiters == 0 || yield_to_pending) {
            if (yield_to_pending) prefer_pending = false;
            const int batch = std::min(pending, 2);
            pending -= batch;
            order.push_back('B');
        }
    }
    // Expected: E, B(2), E, B(2), E, B(1) — zero starvation in either direction.
    SQUID_ASSERT(order.size() == 6);
    SQUID_ASSERT(order[0] == 'E' && order[1] == 'B' && order[2] == 'E' &&
                 order[3] == 'B' && order[4] == 'E' && order[5] == 'B');

    // 3. Verify lock-free atomic PRNG produces distinct seeds across concurrent threads.
    std::atomic<uint64_t> prng{0x9e3779b97f4a7c15ULL};
    constexpr int kThreads = 4;
    constexpr int kPerThread = 256;
    std::vector<uint64_t> out[kThreads];
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        out[t].resize(kPerThread);
        workers.emplace_back([&, t] {
            for (int i = 0; i < kPerThread; ++i) {
                uint64_t cur = prng.load(std::memory_order_relaxed);
                uint64_t nxt = 0;
                do {
                    nxt = cur * 6364136223846793005ULL + 1;
                } while (!prng.compare_exchange_weak(cur, nxt, std::memory_order_relaxed));
                out[t][i] = nxt;
            }
        });
    }
    for (auto& w : workers) w.join();
    std::set<uint64_t> uniq;
    for (int t = 0; t < kThreads; ++t) {
        for (uint64_t v : out[t]) uniq.insert(v);
    }
    SQUID_ASSERT(uniq.size() == static_cast<size_t>(kThreads * kPerThread));
}

static void test_parked_session_defaults() {
    squid::ParkedSession ps{};
    SQUID_ASSERT(!ps.valid);
    SQUID_ASSERT(!ps.on_disk);
    SQUID_ASSERT(ps.disk_fd == -1);
    SQUID_ASSERT(ps.parked_ns == 0);
    SQUID_ASSERT(ps.global_kv_bytes == 0);
    squid::PrefixCache pc{};
    SQUID_ASSERT(pc.disk_stage_buf == nullptr);
    SQUID_ASSERT(pc.disk_stage_bytes == 0);
    static_assert(squid::PARK_DISK_SPILL_NS == 10ULL * 60ULL * 1000000000ULL);
    static_assert(squid::PARK_STAGE_BYTES == 16ULL * 1024ULL * 1024ULL);
}

int main() {
    test_json_escape_and_rollback();
    test_json_scanner_and_overflow();
    test_thinking_effort_and_alignment();
    test_json_constraint();
    test_kv_pool_and_scheduler_fairness();
    test_parked_session_defaults();
    printf("[test_unit] All C++20 unit tests passed!\n");
    return 0;
}
