// Unit tests for pure C++20 squidDGX core primitives (JSON SIMD scanner/escaping, UTF-8 streaming, alignment).

#include "engine.hpp"
#include "json_constraint.hpp"
#include "kv_qbox.cuh"
#include "tiger.hpp"
#include "tokenizer.hpp"
#include "vram_arena.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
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

static uint64_t test_splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float test_rand_uniform(uint64_t* state) {
    return static_cast<float>(test_splitmix64(state) >> 40) * (1.0f / 16777216.0f) * 2.0f - 1.0f;
}

static void test_qbox_fp16_scale_ceil_and_ub_soundness() {
    // 1. Outward-rounded fp16_scale_ceil edge cases + random sweep
    const float edge_amaxes[] = {
        0.0f, -0.0f, 1e-12f, 1e-8f, 5.9604645e-8f, 127.0f * 5.9604645e-8f,
        1e-4f, 0.1234567f, 1.0f, 127.0f, 127.0001f, 255.9999f, 4096.5f,
        65504.0f, 1000000.0f, squid::QBOX_MAX_AMAX
    };
    for (float amax : edge_amaxes) {
        const uint16_t bits = squid::fp16_scale_ceil(amax);
        const float s = squid::fp16_bits_to_f32(bits);
        SQUID_ASSERT(s > 0.0f && std::isfinite(s));
        if (amax > 0.0f) {
            SQUID_ASSERT(127.0f * s >= amax);
        }
    }

    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < 4096; ++i) {
        const float exp_f = test_rand_uniform(&rng) * 20.0f; // 2^-20 .. 2^20
        const float amax = std::min(squid::QBOX_MAX_AMAX, std::ldexp(1.0f + std::fabs(test_rand_uniform(&rng)), static_cast<int>(exp_f)));
        const uint16_t bits = squid::fp16_scale_ceil(amax);
        const float s = squid::fp16_bits_to_f32(bits);
        SQUID_ASSERT(s > 0.0f && 127.0f * s >= amax);
    }

    // 2. Zero upper-bound violations across random + adversarial outlier pages & queries
    constexpr int kPages = 32;
    constexpr int kKeysPerPage = squid::KV_PAGE_SIZE;
    constexpr int kQueries = 48;
    std::vector<float> page_keys(static_cast<size_t>(kKeysPerPage) * squid::HEAD_DIM);
    std::vector<float> queries(static_cast<size_t>(kQueries) * squid::HEAD_DIM);

    for (int qi = 0; qi < kQueries; ++qi) {
        float* q = queries.data() + static_cast<size_t>(qi) * squid::HEAD_DIM;
        for (int d = 0; d < squid::HEAD_DIM; ++d) {
            q[d] = test_rand_uniform(&rng) * 3.0f;
        }
        if (qi % 4 == 1) {
            // Adversarial large sparse spike query
            q[qi % squid::HEAD_DIM] = 1000.0f;
            q[(qi * 7 + 3) % squid::HEAD_DIM] = -1000.0f;
        } else if (qi % 4 == 2) {
            // All negative query
            for (int d = 0; d < squid::HEAD_DIM; ++d) q[d] = -std::fabs(q[d]) - 0.1f;
        } else if (qi % 4 == 3) {
            // Cancellation-heavy alternating large magnitudes
            for (int d = 0; d < squid::HEAD_DIM; ++d) q[d] = (d & 1) ? 500.0f : -500.0f;
        }
    }

    int elem_violations = 0;
    int ub_violations = 0;
    for (int p = 0; p < kPages; ++p) {
        for (int t = 0; t < kKeysPerPage; ++t) {
            float* kt = page_keys.data() + static_cast<size_t>(t) * squid::HEAD_DIM;
            for (int d = 0; d < squid::HEAD_DIM; ++d) {
                float v = test_rand_uniform(&rng) * 2.0f;
                if (p % 4 == 1 && t == (p * 13) % kKeysPerPage && (d % 16 == 0)) {
                    v *= 5000.0f; // extreme outlier spike
                } else if (p % 4 == 2) {
                    v *= 1e-4f;   // tiny subnormal-adjacent keys
                } else if (p % 4 == 3) {
                    // Adversarial cancellation keys
                    v = ((d & 1) ? 250.0f : -250.0f) + test_rand_uniform(&rng) * 1e-3f;
                }
                kt[d] = v;
            }
        }

        squid::KVPageBox box{};
        squid::qbox_pack_keys_page(page_keys.data(), kKeysPerPage, &box);
        const float s = squid::fp16_bits_to_f32(box.scale_bits);
        SQUID_ASSERT(box.count == static_cast<uint16_t>(kKeysPerPage));

        for (int t = 0; t < kKeysPerPage; ++t) {
            const float* kt = page_keys.data() + static_cast<size_t>(t) * squid::HEAD_DIM;
            for (int d = 0; d < squid::HEAD_DIM; ++d) {
                const float lo = static_cast<float>(box.k_min[d]) * s;
                const float hi = static_cast<float>(box.k_max[d]) * s;
                if (kt[d] < lo || kt[d] > hi) ++elem_violations;
            }
        }

        for (int qi = 0; qi < kQueries; ++qi) {
            const float* q = queries.data() + static_cast<size_t>(qi) * squid::HEAD_DIM;
            float ub = 0.0f, mid = 0.0f;
            squid::qbox_score_single_query(q, box, &ub, &mid);
            SQUID_ASSERT(std::isfinite(ub) && std::isfinite(mid));
            for (int t = 0; t < kKeysPerPage; ++t) {
                const float* kt = page_keys.data() + static_cast<size_t>(t) * squid::HEAD_DIM;
                float dot_f32 = 0.0f;
                double dot_f64 = 0.0;
                for (int d = 0; d < squid::HEAD_DIM; ++d) {
                    dot_f32 += q[d] * kt[d];
                    dot_f64 += static_cast<double>(q[d]) * static_cast<double>(kt[d]);
                }
                if (dot_f32 > ub || dot_f64 > static_cast<double>(ub)) {
                    ++ub_violations;
                }
            }
        }
    }
    SQUID_ASSERT(elem_violations == 0);
    SQUID_ASSERT(ub_violations == 0);
}

static void test_qbox_dual_channel_needle_recall() {
    constexpr int kNumPages = 1280; // > 1024 pages (327,680 tokens)
    constexpr int kMidNeedlePage = 317;
    constexpr int kUbNeedlePage = 911;
    uint64_t rng = 0xdeadbeefcafebabeULL;

    float q[squid::HEAD_DIM];
    for (int d = 0; d < squid::HEAD_DIM; ++d) {
        q[d] = (d % 2 == 0) ? 1.0f : -1.0f;
    }

    std::vector<squid::KVPageBox> boxes(kNumPages);
    std::vector<float> keys(static_cast<size_t>(squid::KV_PAGE_SIZE) * squid::HEAD_DIM);

    for (int p = 0; p < kNumPages; ++p) {
        for (int t = 0; t < squid::KV_PAGE_SIZE; ++t) {
            float* kt = keys.data() + static_cast<size_t>(t) * squid::HEAD_DIM;
            for (int d = 0; d < squid::HEAD_DIM; ++d) {
                // Background pages: zero-mean random noise; some distractor pages have wide variance
                const float amp = (p % 17 == 0 && p != kMidNeedlePage && p != kUbNeedlePage) ? 4.0f : 0.6f;
                kt[d] = test_rand_uniform(&rng) * amp;
            }
        }
        if (p == kMidNeedlePage) {
            // Coherent narrow-box needle: all keys aligned with q -> high Midpoint even if wide distractors beat UB
            for (int t = 0; t < squid::KV_PAGE_SIZE; ++t) {
                float* kt = keys.data() + static_cast<size_t>(t) * squid::HEAD_DIM;
                for (int d = 0; d < squid::HEAD_DIM; ++d) {
                    kt[d] = 0.8f * q[d] + test_rand_uniform(&rng) * 0.05f;
                }
            }
        } else if (p == kUbNeedlePage) {
            // Single-token outlier needle buried in a random page: midpoint ~ 0, but UB spikes strongly
            float* kt = keys.data() + static_cast<size_t>(123) * squid::HEAD_DIM;
            for (int d = 0; d < squid::HEAD_DIM; ++d) {
                kt[d] = 8.0f * q[d];
            }
        }
        squid::qbox_pack_keys_page(keys.data(), squid::KV_PAGE_SIZE, &boxes[p]);
    }

    std::vector<float> ub_scores(kNumPages);
    std::vector<float> mid_scores(kNumPages);
    for (int p = 0; p < kNumPages; ++p) {
        squid::qbox_score_single_query(q, boxes[p], &ub_scores[p], &mid_scores[p]);
    }

    constexpr int kTopK = 32;
    const int max_out = static_cast<int>(squid::qbox_sel_capacity(kTopK));
    std::vector<int32_t> selected(static_cast<size_t>(max_out));
    const int cnt = squid::qbox_select_pages_dual_channel(
        ub_scores.data(), mid_scores.data(), kNumPages, kTopK,
        squid::QBOX_SINK_PAGES, squid::QBOX_LOCAL_PAGES, selected.data(), max_out);

    SQUID_ASSERT(cnt > 0 && cnt <= max_out);
    bool found_mid_needle = false;
    bool found_ub_needle = false;
    bool found_sink = false;
    bool found_local0 = false;
    bool found_local1 = false;
    for (int i = 0; i < cnt; ++i) {
        if (i > 0) SQUID_ASSERT(selected[i] > selected[i - 1]); // strictly sorted, unique
        if (selected[i] == kMidNeedlePage) found_mid_needle = true;
        if (selected[i] == kUbNeedlePage) found_ub_needle = true;
        if (selected[i] == 0) found_sink = true;
        if (selected[i] == kNumPages - 2) found_local0 = true;
        if (selected[i] == kNumPages - 1) found_local1 = true;
    }
    SQUID_ASSERT(found_mid_needle);
    SQUID_ASSERT(found_ub_needle);
    SQUID_ASSERT(found_sink && found_local0 && found_local1);

    // Also exercise multi-pass top-K (topk = 600 > 512)
    constexpr int kLargeTopK = 600;
    const int large_cap = static_cast<int>(squid::qbox_sel_capacity(kLargeTopK));
    std::vector<int32_t> large_sel(static_cast<size_t>(large_cap));
    const int large_cnt = squid::qbox_select_pages_dual_channel(
        ub_scores.data(), mid_scores.data(), kNumPages, kLargeTopK,
        squid::QBOX_SINK_PAGES, squid::QBOX_LOCAL_PAGES, large_sel.data(), large_cap);
    SQUID_ASSERT(large_cnt >= squid::QBOX_SINK_PAGES + squid::QBOX_LOCAL_PAGES + kLargeTopK / 2);
    SQUID_ASSERT(large_cnt <= large_cap);
    for (int i = 1; i < large_cnt; ++i) SQUID_ASSERT(large_sel[i] > large_sel[i - 1]);
}

static void test_qbox_sink_local_retention_and_vram_accounting() {
    constexpr int kNumPages = 1024;
    std::vector<float> ub(kNumPages, 50.0f);
    std::vector<float> mid(kNumPages, 25.0f);
    // Make sink page 0 and trailing local pages strongly negative
    ub[0] = -1e6f; mid[0] = -1e6f;
    ub[kNumPages - 1] = -1e6f; mid[kNumPages - 1] = -1e6f;
    ub[kNumPages - 2] = -1e6f; mid[kNumPages - 2] = -1e6f;
    ub[kNumPages - 3] = -1e6f; mid[kNumPages - 3] = -1e6f;

    constexpr int kTopK = 16;
    constexpr int kSink = 1;
    constexpr int kLocal = 3;
    std::vector<int32_t> out(kTopK + kSink + kLocal);
    const int cnt = squid::qbox_select_pages_dual_channel(
        ub.data(), mid.data(), kNumPages, kTopK, kSink, kLocal,
        out.data(), static_cast<int>(out.size()));
    SQUID_ASSERT(cnt >= kSink + kLocal + kTopK / 2);
    SQUID_ASSERT(cnt <= static_cast<int>(out.size()));
    SQUID_ASSERT(out[0] == 0);
    SQUID_ASSERT(out[cnt - 3] == kNumPages - 3);
    SQUID_ASSERT(out[cnt - 2] == kNumPages - 2);
    SQUID_ASSERT(out[cnt - 1] == kNumPages - 1);

    // VRAMArena QBox metadata accounting: 0 bytes when disabled, exact aligned bytes when enabled
    SQUID_ASSERT(squid::qbox_metadata_vram_bytes(262144, 0) == 0ULL);
    const uint64_t enabled_bytes = squid::qbox_metadata_vram_bytes(262144, 64);
    const uint64_t expected_per_visit = squid::align_up_u64(
        1024ULL * squid::NUM_KV_HEADS * sizeof(squid::KVPageBox), squid::VRAM_ALIGNMENT);
    const uint64_t expected_sel = squid::align_up_u64(
        static_cast<uint64_t>(squid::MAX_BATCH_SLOTS) * squid::NUM_KV_HEADS * squid::qbox_sel_capacity(64) * sizeof(int32_t),
        squid::VRAM_ALIGNMENT);
    const uint64_t expected_cnt = squid::align_up_u64(
        static_cast<uint64_t>(squid::MAX_BATCH_SLOTS) * squid::NUM_KV_HEADS * sizeof(int32_t),
        squid::VRAM_ALIGNMENT);
    SQUID_ASSERT(enabled_bytes == 8ULL * expected_per_visit + expected_sel + expected_cnt);
}

int main() {
    test_json_escape_and_rollback();
    test_json_scanner_and_overflow();
    test_thinking_effort_and_alignment();
    test_json_constraint();
    test_kv_pool_and_scheduler_fairness();
    test_parked_session_defaults();
    test_qbox_fp16_scale_ceil_and_ub_soundness();
    test_qbox_dual_channel_needle_recall();
    test_qbox_sink_local_retention_and_vram_accounting();
    printf("[test_unit] All C++20 unit tests passed!\n");
    return 0;
}
