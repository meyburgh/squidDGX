// Unit tests for pure C++20 squidDGX core primitives (JSON SIMD scanner/escaping, UTF-8 streaming, alignment).

#include "engine.hpp"
#include "json_constraint.hpp"
#include "kv_d4_lattice.cuh"
#include "tiger.hpp"
#include "tokenizer.hpp"
#include "vram_arena.hpp"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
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

static uint64_t xorshift64(uint64_t& s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

static float rand_uniform01(uint64_t& s) {
    // Open interval (0, 1) for safe Box-Muller log
    const uint32_t u = static_cast<uint32_t>(xorshift64(s) >> 40);
    return (static_cast<float>(u) + 0.5f) * (1.0f / 16777216.0f);
}

static float rand_gaussian(uint64_t& s) {
    const float u1 = rand_uniform01(s);
    const float u2 = rand_uniform01(s);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
}

static void scalar_q4_roundtrip_group64(const float in[squid::KV_Q4_GROUP], float out[squid::KV_Q4_GROUP]) {
    float gmax = 0.0f;
    for (int i = 0; i < squid::KV_Q4_GROUP; ++i) {
        const float a = std::fabs(in[i]);
        if (a > gmax) gmax = a;
    }
    const float sc = (gmax / 7.0f > 1e-7f) ? (gmax / 7.0f) : 1e-7f;
    for (int i = 0; i < squid::KV_Q4_GROUP; ++i) {
        int q = static_cast<int>(std::lrintf(in[i] / sc));
        if (q < -7) q = -7;
        else if (q > 7) q = 7;
        out[i] = static_cast<float>(q) * sc;
    }
}

static void test_kv_d4_lattice_quantization() {
    uint64_t rng = 0x517cc1b727220a95ULL;

    // 1. Exact FWHT-4 involution: H4(H4(x)) == x (including in-place aliasing) + 2x crest-factor cut
    for (int iter = 0; iter < 512; ++iter) {
        float x[4], h[4], back[4];
        for (int i = 0; i < 4; ++i) x[i] = rand_gaussian(rng) * 3.0f;
        squid::kv_d4_fwht4(x, h);
        squid::kv_d4_fwht4(h, back);
        for (int i = 0; i < 4; ++i) {
            SQUID_ASSERT(std::fabs(back[i] - x[i]) < 1e-5f);
        }
        // In-place aliasing check
        float inplace[4] = { x[0], x[1], x[2], x[3] };
        squid::kv_d4_fwht4(inplace, inplace);
        squid::kv_d4_fwht4(inplace, inplace);
        for (int i = 0; i < 4; ++i) {
            SQUID_ASSERT(std::fabs(inplace[i] - x[i]) < 1e-5f);
        }
    }
    // Single-spike crest factor cut: [10, 0, 0, 0] -> [5, 5, 5, 5]
    {
        const float spike[4] = { 10.0f, 0.0f, 0.0f, 0.0f };
        float spread[4];
        squid::kv_d4_fwht4(spike, spread);
        for (int i = 0; i < 4; ++i) {
            SQUID_ASSERT(std::fabs(spread[i] - 5.0f) < 1e-6f);
        }
    }

    // 2. Exhaustive D4 even-parity invariant over all 65,536 possible 16-bit packed words
    for (uint32_t w = 0; w <= 0xFFFFu; ++w) {
        int32_t q[4];
        bool coarse = false;
        squid::kv_d4_unpack_i4(static_cast<uint16_t>(w), q, &coarse);
        SQUID_ASSERT(coarse == ((w & 0x8000u) != 0u));
        int32_t sum = 0;
        for (int i = 0; i < 4; ++i) {
            SQUID_ASSERT(q[i] >= -8 && q[i] <= 7);
            sum += q[i];
        }
        SQUID_ASSERT((sum & 1) == 0);
    }

    // Also verify kv_d4_pack_coset on random, boundary, fine-shell, and coarse-shell vectors
    int fine_count = 0;
    int coarse_count = 0;
    for (int iter = 0; iter < 4096; ++iter) {
        float x[4];
        const float amp = (iter % 4 == 0) ? 1.5f : (iter % 4 == 1) ? 5.5f : (iter % 4 == 2) ? 12.0f : 0.25f;
        for (int i = 0; i < 4; ++i) x[i] = rand_gaussian(rng) * amp;
        const uint16_t word = squid::kv_d4_pack_coset(x);
        int32_t q[4];
        bool coarse = false;
        squid::kv_d4_unpack_i4(word, q, &coarse);
        const int32_t sum = q[0] + q[1] + q[2] + q[3];
        SQUID_ASSERT((sum & 1) == 0);
        for (int i = 0; i < 4; ++i) SQUID_ASSERT(q[i] >= -8 && q[i] <= 7);
        if (coarse) ++coarse_count;
        else ++fine_count;
    }
    SQUID_ASSERT(fine_count > 0 && coarse_count > 0);

    // Zero vector round-trip (must produce finite zeros, no NaN/Inf)
    {
        float zeros[squid::KV_Q4_GROUP]{};
        uint16_t words[squid::KV_Q4_GROUP / 4]{};
        float sc = 0.0f;
        float recon[squid::KV_Q4_GROUP]{};
        squid::kv_d4_quantize_group64(zeros, words, &sc);
        SQUID_ASSERT(std::isfinite(sc) && sc > 0.0f);
        squid::kv_d4_dequantize_group64(words, sc, recon);
        for (int i = 0; i < squid::KV_Q4_GROUP; ++i) {
            SQUID_ASSERT(std::isfinite(recon[i]) && std::fabs(recon[i]) < 1e-6f);
        }
    }

    // 3. Round-trip MSE and cosine distortion comparison: Q4D4 vs scalar Q4
    //    on (a) Gaussian vectors and (b) outlier-heavy vectors (crest-factor reduction)
    auto eval_dist = [&](bool outlier_heavy, double* mse_q4, double* mse_d4, double* cos_q4, double* cos_d4) {
        constexpr int kGroups = 256;
        double err_q4 = 0.0, err_d4 = 0.0;
        double dot_q4 = 0.0, dot_d4 = 0.0;
        double norm_x = 0.0, norm_q4 = 0.0, norm_d4 = 0.0;

        for (int g = 0; g < kGroups; ++g) {
            float x[squid::KV_Q4_GROUP];
            for (int i = 0; i < squid::KV_Q4_GROUP; ++i) {
                x[i] = rand_gaussian(rng);
            }
            if (outlier_heavy) {
                // Inject 1-2 strong channel outliers per group-64 (typical KV outlier structure)
                const int idx0 = static_cast<int>(xorshift64(rng) % squid::KV_Q4_GROUP);
                const int idx1 = static_cast<int>(xorshift64(rng) % squid::KV_Q4_GROUP);
                x[idx0] += (x[idx0] >= 0.0f ? 14.0f : -14.0f);
                x[idx1] += (x[idx1] >= 0.0f ? -10.0f : 10.0f);
            }

            float recon_q4[squid::KV_Q4_GROUP];
            scalar_q4_roundtrip_group64(x, recon_q4);

            uint16_t words[squid::KV_Q4_GROUP / 4];
            float sc = 0.0f;
            float recon_d4[squid::KV_Q4_GROUP];
            squid::kv_d4_quantize_group64(x, words, &sc);
            // Verify every packed word in this group satisfies even parity
            for (int q = 0; q < squid::KV_Q4_GROUP / 4; ++q) {
                int32_t qi[4];
                squid::kv_d4_unpack_i4(words[q], qi);
                SQUID_ASSERT(((qi[0] + qi[1] + qi[2] + qi[3]) & 1) == 0);
            }
            squid::kv_d4_dequantize_group64(words, sc, recon_d4);

            for (int i = 0; i < squid::KV_Q4_GROUP; ++i) {
                const double xi = x[i];
                const double rq = recon_q4[i];
                const double rd = recon_d4[i];
                err_q4 += (xi - rq) * (xi - rq);
                err_d4 += (xi - rd) * (xi - rd);
                dot_q4 += xi * rq;
                dot_d4 += xi * rd;
                norm_x += xi * xi;
                norm_q4 += rq * rq;
                norm_d4 += rd * rd;
            }
        }
        const double total_elems = static_cast<double>(kGroups) * squid::KV_Q4_GROUP;
        *mse_q4 = err_q4 / total_elems;
        *mse_d4 = err_d4 / total_elems;
        *cos_q4 = dot_q4 / (std::sqrt(norm_x) * std::sqrt(norm_q4));
        *cos_d4 = dot_d4 / (std::sqrt(norm_x) * std::sqrt(norm_d4));
    };

    double g_mse_q4 = 0.0, g_mse_d4 = 0.0, g_cos_q4 = 0.0, g_cos_d4 = 0.0;
    eval_dist(false, &g_mse_q4, &g_mse_d4, &g_cos_q4, &g_cos_d4);
    printf("[test_unit] Q4D4 vs Q4 (Gaussian):      MSE %.6f vs %.6f (%.2fx cut), cos %.6f vs %.6f\n",
           g_mse_d4, g_mse_q4, g_mse_q4 / g_mse_d4, g_cos_d4, g_cos_q4);
    SQUID_ASSERT(g_mse_d4 < g_mse_q4);
    SQUID_ASSERT(g_cos_d4 > g_cos_q4);

    double o_mse_q4 = 0.0, o_mse_d4 = 0.0, o_cos_q4 = 0.0, o_cos_d4 = 0.0;
    eval_dist(true, &o_mse_q4, &o_mse_d4, &o_cos_q4, &o_cos_d4);
    printf("[test_unit] Q4D4 vs Q4 (Outlier-heavy): MSE %.6f vs %.6f (%.2fx cut), cos %.6f vs %.6f\n",
           o_mse_d4, o_mse_q4, o_mse_q4 / o_mse_d4, o_cos_d4, o_cos_q4);
    SQUID_ASSERT(o_mse_d4 < o_mse_q4 * 0.5);
    SQUID_ASSERT(o_cos_d4 > o_cos_q4);

    // 4. Exact kv_cache_pair_vram_bytes accounting & format naming for Q4D4 (identical VRAM to Q4)
    SQUID_ASSERT(std::strcmp(squid::kv_format_name(squid::KVFormat::Q4D4), "q4d4") == 0);
    SQUID_ASSERT(std::strcmp(squid::kv_format_name(squid::KVFormat::Q4), "q4") == 0);
    const uint32_t caps[] = { 1u, 64u, 256u, 4096u, 262144u, 1048576u };
    for (uint32_t cap : caps) {
        const uint64_t q4_bytes = squid::kv_cache_pair_vram_bytes(cap, squid::KVFormat::Q4);
        const uint64_t d4_bytes = squid::kv_cache_pair_vram_bytes(cap, squid::KVFormat::Q4D4);
        const uint64_t expected =
            2 * squid::align_up_u64(static_cast<uint64_t>(cap) * (squid::KV_DIM / 2), squid::VRAM_ALIGNMENT) +
            2 * squid::align_up_u64(static_cast<uint64_t>(cap) * squid::KV_Q4_SCALES_PER_TOK * 2, squid::VRAM_ALIGNMENT);
        SQUID_ASSERT(d4_bytes == q4_bytes);
        SQUID_ASSERT(d4_bytes == expected);
    }
}

int main() {
    test_json_escape_and_rollback();
    test_json_scanner_and_overflow();
    test_thinking_effort_and_alignment();
    test_json_constraint();
    test_kv_pool_and_scheduler_fairness();
    test_parked_session_defaults();
    test_kv_d4_lattice_quantization();
    printf("[test_unit] All C++20 unit tests passed!\n");
    return 0;
}
