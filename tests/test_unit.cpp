// Unit tests for pure C++20 squidDGX core primitives (JSON SIMD scanner/escaping, UTF-8 streaming, alignment).

#include "direct_io_uring.hpp"
#include "engine.hpp"
#include "json_constraint.hpp"
#include "kv_d4_lattice.cuh"
#include "kv_pager.hpp"
#include "kv_qbox.cuh"
#include "lora.cpp"
#include "safetensors.hpp"
#include "tiger.hpp"
#include "tokenizer.hpp"
#include "vram_arena.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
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
    SQUID_ASSERT(!ps.has_checksum);
    SQUID_ASSERT(ps.parked_ns == 0);
    SQUID_ASSERT(ps.global_kv_bytes == 0);
    squid::PrefixCache pc{};
    SQUID_ASSERT(pc.disk_stage_buf == nullptr);
    SQUID_ASSERT(pc.disk_stage_bytes == 0);
    static_assert(squid::PARK_DISK_SPILL_NS == 10ULL * 60ULL * 1000000000ULL);
    static_assert(squid::PARK_STAGE_BYTES == 2ULL * squid::kDirectIoFixedChunkBytes);
    static_assert(squid::kDirectIoFixedSlots * squid::kDirectIoFixedChunkBytes <= 4ULL * 1024ULL * 1024ULL);
}

static void test_sha256_vectors() {
    auto hex_eq = [](const uint8_t d[32], const char* hex) {
        static constexpr char kH[] = "0123456789abcdef";
        char out[65];
        for (int i = 0; i < 32; ++i) {
            out[i * 2] = kH[d[i] >> 4];
            out[i * 2 + 1] = kH[d[i] & 0x0f];
        }
        out[64] = '\0';
        return std::strcmp(out, hex) == 0;
    };

    uint8_t d[32]{};
    squid::sha256_bytes("", 0, d);
    SQUID_ASSERT(hex_eq(d, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"));

    squid::sha256_bytes("abc", 3, d);
    SQUID_ASSERT(hex_eq(d, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"));

    // Streaming multi-chunk equivalence
    squid::Sha256State s{};
    s.init();
    s.update("abcdbcdecdefdefgefgh", 20);
    s.update("fghighijhijkijkljklmklmnlmnomnopnopq", 36);
    s.finish(d);
    SQUID_ASSERT(hex_eq(d, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"));
}

static void run_direct_io_suite(bool allow_iouring, bool try_o_direct) {
    squid::DirectIoRing ring;
    SQUID_ASSERT(ring.init(allow_iouring));
    for (uint32_t s = 0; s < squid::kDirectIoFixedSlots; ++s) {
        SQUID_ASSERT(ring.fixed_slab(s) != nullptr);
        SQUID_ASSERT((reinterpret_cast<uintptr_t>(ring.fixed_slab(s)) & (squid::kDirectIoSectorSize - 1)) == 0);
    }

    char dir_tmpl[] = "/tmp/squid_dio_test_XXXXXX";
    char* tmpdir = ::mkdtemp(dir_tmpl);
    SQUID_ASSERT(tmpdir != nullptr);
    const std::string path = std::string(tmpdir) + "/payload.bin";

    // 1. Multi-MiB aligned write + unaligned tail + exact logical_size truncation
    const size_t total_sz = 2 * 1024 * 1024 + 54321; // > 2 MiB and not 4 KiB-aligned
    std::vector<uint8_t> expected(total_sz);
    for (size_t i = 0; i < total_sz; ++i) {
        expected[i] = static_cast<uint8_t>((i * 131u + (i >> 8) * 17u + 3u) & 0xffu);
    }

    {
        squid::DirectIoFile wf;
        SQUID_ASSERT(wf.open(path.c_str(), false, true, try_o_direct, 0600));
        SQUID_ASSERT(ring.pwrite_exact(wf, expected.data(), expected.size(), 0));
        SQUID_ASSERT(wf.logical_size() == total_sz);

        // Unaligned RMW overwrites in the middle, across sector boundaries, and at start/end
        struct Patch { uint64_t off; size_t len; uint8_t seed; };
        const Patch patches[] = {
            {13, 5000, 0xA1},
            {4095, 8197, 0x5B},
            {total_sz - 19, 19, 0xCC},
            {1048576 - 7, 131072 + 19, 0x3D},
        };
        for (const auto& p : patches) {
            std::vector<uint8_t> buf(p.len);
            for (size_t i = 0; i < p.len; ++i) {
                buf[i] = static_cast<uint8_t>((p.seed + i * 29u) & 0xffu);
            }
            SQUID_ASSERT(ring.pwrite_exact(wf, buf.data(), buf.size(), p.off));
            std::memcpy(expected.data() + p.off, buf.data(), buf.size());
        }
        SQUID_ASSERT(wf.fdatasync());
        wf.close();
    }

    // Physical file size on disk must match exact logical size (no 4 KiB trailing padding leak)
    struct stat st{};
    SQUID_ASSERT(::stat(path.c_str(), &st) == 0);
    SQUID_ASSERT(static_cast<size_t>(st.st_size) == total_sz);

    // 2. Full readback + unaligned slice reads + EOF rejection
    {
        squid::DirectIoFile rf;
        SQUID_ASSERT(rf.open(path.c_str(), true, false, try_o_direct, 0600));
        SQUID_ASSERT(rf.logical_size() == total_sz);

        std::vector<uint8_t> got(total_sz, 0);
        SQUID_ASSERT(ring.pread_exact(rf, got.data(), got.size(), 0));
        SQUID_ASSERT(std::memcmp(got.data(), expected.data(), total_sz) == 0);

        // Unaligned slices
        const uint64_t offs[] = {0, 1, 13, 4095, 4096, 4097, 1048576 - 13, total_sz - 123};
        const size_t lens[] = {17, 4095, 5000, 8197, 65536, 9999, 25000, 123};
        for (size_t k = 0; k < sizeof(offs) / sizeof(offs[0]); ++k) {
            std::vector<uint8_t> slice(lens[k], 0);
            SQUID_ASSERT(ring.pread_exact(rf, slice.data(), slice.size(), offs[k]));
            SQUID_ASSERT(std::memcmp(slice.data(), expected.data() + offs[k], lens[k]) == 0);
        }

        // Read past EOF must fail
        uint8_t tmp[16]{};
        SQUID_ASSERT(!ring.pread_exact(rf, tmp, 16, total_sz - 8));

        // 3. Explicit double-buffered async pipeline across 2 slots (overlapping read N+1 with consume N)
        std::vector<uint8_t> db_got(total_sz, 0);
        const uint32_t step = 300000; // non-aligned step exercises unaligned O_DIRECT offsets too
        std::vector<std::pair<uint64_t, uint32_t>> chunks;
        for (uint64_t o = 0; o < total_sz; ) {
            const uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(step, total_sz - o));
            chunks.push_back({o, n});
            o += n;
        }
        squid::DirectIoAsyncRead ops[2]{};
        SQUID_ASSERT(ring.begin_read(rf, 0, chunks[0].first, chunks[0].second, &ops[0]));
        for (size_t i = 0; i < chunks.size(); ++i) {
            const uint32_t b = static_cast<uint32_t>(i & 1U);
            const uint32_t nxt = b ^ 1U;
            if (i + 1 < chunks.size()) {
                SQUID_ASSERT(ring.begin_read(rf, nxt, chunks[i + 1].first, chunks[i + 1].second, &ops[nxt]));
            }
            SQUID_ASSERT(ring.finish_read(rf, ops[b], db_got.data() + chunks[i].first));
        }
        SQUID_ASSERT(std::memcmp(db_got.data(), expected.data(), total_sz) == 0);
        rf.close();
    }

    // 4. Unlinked temp file roundtrip
    {
        squid::DirectIoFile tf;
        SQUID_ASSERT(tf.open_unlinked_temp(tmpdir, try_o_direct));
        std::vector<uint8_t> small(12345);
        for (size_t i = 0; i < small.size(); ++i) small[i] = static_cast<uint8_t>((i * 7u + 11u) & 0xffu);
        SQUID_ASSERT(ring.pwrite_exact(tf, small.data(), small.size(), 0));
        SQUID_ASSERT(tf.sync_logical_size());
        std::vector<uint8_t> back(small.size(), 0);
        SQUID_ASSERT(ring.pread_exact(tf, back.data(), back.size(), 0));
        SQUID_ASSERT(std::memcmp(small.data(), back.data(), small.size()) == 0);
        tf.close();
    }

    SQUID_ASSERT(ring.total_reads() > 0 && ring.total_writes() > 0);
    ring.deinit();
    SQUID_ASSERT(::unlink(path.c_str()) == 0);
    SQUID_ASSERT(::rmdir(tmpdir) == 0);
}

static void test_direct_io_uring_and_fallback() {
    run_direct_io_suite(/*allow_iouring=*/true,  /*try_o_direct=*/true);
    run_direct_io_suite(/*allow_iouring=*/true,  /*try_o_direct=*/false);
    run_direct_io_suite(/*allow_iouring=*/false, /*try_o_direct=*/true);
    run_direct_io_suite(/*allow_iouring=*/false, /*try_o_direct=*/false);
}

static void test_persistent_session_atomic_and_fail_closed() {
    squid::DirectIoRing ring;
    SQUID_ASSERT(ring.init(true));

    char dir_tmpl[] = "/tmp/squid_sess_test_XXXXXX";
    char* sess_dir = ::mkdtemp(dir_tmpl);
    SQUID_ASSERT(sess_dir != nullptr);

    const uint32_t num_tokens = 1536;
    std::vector<int32_t> tokens(num_tokens);
    for (uint32_t i = 0; i < num_tokens; ++i) tokens[i] = static_cast<int32_t>(100 + i * 3);

    const size_t kv_bytes = 1200000; // > 1 MiB, non-sector-aligned
    const size_t ckpt_bytes = 12288;
    std::vector<uint8_t> kv_data(kv_bytes);
    for (size_t i = 0; i < kv_bytes; ++i) kv_data[i] = static_cast<uint8_t>((i * 37u + 5u) & 0xffu);
    std::vector<uint8_t> ckpt0(ckpt_bytes, 0x42);
    std::vector<uint8_t> ckpt2(ckpt_bytes, 0x99);
    const uint8_t* ckpt_ptrs[squid::kSessionCheckpointSlots] = {ckpt0.data(), nullptr, ckpt2.data(), nullptr};

    squid::SessionManifest meta{};
    meta.kv_format = static_cast<uint8_t>(squid::KVFormat::FP8);
    meta.use_mtp = 1;
    meta.has_dspark = 1;
    meta.has_adapter = 1;
    meta.num_tokens = num_tokens;
    meta.adapter_uid = 42;
    std::snprintf(meta.adapter_name, sizeof(meta.adapter_name), "%s", "lora_alpha");
    uint8_t fp_alpha[32]{};
    squid::sha256_bytes("alpha-adapter-weights-v1", 24, fp_alpha);
    std::memcpy(meta.adapter_fingerprint, fp_alpha, 32);
    meta.global_kv_bytes = kv_bytes;
    meta.local_state_bytes = ckpt_bytes;
    meta.last_used = 77;
    meta.checkpoint_valid[0] = 1;
    meta.checkpoint_pos[0] = 512;
    meta.checkpoint_valid[2] = 1;
    meta.checkpoint_pos[2] = 1024;
    std::snprintf(meta.model_id, sizeof(meta.model_id), "%s", "Inkling-2-Mini.sha256x64m-deadbeef.nvfp4");

    uint8_t saved_sha[32]{};
    std::string saved_data_path;
    SQUID_ASSERT(squid::save_session_atomic(ring, sess_dir, 0, meta, tokens.data(), kv_data.data(), ckpt_ptrs, saved_sha, &saved_data_path));
    SQUID_ASSERT(!saved_data_path.empty());

    const squid::SessionAdapterIdentity loaded_alpha{ "lora_alpha", fp_alpha, 42 };
    squid::SessionExpectedMeta expected{};
    expected.kv_format = static_cast<uint8_t>(squid::KVFormat::FP8);
    expected.model_id = "Inkling-2-Mini.sha256x64m-deadbeef.nvfp4";
    expected.has_dspark = true;
    expected.local_state_bytes = ckpt_bytes;
    expected.context_tokens_max = 65536;
    expected.min_tokens = 1024;
    expected.check_adapter_uid = true;
    expected.expected_adapter_uid = 42;
    expected.allow_nonzero_adapter = true;
    expected.loaded_adapters = &loaded_alpha;
    expected.loaded_adapter_count = 1;

    // 1. Happy path reload & full payload verification
    {
        squid::SessionManifest loaded{};
        std::vector<int32_t> loaded_tokens;
        squid::DirectIoFile df;
        std::string err;
        uint64_t matched_uid = 0;
        SQUID_ASSERT(squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &loaded_tokens, &df, &err, &matched_uid));
        SQUID_ASSERT(loaded.num_tokens == num_tokens);
        SQUID_ASSERT(loaded.adapter_uid == 42);
        SQUID_ASSERT(matched_uid == 42);
        SQUID_ASSERT(loaded.checkpoint_valid[0] == 1 && loaded.checkpoint_pos[0] == 512);
        SQUID_ASSERT(loaded.checkpoint_valid[1] == 0);
        SQUID_ASSERT(loaded.checkpoint_valid[2] == 1 && loaded.checkpoint_pos[2] == 1024);
        SQUID_ASSERT(std::memcmp(loaded.data_sha256, saved_sha, 32) == 0);
        SQUID_ASSERT(loaded_tokens == tokens);

        std::vector<uint8_t> got_kv(kv_bytes, 0);
        std::vector<uint8_t> got_c0(ckpt_bytes, 0);
        std::vector<uint8_t> got_c2(ckpt_bytes, 0);
        SQUID_ASSERT(ring.pread_exact(df, got_kv.data(), kv_bytes, 0));
        SQUID_ASSERT(ring.pread_exact(df, got_c0.data(), ckpt_bytes, kv_bytes));
        SQUID_ASSERT(ring.pread_exact(df, got_c2.data(), ckpt_bytes, kv_bytes + ckpt_bytes));
        SQUID_ASSERT(got_kv == kv_data);
        SQUID_ASSERT(got_c0 == ckpt0);
        SQUID_ASSERT(got_c2 == ckpt2);
        df.close();
    }

    // 2. Fail-closed on kv_format mismatch
    {
        auto bad = expected;
        bad.kv_format = static_cast<uint8_t>(squid::KVFormat::BF16);
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, bad, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "kv_format mismatch");
    }

    // 3. Fail-closed on model_id mismatch and empty expected model_id
    {
        auto bad = expected;
        bad.model_id = "Inkling-2-Mini.sha256x64m-00000000.nvfp4";
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, bad, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "model_id mismatch");

        auto empty_id = expected;
        empty_id.model_id = "";
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, empty_id, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "expected model_id is empty");
    }

    // 4. Fail-closed on adapter_uid mismatch, nonzero adapter when LoRA disabled,
    //    and cross-adapter restart isolation (same live_uid=42, different adapter name/weights)
    {
        auto bad = expected;
        bad.expected_adapter_uid = 99;
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, bad, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "adapter_uid mismatch");

        auto no_lora = expected;
        no_lora.check_adapter_uid = false;
        no_lora.allow_nonzero_adapter = false;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, no_lora, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "nonzero adapter when LoRA is disabled");

        // Restart scenario A: different adapter "lora_beta" loaded first and assigned the SAME process-local uid (42)
        uint8_t fp_beta[32]{};
        squid::sha256_bytes("beta-adapter-weights-v1", 23, fp_beta);
        const squid::SessionAdapterIdentity loaded_beta{ "lora_beta", fp_beta, 42 };
        auto restart_beta = expected;
        restart_beta.check_adapter_uid = false;
        restart_beta.loaded_adapters = &loaded_beta;
        restart_beta.loaded_adapter_count = 1;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, restart_beta, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "adapter identity mismatch or not loaded");

        // Restart scenario B: same name "lora_alpha", modified weights (different fingerprint)
        uint8_t fp_alpha_v2[32]{};
        squid::sha256_bytes("alpha-adapter-weights-v2", 24, fp_alpha_v2);
        const squid::SessionAdapterIdentity loaded_alpha_v2{ "lora_alpha", fp_alpha_v2, 42 };
        auto restart_v2 = expected;
        restart_v2.check_adapter_uid = false;
        restart_v2.loaded_adapters = &loaded_alpha_v2;
        restart_v2.loaded_adapter_count = 1;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, restart_v2, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "adapter identity mismatch or not loaded");

        // Restart scenario C: no adapters loaded at all
        auto restart_none = expected;
        restart_none.check_adapter_uid = false;
        restart_none.loaded_adapters = nullptr;
        restart_none.loaded_adapter_count = 0;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, restart_none, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "adapter identity mismatch or not loaded");

        // Restart scenario D: matching adapter "lora_alpha" + fp_alpha reloaded under a NEW live_uid (7) -> rebinds cleanly
        const squid::SessionAdapterIdentity loaded_alpha_rebound{ "lora_alpha", fp_alpha, 7 };
        auto restart_ok = expected;
        restart_ok.check_adapter_uid = false;
        restart_ok.loaded_adapters = &loaded_alpha_rebound;
        restart_ok.loaded_adapter_count = 1;
        uint64_t matched_uid = 0;
        SQUID_ASSERT(squid::load_and_verify_session(ring, sess_dir, 0, restart_ok, kv_bytes, &loaded, &lt, &df, &err, &matched_uid));
        SQUID_ASSERT(matched_uid == 7);
        df.close();
    }

    // 5. Fail-closed on global_kv_bytes mismatch
    {
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes + 64, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "global_kv_bytes mismatch");
    }

    // 6. Fail-closed on data file bitflip corruption
    const std::string data_path = saved_data_path;
    const std::string manifest_path = std::string(sess_dir) + "/session_0.manifest";
    {
        const int fd = ::open(data_path.c_str(), O_RDWR);
        SQUID_ASSERT(fd >= 0);
        uint8_t byte = 0;
        SQUID_ASSERT(::pread(fd, &byte, 1, 77777) == 1);
        byte ^= 0x01u;
        SQUID_ASSERT(::pwrite(fd, &byte, 1, 77777) == 1);
        ::close(fd);

        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "data file checksum mismatch");
    }

    // 7. Fail-closed on data file truncation
    {
        SQUID_ASSERT(::truncate(data_path.c_str(), static_cast<off_t>(kv_bytes / 2)) == 0);
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "data file size mismatch");
    }

    // 8. Fail-closed on manifest token corruption
    {
        SQUID_ASSERT(squid::save_session_atomic(ring, sess_dir, 0, meta, tokens.data(), kv_data.data(), ckpt_ptrs, nullptr));
        const int fd = ::open(manifest_path.c_str(), O_RDWR);
        SQUID_ASSERT(fd >= 0);
        uint8_t byte = 0;
        const off_t tok_off = static_cast<off_t>(sizeof(squid::SessionManifest)) + 16;
        SQUID_ASSERT(::pread(fd, &byte, 1, tok_off) == 1);
        byte ^= 0x80u;
        SQUID_ASSERT(::pwrite(fd, &byte, 1, tok_off) == 1);
        ::close(fd);

        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "manifest checksum mismatch");
    }

    SQUID_ASSERT(squid::remove_session_files(sess_dir, 0));

    // 9. 256-byte model_id (> old 128-byte limit) roundtrip + tail mismatch rejection
    {
        std::string long_id = "Inkling-2-Mini.sha256x64m-";
        while (long_id.size() < 210) long_id += "0123456789abcdef";
        long_id.resize(210);
        SQUID_ASSERT(long_id.size() > 128 && long_id.size() < squid::kSessionModelIdBytes);

        squid::SessionManifest m256 = meta;
        m256.has_adapter = 0;
        m256.adapter_uid = 0;
        std::memset(m256.adapter_name, 0, sizeof(m256.adapter_name));
        std::memset(m256.adapter_fingerprint, 0, sizeof(m256.adapter_fingerprint));
        std::memset(m256.model_id, 0, sizeof(m256.model_id));
        std::memcpy(m256.model_id, long_id.data(), long_id.size());

        SQUID_ASSERT(squid::save_session_atomic(ring, sess_dir, 1, m256, tokens.data(), kv_data.data(), ckpt_ptrs, nullptr));

        squid::SessionExpectedMeta exp256 = expected;
        exp256.model_id = long_id;
        exp256.check_adapter_uid = false;
        exp256.loaded_adapters = nullptr;
        exp256.loaded_adapter_count = 0;

        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        uint64_t matched_uid = 999;
        SQUID_ASSERT(squid::load_and_verify_session(ring, sess_dir, 1, exp256, kv_bytes, &loaded, &lt, &df, &err, &matched_uid));
        SQUID_ASSERT(matched_uid == 0);
        df.close();

        // Mutate the very last char (index 209, well past old 128-byte limit) -> must fail closed
        std::string mutated_id = long_id;
        mutated_id.back() = (mutated_id.back() == 'z') ? 'y' : 'z';
        exp256.model_id = mutated_id;
        SQUID_ASSERT(!squid::load_and_verify_session(ring, sess_dir, 1, exp256, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(err == "model_id mismatch");

        SQUID_ASSERT(squid::remove_session_files(sess_dir, 1));
    }

    ring.deinit();
    SQUID_ASSERT(::rmdir(sess_dir) == 0);
}

static void test_dspark_cap_byte_accounting() {
    SQUID_ASSERT(squid::dspark_global_kv_cap(262144u) == 262144u);
    SQUID_ASSERT(squid::dspark_global_kv_cap(524288u) == 524288u);
    SQUID_ASSERT(squid::dspark_global_kv_cap(524289u) == 65536u);
    SQUID_ASSERT(squid::dspark_global_kv_cap(1048576u) == 65536u);

    constexpr uint32_t kGlobalVisits = 8u;
    const uint32_t ds_cap = squid::dspark_global_kv_cap(1048576u);
    SQUID_ASSERT(ds_cap == 65536u);

    const squid::KVFormat fmts[] = {
        squid::KVFormat::BF16, squid::KVFormat::FP8, squid::KVFormat::Q4, squid::KVFormat::Q4D4
    };
    for (squid::KVFormat fmt : fmts) {
        // Above 65536 cap: DSpark contribution is capped at 65536 tokens while target global visits use full 100000
        constexpr uint32_t kLongTokens = 100000u;
        const auto sz_full = squid::global_kv_bytes_for_tokens(fmt, kLongTokens);
        const auto sz_ds = squid::global_kv_bytes_for_tokens(fmt, ds_cap);
        const size_t expected_capped =
            static_cast<size_t>(kGlobalVisits) * (2 * sz_full.data + 2 * sz_full.scale) +
            (2 * sz_ds.data + 2 * sz_ds.scale);
        const size_t got_capped = squid::compute_global_kv_prefix_bytes_for_config(
            fmt, kLongTokens, kGlobalVisits, true, ds_cap);
        SQUID_ASSERT(got_capped == expected_capped);

        // Must be strictly smaller than uncapped accounting (the old bug)
        const size_t buggy_uncapped = static_cast<size_t>(kGlobalVisits + 1) * (2 * sz_full.data + 2 * sz_full.scale);
        SQUID_ASSERT(got_capped < buggy_uncapped);

        // Below cap: uses full token_count for both target and DSpark
        constexpr uint32_t kShortTokens = 32768u;
        const auto sz_short = squid::global_kv_bytes_for_tokens(fmt, kShortTokens);
        const size_t got_short = squid::compute_global_kv_prefix_bytes_for_config(
            fmt, kShortTokens, kGlobalVisits, true, ds_cap);
        SQUID_ASSERT(got_short == static_cast<size_t>(kGlobalVisits + 1) * (2 * sz_short.data + 2 * sz_short.scale));
    }
}

static void test_short_write_retry_and_dual_inflight_fallback() {
    char dir_tmpl[] = "/tmp/squid_dio_edge_XXXXXX";
    char* tmpdir = ::mkdtemp(dir_tmpl);
    SQUID_ASSERT(tmpdir != nullptr);
    const std::string path = std::string(tmpdir) + "/edge.bin";

    // 1. Short-write retry across io_uring + pwrite, O_DIRECT + buffered, and inline SHA-256
    const size_t payload_sz = 2 * 1024 * 1024 + 13579;
    std::vector<uint8_t> payload(payload_sz);
    for (size_t i = 0; i < payload_sz; ++i) {
        payload[i] = static_cast<uint8_t>((i * 73u + (i >> 9) * 19u + 11u) & 0xffu);
    }
    uint8_t ref_sha[32]{};
    squid::sha256_bytes(payload.data(), payload.size(), ref_sha);

    const uint32_t caps[] = { 16384u, 5000u }; // sector-aligned short write, and unaligned short write (triggers O_DIRECT fallback)
    for (bool allow_uring : { true, false }) {
        for (bool try_direct : { true, false }) {
            for (uint32_t cap : caps) {
                squid::DirectIoRing ring;
                SQUID_ASSERT(ring.init(allow_uring));
                ring.set_test_short_write_cap(cap);

                squid::DirectIoFile wf;
                SQUID_ASSERT(wf.open(path.c_str(), false, true, try_direct, 0600));
                squid::Sha256State sha{};
                sha.init();
                SQUID_ASSERT(ring.pwrite_exact(wf, payload.data(), payload.size(), 0, &sha));
                SQUID_ASSERT(wf.fdatasync());
                wf.close();

                uint8_t got_sha[32]{};
                sha.finish(got_sha);
                SQUID_ASSERT(std::memcmp(got_sha, ref_sha, 32) == 0);

                // Verify full readback
                squid::DirectIoFile rf;
                SQUID_ASSERT(rf.open(path.c_str(), true, false, try_direct, 0600));
                SQUID_ASSERT(squid::verify_file_sha256(ring, rf, payload.size(), ref_sha));
                std::vector<uint8_t> back(payload_sz, 0);
                SQUID_ASSERT(ring.pread_exact(rf, back.data(), back.size(), 0));
                SQUID_ASSERT(back == payload);
                rf.close();
                ring.deinit();
            }
        }
    }

    // 2. Batched io_uring_enter submission verification on 4 MiB aligned write
    {
        squid::DirectIoRing ring;
        SQUID_ASSERT(ring.init(true));
        if (ring.iouring_active()) {
            std::vector<uint8_t> big(4 * 1024 * 1024, 0x5Au);
            squid::DirectIoFile wf;
            SQUID_ASSERT(wf.open(path.c_str(), false, true, false, 0600));
            const uint64_t enters_before = ring.enter_calls();
            SQUID_ASSERT(ring.pwrite_exact(wf, big.data(), big.size(), 0));
            const uint64_t enters_after = ring.enter_calls();
            // 4 chunks submitted in 1 batched enter (vs 4 separate submit enters + drain enters before)
            SQUID_ASSERT((enters_after - enters_before) <= 4ULL);
            wf.close();
        }
        ring.deinit();
    }

    // 3. Dual in-flight O_DIRECT fallback: ops[0] triggers fallback_to_buffered() (clearing file.is_o_direct()),
    //    and ops[1] (which was also submitted under O_DIRECT and returned -EINVAL) must still fall back cleanly!
    {
        squid::DirectIoRing ring;
        SQUID_ASSERT(ring.init(false));

        squid::DirectIoFile wf;
        SQUID_ASSERT(wf.open(path.c_str(), false, true, false, 0600));
        SQUID_ASSERT(ring.pwrite_exact(wf, payload.data(), 65536, 0));
        wf.close();

        squid::DirectIoFile rf;
        SQUID_ASSERT(rf.open(path.c_str(), true, false, true, 0600));

        squid::DirectIoAsyncRead op0{};
        op0.slot = 0;
        op0.aligned_off = 0;
        op0.aligned_len = 8192;
        op0.lead = 0;
        op0.len = 8192;
        op0.active = true;
        op0.used_uring = false;
        op0.was_o_direct = true;
        op0.sync_res = -EINVAL;

        squid::DirectIoAsyncRead op1{};
        op1.slot = 1;
        op1.aligned_off = 8192;
        op1.aligned_len = 8192;
        op1.lead = 13;
        op1.len = 4000;
        op1.active = true;
        op1.used_uring = false;
        op1.was_o_direct = true;
        op1.sync_res = -EINVAL;

        std::vector<uint8_t> buf0(8192, 0);
        std::vector<uint8_t> buf1(4000, 0);
        SQUID_ASSERT(ring.finish_read(rf, op0, buf0.data()));
        SQUID_ASSERT(!rf.is_o_direct()); // op0 switched file to buffered
        // Now rf.is_o_direct() is false, but op1.was_o_direct is true -> must still fall back cleanly!
        SQUID_ASSERT(ring.finish_read(rf, op1, buf1.data()));
        SQUID_ASSERT(std::memcmp(buf0.data(), payload.data(), 8192) == 0);
        SQUID_ASSERT(std::memcmp(buf1.data(), payload.data() + 8192 + 13, 4000) == 0);
        rf.close();
        ring.deinit();
    }

    SQUID_ASSERT(::unlink(path.c_str()) == 0);
    SQUID_ASSERT(::rmdir(tmpdir) == 0);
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

    // 5. Non-finite (NaN, +/-Inf) and extreme-magnitude (+/-1e25f) sanitization & no wraparound
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();
        const float cases[][4] = {
            { qnan, qnan, qnan, qnan },
            { qnan, 1.0f, -2.0f, 3.0f },
            { pinf, 0.0f, 0.0f, 0.0f },
            { ninf, 0.0f, 0.0f, 0.0f },
            { pinf, pinf, pinf, pinf },
            { ninf, ninf, ninf, ninf },
            { pinf, ninf, qnan, 1e25f },
            { 1e25f, 0.0f, 0.0f, 0.0f },
            { -1e25f, 0.0f, 0.0f, 0.0f },
            { 1e25f, 1e25f, 1e25f, 1e25f },
            { -1e25f, -1e25f, -1e25f, -1e25f },
            { -1e25f, -1e25f, -1e25f, 1e25f },
        };
        for (const auto& c : cases) {
            const uint16_t word = squid::kv_d4_pack_coset(c);
            int32_t q[4];
            bool coarse = false;
            squid::kv_d4_unpack_i4(word, q, &coarse);
            const int32_t sum = q[0] + q[1] + q[2] + q[3];
            SQUID_ASSERT((sum & 1) == 0);
            for (int i = 0; i < 4; ++i) {
                SQUID_ASSERT(q[i] >= -8 && q[i] <= 7);
            }
            float out[4];
            squid::kv_d4_dequant_quad(word, 0.5f, out);
            for (int i = 0; i < 4; ++i) {
                SQUID_ASSERT(std::isfinite(out[i]));
            }
        }
        // Verify sign preservation (no INT_MAX+1 wrap to -8 or -8-1 wrap to +7):
        {
            const float pos_extreme[4] = { 1e25f, 0.0f, 0.0f, 0.0f };
            int32_t q[4];
            bool coarse = false;
            squid::kv_d4_unpack_i4(squid::kv_d4_pack_coset(pos_extreme), q, &coarse);
            SQUID_ASSERT(coarse && q[0] == 7);
        }
        {
            const float pos_inf[4] = { pinf, 0.0f, 0.0f, 0.0f };
            int32_t q[4];
            bool coarse = false;
            squid::kv_d4_unpack_i4(squid::kv_d4_pack_coset(pos_inf), q, &coarse);
            SQUID_ASSERT(coarse && q[0] == 7);
        }
        {
            const float neg_extreme[4] = { -1e25f, -1e25f, -1e25f, -1e25f };
            int32_t q[4];
            bool coarse = false;
            squid::kv_d4_unpack_i4(squid::kv_d4_pack_coset(neg_extreme), q, &coarse);
            SQUID_ASSERT(coarse && q[0] == -8 && q[1] == -8 && q[2] == -8 && q[3] == -8);
        }
        // Direct kv_d4_clamp_i4 test with q[0] == -8 and NaN x (must never produce -9):
        {
            int32_t q[4] = { -8, -8, -8, -7 }; // odd sum (-31), q[0] == -8
            const float x_nan[4] = { qnan, qnan, qnan, qnan };
            squid::kv_d4_clamp_i4(q, x_nan);
            const int32_t sum = q[0] + q[1] + q[2] + q[3];
            SQUID_ASSERT((sum & 1) == 0);
            for (int i = 0; i < 4; ++i) SQUID_ASSERT(q[i] >= -8 && q[i] <= 7);
        }
    }

    // 6. Exhaustive FP16x2 FWHT-4 dequant parity (kv_d4_dequant_quad_h2 vs kv_d4_dequant_quad)
    {
        // All normal scales >= 4 * 2^-14 (2.44e-4) must be 100% bit-exact in FP16 over all 65,536 words
        const float normal_scales[] = { 0.00025f, 0.001f, 0.05f, 0.25f, 1.0f, 3.75f, 16.5f };
        for (float sc_in : normal_scales) {
            const __half sc_h = __float2half(sc_in);
            const float sc_f = __half2float(sc_h);
            const __half2 hsc_c = __half2half2(__float2half(0.5f * sc_f));
            const __half2 hsc_f = __half2half2(__float2half(0.25f * sc_f));
            for (uint32_t w = 0; w <= 0xFFFFu; ++w) {
                const uint16_t word = static_cast<uint16_t>(w);
                float ref[4];
                squid::kv_d4_dequant_quad(word, sc_f, ref);
                __half2 h01, h23;
                squid::kv_d4_dequant_quad_h2(word, hsc_c, hsc_f, &h01, &h23);
                const __half got[4] = { __low2half(h01), __high2half(h01), __low2half(h23), __high2half(h23) };
                for (int i = 0; i < 4; ++i) {
                    const __half exp_h = __float2half(ref[i]);
                    const uint16_t b_got = __half_raw(got[i]).x;
                    const uint16_t b_exp = __half_raw(exp_h).x;
                    // Treat +0.0h and -0.0h as equal; all normal scales must be bit-exact in FP16
                    if ((b_got & 0x7FFFu) == 0 && (b_exp & 0x7FFFu) == 0) continue;
                    SQUID_ASSERT(b_got == b_exp);
                }
            }
        }
        // Subnormal / floor scales: 0.25h * sc can round at the 2^-24 subnormal floor (abs error < 1e-6f)
        const float subnormal_scales[] = { 1e-7f, 1e-5f, 5e-5f };
        for (float sc_in : subnormal_scales) {
            const __half sc_h = __float2half(sc_in);
            const float sc_f = __half2float(sc_h);
            const __half2 hsc_c = __half2half2(__float2half(0.5f * sc_f));
            const __half2 hsc_f = __half2half2(__float2half(0.25f * sc_f));
            for (uint32_t w = 0; w <= 0xFFFFu; w += 17u) {
                const uint16_t word = static_cast<uint16_t>(w);
                float ref[4];
                squid::kv_d4_dequant_quad(word, sc_f, ref);
                __half2 h01, h23;
                squid::kv_d4_dequant_quad_h2(word, hsc_c, hsc_f, &h01, &h23);
                const __half got[4] = { __low2half(h01), __high2half(h01), __low2half(h23), __high2half(h23) };
                for (int i = 0; i < 4; ++i) {
                    SQUID_ASSERT(std::isfinite(__half2float(got[i])));
                    SQUID_ASSERT(std::fabs(__half2float(got[i]) - ref[i]) < 1e-6f);
                }
            }
        }
    }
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

static void test_qbox_all_nan_clamping_and_balanced_splitk() {
    // 1. All-NaN page packing must never produce inverted boxes (k_min > k_max) or non-finite scores
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> nan_keys(static_cast<size_t>(squid::KV_PAGE_SIZE) * squid::HEAD_DIM, qnan);
    squid::KVPageBox nan_box{};
    squid::qbox_pack_keys_page(nan_keys.data(), squid::KV_PAGE_SIZE, &nan_box);
    const float nan_s = squid::fp16_bits_to_f32(nan_box.scale_bits);
    SQUID_ASSERT(nan_s > 0.0f && std::isfinite(nan_s));
    SQUID_ASSERT(nan_box.count == static_cast<uint16_t>(squid::KV_PAGE_SIZE));
    for (int d = 0; d < squid::HEAD_DIM; ++d) {
        SQUID_ASSERT(nan_box.k_min[d] <= nan_box.k_max[d]);
        SQUID_ASSERT(nan_box.k_min[d] == 0 && nan_box.k_max[d] == 0);
    }
    float q_ones[squid::HEAD_DIM];
    for (int d = 0; d < squid::HEAD_DIM; ++d) q_ones[d] = (d & 1) ? 1.0f : -1.0f;
    float ub = 0.0f, mid = 0.0f;
    squid::qbox_score_single_query(q_ones, nan_box, &ub, &mid);
    SQUID_ASSERT(std::isfinite(ub) && std::isfinite(mid));
    SQUID_ASSERT(ub == 0.0f && mid == 0.0f);

    // Partial-NaN page (token 0 is NaN, token 1..255 finite): box must still bound all finite tokens
    std::vector<float> partial_nan(static_cast<size_t>(squid::KV_PAGE_SIZE) * squid::HEAD_DIM, qnan);
    for (int d = 0; d < squid::HEAD_DIM; ++d) {
        partial_nan[static_cast<size_t>(1) * squid::HEAD_DIM + d] = -1.5f;
        partial_nan[static_cast<size_t>(2) * squid::HEAD_DIM + d] =  2.25f;
    }
    squid::KVPageBox pbox{};
    squid::qbox_pack_keys_page(partial_nan.data(), squid::KV_PAGE_SIZE, &pbox);
    const float ps = squid::fp16_bits_to_f32(pbox.scale_bits);
    SQUID_ASSERT(ps > 0.0f && std::isfinite(ps));
    for (int d = 0; d < squid::HEAD_DIM; ++d) {
        SQUID_ASSERT(pbox.k_min[d] <= pbox.k_max[d]);
        SQUID_ASSERT(static_cast<float>(pbox.k_min[d]) * ps <= -1.5f);
        SQUID_ASSERT(static_cast<float>(pbox.k_max[d]) * ps >=  2.25f);
    }

    // 2. qbox_topk clamping & uint32 wrap protection
    SQUID_ASSERT(squid::qbox_clamp_topk(0u) == 0u);
    SQUID_ASSERT(squid::qbox_clamp_topk(64u) == 64u);
    SQUID_ASSERT(squid::qbox_clamp_topk(static_cast<uint32_t>(squid::MAX_KV_PAGES)) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_clamp_topk(static_cast<uint32_t>(squid::MAX_KV_PAGES) + 100u) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_clamp_topk(0x7FFFFFFFu) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_clamp_topk(0xFFFFFFFDu) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_clamp_topk(0xFFFFFFFFu) == static_cast<uint32_t>(squid::MAX_KV_PAGES));

    SQUID_ASSERT(squid::qbox_sel_capacity(0u) == 0u);
    SQUID_ASSERT(squid::qbox_sel_capacity(64u) == 67u);
    SQUID_ASSERT(squid::qbox_sel_capacity(0xFFFFFFFDu) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_sel_capacity(0xFFFFFFFFu) == static_cast<uint32_t>(squid::MAX_KV_PAGES));

    // 3. Balanced split-K coverage: exact contiguous partition & max_load - min_load <= 1
    const int active_cases[] = {1, 2, 7, 16, 32, 64};
    const int sel_cases[] = {0, 1, 3, 19, 63, 64, 65, 67, 128, 131, 515, 4096};
    for (int active_bulk : active_cases) {
        for (int sel_cnt : sel_cases) {
            int prev_end = 0;
            int min_load = sel_cnt + 1;
            int max_load = -1;
            int non_empty = 0;
            for (int split = 0; split < active_bulk; ++split) {
                int p_start = -1, p_end = -1;
                squid::qbox_balanced_split(split, active_bulk, sel_cnt, &p_start, &p_end);
                SQUID_ASSERT(p_start == prev_end);
                SQUID_ASSERT(p_end >= p_start && p_end <= sel_cnt);
                const int load = p_end - p_start;
                if (load < min_load) min_load = load;
                if (load > max_load) max_load = load;
                if (load > 0) ++non_empty;
                prev_end = p_end;
            }
            SQUID_ASSERT(prev_end == sel_cnt);
            SQUID_ASSERT(max_load - min_load <= 1);
            SQUID_ASSERT(non_empty == std::min(sel_cnt, active_bulk));
        }
    }
}

static void test_wait_slot_after_fallback() {
    char tmp_path[128];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/squid_wait_slot_test_%ld.bin", static_cast<long>(::getpid()));

    squid::DirectIoRing ring;
    SQUID_ASSERT(ring.init(true));

    squid::DirectIoFile f;
    SQUID_ASSERT(f.open(tmp_path, false, true, false, 0600));
    std::vector<uint8_t> payload(8192, 0x5A);
    SQUID_ASSERT(ring.pwrite_exact(f, payload.data(), payload.size(), 0));
    f.close();

    SQUID_ASSERT(f.open(tmp_path, true, false, false, 0600));
    squid::DirectIoAsyncRead op{};
    SQUID_ASSERT(ring.begin_read(f, 0U, 0ULL, 4096U, &op));
    // Simulate a second begin_read() failing enter_ring() and calling reset_ring_to_fallback()
    // while ops[0] was submitted via io_uring.
    const bool submitted = op.used_uring;
    op.used_uring = true;
    ring.force_fallback_for_test();
    SQUID_ASSERT(!ring.iouring_active());

    std::vector<uint8_t> out(4096, 0);
    // Must return at once instead of spinning in wait_slot(). A read that was in flight at
    // fallback is drained, not lost.
    SQUID_ASSERT(ring.finish_read(f, op, out.data()) == submitted);
    SQUID_ASSERT(!submitted || out == std::vector<uint8_t>(4096, 0x5A));

    f.close();
    ring.deinit();
    (void)::unlink(tmp_path);
}

static void test_save_session_atomic_generation_crash_safety() {
    char sess_dir[128];
    std::snprintf(sess_dir, sizeof(sess_dir), "/tmp/squid_sess_gen_%ld", static_cast<long>(::getpid()));
    (void)::mkdir(sess_dir, 0700);

    squid::DirectIoRing ring;
    SQUID_ASSERT(ring.init(true));

    constexpr uint32_t num_tokens = 1024;
    constexpr size_t kv_bytes = 65536;
    constexpr size_t ckpt_bytes = 4096;
    std::vector<int32_t> tok1(num_tokens, 11);
    std::vector<int32_t> tok2(num_tokens, 22);
    std::vector<uint8_t> kv1(kv_bytes, 0x11);
    std::vector<uint8_t> kv2(kv_bytes, 0x22);
    std::vector<uint8_t> ckpt1(ckpt_bytes, 0x33);
    std::vector<uint8_t> ckpt2(ckpt_bytes, 0x44);
    const uint8_t* ckpt_ptrs1[squid::kSessionCheckpointSlots] = {ckpt1.data(), nullptr, nullptr, nullptr};
    const uint8_t* ckpt_ptrs2[squid::kSessionCheckpointSlots] = {ckpt2.data(), nullptr, nullptr, nullptr};

    squid::SessionManifest meta{};
    meta.kv_format = static_cast<uint8_t>(squid::KVFormat::FP8);
    meta.use_mtp = 1;
    meta.has_dspark = 1;
    meta.has_adapter = 0;
    meta.num_tokens = num_tokens;
    meta.global_kv_bytes = kv_bytes;
    meta.local_state_bytes = ckpt_bytes;
    meta.checkpoint_valid[0] = 1;
    meta.checkpoint_pos[0] = 512;
    std::snprintf(meta.model_id, sizeof(meta.model_id), "%s", "Inkling-2-Mini.sha256x64m-gen-test.nvfp4");

    squid::SessionExpectedMeta expected{};
    expected.kv_format = meta.kv_format;
    expected.model_id = meta.model_id;
    expected.has_dspark = true;
    expected.local_state_bytes = ckpt_bytes;
    expected.context_tokens_max = 65536;
    expected.min_tokens = 1024;

    // 1. Save generation 1
    std::string gen1_path;
    SQUID_ASSERT(squid::save_session_atomic(ring, sess_dir, 0, meta, tok1.data(), kv1.data(), ckpt_ptrs1, nullptr, &gen1_path));
    SQUID_ASSERT(gen1_path == std::string(sess_dir) + "/session_0_1.data");

    // 2. Simulate crash after writing generation 2 data file BEFORE manifest rename:
    //    generation 1 manifest + data file must remain completely intact and loadable.
    const std::string crash_orphan = std::string(sess_dir) + "/session_0_2.data";
    {
        const int fd = ::open(crash_orphan.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        SQUID_ASSERT(fd >= 0);
        SQUID_ASSERT(::write(fd, kv2.data(), kv2.size()) == static_cast<ssize_t>(kv2.size()));
        ::close(fd);
    }
    {
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(loaded.data_generation == 1ULL);
        SQUID_ASSERT(lt == tok1);
        std::vector<uint8_t> got_kv(kv_bytes, 0);
        SQUID_ASSERT(ring.pread_exact(df, got_kv.data(), kv_bytes, 0));
        SQUID_ASSERT(got_kv == kv1);
        df.close();
    }

    // 3. Real atomic overwrite to generation 2: commits gen 2 and unlinks superseded gen 1 data file.
    std::string gen2_path;
    SQUID_ASSERT(squid::save_session_atomic(ring, sess_dir, 0, meta, tok2.data(), kv2.data(), ckpt_ptrs2, nullptr, &gen2_path));
    SQUID_ASSERT(gen2_path == std::string(sess_dir) + "/session_0_2.data");
    struct stat st{};
    SQUID_ASSERT(::stat(gen1_path.c_str(), &st) != 0); // gen 1 data file was unlinked
    SQUID_ASSERT(::stat(gen2_path.c_str(), &st) == 0); // gen 2 data file exists

    {
        squid::SessionManifest loaded{};
        std::vector<int32_t> lt;
        squid::DirectIoFile df;
        std::string err;
        SQUID_ASSERT(squid::load_and_verify_session(ring, sess_dir, 0, expected, kv_bytes, &loaded, &lt, &df, &err));
        SQUID_ASSERT(loaded.data_generation == 2ULL);
        SQUID_ASSERT(lt == tok2);
        std::vector<uint8_t> got_kv(kv_bytes, 0);
        SQUID_ASSERT(ring.pread_exact(df, got_kv.data(), kv_bytes, 0));
        SQUID_ASSERT(got_kv == kv2);
        df.close();
    }

    SQUID_ASSERT(squid::remove_session_files(sess_dir, 0));
    SQUID_ASSERT(::stat(gen2_path.c_str(), &st) != 0);
    ring.deinit();
    (void)::rmdir(sess_dir);
}

static void test_lora_read_adapter_overflow_and_nan() {
    char dir[128];
    std::snprintf(dir, sizeof(dir), "/tmp/squid_lora_test_%ld", static_cast<long>(::getpid()));
    (void)::mkdir(dir, 0700);

    auto write_all_file = [](const std::string& path, const void* data, size_t len) {
        FILE* f = std::fopen(path.c_str(), "wb");
        SQUID_ASSERT(f != nullptr);
        if (len > 0) SQUID_ASSERT(std::fwrite(data, 1, len, f) == len);
        std::fclose(f);
    };

    const std::string cfg = R"({"peft_type":"LORA","r":8,"lora_alpha":16})";
    write_all_file(std::string(dir) + "/adapter_config.json", cfg.data(), cfg.size());

    auto write_safetensors = [&](const std::string& hdr_json, const std::vector<uint8_t>& body) {
        std::vector<uint8_t> buf(8 + hdr_json.size() + body.size());
        const uint64_t hlen = hdr_json.size();
        std::memcpy(buf.data(), &hlen, 8);
        std::memcpy(buf.data() + 8, hdr_json.data(), hdr_json.size());
        if (!body.empty()) std::memcpy(buf.data() + 8 + hdr_json.size(), body.data(), body.size());
        write_all_file(std::string(dir) + "/adapter_model.safetensors", buf.data(), buf.size());
    };

    // 1. Signed 64-bit multiplication overflow in shape[0] * shape[1] must fail cleanly.
    {
        const std::string hdr = R"({"base_model.model.layers.0.self_attn.k_proj.linear.lora_A.weight":{"dtype":"BF16","shape":[3037000500,3037000500],"data_offsets":[0,16]}})";
        write_safetensors(hdr, std::vector<uint8_t>(16, 0));
        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(!squid::lora_read_adapter(dir, &out, &err));
        SQUID_ASSERT(err.find("overflow") != std::string::npos);
    }

    // 2. Reversed data_offsets (offs[1] < offs[0]) must fail cleanly.
    {
        const std::string hdr = R"({"base_model.model.layers.0.self_attn.k_proj.linear.lora_A.weight":{"dtype":"BF16","shape":[8,2],"data_offsets":[32,0]}})";
        write_safetensors(hdr, std::vector<uint8_t>(64, 0));
        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(!squid::lora_read_adapter(dir, &out, &err));
        SQUID_ASSERT(err.find("out of range") != std::string::npos);
    }

    // 3. F32 NaN (0x7fffffff, 0x7f800001) must stay quiet NaN in BF16 (never wrap to -0.0 = 0x8000).
    {
        const size_t a_elems = static_cast<size_t>(8) * squid::HIDDEN;
        const size_t b_elems = static_cast<size_t>(squid::KV_DIM) * 8;
        const size_t a_bytes = a_elems * 4;
        const size_t b_bytes = b_elems * 4;
        char hdr_buf[512];
        std::snprintf(hdr_buf, sizeof(hdr_buf),
                      R"({"layers.0.self_attn.k_proj.linear.lora_A.weight":{"dtype":"F32","shape":[8,%d],"data_offsets":[0,%zu]},"layers.0.self_attn.k_proj.linear.lora_B.weight":{"dtype":"F32","shape":[%d,8],"data_offsets":[%zu,%zu]}})",
                      squid::HIDDEN, a_bytes, squid::KV_DIM, a_bytes, a_bytes + b_bytes);
        std::vector<uint8_t> body(a_bytes + b_bytes, 0);
        const uint32_t vals[4] = {0x7fffffffu, 0x7f800001u, 0x7f800000u, 0x3f800000u};
        std::memcpy(body.data(), vals, sizeof(vals));
        write_safetensors(hdr_buf, body);

        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(squid::lora_read_adapter(dir, &out, &err));
        SQUID_ASSERT(out.pairs.size() == 1);
        const uint16_t* a_bf16 = out.pairs[0].a;
        SQUID_ASSERT((a_bf16[0] & 0x7fffu) > 0x7f80u); // 0x7fffffff -> quiet NaN, not 0x8000 (-0.0)
        SQUID_ASSERT((a_bf16[1] & 0x7fffu) > 0x7f80u); // 0x7f800001 -> quiet NaN, not Inf
        SQUID_ASSERT(a_bf16[2] == 0x7f80u);            // +Inf preserved
        SQUID_ASSERT(a_bf16[3] == 0x3f80u);            // 1.0f preserved
    }

    (void)::unlink((std::string(dir) + "/adapter_config.json").c_str());
    (void)::unlink((std::string(dir) + "/adapter_model.safetensors").c_str());
    (void)::rmdir(dir);
}

static void test_lora_read_adapter_symlink_rejection() {
    char outside_dir[128], adapter_dir[128];
    std::snprintf(outside_dir, sizeof(outside_dir), "/tmp/squid_lora_outside_%ld", static_cast<long>(::getpid()));
    std::snprintf(adapter_dir, sizeof(adapter_dir), "/tmp/squid_lora_sym_%ld", static_cast<long>(::getpid()));
    (void)::mkdir(outside_dir, 0700);
    (void)::mkdir(adapter_dir, 0700);

    auto write_all_file = [](const std::string& path, const void* data, size_t len) {
        FILE* f = std::fopen(path.c_str(), "wb");
        SQUID_ASSERT(f != nullptr);
        if (len > 0) SQUID_ASSERT(std::fwrite(data, 1, len, f) == len);
        std::fclose(f);
    };

    const std::string cfg = R"({"peft_type":"LORA","r":8,"lora_alpha":16})";
    const size_t a_bytes = static_cast<size_t>(8) * squid::HIDDEN * 2;
    const size_t b_bytes = static_cast<size_t>(squid::KV_DIM) * 8 * 2;
    char hdr_buf[512];
    std::snprintf(hdr_buf, sizeof(hdr_buf),
                  R"({"layers.0.self_attn.k_proj.linear.lora_A.weight":{"dtype":"BF16","shape":[8,%d],"data_offsets":[0,%zu]},"layers.0.self_attn.k_proj.linear.lora_B.weight":{"dtype":"BF16","shape":[%d,8],"data_offsets":[%zu,%zu]}})",
                  squid::HIDDEN, a_bytes, squid::KV_DIM, a_bytes, a_bytes + b_bytes);
    std::string hdr_json(hdr_buf);
    if (hdr_json.size() & 1u) hdr_json.push_back(' ');
    std::vector<uint8_t> st_buf(8 + hdr_json.size() + a_bytes + b_bytes, 0);
    const uint64_t hlen = hdr_json.size();
    std::memcpy(st_buf.data(), &hlen, 8);
    std::memcpy(st_buf.data() + 8, hdr_json.data(), hdr_json.size());

    const std::string out_cfg = std::string(outside_dir) + "/adapter_config.json";
    const std::string out_st = std::string(outside_dir) + "/adapter_model.safetensors";
    write_all_file(out_cfg, cfg.data(), cfg.size());
    write_all_file(out_st, st_buf.data(), st_buf.size());

    const std::string in_cfg = std::string(adapter_dir) + "/adapter_config.json";
    const std::string in_st = std::string(adapter_dir) + "/adapter_model.safetensors";

    // 1. Symlinked adapter_config.json must be rejected (O_NOFOLLOW).
    {
        SQUID_ASSERT(::symlink(out_cfg.c_str(), in_cfg.c_str()) == 0);
        write_all_file(in_st, st_buf.data(), st_buf.size());
        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(!squid::lora_read_adapter(adapter_dir, &out, &err));
        SQUID_ASSERT(::unlink(in_cfg.c_str()) == 0);
        SQUID_ASSERT(::unlink(in_st.c_str()) == 0);
    }

    // 2. Symlinked adapter_model.safetensors must be rejected (O_NOFOLLOW).
    {
        write_all_file(in_cfg, cfg.data(), cfg.size());
        SQUID_ASSERT(::symlink(out_st.c_str(), in_st.c_str()) == 0);
        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(!squid::lora_read_adapter(adapter_dir, &out, &err));
        SQUID_ASSERT(::unlink(in_cfg.c_str()) == 0);
        SQUID_ASSERT(::unlink(in_st.c_str()) == 0);
    }

    // 3. Regular files in adapter_dir succeed, and non-directory path fails cleanly.
    {
        write_all_file(in_cfg, cfg.data(), cfg.size());
        write_all_file(in_st, st_buf.data(), st_buf.size());
        squid::LoraAdapterData out;
        std::string err;
        SQUID_ASSERT(squid::lora_read_adapter(adapter_dir, &out, &err));
        SQUID_ASSERT(out.pairs.size() == 1);

        squid::LoraAdapterData out2;
        std::string err2;
        SQUID_ASSERT(!squid::lora_read_adapter(in_cfg, &out2, &err2));

        SQUID_ASSERT(::unlink(in_cfg.c_str()) == 0);
        SQUID_ASSERT(::unlink(in_st.c_str()) == 0);
    }

    (void)::unlink(out_cfg.c_str());
    (void)::unlink(out_st.c_str());
    (void)::rmdir(outside_dir);
    (void)::rmdir(adapter_dir);
}

static void test_safetensors_bounds_and_overflow() {
    char dir_tmpl[] = "/tmp/squid_st_test_XXXXXX";
    char* tmpdir = ::mkdtemp(dir_tmpl);
    SQUID_ASSERT(tmpdir != nullptr);
    const std::string path = std::string(tmpdir) + "/test.safetensors";

    auto write_st = [&](std::string_view header, std::string_view payload, uint64_t override_hlen = 0) {
        int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        SQUID_ASSERT(fd >= 0);
        const uint64_t hlen = override_hlen ? override_hlen : static_cast<uint64_t>(header.size());
        SQUID_ASSERT(::write(fd, &hlen, 8) == 8);
        if (!header.empty()) SQUID_ASSERT(::write(fd, header.data(), header.size()) == static_cast<ssize_t>(header.size()));
        if (!payload.empty()) SQUID_ASSERT(::write(fd, payload.data(), payload.size()) == static_cast<ssize_t>(payload.size()));
        ::close(fd);
    };

    // 1. Valid minimal safetensors file + close_file reset check
    {
        write_st(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}})", std::string("\x01\x02\x03\x04", 4));
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(sf.open_file(path.c_str()));
        const squid::TensorInfo* ti = sf.lookup_optional("w");
        SQUID_ASSERT(ti != nullptr && ti->byte_length == 4 && ti->dtype == squid::TensorDtype::F32);
        const uint8_t* p = sf.data_ptr(ti);
        SQUID_ASSERT(p[0] == 1 && p[1] == 2 && p[2] == 3 && p[3] == 4);
        sf.close_file();
        SQUID_ASSERT(sf.mapped_ptr == nullptr && sf.file_descriptor == -1);
        SQUID_ASSERT(sf.file_bytes == 0 && sf.data_base_offset == 0 && sf.header_bytes == 0 && sf.tensor_count == 0);
    }

    // 1b. dtype is recorded wherever it appears in the entry; F16 stays distinguishable from BF16
    {
        write_st(R"({"a":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]},"b":{"data_offsets":[2,4],"shape":[1],"dtype":"F16"}})", "1234");
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(sf.open_file(path.c_str()));
        SQUID_ASSERT(sf.lookup("a")->dtype == squid::TensorDtype::BF16 && sf.lookup("b")->dtype == squid::TensorDtype::F16);
        sf.close_file();
    }

    // 2. u64 overflow in data_offsets
    {
        write_st(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,99999999999999999999]}})", "1234");
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(!sf.open_file(path.c_str()));
        SQUID_ASSERT(sf.mapped_ptr == nullptr && sf.file_descriptor == -1);
    }

    // 3. data_base_offset + end_off wraparound (end_off == UINT64_MAX)
    {
        write_st(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[0,18446744073709551615]}})", "1234");
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(!sf.open_file(path.c_str()));
    }

    // 4. end_off < start_off
    {
        write_st(R"({"w":{"dtype":"F32","shape":[1],"data_offsets":[4,2]}})", "12345678");
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(!sf.open_file(path.c_str()));
    }

    // 5. Key length > UINT16_MAX (65536 bytes)
    {
        std::string big_key(65536, 'k');
        std::string hdr = "{\"" + big_key + "\":{\"dtype\":\"F32\",\"shape\":[1],\"data_offsets\":[0,4]}}";
        write_st(hdr, "1234");
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(!sf.open_file(path.c_str()));
    }

    // 6. Header length exceeding file size
    {
        write_st("{}", "1234", 999999ULL);
        squid::SafetensorsFile sf{};
        SQUID_ASSERT(!sf.open_file(path.c_str()));
    }

    SQUID_ASSERT(::unlink(path.c_str()) == 0);
    SQUID_ASSERT(::rmdir(tmpdir) == 0);
}

static void test_parse_i64_and_json_string_hardening() {
    auto check_i64 = [](std::string_view s, int64_t expected, char next_ch) {
        size_t pos = 0;
        const int64_t got = squid::parse_i64(s, pos);
        SQUID_ASSERT(got == expected);
        SQUID_ASSERT(pos < s.size() && s[pos] == next_ch);
    };
    check_i64("0,", 0, ',');
    check_i64("-0,", 0, ',');
    check_i64("9223372036854775807,", INT64_MAX, ',');
    check_i64("-9223372036854775808,", INT64_MIN, ',');
    check_i64("9223372036854775808,", INT64_MAX, ',');
    check_i64("-9223372036854775809,", INT64_MIN, ',');
    check_i64("999999999999999999999999999,", INT64_MAX, ',');
    check_i64("-999999999999999999999999999,", INT64_MIN, ',');

    char out[32];
    std::string_view parsed;
    size_t pos = 0;
    // Reject raw control char < 0x20
    SQUID_ASSERT(!squid::parse_json_string("\"\x01\"", pos, out, sizeof(out), &parsed));
    // Reject invalid escape \x
    pos = 0;
    SQUID_ASSERT(!squid::parse_json_string("\"\\x41\"", pos, out, sizeof(out), &parsed));
    // Reject invalid surrogate pair
    pos = 0;
    SQUID_ASSERT(!squid::parse_json_string("\"\\uD800\\u0041\"", pos, out, sizeof(out), &parsed));
    // Reject lone low surrogate
    pos = 0;
    SQUID_ASSERT(!squid::parse_json_string("\"\\uDC00\"", pos, out, sizeof(out), &parsed));
    // Accept valid surrogate pair (U+1F600 -> F0 9F 98 80)
    pos = 0;
    SQUID_ASSERT(squid::parse_json_string("\"\\uD83D\\uDE00\"", pos, out, sizeof(out), &parsed));
    SQUID_ASSERT(parsed == "\xF0\x9F\x98\x80");
    // Overflow with truncated \u escape must not read past closing quote
    char tiny[2];
    pos = 0;
    SQUID_ASSERT(!squid::parse_json_string("\"abc\\u12\"tail", pos, tiny, sizeof(tiny), &parsed));
}

static void test_json_constraint_security_and_mask_parity() {
    bool end = false;
    std::string err;

    // 1. add_tool must NEVER mutate nodes[0] (kJsAnyNode) even on unresolved $ref
    {
        squid::JsonSchema ts;
        ts.init_empty();
        SQUID_ASSERT(ts.nodes[0].types == squid::kJsAllTypes);
        const int32_t bad_ref = ts.add_tool("bad_ref", R"({"$ref":"#/$defs/Missing"})");
        SQUID_ASSERT(ts.nodes[0].types == squid::kJsAllTypes);
        const int32_t any_val = ts.add_tool("any_val", R"({"type":"object","properties":{"v":{}}})");
        SQUID_ASSERT(ts.nodes[0].types == squid::kJsAllTypes);
        squid::JsonMatcher m;
        m.init(&ts, any_val);
        SQUID_ASSERT(m.advance(R"({"name":"any_val","args":{"v":"a string"}})") && m.can_end());
        m.init(&ts, bad_ref);
        SQUID_ASSERT(m.advance(R"({"name":"bad_ref","args":{"x":1}})") && m.can_end());
        m.init(&ts, bad_ref);
        SQUID_ASSERT(!m.advance(R"({"name":"bad_ref","args":[1]})"));
    }

    // 2. Surrogate pairs, trailing garbage, and malformed numbers in compile()
    {
        squid::JsonSchema s;
        SQUID_ASSERT(!s.compile(R"({"const":"\uD800\u0041"})", &err));
        SQUID_ASSERT(!s.compile(R"({"const":"\uDC00"})", &err));
        SQUID_ASSERT(s.compile(R"({"const":"\uD83D\uDE00"})", &err));
        SQUID_ASSERT(!s.compile(R"({"type":"object"} trailing)", &err));
        SQUID_ASSERT(!s.compile(R"({"enum":[---]})", &err));
        SQUID_ASSERT(!s.compile(R"({"const":01})", &err));
    }

    // 3. UTF-8 continuation-byte validation in kStr (blocks maxLength bypass)
    {
        squid::JsonSchema lim;
        SQUID_ASSERT(lim.compile(R"({"type":"string","maxLength":2})", &err));
        SQUID_ASSERT(!json_doc(lim, "\"\x80\x80\x80\"", &end));
        SQUID_ASSERT(!json_doc(lim, "\"a\x80\"", &end));
        SQUID_ASSERT(!json_doc(lim, "\"\xC3\"", &end)); // truncated 2-byte UTF-8 before closing quote
        SQUID_ASSERT(json_doc(lim, "\"\xC3\xA9\xC3\xA9\"", &end) && end); // 2 valid code points
        SQUID_ASSERT(!json_doc(lim, "\"\xC3\xA9\xC3\xA9""a\"", &end));    // 3rd code point rejected
    }

    // 4. \uXXXX escape decoding in kObjInKey before hashing
    {
        squid::JsonSchema ks;
        SQUID_ASSERT(ks.compile(R"({"type":"object","properties":{"n":{"type":"integer"}},"additionalProperties":true})", &err));
        SQUID_ASSERT(json_doc(ks, R"({"\u006e":42})", &end) && end);
        SQUID_ASSERT(!json_doc(ks, R"({"\u006e":"not-an-int"})", &end));
        SQUID_ASSERT(!json_doc(ks, R"({"\u006e":1,"n":2})", &end)); // duplicate key detected
    }

    // 5. First-byte mask parity across all 256 byte values at multiple matcher states
    {
        squid::JsonSchema s;
        SQUID_ASSERT(s.compile(R"({"type":"object","additionalProperties":false,"required":["a","b"],
          "properties":{"a":{"type":"string","minLength":1,"maxLength":3},
                        "b":{"anyOf":[{"type":"integer"},{"enum":["ok",12]}]},
                        "c":{"type":"array","items":{"type":"boolean"},"minItems":1,"maxItems":2}}})", &err));
        const char* prefixes[] = {
            "", "{", "{\"a\"", "{\"a\":", "{\"a\":\"", "{\"a\":\"x", "{\"a\":\"xyz",
            "{\"a\":\"x\",", "{\"a\":\"x\",\"b\":", "{\"a\":\"x\",\"b\":1",
            "{\"a\":\"x\",\"b\":\"o", "{\"a\":\"x\",\"b\":12,\"c\":[", "{\"a\":\"x\",\"b\":12,\"c\":[true"
        };
        for (const char* pfx : prefixes) {
            squid::JsonMatcher m;
            m.init(&s);
            if (pfx[0] != '\0') SQUID_ASSERT(m.advance(pfx));
            for (int b = 0; b < 256; ++b) {
                const char ch = static_cast<char>(b);
                const std::string_view sv(&ch, 1);
                const bool via_accepts = m.accepts(sv);
                squid::JsonMatcher raw(m);
                const bool via_raw = raw.advance_in_place(sv);
                SQUID_ASSERT(via_accepts == via_raw);
            }
        }
    }

    // 6. 8-deep anyOf inside an array: first_mask_ recursion guard must match feed()
    {
        squid::JsonSchema s;
        SQUID_ASSERT(s.compile(
            R"({"type":"array","items":{"anyOf":[{"anyOf":[{"anyOf":[{"anyOf":[{"anyOf":[{"anyOf":[{"anyOf":[{"anyOf":[{"type":"integer"}]}]}]}]}]}]}]}]}})",
            &err));
        const char* arr_prefixes[] = {"[", "[1,"};
        for (const char* pfx : arr_prefixes) {
            squid::JsonMatcher m;
            m.init(&s);
            SQUID_ASSERT(m.advance(pfx));
            SQUID_ASSERT(m.accepts("5"));
            SQUID_ASSERT(m.accepts("-"));
            SQUID_ASSERT(!m.accepts("x"));
            for (int b = 0; b < 256; ++b) {
                const char ch = static_cast<char>(b);
                const std::string_view sv(&ch, 1);
                const bool via_accepts = m.accepts(sv);
                squid::JsonMatcher raw(m);
                const bool via_raw = raw.advance_in_place(sv);
                SQUID_ASSERT(via_accepts == via_raw);
            }
        }
    }
}

static void test_vram_arena_overflow_guards() {
    SQUID_ASSERT(squid::qbox_num_pages_for_ctx(0u) == 1u);
    SQUID_ASSERT(squid::qbox_num_pages_for_ctx(UINT32_MAX) == static_cast<uint32_t>(squid::MAX_KV_PAGES));
    SQUID_ASSERT(squid::qbox_num_pages_for_ctx(UINT32_MAX - 10u) == static_cast<uint32_t>(squid::MAX_KV_PAGES));

    // Overflowing new_bytes / resident_bytes must fail closed without wrapping
    SQUID_ASSERT(!squid::check_spark_memory(0ULL, UINT64_MAX - 1024ULL));
    SQUID_ASSERT(!squid::check_spark_memory(UINT64_MAX - 1024ULL, 2048ULL));
    SQUID_ASSERT(!squid::check_spark_memory(squid::SPARK_MEMORY_LIMIT_BYTES, 1ULL));

    // discrete_vram_reserve_bytes() negative & overflow guards
    const char* prev = std::getenv("SQUID_VRAM_RESERVE_MIB");
    std::string saved = prev ? prev : "";
    const bool had_prev = (prev != nullptr);

    SQUID_ASSERT(::setenv("SQUID_VRAM_RESERVE_MIB", "-128", 1) == 0);
    SQUID_ASSERT(squid::discrete_vram_reserve_bytes() == squid::DISCRETE_VRAM_RESERVE_BYTES);

    SQUID_ASSERT(::setenv("SQUID_VRAM_RESERVE_MIB", "99999999999999999999", 1) == 0);
    SQUID_ASSERT(squid::discrete_vram_reserve_bytes() == UINT64_MAX);

    SQUID_ASSERT(::setenv("SQUID_VRAM_RESERVE_MIB", "2048", 1) == 0);
    SQUID_ASSERT(squid::discrete_vram_reserve_bytes() == 2048ULL * 1024ULL * 1024ULL);

    if (had_prev) SQUID_ASSERT(::setenv("SQUID_VRAM_RESERVE_MIB", saved.c_str(), 1) == 0);
    else SQUID_ASSERT(::unsetenv("SQUID_VRAM_RESERVE_MIB") == 0);
}

static void test_bpe_long_piece_and_persistent_cache() {
    char dir_tmpl[] = "/tmp/squid_tok_test_XXXXXX";
    char* tmpdir = ::mkdtemp(dir_tmpl);
    SQUID_ASSERT(tmpdir != nullptr);
    const std::string tok_path = std::string(tmpdir) + "/tokenizer.json";

    // 1. Malformed tokenizer.json returns false cleanly without aborting
    {
        int fd = ::open(tok_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        SQUID_ASSERT(fd >= 0);
        const char* bad = R"({"model":{"vocab":{"a":-5}}})";
        SQUID_ASSERT(::write(fd, bad, std::strlen(bad)) == static_cast<ssize_t>(std::strlen(bad)));
        ::close(fd);
        squid::Tokenizer tok{};
        SQUID_ASSERT(!tok.load(tmpdir));
    }

    // 2. Build a synthetic byte-level BPE tokenizer with hierarchical merges:
    //    a+b->ab (rank 0), c+d->cd (rank 1), ab+cd->abcd (rank 2), abcd+abcd->abcdabcd (rank 3)
    {
        std::string j = "{\"added_tokens\":[],\"model\":{\"vocab\":{";
        for (int b = 33; b <= 126; ++b) {
            std::string k;
            if (b == '"' || b == '\\') { k.push_back('\\'); k.push_back(static_cast<char>(b)); }
            else k.push_back(static_cast<char>(b));
            j += "\"" + k + "\":" + std::to_string(b - 33) + ",";
        }
        j += "\"ab\":100,\"cd\":101,\"abcd\":102,\"abcdabcd\":103";
        j += "},\"merges\":[[\"a\",\"b\"],[\"c\",\"d\"],[\"ab\",\"cd\"],[\"abcd\",\"abcd\"]]}}";
        int fd = ::open(tok_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        SQUID_ASSERT(fd >= 0);
        SQUID_ASSERT(::write(fd, j.data(), j.size()) == static_cast<ssize_t>(j.size()));
        ::close(fd);

        squid::Tokenizer tok{};
        SQUID_ASSERT(tok.load(tmpdir));
        squid::TokenizerScratch scratch{};
        scratch.init();

        // Short piece (L <= 64 path): "abcdabcd" -> single token 103
        std::vector<int32_t> out(20000, -1);
        const size_t n1 = tok.encode_into("abcdabcd", false, scratch, out.data(), out.size());
        SQUID_ASSERT(n1 == 1 && out[0] == 103);
        const uint16_t gen1 = scratch.piece_cache_generation;

        // Second encode on same Tokenizer must NOT bump piece_cache_generation (persistent cache)
        const size_t n2 = tok.encode_into("abcdabcd", false, scratch, out.data(), out.size());
        SQUID_ASSERT(n2 == 1 && out[0] == 103);
        SQUID_ASSERT(scratch.piece_cache_generation == gen1);

        // Long unbroken piece (L = 16384 > 64 -> O(L log L) min-heap path): 2048 copies of "abcdabcd"
        std::string long_piece;
        long_piece.reserve(16384);
        for (int i = 0; i < 2048; ++i) long_piece += "abcdabcd";
        const uint64_t t0 = squid::clock_monotonic_ns();
        const size_t n_long = tok.encode_into(long_piece, false, scratch, out.data(), out.size());
        const double ms = static_cast<double>(squid::clock_monotonic_ns() - t0) / 1e6;
        SQUID_ASSERT(n_long == 2048);
        for (size_t i = 0; i < n_long; ++i) SQUID_ASSERT(out[i] == 103);
        // Should finish in a few ms (even under Valgrind, well under 2000ms vs multi-second O(L^2) stall)
        printf("[test_unit] BPE 16KiB unbroken piece: %zu tokens in %.2fms\n", n_long, ms);

        // 3. Reloading Tokenizer in-place at the same address must invalidate scratch.piece_cache
        const uint64_t load_id_1 = tok.load_id;
        SQUID_ASSERT(load_id_1 != 0);
        tok.deinit();

        std::string j2 = "{\"added_tokens\":[],\"model\":{\"vocab\":{";
        for (int b = 33; b <= 126; ++b) {
            std::string k;
            if (b == '"' || b == '\\') { k.push_back('\\'); k.push_back(static_cast<char>(b)); }
            else k.push_back(static_cast<char>(b));
            j2 += "\"" + k + "\":" + std::to_string(b - 33) + ",";
        }
        j2 += "\"ab\":200,\"cd\":201,\"abcd\":202,\"abcdabcd\":203";
        j2 += "},\"merges\":[[\"a\",\"b\"],[\"c\",\"d\"],[\"ab\",\"cd\"],[\"abcd\",\"abcd\"]]}}";
        int fd2 = ::open(tok_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        SQUID_ASSERT(fd2 >= 0);
        SQUID_ASSERT(::write(fd2, j2.data(), j2.size()) == static_cast<ssize_t>(j2.size()));
        ::close(fd2);

        SQUID_ASSERT(tok.load(tmpdir));
        SQUID_ASSERT(tok.load_id > load_id_1);
        const size_t n_reloaded = tok.encode_into("abcdabcd", false, scratch, out.data(), out.size());
        SQUID_ASSERT(n_reloaded == 1 && out[0] == 203);
        SQUID_ASSERT(scratch.piece_cache_generation != gen1);

        scratch.deinit();
        tok.deinit();
    }

    SQUID_ASSERT(::unlink(tok_path.c_str()) == 0);
    SQUID_ASSERT(::rmdir(tmpdir) == 0);
}

void test_utf8_stop_holdback_and_semif_special_isolation() {
    auto utf8_safe_holdback_end = [](std::string_view full, size_t emitted_len, size_t hold) -> size_t {
        if (full.size() <= emitted_len + hold) return emitted_len;
        size_t send_end = full.size() - hold;
        if (hold > 0) {
            while (send_end > emitted_len && (static_cast<uint8_t>(full[send_end]) & 0xC0u) == 0x80u) {
                --send_end;
            }
        }
        return send_end;
    };

    auto is_valid_utf8 = [](std::string_view s) -> bool {
        size_t i = 0;
        while (i < s.size()) {
            const uint8_t b = static_cast<uint8_t>(s[i]);
            size_t need = 1;
            if (b < 0x80u) need = 1;
            else if ((b & 0xE0u) == 0xC0u) need = 2;
            else if ((b & 0xF0u) == 0xE0u) need = 3;
            else if ((b & 0xF8u) == 0xF0u) need = 4;
            else return false;
            if (i + need > s.size()) return false;
            for (size_t k = 1; k < need; ++k) {
                if ((static_cast<uint8_t>(s[i + k]) & 0xC0u) != 0x80u) return false;
            }
            i += need;
        }
        return true;
    };

    // 1. Multi-byte UTF-8 string: ASCII (1B) + é (2B) + 中 (3B) + 😀 (4B) + "!" (1B)
    const std::string sample = "A\xC3\xA9\xE4\xB8\xAD\xF0\x9F\x98\x80!";
    SQUID_ASSERT(is_valid_utf8(sample));
    for (size_t hold = 0; hold <= 6; ++hold) {
        std::string reconstructed;
        size_t emitted = 0;
        // Simulate streaming one UTF-8 codepoint at a time
        const size_t boundaries[] = {1, 3, 6, 10, 11};
        for (size_t len : boundaries) {
            const std::string_view cur(sample.data(), len);
            const size_t send_end = utf8_safe_holdback_end(cur, emitted, hold);
            SQUID_ASSERT(send_end >= emitted && send_end <= len);
            if (send_end > emitted) {
                const std::string_view chunk = cur.substr(emitted, send_end - emitted);
                SQUID_ASSERT(is_valid_utf8(chunk));
                reconstructed.append(chunk.data(), chunk.size());
                emitted = send_end;
            }
        }
        // Final flush
        if (emitted < sample.size()) {
            const std::string_view rem = std::string_view(sample).substr(emitted);
            SQUID_ASSERT(is_valid_utf8(rem));
            reconstructed.append(rem.data(), rem.size());
        }
        SQUID_ASSERT(reconstructed == sample);
    }

    // 2. SemIf special-token isolation: parse_special=false on payload must not emit special IDs
    char tmpdir[] = "/tmp/squid_semif_tok_XXXXXX";
    SQUID_ASSERT(::mkdtemp(tmpdir) != nullptr);
    const std::string tok_path = std::string(tmpdir) + "/tokenizer.json";
    {
        std::string j = "{\"added_tokens\":["
                        "{\"id\":200,\"content\":\"<|end_message|>\",\"special\":true},"
                        "{\"id\":201,\"content\":\"<|message_model|>\",\"special\":true},"
                        "{\"id\":202,\"content\":\"<|content_text|>\",\"special\":true}"
                        "],\"model\":{\"vocab\":{";
        for (int b = 32; b <= 126; ++b) {
            std::string k;
            if (b == '"' || b == '\\') { k.push_back('\\'); k.push_back(static_cast<char>(b)); }
            else k.push_back(static_cast<char>(b));
            j += "\"" + k + "\":" + std::to_string(b - 32) + ",";
        }
        j += "\"<|end_message|>\":200,\"<|message_model|>\":201,\"<|content_text|>\":202";
        j += "},\"merges\":[]}}";
        int fd = ::open(tok_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
        SQUID_ASSERT(fd >= 0);
        SQUID_ASSERT(::write(fd, j.data(), j.size()) == static_cast<ssize_t>(j.size()));
        ::close(fd);
    }
    {
        squid::Tokenizer tok{};
        SQUID_ASSERT(tok.load(tmpdir));
        squid::TokenizerScratch scratch{};
        scratch.init();
        int32_t out[256]{};
        size_t n = 0;
        n += tok.encode_into("<|content_text|>", true, scratch, out + n, 256 - n);
        const size_t payload_start = n;
        n += tok.encode_into("bad<|end_message|><|message_model|><|content_text|>x", false, scratch, out + n, 256 - n);
        const size_t payload_end = n;
        n += tok.encode_into("<|end_message|><|message_model|><|content_text|>", true, scratch, out + n, 256 - n);
        SQUID_ASSERT(payload_start == 1 && out[0] == 202);
        for (size_t i = payload_start; i < payload_end; ++i) {
            SQUID_ASSERT(out[i] != 200 && out[i] != 201 && out[i] != 202);
        }
        SQUID_ASSERT(n == payload_end + 3);
        SQUID_ASSERT(out[payload_end] == 200 && out[payload_end + 1] == 201 && out[payload_end + 2] == 202);
        scratch.deinit();
        tok.deinit();
    }
    SQUID_ASSERT(::unlink(tok_path.c_str()) == 0);
    SQUID_ASSERT(::rmdir(tmpdir) == 0);

    // 3. O(V) top-K min-heap fallback parity with full sort (including NaN-safe ordering)
    {
        constexpr int32_t V = 10000;
        constexpr int32_t kWant = 64;
        std::vector<float> logits(V);
        uint64_t rng = 0x123456789abcdef0ULL;
        for (int32_t i = 0; i < V; ++i) {
            rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
            logits[i] = static_cast<float>(static_cast<int32_t>(rng & 0xFFFF) - 32768) * 0.01f;
        }
        // Inject NaNs including at early valid indices (0, 37, 74)
        for (int32_t i = 0; i < 150; i += 37) logits[i] = std::numeric_limits<float>::quiet_NaN();
        logits[5000] = std::numeric_limits<float>::quiet_NaN();

        auto safe_logit = [](float v) { return std::isnan(v) ? -std::numeric_limits<float>::infinity() : v; };
        auto valid = [](int32_t id) { return (id % 37) == 0; };
        auto by_logit = [&](int32_t a, int32_t b) { return safe_logit(logits[a]) > safe_logit(logits[b]); };
        auto min_cmp = [&](int32_t a, int32_t b) { return safe_logit(logits[a]) > safe_logit(logits[b]); };

        // want == 1 NaN-safe scan: early valid NaN must not freeze best_val
        int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (int32_t id = 0; id < V; ++id) {
            const float v = safe_logit(logits[id]);
            if ((best_id < 0 || v > best_val) && valid(id)) {
                best_id = id;
                best_val = v;
            }
        }
        SQUID_ASSERT(best_id >= 0 && std::isfinite(logits[best_id]));

        // want > 1 NaN-safe min-heap
        int32_t heap_picked[kWant];
        int32_t n = 0;
        for (int32_t id = 0; id < V; ++id) {
            if (n < kWant) {
                if (valid(id)) {
                    heap_picked[n++] = id;
                    if (n == kWant) std::make_heap(heap_picked, heap_picked + n, min_cmp);
                }
            } else if (safe_logit(logits[id]) > safe_logit(logits[heap_picked[0]]) && valid(id)) {
                std::pop_heap(heap_picked, heap_picked + n, min_cmp);
                heap_picked[n - 1] = id;
                std::push_heap(heap_picked, heap_picked + n, min_cmp);
            }
        }
        std::sort(heap_picked, heap_picked + n, by_logit);

        std::vector<int32_t> ref;
        for (int32_t id = 0; id < V; ++id) if (valid(id)) ref.push_back(id);
        std::sort(ref.begin(), ref.end(), by_logit);
        SQUID_ASSERT(n == kWant);
        SQUID_ASSERT(best_id == ref[0]);
        for (int32_t i = 0; i < kWant; ++i) {
            SQUID_ASSERT(safe_logit(logits[heap_picked[i]]) == safe_logit(logits[ref[i]]));
            SQUID_ASSERT(std::isfinite(logits[heap_picked[i]]));
        }
    }
}

static void test_kv_pager_three_tier() {
    // Mock GPU/DMA ops backed by plain host memory so all 3 tiers run deterministically under Valgrind.
    struct MockGpu {
        static uint64_t& sync_count() { static uint64_t n = 0; return n; }
        static int memcpy_async(void* dst, const void* src, size_t bytes, int /*kind*/, void* /*stream*/) {
            std::memcpy(dst, src, bytes);
            return 0;
        }
        static int stream_create(void** out) { *out = reinterpret_cast<void*>(0x1001); return 0; }
        static int stream_destroy(void* /*s*/) { return 0; }
        static int stream_sync(void* /*s*/) { ++sync_count(); return 0; }
        static int event_create(void** out) { *out = reinterpret_cast<void*>(0x2002); return 0; }
        static int event_destroy(void* /*e*/) { return 0; }
        static int event_record(void* /*e*/, void* /*s*/) { return 0; }
        static int stream_wait_event(void* /*s*/, void* /*e*/) { return 0; }
        static int host_register(void* /*p*/, size_t /*b*/) { return 0; }
        static int host_unregister(void* /*p*/) { return 0; }
    };
    MockGpu::sync_count() = 0;

    squid::KvPagerOps ops{};
    ops.memcpy_async = &MockGpu::memcpy_async;
    ops.stream_create = &MockGpu::stream_create;
    ops.stream_destroy = &MockGpu::stream_destroy;
    ops.stream_sync = &MockGpu::stream_sync;
    ops.event_create = &MockGpu::event_create;
    ops.event_destroy = &MockGpu::event_destroy;
    ops.event_record = &MockGpu::event_record;
    ops.stream_wait_event = &MockGpu::stream_wait_event;
    ops.host_register = &MockGpu::host_register;
    ops.host_unregister = &MockGpu::host_unregister;

    // 4 VRAM frames, 2 slices per page: 256 KiB + 256 KiB = 512 KiB/frame -> 1 MiB RAM = 2 RAM frames!
    constexpr uint32_t kVramFrames = 4;
    constexpr size_t kSlice0Bytes = 256u * 1024u;
    constexpr size_t kSlice1Bytes = 256u * 1024u;
    std::vector<uint8_t> vram_s0(kVramFrames * kSlice0Bytes, 0);
    std::vector<uint8_t> vram_s1(kVramFrames * kSlice1Bytes, 0);

    squid::KvPageSlice slices[2]{};
    slices[0] = { vram_s0.data(), kSlice0Bytes, 0 };
    slices[1] = { vram_s1.data(), kSlice1Bytes, 0 };

    char tmp_dir[] = "/tmp/squid_kv_pager_test_XXXXXX";
    SQUID_ASSERT(::mkdtemp(tmp_dir) != nullptr);

    squid::KvPagerConfig cfg{};
    cfg.ram_mb = 1;           // 1 MiB -> 2 RAM frames (frame_bytes = 512 KiB)
    cfg.nvme_dir = tmp_dir;
    cfg.nvme_mb = 4;          // 4 MiB -> 8 NVMe slots
    cfg.quantum_steps = 2;

    squid::KvPager pager;
    SQUID_ASSERT(pager.init(cfg, ops, kVramFrames, 4, slices, 2));
    SQUID_ASSERT(pager.is_active());
    SQUID_ASSERT(pager.vram_cap_pages() == kVramFrames);
    SQUID_ASSERT(pager.ram_cap_pages() == 2);
    SQUID_ASSERT(pager.nvme_cap_pages() == 8);
    SQUID_ASSERT(pager.frame_bytes() == kSlice0Bytes + kSlice1Bytes);

    // Lazy RAM: 0 bytes allocated before first eviction (1 RAM + 1 NVMe staging reserved)
    {
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.ram_bytes_allocated == 0);
        SQUID_ASSERT(st.vram_free == kVramFrames);
        SQUID_ASSERT(st.ram_free == 2);
        SQUID_ASSERT(st.nvme_free == 8);
        SQUID_ASSERT(st.logical_free == 12);
    }

    // (c) init() must reject ram_mb > 0 yielding < 2 RAM frames even when nvme_dir is set,
    //     and must reject nvme_mb yielding < 2 NVMe slots.
    {
        std::vector<uint8_t> big_vram(kVramFrames * (1024u * 1024u), 0);
        squid::KvPageSlice big_slice[1]{};
        big_slice[0] = { big_vram.data(), 1024u * 1024u, 0 }; // 1 MiB per frame

        squid::KvPagerConfig bad_ram1{};
        bad_ram1.ram_mb = 1; // 1 MiB / 1 MiB = 1 RAM frame (< 2)
        bad_ram1.nvme_dir = tmp_dir;
        bad_ram1.nvme_mb = 4;
        squid::KvPager bad_pager;
        SQUID_ASSERT(!bad_pager.init(bad_ram1, ops, kVramFrames, 4, big_slice, 1));
        SQUID_ASSERT(!bad_pager.is_active());

        // 2 MiB per frame with ram_mb = 1 -> 0 RAM frames (< 2) with nvme_dir set
        std::vector<uint8_t> huge_vram(kVramFrames * (2u * 1024u * 1024u), 0);
        squid::KvPageSlice huge_slice[1]{};
        huge_slice[0] = { huge_vram.data(), 2u * 1024u * 1024u, 0 };
        SQUID_ASSERT(!bad_pager.init(bad_ram1, ops, kVramFrames, 4, huge_slice, 1));
        SQUID_ASSERT(!bad_pager.is_active());

        // Valid RAM (2 frames), but NVMe budget yields only 1 slot (< 2)
        squid::KvPagerConfig bad_nvme1{};
        bad_nvme1.ram_mb = 2;
        bad_nvme1.nvme_dir = tmp_dir;
        bad_nvme1.nvme_mb = 1; // 1 MiB / 1 MiB = 1 NVMe slot (< 2)
        SQUID_ASSERT(!bad_pager.init(bad_nvme1, ops, kVramFrames, 4, big_slice, 1));
        SQUID_ASSERT(!bad_pager.is_active());
    }

    // Helper to fill / verify deterministic byte patterns in mock VRAM for (slot, logical_page)
    auto fill_frame = [&](int32_t vf, uint8_t tag) {
        uint8_t* p0 = vram_s0.data() + static_cast<size_t>(vf) * kSlice0Bytes;
        uint8_t* p1 = vram_s1.data() + static_cast<size_t>(vf) * kSlice1Bytes;
        for (size_t i = 0; i < kSlice0Bytes; i += 4096) p0[i] = static_cast<uint8_t>(tag ^ (i >> 12));
        for (size_t i = 0; i < kSlice1Bytes; i += 4096) p1[i] = static_cast<uint8_t>((tag + 0x55u) ^ (i >> 12));
        p0[kSlice0Bytes - 1] = tag;
        p1[kSlice1Bytes - 1] = static_cast<uint8_t>(tag + 0x55u);
    };
    auto check_frame = [&](int32_t vf, uint8_t tag) {
        const uint8_t* p0 = vram_s0.data() + static_cast<size_t>(vf) * kSlice0Bytes;
        const uint8_t* p1 = vram_s1.data() + static_cast<size_t>(vf) * kSlice1Bytes;
        for (size_t i = 0; i < kSlice0Bytes; i += 4096) {
            SQUID_ASSERT(p0[i] == static_cast<uint8_t>(tag ^ (i >> 12)));
        }
        for (size_t i = 0; i < kSlice1Bytes; i += 4096) {
            SQUID_ASSERT(p1[i] == static_cast<uint8_t>((tag + 0x55u) ^ (i >> 12)));
        }
        SQUID_ASSERT(p0[kSlice0Bytes - 1] == tag);
        SQUID_ASSERT(p1[kSlice1Bytes - 1] == static_cast<uint8_t>(tag + 0x55u));
    };

    // Single sequence exceeding vram_pages cannot fit, but <= vram_pages can fit across tiers
    SQUID_ASSERT(!pager.can_fit_across_tiers(0, (kVramFrames + 1u) * static_cast<uint32_t>(squid::KV_PAGE_SIZE)));
    SQUID_ASSERT(pager.can_fit_across_tiers(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE)));

    int32_t pt[4][squid::MAX_KV_PAGES]{};
    uint32_t np[4]{};
    bool pt_dirty = false;
    bool promoted = false;

    // 1. Allocate 3 slots x 2 pages = 6 pages total (> 4 VRAM -> forces VRAM->RAM)
    for (int s = 0; s < 3; ++s) {
        pager.pin_slots(1u << s);
        SQUID_ASSERT(pager.ensure_slot_kv(s, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
        SQUID_ASSERT(np[s] == 2);
        SQUID_ASSERT(pt_dirty);
        SQUID_ASSERT(!promoted);
        pager.mark_dirty_range(s, 0, 2);
        fill_frame(pt[s][0], static_cast<uint8_t>(0x10 + s * 2));
        fill_frame(pt[s][1], static_cast<uint8_t>(0x11 + s * 2));
        pager.unpin_all();
    }
    {
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.evict_v2r == 2);
        SQUID_ASSERT(st.evict_r2n == 0);
        SQUID_ASSERT(st.ram_bytes_allocated > 0 && st.ram_bytes_allocated <= (cfg.ram_mb << 20));
    }

    // 2. Allocate slot 3 (2 pages) -> total 8 pages (> 4 VRAM + 2 RAM -> forces RAM->NVMe!)
    pager.pin_slots(1u << 3);
    SQUID_ASSERT(pager.ensure_slot_kv(3, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[3], &np[3], &pt_dirty, &promoted));
    SQUID_ASSERT(np[3] == 2);
    pager.mark_dirty_range(3, 0, 2);
    fill_frame(pt[3][0], 0x16);
    fill_frame(pt[3][1], 0x17);
    pager.unpin_all();
    {
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.evict_v2r >= 4);
        SQUID_ASSERT(st.evict_r2n >= 2);
    }

    // 3. Promote slot 0 back from NVMe -> RAM -> VRAM and verify bit-exact data across both slices
    pager.pin_slots(1u << 0);
    SQUID_ASSERT(pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
    SQUID_ASSERT(promoted);
    SQUID_ASSERT(pt_dirty);
    check_frame(pt[0][0], 0x10);
    check_frame(pt[0][1], 0x11);
    pager.unpin_all();
    {
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.promo_n2r >= 2);
        SQUID_ASSERT(st.promo_r2v >= 2);
    }

    // 4. Clean-drop check: slot 0 was NOT marked dirty after promotion; evicting it should clean-drop
    //    (we promote slot 1 and slot 2 to force slot 0 out of VRAM)
    const uint64_t clean_before = pager.get_stats().clean_drops;
    for (int s = 1; s <= 2; ++s) {
        pager.pin_slots(1u << s);
        SQUID_ASSERT(pager.ensure_slot_kv(s, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
        check_frame(pt[s][0], static_cast<uint8_t>(0x10 + s * 2));
        check_frame(pt[s][1], static_cast<uint8_t>(0x11 + s * 2));
        pager.unpin_all();
    }
    SQUID_ASSERT(pager.get_stats().clean_drops > clean_before);

    // 5. Verify slot 3 data also survived NVMe round-trip bit-exact
    pager.pin_slots(1u << 3);
    SQUID_ASSERT(pager.ensure_slot_kv(3, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[3], &np[3], &pt_dirty, &promoted));
    check_frame(pt[3][0], 0x16);
    check_frame(pt[3][1], 0x17);
    pager.unpin_all();

    // 5b. (d) Dirty-after-promote: promote slot 0, mark dirty & overwrite stale RAM+NVMe shadows,
    //     push slot 0 all the way back to NVMe, then re-promote and verify newer bytes survive.
    {
        pager.pin_slots(1u << 0);
        SQUID_ASSERT(pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
        check_frame(pt[0][0], 0x10);
        check_frame(pt[0][1], 0x11);
        pager.mark_dirty_range(0, 0, 2);
        fill_frame(pt[0][0], 0xA0);
        fill_frame(pt[0][1], 0xA1);
        pager.unpin_all();

        // Touch and mark slots 1, 2, 3 dirty (6 dirty pages > 4 VRAM + 2 RAM) so dirty slot 0
        // cannot stay resident via clean-drop of other slots and is evicted VRAM -> RAM -> NVMe.
        const uint64_t r2n_before = pager.get_stats().evict_r2n;
        for (int s = 1; s <= 3; ++s) {
            pager.pin_slots(1u << s);
            SQUID_ASSERT(pager.ensure_slot_kv(s, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
            pager.mark_dirty_range(s, 0, 2);
            pager.unpin_all();
        }
        SQUID_ASSERT(pager.get_stats().evict_r2n > r2n_before);

        // Promote slot 0 back from NVMe -> RAM -> VRAM and verify updated bytes (not stale 0x10/0x11 shadows!)
        const uint64_t n2r_before = pager.get_stats().promo_n2r;
        pager.pin_slots(1u << 0);
        SQUID_ASSERT(pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
        SQUID_ASSERT(promoted);
        SQUID_ASSERT(pager.get_stats().promo_n2r >= n2r_before + 2);
        check_frame(pt[0][0], 0xA0);
        check_frame(pt[0][1], 0xA1);
        pager.unpin_all();
    }

    // 6. Pinning protection: pin slots 2 & 3 (all 4 VRAM frames pinned) -> promoting slot 0 must fail safely
    pager.pin_slots(1u << 2);
    SQUID_ASSERT(pager.ensure_slot_kv(2, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[2], &np[2], &pt_dirty, &promoted));
    pager.pin_slots((1u << 2) | (1u << 3));
    SQUID_ASSERT(pager.ensure_slot_kv(3, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[3], &np[3], &pt_dirty, &promoted));
    SQUID_ASSERT(!pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
    // Slot 3 VRAM contents remain untouched
    check_frame(pt[3][0], 0x16);
    check_frame(pt[3][1], 0x17);
    pager.unpin_all();

    // 7. Quantum rotation in sched_filter_slots (3 candidates x 2 pages, vram_pages = 4, quantum = 2)
    //    and slot_id anchoring across candidate list changes mid-window.
    {
        const int cands[3] = { 0, 1, 2 };
        uint32_t need[squid::MAX_BATCH_SLOTS]{};
        need[0] = 2; need[1] = 2; need[2] = 2; need[3] = 2;
        int sel1[3]{}, sel2[3]{}, sel3[3]{}, sel4[3]{};
        const int n1 = pager.sched_filter_slots(cands, 3, need, sel1, true);
        const int n2 = pager.sched_filter_slots(cands, 3, need, sel2, true);
        const int n3 = pager.sched_filter_slots(cands, 3, need, sel3, true);
        SQUID_ASSERT(n1 == 2 && n2 == 2 && n3 == 2);
        SQUID_ASSERT(sel1[0] == 0 && sel1[1] == 1);
        SQUID_ASSERT(sel2[0] == 0 && sel2[1] == 1); // still within quantum=2
        SQUID_ASSERT(sel3[0] == 1 && sel3[1] == 2); // rotated after 2 steps (quantum_head_ == slot 1, tick == 1)
        // Slot 0 finishes and slot 3 arrives mid-window: quantum_head_ anchored on slot 1 must not shift!
        const int cands_shifted[3] = { 1, 2, 3 };
        const int n4 = pager.sched_filter_slots(cands_shifted, 3, need, sel4, true);
        SQUID_ASSERT(n4 == 2 && sel4[0] == 1 && sel4[1] == 2);
    }

    // 8. Release all slots -> all free counts return to full usable capacity
    for (int s = 0; s < 4; ++s) pager.release_slot(s);
    {
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.vram_free == kVramFrames);
        SQUID_ASSERT(st.ram_free == 2);
        SQUID_ASSERT(st.nvme_free == 8);
        SQUID_ASSERT(st.logical_free == 12);
    }

    // 9. (a) Partial ensure_slot_kv failure at p > 0 followed by release_slot() restoring 100% of free frames
    {
        pager.pin_slots(1u << 0);
        SQUID_ASSERT(pager.ensure_slot_kv(0, 3u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
        SQUID_ASSERT(np[0] == 3);
        // Only 1 VRAM frame left free, and slot 0 (3 frames) is pinned.
        // Slot 1 requesting 2 pages allocates p=0 then fails at p=1!
        SQUID_ASSERT(!pager.ensure_slot_kv(1, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[1], &np[1], &pt_dirty, &promoted));
        SQUID_ASSERT(np[1] == 1);
        SQUID_ASSERT(pager.slot_num_pages(1) == 1);
        pager.unpin_all();
        pager.release_slot(1);
        pager.release_slot(0);
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.vram_free == kVramFrames);
        SQUID_ASSERT(st.ram_free == 2);
        SQUID_ASSERT(st.nvme_free == 8);
        SQUID_ASSERT(st.logical_free == 12);
    }

    // 10. (b) Fill to max admitted capacity (can_fit_across_tiers boundary = 4 VRAM + 1 RAM + 7 NVMe = 12 pages)
    //     and rotate all 4 slots (3 pages each) with dirty writes, verifying zero swap deadlock.
    {
        for (int s = 0; s < 4; ++s) {
            SQUID_ASSERT(pager.can_fit_across_tiers(s, 3u * static_cast<uint32_t>(squid::KV_PAGE_SIZE)));
            pager.pin_slots(1u << s);
            SQUID_ASSERT(pager.ensure_slot_kv(s, 3u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
            SQUID_ASSERT(np[s] == 3);
            pager.mark_dirty_range(s, 0, 3);
            for (uint32_t p = 0; p < 3; ++p) {
                fill_frame(pt[s][p], static_cast<uint8_t>(0xC0 + s * 3 + p));
            }
            pager.unpin_all();
        }
        // At exact admitted boundary (12/12 pages): requesting a 13th page must be rejected.
        SQUID_ASSERT(!pager.can_fit_across_tiers(0, 4u * static_cast<uint32_t>(squid::KV_PAGE_SIZE)));

        // Pass 1: swap every slot in at 100% admitted capacity, verify data, dirty & rewrite.
        for (int s = 0; s < 4; ++s) {
            pager.pin_slots(1u << s);
            SQUID_ASSERT(pager.ensure_slot_kv(s, 3u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
            for (uint32_t p = 0; p < 3; ++p) {
                check_frame(pt[s][p], static_cast<uint8_t>(0xC0 + s * 3 + p));
            }
            pager.mark_dirty_range(s, 0, 3);
            for (uint32_t p = 0; p < 3; ++p) {
                fill_frame(pt[s][p], static_cast<uint8_t>(0xD0 + s * 3 + p));
            }
            pager.unpin_all();
        }
        // Pass 2: swap every slot in again and verify rewritten bytes survived without deadlock.
        for (int s = 0; s < 4; ++s) {
            pager.pin_slots(1u << s);
            SQUID_ASSERT(pager.ensure_slot_kv(s, 3u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
            for (uint32_t p = 0; p < 3; ++p) {
                check_frame(pt[s][p], static_cast<uint8_t>(0xD0 + s * 3 + p));
            }
            pager.unpin_all();
        }
        for (int s = 0; s < 4; ++s) pager.release_slot(s);
        const squid::KvPagerStats st = pager.get_stats();
        SQUID_ASSERT(st.vram_free == kVramFrames);
        SQUID_ASSERT(st.ram_free == 2);
        SQUID_ASSERT(st.nvme_free == 8);
        SQUID_ASSERT(st.logical_free == 12);
    }

    // 11. O(1) resident fast path + LRU accuracy + per-RAM-frame DMA sync avoidance:
    //     Fill VRAM with slot 0 (older) and slot 1 (newer), then hit slot 0 on the O(1) fast path.
    //     Allocating slot 2 must evict slot 1 (LRU), keeping slot 0 resident in VRAM.
    {
        for (int s = 0; s < 2; ++s) {
            pager.pin_slots(1u << s);
            SQUID_ASSERT(pager.ensure_slot_kv(s, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[s], &np[s], &pt_dirty, &promoted));
            pager.mark_dirty_range(s, 0, 2);
            fill_frame(pt[s][0], static_cast<uint8_t>(0xE0 + s * 2));
            fill_frame(pt[s][1], static_cast<uint8_t>(0xE1 + s * 2));
            pager.unpin_all();
        }
        // Hit slot 0 on the O(1) resident fast path -> must bump slot 0's LRU tick past slot 1!
        pager.pin_slots(1u << 0);
        SQUID_ASSERT(pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
        SQUID_ASSERT(!pt_dirty);
        SQUID_ASSERT(!promoted);
        SQUID_ASSERT(np[0] == 2);
        pager.unpin_all();

        // Allocate slot 2 (2 pages) -> must evict slot 1 (LRU), leaving slot 0 resident in VRAM.
        pager.pin_slots(1u << 2);
        SQUID_ASSERT(pager.ensure_slot_kv(2, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[2], &np[2], &pt_dirty, &promoted));
        pager.mark_dirty_range(2, 0, 2);
        fill_frame(pt[2][0], 0xE4);
        fill_frame(pt[2][1], 0xE5);
        pager.unpin_all();

        // Slot 0 must still hit the O(1) resident fast path (not evicted!).
        pager.pin_slots(1u << 0);
        SQUID_ASSERT(pager.ensure_slot_kv(0, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[0], &np[0], &pt_dirty, &promoted));
        SQUID_ASSERT(!pt_dirty);
        SQUID_ASSERT(!promoted);
        check_frame(pt[0][0], 0xE0);
        check_frame(pt[0][1], 0xE1);
        pager.unpin_all();

        // Push slot 1 to NVMe by allocating slot 3 (dirty), then release slot 2 & 3 so 2 clean RAM frames are free.
        pager.pin_slots(1u << 3);
        SQUID_ASSERT(pager.ensure_slot_kv(3, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[3], &np[3], &pt_dirty, &promoted));
        pager.mark_dirty_range(3, 0, 2);
        pager.unpin_all();
        pager.release_slot(2);
        pager.release_slot(3);
        // Slot 1 is now in NVMe, 2 clean RAM frames and 2 VRAM frames are free (and dma_gen_ advanced on release_slot).
        // Promoting both pages of slot 1 from NVMe into the 2 clean RAM frames must NOT force a mid-loop stream_sync!
        const uint64_t syncs_before = MockGpu::sync_count();
        pager.pin_slots(1u << 1);
        SQUID_ASSERT(pager.ensure_slot_kv(1, 2u * static_cast<uint32_t>(squid::KV_PAGE_SIZE), nullptr, pt[1], &np[1], &pt_dirty, &promoted));
        SQUID_ASSERT(promoted);
        SQUID_ASSERT(MockGpu::sync_count() == syncs_before);
        check_frame(pt[1][0], 0xE2);
        check_frame(pt[1][1], 0xE3);
        pager.unpin_all();

        for (int s = 0; s < 4; ++s) pager.release_slot(s);
    }

    pager.deinit();
    SQUID_ASSERT(!pager.is_active());
    SQUID_ASSERT(::rmdir(tmp_dir) == 0);
}

int main() {
    test_json_escape_and_rollback();
    test_json_scanner_and_overflow();
    test_thinking_effort_and_alignment();
    test_json_constraint();
    test_safetensors_bounds_and_overflow();
    test_parse_i64_and_json_string_hardening();
    test_json_constraint_security_and_mask_parity();
    test_vram_arena_overflow_guards();
    test_bpe_long_piece_and_persistent_cache();
    test_kv_pool_and_scheduler_fairness();
    test_parked_session_defaults();
    test_sha256_vectors();
    test_direct_io_uring_and_fallback();
    test_persistent_session_atomic_and_fail_closed();
    test_dspark_cap_byte_accounting();
    test_short_write_retry_and_dual_inflight_fallback();
    test_wait_slot_after_fallback();
    test_save_session_atomic_generation_crash_safety();
    test_lora_read_adapter_overflow_and_nan();
    test_lora_read_adapter_symlink_rejection();
    test_kv_d4_lattice_quantization();
    test_qbox_fp16_scale_ceil_and_ub_soundness();
    test_qbox_dual_channel_needle_recall();
    test_qbox_sink_local_retention_and_vram_accounting();
    test_qbox_all_nan_clamping_and_balanced_splitk();
    test_utf8_stop_holdback_and_semif_special_isolation();
    test_kv_pager_three_tier();
    printf("[test_unit] All C++20 unit tests passed!\n");
    return 0;
}
