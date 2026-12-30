#include "engine_stub.hpp"

#include "vision.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace stub {

Shared* shared = nullptr;
squid::Tokenizer tokenizer;
std::map<std::string, std::vector<int32_t>> scripts;

namespace {

struct Playback {
    std::string prompt;
    const std::vector<int32_t>* script = nullptr;
    size_t at = 0;
    int32_t next() { return at < script->size() ? (*script)[at++] : squid::EOS_TOKEN; }
};
Playback batch[squid::MAX_BATCH_SLOTS];

std::string decode(const int32_t* ids, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i) s += tokenizer.decode_token_bytes(ids[i], false);
    return s;
}

void begin(Playback& p, std::string prompt) {
    p.prompt = std::move(prompt);
    p.at = 0;
    std::string name = "hello";
    const size_t tag = p.prompt.rfind("SCRIPT:");
    if (tag != std::string::npos) {
        name.clear();
        for (size_t i = tag + 7; i < p.prompt.size() && std::isalnum(static_cast<unsigned char>(p.prompt[i])); ++i) name += p.prompt[i];
    }
    p.script = &scripts[name];
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    const size_t n = std::min(p.prompt.size(), kPromptCap);
    std::memcpy(shared->prompt, p.prompt.data(), n);
    shared->prompt_len = n;
}

void token_delay() {
    const int us = shared->token_us;
    if (us > 0) std::this_thread::sleep_for(std::chrono::microseconds(us));
}

}  // namespace
}  // namespace stub

namespace squid {

std::mutex& lora_slots_mutex() {
    static std::mutex m;
    return m;
}

void Engine::reset_slot(int s, int32_t) { kv_pool.release_slot(s); }
void Engine::release_slot_kv(int s) { kv_pool.release_slot(s); }
bool Engine::can_admit_slot_kv(int s, uint32_t tokens) const { return kv_pool.can_fit(s, tokens); }
bool Engine::ensure_slot_kv(int s, uint32_t tokens) {
    const uint32_t need = kv_pool.needed_pages_for(tokens);
    while (kv_pool.slot_num_pages[s] < need) {
        if (kv_pool.free_count == 0) return false;
        kv_pool.slot_pages[s][kv_pool.slot_num_pages[s]++] = kv_pool.free_stack[--kv_pool.free_count];
    }
    return true;
}
void Engine::set_slot_adapter(int, int) {}
int Engine::lora_acquire(const std::string&) { return -1; }
void Engine::lora_release(int) {}
int Engine::lora_load(const std::string&, const std::string&, std::string*) { return -1; }
bool Engine::lora_unload(const std::string&, std::string*) { return false; }
void Engine::enable_prefix_cache(uint32_t, std::string_view, std::string_view) {}
uint32_t Engine::spill_stale_parked_sessions(uint64_t, int32_t) { return 0; }
int32_t Engine::protect_parked_match(int, const int32_t*, uint32_t, bool) { return -1; }
uint32_t Engine::restore_slot_prefix(int, const int32_t*, uint32_t, bool) { return 0; }
void Engine::park_slot_prefix(int, const int32_t*, uint32_t, bool, bool) {}
void Engine::sync_stream_for_batch() {}

// Always "out of GPU memory".
float* Engine::encode_images(const PreprocessedImage*, size_t, size_t*) { return nullptr; }

void Engine::prefill_multi_slot_chunk(const PrefillSlotChunk* chunks, int n, int32_t* first_tokens) {
    for (int i = 0; i < n; ++i) {
        stub::Playback& p = stub::batch[chunks[i].slot_id];
        if (chunks[i].start_pos == 0) p.prompt.clear();
        p.prompt += stub::decode(chunks[i].prompt_tokens, chunks[i].chunk_len);
        if (!chunks[i].is_final) continue;
        stub::begin(p, std::move(p.prompt));
        first_tokens[i] = p.next();
    }
}

void Engine::step_batch_decode(const BatchSlotStepIn* in, int n, bool, BatchSlotStepOut* out) {
    stub::token_delay();
    for (int i = 0; i < n; ++i) {
        out[i].count = 1;
        out[i].tokens[0] = stub::batch[in[i].slot_id].next();
    }
}

SingleAdaptiveStepOut Engine::step_single_adaptive_slot0(int32_t, int32_t, uint32_t, const SampleParams&,
                                                         PromptLookupIndex*, bool*, bool*) {
    stub::token_delay();
    SingleAdaptiveStepOut out;
    out.count = 1;
    out.tokens[0] = stub::batch[0].next();
    return out;
}

GenerateStats Engine::generate_with_hint(const int32_t* prompt, size_t prompt_len, uint32_t, uint32_t max_new, uint32_t,
                                         int32_t* out, size_t out_cap, TokenCallbackFn cb, void* cb_ctx, VisionInput,
                                         float* logits_out) {
    stub::shared->exclusive_calls += 1;
    stub::Playback p;
    stub::begin(p, stub::decode(prompt, prompt_len));
    std::this_thread::sleep_for(std::chrono::milliseconds(stub::shared->prefill_ms));

    // A partial character (0xE2) is among the most likely tokens.
    std::vector<float> logits(VOCAB_UNPADDED, 0.0f);
    logits[stub::tokenizer.byte_to_id['A']] = 9.0f;
    logits[stub::tokenizer.byte_to_id[0xE2]] = 8.0f;
    for (const char ws : {' ', '\t', '\r', '\n'}) logits[stub::tokenizer.byte_to_id[static_cast<uint8_t>(ws)]] = -9.0f;
    if (logits_out) std::copy(logits.begin(), logits.end(), logits_out);

    GenerateStats st;
    st.prompt_tokens = static_cast<uint32_t>(prompt_len);
    st.prefill_ms = 1.0;
    st.decode_ms = 1.0;
    while (st.generated_tokens < max_new) {
        int32_t tok = p.next();
        if (constraint.choose) {
            const int32_t proposed = tok;
            tok = constraint.choose(constraint.ctx, proposed, nullptr);
            if (tok == kConstraintNeedLogits) tok = constraint.choose(constraint.ctx, proposed, logits.data());
        }
        if (st.generated_tokens < out_cap) out[st.generated_tokens] = tok;
        st.generated_tokens += 1;
        st.last_token_id = tok;
        stub::shared->tokens += 1;
        if ((cb && !cb(cb_ctx, tok)) || tok == EOS_TOKEN) break;
        stub::token_delay();
    }
    st.spec_steps = st.generated_tokens;
    st.total_drafts = st.total_accepted = st.generated_tokens * static_cast<uint32_t>(stub::shared->exclusive_calls);
    return st;
}

GenerateStats Engine::generate(const int32_t* prompt, size_t prompt_len, uint32_t max_new, uint32_t drafts, int32_t* out,
                               size_t out_cap, TokenCallbackFn cb, void* cb_ctx, VisionInput vision, float* logits_out) {
    return generate_with_hint(prompt, prompt_len, 0, max_new, drafts, out, out_cap, cb, cb_ctx, vision, logits_out);
}

void PreprocessedImage::deinit() {
    if (!patches) return;
    std::free(patches);
    patches = nullptr;
    stub::shared->images_freed += 1;
}

bool preprocess_image_source(std::string_view, PreprocessedImage& out, uint64_t deadline_ns) {
    const uint64_t done = clock_monotonic_ns() + static_cast<uint64_t>(stub::shared->image_ms) * 1000000ULL;
    while (clock_monotonic_ns() < done) {
        if (deadline_ns != 0 && clock_monotonic_ns() >= deadline_ns) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    out.grid_rows = out.grid_cols = out.num_tokens = 1;
    out.num_patches = 4;
    out.patches = static_cast<__nv_bfloat16*>(std::malloc(64));
    stub::shared->images_made += 1;
    return true;
}

bool preprocess_image_source(std::string_view src, PreprocessedImage& out, bool) {
    return preprocess_image_source(src, out, uint64_t{0});
}

}  // namespace squid

extern "C" {
cudaError_t cudaFree(void*) { return cudaSuccess; }
const char* cudaGetErrorString(cudaError_t) { return "stub"; }
}
