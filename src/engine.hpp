#pragma once

// TigerStyle C++20 Inference Engine calling Blackwell CUDA kernels directly (zero FFI).

#include "config.hpp"
#include "direct_io_uring.hpp"
#include "kernels.hpp"
#include "kv_pager.hpp"
#include "vision.hpp"
#include "vram_arena.hpp"
#include "weights.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>

namespace squid {

using TokenCallbackFn = bool (*)(void* context, int32_t token_id);
using LogitsChunkCallbackFn = bool (*)(void* context, size_t pos_offset, const float* chunk_logits, size_t count);

struct SampleParams {
    float temperature = 0.0f;
    float top_p = 0.95f;
    int32_t top_k = 0;
    uint64_t seed = 0;
};

struct GenerateStats {
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    uint32_t spec_steps = 0;
    uint32_t lookup_steps = 0;
    uint32_t total_drafts = 0;
    uint32_t total_accepted = 0;
    int32_t last_token_id = -1;
};

// Host-side token filter for constrained decoding (response_format). While `choose` is set,
// generate() runs without speculative drafts and calls it for every token the GPU picked.
// `choose` is first called with logits == nullptr: return `proposed` to accept it, another
// token id to replace it, or kConstraintNeedLogits to be called again with that step's
// post-softcap logits row copied into `host_logits` ([VOCAB_UNPADDED]).
constexpr int32_t kConstraintNeedLogits = -2;
struct TokenConstraint {
    int32_t (*choose)(void* ctx, int32_t proposed, const float* logits) = nullptr;
    void* ctx = nullptr;
    float* host_logits = nullptr;
};

struct VisionInput {
    const float* d_embeds = nullptr;
    size_t count = 0;
};

struct PromptLookupIndex {
    static constexpr size_t kHistCap = 8192;
    static constexpr size_t kHistMask = kHistCap - 1;
    static constexpr size_t kTableCap = 16384;
    static constexpr size_t kTableMask = kTableCap - 1;
    static constexpr uint32_t kMinMatchLen = 16;

    int32_t hist[kHistCap]{};
    uint32_t count = 0;
    uint16_t gen = 0;
    uint64_t table_hash[kTableCap]{};
    uint32_t table_pos0[kTableCap]{};
    uint32_t table_pos1[kTableCap]{};
    uint16_t table_gen[kTableCap]{};

    void reset() {
        count = 0;
        gen = static_cast<uint16_t>(gen + 1);
        if (gen == 0) {
            std::memset(table_gen, 0, sizeof(table_gen));
            gen = 1;
        }
    }

    static inline uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t h = static_cast<uint64_t>(static_cast<int64_t>(a)) * 0x9E3779B97F4A7C15ULL;
        h = (h ^ static_cast<uint64_t>(static_cast<int64_t>(b))) * 0xBF58476D1CE4E5B9ULL;
        h = (h ^ static_cast<uint64_t>(static_cast<int64_t>(c))) * 0x94D049BB133111EBULL;
        h = (h ^ static_cast<uint64_t>(static_cast<int64_t>(d))) * 0x9E3779B97F4A7C15ULL;
        return h ^ (h >> 31);
    }

    inline int32_t at(uint32_t abs_idx) const { return hist[abs_idx & kHistMask]; }

    void push(int32_t tok) {
        const uint32_t idx = count;
        hist[idx & kHistMask] = tok;
        count = idx + 1;
        if (count >= 4) {
            const uint64_t h = hash4(at(count - 4), at(count - 3), at(count - 2), at(count - 1));
            const size_t slot = static_cast<size_t>(h & kTableMask);
            if (table_gen[slot] == gen && table_hash[slot] == h) {
                table_pos1[slot] = table_pos0[slot];
                table_pos0[slot] = count;
            } else {
                table_hash[slot] = h;
                table_pos0[slot] = count;
                table_pos1[slot] = 0;
                table_gen[slot] = gen;
            }
        }
    }

    bool match(int32_t out_drafts[MTP_MAX_DRAFTS]) const {
        const uint32_t n = count;
        if (n < kMinMatchLen + MTP_MAX_DRAFTS + 1) return false;
        const uint64_t h = hash4(at(n - 4), at(n - 3), at(n - 2), at(n - 1));
        const size_t slot = static_cast<size_t>(h & kTableMask);
        if (table_gen[slot] != gen || table_hash[slot] != h) return false;

        const uint32_t cand = (table_pos0[slot] == n) ? table_pos1[slot] : table_pos0[slot];
        if (cand < kMinMatchLen) return false;
        if (cand + MTP_MAX_DRAFTS >= n) return false;
        const uint32_t win_lo = (n > kHistCap) ? (n - static_cast<uint32_t>(kHistCap)) : 0;
        if (cand - kMinMatchLen < win_lo) return false;

        for (uint32_t k = 1; k <= kMinMatchLen; ++k) {
            if (at(cand - k) != at(n - k)) return false;
        }
        for (uint32_t j = 0; j < MTP_MAX_DRAFTS; ++j) {
            out_drafts[j] = at(cand + j);
        }
        return true;
    }
};

constexpr size_t PREFIX_CHECKPOINT_COUNT = 4;
constexpr uint32_t SIDE_SHIELD_MAX_TOKENS = 4096;
constexpr uint32_t PREFILL_BATCH_MAX = 2048;
constexpr uint32_t PREFILL_LOCAL_ATTN_SUB = 256;
constexpr uint32_t PREFILL_SUB_CHUNKS_MAX = PREFILL_BATCH_MAX / MTP_BLOCK_SIZE; // 256

struct LookupDraft {
    int32_t tokens[MTP_MAX_DRAFTS];
    int32_t is_delta;
};

struct DecodeResult {
    int32_t tokens[MTP_BLOCK_SIZE];
    int32_t accepted_count;
    int32_t verify_width;
};

struct MtpRampPolicy {
    // Draft count per active sequence at concurrency C = 1..MAX_BATCH_SLOTS.
    // Tuned by autoresearch to maximize aggregate throughput while preserving C=1 speed.
    uint32_t drafts_by_c[MAX_BATCH_SLOTS + 1] = {0, 7, 1, 1, 1, 0, 0, 0, 0};
    uint32_t prefill_chunk_tokens = 1024;
    bool commit_dspark_in_batch = true;
};

struct KVPagePool {
    uint32_t total_pages = 0;
    uint32_t free_count = 0;
    int32_t free_stack[MAX_KV_PAGES]{};
    int32_t slot_pages[MAX_BATCH_SLOTS][MAX_KV_PAGES]{};
    uint32_t slot_num_pages[MAX_BATCH_SLOTS]{};

    void init(uint32_t total_tokens) {
        total_pages = std::min<uint32_t>(total_tokens / static_cast<uint32_t>(KV_PAGE_SIZE),
                                         static_cast<uint32_t>(MAX_KV_PAGES));
        reset_all();
    }

    void reset_all() {
        free_count = total_pages;
        for (uint32_t i = 0; i < total_pages; ++i) {
            free_stack[i] = static_cast<int32_t>(total_pages - 1 - i);
        }
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) slot_num_pages[s] = 0;
    }

    uint32_t needed_pages_for(uint32_t tokens) const {
        return (tokens + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
    }

    bool can_fit(int slot, uint32_t needed_tokens) const {
        const uint32_t np = needed_pages_for(needed_tokens);
        if (np > static_cast<uint32_t>(MAX_KV_PAGES)) return false;
        if (np <= slot_num_pages[slot]) return true;
        return (np - slot_num_pages[slot]) <= free_count;
    }

    void release_slot(int slot) {
        while (slot_num_pages[slot] > 0) {
            free_stack[free_count++] = slot_pages[slot][--slot_num_pages[slot]];
        }
    }
};

struct BatchSlotStepIn {
    int32_t slot_id = 0;
    int32_t pos = 0;
    int32_t anchor = 0;
    uint32_t drafts_k = 0;
    bool use_mtp = false;
    SampleParams sample{};
};

struct BatchSlotStepOut {
    int32_t tokens[MTP_BLOCK_SIZE]{};
    uint32_t count = 0;
    uint32_t drafts = 0;
    uint32_t accepted = 0;
};

struct SingleAdaptiveStepOut {
    int32_t tokens[MTP_BLOCK_SIZE]{};
    uint32_t count = 0;
    uint32_t drafts = 0;
    uint32_t accepted = 0;
    bool used_lookup = false;
};

constexpr uint32_t BATCH_H2D_RING = 4;

struct BatchStepH2D {
    BatchTokenMeta tok_meta[MTP_BLOCK_SIZE];
    BatchSeqMeta seq_meta[MAX_BATCH_SLOTS];
    int32_t tokens[MTP_BLOCK_SIZE];
    int32_t slot_pos[MAX_BATCH_SLOTS];
    int32_t slot_anchor[MAX_BATCH_SLOTS];
    SampleConfig sample_cfgs[MAX_BATCH_SLOTS];
};

struct BatchStepD2H {
    int32_t next_tokens[MTP_BLOCK_SIZE];
    int32_t draft_tokens[MTP_BLOCK_SIZE];
};

struct PrefillSlotChunk {
    int slot_id = 0;
    const int32_t* prompt_tokens = nullptr;
    uint32_t start_pos = 0;
    uint32_t chunk_len = 0;
    bool is_final = false;
    bool use_mtp = false;
    SampleParams sample{};
};

constexpr size_t BATCH_GRAPH_CACHE_MAX = 128;
struct BatchGraphEntry {
    bool valid = false;
    int32_t B = 0;
    int32_t num_seqs = 0;
    int32_t w_bucket = 0;
    int32_t ctx_bucket = 2;
    bool commit_dspark = false;
    bool is_verify = false;
    uint64_t draft_sig = 0;
    uint64_t last_used = 0;
    cudaGraphExec_t exec = nullptr;
};

struct LocalStateCheckpoint {
    uint32_t pos = 0;
    bool valid = false;
    uint8_t* data = nullptr;
};

struct GlobalKVBytes {
    size_t data;
    size_t scale;
};

inline GlobalKVBytes global_kv_bytes_for_tokens(KVFormat fmt, uint32_t token_count) {
    const size_t tc = token_count;
    switch (fmt) {
        case KVFormat::BF16: return {tc * KV_DIM * 2, 0};
        case KVFormat::FP8:  return {tc * KV_DIM, tc * NUM_KV_HEADS * 2};
        case KVFormat::Q4:
        case KVFormat::Q4D4: return {tc * (KV_DIM / 2), tc * KV_Q4_SCALES_PER_TOK * 2};
    }
    SQUID_ASSERT(false);
    return {0, 0};
}

inline uint32_t dspark_global_kv_cap(uint32_t context_tokens_max) {
    return (context_tokens_max > 524288u) ? 65536u : context_tokens_max;
}

inline size_t compute_global_kv_prefix_bytes_for_config(
    KVFormat fmt, uint32_t token_count, uint32_t num_global_visits,
    bool has_dspark, uint32_t ds_global_kv_cap) {
    const GlobalKVBytes sz = global_kv_bytes_for_tokens(fmt, token_count);
    size_t total = static_cast<size_t>(num_global_visits) * (2 * sz.data + 2 * sz.scale);
    if (has_dspark) {
        const uint32_t ds_tokens = std::min(token_count, ds_global_kv_cap);
        const GlobalKVBytes dsz = global_kv_bytes_for_tokens(fmt, ds_tokens);
        total += 2 * dsz.data + 2 * dsz.scale;
    }
    return total;
}

// A conversation's prefix state parked while another conversation uses the GPU:
// its tokens, the global-layer KV for those tokens, and its local-state checkpoints.
// Starts in host RAM and spills to an unlinked temp file after PARK_DISK_SPILL_NS.
struct ParkedSession {
    bool valid = false;
    bool use_mtp = false;
    bool on_disk = false;
    bool probation = false;     // parked by a batched request and not reused yet
    uint64_t adapter_uid = 0;   // LoRA adapter the KV was computed under (0 = base model)
    std::string adapter_name;
    uint8_t adapter_fingerprint[32]{};
    uint64_t last_used = 0;
    uint64_t parked_ns = 0;     // monotonic timestamp when parked or last restored
    uint32_t len = 0;
    int32_t* tokens = nullptr;
    uint32_t tokens_cap = 0;
    uint8_t* global_kv = nullptr;
    size_t global_kv_bytes = 0;
    size_t global_kv_cap = 0;
    uint32_t kv_cap_tokens = 0; // global_kv is laid out for this many tokens, so a longer prefix can be appended
    int disk_fd = -1;
    DirectIoFile disk_file{};
    bool has_checksum = false;
    uint8_t data_sha256[32]{};
    LocalStateCheckpoint checkpoints[PREFIX_CHECKPOINT_COUNT]{};
};
constexpr uint32_t PARKED_SESSIONS_MAX = 8;
constexpr uint32_t PARK_MIN_TOKENS = 1024;   // shorter conversations are cheap to re-prefill
// End of a recent batched prompt. A later prompt that extends it belongs to a returning conversation.
struct PromptEnd {
    uint64_t hash = 0;
    uint64_t clock = 0;
    uint32_t len = 0; // 0 = unused
};
constexpr size_t PROMPT_END_HISTORY = 64;

constexpr uint64_t PARK_STALE_NS = 5ULL * 60ULL * 1000000000ULL; // idle this long: free to replace
constexpr uint64_t PARK_DISK_SPILL_NS = 10ULL * 60ULL * 1000000000ULL; // 10 minutes
constexpr size_t PARK_STAGE_BYTES = 2ULL * kDirectIoFixedChunkBytes;   // 2 MiB reusable pinned ping-pong buffer (2 x 1 MiB)

struct PrefixCache {
    bool enabled = false;
    uint32_t parked_count = 0;
    uint64_t use_clock = 0;
    PromptEnd prompt_ends[PROMPT_END_HISTORY]{};
    uint32_t prompt_end_next = 0;
    ParkedSession parked[PARKED_SESSIONS_MAX]{};
    size_t local_state_bytes = 0;
    int32_t* session_tokens = nullptr;
    uint32_t session_len = 0;
    bool session_use_mtp = false;
    uint64_t session_adapter_uid = 0; // LoRA adapter the live session's KV was computed under
    std::string session_adapter_name;
    uint8_t session_adapter_fingerprint[32]{};
    int32_t gpu_live_at_pos = -1;
    LocalStateCheckpoint checkpoints[PREFIX_CHECKPOINT_COUNT]{};
    uint8_t* side_shield_buf = nullptr;
    size_t side_shield_bytes = 0;
    uint8_t* disk_stage_buf = nullptr;
    size_t disk_stage_bytes = 0;
    DirectIoRing disk_io{};
    cudaEvent_t disk_h2d_events[2]{};
    std::string session_dir;
    std::string model_id;
};

// Guards Engine::lora_slots (name, loaded, refs) against concurrent load/unload/acquire.
std::mutex& lora_slots_mutex();

// LoRA modules of one decoder layer (device arenas hold LORA_MAX_ADAPTERS adapters each).
struct LoraLayerModules {
    LoraModule attn[5]; // 0 QRGS, 1 K, 2 V, 3 K conv taps, 4 V conv taps (taps: global layers only)
    LoraModule o;
    LoraModule ctrl_down[4];   // loop layers only; streams 0 q, 1 k, 2 v, 3 mlp
    LoraModule ctrl_forget[4];
    LoraModule ctrl_gain[4];
};

struct LoraAdapterSlot {
    bool loaded = false;
    std::string name;
    std::string path;
    uint64_t uid = 0;     // unique per load, keys KV reuse
    uint8_t fingerprint[32]{}; // SHA-256 of adapter weights + config (persists across restarts)
    int rank = 0;
    float alpha = 0.0f;
    float scale = 0.0f;
    int refs = 0;         // requests currently using the adapter
};

// Captured graphs whose target forwards include (or not) the LoRA launches.
struct TargetGraphSet {
    cudaGraphExec_t b1 = nullptr;
    cudaGraphExec_t spec[MTP_MAX_DRAFTS + 1]{};
    cudaGraphExec_t verify_b8 = nullptr;
    AdaptiveGraph* adaptive = nullptr;
    float adaptive_threshold = -1.0f;
    cudaGraphExec_t prefill_b8[2]{};
    BatchGraphEntry batch[BATCH_GRAPH_CACHE_MAX]{};
};

struct Engine {
    const LoadedModel* model = nullptr;
    uint32_t context_tokens_max = 0;
    uint32_t max_batch_slots = 1;
    uint32_t max_dspark_slots = 1;
    bool use_graphs = true;
    KVFormat kv_format = KVFormat::BF16;
    uint32_t qbox_topk = 0;
    uint32_t qbox_sel_stride = 0;
    uint32_t qbox_num_pages = 0;
    int32_t current_position = 0;
    VisitInfo schedule[NUM_VISITS]{};
    KVPagePool kv_pool{};
    KvPager kv_pager{};
    bool identity_page_table_ready = false;

    VRAMArena arena{};
    cudaStream_t stream = nullptr;
    cudaStream_t aux_stream = nullptr;
    cudaEvent_t fork_event = nullptr;
    cudaEvent_t join_event = nullptr;
    cudaEvent_t done_event = nullptr;

    // Cached CUDA Graphs
    cudaGraphExec_t b1_graph_exec = nullptr;
    cudaGraphExec_t spec_graph_exec[MTP_MAX_DRAFTS + 1]{};
    cudaGraphExec_t draft_graph_exec = nullptr;
    cudaGraphExec_t verify_b8_graph_exec = nullptr;
    AdaptiveGraph* adaptive_graph = nullptr;
    float draft_graph_threshold = -1.0f;
    float adaptive_graph_threshold = -1.0f;
    float spec_threshold = 0.75f;
    bool use_prompt_lookup = true;
    cudaGraphExec_t prefill_b8_graph_exec[2]{};
    BatchGraphEntry batch_graphs[BATCH_GRAPH_CACHE_MAX]{};
    uint64_t batch_graph_clock = 0;

    // Pinned coherent decode results, lookup draft staging, and batched step IO
    DecodeResult* h_decode_result = nullptr;
    DecodeResult* d_decode_result = nullptr;
    LookupDraft* h_lookup_draft = nullptr;
    LookupDraft* d_lookup_draft = nullptr;
    BatchStepH2D* h_batch_h2d = nullptr;      // pinned ring [BATCH_H2D_RING]
    BatchStepH2D* d_batch_h2d = nullptr;      // contiguous device struct in arena
    BatchStepD2H* h_batch_d2h = nullptr;      // mapped zero-copy host view
    BatchStepD2H* d_batch_d2h = nullptr;      // mapped zero-copy device view

    // Continuous batching device metadata (pointers into d_batch_h2d / d_batch_d2h / arena)
    int32_t* d_page_table = nullptr;          // [MAX_BATCH_SLOTS * MAX_KV_PAGES]
    BatchTokenMeta* d_tok_meta = nullptr;     // [MTP_BLOCK_SIZE]
    BatchSeqMeta* d_seq_meta = nullptr;       // [MAX_BATCH_SLOTS]
    SampleConfig* d_sample_cfgs = nullptr;    // [MAX_BATCH_SLOTS]
    int32_t* d_slot_pos = nullptr;            // [MAX_BATCH_SLOTS]
    int32_t* d_slot_anchor = nullptr;         // [MAX_BATCH_SLOTS]
    int32_t* d_slot_drafts = nullptr;         // [MAX_DSPARK_SLOTS * MTP_MAX_DRAFTS]
    int32_t* d_batch_draft_tokens = nullptr;  // [MTP_BLOCK_SIZE]

    PrefixCache prefix_cache{};
    PromptLookupIndex prompt_lookup{};
    uint32_t swa_replay_tokens = 0;  // 0 = disabled; >= SWA_WINDOW enables SWA bounded replay on arbitrary prefix hits

    // Per-visit KV caches and contiguous sconv ring slabs
    int kv_cap[NUM_VISITS]{};
    void* k_cache[NUM_VISITS]{};
    void* v_cache[NUM_VISITS]{};
    __half* k_scale[NUM_VISITS]{};
    __half* v_scale[NUM_VISITS]{};
    float* kv_ring_slab = nullptr;
    float* h_ring_slab = nullptr;
    float* k_ring[NUM_VISITS]{};
    float* v_ring[NUM_VISITS]{};
    float* attn_ring[NUM_VISITS]{};
    float* mlp_ring[NUM_VISITS]{};
    void* qbox_pages_slab = nullptr;
    size_t qbox_pages_slab_bytes = 0;
    KVPageBox* qbox_pages[NUM_VISITS]{};
    int32_t* qbox_sel_pages = nullptr;
    int32_t* qbox_sel_counts = nullptr;

    // DSpark KV caches and f_ring
    int ds_kv_cap[MTP_LAYERS]{};
    void* ds_k_cache[MTP_LAYERS]{};
    void* ds_v_cache[MTP_LAYERS]{};
    __half* ds_k_scale[MTP_LAYERS]{};
    __half* ds_v_scale[MTP_LAYERS]{};
    float* ds_f_ring = nullptr;

    // Activation scratch (B <= 8)
    float* split_buf = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_tokens = nullptr;
    int32_t* d_next_tokens = nullptr;
    int32_t* d_anchor = nullptr;
    int32_t* d_drafts = nullptr;
    float* d_draft_conf = nullptr;

    float* hidden = nullptr;
    float* prelude = nullptr;
    float* partial = nullptr;
    float* blocks = nullptr;
    float* saved = nullptr;
    float* prior_last = nullptr;
    float* attn_in[3]{};
    __half* attn_in_h[3]{};

    float* qrgs = nullptr;
    float* k_proj = nullptr;
    float* v_proj = nullptr;
    float* attn_gated = nullptr;
    __half* attn_gated_h = nullptr;
    float* o_proj = nullptr;
    float* residual = nullptr;
    float* mlp_in = nullptr;
    float* mlp_normed = nullptr;
    __half* mlp_normed_h = nullptr;
    float* ctrl_msg = nullptr;
    float* ctrl_cat = nullptr;
    float* ctrl_d = nullptr;
    float* router_logits = nullptr;
    int32_t* route_ids = nullptr;
    float* route_w = nullptr;
    __half* moe_act_h = nullptr;
    float* moe_down = nullptr;
    float* taps = nullptr;
    float* ds_mix = nullptr;
    float* ds_kv = nullptr;
    float* ds_ws = nullptr;
    float* lm_blk_val = nullptr;
    int32_t* lm_blk_idx = nullptr;
    float* lm_logits = nullptr;
    float* d_draft_probs = nullptr;
    float* d_draft_q_sel = nullptr;
    int32_t* d_draft_is_delta = nullptr;
    SampleConfig* d_sample_cfg = nullptr;
    SampleParams sample_params{};

    // Batched prefill scratch (B <= 2048)
    int32_t* p_tokens = nullptr;
    int32_t* p_pos_vec = nullptr;
    float* p_hidden = nullptr;
    float* p_prelude = nullptr;
    float* p_partial = nullptr;
    float* p_blocks = nullptr;
    float* p_saved = nullptr;
    float* p_prior_last = nullptr;
    float* p_attn_in[3]{};
    __half* p_attn_in_h[3]{};
    float* p_qrgs = nullptr;
    float* p_k_proj = nullptr;
    float* p_v_proj = nullptr;
    __half* p_attn_gated_h = nullptr;
    float* p_o_proj = nullptr;
    float* p_residual = nullptr;
    float* p_mlp_in = nullptr;
    float* p_mlp_normed = nullptr;
    __half* p_mlp_normed_h = nullptr;
    float* p_router_logits = nullptr;
    int32_t* p_route_ids = nullptr;
    float* p_route_w = nullptr;
    int32_t* p_exp_offsets = nullptr;
    int32_t* p_sorted_tok = nullptr;
    int32_t* p_sorted_slot = nullptr;
    float* p_sorted_w = nullptr;
    __half* p_moe_act_h = nullptr;
    float* p_moe_slot_out = nullptr;
    float* p_taps = nullptr;
    __half* p_w_f16 = nullptr;
    __half* p_ctrl_w_f16 = nullptr;
    float* p_ctrl_msg = nullptr;
    __half* p_ctrl_cat_h = nullptr;
    float* p_ctrl_d = nullptr;
    __half* p_ctrl_d_h = nullptr;
    float* p_ctrl_f = nullptr;
    float* p_ctrl_g = nullptr;

    TokenConstraint constraint{};
    using VisionInput = squid::VisionInput;
    VisionInput active_vision{};
    size_t active_vision_cursor = 0;
    int32_t* d_vis_dst = nullptr;
    int32_t* d_vis_src = nullptr;

    // Runtime LoRA adapters. Adapter index -1 = base model.
    int lora_max = 0;                 // adapter slots (0 = LoRA disabled)
    int lora_rank = 0;                // padded rank R of every slot
    LoraLayerModules lora_layers[NUM_LAYERS]{};
    LoraAdapterSlot lora_slots[LORA_MAX_ADAPTERS]{};
    uint64_t lora_next_uid = 1;
    void* lora_arena = nullptr;
    size_t lora_arena_bytes = 0;
    int32_t* h_slot_adapter = nullptr; // pinned [MAX_BATCH_SLOTS]
    int32_t* d_slot_adapter = nullptr; // [MAX_BATCH_SLOTS]
    float* d_lora_scale = nullptr;     // [LORA_MAX_ADAPTERS]
    float* d_lora_tmp = nullptr;       // [LORA_MAX_JOBS][PREFILL_BATCH_MAX][LORA_MAX_SEGS * R]
    int32_t* d_lora_row_slot = nullptr;// [PREFILL_BATCH_MAX]
    float* d_lora_dyn = nullptr;       // [MTP_BLOCK_SIZE][64] decode conv-tap deltas
    float* d_lora_f = nullptr;         // [3][MTP_BLOCK_SIZE][HIDDEN] decode controller forget deltas
    float* d_lora_g = nullptr;         // [3][MTP_BLOCK_SIZE][HIDDEN]
    cudaStream_t lora_stream = nullptr;
    cudaEvent_t lora_detach_events[LORA_MAX_ADAPTERS]{};
    bool lora_detach_recorded[LORA_MAX_ADAPTERS]{};
    bool graph_lora = false;           // target forwards recorded now include LoRA launches
    TargetGraphSet other_graphs{};     // the graph set of the other variant

    // Allocates LoRA arenas for max_adapters adapters of rank <= max_rank. Call after init().
    bool init_lora(int max_adapters, int max_rank, std::string* err);
    // Loads a PEFT adapter directory under `name`; returns its index or -1 (err set).
    int lora_load(const std::string& name, const std::string& dir, std::string* err);
    // Unloads `name`; fails if a request is using it.
    bool lora_unload(const std::string& name, std::string* err);
    // Looks up `name` and takes a reference: returns its index, or -1 when not loaded.
    int lora_acquire(const std::string& name);
    void lora_release(int adapter);
    // Selects the adapter for a batch slot (stream-ordered H2D before the next forward).
    void set_slot_adapter(int slot, int adapter);
    uint64_t active_adapter_uid(int slot) const;
    void active_adapter_info(int slot, uint64_t* out_uid, std::string* out_name, uint8_t out_fp[32]) const;
    bool slot_uses_lora(int slot) const { return lora_max > 0 && h_slot_adapter[slot] >= 0; }
    // Swaps in the graph set whose target forwards include LoRA (true) or not (false).
    void select_graph_variant(bool lora);
    LoraRowMap lora_row_map(const BatchTokenMeta* tok_meta, const int32_t* row_slot, int fixed_slot, bool active) const;
    void deinit_lora();
    // LoRA launches of one visit (no-ops unless rm.active).
    void lora_attn_in(const LoraRowMap& rm, int layer, bool is_global, const void* xq, const void* xk, const void* xv,
                      bool x_half, float* q_out, float* k_out, float* v_out, float* taps_out, int M);
    void lora_o(const LoraRowMap& rm, int layer, const void* x, bool x_half, float* y, int M);
    LoraCtrlHook lora_ctrl_hook(const LoraRowMap* rm, int layer, int first_stream, int n_streams) const;

    bool init(const LoadedModel* loaded, uint32_t max_ctx, bool graphs, KVFormat kv_fmt, uint32_t batch_slots = 1, uint32_t qbox_topk_in = 0);
    // Optional 3-tier KV paging (VRAM -> Host RAM -> NVMe) over the initialized global KV pool.
    bool init_kv_pager(const KvPagerConfig& cfg);
    bool can_admit_slot_kv(int slot_id, uint32_t needed_tokens) const;
    // Runtime arena bytes init() would allocate for this context/KV/slot configuration.
    static uint64_t runtime_vram_bytes_for(const LoadedModel* loaded, uint32_t max_ctx, KVFormat kv_fmt, uint32_t batch_slots, uint32_t qbox_topk_in = 0);
    // LoRA arena bytes init_lora() would allocate for max_adapters of rank <= max_rank.
    static uint64_t lora_vram_bytes_for(int max_adapters, int max_rank);
    // Largest context <= max_ctx (multiple of 4096 tokens, >= 4096) whose runtime arena fits in the
    // device memory left after weights (minus any extra_reserve_bytes such as LoRA arena);
    // 0 if even 4096 tokens does not fit.
    static uint32_t fit_context_tokens(const LoadedModel* loaded, uint32_t max_ctx, KVFormat kv_fmt, uint32_t batch_slots, uint32_t qbox_topk_in = 0, uint64_t extra_reserve_bytes = 0);
    void deinit();
    void reset();
    void reset_local_rings();
    void enable_prefix_cache(uint32_t parked_sessions = 3, std::string_view session_dir = "", std::string_view model_id = "");
    uint32_t reload_persistent_sessions();
    uint32_t spill_stale_parked_sessions(uint64_t timeout_ns = PARK_DISK_SPILL_NS, int32_t exclude_slot = -1);

    // Continuous batching & Paged KV API
    void ensure_identity_page_table_slot0();
    void release_live_prefix_cache(bool park_first = true, int32_t keep_parked_slot = -1);
    void reset_slot(int slot_id, int32_t keep_parked_slot = -1);
    bool ensure_slot_kv(int slot_id, uint32_t needed_tokens);
    void release_slot_kv(int slot_id);
    // Prefix reuse for batch slots, backed by the parked conversations.
    // Records this prompt's end and returns the clock of the latest earlier prompt it extends (0 = none).
    uint64_t note_prompt_end(uint64_t adapter_uid, const int32_t* prompt, uint32_t len);
    // protect_parked_match: the parked slot reset_slot() must keep when it parks the live session
    // (-1 = none). Call before reset_slot().
    // restore_slot_prefix: after reset_slot(), set_slot_adapter() and ensure_slot_kv(prompt_len),
    // loads the longest usable parked prefix and returns its length (0 = none).
    // park_slot_prefix: parks prompt[0, len) of a slot whose state is exactly at position len.
    int32_t protect_parked_match(int slot_id, const int32_t* prompt, uint32_t prompt_len, bool use_mtp);
    uint32_t restore_slot_prefix(int slot_id, const int32_t* prompt, uint32_t prompt_len, bool use_mtp);
    void park_slot_prefix(int slot_id, const int32_t* prompt, uint32_t len, bool use_mtp, bool system_prefix);
    int32_t prefill_slot_chunk(
        int slot_id,
        const int32_t* prompt_tokens,
        uint32_t start_pos,
        uint32_t chunk_len,
        bool is_final,
        bool use_mtp,
        const SampleParams& sp,
        float* out_first_logits = nullptr);
    void prefill_multi_slot_chunk(
        const PrefillSlotChunk* chunks,
        int num_chunks,
        int32_t* out_first_tokens);
    SingleAdaptiveStepOut step_single_adaptive_slot0(
        int32_t pos,
        int32_t anchor,
        uint32_t max_rem,
        const SampleParams& sp,
        PromptLookupIndex* lookup,
        bool* draft_in_flight,
        bool* sample_cfg_uploaded);
    void sync_stream_for_batch();
    void step_batch_decode(
        const BatchSlotStepIn* slots,
        int num_seqs,
        bool commit_dspark_when_k0,
        BatchSlotStepOut* out);

    // Encode preprocessed images into a newly cudaMalloc'd GPU FP32 buffer [total_tokens, HIDDEN].
    // Caller must free with cudaFree(). Returns nullptr if vision weights are unavailable or empty.
    float* encode_images(const PreprocessedImage* images, size_t n_images, size_t* out_total_tokens);

    GenerateStats generate(
        const int32_t* prompt, size_t prompt_len,
        uint32_t max_new_tokens, uint32_t num_drafts,
        int32_t* out_tokens, size_t out_cap,
        TokenCallbackFn on_token = nullptr, void* cb_ctx = nullptr,
        VisionInput vision = {},
        float* out_first_logits = nullptr);

    GenerateStats generate_with_hint(
        const int32_t* prompt, size_t prompt_len,
        uint32_t system_prefix_hint,
        uint32_t max_new_tokens, uint32_t num_drafts,
        int32_t* out_tokens, size_t out_cap,
        TokenCallbackFn on_token = nullptr, void* cb_ctx = nullptr,
        VisionInput vision = {},
        float* out_first_logits = nullptr);

    double bench_step_at_pos(int32_t sim_pos, uint32_t num_drafts, uint32_t iterations);

    bool eval_logits_streaming(
        const int32_t* tokens, size_t count,
        float* chunk_buf, size_t chunk_buf_len,
        LogitsChunkCallbackFn on_chunk, void* cb_ctx);

private:
    void deinit_prefix_cache();
    size_t compute_local_state_bytes() const;
    size_t compute_global_kv_prefix_bytes(uint32_t token_count) const;
    void save_local_state_checkpoint(size_t slot_idx, uint32_t pos);
    void restore_local_state_checkpoint(size_t slot_idx);
    void copy_global_kv_shield(uint32_t token_count, bool save_d2h);
    void rebuild_qbox_pages(uint32_t token_count);
    void rebuild_qbox_pages(uint32_t token_count, const int32_t* page_table);
    bool ensure_slot_kv_written(int slot_id, uint32_t needed_tokens, uint32_t written_tokens);
    void copy_local_state(int slot_id, uint8_t* buf, bool save_d2h, bool with_dspark);
    void copy_slot_global_kv(int slot_id, uint8_t* buf, uint32_t layout_tokens, uint32_t token_count, bool save_d2h, bool with_dspark, uint32_t from_token = 0);
    bool load_parked_session_to_ram(uint32_t slot);
    bool prepare_parked_buffers(uint32_t slot, uint32_t len);
    int32_t find_parked_match(uint64_t uid, const int32_t* prompt, uint32_t prompt_len, bool use_mtp, uint32_t* out_start) const;
    void copy_global_kv(uint8_t* buf, size_t buf_cap, uint32_t token_count, bool save_d2h, uint32_t layout_tokens = 0);
    void compact_parked_kv(ParkedSession& ps);
    bool copy_global_kv_from_disk(DirectIoFile& file, uint32_t token_count, uint64_t* out_end_off, Sha256State* out_sha = nullptr);
    bool spill_parked_session_to_disk(uint32_t slot);
    void park_live_session(int32_t exclude_slot, uint32_t reusable_len = 0);
    void restore_parked_session(uint32_t slot, bool keep_parked = false);
    void select_session_for_prompt(const int32_t* prompt, uint32_t prompt_len, uint32_t max_new_tokens, bool use_mtp, bool prefix_cache_usable);
    void scatter_chunk_vision(const int32_t* host_tokens, int batch_size, float* target_hidden);

    void alloc_kv_pair(uint32_t cap_tokens, KVFormat fmt, void** k_out, void** v_out, __half** ks_out, __half** vs_out);

    uint32_t prefill_range(const int32_t* prompt, uint32_t start_i, uint32_t end_i, bool use_mtp, bool compute_last_lm);
    uint32_t prefill_final_range(const int32_t* prompt, uint32_t start_i, uint32_t prompt_len, bool use_mtp);
    void prefill_chunk_batched(const int32_t* prompt, uint32_t start_i, uint32_t chunk_len, bool commit_dspark);
    void prefill_chunk_batched_slot(int slot_id, const int32_t* prompt, uint32_t start_pos, uint32_t chunk_len, bool commit_dspark,
                                    bool preserve_global_kv = false, int local_min_k_pos = 0);
    void record_target_forward(int32_t batch_size, bool commit_dspark, bool compute_lm_head, bool is_verify, const int32_t* host_tokens = nullptr);
    void record_batched_target_forward(int32_t batch_size, int32_t num_seqs, int32_t max_seq_width, bool commit_dspark, bool compute_lm_head, bool is_verify, int32_t ctx_bucket = 2);
    cudaGraphExec_t get_or_capture_batch_graph(
        int32_t batch_size, int32_t num_seqs, int32_t max_seq_width, bool commit_dspark, bool is_verify,
        int32_t ctx_bucket = 2, uint64_t draft_sig = 0, const BatchSlotStepIn* spec_slots = nullptr);

    void ensure_b1_graph();
    void ensure_prefill_b8_graph(bool commit_dspark);
    void ensure_spec_graph(uint32_t num_drafts);
    void ensure_adaptive_graphs();
};

} // namespace squid
