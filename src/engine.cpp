#include "engine.hpp"

#include "tiger.hpp"
#include "lora.hpp"
#include <algorithm>
#include <array>
#include <initializer_list>
#include <mutex>
#include <string>
#include <vector>
#include <cstdio>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>

namespace squid {

namespace {

struct PrefillPoolLayout {
    uint64_t off_moe_slot_out;
    uint64_t off_moe_act_h;
    uint64_t off_mlp_normed_h;
    uint64_t off_router_logits;
    uint64_t off_w_f16;
    uint64_t off_ctrl_w_f16;
    uint64_t off_attn_in_h[3];
    uint64_t off_attn_in[3];
    uint64_t off_mlp_in;
    uint64_t off_ctrl_msg;
    uint64_t off_ctrl_cat_h;
    uint64_t off_ctrl_d;
    uint64_t off_ctrl_d_h;
    uint64_t off_ctrl_f;
    uint64_t off_ctrl_g;
    uint64_t off_qrgs;
    uint64_t off_k_proj;
    uint64_t off_v_proj;
    uint64_t off_attn_gated_h;
    uint64_t off_o_proj;
    uint64_t off_mlp_normed;
    uint64_t total_bytes;
};

uint64_t compute_dspark_ws_floats(const ModelWeights& mw) {
    if (!mw.dspark.loaded) return 0;
    const uint64_t vd = static_cast<uint64_t>(mw.dspark.draft_vocab_size);
    // Sized for up to MAX_DSPARK_SLOTS (4) concurrent 8-row DSpark blocks (32 rows) + Markov scratch
    constexpr uint64_t kFixedFloats = 1179648;
    const uint64_t base_logits_floats = (mw.dspark.unembed_draft.kind == WeightKind::NVFP4)
                                            ? ((static_cast<uint64_t>(MTP_MAX_DRAFTS) * vd + 1) / 2)
                                            : (static_cast<uint64_t>(MTP_MAX_DRAFTS) * vd);
    return kFixedFloats + base_logits_floats;
}

PrefillPoolLayout compute_prefill_pool_layout() {
    constexpr uint64_t a = VRAM_ALIGNMENT;
    constexpr uint64_t pb = PREFILL_BATCH_MAX;
    const uint64_t h_f16 = align_up_u64(pb * HIDDEN * 2, a);
    const uint64_t h_f32 = align_up_u64(pb * HIDDEN * 4, a);

    // Overlay A (Phase 6 MoE + Phase 0 prev_mlp_pending): 18 MiB L2-resident moe_down + 36 MiB moe_act_h!
    const uint64_t off_moe_slot_out = 0;
    const uint64_t off_moe_act_h = off_moe_slot_out + h_f32;
    const uint64_t moe_end = off_moe_act_h + align_up_u64(pb * TOP_K * INTERMEDIATE * 2, a);

    // Overlay B1 (Phase 1: pre-attn depth-norm + 3-stream controller, aliasing mlp_in & ctrl_f/g!)
    uint64_t cur = 0;
    uint64_t off_attn_in_h[3] = {cur, cur + h_f16, cur + 2 * h_f16};
    cur += 3 * h_f16;
    const uint64_t attn_in_h_end = cur;
    uint64_t off_attn_in[3] = {cur, cur + h_f32, cur + 2 * h_f32};
    cur += 3 * h_f32;
    const uint64_t off_mlp_in = off_attn_in[0]; // local MLP/attn never coexists with global 3-stream attn_in
    const uint64_t off_ctrl_msg = cur;
    cur += h_f32;
    const uint64_t off_ctrl_cat_h = cur;
    const uint64_t ctrl_cat_bytes = align_up_u64(pb * 2 * HIDDEN * 2, a);
    // ctrl_f (18 MiB) aliases ctrl_cat_h (18 MiB) after down_gemm reads ctrl_cat_h; ctrl_g (18 MiB) follows.
    const uint64_t off_ctrl_f = off_ctrl_cat_h;
    const uint64_t off_ctrl_g = off_ctrl_f + h_f32;
    cur += std::max(ctrl_cat_bytes, 2 * h_f32);
    const uint64_t off_ctrl_d = cur;
    cur += align_up_u64(pb * GATE_RANK * 4, a);
    const uint64_t off_ctrl_d_h = cur;
    cur += align_up_u64(pb * GATE_RANK * 2, a);
    const uint64_t off_ctrl_w_f16 = cur;
    const uint64_t ctrl_w_bytes = align_up_u64(static_cast<uint64_t>(GATE_RANK) * 2 * HIDDEN * 2, a);
    cur += ctrl_w_bytes;
    const uint64_t b1_end = cur;

    // Overlay B2 (Phase 2 & 3: QKV GEMMs, sconv, FlashAttention + dense weight scratch)
    uint64_t cur2 = attn_in_h_end;
    const uint64_t off_qrgs = cur2;
    cur2 += align_up_u64(pb * QRGS_OUT_DIM * 4, a);
    const uint64_t off_k_proj = cur2;
    cur2 += align_up_u64(pb * KV_DIM * 4, a);
    const uint64_t off_v_proj = cur2;
    cur2 += align_up_u64(pb * KV_DIM * 4, a);
    const uint64_t off_attn_gated_h = cur2;
    cur2 += align_up_u64(pb * Q_DIM * 2, a);
    const uint64_t off_w_f16 = cur2;
    const uint64_t w_f16_bytes = align_up_u64(static_cast<uint64_t>(QRGS_OUT_DIM) * HIDDEN * 2, a);
    const uint64_t b2_end = off_w_f16 + w_f16_bytes;
    SQUID_ASSERT(b2_end <= off_ctrl_d); // keeps p_ctrl_d free as scratch_taps during global sconv!

    // Overlay B3 (Phase 4 & 5: O proj, attn post, final_norm)
    const uint64_t off_o_proj = 0;
    const uint64_t off_mlp_normed = 0; // only used at visit 47 final_norm after all visits finish
    SQUID_ASSERT(off_o_proj + h_f32 <= off_attn_gated_h);

    const uint64_t off_mlp_normed_h = std::max({moe_end, b1_end, b2_end});
    const uint64_t off_router_logits = off_mlp_normed_h + h_f16;
    const uint64_t total_bytes = off_router_logits + align_up_u64(pb * NUM_EXPERTS * 4, a);

    PrefillPoolLayout l{};
    l.off_moe_slot_out = off_moe_slot_out;
    l.off_moe_act_h = off_moe_act_h;
    l.off_mlp_normed_h = off_mlp_normed_h;
    l.off_router_logits = off_router_logits;
    l.off_w_f16 = off_w_f16;
    l.off_ctrl_w_f16 = off_ctrl_w_f16;
    for (int i = 0; i < 3; ++i) {
        l.off_attn_in_h[i] = off_attn_in_h[i];
        l.off_attn_in[i] = off_attn_in[i];
    }
    l.off_mlp_in = off_mlp_in;
    l.off_ctrl_msg = off_ctrl_msg;
    l.off_ctrl_cat_h = off_ctrl_cat_h;
    l.off_ctrl_d = off_ctrl_d;
    l.off_ctrl_d_h = off_ctrl_d_h;
    l.off_ctrl_f = off_ctrl_f;
    l.off_ctrl_g = off_ctrl_g;
    l.off_qrgs = off_qrgs;
    l.off_k_proj = off_k_proj;
    l.off_v_proj = off_v_proj;
    l.off_attn_gated_h = off_attn_gated_h;
    l.off_o_proj = off_o_proj;
    l.off_mlp_normed = off_mlp_normed;
    l.total_bytes = total_bytes;
    return l;
}

uint64_t compute_runtime_vram_bytes(
    const VisitInfo schedule[NUM_VISITS],
    uint32_t context_tokens_max,
    uint32_t max_batch_slots,
    uint32_t max_dspark_slots,
    KVFormat kv_format,
    bool has_dspark,
    uint64_t draft_vocab_count,
    uint64_t dspark_ws_floats,
    uint32_t qbox_topk) {
    constexpr uint64_t a = VRAM_ALIGNMENT;
    uint64_t total = 0;
    const uint32_t qbox_np = (qbox_topk > 0u) ? qbox_num_pages_for_ctx(context_tokens_max) : 0u;

    uint32_t num_global = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const bool is_glob = schedule[vi].is_global;
        const uint32_t cap = is_glob ? context_tokens_max : (SWA_WINDOW + PREFILL_LOCAL_ATTN_SUB);
        const uint32_t alloc_cap = is_glob ? cap : (cap * max_batch_slots);
        const KVFormat vfmt = is_glob ? kv_format : KVFormat::BF16;
        total += kv_cache_pair_vram_bytes(alloc_cap, vfmt);
        if (is_glob) ++num_global;
    }
    total += align_up_u64(static_cast<uint64_t>(2 * NUM_VISITS) * max_batch_slots * SCONV_RING_SLOTS * KV_DIM * 4, a);
    total += align_up_u64(static_cast<uint64_t>(2 * NUM_VISITS) * max_batch_slots * SCONV_RING_SLOTS * HIDDEN * 4, a);
    if (qbox_topk > 0u) {
        const uint64_t qbox_visit_bytes = align_up_u64(static_cast<uint64_t>(qbox_np) * NUM_KV_HEADS * sizeof(KVPageBox), a);
        total += align_up_u64(static_cast<uint64_t>(num_global) * qbox_visit_bytes, a);
        const uint32_t sel_stride = qbox_sel_capacity(qbox_topk);
        total += align_up_u64(static_cast<uint64_t>(MAX_BATCH_SLOTS) * NUM_KV_HEADS * sel_stride * sizeof(int32_t), a);
        total += align_up_u64(static_cast<uint64_t>(MAX_BATCH_SLOTS) * NUM_KV_HEADS * sizeof(int32_t), a);
    }

    if (has_dspark) {
        for (int ml = 0; ml < MTP_LAYERS; ++ml) {
            const bool is_loc = is_mtp_local_layer(ml);
            const uint32_t cap = is_loc ? (SWA_WINDOW + MTP_BLOCK_SIZE)
                                        : dspark_global_kv_cap(context_tokens_max);
            const uint32_t alloc_cap = is_loc ? (cap * max_dspark_slots) : cap;
            const KVFormat lfmt = is_loc ? KVFormat::BF16 : kv_format;
            total += kv_cache_pair_vram_bytes(alloc_cap, lfmt);
        }
        total += align_up_u64(static_cast<uint64_t>(max_dspark_slots) * SCONV_RING_SLOTS * HIDDEN * 4, a);
    }

    total += align_up_u64(SPLIT_BUFFER_FLOATS * 4, a);

    constexpr uint64_t b = MTP_BLOCK_SIZE;
    total += align_up_u64(4, a); // d_pos
    total += align_up_u64(4, a); // d_anchor
    total += align_up_u64(sizeof(LookupDraft), a);
    if (has_dspark) {
        total += align_up_u64(static_cast<uint64_t>(MTP_MAX_DRAFTS) * 4, a);
    }

    total += 3 * align_up_u64(b * HIDDEN * 4, a);
    total += align_up_u64(b * 4 * HIDDEN * 4, a);
    total += 2 * align_up_u64(b * HIDDEN * 4, a);
    total += 3 * (align_up_u64(b * HIDDEN * 4, a) + align_up_u64(b * HIDDEN * 2, a));

    total += align_up_u64(b * QRGS_OUT_DIM * 4, a);
    total += 2 * align_up_u64(b * KV_DIM * 4, a);
    total += align_up_u64(b * Q_DIM * 4, a);
    total += align_up_u64(b * Q_DIM * 2, a);
    total += 4 * align_up_u64(b * HIDDEN * 4, a);
    total += align_up_u64(b * HIDDEN * 2, a);
    total += align_up_u64(3 * b * HIDDEN * 4, a);
    total += align_up_u64(3 * b * 2 * HIDDEN * 4, a);
    total += align_up_u64(3 * b * GATE_RANK * 4, a);
    total += align_up_u64(b * NUM_EXPERTS * 4, a);
    total += 2 * align_up_u64(b * TOP_K * 4, a);
    total += align_up_u64(b * TOP_K * INTERMEDIATE * 2, a);
    total += align_up_u64(b * HIDDEN * 4, a);
    if (has_dspark) {
        total += align_up_u64(4 * b * HIDDEN * 4, a);
        total += align_up_u64(3 * b * HIDDEN * 4, a);
        total += align_up_u64(b * 2 * KV_DIM * 4, a);
        total += align_up_u64(dspark_ws_floats * 4, a);
    }
    total += 2 * align_up_u64(b * 1024 * 4, a);
    total += align_up_u64(b * VOCAB_UNPADDED * 4, a);
    if (has_dspark) {
        total += align_up_u64(static_cast<uint64_t>(MTP_BLOCK_SIZE) * draft_vocab_count * 4, a);
        total += align_up_u64(static_cast<uint64_t>(MTP_BLOCK_SIZE) * 4, a);
    }
    total += align_up_u64(sizeof(SampleConfig), a);
    total += align_up_u64(static_cast<uint64_t>(MAX_BATCH_SLOTS) * MAX_KV_PAGES * sizeof(int32_t), a);
    total += align_up_u64(sizeof(BatchStepH2D), a);
    total += align_up_u64(static_cast<uint64_t>(MAX_DSPARK_SLOTS) * MTP_MAX_DRAFTS * sizeof(int32_t), a);

    constexpr uint64_t pb = PREFILL_BATCH_MAX;
    total += align_up_u64(pb * 4, a);
    total += align_up_u64(static_cast<uint64_t>(PREFILL_SUB_CHUNKS_MAX) * 4, a);
    total += 3 * align_up_u64(pb * HIDDEN * 4, a);
    total += align_up_u64(pb * 4 * HIDDEN * 4, a);
    total += 2 * align_up_u64(pb * HIDDEN * 4, a);
    total += align_up_u64(pb * HIDDEN * 4, a);
    total += 2 * align_up_u64(pb * TOP_K * 4, a);
    total += align_up_u64(1024 * 4, a);
    total += 3 * align_up_u64(pb * TOP_K * 4, a);
    if (has_dspark) {
        total += align_up_u64(4 * pb * HIDDEN * 4, a);
    }
    total += align_up_u64(compute_prefill_pool_layout().total_bytes, a);
    return total;
}

struct AblationSlice {
    const float* r = nullptr;
    const float* d = nullptr;
    const float* p = nullptr;
};

inline AblationSlice ablation_slice(const LoadedModel& m, bool is_mlp, int vi) {
    if (!m.ablation.active) return {};
    const bool active = is_mlp ? m.ablation.mlp_nonzero[vi] : m.ablation.attn_nonzero[vi];
    if (!active) return {};
    const float* dirs = is_mlp ? m.ablation.mlp_dirs : m.ablation.attn_dirs;
    const float* det = is_mlp ? m.ablation.mlp_det : m.ablation.attn_det;
    const float* params = is_mlp ? m.ablation.mlp_params : m.ablation.attn_params;
    return {
        dirs + static_cast<size_t>(vi) * HIDDEN,
        det ? (det + static_cast<size_t>(vi) * HIDDEN) : nullptr,
        params + static_cast<size_t>(vi) * 4,
    };
}

cudaGraphExec_t end_capture_and_instantiate(cudaStream_t stream) {
    cudaGraph_t graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CUDA_CHECK(cudaGraphDestroy(graph));
    SQUID_ASSERT(exec != nullptr);
    return exec;
}

} // namespace

uint64_t Engine::runtime_vram_bytes_for(const LoadedModel* loaded, uint32_t max_ctx, KVFormat kv_fmt, uint32_t batch_slots, uint32_t qbox_topk_in) {
    SQUID_ASSERT(loaded != nullptr);
    VisitInfo sched[NUM_VISITS];
    build_visit_schedule(sched);
    const uint32_t slots = std::clamp<uint32_t>(batch_slots, 1u, static_cast<uint32_t>(MAX_BATCH_SLOTS));
    uint32_t ds_slots = std::min<uint32_t>(slots, static_cast<uint32_t>(MAX_DSPARK_SLOTS));
    if (dspark_global_kv_cap(max_ctx) < max_ctx) ds_slots = 1;
    const bool has_dspark = loaded->mw.dspark.loaded;
    const uint64_t draft_vocab_count = has_dspark ? static_cast<uint64_t>(loaded->mw.dspark.draft_vocab_size) : 0;
    return compute_runtime_vram_bytes(sched, max_ctx, slots, ds_slots, kv_fmt, has_dspark, draft_vocab_count,
                                      compute_dspark_ws_floats(loaded->mw), qbox_clamp_topk(qbox_topk_in));
}

uint32_t Engine::fit_context_tokens(const LoadedModel* loaded, uint32_t max_ctx, KVFormat kv_fmt, uint32_t batch_slots, uint32_t qbox_topk_in, uint64_t extra_reserve_bytes) {
    constexpr uint32_t kStep = 4096;
    constexpr uint32_t kDsparkSplit = 524288;
    const uint64_t raw_budget = device_allocatable_bytes(loaded->arena.capacity_bytes);
    if (extra_reserve_bytes >= raw_budget) return 0;
    const uint64_t budget = raw_budget - extra_reserve_bytes;
    auto fits = [&](uint32_t ctx) -> bool {
        return ctx > 0 && runtime_vram_bytes_for(loaded, ctx, kv_fmt, batch_slots, qbox_topk_in) <= budget;
    };
    if (fits(max_ctx)) return max_ctx;

    auto search_range = [&](uint32_t lo_steps, uint32_t hi_steps) -> uint32_t {
        if (hi_steps < lo_steps) return 0;
        if (fits(hi_steps * kStep)) return hi_steps * kStep;
        if (!fits(lo_steps * kStep)) return 0;
        uint32_t lo = lo_steps, hi = hi_steps; // invariant: lo fits, hi does not
        while (hi - lo > 1) {
            const uint32_t mid = lo + (hi - lo) / 2;
            if (fits(mid * kStep)) lo = mid; else hi = mid;
        }
        return lo * kStep;
    };

    const uint32_t max_steps = max_ctx / kStep;
    if (max_steps == 0) return 0;
    constexpr uint32_t kSplitSteps = kDsparkSplit / kStep;
    if (max_steps > kSplitSteps) {
        // VRAM drops across 524288 because DSpark global KV clamps to 65536 and ds_slots becomes 1.
        const uint32_t upper = search_range(kSplitSteps + 1, max_steps);
        if (upper > 0) return upper;
        return search_range(1, kSplitSteps);
    }
    return search_range(1, max_steps);
}

bool Engine::init(const LoadedModel* loaded, uint32_t max_ctx, bool graphs, KVFormat kv_fmt, uint32_t batch_slots, uint32_t qbox_topk_in) {
    SQUID_ASSERT(loaded != nullptr);
    // Global KV is addressed through whole pages; a partial last page would have no page-table entry.
    SQUID_ASSERT(max_ctx >= static_cast<uint32_t>(KV_PAGE_SIZE) && max_ctx % static_cast<uint32_t>(KV_PAGE_SIZE) == 0);
    SQUID_ASSERT(max_ctx <= static_cast<uint32_t>(MAX_KV_PAGES) * static_cast<uint32_t>(KV_PAGE_SIZE));
    SQUID_ASSERT(arena.base_ptr == nullptr);

    model = loaded;
    context_tokens_max = max_ctx;
    max_batch_slots = std::clamp<uint32_t>(batch_slots, 1u, static_cast<uint32_t>(MAX_BATCH_SLOTS));
    max_dspark_slots = std::min<uint32_t>(max_batch_slots, static_cast<uint32_t>(MAX_DSPARK_SLOTS));
    // When DSpark's global KV cache is clamped below context_tokens_max (> 524K ctx),
    // it falls back to unpaged ring indexing, so disable multi-slot DSpark to prevent slot collisions.
    if (dspark_global_kv_cap(context_tokens_max) < context_tokens_max) {
        max_dspark_slots = 1;
    }
    use_graphs = graphs;
    kv_format = kv_fmt;
    qbox_topk = qbox_clamp_topk(qbox_topk_in);
    qbox_sel_stride = qbox_sel_capacity(qbox_topk);
    qbox_num_pages = (qbox_topk > 0u) ? qbox_num_pages_for_ctx(context_tokens_max) : 0u;
    build_visit_schedule(schedule);
    kv_pool.init(context_tokens_max);
    identity_page_table_ready = false;

    const bool has_dspark = loaded->mw.dspark.loaded;
    const uint64_t draft_vocab_count = has_dspark ? static_cast<uint64_t>(loaded->mw.dspark.draft_vocab_size) : 0;
    const uint64_t dspark_ws_floats = compute_dspark_ws_floats(loaded->mw);

    const uint64_t runtime_bytes = compute_runtime_vram_bytes(
        schedule, context_tokens_max, max_batch_slots, max_dspark_slots,
        kv_format, has_dspark, draft_vocab_count, dspark_ws_floats, qbox_topk);
    if (!check_device_memory(loaded->arena.capacity_bytes, runtime_bytes)) return false;

    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&fork_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&join_event, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&done_event, cudaEventDisableTiming));

    arena.init(runtime_bytes);

    uint32_t num_global = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const bool is_glob = schedule[vi].is_global;
        const uint32_t cap = is_glob ? context_tokens_max : (SWA_WINDOW + PREFILL_LOCAL_ATTN_SUB);
        const uint32_t alloc_cap = is_glob ? cap : (cap * max_batch_slots);
        const KVFormat vfmt = is_glob ? kv_format : KVFormat::BF16;
        kv_cap[vi] = static_cast<int>(cap);
        alloc_kv_pair(alloc_cap, vfmt, &k_cache[vi], &v_cache[vi], &k_scale[vi], &v_scale[vi]);
        if (is_glob) ++num_global;
    }
    kv_ring_slab = arena.alloc_many<float>(static_cast<uint64_t>(2 * NUM_VISITS) * max_batch_slots * SCONV_RING_SLOTS * KV_DIM);
    h_ring_slab = arena.alloc_many<float>(static_cast<uint64_t>(2 * NUM_VISITS) * max_batch_slots * SCONV_RING_SLOTS * HIDDEN);
    {
        const size_t kv_stride = static_cast<size_t>(max_batch_slots) * SCONV_RING_SLOTS * KV_DIM;
        const size_t h_stride = static_cast<size_t>(max_batch_slots) * SCONV_RING_SLOTS * HIDDEN;
        for (int vi = 0; vi < NUM_VISITS; ++vi) {
            k_ring[vi] = kv_ring_slab + static_cast<size_t>(2 * vi) * kv_stride;
            v_ring[vi] = kv_ring_slab + static_cast<size_t>(2 * vi + 1) * kv_stride;
            attn_ring[vi] = h_ring_slab + static_cast<size_t>(2 * vi) * h_stride;
            mlp_ring[vi] = h_ring_slab + static_cast<size_t>(2 * vi + 1) * h_stride;
            qbox_pages[vi] = nullptr;
        }
    }
    if (qbox_topk > 0u) {
        const uint64_t qbox_visit_bytes = align_up_u64(static_cast<uint64_t>(qbox_num_pages) * NUM_KV_HEADS * sizeof(KVPageBox), VRAM_ALIGNMENT);
        qbox_pages_slab_bytes = static_cast<size_t>(num_global) * qbox_visit_bytes;
        qbox_pages_slab = arena.alloc_raw(qbox_pages_slab_bytes);
        uint8_t* qp_ptr = static_cast<uint8_t*>(qbox_pages_slab);
        for (int vi = 0; vi < NUM_VISITS; ++vi) {
            if (schedule[vi].is_global) {
                qbox_pages[vi] = reinterpret_cast<KVPageBox*>(qp_ptr);
                qp_ptr += qbox_visit_bytes;
            }
        }
        qbox_sel_pages = arena.alloc_many<int32_t>(static_cast<uint64_t>(MAX_BATCH_SLOTS) * NUM_KV_HEADS * qbox_sel_stride);
        qbox_sel_counts = arena.alloc_many<int32_t>(static_cast<uint64_t>(MAX_BATCH_SLOTS) * NUM_KV_HEADS);
    }

    if (has_dspark) {
        for (int ml = 0; ml < MTP_LAYERS; ++ml) {
            const bool is_loc = is_mtp_local_layer(ml);
            const uint32_t cap = is_loc ? (SWA_WINDOW + MTP_BLOCK_SIZE)
                                        : dspark_global_kv_cap(context_tokens_max);
            const uint32_t alloc_cap = is_loc ? (cap * max_dspark_slots) : cap;
            const KVFormat lfmt = is_loc ? KVFormat::BF16 : kv_format;
            ds_kv_cap[ml] = static_cast<int>(cap);
            alloc_kv_pair(alloc_cap, lfmt, &ds_k_cache[ml], &ds_v_cache[ml], &ds_k_scale[ml], &ds_v_scale[ml]);
        }
        ds_f_ring = arena.alloc_many<float>(static_cast<uint64_t>(max_dspark_slots) * SCONV_RING_SLOTS * HIDDEN);
    }

    split_buf = arena.alloc_many<float>(SPLIT_BUFFER_FLOATS);

    constexpr uint64_t b_max = MTP_BLOCK_SIZE;
    d_pos = arena.alloc_one<int32_t>();
    d_anchor = arena.alloc_one<int32_t>();
    d_lookup_draft = arena.alloc_one<LookupDraft>();
    d_drafts = d_lookup_draft->tokens;
    d_draft_is_delta = &d_lookup_draft->is_delta;
    if (has_dspark) {
        d_draft_conf = arena.alloc_many<float>(MTP_MAX_DRAFTS);
    }

    void* host_res_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&host_res_raw, sizeof(DecodeResult), cudaHostAllocMapped));
    h_decode_result = static_cast<DecodeResult*>(host_res_raw);
    void* dev_res_raw = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&dev_res_raw, host_res_raw, 0));
    d_decode_result = static_cast<DecodeResult*>(dev_res_raw);

    void* h_ld_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_ld_raw, sizeof(LookupDraft), cudaHostAllocDefault));
    h_lookup_draft = static_cast<LookupDraft*>(h_ld_raw);
    h_lookup_draft->is_delta = 1;

    void* h_bh2d_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_bh2d_raw, static_cast<size_t>(BATCH_H2D_RING) * sizeof(BatchStepH2D), cudaHostAllocDefault));
    h_batch_h2d = static_cast<BatchStepH2D*>(h_bh2d_raw);
    std::memset(h_batch_h2d, 0, static_cast<size_t>(BATCH_H2D_RING) * sizeof(BatchStepH2D));

    void* h_bd2h_raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_bd2h_raw, sizeof(BatchStepD2H), cudaHostAllocMapped));
    h_batch_d2h = static_cast<BatchStepD2H*>(h_bd2h_raw);
    std::memset(h_batch_d2h, 0, sizeof(BatchStepD2H));
    void* d_bd2h_raw = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(&d_bd2h_raw, h_bd2h_raw, 0));
    d_batch_d2h = static_cast<BatchStepD2H*>(d_bd2h_raw);
    d_next_tokens = d_batch_d2h->next_tokens;
    d_batch_draft_tokens = d_batch_d2h->draft_tokens;

    hidden = arena.alloc_many<float>(b_max * HIDDEN);
    prelude = arena.alloc_many<float>(b_max * HIDDEN);
    partial = arena.alloc_many<float>(b_max * HIDDEN);
    blocks = arena.alloc_many<float>(b_max * 4 * HIDDEN);
    saved = arena.alloc_many<float>(b_max * HIDDEN);
    prior_last = arena.alloc_many<float>(b_max * HIDDEN);

    for (int s = 0; s < 3; ++s) {
        attn_in[s] = arena.alloc_many<float>(b_max * HIDDEN);
        attn_in_h[s] = static_cast<__half*>(arena.alloc_raw(b_max * HIDDEN * 2));
    }

    qrgs = arena.alloc_many<float>(b_max * QRGS_OUT_DIM);
    k_proj = arena.alloc_many<float>(b_max * KV_DIM);
    v_proj = arena.alloc_many<float>(b_max * KV_DIM);
    attn_gated = arena.alloc_many<float>(b_max * Q_DIM);
    attn_gated_h = static_cast<__half*>(arena.alloc_raw(b_max * Q_DIM * 2));
    o_proj = arena.alloc_many<float>(b_max * HIDDEN);
    residual = arena.alloc_many<float>(b_max * HIDDEN);
    mlp_in = arena.alloc_many<float>(b_max * HIDDEN);
    mlp_normed = arena.alloc_many<float>(b_max * HIDDEN);
    mlp_normed_h = static_cast<__half*>(arena.alloc_raw(b_max * HIDDEN * 2));
    ctrl_msg = arena.alloc_many<float>(3 * b_max * HIDDEN);
    ctrl_cat = arena.alloc_many<float>(3 * b_max * 2 * HIDDEN);
    ctrl_d = arena.alloc_many<float>(3 * b_max * GATE_RANK);
    router_logits = arena.alloc_many<float>(b_max * NUM_EXPERTS);
    route_ids = arena.alloc_many<int32_t>(b_max * TOP_K);
    route_w = arena.alloc_many<float>(b_max * TOP_K);
    moe_act_h = static_cast<__half*>(arena.alloc_raw(b_max * TOP_K * INTERMEDIATE * 2));
    moe_down = arena.alloc_many<float>(b_max * HIDDEN);
    if (has_dspark) {
        taps = arena.alloc_many<float>(4 * b_max * HIDDEN);
        ds_mix = arena.alloc_many<float>(3 * b_max * HIDDEN);
        ds_kv = arena.alloc_many<float>(b_max * 2 * KV_DIM);
        ds_ws = arena.alloc_many<float>(dspark_ws_floats);
    }
    lm_blk_val = arena.alloc_many<float>(b_max * 1024);
    lm_blk_idx = arena.alloc_many<int32_t>(b_max * 1024);
    lm_logits = arena.alloc_many<float>(b_max * VOCAB_UNPADDED);
    if (has_dspark) {
        d_draft_probs = arena.alloc_many<float>(static_cast<uint64_t>(MTP_BLOCK_SIZE) * draft_vocab_count);
        d_draft_q_sel = arena.alloc_many<float>(MTP_BLOCK_SIZE);
    }
    d_sample_cfg = arena.alloc_one<SampleConfig>();
    d_page_table = arena.alloc_many<int32_t>(static_cast<uint64_t>(MAX_BATCH_SLOTS) * MAX_KV_PAGES);
    d_batch_h2d = arena.alloc_one<BatchStepH2D>();
    d_tok_meta = d_batch_h2d->tok_meta;
    d_seq_meta = d_batch_h2d->seq_meta;
    d_tokens = d_batch_h2d->tokens;
    d_slot_pos = d_batch_h2d->slot_pos;
    d_slot_anchor = d_batch_h2d->slot_anchor;
    d_sample_cfgs = d_batch_h2d->sample_cfgs;
    d_slot_drafts = arena.alloc_many<int32_t>(static_cast<uint64_t>(MAX_DSPARK_SLOTS) * MTP_MAX_DRAFTS);
    const SampleConfig zero_cfg{0.0f, 1.0f, 0, 0, 0};
    const int32_t zero_i32 = 0;
    CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg, &zero_cfg, sizeof(SampleConfig), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_draft_is_delta, &zero_i32, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // Batched prefill arena (B <= 2048) with phase-aliased transient pool
    constexpr uint64_t pb = PREFILL_BATCH_MAX;
    p_tokens = arena.alloc_many<int32_t>(pb);
    p_pos_vec = arena.alloc_many<int32_t>(PREFILL_SUB_CHUNKS_MAX);
    p_hidden = arena.alloc_many<float>(pb * HIDDEN);
    p_prelude = arena.alloc_many<float>(pb * HIDDEN);
    p_partial = arena.alloc_many<float>(pb * HIDDEN);
    p_blocks = arena.alloc_many<float>(pb * 4 * HIDDEN);
    p_saved = arena.alloc_many<float>(pb * HIDDEN);
    p_prior_last = arena.alloc_many<float>(pb * HIDDEN);
    p_residual = arena.alloc_many<float>(pb * HIDDEN);
    p_route_ids = arena.alloc_many<int32_t>(pb * TOP_K);
    p_route_w = arena.alloc_many<float>(pb * TOP_K);
    p_exp_offsets = arena.alloc_many<int32_t>(1024);
    p_sorted_tok = arena.alloc_many<int32_t>(pb * TOP_K);
    p_sorted_slot = arena.alloc_many<int32_t>(pb * TOP_K);
    p_sorted_w = arena.alloc_many<float>(pb * TOP_K);
    if (has_dspark) {
        p_taps = arena.alloc_many<float>(4 * pb * HIDDEN);
    }

    const PrefillPoolLayout pl = compute_prefill_pool_layout();
    auto* pool_base = static_cast<uint8_t*>(arena.alloc_raw(pl.total_bytes));
    p_moe_slot_out = reinterpret_cast<float*>(pool_base + pl.off_moe_slot_out);
    p_moe_act_h = reinterpret_cast<__half*>(pool_base + pl.off_moe_act_h);
    p_mlp_normed_h = reinterpret_cast<__half*>(pool_base + pl.off_mlp_normed_h);
    p_router_logits = reinterpret_cast<float*>(pool_base + pl.off_router_logits);
    p_w_f16 = reinterpret_cast<__half*>(pool_base + pl.off_w_f16);
    p_ctrl_w_f16 = reinterpret_cast<__half*>(pool_base + pl.off_ctrl_w_f16);
    for (int s = 0; s < 3; ++s) {
        p_attn_in_h[s] = reinterpret_cast<__half*>(pool_base + pl.off_attn_in_h[s]);
        p_attn_in[s] = reinterpret_cast<float*>(pool_base + pl.off_attn_in[s]);
    }
    p_mlp_in = reinterpret_cast<float*>(pool_base + pl.off_mlp_in);
    p_ctrl_msg = reinterpret_cast<float*>(pool_base + pl.off_ctrl_msg);
    p_ctrl_cat_h = reinterpret_cast<__half*>(pool_base + pl.off_ctrl_cat_h);
    p_ctrl_d = reinterpret_cast<float*>(pool_base + pl.off_ctrl_d);
    p_ctrl_d_h = reinterpret_cast<__half*>(pool_base + pl.off_ctrl_d_h);
    p_ctrl_f = reinterpret_cast<float*>(pool_base + pl.off_ctrl_f);
    p_ctrl_g = reinterpret_cast<float*>(pool_base + pl.off_ctrl_g);
    p_qrgs = reinterpret_cast<float*>(pool_base + pl.off_qrgs);
    p_k_proj = reinterpret_cast<float*>(pool_base + pl.off_k_proj);
    p_v_proj = reinterpret_cast<float*>(pool_base + pl.off_v_proj);
    p_attn_gated_h = reinterpret_cast<__half*>(pool_base + pl.off_attn_gated_h);
    p_o_proj = reinterpret_cast<float*>(pool_base + pl.off_o_proj);
    p_mlp_normed = reinterpret_cast<float*>(pool_base + pl.off_mlp_normed);

    arena.assert_exact_fill();
    launch_prefill_warmup_cublas(stream);

    const double rt_gib = static_cast<double>(arena.capacity_bytes) / (1024.0 * 1024.0 * 1024.0);
    printf("[engine] Initialized max_ctx=%u | kv=%s | slots=%u (ds=%u) | kv_pages=%ux%d | qbox_topk=%u | runtime VRAM=%.2f GiB (1 arena, %u slices) | graphs=%s\n",
           context_tokens_max, kv_format_name(kv_format), max_batch_slots, max_dspark_slots,
           kv_pool.total_pages, KV_PAGE_SIZE, qbox_topk, rt_gib, arena.allocation_count,
           use_graphs ? "on" : "off");
    std::fflush(stdout);
    reset();
    return true;
}

void Engine::deinit() {
    if (stream) CUDA_CHECK(cudaStreamSynchronize(stream));
    if (aux_stream) CUDA_CHECK(cudaStreamSynchronize(aux_stream));
    if (lora_stream) CUDA_CHECK(cudaStreamSynchronize(lora_stream));
    if (b1_graph_exec) CUDA_CHECK(cudaGraphExecDestroy(b1_graph_exec));
    for (int i = 0; i <= MTP_MAX_DRAFTS; ++i) {
        if (spec_graph_exec[i]) CUDA_CHECK(cudaGraphExecDestroy(spec_graph_exec[i]));
        spec_graph_exec[i] = nullptr;
    }
    if (draft_graph_exec) CUDA_CHECK(cudaGraphExecDestroy(draft_graph_exec));
    if (verify_b8_graph_exec) CUDA_CHECK(cudaGraphExecDestroy(verify_b8_graph_exec));
    if (adaptive_graph) adaptive_graph_destroy(adaptive_graph);
    for (int i = 0; i < 2; ++i) {
        if (prefill_b8_graph_exec[i]) CUDA_CHECK(cudaGraphExecDestroy(prefill_b8_graph_exec[i]));
        prefill_b8_graph_exec[i] = nullptr;
    }
    for (size_t i = 0; i < BATCH_GRAPH_CACHE_MAX; ++i) {
        if (batch_graphs[i].exec) CUDA_CHECK(cudaGraphExecDestroy(batch_graphs[i].exec));
        batch_graphs[i] = BatchGraphEntry{};
    }
    if (d_vis_dst) CUDA_CHECK(cudaFree(d_vis_dst));
    if (d_vis_src) CUDA_CHECK(cudaFree(d_vis_src));
    if (h_decode_result) CUDA_CHECK(cudaFreeHost(h_decode_result));
    if (h_lookup_draft) CUDA_CHECK(cudaFreeHost(h_lookup_draft));
    if (h_batch_h2d) CUDA_CHECK(cudaFreeHost(h_batch_h2d));
    if (h_batch_d2h) CUDA_CHECK(cudaFreeHost(h_batch_d2h));
    deinit_prefix_cache();
    deinit_lora();
    kv_pager.deinit();
    arena.deinit();
    if (done_event) CUDA_CHECK(cudaEventDestroy(done_event));
    if (fork_event) CUDA_CHECK(cudaEventDestroy(fork_event));
    if (join_event) CUDA_CHECK(cudaEventDestroy(join_event));
    if (aux_stream) CUDA_CHECK(cudaStreamDestroy(aux_stream));
    if (stream) CUDA_CHECK(cudaStreamDestroy(stream));
    *this = Engine{};
}

void Engine::ensure_identity_page_table_slot0() {
    if (identity_page_table_ready || kv_pool.total_pages == 0) return;
    int32_t id_pages[MAX_KV_PAGES];
    for (uint32_t p = 0; p < kv_pool.total_pages; ++p) id_pages[p] = static_cast<int32_t>(p);
    CUDA_CHECK(cudaMemcpyAsync(d_page_table, id_pages, kv_pool.total_pages * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    identity_page_table_ready = true;
}

void Engine::reset_local_rings() {
    SQUID_ASSERT(stream != nullptr);
    constexpr size_t kKvRingBytes = static_cast<size_t>(SCONV_RING_SLOTS) * KV_DIM * sizeof(float);
    constexpr size_t kHRingBytes = static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN * sizeof(float);
    if (max_batch_slots == 1) {
        CUDA_CHECK(cudaMemsetAsync(kv_ring_slab, 0, static_cast<size_t>(2 * NUM_VISITS) * kKvRingBytes, stream));
        CUDA_CHECK(cudaMemsetAsync(h_ring_slab, 0, static_cast<size_t>(2 * NUM_VISITS) * kHRingBytes, stream));
    } else {
        CUDA_CHECK(cudaMemset2DAsync(kv_ring_slab, static_cast<size_t>(max_batch_slots) * kKvRingBytes,
                                     0, kKvRingBytes, static_cast<size_t>(2 * NUM_VISITS), stream));
        CUDA_CHECK(cudaMemset2DAsync(h_ring_slab, static_cast<size_t>(max_batch_slots) * kHRingBytes,
                                     0, kHRingBytes, static_cast<size_t>(2 * NUM_VISITS), stream));
    }
    if (ds_f_ring) {
        CUDA_CHECK(cudaMemsetAsync(ds_f_ring, 0, kHRingBytes, stream));
    }
}

void Engine::reset() {
    SQUID_ASSERT(stream != nullptr);
    current_position = 0;
    ensure_identity_page_table_slot0();
    CUDA_CHECK(cudaMemsetAsync(d_pos, 0, sizeof(int32_t), stream));
    reset_local_rings();
    if (kv_pager.is_active()) {
        kv_pager.reset_all();
        for (int s = 0; s < MAX_BATCH_SLOTS; ++s) kv_pool.slot_num_pages[s] = 0;
    }
    if (qbox_pages_slab != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(qbox_pages_slab, 0, qbox_pages_slab_bytes, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Engine::release_live_prefix_cache(bool park_first, int32_t keep_parked_slot) {
    PrefixCache& pc = prefix_cache;
    if (!pc.enabled) return;
    bool has_ckpt = false;
    for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
        if (pc.checkpoints[s].valid) { has_ckpt = true; break; }
    }
    if (pc.session_len == 0 && pc.gpu_live_at_pos < 0 && !has_ckpt) return;
    // Batched paged KV allocates physical pages starting at 0 and zeroes slot 0 rings,
    // which overwrites the live identity-mapped prefix-cache session. Park the intact
    // session while identity_page_table_ready is still true, then invalidate live state
    // unconditionally so a later exclusive turn can never reuse overwritten KV pages.
    if (park_first && identity_page_table_ready && pc.session_len >= PARK_MIN_TOKENS) {
        park_live_session(keep_parked_slot);
    }
    pc.session_len = 0;
    pc.session_use_mtp = false;
    pc.session_adapter_uid = 0;
    pc.session_adapter_name.clear();
    std::memset(pc.session_adapter_fingerprint, 0, sizeof(pc.session_adapter_fingerprint));
    pc.gpu_live_at_pos = -1;
    for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
        pc.checkpoints[s].valid = false;
    }
}

void Engine::reset_slot(int slot_id, int32_t keep_parked_slot) {
    SQUID_ASSERT(slot_id >= 0 && static_cast<uint32_t>(slot_id) < max_batch_slots);
    release_live_prefix_cache(true, keep_parked_slot);
    identity_page_table_ready = false;
    if (kv_pager.is_active()) {
        kv_pager.release_slot(slot_id);
        kv_pool.slot_num_pages[slot_id] = 0;
    } else {
        kv_pool.release_slot(slot_id);
    }
    constexpr size_t kKvRingBytes = static_cast<size_t>(SCONV_RING_SLOTS) * KV_DIM * sizeof(float);
    constexpr size_t kHRingBytes = static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN * sizeof(float);
    if (max_batch_slots == 1) {
        CUDA_CHECK(cudaMemsetAsync(kv_ring_slab, 0, static_cast<size_t>(2 * NUM_VISITS) * kKvRingBytes, stream));
        CUDA_CHECK(cudaMemsetAsync(h_ring_slab, 0, static_cast<size_t>(2 * NUM_VISITS) * kHRingBytes, stream));
    } else {
        CUDA_CHECK(cudaMemset2DAsync(
            reinterpret_cast<uint8_t*>(kv_ring_slab) + static_cast<size_t>(slot_id) * kKvRingBytes,
            static_cast<size_t>(max_batch_slots) * kKvRingBytes,
            0, kKvRingBytes, static_cast<size_t>(2 * NUM_VISITS), stream));
        CUDA_CHECK(cudaMemset2DAsync(
            reinterpret_cast<uint8_t*>(h_ring_slab) + static_cast<size_t>(slot_id) * kHRingBytes,
            static_cast<size_t>(max_batch_slots) * kHRingBytes,
            0, kHRingBytes, static_cast<size_t>(2 * NUM_VISITS), stream));
    }
    if (ds_f_ring && static_cast<uint32_t>(slot_id) < max_dspark_slots) {
        CUDA_CHECK(cudaMemsetAsync(ds_f_ring + static_cast<size_t>(slot_id) * SCONV_RING_SLOTS * HIDDEN, 0, kHRingBytes, stream));
    }
}

bool Engine::init_kv_pager(const KvPagerConfig& cfg) {
    if (cfg.ram_mb == 0 && cfg.nvme_dir.empty()) return true;
    SQUID_ASSERT(stream != nullptr && kv_pool.total_pages > 0);

    KvPagerOps ops{};
    ops.memcpy_async = [](void* dst, const void* src, size_t bytes, int kind, void* st) -> int {
        const cudaMemcpyKind ck = (kind == KvPagerOps::kMemcpyH2D) ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost;
        return static_cast<int>(cudaMemcpyAsync(dst, src, bytes, ck, static_cast<cudaStream_t>(st)));
    };
    ops.stream_create = [](void** out) -> int {
        cudaStream_t s = nullptr;
        const cudaError_t e = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        if (e == cudaSuccess) *out = s;
        return static_cast<int>(e);
    };
    ops.stream_destroy = [](void* st) -> int {
        return static_cast<int>(cudaStreamDestroy(static_cast<cudaStream_t>(st)));
    };
    ops.stream_sync = [](void* st) -> int {
        return static_cast<int>(cudaStreamSynchronize(static_cast<cudaStream_t>(st)));
    };
    ops.event_create = [](void** out) -> int {
        cudaEvent_t ev = nullptr;
        const cudaError_t e = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        if (e == cudaSuccess) *out = ev;
        return static_cast<int>(e);
    };
    ops.event_destroy = [](void* ev) -> int {
        return static_cast<int>(cudaEventDestroy(static_cast<cudaEvent_t>(ev)));
    };
    ops.event_record = [](void* ev, void* st) -> int {
        return static_cast<int>(cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(st)));
    };
    ops.stream_wait_event = [](void* st, void* ev) -> int {
        return static_cast<int>(cudaStreamWaitEvent(static_cast<cudaStream_t>(st), static_cast<cudaEvent_t>(ev), 0));
    };
    ops.host_register = [](void* ptr, size_t bytes) -> int {
        return static_cast<int>(cudaHostRegister(ptr, bytes, cudaHostRegisterPortable));
    };
    ops.host_unregister = [](void* ptr) -> int {
        return static_cast<int>(cudaHostUnregister(ptr));
    };

    const size_t data_per_page = (kv_format == KVFormat::BF16) ? (static_cast<size_t>(KV_PAGE_SIZE) * KV_DIM * 2)
                               : (kv_format == KVFormat::FP8)  ? (static_cast<size_t>(KV_PAGE_SIZE) * KV_DIM)
                                                               : (static_cast<size_t>(KV_PAGE_SIZE) * (KV_DIM / 2));
    const size_t scale_per_page = (kv_format == KVFormat::BF16) ? 0
                                : (kv_format == KVFormat::FP8)  ? (static_cast<size_t>(KV_PAGE_SIZE) * NUM_KV_HEADS * 2)
                                                                : (static_cast<size_t>(KV_PAGE_SIZE) * KV_Q4_SCALES_PER_TOK * 2);

    KvPageSlice slices[KvPager::kMaxSlices]{};
    uint32_t ns = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global) continue;
        slices[ns++] = {k_cache[vi], data_per_page, 0};
        slices[ns++] = {v_cache[vi], data_per_page, 0};
        if (scale_per_page > 0) {
            slices[ns++] = {k_scale[vi], scale_per_page, 0};
            slices[ns++] = {v_scale[vi], scale_per_page, 0};
        }
    }
    if (ds_k_cache[1] != nullptr && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) {
        slices[ns++] = {ds_k_cache[1], data_per_page, 0};
        slices[ns++] = {ds_v_cache[1], data_per_page, 0};
        if (scale_per_page > 0) {
            slices[ns++] = {ds_k_scale[1], scale_per_page, 0};
            slices[ns++] = {ds_v_scale[1], scale_per_page, 0};
        }
    }
    return kv_pager.init(cfg, ops, kv_pool.total_pages, max_batch_slots, slices, ns);
}

bool Engine::can_admit_slot_kv(int slot_id, uint32_t needed_tokens) const {
    if (kv_pager.is_active()) return kv_pager.can_fit_across_tiers(slot_id, needed_tokens);
    return kv_pool.can_fit(slot_id, needed_tokens);
}

bool Engine::ensure_slot_kv(int slot_id, uint32_t needed_tokens) {
    return ensure_slot_kv_written(slot_id, needed_tokens, 0u);
}

bool Engine::ensure_slot_kv_written(int slot_id, uint32_t needed_tokens, uint32_t written_tokens) {
    SQUID_ASSERT(slot_id >= 0 && static_cast<uint32_t>(slot_id) < max_batch_slots);
    if (kv_pager.is_active()) {
        release_live_prefix_cache(true);
        identity_page_table_ready = false;
        bool pt_dirty = false;
        bool promoted = false;
        const bool ok = kv_pager.ensure_slot_kv(slot_id, needed_tokens, stream,
                                                kv_pool.slot_pages[slot_id], &kv_pool.slot_num_pages[slot_id],
                                                &pt_dirty, &promoted);
        if (pt_dirty) {
            CUDA_CHECK(cudaMemcpyAsync(
                d_page_table + static_cast<size_t>(slot_id) * MAX_KV_PAGES,
                kv_pool.slot_pages[slot_id],
                static_cast<size_t>(kv_pool.slot_num_pages[slot_id]) * sizeof(int32_t),
                cudaMemcpyHostToDevice, stream));
        }
        if (ok && promoted && qbox_topk > 0u) {
            const uint32_t completed_toks =
                (written_tokens / static_cast<uint32_t>(KV_PAGE_SIZE)) * static_cast<uint32_t>(KV_PAGE_SIZE);
            const uint32_t qbox_toks = std::min<uint32_t>(
                completed_toks, kv_pool.slot_num_pages[slot_id] * static_cast<uint32_t>(KV_PAGE_SIZE));
            if (qbox_toks > 0u) {
                rebuild_qbox_pages(qbox_toks, d_page_table + static_cast<size_t>(slot_id) * MAX_KV_PAGES);
            }
        }
        return ok;
    }
    const uint32_t old_n = kv_pool.slot_num_pages[slot_id];
    const uint32_t need_n = kv_pool.needed_pages_for(needed_tokens);
    if (need_n > static_cast<uint32_t>(MAX_KV_PAGES)) return false;
    if (need_n <= old_n) return true;
    if ((need_n - old_n) > kv_pool.free_count) return false;
    release_live_prefix_cache(true);
    identity_page_table_ready = false;
    while (kv_pool.slot_num_pages[slot_id] < need_n) {
        kv_pool.slot_pages[slot_id][kv_pool.slot_num_pages[slot_id]++] = kv_pool.free_stack[--kv_pool.free_count];
    }
    CUDA_CHECK(cudaMemcpyAsync(
        d_page_table + static_cast<size_t>(slot_id) * MAX_KV_PAGES + old_n,
        kv_pool.slot_pages[slot_id] + old_n,
        static_cast<size_t>(need_n - old_n) * sizeof(int32_t),
        cudaMemcpyHostToDevice, stream));
    return true;
}

void Engine::release_slot_kv(int slot_id) {
    SQUID_ASSERT(slot_id >= 0 && static_cast<uint32_t>(slot_id) < max_batch_slots);
    if (kv_pager.is_active()) {
        kv_pager.release_slot(slot_id);
        kv_pool.slot_num_pages[slot_id] = 0;
    } else {
        kv_pool.release_slot(slot_id);
    }
}

void Engine::alloc_kv_pair(uint32_t cap_tokens, KVFormat fmt, void** k_out, void** v_out, __half** ks_out, __half** vs_out) {
    const uint64_t cap = cap_tokens;
    switch (fmt) {
        case KVFormat::BF16: {
            const uint64_t bytes = cap * KV_DIM * 2;
            *k_out = arena.alloc_raw(bytes);
            *v_out = arena.alloc_raw(bytes);
            *ks_out = nullptr;
            *vs_out = nullptr;
            break;
        }
        case KVFormat::FP8: {
            const uint64_t data_bytes = cap * KV_DIM;
            const uint64_t scale_bytes = cap * NUM_KV_HEADS * 2;
            *k_out = arena.alloc_raw(data_bytes);
            *v_out = arena.alloc_raw(data_bytes);
            *ks_out = static_cast<__half*>(arena.alloc_raw(scale_bytes));
            *vs_out = static_cast<__half*>(arena.alloc_raw(scale_bytes));
            break;
        }
        case KVFormat::Q4:
        case KVFormat::Q4D4: {
            const uint64_t data_bytes = cap * (KV_DIM / 2);
            const uint64_t scale_bytes = cap * KV_Q4_SCALES_PER_TOK * 2;
            *k_out = arena.alloc_raw(data_bytes);
            *v_out = arena.alloc_raw(data_bytes);
            *ks_out = static_cast<__half*>(arena.alloc_raw(scale_bytes));
            *vs_out = static_cast<__half*>(arena.alloc_raw(scale_bytes));
            break;
        }
    }
}

namespace {
// Prefix-cache and parked-conversation buffers are pinned: full DMA bandwidth without staged copies.
uint8_t* alloc_pinned_bytes(size_t n) {
    void* p = nullptr;
    if (cudaMallocHost(&p, n) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    return static_cast<uint8_t*>(p);
}
void free_pinned(void* p) {
    if (p) CUDA_CHECK(cudaFreeHost(p));
}
} // namespace

void Engine::enable_prefix_cache(uint32_t parked_sessions, std::string_view session_dir, std::string_view model_id) {
    SQUID_ASSERT(model != nullptr);
    if (prefix_cache.enabled) return;
    prefix_cache.parked_count = std::min(parked_sessions, PARKED_SESSIONS_MAX);
    prefix_cache.session_dir.assign(session_dir.data(), session_dir.size());
    prefix_cache.model_id.assign(model_id.data(), model_id.size());

    const size_t local_bytes = compute_local_state_bytes();
    const size_t shield_bytes = compute_global_kv_prefix_bytes(SIDE_SHIELD_MAX_TOKENS);
    SQUID_ASSERT(local_bytes > 0 && shield_bytes > 0);

    prefix_cache.local_state_bytes = local_bytes;
    prefix_cache.session_tokens = alloc_host_zeroed<int32_t>(context_tokens_max);
    for (size_t i = 0; i < PREFIX_CHECKPOINT_COUNT; ++i) {
        prefix_cache.checkpoints[i].data = alloc_pinned_bytes(local_bytes);
        SQUID_ASSERT(prefix_cache.checkpoints[i].data != nullptr);
        std::memset(prefix_cache.checkpoints[i].data, 0, local_bytes);
        prefix_cache.checkpoints[i].pos = 0;
        prefix_cache.checkpoints[i].valid = false;
    }
    prefix_cache.side_shield_buf = alloc_pinned_bytes(shield_bytes);
    SQUID_ASSERT(prefix_cache.side_shield_buf != nullptr);
    std::memset(prefix_cache.side_shield_buf, 0, shield_bytes);
    prefix_cache.side_shield_bytes = shield_bytes;
    prefix_cache.session_len = 0;
    prefix_cache.gpu_live_at_pos = -1;
    (void)prefix_cache.disk_io.init(true);
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaEventCreateWithFlags(&prefix_cache.disk_h2d_events[i], cudaEventDisableTiming));
    }
    prefix_cache.enabled = true;

    const double host_mib = static_cast<double>(
        local_bytes * PREFIX_CHECKPOINT_COUNT + shield_bytes + static_cast<size_t>(context_tokens_max) * 4) / (1024.0 * 1024.0);
    printf("[cache] Prefix KV cache enabled (%zu checkpoints + %u-tok side-request shield, host RAM=%.1f MiB, extra VRAM=0.0 MiB; "
           "%u parked conversations, ~%.1f MiB host RAM per 1K tokens each, allocated on demand; disk_io=%s%s)\n",
           PREFIX_CHECKPOINT_COUNT, SIDE_SHIELD_MAX_TOKENS, host_mib, prefix_cache.parked_count,
           static_cast<double>(compute_global_kv_prefix_bytes(1024)) / (1024.0 * 1024.0),
           prefix_cache.disk_io.iouring_active()
               ? (prefix_cache.disk_io.fixed_bufs_active() ? "io_uring+fixed" : "io_uring")
               : "pread/pwrite",
           prefix_cache.session_dir.empty() ? "" : ", persistent");
    if (!prefix_cache.session_dir.empty()) {
        const uint32_t reloaded = reload_persistent_sessions();
        printf("[cache] Persistent session dir '%s': reloaded %u/%u parked conversations\n",
               prefix_cache.session_dir.c_str(), reloaded, prefix_cache.parked_count);
    }
    std::fflush(stdout);
}

void Engine::deinit_prefix_cache() {
    if (!prefix_cache.enabled) return;
    if (!prefix_cache.session_dir.empty()) {
        if (prefix_cache.parked_count > 0 && prefix_cache.session_len >= PARK_MIN_TOKENS &&
            identity_page_table_ready) {
            park_live_session(-1);
        }
        for (uint32_t i = 0; i < prefix_cache.parked_count; ++i) {
            const ParkedSession& ps = prefix_cache.parked[i];
            if (ps.valid && !ps.on_disk && ps.len > 0 && ps.global_kv) {
                (void)spill_parked_session_to_disk(i);
            }
        }
    }
    free_host(prefix_cache.session_tokens);
    prefix_cache.session_tokens = nullptr;
    for (size_t i = 0; i < PREFIX_CHECKPOINT_COUNT; ++i) {
        free_pinned(prefix_cache.checkpoints[i].data);
        prefix_cache.checkpoints[i] = LocalStateCheckpoint{};
    }
    free_pinned(prefix_cache.side_shield_buf);
    prefix_cache.side_shield_buf = nullptr;
    prefix_cache.side_shield_bytes = 0;
    free_pinned(prefix_cache.disk_stage_buf);
    prefix_cache.disk_stage_buf = nullptr;
    prefix_cache.disk_stage_bytes = 0;
    for (int i = 0; i < 2; ++i) {
        if (prefix_cache.disk_h2d_events[i]) {
            CUDA_CHECK(cudaEventDestroy(prefix_cache.disk_h2d_events[i]));
            prefix_cache.disk_h2d_events[i] = nullptr;
        }
    }
    for (uint32_t i = 0; i < PARKED_SESSIONS_MAX; ++i) {
        ParkedSession& ps = prefix_cache.parked[i];
        if (ps.tokens) { free_host(ps.tokens); ps.tokens = nullptr; }
        free_pinned(ps.global_kv);
        ps.global_kv = nullptr;
        ps.disk_file.close();
        ps.disk_fd = -1;
        ps.has_checksum = false;
        std::memset(ps.data_sha256, 0, sizeof(ps.data_sha256));
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            free_pinned(ps.checkpoints[c].data);
            ps.checkpoints[c] = LocalStateCheckpoint{};
        }
        ps.valid = false;
        ps.use_mtp = false;
        ps.on_disk = false;
        ps.adapter_uid = 0;
        ps.adapter_name.clear();
        std::memset(ps.adapter_fingerprint, 0, sizeof(ps.adapter_fingerprint));
        ps.last_used = 0;
        ps.parked_ns = 0;
        ps.len = 0;
        ps.tokens_cap = 0;
        ps.global_kv_bytes = 0;
        ps.global_kv_cap = 0;
        ps.kv_cap_tokens = 0;
    }
    prefix_cache.disk_io.deinit();
    prefix_cache.session_dir.clear();
    prefix_cache.model_id.clear();
    prefix_cache.enabled = false;
    prefix_cache.parked_count = 0;
    prefix_cache.use_clock = 0;
    for (PromptEnd& e : prefix_cache.prompt_ends) e = PromptEnd{};
    prefix_cache.prompt_end_next = 0;
    prefix_cache.local_state_bytes = 0;
    prefix_cache.session_len = 0;
    prefix_cache.session_use_mtp = false;
    prefix_cache.session_adapter_uid = 0;
    prefix_cache.session_adapter_name.clear();
    std::memset(prefix_cache.session_adapter_fingerprint, 0, sizeof(prefix_cache.session_adapter_fingerprint));
    prefix_cache.gpu_live_at_pos = -1;
}

size_t Engine::compute_local_state_bytes() const {
    size_t total = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global) {
            total += 2 * static_cast<size_t>(kv_cap[vi]) * KV_DIM * 2;
        }
        total += 2 * static_cast<size_t>(SCONV_RING_SLOTS) * KV_DIM * 4;
        total += 2 * static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN * 4;
    }
    if (ds_f_ring != nullptr) {
        for (int ml = 0; ml < MTP_LAYERS; ++ml) {
            if (is_mtp_local_layer(ml)) {
                total += 2 * static_cast<size_t>(ds_kv_cap[ml]) * KV_DIM * 2;
            }
        }
        total += static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN * 4;
    }
    return total;
}

size_t Engine::compute_global_kv_prefix_bytes(uint32_t token_count) const {
    uint32_t num_global = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (schedule[vi].is_global) ++num_global;
    }
    return compute_global_kv_prefix_bytes_for_config(
        kv_format, token_count, num_global,
        ds_f_ring != nullptr, static_cast<uint32_t>(ds_kv_cap[1]));
}

// Copies one slot's non-global state (local KV, sconv rings, DSpark local KV and f_ring).
// Without with_dspark the DSpark part of buf keeps its place but is not transferred.
void Engine::copy_local_state(int slot_id, uint8_t* buf, bool save_d2h, bool with_dspark) {
    const size_t s = static_cast<size_t>(slot_id);
    size_t off = 0;
    auto xfer = [&](void* base, size_t slot_bytes, bool enabled = true) {
        uint8_t* dev = static_cast<uint8_t*>(base) + s * slot_bytes;
        if (enabled) {
            if (save_d2h) CUDA_CHECK(cudaMemcpyAsync(buf + off, dev, slot_bytes, cudaMemcpyDeviceToHost, stream));
            else          CUDA_CHECK(cudaMemcpyAsync(dev, buf + off, slot_bytes, cudaMemcpyHostToDevice, stream));
        } else if (save_d2h) {
            std::memset(buf + off, 0, slot_bytes);
        }
        off += slot_bytes;
    };
    constexpr size_t kKvRing = static_cast<size_t>(SCONV_RING_SLOTS) * KV_DIM * 4;
    constexpr size_t kHRing = static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN * 4;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global) {
            const size_t kv_bytes = static_cast<size_t>(kv_cap[vi]) * KV_DIM * 2;
            xfer(k_cache[vi], kv_bytes);
            xfer(v_cache[vi], kv_bytes);
        }
        xfer(k_ring[vi], kKvRing);
        xfer(v_ring[vi], kKvRing);
        xfer(attn_ring[vi], kHRing);
        xfer(mlp_ring[vi], kHRing);
    }
    if (ds_f_ring) {
        SQUID_ASSERT(!with_dspark || static_cast<uint32_t>(slot_id) < max_dspark_slots);
        for (int ml = 0; ml < MTP_LAYERS; ++ml) {
            if (!is_mtp_local_layer(ml)) continue;
            const size_t kv_bytes = static_cast<size_t>(ds_kv_cap[ml]) * KV_DIM * 2;
            xfer(ds_k_cache[ml], kv_bytes, with_dspark);
            xfer(ds_v_cache[ml], kv_bytes, with_dspark);
        }
        xfer(ds_f_ring, kHRing, with_dspark);
    }
    SQUID_ASSERT(off == prefix_cache.local_state_bytes);
}

void Engine::save_local_state_checkpoint(size_t slot_idx, uint32_t pos) {
    SQUID_ASSERT(prefix_cache.enabled && slot_idx < PREFIX_CHECKPOINT_COUNT);
    LocalStateCheckpoint& ckpt = prefix_cache.checkpoints[slot_idx];
    copy_local_state(0, ckpt.data, true, true);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ckpt.pos = pos;
    ckpt.valid = true;
}

void Engine::restore_local_state_checkpoint(size_t slot_idx) {
    SQUID_ASSERT(prefix_cache.enabled && slot_idx < PREFIX_CHECKPOINT_COUNT);
    const LocalStateCheckpoint& ckpt = prefix_cache.checkpoints[slot_idx];
    SQUID_ASSERT(ckpt.valid);
    copy_local_state(0, ckpt.data, false, true);
}

void Engine::copy_global_kv_shield(uint32_t token_count, bool save_d2h) {
    SQUID_ASSERT(prefix_cache.enabled && token_count > 0 && token_count <= SIDE_SHIELD_MAX_TOKENS);
    copy_global_kv(prefix_cache.side_shield_buf, prefix_cache.side_shield_bytes, token_count, save_d2h);
}

void Engine::rebuild_qbox_pages(uint32_t token_count) {
    if (qbox_topk == 0u || token_count == 0u) return;
    ensure_identity_page_table_slot0();
    rebuild_qbox_pages(token_count, d_page_table);
}

void Engine::rebuild_qbox_pages(uint32_t token_count, const int32_t* page_table) {
    if (qbox_topk == 0u || token_count == 0u) return;
    const uint32_t clamped = std::min<uint32_t>(token_count, context_tokens_max);
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global || qbox_pages[vi] == nullptr) continue;
        launch_qbox_build_prefill_pages(
            k_cache[vi], k_scale[vi], kv_format, kv_cap[vi],
            0, static_cast<int>(clamped), page_table, qbox_pages[vi], stream);
    }
}

void Engine::copy_global_kv(uint8_t* buf, size_t buf_cap, uint32_t token_count, bool save_d2h, uint32_t layout_tokens) {
    SQUID_ASSERT(token_count > 0);
    if (layout_tokens == 0) layout_tokens = token_count;
    SQUID_ASSERT(token_count <= layout_tokens);
    size_t off = 0;
    auto xfer = [&](void* dev, size_t nbytes, size_t stride) {
        if (nbytes == 0) return;
        if (save_d2h) CUDA_CHECK(cudaMemcpyAsync(buf + off, dev, nbytes, cudaMemcpyDeviceToHost, stream));
        else          CUDA_CHECK(cudaMemcpyAsync(dev, buf + off, nbytes, cudaMemcpyHostToDevice, stream));
        off += stride;
    };
    auto pair = [&](void* k, void* v, __half* ks, __half* vs, uint32_t cap) {
        const GlobalKVBytes sz = global_kv_bytes_for_tokens(kv_format, std::min(token_count, cap));
        const GlobalKVBytes st = global_kv_bytes_for_tokens(kv_format, std::min(layout_tokens, cap));
        xfer(k, sz.data, st.data);
        xfer(v, sz.data, st.data);
        xfer(ks, sz.scale, st.scale);
        xfer(vs, sz.scale, st.scale);
    };
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (schedule[vi].is_global) pair(k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi], UINT32_MAX);
    }
    if (ds_f_ring) pair(ds_k_cache[1], ds_v_cache[1], ds_k_scale[1], ds_v_scale[1], static_cast<uint32_t>(ds_kv_cap[1]));
    SQUID_ASSERT(off <= buf_cap);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Moves a parked conversation's KV from its capacity layout to the exact-length layout used on disk.
void Engine::compact_parked_kv(ParkedSession& ps) {
    if (ps.kv_cap_tokens == ps.len) return;
    SQUID_ASSERT(ps.global_kv && ps.len < ps.kv_cap_tokens);
    size_t src = 0, dst = 0;
    auto move = [&](size_t bpt, uint32_t cap) {  // segments only move down, in ascending order
        const size_t nbytes = std::min(ps.len, cap) * bpt;
        if (dst != src) std::memmove(ps.global_kv + dst, ps.global_kv + src, nbytes);
        dst += nbytes;
        src += std::min(ps.kv_cap_tokens, cap) * bpt;
    };
    const GlobalKVBytes per_tok = global_kv_bytes_for_tokens(kv_format, 1);
    auto pair = [&](uint32_t cap) {
        move(per_tok.data, cap);
        move(per_tok.data, cap);
        if (per_tok.scale > 0) { move(per_tok.scale, cap); move(per_tok.scale, cap); }
    };
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (schedule[vi].is_global) pair(UINT32_MAX);
    }
    if (ds_f_ring) pair(static_cast<uint32_t>(ds_kv_cap[1]));
    SQUID_ASSERT(dst == ps.global_kv_bytes);
    ps.kv_cap_tokens = ps.len;
    ps.global_kv_cap = ps.global_kv_bytes;
}

// Copies the first token_count tokens of a slot's paged global KV to or from a parked buffer laid
// out for layout_tokens tokens (the copy_global_kv layout). Adjacent physical pages are merged.
// Pages that lie entirely below from_token are skipped.
void Engine::copy_slot_global_kv(int slot_id, uint8_t* buf, uint32_t layout_tokens, uint32_t token_count, bool save_d2h, bool with_dspark, uint32_t from_token) {
    constexpr uint32_t kPage = static_cast<uint32_t>(KV_PAGE_SIZE);
    SQUID_ASSERT(token_count > 0 && token_count <= layout_tokens);
    const uint32_t n_pages = kv_pool.needed_pages_for(token_count);
    SQUID_ASSERT(n_pages <= kv_pool.slot_num_pages[slot_id]);
    const int32_t* pages = kv_pool.slot_pages[slot_id];
    const GlobalKVBytes per_tok = global_kv_bytes_for_tokens(kv_format, 1);

    auto copy = [&](uint8_t* dev, uint8_t* host, size_t nbytes) {
        if (save_d2h) CUDA_CHECK(cudaMemcpyAsync(host, dev, nbytes, cudaMemcpyDeviceToHost, stream));
        else          CUDA_CHECK(cudaMemcpyAsync(dev, host, nbytes, cudaMemcpyHostToDevice, stream));
    };
    auto paged = [&](void* dev_base, uint8_t* host, size_t bpt) {
        for (uint32_t p = std::min(from_token, token_count - 1) / kPage; p < n_pages;) {
            uint32_t run = 1;
            while (p + run < n_pages && pages[p + run] == pages[p] + static_cast<int32_t>(run)) ++run;
            const uint32_t t0 = p * kPage;
            const uint32_t nt = std::min(run * kPage, token_count - t0);
            copy(static_cast<uint8_t*>(dev_base) + static_cast<size_t>(pages[p]) * kPage * bpt, host + t0 * bpt, nt * bpt);
            p += run;
        }
    };

    size_t off = 0;
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global) continue;
        paged(k_cache[vi], buf + off, per_tok.data); off += layout_tokens * per_tok.data;
        paged(v_cache[vi], buf + off, per_tok.data); off += layout_tokens * per_tok.data;
        if (per_tok.scale > 0) {
            paged(k_scale[vi], buf + off, per_tok.scale); off += layout_tokens * per_tok.scale;
            paged(v_scale[vi], buf + off, per_tok.scale); off += layout_tokens * per_tok.scale;
        }
    }
    if (ds_f_ring) {
        const uint32_t ds_cap = static_cast<uint32_t>(ds_kv_cap[1]);
        const uint32_t ds_layout = std::min(layout_tokens, ds_cap);
        if (with_dspark) {
            const bool ds_paged = (ds_cap == context_tokens_max);
            SQUID_ASSERT(ds_paged || slot_id == 0);
            auto ds = [&](void* dev, size_t bpt) {
                if (bpt == 0) return;
                if (ds_paged) paged(dev, buf + off, bpt);
                else copy(static_cast<uint8_t*>(dev), buf + off, std::min(token_count, ds_cap) * bpt);
                off += ds_layout * bpt;
            };
            ds(ds_k_cache[1], per_tok.data);
            ds(ds_v_cache[1], per_tok.data);
            ds(ds_k_scale[1], per_tok.scale);
            ds(ds_v_scale[1], per_tok.scale);
        } else if (save_d2h) {
            const GlobalKVBytes dsz = global_kv_bytes_for_tokens(kv_format, ds_layout);
            const size_t ds_bytes = 2 * dsz.data + 2 * dsz.scale;
            std::memset(buf + off, 0, ds_bytes);
            off += ds_bytes;
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

// Brings a spilled conversation back into pinned RAM. On failure the entry is dropped.
bool Engine::load_parked_session_to_ram(uint32_t slot) {
    PrefixCache& pc = prefix_cache;
    ParkedSession& ps = pc.parked[slot];
    SQUID_ASSERT(ps.valid);
    if (!ps.on_disk) return true;
    const uint64_t t0 = clock_monotonic_ns();
    uint8_t* kv = alloc_pinned_bytes(ps.global_kv_bytes);
    if (!kv) return false;  // still usable from disk by an exclusive request
    bool alloc_ok = true;
    for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
        LocalStateCheckpoint& ck = ps.checkpoints[c];
        if (ck.valid && !ck.data) ck.data = alloc_pinned_bytes(pc.local_state_bytes);
        if (ck.valid && !ck.data) alloc_ok = false;
    }
    bool io_ok = alloc_ok;
    if (alloc_ok) {
        Sha256State sha{};
        if (ps.has_checksum) sha.init();
        uint64_t off = 0;
        auto read = [&](uint8_t* dst, size_t n) {
            if (!io_ok) return;
            io_ok = pc.disk_io.pread_exact(ps.disk_file, dst, n, off);
            if (io_ok && ps.has_checksum) sha.update(dst, n);
            off += n;
        };
        read(kv, ps.global_kv_bytes);
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            if (ps.checkpoints[c].valid) read(ps.checkpoints[c].data, pc.local_state_bytes);
        }
        if (io_ok && ps.has_checksum) {
            uint8_t got[32]{};
            sha.finish(got);
            io_ok = (std::memcmp(got, ps.data_sha256, 32) == 0);
        }
    }
    if (!io_ok) {
        free_pinned(kv);
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            free_pinned(ps.checkpoints[c].data);
            ps.checkpoints[c].data = nullptr;
        }
        if (!alloc_ok) return false;
        fprintf(stderr, "[cache] failed to load parked conversation from disk slot %u; discarding it\n", slot);
        ps.valid = false;
    } else {
        ps.global_kv = kv;
        ps.global_kv_cap = ps.global_kv_bytes;
        ps.kv_cap_tokens = ps.len;
    }
    ps.disk_file.close();
    ps.disk_fd = -1;
    ps.has_checksum = false;
    ps.on_disk = false;
    if (!pc.session_dir.empty()) (void)remove_session_files(pc.session_dir.c_str(), slot);
    ps.parked_ns = clock_monotonic_ns();
    if (io_ok) {
        printf("[cache] loaded parked conversation (%u tokens) from disk slot %u in %.1f ms\n", ps.len, slot,
               static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
    }
    return io_ok;
}

bool Engine::copy_global_kv_from_disk(DirectIoFile& file, uint32_t token_count, uint64_t* out_end_off, Sha256State* out_sha) {
    SQUID_ASSERT(token_count > 0 && file.is_open());
    PrefixCache& pc = prefix_cache;
    if (!pc.disk_io.is_initialized() && !pc.disk_io.init(true)) return false;
    if (!pc.disk_stage_buf) {
        pc.disk_stage_buf = alloc_pinned_bytes(PARK_STAGE_BYTES);
        if (!pc.disk_stage_buf) return false;
        pc.disk_stage_bytes = PARK_STAGE_BYTES;
    }

    // Partition pinned staging buffer into two 4 KiB-aligned ping-pong halves for H2D/disk overlap.
    const size_t half_stage = (pc.disk_stage_bytes / 2) & ~(kDirectIoSectorSize - 1);
    uint8_t* const stage[2] = {pc.disk_stage_buf, pc.disk_stage_buf + half_stage};

    struct ChunkJob {
        uint8_t* dev;
        uint64_t file_off;
        uint32_t len;
    };
    std::vector<ChunkJob> chunks;
    chunks.reserve(256);

    uint64_t off = 0;
    auto enqueue_seg = [&](void* dev, size_t nbytes) {
        size_t done = 0;
        while (done < nbytes) {
            const size_t max_c = (file.is_o_direct() && ((off & (kDirectIoSectorSize - 1)) != 0))
                                     ? std::min(half_stage, kDirectIoMaxAsyncReadBytes)
                                     : std::min(half_stage, kDirectIoFixedChunkBytes);
            const uint32_t chunk = static_cast<uint32_t>(std::min(nbytes - done, max_c));
            chunks.push_back(ChunkJob{static_cast<uint8_t*>(dev) + done, off, chunk});
            off += chunk;
            done += chunk;
        }
    };

    const GlobalKVBytes sz = global_kv_bytes_for_tokens(kv_format, token_count);
    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (!schedule[vi].is_global) continue;
        enqueue_seg(k_cache[vi], sz.data);
        enqueue_seg(v_cache[vi], sz.data);
        if (sz.scale > 0) {
            enqueue_seg(k_scale[vi], sz.scale);
            enqueue_seg(v_scale[vi], sz.scale);
        }
    }
    if (ds_f_ring) {
        const uint32_t ds_tokens = std::min(token_count, static_cast<uint32_t>(ds_kv_cap[1]));
        const GlobalKVBytes dsz = global_kv_bytes_for_tokens(kv_format, ds_tokens);
        enqueue_seg(ds_k_cache[1], dsz.data);
        enqueue_seg(ds_v_cache[1], dsz.data);
        if (dsz.scale > 0) {
            enqueue_seg(ds_k_scale[1], dsz.scale);
            enqueue_seg(ds_v_scale[1], dsz.scale);
        }
    }

    if (chunks.empty()) {
        if (out_end_off) *out_end_off = off;
        return true;
    }

    DirectIoAsyncRead ops[2]{};
    if (!pc.disk_io.begin_read(file, 0U, chunks[0].file_off, chunks[0].len, &ops[0])) {
        return false;
    }

    bool ok = true;
    for (size_t i = 0; i < chunks.size(); ++i) {
        const uint32_t b = static_cast<uint32_t>(i & 1U);
        const uint32_t nxt = b ^ 1U;
        if (i >= 2 && pc.disk_h2d_events[b]) {
            CUDA_CHECK(cudaEventSynchronize(pc.disk_h2d_events[b]));
        }
        if (!pc.disk_io.finish_read(file, ops[b], stage[b])) {
            ok = false;
            if (ops[nxt].active) {
                std::vector<uint8_t> discard(ops[nxt].len);
                (void)pc.disk_io.finish_read(file, ops[nxt], discard.data());
            }
            break;
        }
        if (i + 1 < chunks.size()) {
            if (!pc.disk_io.begin_read(file, nxt, chunks[i + 1].file_off, chunks[i + 1].len, &ops[nxt])) {
                ok = false;
                break;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(chunks[i].dev, stage[b], chunks[i].len, cudaMemcpyHostToDevice, stream));
        if (pc.disk_h2d_events[b]) {
            CUDA_CHECK(cudaEventRecord(pc.disk_h2d_events[b], stream));
        }
        if (out_sha) out_sha->update(stage[b], chunks[i].len);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!ok) return false;
    if (out_end_off) *out_end_off = off;
    return true;
}

bool Engine::spill_parked_session_to_disk(uint32_t slot) {
    PrefixCache& pc = prefix_cache;
    ParkedSession& ps = pc.parked[slot];
    if (!ps.valid || ps.on_disk || ps.len == 0 || !ps.global_kv || ps.global_kv_bytes == 0) return false;
    if (!pc.disk_io.is_initialized() && !pc.disk_io.init(true)) return false;

    const uint64_t t0 = clock_monotonic_ns();
    compact_parked_kv(ps);
    size_t spilled_bytes = ps.global_kv_bytes;
    for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
        if (ps.checkpoints[c].valid && ps.checkpoints[c].data) spilled_bytes += pc.local_state_bytes;
    }

    if (!pc.session_dir.empty()) {
        SessionManifest m{};
        m.kv_format = static_cast<uint8_t>(kv_format);
        m.use_mtp = ps.use_mtp ? 1u : 0u;
        m.has_dspark = (ds_f_ring != nullptr) ? 1u : 0u;
        m.num_tokens = ps.len;
        m.has_adapter = (ps.adapter_uid != 0) ? 1u : 0u;
        m.adapter_uid = ps.adapter_uid;
        if (m.has_adapter) {
            const size_t an_len = std::min(ps.adapter_name.size(), kSessionAdapterNameBytes - 1);
            if (an_len > 0) std::memcpy(m.adapter_name, ps.adapter_name.data(), an_len);
            m.adapter_name[an_len] = '\0';
            std::memcpy(m.adapter_fingerprint, ps.adapter_fingerprint, 32);
        }
        m.global_kv_bytes = ps.global_kv_bytes;
        m.local_state_bytes = pc.local_state_bytes;
        m.last_used = ps.last_used;
        const size_t id_len = std::min(pc.model_id.size(), kSessionModelIdBytes - 1);
        if (id_len > 0) std::memcpy(m.model_id, pc.model_id.data(), id_len);
        m.model_id[id_len] = '\0';

        const uint8_t* ckpt_ptrs[PREFIX_CHECKPOINT_COUNT]{};
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            const LocalStateCheckpoint& ck = ps.checkpoints[c];
            if (ck.valid && ck.data) {
                m.checkpoint_valid[c] = 1u;
                m.checkpoint_pos[c] = ck.pos;
                ckpt_ptrs[c] = ck.data;
            }
        }

        ps.disk_file.close();
        ps.disk_fd = -1;
        std::string saved_data_path;
        if (!save_session_atomic(pc.disk_io, pc.session_dir.c_str(), slot, m,
                                 ps.tokens, ps.global_kv, ckpt_ptrs, ps.data_sha256, &saved_data_path)) {
            return false;
        }
        if (!ps.disk_file.open(saved_data_path.c_str(), true, false, true, 0600)) {
            return false;
        }
        ps.disk_fd = ps.disk_file.fd();
        ps.has_checksum = true;
    } else {
        ps.disk_file.close();
        ps.disk_fd = -1;
        if (!ps.disk_file.open_unlinked_temp(nullptr, true)) return false;

        uint64_t off = 0;
        if (!pc.disk_io.pwrite_exact(ps.disk_file, ps.global_kv, ps.global_kv_bytes, off)) {
            ps.disk_file.close();
            return false;
        }
        off += ps.global_kv_bytes;

        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            const LocalStateCheckpoint& ck = ps.checkpoints[c];
            if (!ck.valid || !ck.data) continue;
            if (!pc.disk_io.pwrite_exact(ps.disk_file, ck.data, pc.local_state_bytes, off)) {
                ps.disk_file.close();
                return false;
            }
            off += pc.local_state_bytes;
        }

        if (!ps.disk_file.sync_logical_size()) {
            ps.disk_file.close();
            return false;
        }
        ps.disk_file.drop_cache();
        ps.disk_fd = ps.disk_file.fd();
        ps.has_checksum = false;
    }

    free_pinned(ps.global_kv);
    ps.global_kv = nullptr;
    ps.global_kv_cap = 0;
    ps.kv_cap_tokens = 0;
    for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
        free_pinned(ps.checkpoints[c].data);
        ps.checkpoints[c].data = nullptr;
    }
    ps.on_disk = true;
    printf("[cache] spilled parked conversation (%u tokens, %.1f MiB) from slot %u to disk (%s%s) in %.1f ms\n",
           ps.len, static_cast<double>(spilled_bytes) / 1048576.0, slot,
           ps.disk_file.is_o_direct() ? "O_DIRECT" : "buffered",
           pc.session_dir.empty() ? "" : ", persistent",
           static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
    std::fflush(stdout);
    return true;
}

uint32_t Engine::reload_persistent_sessions() {
    PrefixCache& pc = prefix_cache;
    if (!pc.enabled || pc.session_dir.empty() || pc.parked_count == 0) return 0;
    if (!pc.disk_io.is_initialized() && !pc.disk_io.init(true)) return 0;

    // Snapshot currently loaded LoRA adapters (name + SHA-256 weight fingerprint + live UID)
    // so reload_persistent_sessions verifies cryptographic identity instead of process-local UIDs.
    std::vector<std::string> adapter_names;
    std::vector<std::array<uint8_t, 32>> adapter_fps;
    std::vector<uint64_t> adapter_uids;
    if (lora_max > 0) {
        std::lock_guard<std::mutex> lk(lora_slots_mutex());
        for (int a = 0; a < lora_max; ++a) {
            if (!lora_slots[a].loaded) continue;
            adapter_names.push_back(lora_slots[a].name);
            std::array<uint8_t, 32> fp{};
            std::memcpy(fp.data(), lora_slots[a].fingerprint, 32);
            adapter_fps.push_back(fp);
            adapter_uids.push_back(lora_slots[a].uid);
        }
    }
    std::vector<SessionAdapterIdentity> loaded_adapters(adapter_names.size());
    for (size_t i = 0; i < adapter_names.size(); ++i) {
        loaded_adapters[i].name = adapter_names[i];
        loaded_adapters[i].fingerprint = adapter_fps[i].data();
        loaded_adapters[i].live_uid = adapter_uids[i];
    }

    SessionExpectedMeta expected{};
    expected.kv_format = static_cast<uint8_t>(kv_format);
    expected.model_id = pc.model_id;
    expected.has_dspark = (ds_f_ring != nullptr);
    expected.local_state_bytes = pc.local_state_bytes;
    expected.context_tokens_max = context_tokens_max;
    expected.min_tokens = PARK_MIN_TOKENS;
    expected.allow_nonzero_adapter = (lora_max > 0);
    expected.loaded_adapters = loaded_adapters.empty() ? nullptr : loaded_adapters.data();
    expected.loaded_adapter_count = loaded_adapters.size();

    uint32_t loaded = 0;
    for (uint32_t slot = 0; slot < pc.parked_count; ++slot) {
        SessionManifest m{};
        std::vector<int32_t> tokens;
        DirectIoFile df;
        std::string err;
        uint64_t matched_adapter_uid = 0;

        // First probe manifest/data; verify exact global_kv_bytes after reading num_tokens
        if (!load_and_verify_session(pc.disk_io, pc.session_dir.c_str(), slot, expected, 0,
                                     &m, &tokens, &df, &err, &matched_adapter_uid)) {
            if (err != "manifest not found") {
                fprintf(stderr, "[cache] rejected persistent session slot %u: %s\n", slot, err.c_str());
            }
            continue;
        }
        const uint64_t want_kv = compute_global_kv_prefix_bytes(m.num_tokens);
        if (m.global_kv_bytes != want_kv) {
            fprintf(stderr, "[cache] rejected persistent session slot %u: global_kv_bytes mismatch (%llu != %llu)\n",
                    slot, static_cast<unsigned long long>(m.global_kv_bytes),
                    static_cast<unsigned long long>(want_kv));
            df.close();
            continue;
        }

        ParkedSession& ps = pc.parked[slot];
        if (ps.tokens) free_host(ps.tokens);
        ps.tokens_cap = std::min(context_tokens_max, m.num_tokens + m.num_tokens / 4 + 1024);
        ps.tokens = alloc_host_zeroed<int32_t>(ps.tokens_cap);
        std::memcpy(ps.tokens, tokens.data(), static_cast<size_t>(m.num_tokens) * sizeof(int32_t));
        ps.len = m.num_tokens;
        ps.global_kv = nullptr;
        ps.global_kv_bytes = static_cast<size_t>(m.global_kv_bytes);
        ps.global_kv_cap = 0;
        ps.kv_cap_tokens = 0;
        ps.use_mtp = (m.use_mtp != 0);
        ps.adapter_uid = matched_adapter_uid;
        if (m.has_adapter != 0) {
            const size_t alen = ::strnlen(m.adapter_name, kSessionAdapterNameBytes);
            ps.adapter_name.assign(m.adapter_name, alen);
            std::memcpy(ps.adapter_fingerprint, m.adapter_fingerprint, 32);
        } else {
            ps.adapter_name.clear();
            std::memset(ps.adapter_fingerprint, 0, sizeof(ps.adapter_fingerprint));
        }
        ps.last_used = (m.last_used > 0) ? m.last_used : (++pc.use_clock);
        if (ps.last_used > pc.use_clock) pc.use_clock = ps.last_used;
        ps.parked_ns = clock_monotonic_ns();
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            ps.checkpoints[c].valid = (m.checkpoint_valid[c] != 0);
            ps.checkpoints[c].pos = m.checkpoint_pos[c];
            ps.checkpoints[c].data = nullptr;
        }
        ps.disk_file = std::move(df);
        ps.disk_fd = ps.disk_file.fd();
        ps.has_checksum = true;
        std::memcpy(ps.data_sha256, m.data_sha256, 32);
        ps.on_disk = true;
        ps.valid = true;
        ++loaded;
    }
    return loaded;
}

uint32_t Engine::spill_stale_parked_sessions(uint64_t timeout_ns, int32_t exclude_slot) {
    PrefixCache& pc = prefix_cache;
    if (!pc.enabled || pc.parked_count == 0) return 0;
    const uint64_t now = clock_monotonic_ns();
    uint32_t spilled = 0;
    for (uint32_t i = 0; i < pc.parked_count; ++i) {
        if (static_cast<int32_t>(i) == exclude_slot) continue;
        const ParkedSession& ps = pc.parked[i];
        if (ps.valid && !ps.on_disk && (now - ps.parked_ns) >= timeout_ns) {
            if (spill_parked_session_to_disk(i)) ++spilled;
        }
    }
    return spilled;
}

namespace {
uint32_t common_prefix_len(const int32_t* a, uint32_t a_len, const int32_t* b, uint32_t b_len) {
    const uint32_t n = std::min(a_len, b_len);
    uint32_t i = 0;
    while (i < n && a[i] == b[i]) ++i;
    return i;
}
} // namespace

// Sizes a parked slot's token and pinned KV buffers for `len` tokens and detaches any disk copy.
// Returns false when out of pinned memory (an existing on-disk session is then left intact).
bool Engine::prepare_parked_buffers(uint32_t slot, uint32_t len) {
    PrefixCache& pc = prefix_cache;
    ParkedSession& ps = pc.parked[slot];
    // Allocate pinned global_kv BEFORE closing/unlinking any existing persistent disk files for `slot`,
    // so an OOM failure preserves the prior on-disk session intact.
    if (ps.global_kv == nullptr || ps.kv_cap_tokens < len) {
        const uint32_t new_cap_tokens = std::min(context_tokens_max, len + len / 4 + 1024);
        const size_t new_cap = compute_global_kv_prefix_bytes(new_cap_tokens);
        if (!ps.on_disk && ps.global_kv) {
            free_pinned(ps.global_kv);
            ps.global_kv = nullptr;
            ps.global_kv_cap = 0;
            ps.kv_cap_tokens = 0;
        }
        uint8_t* new_kv = alloc_pinned_bytes(new_cap);
        while (!new_kv) {
            // Memory pressure: spill oldest in-RAM parked session to disk and retry.
            int32_t spill_idx = -1;
            for (uint32_t i = 0; i < pc.parked_count; ++i) {
                if (i == slot) continue;
                if (pc.parked[i].valid && !pc.parked[i].on_disk) {
                    if (spill_idx < 0 || pc.parked[i].last_used < pc.parked[spill_idx].last_used) {
                        spill_idx = static_cast<int32_t>(i);
                    }
                }
            }
            if (spill_idx < 0 || !spill_parked_session_to_disk(static_cast<uint32_t>(spill_idx))) break;
            new_kv = alloc_pinned_bytes(new_cap);
        }
        if (!new_kv) {  // out of pinned memory: preserve any existing on-disk session in `slot`
            if (!ps.on_disk) ps.valid = false;
            fprintf(stderr, "[cache] could not pin %.1f MiB to park a conversation\n", static_cast<double>(new_cap) / 1048576.0);
            return false;
        }
        ps.global_kv = new_kv;
        ps.global_kv_cap = new_cap;
        ps.kv_cap_tokens = new_cap_tokens;
    }

    ps.disk_file.close();
    ps.disk_fd = -1;
    ps.has_checksum = false;
    if (!pc.session_dir.empty()) {
        (void)remove_session_files(pc.session_dir.c_str(), slot);
    }
    ps.on_disk = false;

    if (ps.tokens_cap < len) {
        if (ps.tokens) free_host(ps.tokens);
        ps.tokens_cap = std::min(context_tokens_max, len + len / 4 + 1024);
        ps.tokens = alloc_host_zeroed<int32_t>(ps.tokens_cap);
    }
    return true;
}

// Copies the live conversation (tokens, global KV, valid checkpoints) into a parked slot:
// a free one, else the least recently used one other than `exclude_slot`. Live checkpoints past
// `reusable_len` cannot serve the next request, so their buffers are swapped instead of copied.
void Engine::park_live_session(int32_t exclude_slot, uint32_t reusable_len) {
    PrefixCache& pc = prefix_cache;
    if (pc.parked_count == 0 || pc.session_len < PARK_MIN_TOKENS) return;
    spill_stale_parked_sessions(PARK_DISK_SPILL_NS, exclude_slot);
    int32_t slot = -1;
    for (uint32_t i = 0; i < pc.parked_count; ++i) {
        if (static_cast<int32_t>(i) == exclude_slot) continue;
        if (!pc.parked[i].valid) { slot = static_cast<int32_t>(i); break; }
        if (slot < 0 || pc.parked[i].last_used < pc.parked[slot].last_used) slot = static_cast<int32_t>(i);
    }
    if (slot < 0) return;
    ParkedSession& ps = pc.parked[slot];
    const uint32_t len = pc.session_len;
    if (!prepare_parked_buffers(static_cast<uint32_t>(slot), len)) return;
    const uint64_t t0 = clock_monotonic_ns();
    std::memcpy(ps.tokens, pc.session_tokens, static_cast<size_t>(len) * sizeof(int32_t));
    copy_global_kv(ps.global_kv, ps.global_kv_cap, len, true, ps.kv_cap_tokens);
    for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
        const LocalStateCheckpoint& src = pc.checkpoints[c];
        LocalStateCheckpoint& dst = ps.checkpoints[c];
        dst.valid = src.valid && src.pos <= len;
        dst.pos = src.pos;
        if (!dst.valid) continue;
        if (!dst.data) dst.data = alloc_pinned_bytes(pc.local_state_bytes);
        if (!dst.data) { dst.valid = false; continue; }
        if (src.pos > reusable_len) {
            std::swap(dst.data, pc.checkpoints[c].data);
            pc.checkpoints[c].valid = false;
        } else {
            std::memcpy(dst.data, src.data, pc.local_state_bytes);
        }
    }
    ps.len = len;
    ps.global_kv_bytes = compute_global_kv_prefix_bytes(len);
    ps.probation = false;
    ps.use_mtp = pc.session_use_mtp;
    ps.adapter_uid = pc.session_adapter_uid;
    ps.adapter_name = pc.session_adapter_name;
    std::memcpy(ps.adapter_fingerprint, pc.session_adapter_fingerprint, 32);
    ps.valid = true;
    ps.on_disk = false;
    ps.last_used = ++pc.use_clock;
    ps.parked_ns = clock_monotonic_ns();
    printf("[cache] parked conversation (%u tokens) in slot %d in %.1f ms\n", len, slot,
           static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
}

// Makes a parked conversation the live one. The GPU's local state is not valid for it, so the
// prefill restores the best checkpoint at or below the common prefix.
// With keep_parked the slot stays valid: the request only shares an early prefix (e.g. the system
// prompt) and will overwrite the live copy past it, so the parked conversation must survive.
void Engine::restore_parked_session(uint32_t slot, bool keep_parked) {
    PrefixCache& pc = prefix_cache;
    ParkedSession& ps = pc.parked[slot];
    SQUID_ASSERT(ps.valid && ps.len > 0);
    const uint64_t t0 = clock_monotonic_ns();
    const bool from_disk = ps.on_disk;
    std::memcpy(pc.session_tokens, ps.tokens, static_cast<size_t>(ps.len) * sizeof(int32_t));
    if (from_disk) {
        uint64_t off = 0;
        Sha256State sha{};
        if (ps.has_checksum) sha.init();
        bool disk_ok = copy_global_kv_from_disk(ps.disk_file, ps.len, &off, ps.has_checksum ? &sha : nullptr);
        for (size_t c = 0; disk_ok && c < PREFIX_CHECKPOINT_COUNT; ++c) {
            LocalStateCheckpoint& dst = pc.checkpoints[c];
            const LocalStateCheckpoint& src = ps.checkpoints[c];
            dst.valid = src.valid;
            dst.pos = src.pos;
            if (src.valid) {
                if (!pc.disk_io.pread_exact(ps.disk_file, dst.data, pc.local_state_bytes, off)) {
                    disk_ok = false;
                    break;
                }
                if (ps.has_checksum) sha.update(dst.data, pc.local_state_bytes);
                off += pc.local_state_bytes;
            }
        }
        if (disk_ok && ps.has_checksum) {
            uint8_t got_sha[32]{};
            sha.finish(got_sha);
            if (std::memcmp(got_sha, ps.data_sha256, 32) != 0) {
                fprintf(stderr, "[cache] persistent session slot %u failed SHA-256 verification on restore; failing closed\n", slot);
                disk_ok = false;
            }
        }
        if (!disk_ok) {
            fprintf(stderr, "[cache] failed to restore parked conversation from disk slot %u; discarding corrupt/unreadable cache\n", slot);
            ps.disk_file.close();
            ps.disk_fd = -1;
            ps.on_disk = false;
            ps.has_checksum = false;
            ps.valid = false;
            pc.session_len = 0;
            pc.gpu_live_at_pos = -1;
            for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) pc.checkpoints[c].valid = false;
            return;
        }
        if (!keep_parked) {
            ps.disk_file.close();
            ps.disk_fd = -1;
            ps.on_disk = false;
            ps.has_checksum = false;
            if (!pc.session_dir.empty()) {
                (void)remove_session_files(pc.session_dir.c_str(), slot);
            }
        } else {
            ps.disk_file.drop_cache();
            ps.parked_ns = clock_monotonic_ns();
        }
    } else {
        copy_global_kv(ps.global_kv, ps.global_kv_cap, ps.len, false, ps.kv_cap_tokens);
        for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
            LocalStateCheckpoint& dst = pc.checkpoints[c];
            LocalStateCheckpoint& src = ps.checkpoints[c];
            dst.valid = src.valid;
            dst.pos = src.pos;
            if (!src.valid) continue;
            if (keep_parked) std::memcpy(dst.data, src.data, pc.local_state_bytes);
            else             std::swap(dst.data, src.data);
        }
        if (keep_parked) ps.parked_ns = clock_monotonic_ns();
    }
    rebuild_qbox_pages(ps.len);
    pc.session_len = ps.len;
    pc.session_use_mtp = ps.use_mtp;
    pc.session_adapter_uid = ps.adapter_uid;
    pc.session_adapter_name = ps.adapter_name;
    std::memcpy(pc.session_adapter_fingerprint, ps.adapter_fingerprint, 32);
    pc.gpu_live_at_pos = -1;
    ps.valid = keep_parked;
    ps.probation = false;
    printf("[cache] restored parked conversation (%u tokens) from slot %u%s in %.1f ms\n", ps.len, slot,
           from_disk ? " (disk)" : "",
           static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
}

namespace {
// Deepest prompt checkpoint of a conversation (the 2k boundary or the end of its last prompt):
// a request that matches at least this far continues that conversation.
uint32_t prompt_anchor(const LocalStateCheckpoint* ckpts) {
    uint32_t a = 0;
    for (size_t c = 1; c <= 2; ++c) {
        if (ckpts[c].valid && ckpts[c].pos > a) a = ckpts[c].pos;
    }
    return a;
}
} // namespace

// Best parked conversation for a batch slot: the one with the deepest checkpoint inside the common
// prefix. At least one prompt token is always left to prefill.
int32_t Engine::find_parked_match(uint64_t uid, const int32_t* prompt, uint32_t prompt_len, bool use_mtp, uint32_t* out_start) const {
    const PrefixCache& pc = prefix_cache;
    int32_t best = -1;
    uint32_t best_start = 0;
    if (pc.enabled && prompt_len > PARK_MIN_TOKENS) {
        const uint32_t ds_cap = (ds_f_ring != nullptr) ? static_cast<uint32_t>(ds_kv_cap[1]) : 0u;
        for (uint32_t i = 0; i < pc.parked_count; ++i) {
            const ParkedSession& ps = pc.parked[i];
            if (!ps.valid || ps.adapter_uid != uid) continue;
            if (use_mtp && !ps.use_mtp) continue;
            // An unpaged DSpark ring that wrapped only holds the state at the very end.
            const bool only_end = use_mtp && ds_cap < context_tokens_max && ps.len > ds_cap;
            const uint32_t common = common_prefix_len(ps.tokens, ps.len, prompt, prompt_len - 1);
            for (const LocalStateCheckpoint& ck : ps.checkpoints) {
                if (only_end && ck.pos != ps.len) continue;
                if (ck.valid && ck.pos <= common && ck.pos >= PARK_MIN_TOKENS && ck.pos > best_start) {
                    best = static_cast<int32_t>(i);
                    best_start = ck.pos;
                }
            }
        }
    }
    if (out_start) *out_start = best_start;
    return best;
}

int32_t Engine::protect_parked_match(int slot_id, const int32_t* prompt, uint32_t prompt_len, bool use_mtp) {
    PrefixCache& pc = prefix_cache;
    const uint64_t uid = active_adapter_uid(slot_id);
    uint32_t start = 0;
    const int32_t m = find_parked_match(uid, prompt, prompt_len, use_mtp, &start);
    if (m < 0) return -1;
    if (pc.session_len > 0 && pc.session_adapter_uid == uid && (!use_mtp || pc.session_use_mtp)) {
        uint32_t live_common = common_prefix_len(pc.session_tokens, pc.session_len, prompt, prompt_len);
        const uint32_t ds_cap = (ds_f_ring != nullptr) ? static_cast<uint32_t>(ds_kv_cap[1]) : 0u;
        const bool live_only_end = use_mtp && ds_f_ring != nullptr && ds_cap < context_tokens_max && pc.session_len > ds_cap;
        if (!live_only_end || live_common == pc.session_len) {
            if (live_common > start) return -1;  // the live one is closer
        }
    }
    pc.parked[m].last_used = ++pc.use_clock;
    pc.parked[m].parked_ns = clock_monotonic_ns();  // about to be used: do not spill it either
    return m;
}

uint32_t Engine::restore_slot_prefix(int slot_id, const int32_t* prompt, uint32_t prompt_len, bool use_mtp) {
    PrefixCache& pc = prefix_cache;
    uint32_t start = 0;
    const int32_t m = find_parked_match(active_adapter_uid(slot_id), prompt, prompt_len, use_mtp, &start);
    if (m < 0 || !load_parked_session_to_ram(static_cast<uint32_t>(m))) return 0;
    ParkedSession& ps = pc.parked[m];
    const LocalStateCheckpoint* ck = nullptr;
    for (const LocalStateCheckpoint& c : ps.checkpoints) {
        if (c.valid && c.pos == start) { ck = &c; break; }
    }
    SQUID_ASSERT(ck != nullptr && ck->data != nullptr);
    const uint64_t t0 = clock_monotonic_ns();
    copy_local_state(slot_id, ck->data, false, use_mtp);
    copy_slot_global_kv(slot_id, ps.global_kv, ps.kv_cap_tokens, start, false, use_mtp);  // syncs both copies
    if (kv_pager.is_active() && start > 0) kv_pager.mark_dirty_range(slot_id, 0, kv_pool.needed_pages_for(start));
    rebuild_qbox_pages(start, d_page_table + static_cast<size_t>(slot_id) * MAX_KV_PAGES);
    ps.last_used = ++pc.use_clock;
    ps.parked_ns = clock_monotonic_ns();
    ps.probation = false;
    printf("[cache] batch slot %d reuses %u of %u prompt tokens from parked slot %d in %.1f ms\n", slot_id, start, prompt_len, m,
           static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
    return start;
}

uint64_t Engine::note_prompt_end(uint64_t adapter_uid, const int32_t* prompt, uint32_t len) {
    PrefixCache& pc = prefix_cache;
    const PromptEnd* known[PROMPT_END_HISTORY];
    size_t n = 0;
    for (const PromptEnd& e : pc.prompt_ends) {
        if (e.len > 0 && e.len <= len) known[n++] = &e;
    }
    std::sort(known, known + n, [](const PromptEnd* a, const PromptEnd* b) { return a->len < b->len; });
    uint64_t h = adapter_uid + 0x9E3779B97F4A7C15ULL;
    uint64_t prev = 0;
    size_t k = 0;
    for (uint32_t i = 0; i < len; ++i) {
        h = (h ^ static_cast<uint32_t>(prompt[i])) * 0xBF58476D1CE4E5B9ULL;
        h ^= h >> 31;
        for (; k < n && known[k]->len == i + 1; ++k) {
            if (known[k]->hash == h) prev = std::max(prev, known[k]->clock);
        }
    }
    pc.prompt_ends[pc.prompt_end_next] = PromptEnd{h, ++pc.use_clock, len};
    pc.prompt_end_next = (pc.prompt_end_next + 1) % PROMPT_END_HISTORY;
    return prev;
}

void Engine::park_slot_prefix(int slot_id, const int32_t* prompt, uint32_t len, bool use_mtp, bool system_prefix) {
    PrefixCache& pc = prefix_cache;
    if (!pc.enabled || pc.parked_count == 0 || len < PARK_MIN_TOKENS) return;
    const uint64_t uid = active_adapter_uid(slot_id);
    // The final park of the same prompt follows a system-prefix one, so that one is not recorded.
    const uint64_t prev_turn = system_prefix ? 0 : note_prompt_end(uid, prompt, len);
    int32_t slot = -1;
    uint32_t common = 0;
    for (uint32_t i = 0; i < pc.parked_count; ++i) {
        const ParkedSession& ps = pc.parked[i];
        if (!ps.valid || ps.adapter_uid != uid) continue;
        const uint32_t c = common_prefix_len(ps.tokens, ps.len, prompt, len);
        if (c == len && (ps.use_mtp || !use_mtp)) {
            for (const LocalStateCheckpoint& ck : ps.checkpoints) {
                if (ck.valid && ck.pos == len) {  // already parked, e.g. a regenerated reply
                    pc.parked[i].last_used = ++pc.use_clock;
                    return;
                }
            }
        }
        // Same conversation, one turn earlier: replace it. A prefix shared only through the
        // system prompt is a different conversation and stays.
        const uint32_t anchor = prompt_anchor(ps.checkpoints);
        const bool continues = (c == ps.len) || (anchor >= PARK_MIN_TOKENS && c >= anchor);
        if (continues && c > common) { common = c; slot = static_cast<int32_t>(i); }
    }
    if (slot >= 0 && pc.parked[slot].use_mtp && !use_mtp) return;  // keep the entry that can still draft
    const bool continues = (slot >= 0);
    if (!continues) {
        // Take a free slot, else one idle for a while. A prompt seen for the first time may be a
        // one-shot: it only replaces the newest entry that is itself unproven. A returning
        // conversation replaces the oldest unproven entry, or a proven one that was last used
        // before this conversation's previous turn.
        const uint64_t now = clock_monotonic_ns();
        int32_t stale = -1, newest = -1, oldest = -1, lru = -1;
        for (uint32_t i = 0; i < pc.parked_count; ++i) {
            const ParkedSession& ps = pc.parked[i];
            const int32_t si = static_cast<int32_t>(i);
            if (!ps.valid) { slot = si; break; }
            if (lru < 0 || ps.last_used < pc.parked[lru].last_used) lru = si;
            if (now - ps.parked_ns >= PARK_STALE_NS && (stale < 0 || ps.last_used < pc.parked[stale].last_used)) stale = si;
            if (ps.probation && (newest < 0 || ps.last_used > pc.parked[newest].last_used)) newest = si;
            if (ps.probation && (oldest < 0 || ps.last_used < pc.parked[oldest].last_used)) oldest = si;
        }
        if (slot < 0) slot = stale;
        if (slot < 0) slot = (prev_turn > 0) ? oldest : newest;
        if (slot < 0 && pc.parked[lru].last_used < prev_turn) slot = lru;
        if (slot < 0) return;
    }
    ParkedSession& ps = pc.parked[slot];
    // Entries saved without draft state cannot lend their checkpoints or KV to one that has it.
    const bool had_ram_ckpts = continues && !ps.on_disk && (ps.use_mtp || !use_mtp);
    // Tokens before `common` are already in the buffer unless it has to be replaced.
    const uint32_t ds_cap = (ds_f_ring != nullptr) ? static_cast<uint32_t>(ds_kv_cap[1]) : UINT32_MAX;
    const bool append = had_ram_ckpts && ps.global_kv && ps.kv_cap_tokens >= len && ds_cap >= len;
    const uint64_t t0 = clock_monotonic_ns();
    if (!prepare_parked_buffers(static_cast<uint32_t>(slot), len)) return;
    ps.valid = false;  // buffers are being rewritten

    LocalStateCheckpoint* ck = ps.checkpoints;
    for (size_t c = 0; c < PREFIX_CHECKPOINT_COUNT; ++c) {
        if (!had_ram_ckpts || !ck[c].data || ck[c].pos > common) ck[c].valid = false;
    }
    // Slot 0 = system prefix, 1 = previous prompt end (serves an edited last message), 2 = this prompt end.
    const size_t dst = system_prefix ? 0 : 2;
    if (!system_prefix && ck[2].valid) std::swap(ck[1], ck[2]);
    if (!ck[dst].data) ck[dst].data = alloc_pinned_bytes(pc.local_state_bytes);
    if (!ck[dst].data) { ck[dst].valid = false; return; }
    copy_local_state(slot_id, ck[dst].data, true, use_mtp);
    copy_slot_global_kv(slot_id, ps.global_kv, ps.kv_cap_tokens, len, true, use_mtp, append ? common : 0u);  // syncs both copies
    ck[dst].pos = len;
    ck[dst].valid = true;

    std::memcpy(ps.tokens, prompt, static_cast<size_t>(len) * sizeof(int32_t));
    ps.len = len;
    ps.global_kv_bytes = compute_global_kv_prefix_bytes(len);
    ps.use_mtp = use_mtp;
    active_adapter_info(slot_id, &ps.adapter_uid, &ps.adapter_name, ps.adapter_fingerprint);
    if (!continues) ps.probation = (prev_turn == 0);
    ps.last_used = ++pc.use_clock;
    ps.parked_ns = clock_monotonic_ns();
    ps.valid = true;
    printf("[cache] parked batch slot %d prompt (%u tokens) in slot %d in %.1f ms\n", slot_id, len, slot,
           static_cast<double>(clock_monotonic_ns() - t0) / 1e6);
}

// Before a request: if it continues a parked conversation better than the live one, swap that
// conversation in; if it starts a different conversation that would wipe the live one, park the
// live one first. Short side requests (handled by the shield) leave everything as it is.
void Engine::select_session_for_prompt(const int32_t* prompt, uint32_t prompt_len, uint32_t max_new_tokens, bool use_mtp, bool prefix_cache_usable) {
    PrefixCache& pc = prefix_cache;
    if (!pc.enabled || pc.parked_count == 0) return;
    const uint32_t limit = prompt_len > 1 ? prompt_len - 1 : 0;
    const uint64_t uid = active_adapter_uid(0);
    const uint32_t ds_cap = (ds_f_ring != nullptr) ? static_cast<uint32_t>(ds_kv_cap[1]) : 0u;
    uint32_t live_common = (pc.session_len > 0 && pc.session_adapter_uid == uid && (!use_mtp || pc.session_use_mtp))
        ? common_prefix_len(pc.session_tokens, pc.session_len, prompt, limit) : 0;
    const bool live_only_end = use_mtp && ds_f_ring != nullptr && ds_cap < context_tokens_max && pc.session_len > ds_cap;
    if (live_only_end && live_common < pc.session_len) live_common = 0;

    if (!prefix_cache_usable) {
        // e.g. an image request: it resets the engine, so keep the live conversation.
        park_live_session(-1);
        return;
    }
    const uint32_t replay_w = (swa_replay_tokens >= static_cast<uint32_t>(SWA_WINDOW))
        ? ((std::min(swa_replay_tokens, context_tokens_max) + 7u) & ~7u) : 0u;
    uint32_t live_usable = 0;
    if (live_common > 0) {
        if (pc.gpu_live_at_pos > 0 &&
            static_cast<uint32_t>(pc.gpu_live_at_pos) <= live_common &&
            (!live_only_end || static_cast<uint32_t>(pc.gpu_live_at_pos) == pc.session_len)) {
            live_usable = static_cast<uint32_t>(pc.gpu_live_at_pos);
        }
        for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
            const auto& ck = pc.checkpoints[s];
            if (!ck.valid || ck.pos > live_common) continue;
            if (live_only_end && ck.pos != pc.session_len) continue;
            if (ck.pos > live_usable) live_usable = ck.pos;
        }
        if (replay_w > 0 && !live_only_end && live_common >= replay_w && live_common - replay_w > live_usable) {
            live_usable = live_common - replay_w;
        }
    }
    int32_t best = -1;
    uint32_t best_common = 0;
    uint32_t best_usable = 0;
    for (uint32_t i = 0; i < pc.parked_count; ++i) {
        const ParkedSession& ps = pc.parked[i];
        if (!ps.valid || (use_mtp && !ps.use_mtp) || ps.adapter_uid != uid) continue;
        const bool ps_only_end = use_mtp && ds_f_ring != nullptr && ds_cap < context_tokens_max && ps.len > ds_cap;
        const uint32_t c = common_prefix_len(ps.tokens, ps.len, prompt, limit);
        if (ps_only_end && c < ps.len) continue;
        uint32_t usable = 0;
        for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
            const auto& ck = ps.checkpoints[s];
            if (!ck.valid || ck.pos > c) continue;
            if (ps_only_end && ck.pos != ps.len) continue;
            if (ck.pos > usable) usable = ck.pos;
        }
        if (replay_w > 0 && !ps_only_end && c >= replay_w && c - replay_w > usable) {
            usable = c - replay_w;
        }
        if (usable < PARK_MIN_TOKENS) continue;
        if (usable > best_usable || (usable == best_usable && c > best_common)) {
            best_usable = usable;
            best_common = c;
            best = static_cast<int32_t>(i);
        }
    }
    if (best >= 0 && best_usable >= PARK_MIN_TOKENS && best_usable > live_usable + 256) {
        park_live_session(best);
        const uint32_t anchor = prompt_anchor(pc.parked[best].checkpoints);
        const bool continues = (anchor >= PARK_MIN_TOKENS && best_common >= anchor);
        restore_parked_session(static_cast<uint32_t>(best), !continues);
        pc.parked[best].last_used = ++pc.use_clock;
        return;
    }
    const uint32_t side_need = prompt_len + max_new_tokens + 16;
    const bool shielded = (pc.session_len >= 1024 && live_common < 512 && side_need <= SIDE_SHIELD_MAX_TOKENS);
    // Conversations that share a long system prompt have a large common prefix but are still
    // different conversations: park the live one unless the request continues its last prompt.
    const bool continues_live = live_common >= 512 && live_common >= prompt_anchor(pc.checkpoints);
    if (!shielded && !continues_live) park_live_session(-1, live_common);
}

float* Engine::encode_images(const PreprocessedImage* images, size_t n_images, size_t* out_total_tokens) {
    if (out_total_tokens) *out_total_tokens = 0;
    if (!model || !model->mw.vision.loaded || !images || n_images == 0) return nullptr;

    size_t total_tokens = 0;
    size_t max_patch_elems = 0;
    for (size_t i = 0; i < n_images; ++i) {
        total_tokens += static_cast<size_t>(images[i].num_tokens);
        const size_t pe = static_cast<size_t>(images[i].num_patches) * VIS_PATCH_DIM;
        if (pe > max_patch_elems) max_patch_elems = pe;
    }
    if (total_tokens == 0 || max_patch_elems == 0) return nullptr;

    // Out of device memory fails this request, not the server.
    float* d_embeds = nullptr;
    __nv_bfloat16* d_patches = nullptr;
    auto fail = [&](cudaError_t err) -> float* {
        fprintf(stderr, "[vision] could not encode %zu image(s) (%zu tokens): %s\n", n_images, total_tokens, cudaGetErrorString(err));
        (void)cudaGetLastError();
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (d_patches) CUDA_CHECK(cudaFree(d_patches));
        if (d_embeds) CUDA_CHECK(cudaFree(d_embeds));
        return nullptr;
    };
    cudaError_t err = cudaMalloc(&d_embeds, total_tokens * HIDDEN * sizeof(float));
    if (err != cudaSuccess) { d_embeds = nullptr; return fail(err); }
    err = cudaMalloc(&d_patches, max_patch_elems * sizeof(__nv_bfloat16));
    if (err != cudaSuccess) { d_patches = nullptr; return fail(err); }

    size_t tok_off = 0;
    for (size_t i = 0; i < n_images; ++i) {
        const PreprocessedImage& img = images[i];
        const size_t pbytes = static_cast<size_t>(img.num_patches) * VIS_PATCH_DIM * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMemcpyAsync(d_patches, img.patches, pbytes, cudaMemcpyHostToDevice, stream));
        err = launch_vision_encode(model->mw.vision, d_patches, img.grid_rows, img.grid_cols, d_embeds + tok_off * HIDDEN, stream);
        if (err != cudaSuccess) return fail(err);
        tok_off += static_cast<size_t>(img.num_tokens);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(d_patches));

    if (out_total_tokens) *out_total_tokens = total_tokens;
    return d_embeds;
}

void Engine::scatter_chunk_vision(const int32_t* host_tokens, int batch_size, float* target_hidden) {
    if (!active_vision.d_embeds || active_vision.count == 0 || !host_tokens || batch_size <= 0) return;
    int32_t h_dst[PREFILL_BATCH_MAX];
    int32_t h_src[PREFILL_BATCH_MAX];
    int n_slots = 0;
    for (int b = 0; b < batch_size; ++b) {
        // A continuation prompt can contain an image token the model itself generated: only the
        // first `count` placeholders belong to images.
        if (host_tokens[b] == IMAGE_TOKEN_ID && active_vision_cursor < active_vision.count) {
            h_dst[n_slots] = b;
            h_src[n_slots] = static_cast<int32_t>(active_vision_cursor++);
            ++n_slots;
        }
    }
    if (n_slots == 0) return;
    if (!d_vis_dst) {
        CUDA_CHECK(cudaMalloc(&d_vis_dst, PREFILL_BATCH_MAX * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_vis_src, PREFILL_BATCH_MAX * sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_vis_dst, h_dst, static_cast<size_t>(n_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vis_src, h_src, static_cast<size_t>(n_slots) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    launch_scatter_vision_embeds(target_hidden, active_vision.d_embeds, d_vis_dst, d_vis_src, n_slots, stream);
}

GenerateStats Engine::generate(
    const int32_t* prompt, size_t prompt_len,
    uint32_t max_new_tokens, uint32_t num_drafts,
    int32_t* out_tokens, size_t out_cap,
    TokenCallbackFn on_token, void* cb_ctx,
    VisionInput vision,
    float* out_first_logits) {
    return generate_with_hint(prompt, prompt_len, 0, max_new_tokens, num_drafts, out_tokens, out_cap, on_token, cb_ctx, vision, out_first_logits);
}

GenerateStats Engine::generate_with_hint(
    const int32_t* prompt, size_t prompt_len_in,
    uint32_t system_prefix_hint,
    uint32_t max_new_tokens_in, uint32_t num_drafts_in,
    int32_t* out_tokens, size_t out_cap,
    TokenCallbackFn on_token, void* cb_ctx,
    VisionInput vision,
    float* out_first_logits) {
    select_graph_variant(slot_uses_lora(0));
    SQUID_ASSERT(model != nullptr);
    GenerateStats stats{};
    stats.prompt_tokens = static_cast<uint32_t>(prompt_len_in);
    if (prompt_len_in == 0 || max_new_tokens_in == 0 || prompt_len_in >= context_tokens_max) return stats;

    uint32_t max_new_tokens = max_new_tokens_in;
    const uint32_t room = context_tokens_max - static_cast<uint32_t>(prompt_len_in);
    if (max_new_tokens > room) max_new_tokens = room;
    if (out_cap > 0 && max_new_tokens > out_cap) max_new_tokens = static_cast<uint32_t>(out_cap);

    const ModelWeights& mw = model->mw;
    const bool constrained = (constraint.choose != nullptr && constraint.host_logits != nullptr);
    const uint32_t num_drafts = constrained ? 0u : std::min(num_drafts_in, static_cast<uint32_t>(MTP_MAX_DRAFTS));
    const bool use_mtp = (num_drafts > 0 && mw.dspark.loaded);
    const uint32_t prompt_len = static_cast<uint32_t>(prompt_len_in);

    // Constrained decoding or first-token logits export needs the logits row: a negative inv_temp
    // keeps exact greedy argmax on the GPU while still writing post-softcap logits.
    const float inv_temp = (sample_params.temperature >= 1e-4f)
                               ? (1.0f / sample_params.temperature)
                               : ((out_first_logits != nullptr || constrained) ? -1.0f : 0.0f);
    auto apply_constraint = [&](int32_t proposed, const float* d_row) -> int32_t {
        int32_t r = constraint.choose(constraint.ctx, proposed, nullptr);
        if (r == kConstraintNeedLogits) {
            CUDA_CHECK(cudaMemcpyAsync(constraint.host_logits, d_row, static_cast<size_t>(VOCAB_UNPADDED) * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            r = constraint.choose(constraint.ctx, proposed, constraint.host_logits);
        }
        return (r >= 0 && r < VOCAB_UNPADDED) ? r : proposed;
    };
    const SampleConfig cfg_h{
        inv_temp,
        sample_params.top_p,
        sample_params.top_k,
        (out_first_logits != nullptr || constrained) ? 1u : 0u,
        sample_params.seed,
    };
    CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg, &cfg_h, sizeof(SampleConfig), cudaMemcpyHostToDevice, stream));

    const uint64_t prefill_start_ns = clock_monotonic_ns();
    ensure_identity_page_table_slot0();
    uint32_t start_pos = 0;
    uint32_t shield_tokens = 0;
    const bool has_vision_input = (vision.d_embeds != nullptr && vision.count > 0);
    const bool use_prefix_cache = (prefix_cache.enabled && !has_vision_input);
    if (prefix_cache.enabled) select_session_for_prompt(prompt, prompt_len, max_new_tokens, use_mtp, use_prefix_cache);

    if (use_prefix_cache) {
        // KV computed under another adapter (or the base model) never serves this request.
        // A session built without MTP cannot serve an MTP request, and an unpaged wrapped
        // DSpark ring can only resume at session_len. Gate `common` before the shield check
        // so it matches select_session_for_prompt() and never wipes an unparked live session.
        const uint32_t max_match = (prefix_cache.session_adapter_uid != active_adapter_uid(0) ||
                                    (use_mtp && !prefix_cache.session_use_mtp)) ? 0u
            : std::min(prefix_cache.session_len, prompt_len > 1 ? prompt_len - 1 : 0u);
        uint32_t common = 0;
        while (common < max_match && prefix_cache.session_tokens[common] == prompt[common]) ++common;
        const bool only_end = use_mtp && ds_f_ring != nullptr &&
            static_cast<uint32_t>(ds_kv_cap[1]) < context_tokens_max &&
            prefix_cache.session_len > static_cast<uint32_t>(ds_kv_cap[1]);
        if (only_end && common < prefix_cache.session_len) common = 0;

        const uint32_t side_need = prompt_len + max_new_tokens + 16;
        if (prefix_cache.session_len >= 1024 && common < 512 && side_need <= SIDE_SHIELD_MAX_TOKENS) {
            shield_tokens = std::min(prefix_cache.session_len, side_need);
            copy_global_kv_shield(shield_tokens, true);
            reset();
        } else if (common > 0) {
            // A session built with MTP also serves a request without it (the draft state just
            // goes stale); the reverse would leave the draft model without its history.
            // An unpaged DSpark ring that wrapped only holds the state at the very end.
            const uint32_t reusable_limit = common;
            bool matched_live = false;
            if (prefix_cache.gpu_live_at_pos > 0 &&
                static_cast<uint32_t>(prefix_cache.gpu_live_at_pos) <= reusable_limit &&
                (!only_end || static_cast<uint32_t>(prefix_cache.gpu_live_at_pos) == prefix_cache.session_len)) {
                start_pos = static_cast<uint32_t>(prefix_cache.gpu_live_at_pos);
                matched_live = true;
            }
            size_t best_slot = SIZE_MAX;
            for (size_t sidx = 0; sidx < PREFIX_CHECKPOINT_COUNT; ++sidx) {
                const auto& ckpt = prefix_cache.checkpoints[sidx];
                if (only_end && ckpt.pos != prefix_cache.session_len) continue;
                if (ckpt.valid && ckpt.pos <= reusable_limit && ckpt.pos > start_pos) {
                    start_pos = ckpt.pos;
                    best_slot = sidx;
                    matched_live = false;
                }
            }
            const uint32_t replay_w = (swa_replay_tokens >= static_cast<uint32_t>(SWA_WINDOW))
                ? ((std::min(swa_replay_tokens, context_tokens_max) + 7u) & ~7u) : 0u;
            if (replay_w > 0 && !only_end && reusable_limit >= replay_w && reusable_limit - replay_w > start_pos) {
                // SWA bounded replay: preserve exact cached global KV [0, reusable_limit) while
                // replaying the trailing replay_w tokens to rebuild local SWA KV and sconv rings.
                const uint32_t replay_start = reusable_limit - replay_w;
                reset_local_rings();
                for (uint32_t cur = replay_start; cur < reusable_limit; ) {
                    const uint32_t chunk = std::min<uint32_t>(PREFILL_BATCH_MAX, reusable_limit - cur);
                    prefill_chunk_batched_slot(0, prompt + cur, cur, chunk, use_mtp,
                                               /*preserve_global_kv=*/true,
                                               /*local_min_k_pos=*/static_cast<int>(replay_start));
                    cur += chunk;
                }
                start_pos = reusable_limit;
                current_position = static_cast<int32_t>(start_pos);
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                stats.cached_tokens = replay_start;
            } else if (start_pos > 0) {
                if (!matched_live) restore_local_state_checkpoint(best_slot);
                current_position = static_cast<int32_t>(start_pos);
                CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                stats.cached_tokens = start_pos;
            } else {
                reset();
                for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) prefix_cache.checkpoints[s].valid = false;
            }
        } else {
            reset();
            for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) prefix_cache.checkpoints[s].valid = false;
        }
    } else {
        reset();
        if (prefix_cache.enabled) {
            prefix_cache.gpu_live_at_pos = -1;
            prefix_cache.session_len = 0;
            for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) prefix_cache.checkpoints[s].valid = false;
        }
    }

    struct ShieldGuard {
        Engine* eng;
        uint32_t tokens;
        ~ShieldGuard() {
            if (tokens > 0) {
                eng->copy_global_kv_shield(tokens, false);
                eng->rebuild_qbox_pages(eng->prefix_cache.session_len);
                eng->prefix_cache.gpu_live_at_pos = -1;
            }
        }
    } shield_guard{this, shield_tokens};

    if (use_prefix_cache && shield_tokens == 0) {
        for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
            if (prefix_cache.checkpoints[s].valid && prefix_cache.checkpoints[s].pos > start_pos) {
                prefix_cache.checkpoints[s].valid = false;
            }
        }
    }

    const uint32_t rem_tokens = prompt_len - start_pos;
    if (use_graphs && !has_vision_input && rem_tokens > static_cast<uint32_t>(MTP_BLOCK_SIZE)) {
        ensure_prefill_b8_graph(use_mtp);
    }

    uint32_t target_sys = 0;
    uint32_t target_2k = 0;
    if (use_prefix_cache && shield_tokens == 0) {
        if (system_prefix_hint >= 128 && system_prefix_hint > start_pos && system_prefix_hint < prompt_len) {
            target_sys = system_prefix_hint;
        }
        const uint32_t p2k = ((prompt_len - 1) / 2048) * 2048;
        if (p2k >= 2048 && p2k > start_pos && p2k < prompt_len && p2k != target_sys) {
            target_2k = p2k;
        }
    }

    active_vision = vision;
    active_vision_cursor = 0;

    struct Target { uint32_t pos; size_t slot; };
    Target targets[2] = {
        (target_sys > 0 && (target_2k == 0 || target_sys < target_2k)) ? Target{target_sys, 0} : Target{target_2k, 1},
        (target_sys > 0 && target_2k > 0) ? (target_sys < target_2k ? Target{target_2k, 1} : Target{target_sys, 0}) : Target{0, 0},
    };
    uint32_t i = start_pos;
    for (int ti = 0; ti < 2; ++ti) {
        if (targets[ti].pos > i && targets[ti].pos < prompt_len) {
            i = prefill_range(prompt, i, targets[ti].pos, use_mtp, false);
            save_local_state_checkpoint(targets[ti].slot, i);
        }
    }

    const uint32_t last_batch = prefill_final_range(prompt, i, prompt_len, use_mtp);
    if (has_vision_input) {
        SQUID_ASSERT(active_vision_cursor == active_vision.count);
    }
    active_vision = {};
    active_vision_cursor = 0;

    if (out_first_logits != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            out_first_logits,
            lm_logits + static_cast<size_t>(last_batch - 1) * VOCAB_UNPADDED,
            static_cast<size_t>(VOCAB_UNPADDED) * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    int32_t first_tok = h_batch_d2h->next_tokens[last_batch - 1];

    if (use_prefix_cache && shield_tokens == 0) {
        std::memcpy(prefix_cache.session_tokens + start_pos, prompt + start_pos, (prompt_len - start_pos) * sizeof(int32_t));
        prefix_cache.session_len = prompt_len;
        prefix_cache.session_use_mtp = use_mtp;
        active_adapter_info(0, &prefix_cache.session_adapter_uid,
                            &prefix_cache.session_adapter_name,
                            prefix_cache.session_adapter_fingerprint);
        prefix_cache.gpu_live_at_pos = static_cast<int32_t>(prompt_len);
        for (size_t s = 0; s < PREFIX_CHECKPOINT_COUNT; ++s) {
            if (prefix_cache.checkpoints[s].valid && prefix_cache.checkpoints[s].pos > prompt_len) {
                prefix_cache.checkpoints[s].valid = false;
            }
        }
    }
    stats.prefill_ms = static_cast<double>(clock_monotonic_ns() - prefill_start_ns) / 1e6;

    if (constrained) first_tok = apply_constraint(first_tok, lm_logits + static_cast<size_t>(last_batch - 1) * VOCAB_UNPADDED);
    if (out_cap > 0) out_tokens[0] = first_tok;
    stats.generated_tokens = 1;
    stats.last_token_id = first_tok;
    const bool keep_going = !on_token || on_token(cb_ctx, first_tok);
    // Saved after the first token is delivered (it is a ~230 MiB copy), before any decode step.
    if (use_prefix_cache && shield_tokens == 0 && prompt_len >= 128) save_local_state_checkpoint(2, prompt_len);
    if (!keep_going) return stats;
    if (first_tok == EOS_TOKEN || stats.generated_tokens >= max_new_tokens) return stats;

    const bool use_adaptive = use_mtp && use_graphs && num_drafts == static_cast<uint32_t>(MTP_MAX_DRAFTS) && spec_threshold > 0.0f;
    h_decode_result->tokens[0] = first_tok;
    if (!use_mtp) {
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, &h_decode_result->tokens[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ensure_b1_graph();
    } else if (use_adaptive) {
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &h_decode_result->tokens[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ensure_adaptive_graphs();
    } else {
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &h_decode_result->tokens[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ensure_spec_graph(num_drafts);
    }

    // --- DECODE ---
    int32_t prev_fed_tok = first_tok;
    bool decode_stop_now = false;
    const uint64_t decode_start_ns = clock_monotonic_ns();

    if (!use_mtp) {
        while (stats.generated_tokens < max_new_tokens && static_cast<uint32_t>(current_position) < context_tokens_max) {
            if (use_graphs) {
                CUDA_CHECK(cudaGraphLaunch(b1_graph_exec, stream));
            } else {
                record_target_forward(1, false, true, false);
                launch_inc_pos_and_copy_tok(d_pos, &d_tokens[0], &d_next_tokens[0], &d_decode_result->tokens[0], stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (use_prefix_cache && shield_tokens == 0 && prefix_cache.session_len < context_tokens_max) {
                prefix_cache.session_tokens[prefix_cache.session_len++] = prev_fed_tok;
            }
            int32_t tok = h_decode_result->tokens[0];
            if (constrained) {
                const int32_t chosen = apply_constraint(tok, lm_logits);
                if (chosen != tok) {
                    tok = chosen;
                    h_decode_result->tokens[0] = tok;
                    CUDA_CHECK(cudaMemcpyAsync(d_tokens, &h_decode_result->tokens[0], sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                }
            }
            prev_fed_tok = tok;
            if (out_cap > 0) out_tokens[stats.generated_tokens] = tok;
            stats.generated_tokens += 1;
            stats.last_token_id = tok;
            current_position += 1;
            if (on_token && !on_token(cb_ctx, tok)) { decode_stop_now = true; break; }
            if (tok == EOS_TOKEN) { decode_stop_now = true; break; }
        }
    } else if (use_adaptive) {
        if (use_prompt_lookup) {
            prompt_lookup.reset();
            const size_t seed_start = (prompt_len > PromptLookupIndex::kHistCap) ? (prompt_len - PromptLookupIndex::kHistCap) : 0;
            for (size_t pi = seed_start; pi < prompt_len; ++pi) prompt_lookup.push(prompt[pi]);
            prompt_lookup.push(first_tok);
        }

        bool draft_in_flight = false;
        while (stats.generated_tokens < max_new_tokens &&
               static_cast<uint32_t>(current_position) + MTP_BLOCK_SIZE <= context_tokens_max) {
            bool lookup_hit = false;
            if (use_prompt_lookup && prompt_lookup.match(h_lookup_draft->tokens)) {
                lookup_hit = true;
                CUDA_CHECK(cudaMemcpyAsync(d_lookup_draft, h_lookup_draft, sizeof(LookupDraft), cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaGraphLaunch(verify_b8_graph_exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                draft_in_flight = false;
                stats.lookup_steps += 1;
            }
            if (!lookup_hit) {
                if (!draft_in_flight) {
                    CUDA_CHECK(cudaGraphLaunch(draft_graph_exec, stream));
                }
                CUDA_CHECK(adaptive_graph_launch(adaptive_graph, stream));
                CUDA_CHECK(cudaEventRecord(done_event, stream));
                draft_in_flight = (max_new_tokens - stats.generated_tokens > 1) &&
                                  (static_cast<uint32_t>(current_position) + MTP_BLOCK_SIZE < context_tokens_max);
                if (draft_in_flight) {
                    CUDA_CHECK(cudaGraphLaunch(draft_graph_exec, stream));
                }
                CUDA_CHECK(cudaEventSynchronize(done_event));
            }

            const int32_t n_acc_i32 = h_decode_result->accepted_count;
            const int32_t chosen_w = lookup_hit ? MTP_BLOCK_SIZE : h_decode_result->verify_width;
            if (n_acc_i32 < 1 || n_acc_i32 > chosen_w) {
                fprintf(stderr, "[spec] bad verify result: accepted=%d width=%d lookup=%d pos=%d gen=%u lora=%d\n",
                        n_acc_i32, chosen_w, lookup_hit ? 1 : 0, current_position, stats.generated_tokens, graph_lora ? 1 : 0);
            }
            SQUID_ASSERT(chosen_w == 1 || chosen_w == 2 || chosen_w == 3 || chosen_w == 4 || chosen_w == 5 || chosen_w == 8);
            SQUID_ASSERT(n_acc_i32 >= 1 && n_acc_i32 <= chosen_w);
            const uint32_t n_acc = static_cast<uint32_t>(n_acc_i32);

            if (use_prefix_cache && shield_tokens == 0) {
                for (uint32_t ci = 0; ci < n_acc && prefix_cache.session_len < context_tokens_max; ++ci) {
                    const int32_t fed = (ci == 0) ? prev_fed_tok : h_decode_result->tokens[ci - 1];
                    prefix_cache.session_tokens[prefix_cache.session_len++] = fed;
                }
            }
            prev_fed_tok = h_decode_result->tokens[n_acc - 1];

            stats.spec_steps += 1;
            stats.total_drafts += static_cast<uint32_t>(chosen_w - 1);
            stats.total_accepted += (n_acc - 1);
            current_position += n_acc_i32;

            for (uint32_t idx = 0; idx < n_acc && stats.generated_tokens < max_new_tokens; ++idx) {
                const int32_t tok = h_decode_result->tokens[idx];
                if (use_prompt_lookup) prompt_lookup.push(tok);
                if (out_cap > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                if (on_token && !on_token(cb_ctx, tok)) { decode_stop_now = true; break; }
                if (tok == EOS_TOKEN) { decode_stop_now = true; break; }
            }
            if (decode_stop_now) break;
        }
        if (draft_in_flight) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    } else {
        const int32_t batch = static_cast<int32_t>(num_drafts + 1);
        while (stats.generated_tokens < max_new_tokens &&
               static_cast<uint32_t>(current_position) + static_cast<uint32_t>(batch) <= context_tokens_max) {
            if (use_graphs) {
                CUDA_CHECK(cudaGraphLaunch(spec_graph_exec[num_drafts], stream));
            } else {
                const __half* ds_ks_const[MTP_LAYERS] = {ds_k_scale[0], ds_k_scale[1], ds_k_scale[2]};
                const __half* ds_vs_const[MTP_LAYERS] = {ds_v_scale[0], ds_v_scale[1], ds_v_scale[2]};
                const int32_t* ds_pt0 = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? d_page_table : nullptr;
                launch_dspark_draft(
                    mw, d_anchor, d_pos, static_cast<int>(num_drafts),
                    ds_k_cache, ds_v_cache, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
                    split_buf, ds_f_ring, ds_ws, d_drafts, nullptr, 0.0f,
                    d_sample_cfg, d_draft_probs, d_draft_q_sel, d_draft_is_delta, stream, ds_pt0);
                launch_assemble_verify_tokens(d_anchor, d_drafts, d_tokens, static_cast<int32_t>(num_drafts), stream);
                record_target_forward(batch, true, true, true);
                launch_spec_verify(d_next_tokens, d_drafts, batch, d_decode_result->tokens, &d_decode_result->accepted_count, d_pos, d_anchor, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const int32_t n_acc_i32 = h_decode_result->accepted_count;
            SQUID_ASSERT(n_acc_i32 >= 1 && n_acc_i32 <= batch);
            const uint32_t n_acc = static_cast<uint32_t>(n_acc_i32);

            if (use_prefix_cache && shield_tokens == 0) {
                for (uint32_t ci = 0; ci < n_acc && prefix_cache.session_len < context_tokens_max; ++ci) {
                    const int32_t fed = (ci == 0) ? prev_fed_tok : h_decode_result->tokens[ci - 1];
                    prefix_cache.session_tokens[prefix_cache.session_len++] = fed;
                }
            }
            prev_fed_tok = h_decode_result->tokens[n_acc - 1];

            stats.spec_steps += 1;
            stats.total_drafts += num_drafts;
            stats.total_accepted += (n_acc - 1);
            current_position += n_acc_i32;

            for (uint32_t idx = 0; idx < n_acc && stats.generated_tokens < max_new_tokens; ++idx) {
                const int32_t tok = h_decode_result->tokens[idx];
                if (out_cap > 0) out_tokens[stats.generated_tokens] = tok;
                stats.generated_tokens += 1;
                stats.last_token_id = tok;
                if (on_token && !on_token(cb_ctx, tok)) { decode_stop_now = true; break; }
                if (tok == EOS_TOKEN) { decode_stop_now = true; break; }
            }
            if (decode_stop_now) break;
        }
    }

    if (use_mtp && !decode_stop_now && stats.generated_tokens < max_new_tokens &&
        static_cast<uint32_t>(current_position) < context_tokens_max) {
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, &prev_fed_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        while (stats.generated_tokens < max_new_tokens && static_cast<uint32_t>(current_position) < context_tokens_max) {
            record_target_forward(1, true, true, false);
            launch_inc_pos_and_copy_tok(d_pos, &d_tokens[0], &d_next_tokens[0], &d_decode_result->tokens[0], stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            if (use_prefix_cache && shield_tokens == 0 && prefix_cache.session_len < context_tokens_max) {
                prefix_cache.session_tokens[prefix_cache.session_len++] = prev_fed_tok;
            }
            const int32_t tok = h_decode_result->tokens[0];
            prev_fed_tok = tok;
            if (out_cap > 0) out_tokens[stats.generated_tokens] = tok;
            stats.generated_tokens += 1;
            stats.last_token_id = tok;
            current_position += 1;
            if (on_token && !on_token(cb_ctx, tok)) break;
            if (tok == EOS_TOKEN) break;
        }
    }

    stats.decode_ms = static_cast<double>(clock_monotonic_ns() - decode_start_ns) / 1e6;
    if (use_prefix_cache && shield_tokens == 0) {
        prefix_cache.gpu_live_at_pos = current_position;
        if (prefix_cache.session_len >= 128) save_local_state_checkpoint(3, prefix_cache.session_len);
    }
    return stats;
}

uint32_t Engine::prefill_range(const int32_t* prompt, uint32_t start_i, uint32_t end_i, bool use_mtp, bool compute_last_lm) {
    SQUID_ASSERT(end_i >= start_i);
    uint32_t i = start_i;
    while (end_i - i >= 32 && (!compute_last_lm || end_i - i > 32)) {
        const uint32_t avail = compute_last_lm ? (end_i - i - 1) : (end_i - i);
        const uint32_t chunk = std::min(PREFILL_BATCH_MAX, avail & ~7u);
        if (chunk < 32) break;
        prefill_chunk_batched(prompt, i, chunk, use_mtp);
        i += chunk;
    }
    if (use_graphs && active_vision.count == 0 && end_i - i >= static_cast<uint32_t>(MTP_BLOCK_SIZE)) {
        cudaGraphExec_t pgraph = prefill_b8_graph_exec[use_mtp ? 1 : 0];
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        while (i + MTP_BLOCK_SIZE <= end_i && (!compute_last_lm || i + MTP_BLOCK_SIZE < end_i)) {
            CUDA_CHECK(cudaMemcpyAsync(d_tokens, prompt + i, MTP_BLOCK_SIZE * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(pgraph, stream));
            current_position += MTP_BLOCK_SIZE;
            i += MTP_BLOCK_SIZE;
        }
    }
    while (i < end_i) {
        const uint32_t batch = std::min<uint32_t>(MTP_BLOCK_SIZE, end_i - i);
        const bool is_last = compute_last_lm && (i + batch == end_i);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, prompt + i, batch * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        record_target_forward(static_cast<int32_t>(batch), use_mtp, is_last, false, prompt + i);
        current_position += static_cast<int32_t>(batch);
        i += batch;
    }
    return i;
}

uint32_t Engine::prefill_final_range(const int32_t* prompt, uint32_t start_i, uint32_t prompt_len, bool use_mtp) {
    SQUID_ASSERT(start_i < prompt_len);
    uint32_t i = start_i;
    while (prompt_len - i > 32) {
        const uint32_t avail = prompt_len - i - 1;
        const uint32_t chunk = std::min(PREFILL_BATCH_MAX, avail & ~7u);
        if (chunk < 32) break;
        prefill_chunk_batched(prompt, i, chunk, use_mtp);
        i += chunk;
    }
    if (use_graphs && active_vision.count == 0 && prompt_len - i > static_cast<uint32_t>(MTP_BLOCK_SIZE)) {
        cudaGraphExec_t pgraph = prefill_b8_graph_exec[use_mtp ? 1 : 0];
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        while (i + MTP_BLOCK_SIZE < prompt_len) {
            CUDA_CHECK(cudaMemcpyAsync(d_tokens, prompt + i, MTP_BLOCK_SIZE * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaGraphLaunch(pgraph, stream));
            current_position += MTP_BLOCK_SIZE;
            i += MTP_BLOCK_SIZE;
        }
    }
    uint32_t last_batch = 1;
    while (i < prompt_len) {
        const uint32_t batch = std::min<uint32_t>(MTP_BLOCK_SIZE, prompt_len - i);
        const bool is_last = (i + batch == prompt_len);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, prompt + i, batch * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        record_target_forward(static_cast<int32_t>(batch), use_mtp, is_last, false, prompt + i);
        current_position += static_cast<int32_t>(batch);
        i += batch;
        last_batch = batch;
    }
    return last_batch;
}

void Engine::prefill_chunk_batched(const int32_t* prompt, uint32_t start_i, uint32_t chunk_len, bool commit_dspark) {
    prefill_chunk_batched_slot(0, prompt + start_i, static_cast<uint32_t>(current_position), chunk_len, commit_dspark);
    current_position += static_cast<int32_t>(chunk_len);
}

void Engine::prefill_chunk_batched_slot(int slot_id, const int32_t* prompt_chunk, uint32_t start_pos, uint32_t chunk_len, bool commit_dspark,
                                        bool preserve_global_kv, int local_min_k_pos) {
    SQUID_ASSERT(slot_id >= 0 && static_cast<uint32_t>(slot_id) < max_batch_slots);
    SQUID_ASSERT(chunk_len >= 8 && chunk_len <= PREFILL_BATCH_MAX && (chunk_len % 8) == 0);
    const LoadedModel& lm = *model;
    const ModelWeights& mw = lm.mw;
    const int b_i32 = static_cast<int>(chunk_len);
    const size_t b_usize = chunk_len;
    const size_t n_sub = chunk_len / 8;
    const int32_t* slot_pt = (kv_pool.total_pages > 0) ? (d_page_table + static_cast<size_t>(slot_id) * MAX_KV_PAGES) : nullptr;

    int32_t h_pos_vec[PREFILL_SUB_CHUNKS_MAX];
    for (size_t s = 0; s < n_sub; ++s) {
        h_pos_vec[s] = static_cast<int32_t>(start_pos + s * 8);
    }
    CUDA_CHECK(cudaMemcpyAsync(p_pos_vec, h_pos_vec, n_sub * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(p_tokens, prompt_chunk, b_usize * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const LoraRowMap lrm = lora_row_map(nullptr, nullptr, slot_id, lora_max > 0 && h_slot_adapter[slot_id] >= 0);
    launch_embed_norm(mw.embed, mw.embed_norm, p_tokens, p_hidden, b_i32, stream);
    scatter_chunk_vision(prompt_chunk, b_i32, p_hidden);

    int block_count = 0;
    bool has_prior = false;
    bool prev_mlp_pending = false;

    const bool prof_on = (std::getenv("SQUID_PROF_PREFILL") != nullptr && start_pos == 0);
    uint64_t t_pre = 0, t_dense = 0, t_attn = 0, t_post = 0, t_moe = 0, t_commit = 0, t_mark = 0;
    if (prof_on) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        t_mark = clock_monotonic_ns();
    }

    const size_t kv_ring_off = static_cast<size_t>(slot_id) * SCONV_RING_SLOTS * KV_DIM;
    const size_t h_ring_off = static_cast<size_t>(slot_id) * SCONV_RING_SLOTS * HIDDEN;

    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const VisitInfo& v = schedule[vi];
        const int l = v.physical_layer;
        const LayerWeights& lw = mw.layers[l];

        bool capture_prelude = false;
        if (v.is_loop && l == LOOP_START) {
            if (v.pass == 0) {
                capture_prelude = true;
            } else {
                launch_extract_block(p_blocks, 4, 2, p_saved, b_i32, stream);
                launch_rmsnorm(p_hidden, nullptr, p_prior_last, b_i32, HIDDEN, HIDDEN, RMS_EPS, stream);
                CUDA_CHECK(cudaMemcpyAsync(p_hidden, p_prelude, b_usize * HIDDEN * 4, cudaMemcpyDeviceToDevice, stream));
                block_count = 1;
                has_prior = true;
            }
        }
        const bool use_prior = v.is_loop && has_prior;
        const int tap_slot = !commit_dspark ? -1
                           : (vi == MTP_TARGET_VISITS[0]) ? 0
                           : (vi == MTP_TARGET_VISITS[1]) ? 1
                           : (vi == MTP_TARGET_VISITS[2]) ? 2 : -1;
        const bool distinct_inputs = v.is_global || use_prior;
        const bool is_block_start = (l % BLOCK_LAYERS == 0);

        if (prev_mlp_pending) {
            const LayerWeights& prev_lw = mw.layers[schedule[vi - 1].physical_layer];
            const AblationSlice abl = ablation_slice(lm, true, vi - 1);
            launch_prefill_sconv_post_res(
                p_moe_slot_out, 0, prev_lw.mlp_sconv_w, mlp_ring[vi - 1] + h_ring_off,
                p_residual, p_hidden, capture_prelude ? p_prelude : nullptr,
                nullptr, nullptr, 0, 0, b_i32, &p_pos_vec[0], abl.r, abl.d, abl.p, stream);
            if (tap_slot >= 0) {
                launch_prefill_copy_taps(p_hidden, p_taps, tap_slot, b_i32, stream);
            }
        }
        prev_mlp_pending = false;

        const __nv_bfloat16 *n0 = nullptr, *n1 = nullptr, *n2 = nullptr;
        float *o0 = nullptr, *o1 = nullptr, *o2 = nullptr;
        __half *oh0 = nullptr, *oh1 = nullptr, *oh2 = nullptr;
        int n_out = 1;

        if (!distinct_inputs) {
            n0 = lw.attn_norm;
            oh0 = p_attn_in_h[0];
            n_out = 1;
        } else if (v.is_global && !use_prior) {
            n0 = lw.q_in_norm; n1 = lw.k_in_norm; n2 = lw.v_in_norm;
            oh0 = p_attn_in_h[0]; oh1 = p_attn_in_h[1]; oh2 = p_attn_in_h[2];
            n_out = 3;
        } else if (v.is_global) {
            o0 = p_attn_in[0]; o1 = p_attn_in[1]; o2 = p_attn_in[2];
            n_out = 3;
        } else {
            o0 = p_mlp_in;
            n_out = 1;
        }

        launch_fused_depth_norm(
            p_hidden, is_block_start ? p_partial : nullptr, p_blocks, block_count,
            l > 0 ? mw.attn_queries[l - 1] : nullptr,
            n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, b_i32, stream);

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            const float* cp_q[3] = {
                mw.cross_pass_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc + 1) * HIDDEN,
            };
            const __nv_bfloat16* pnorms[3] = {
                v.is_global ? lw.q_in_norm : lw.attn_norm,
                v.is_global ? lw.k_in_norm : lw.attn_norm,
                v.is_global ? lw.v_in_norm : lw.attn_norm,
            };
            for (int cs = 0; cs < 3; ++cs) {
                const float* x_in = v.is_global ? p_attn_in[cs] : p_mlp_in;
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, cs, 1);
                launch_prefill_controller_one(
                    x_in, p_saved, p_prior_last, cp_q[cs], lw.ctrl[cs], pnorms[cs],
                    nullptr, p_attn_in_h[cs], p_ctrl_msg, p_ctrl_cat_h, p_ctrl_d, p_ctrl_d_h,
                    p_ctrl_f, p_ctrl_g, p_ctrl_w_f16, b_i32, stream, lrm.active ? &ch : nullptr);
            }
        }
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_pre += now - t_mark; t_mark = now;
        }

        const __half* in_qh = p_attn_in_h[0];
        const __half* in_kh = distinct_inputs ? p_attn_in_h[1] : p_attn_in_h[0];
        const __half* in_vh = distinct_inputs ? p_attn_in_h[2] : p_attn_in_h[0];
        launch_prefill_gemm_h(lw.w_qrgs, in_qh, p_qrgs, p_w_f16, b_i32, stream);
        if (preserve_global_kv && v.is_global) {
            // Only the trailing min(B, SCONV_RING_SLOTS) K/V rows are committed to k_ring/v_ring.
            const int kv_tail = std::min<int>(b_i32, SCONV_RING_SLOTS);
            const size_t kv_off = static_cast<size_t>(b_i32 - kv_tail);
            launch_prefill_gemm_h(lw.w_k, in_kh + kv_off * HIDDEN, p_k_proj + kv_off * KV_DIM, p_w_f16, kv_tail, stream);
            launch_prefill_gemm_h(lw.w_v, in_vh + kv_off * HIDDEN, p_v_proj + kv_off * KV_DIM, p_w_f16, kv_tail, stream);
            lora_attn_in(lrm, l, true, in_qh, nullptr, nullptr, true, p_qrgs, nullptr, nullptr, nullptr, b_i32);
            lora_attn_in(lrm, l, true, nullptr, in_kh + kv_off * HIDDEN, in_vh + kv_off * HIDDEN, true,
                         nullptr, p_k_proj + kv_off * KV_DIM, p_v_proj + kv_off * KV_DIM, nullptr, kv_tail);
        } else {
            launch_prefill_gemm_h(lw.w_k, in_kh, p_k_proj, p_w_f16, b_i32, stream);
            launch_prefill_gemm_h(lw.w_v, in_vh, p_v_proj, p_w_f16, b_i32, stream);
            lora_attn_in(lrm, l, v.is_global, in_qh, in_kh, in_vh, true, p_qrgs, p_k_proj, p_v_proj, nullptr, b_i32);
        }
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_dense += now - t_mark; t_mark = now;
        }

        if (v.is_global) {
            launch_prefill_global_sconv_prep_store(
                p_qrgs, p_k_proj, p_v_proj, in_kh, in_vh,
                lw.k_sconv_w, lw.v_sconv_w, lw.k_sconv_proj, lw.v_sconv_proj,
                k_ring[vi] + kv_ring_off, v_ring[vi] + kv_ring_off, lw.q_clip_scale, lw.rel_clip_scale,
                k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                kv_format, kv_cap[vi], p_ctrl_d, p_w_f16, b_i32, &p_pos_vec[0], stream, slot_pt,
                &lrm, &lora_layers[l].attn[3], &lora_layers[l].attn[4], qbox_pages[vi], preserve_global_kv);
            launch_prefill_flash_attn_tc(
                p_qrgs, lw.rel_logits_proj, k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                kv_format, p_attn_gated_h, kv_cap[vi], 0, b_i32, &p_pos_vec[0], stream, slot_pt);
        } else {
            __nv_bfloat16* kc_loc = static_cast<__nv_bfloat16*>(k_cache[vi]) + static_cast<size_t>(slot_id) * kv_cap[vi] * KV_DIM;
            __nv_bfloat16* vc_loc = static_cast<__nv_bfloat16*>(v_cache[vi]) + static_cast<size_t>(slot_id) * kv_cap[vi] * KV_DIM;
            for (uint32_t off_u32 = 0; off_u32 < chunk_len; ) {
                const uint32_t sub_b = std::min(PREFILL_LOCAL_ATTN_SUB, chunk_len - off_u32);
                const size_t off = off_u32;
                const int32_t* d_pos_sub = &p_pos_vec[off / 8];
                float* qrgs_sub = p_qrgs + off * QRGS_OUT_DIM;
                float* k_sub = p_k_proj + off * KV_DIM;
                float* v_sub = p_v_proj + off * KV_DIM;

                launch_prefill_local_sconv_prep_store(
                    qrgs_sub, k_sub, v_sub, lw.k_sconv_w, lw.v_sconv_w,
                    k_ring[vi] + kv_ring_off, v_ring[vi] + kv_ring_off, lw.q_clip_scale, lw.rel_clip_scale,
                    kc_loc, vc_loc, kv_cap[vi], static_cast<int>(sub_b), d_pos_sub, stream);
                launch_prefill_flash_attn_tc(
                    qrgs_sub, lw.rel_logits_proj, kc_loc, vc_loc, nullptr, nullptr,
                    KVFormat::BF16, p_attn_gated_h + off * Q_DIM,
                    kv_cap[vi], SWA_WINDOW, static_cast<int>(sub_b), d_pos_sub, stream, nullptr, local_min_k_pos);
                off_u32 += sub_b;
            }
        }
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_attn += now - t_mark; t_mark = now;
        }

        launch_prefill_gemm_h(lw.w_o, p_attn_gated_h, p_o_proj, p_w_f16, b_i32, stream);
        lora_o(lrm, l, p_attn_gated_h, true, p_o_proj, b_i32);
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_dense += now - t_mark; t_mark = now;
        }

        const bool is_boundary = (l % BLOCK_LAYERS == 0);
        const AblationSlice attn_abl = ablation_slice(lm, false, vi);
        launch_prefill_sconv_post_res(
            p_o_proj, 0, lw.attn_sconv_w, attn_ring[vi] + h_ring_off, p_hidden, p_residual, nullptr,
            p_blocks, p_partial, block_count, is_boundary ? 1 : 0, b_i32, &p_pos_vec[0],
            attn_abl.r, attn_abl.d, attn_abl.p, stream);
        if (is_boundary) block_count += 1;

        launch_fused_depth_norm(
            p_residual, nullptr, p_blocks, block_count, mw.mlp_queries[l],
            use_prior ? nullptr : lw.mlp_norm, nullptr, nullptr,
            use_prior ? p_mlp_in : nullptr, nullptr, nullptr,
            use_prior ? nullptr : p_mlp_normed_h, nullptr, nullptr,
            1, b_i32, stream);

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            const LoraCtrlHook ch3 = lora_ctrl_hook(&lrm, l, 3, 1);
            launch_prefill_controller_one(
                p_mlp_in, p_saved, p_prior_last, mw.cross_pass_queries + (2 * loc + 1) * HIDDEN,
                lw.ctrl[3], lw.mlp_norm, nullptr, p_mlp_normed_h,
                p_ctrl_msg, p_ctrl_cat_h, p_ctrl_d, p_ctrl_d_h, p_ctrl_f, p_ctrl_g, p_ctrl_w_f16,
                b_i32, stream, lrm.active ? &ch3 : nullptr);
        }
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_post += now - t_mark; t_mark = now;
        }

        LinearWeight router_lw{};
        if (mw.mode == QuantMode::NVFP4) {
            router_lw = lw.router_nvfp4;
        } else {
            router_lw.kind = WeightKind::BF16;
            router_lw.rows = NUM_EXPERTS;
            router_lw.cols = HIDDEN;
            router_lw.data = lw.router_w;
        }
        launch_prefill_gemm_h(router_lw, p_mlp_normed_h, p_router_logits, p_w_f16, b_i32, stream);
        launch_prefill_route_and_sort(
            p_router_logits, lw.router_bias, p_route_ids, p_route_w,
            p_exp_offsets, p_sorted_tok, p_sorted_slot, p_sorted_w, b_i32, stream);
        launch_prefill_moe_gate_up_h(lw.w13, p_mlp_normed_h, p_exp_offsets, p_sorted_tok, p_sorted_slot, p_moe_act_h, b_i32, stream);
        launch_prefill_moe_down_h(lw.w2, p_moe_act_h, p_exp_offsets, p_sorted_tok, p_sorted_slot, p_sorted_w, p_moe_slot_out, b_i32, stream);
        if (prof_on) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint64_t now = clock_monotonic_ns();
            t_moe += now - t_mark; t_mark = now;
        }

        if (vi == 17 || vi == 29) {
            const AblationSlice mlp_abl = ablation_slice(lm, true, vi);
            launch_prefill_sconv_post_res(
                p_moe_slot_out, 0, lw.mlp_sconv_w, mlp_ring[vi] + h_ring_off, p_residual, p_hidden, nullptr,
                nullptr, nullptr, 0, 0, b_i32, &p_pos_vec[0], mlp_abl.r, mlp_abl.d, mlp_abl.p, stream);
            prev_mlp_pending = false;
        } else {
            prev_mlp_pending = true;
        }
    }

    const LayerWeights& last_lw = mw.layers[schedule[NUM_VISITS - 1].physical_layer];
    const AblationSlice last_mlp_abl = ablation_slice(lm, true, NUM_VISITS - 1);
    launch_prefill_sconv_post_res(
        p_moe_slot_out, 0, last_lw.mlp_sconv_w, mlp_ring[NUM_VISITS - 1] + h_ring_off, p_residual, p_hidden, nullptr,
        nullptr, nullptr, 0, 0, b_i32, &p_pos_vec[0], last_mlp_abl.r, last_mlp_abl.d, last_mlp_abl.p, stream);
    launch_fused_depth_norm(
        p_hidden, nullptr, p_blocks, block_count, mw.output_query,
        mw.final_norm, nullptr, nullptr, p_mlp_normed, nullptr, nullptr,
        nullptr, nullptr, nullptr, 1, b_i32, stream);

    if (commit_dspark && mw.dspark.loaded && static_cast<uint32_t>(slot_id) < max_dspark_slots) {
        launch_prefill_copy_taps(p_mlp_normed, p_taps, 3, b_i32, stream);
        void* dsk[MTP_LAYERS];
        void* dsv[MTP_LAYERS];
        for (int ml = 0; ml < MTP_LAYERS; ++ml) {
            if (is_mtp_local_layer(ml)) {
                dsk[ml] = static_cast<__nv_bfloat16*>(ds_k_cache[ml]) + static_cast<size_t>(slot_id) * ds_kv_cap[ml] * KV_DIM;
                dsv[ml] = static_cast<__nv_bfloat16*>(ds_v_cache[ml]) + static_cast<size_t>(slot_id) * ds_kv_cap[ml] * KV_DIM;
            } else {
                dsk[ml] = ds_k_cache[ml];
                dsv[ml] = ds_v_cache[ml];
            }
        }
        const int32_t* ds_pt = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? slot_pt : nullptr;
        launch_prefill_dspark_commit(
            mw.dspark, p_taps, dsk, dsv, ds_k_scale, ds_v_scale, ds_kv_cap,
            kv_format, ds_f_ring + h_ring_off, p_attn_in_h[0], p_qrgs, p_w_f16, b_i32, &p_pos_vec[0], stream, ds_pt,
            -1, 0, preserve_global_kv);
    }

    if (prof_on) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        t_commit = clock_monotonic_ns() - t_mark;
        const double tot_ms = static_cast<double>(t_pre + t_dense + t_attn + t_post + t_moe + t_commit) / 1e6;
        printf("[prof-prefill B=%u] total=%.2fms (%.0f tok/s) | pre_sub=%.2fms dense_tc=%.2fms attn_sub=%.2fms post_sub=%.2fms moe=%.2fms commit=%.2fms\n",
               chunk_len, tot_ms, static_cast<double>(chunk_len) * 1000.0 / tot_ms,
               static_cast<double>(t_pre) / 1e6, static_cast<double>(t_dense) / 1e6,
               static_cast<double>(t_attn) / 1e6, static_cast<double>(t_post) / 1e6,
               static_cast<double>(t_moe) / 1e6, static_cast<double>(t_commit) / 1e6);
        std::fflush(stdout);
    }
}

double Engine::bench_step_at_pos(int32_t sim_pos_in, uint32_t num_drafts, uint32_t iterations) {
    select_graph_variant(slot_uses_lora(0));
    SQUID_ASSERT(iterations > 0 && iterations <= 256);
    const ModelWeights& mw = model->mw;
    const bool use_mtp = (num_drafts > 0 && mw.dspark.loaded);
    const int32_t max_allowed = static_cast<int32_t>(context_tokens_max) - static_cast<int32_t>(iterations * MTP_BLOCK_SIZE) - 32;
    int32_t sim_pos = std::min(sim_pos_in, std::max(0, max_allowed));

    release_live_prefix_cache(false);
    reset();

    auto zero_global_kv = [&](void* kc, void* vc, __half* ks, __half* vs, int cap_i) {
        const size_t cap = static_cast<size_t>(cap_i);
        const size_t data_bytes = (kv_format == KVFormat::BF16) ? (cap * KV_DIM * 2)
                                : (kv_format == KVFormat::FP8)  ? (cap * KV_DIM)
                                                                : (cap * (KV_DIM / 2));
        CUDA_CHECK(cudaMemsetAsync(kc, 0, data_bytes, stream));
        CUDA_CHECK(cudaMemsetAsync(vc, 0, data_bytes, stream));
        if (ks) {
            const size_t scale_bytes = (kv_format == KVFormat::FP8) ? (cap * NUM_KV_HEADS * 2)
                                                                    : (cap * KV_Q4_SCALES_PER_TOK * 2);
            CUDA_CHECK(cudaMemsetAsync(ks, 0, scale_bytes, stream));
            CUDA_CHECK(cudaMemsetAsync(vs, 0, scale_bytes, stream));
        }
    };

    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        if (schedule[vi].is_global) zero_global_kv(k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi], kv_cap[vi]);
    }
    if (use_mtp) zero_global_kv(ds_k_cache[1], ds_v_cache[1], ds_k_scale[1], ds_v_scale[1], ds_kv_cap[1]);

    const int32_t seed_tok = 150000;
    CUDA_CHECK(cudaMemcpyAsync(d_tokens, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_anchor, &seed_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos, &sim_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    if (!use_mtp) ensure_b1_graph();
    else ensure_spec_graph(num_drafts);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraphExec_t exec = use_mtp ? spec_graph_exec[num_drafts] : b1_graph_exec;
    for (int w = 0; w < 4; ++w) {
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &sim_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaMemcpyAsync(d_pos, &sim_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (uint32_t it = 0; it < iterations; ++it) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return static_cast<double>(elapsed_ms) / static_cast<double>(iterations);
}

bool Engine::eval_logits_streaming(
    const int32_t* tokens, size_t count,
    float* chunk_buf, size_t chunk_buf_len,
    LogitsChunkCallbackFn on_chunk, void* cb_ctx) {
    select_graph_variant(slot_uses_lora(0));
    constexpr size_t kVocab = VOCAB_UNPADDED;
    SQUID_ASSERT(count > 0 && count < context_tokens_max);
    SQUID_ASSERT(chunk_buf_len >= static_cast<size_t>(MTP_BLOCK_SIZE) * kVocab);
    release_live_prefix_cache(false);
    reset();

    const SampleConfig dump_cfg{-1.0f, 1.0f, 0, 0, 0};
    CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg, &dump_cfg, sizeof(SampleConfig), cudaMemcpyHostToDevice, stream));

    struct CfgReset {
        Engine* eng;
        ~CfgReset() {
            const SampleConfig zero_cfg{0.0f, 1.0f, 0, 0, 0};
            CUDA_CHECK(cudaMemcpyAsync(eng->d_sample_cfg, &zero_cfg, sizeof(SampleConfig), cudaMemcpyHostToDevice, eng->stream));
            CUDA_CHECK(cudaStreamSynchronize(eng->stream));
        }
    } cfg_reset{this};

    for (size_t i = 0; i < count; ) {
        const size_t batch = std::min<size_t>(MTP_BLOCK_SIZE, count - i);
        CUDA_CHECK(cudaMemcpyAsync(d_tokens, tokens + i, batch * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &current_position, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        record_target_forward(static_cast<int32_t>(batch), false, true, false);
        CUDA_CHECK(cudaMemcpyAsync(chunk_buf, lm_logits, batch * kVocab * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        current_position += static_cast<int32_t>(batch);
        if (!on_chunk(cb_ctx, i, chunk_buf, batch)) return false;
        i += batch;
    }
    return true;
}

void Engine::record_target_forward(int32_t batch_size, bool commit_dspark, bool compute_lm_head, bool is_verify, const int32_t* host_tokens) {
    SQUID_ASSERT(batch_size >= 1 && batch_size <= MTP_BLOCK_SIZE);
    const LoadedModel& lm = *model;
    const ModelWeights& mw = lm.mw;
    const size_t b_usize = static_cast<size_t>(batch_size);

    const LoraRowMap lrm = lora_row_map(nullptr, nullptr, 0, graph_lora);
    launch_embed_norm(mw.embed, mw.embed_norm, d_tokens, hidden, batch_size, stream);
    if (host_tokens != nullptr && active_vision.count > 0) {
        scatter_chunk_vision(host_tokens, batch_size, hidden);
    }

    int block_count = 0;
    bool has_prior = false;
    bool prev_mlp_pending = false;

    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const VisitInfo& v = schedule[vi];
        const int l = v.physical_layer;
        const LayerWeights& lw = mw.layers[l];

        float* pre_tap_out = nullptr;
        if (v.is_loop && l == LOOP_START) {
            if (v.pass == 0) {
                pre_tap_out = prelude;
            } else {
                launch_extract_block(blocks, 4, 2, saved, batch_size, stream);
                launch_rmsnorm(hidden, nullptr, prior_last, batch_size, HIDDEN, HIDDEN, RMS_EPS, stream);
                CUDA_CHECK(cudaMemcpyAsync(hidden, prelude, b_usize * HIDDEN * 4, cudaMemcpyDeviceToDevice, stream));
                block_count = 1;
                has_prior = true;
            }
        }
        const bool use_prior = v.is_loop && has_prior;

        if (commit_dspark) {
            if (vi == MTP_TARGET_VISITS[0]) pre_tap_out = taps;
            else if (vi == MTP_TARGET_VISITS[1]) pre_tap_out = taps + b_usize * HIDDEN;
            else if (vi == MTP_TARGET_VISITS[2]) pre_tap_out = taps + 2 * b_usize * HIDDEN;
        }

        const bool distinct_inputs = v.is_global || use_prior;
        float* partial_dst = (l % BLOCK_LAYERS == 0) ? partial : nullptr;
        const bool use_half_dense = (lw.w_qrgs.kind != WeightKind::BF16);

        const __nv_bfloat16 *n0 = nullptr, *n1 = nullptr, *n2 = nullptr;
        float *o0 = nullptr, *o1 = nullptr, *o2 = nullptr;
        __half *oh0 = nullptr, *oh1 = nullptr, *oh2 = nullptr;
        int n_out = 1;

        if (!distinct_inputs) {
            n0 = lw.attn_norm; o0 = attn_in[0]; oh0 = use_half_dense ? attn_in_h[0] : nullptr; n_out = 1;
        } else if (v.is_global && !use_prior) {
            n0 = lw.q_in_norm; n1 = lw.k_in_norm; n2 = lw.v_in_norm;
            o0 = attn_in[0]; o1 = attn_in[1]; o2 = attn_in[2];
            oh0 = use_half_dense ? attn_in_h[0] : nullptr;
            oh1 = use_half_dense ? attn_in_h[1] : nullptr;
            oh2 = use_half_dense ? attn_in_h[2] : nullptr;
            n_out = 3;
        } else if (v.is_global) {
            o0 = attn_in[0]; o1 = attn_in[1]; o2 = attn_in[2]; n_out = 3;
        } else {
            o0 = mlp_in; n_out = 1;
        }

        if (prev_mlp_pending) {
            const LayerWeights& prev_lw = mw.layers[schedule[vi - 1].physical_layer];
            const AblationSlice prev_abl = ablation_slice(lm, true, vi - 1);
            launch_mega_mlp_post_next_depth_norm(
                moe_down, false, prev_lw.mlp_sconv_w, mlp_ring[vi - 1],
                residual, hidden, pre_tap_out, nullptr, partial_dst,
                blocks, block_count, mw.attn_queries[l - 1],
                n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, batch_size, d_pos,
                prev_abl.r, prev_abl.d, prev_abl.p, stream);
            prev_mlp_pending = false;
        } else {
            launch_fused_depth_norm(
                hidden, partial_dst, blocks, block_count,
                l > 0 ? mw.attn_queries[l - 1] : nullptr,
                n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, batch_size, stream);
        }

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            float* xs[3] = {
                v.is_global ? attn_in[0] : mlp_in,
                v.is_global ? attn_in[1] : mlp_in,
                v.is_global ? attn_in[2] : mlp_in,
            };
            float* outs[3] = {attn_in[0], attn_in[1], attn_in[2]};
            __half* outs_h[3] = {attn_in_h[0], attn_in_h[1], attn_in_h[2]};
            const float* cp_q[3] = {
                mw.cross_pass_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc + 1) * HIDDEN,
            };
            const ControllerWeights* cws[3] = {&lw.ctrl[0], &lw.ctrl[1], &lw.ctrl[2]};
            const __nv_bfloat16* pnorms[3] = {
                v.is_global ? lw.q_in_norm : lw.attn_norm,
                v.is_global ? lw.k_in_norm : lw.attn_norm,
                v.is_global ? lw.v_in_norm : lw.attn_norm,
            };
            if (cws[0]->down_nvfp4.data != nullptr) {
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, 0, 3);
                launch_controller_nvfp4_batched(
                    xs, saved, prior_last, cp_q, cws, pnorms, outs, use_half_dense ? outs_h : nullptr,
                    3, ctrl_msg, reinterpret_cast<__half*>(ctrl_cat), reinterpret_cast<__half*>(ctrl_d),
                    batch_size, stream, lrm.active ? &ch : nullptr);
            } else {
                launch_controller_merge_batched(
                    xs, saved, prior_last, cp_q, cws, pnorms, outs, use_half_dense ? outs_h : nullptr,
                    3, ctrl_msg, ctrl_cat, ctrl_d, batch_size, stream);
            }
        }

        const float* in_q = attn_in[0];
        const float* in_k = distinct_inputs ? attn_in[1] : attn_in[0];
        const float* in_v = distinct_inputs ? attn_in[2] : attn_in[0];
        const __half* in_qh = attn_in_h[0];
        const __half* in_kh = distinct_inputs ? attn_in_h[1] : attn_in_h[0];
        const __half* in_vh = distinct_inputs ? attn_in_h[2] : attn_in_h[0];

        if (lw.w_qrgs.kind != WeightKind::BF16) {
            launch_qkvrg_fused(lw, in_qh, in_kh, in_vh, qrgs, k_proj, v_proj, batch_size, stream);
        } else {
            launch_linear(lw.w_qrgs, in_q, qrgs, batch_size, false, stream);
            launch_linear(lw.w_k, in_k, k_proj, batch_size, false, stream);
            launch_linear(lw.w_v, in_v, v_proj, batch_size, false, stream);
        }
        if (use_half_dense) {
            lora_attn_in(lrm, l, v.is_global, in_qh, in_kh, in_vh, true, qrgs, k_proj, v_proj, d_lora_dyn, batch_size);
        } else {
            lora_attn_in(lrm, l, v.is_global, in_q, in_k, in_v, false, qrgs, k_proj, v_proj, d_lora_dyn, batch_size);
        }

        const int32_t* slot0_pt = (kv_pool.total_pages > 0) ? d_page_table : nullptr;
        if (v.is_global) {
            launch_mega_global_sconv_prep_store(
                qrgs, k_proj, v_proj, in_k, in_v,
                lw.k_sconv_w, lw.v_sconv_w, lw.k_sconv_proj, lw.v_sconv_proj,
                k_ring[vi], v_ring[vi], lw.q_clip_scale, lw.rel_clip_scale,
                k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                kv_format, kv_cap[vi], batch_size, d_pos, stream, nullptr, slot0_pt, lrm.active ? d_lora_dyn : nullptr,
                qbox_pages[vi]);
        } else {
            launch_mega_local_sconv_prep_store(
                qrgs, k_proj, v_proj, lw.k_sconv_w, lw.v_sconv_w,
                k_ring[vi], v_ring[vi], lw.q_clip_scale, lw.rel_clip_scale,
                static_cast<__nv_bfloat16*>(k_cache[vi]), static_cast<__nv_bfloat16*>(v_cache[vi]),
                kv_cap[vi], batch_size, d_pos, stream, nullptr);
        }

        launch_relative_attention_gated(
            qrgs, lw.rel_logits_proj, k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
            v.is_global ? kv_format : KVFormat::BF16,
            split_buf,
            use_half_dense ? nullptr : attn_gated,
            use_half_dense ? attn_gated_h : nullptr,
            kv_cap[vi], v.is_global ? 0 : SWA_WINDOW, batch_size, d_pos, stream,
            v.is_global ? slot0_pt : nullptr,
            v.is_global ? qbox_pages[vi] : nullptr,
            v.is_global ? qbox_sel_pages : nullptr,
            v.is_global ? qbox_sel_counts : nullptr,
            v.is_global ? static_cast<int>(qbox_topk) : 0,
            v.is_global ? static_cast<int>(qbox_sel_stride) : 0);

        if (use_half_dense) {
            launch_linear_h(lw.w_o, attn_gated_h, o_proj, batch_size, false, stream);
        } else {
            launch_linear(lw.w_o, attn_gated, o_proj, batch_size, false, stream);
        }
        lora_o(lrm, l, use_half_dense ? static_cast<const void*>(attn_gated_h) : static_cast<const void*>(attn_gated),
               use_half_dense, o_proj, batch_size);

        const bool is_boundary = (l % BLOCK_LAYERS == 0);
        const AblationSlice attn_abl = ablation_slice(lm, false, vi);
        launch_mega_attn_post_mlp_in(
            o_proj, lw.attn_sconv_w, attn_ring[vi], hidden, partial, blocks, block_count,
            is_boundary, residual, mw.mlp_queries[l],
            use_prior ? nullptr : lw.mlp_norm,
            use_prior ? mlp_in : mlp_normed,
            use_prior ? nullptr : mlp_normed_h,
            batch_size, d_pos, attn_abl.r, attn_abl.d, attn_abl.p, stream);
        if (is_boundary) block_count += 1;

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            float* xs1[1] = {mlp_in};
            float* outs1[1] = {mlp_normed};
            __half* outs_h1[1] = {mlp_normed_h};
            const float* cp_q1[3] = {mw.cross_pass_queries + (2 * loc + 1) * HIDDEN, nullptr, nullptr};
            const ControllerWeights* cws1[3] = {&lw.ctrl[3], nullptr, nullptr};
            const __nv_bfloat16* pnorms1[3] = {lw.mlp_norm, nullptr, nullptr};
            if (lw.ctrl[3].down_nvfp4.data != nullptr) {
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, 3, 1);
                launch_controller_nvfp4_batched(
                    xs1, saved, prior_last, cp_q1, cws1, pnorms1, outs1, outs_h1,
                    1, ctrl_msg, reinterpret_cast<__half*>(ctrl_cat), reinterpret_cast<__half*>(ctrl_d),
                    batch_size, stream, lrm.active ? &ch : nullptr);
            } else {
                launch_controller_merge_batched(
                    xs1, saved, prior_last, cp_q1, cws1, pnorms1, outs1, outs_h1,
                    1, ctrl_msg, ctrl_cat, ctrl_d, batch_size, stream);
            }
        }

        if (mw.mode == QuantMode::NVFP4) {
            launch_route_topk_nvfp4(mlp_normed_h, lw.router_nvfp4, lw.router_bias, router_logits, route_ids, route_w, nullptr, nullptr, batch_size, stream);
        } else {
            launch_route_topk(mlp_normed, lw.router_w, lw.router_bias, router_logits, route_ids, route_w, nullptr, nullptr, batch_size, stream);
        }
        launch_moe_gate_up_h(lw.w13, mlp_normed_h, route_ids, nullptr, moe_act_h, batch_size, stream);
        launch_moe_down_h(lw.w2, moe_act_h, route_ids, route_w, nullptr, moe_down, batch_size, stream, true);

        if (vi == 17 || vi == 29) {
            const AblationSlice mlp_abl = ablation_slice(lm, true, vi);
            launch_mega_mlp_post_res(
                moe_down, false, lw.mlp_sconv_w, mlp_ring[vi], residual, hidden,
                batch_size, d_pos, mlp_abl.r, mlp_abl.d, mlp_abl.p, stream);
            prev_mlp_pending = false;
        } else {
            prev_mlp_pending = true;
        }
    }

    const AblationSlice last_mlp_abl = ablation_slice(lm, true, NUM_VISITS - 1);
    launch_mega_mlp_post_next_depth_norm(
        moe_down, false, mw.layers[schedule[NUM_VISITS - 1].physical_layer].mlp_sconv_w,
        mlp_ring[NUM_VISITS - 1], residual, hidden, nullptr,
        commit_dspark ? (taps + 3 * b_usize * HIDDEN) : nullptr,
        nullptr, blocks, block_count, mw.output_query,
        mw.final_norm, nullptr, nullptr, mlp_normed, nullptr, nullptr,
        nullptr, nullptr, nullptr, 1, batch_size, d_pos,
        last_mlp_abl.r, last_mlp_abl.d, last_mlp_abl.p, stream);

    const int32_t* ds_pt0 = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? d_page_table : nullptr;
    if (compute_lm_head) {
        if (commit_dspark) {
            CUDA_CHECK(cudaEventRecord(fork_event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_event, 0));
            launch_dspark_commit(
                mw.dspark, taps, ds_k_cache, ds_v_cache, ds_k_scale, ds_v_scale, ds_kv_cap,
                kv_format, ds_f_ring, ds_mix, ds_kv, batch_size, d_pos, aux_stream, nullptr, ds_pt0,
                static_cast<int>(max_dspark_slots));
            CUDA_CHECK(cudaEventRecord(join_event, aux_stream));
        }
        launch_lm_head_argmax(
            mw.unembed, mlp_normed, d_next_tokens, lm_logits, lm_blk_val, lm_blk_idx,
            d_sample_cfg, d_pos,
            is_verify ? d_drafts : nullptr,
            is_verify ? d_draft_probs : nullptr,
            is_verify ? d_draft_q_sel : nullptr,
            is_verify ? d_draft_is_delta : nullptr,
            is_verify ? mw.dspark.inv_draft_vocab_ids : nullptr,
            mw.dspark.draft_vocab_size, batch_size, stream);
        if (commit_dspark) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, join_event, 0));
        }
    } else if (commit_dspark) {
        launch_dspark_commit(
            mw.dspark, taps, ds_k_cache, ds_v_cache, ds_k_scale, ds_v_scale, ds_kv_cap,
            kv_format, ds_f_ring, ds_mix, ds_kv, batch_size, d_pos, stream, nullptr, ds_pt0,
            static_cast<int>(max_dspark_slots));
    }
}

void Engine::ensure_b1_graph() {
    if (b1_graph_exec || !use_graphs) return;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    record_target_forward(1, false, true, false);
    launch_inc_pos_and_copy_tok(d_pos, &d_tokens[0], &d_next_tokens[0], &d_decode_result->tokens[0], stream);
    b1_graph_exec = end_capture_and_instantiate(stream);
}

void Engine::ensure_prefill_b8_graph(bool commit_dspark) {
    const int slot = commit_dspark ? 1 : 0;
    if (prefill_b8_graph_exec[slot] || !use_graphs) return;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    record_target_forward(MTP_BLOCK_SIZE, commit_dspark, false, false);
    launch_inc_pos_by(d_pos, MTP_BLOCK_SIZE, stream);
    prefill_b8_graph_exec[slot] = end_capture_and_instantiate(stream);
}

void Engine::ensure_spec_graph(uint32_t num_drafts) {
    SQUID_ASSERT(num_drafts >= 1 && num_drafts <= static_cast<uint32_t>(MTP_MAX_DRAFTS));
    if (spec_graph_exec[num_drafts] || !use_graphs) return;
    const ModelWeights& mw = model->mw;
    const int32_t batch = static_cast<int32_t>(num_drafts + 1);
    const __half* ds_ks_const[MTP_LAYERS] = {ds_k_scale[0], ds_k_scale[1], ds_k_scale[2]};
    const __half* ds_vs_const[MTP_LAYERS] = {ds_v_scale[0], ds_v_scale[1], ds_v_scale[2]};

    const int32_t* ds_pt0 = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? d_page_table : nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_dspark_draft(
        mw, d_anchor, d_pos, static_cast<int>(num_drafts),
        ds_k_cache, ds_v_cache, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
        split_buf, ds_f_ring, ds_ws, d_drafts, nullptr, 0.0f,
        d_sample_cfg, d_draft_probs, d_draft_q_sel, d_draft_is_delta, stream, ds_pt0);
    launch_assemble_verify_tokens(d_anchor, d_drafts, d_tokens, static_cast<int32_t>(num_drafts), stream);
    record_target_forward(batch, true, true, true);
    launch_spec_verify(d_next_tokens, d_drafts, batch, d_decode_result->tokens, &d_decode_result->accepted_count, d_pos, d_anchor, stream);
    spec_graph_exec[num_drafts] = end_capture_and_instantiate(stream);
}

void Engine::ensure_adaptive_graphs() {
    if (!use_graphs) return;
    const ModelWeights& mw = model->mw;
    const __half* ds_ks_const[MTP_LAYERS] = {ds_k_scale[0], ds_k_scale[1], ds_k_scale[2]};
    const __half* ds_vs_const[MTP_LAYERS] = {ds_v_scale[0], ds_v_scale[1], ds_v_scale[2]};
    const int32_t* ds_pt0 = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? d_page_table : nullptr;

    if (draft_graph_exec && draft_graph_threshold != spec_threshold) {
        CUDA_CHECK(cudaGraphExecDestroy(draft_graph_exec));
        draft_graph_exec = nullptr;
    }

    if (!draft_graph_exec) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_dspark_draft(
            mw, d_anchor, d_pos, MTP_MAX_DRAFTS,
            ds_k_cache, ds_v_cache, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
            split_buf, ds_f_ring, ds_ws, d_drafts, d_draft_conf, spec_threshold,
            d_sample_cfg, d_draft_probs, d_draft_q_sel, d_draft_is_delta, stream, ds_pt0);
        draft_graph_exec = end_capture_and_instantiate(stream);
        draft_graph_threshold = spec_threshold;
    }

    if (!verify_b8_graph_exec) {
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_assemble_verify_tokens(d_anchor, d_drafts, d_tokens, MTP_MAX_DRAFTS, stream);
        record_target_forward(MTP_BLOCK_SIZE, true, true, true);
        launch_spec_verify(d_next_tokens, d_drafts, MTP_BLOCK_SIZE, d_decode_result->tokens, &d_decode_result->accepted_count, d_pos, d_anchor, stream);
        verify_b8_graph_exec = end_capture_and_instantiate(stream);
    }

    if (adaptive_graph && adaptive_graph_threshold == spec_threshold) return;
    if (adaptive_graph) {
        adaptive_graph_destroy(adaptive_graph);
        adaptive_graph = nullptr;
    }

    CUDA_CHECK(adaptive_graph_create(
        d_anchor, d_drafts, d_draft_conf, spec_threshold, d_tokens, &d_decode_result->verify_width, stream, &adaptive_graph));
    for (int bidx = 0; bidx < ADAPTIVE_BRANCHES; ++bidx) {
        CUDA_CHECK(adaptive_graph_branch_begin(adaptive_graph, bidx, stream));
        record_target_forward(ADAPTIVE_WIDTHS[bidx], true, true, true);
        launch_spec_verify(d_next_tokens, d_drafts, ADAPTIVE_WIDTHS[bidx], d_decode_result->tokens, &d_decode_result->accepted_count, d_pos, d_anchor, stream);
        CUDA_CHECK(adaptive_graph_branch_end(stream));
    }
    CUDA_CHECK(adaptive_graph_instantiate(adaptive_graph));
    adaptive_graph_threshold = spec_threshold;
}

void Engine::record_batched_target_forward(
    int32_t batch_size, int32_t num_seqs, int32_t max_seq_width,
    bool commit_dspark, bool compute_lm_head, bool is_verify, int32_t ctx_bucket) {
    SQUID_ASSERT(batch_size >= 1 && batch_size <= MTP_BLOCK_SIZE);
    SQUID_ASSERT(num_seqs >= 1 && num_seqs <= MAX_BATCH_SLOTS);
    const LoadedModel& lm = *model;
    const ModelWeights& mw = lm.mw;
    const size_t b_usize = static_cast<size_t>(batch_size);
    const int32_t* pt_all = (kv_pool.total_pages > 0) ? d_page_table : nullptr;

    const LoraRowMap lrm = lora_row_map(d_tok_meta, nullptr, 0, graph_lora);
    launch_embed_norm(mw.embed, mw.embed_norm, d_tokens, hidden, batch_size, stream);

    int block_count = 0;
    bool has_prior = false;
    bool prev_mlp_pending = false;

    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const VisitInfo& v = schedule[vi];
        const int l = v.physical_layer;
        const LayerWeights& lw = mw.layers[l];

        float* pre_tap_out = nullptr;
        if (v.is_loop && l == LOOP_START) {
            if (v.pass == 0) {
                pre_tap_out = prelude;
            } else {
                launch_extract_block(blocks, 4, 2, saved, batch_size, stream);
                launch_rmsnorm(hidden, nullptr, prior_last, batch_size, HIDDEN, HIDDEN, RMS_EPS, stream);
                CUDA_CHECK(cudaMemcpyAsync(hidden, prelude, b_usize * HIDDEN * 4, cudaMemcpyDeviceToDevice, stream));
                block_count = 1;
                has_prior = true;
            }
        }
        const bool use_prior = v.is_loop && has_prior;

        if (commit_dspark) {
            if (vi == MTP_TARGET_VISITS[0]) pre_tap_out = taps;
            else if (vi == MTP_TARGET_VISITS[1]) pre_tap_out = taps + b_usize * HIDDEN;
            else if (vi == MTP_TARGET_VISITS[2]) pre_tap_out = taps + 2 * b_usize * HIDDEN;
        }

        const bool distinct_inputs = v.is_global || use_prior;
        float* partial_dst = (l % BLOCK_LAYERS == 0) ? partial : nullptr;
        const bool use_half_dense = (lw.w_qrgs.kind != WeightKind::BF16);

        const __nv_bfloat16 *n0 = nullptr, *n1 = nullptr, *n2 = nullptr;
        float *o0 = nullptr, *o1 = nullptr, *o2 = nullptr;
        __half *oh0 = nullptr, *oh1 = nullptr, *oh2 = nullptr;
        int n_out = 1;

        if (!distinct_inputs) {
            n0 = lw.attn_norm; o0 = attn_in[0]; oh0 = use_half_dense ? attn_in_h[0] : nullptr; n_out = 1;
        } else if (v.is_global && !use_prior) {
            n0 = lw.q_in_norm; n1 = lw.k_in_norm; n2 = lw.v_in_norm;
            o0 = attn_in[0]; o1 = attn_in[1]; o2 = attn_in[2];
            oh0 = use_half_dense ? attn_in_h[0] : nullptr;
            oh1 = use_half_dense ? attn_in_h[1] : nullptr;
            oh2 = use_half_dense ? attn_in_h[2] : nullptr;
            n_out = 3;
        } else if (v.is_global) {
            o0 = attn_in[0]; o1 = attn_in[1]; o2 = attn_in[2]; n_out = 3;
        } else {
            o0 = mlp_in; n_out = 1;
        }

        if (prev_mlp_pending) {
            const LayerWeights& prev_lw = mw.layers[schedule[vi - 1].physical_layer];
            const AblationSlice prev_abl = ablation_slice(lm, true, vi - 1);
            launch_mega_mlp_post_next_depth_norm(
                moe_down, false, prev_lw.mlp_sconv_w, mlp_ring[vi - 1],
                residual, hidden, pre_tap_out, nullptr, partial_dst,
                blocks, block_count, mw.attn_queries[l - 1],
                n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, batch_size, d_pos,
                prev_abl.r, prev_abl.d, prev_abl.p, stream, d_tok_meta);
            prev_mlp_pending = false;
        } else {
            launch_fused_depth_norm(
                hidden, partial_dst, blocks, block_count,
                l > 0 ? mw.attn_queries[l - 1] : nullptr,
                n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, batch_size, stream);
        }

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            float* xs[3] = {
                v.is_global ? attn_in[0] : mlp_in,
                v.is_global ? attn_in[1] : mlp_in,
                v.is_global ? attn_in[2] : mlp_in,
            };
            float* outs[3] = {attn_in[0], attn_in[1], attn_in[2]};
            __half* outs_h[3] = {attn_in_h[0], attn_in_h[1], attn_in_h[2]};
            const float* cp_q[3] = {
                mw.cross_pass_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc + 1) * HIDDEN,
            };
            const ControllerWeights* cws[3] = {&lw.ctrl[0], &lw.ctrl[1], &lw.ctrl[2]};
            const __nv_bfloat16* pnorms[3] = {
                v.is_global ? lw.q_in_norm : lw.attn_norm,
                v.is_global ? lw.k_in_norm : lw.attn_norm,
                v.is_global ? lw.v_in_norm : lw.attn_norm,
            };
            if (cws[0]->down_nvfp4.data != nullptr) {
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, 0, 3);
                launch_controller_nvfp4_batched(
                    xs, saved, prior_last, cp_q, cws, pnorms, outs, use_half_dense ? outs_h : nullptr,
                    3, ctrl_msg, reinterpret_cast<__half*>(ctrl_cat), reinterpret_cast<__half*>(ctrl_d),
                    batch_size, stream, lrm.active ? &ch : nullptr);
            } else {
                launch_controller_merge_batched(
                    xs, saved, prior_last, cp_q, cws, pnorms, outs, use_half_dense ? outs_h : nullptr,
                    3, ctrl_msg, ctrl_cat, ctrl_d, batch_size, stream);
            }
        }

        const float* in_q = attn_in[0];
        const float* in_k = distinct_inputs ? attn_in[1] : attn_in[0];
        const float* in_v = distinct_inputs ? attn_in[2] : attn_in[0];
        const __half* in_qh = attn_in_h[0];
        const __half* in_kh = distinct_inputs ? attn_in_h[1] : attn_in_h[0];
        const __half* in_vh = distinct_inputs ? attn_in_h[2] : attn_in_h[0];

        if (lw.w_qrgs.kind != WeightKind::BF16) {
            launch_qkvrg_fused(lw, in_qh, in_kh, in_vh, qrgs, k_proj, v_proj, batch_size, stream);
        } else {
            launch_linear(lw.w_qrgs, in_q, qrgs, batch_size, false, stream);
            launch_linear(lw.w_k, in_k, k_proj, batch_size, false, stream);
            launch_linear(lw.w_v, in_v, v_proj, batch_size, false, stream);
        }
        if (use_half_dense) {
            lora_attn_in(lrm, l, v.is_global, in_qh, in_kh, in_vh, true, qrgs, k_proj, v_proj, d_lora_dyn, batch_size);
        } else {
            lora_attn_in(lrm, l, v.is_global, in_q, in_k, in_v, false, qrgs, k_proj, v_proj, d_lora_dyn, batch_size);
        }

        if (v.is_global) {
            launch_mega_global_sconv_prep_store(
                qrgs, k_proj, v_proj, in_k, in_v,
                lw.k_sconv_w, lw.v_sconv_w, lw.k_sconv_proj, lw.v_sconv_proj,
                k_ring[vi], v_ring[vi], lw.q_clip_scale, lw.rel_clip_scale,
                k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                kv_format, kv_cap[vi], batch_size, d_pos, stream, d_tok_meta, pt_all, lrm.active ? d_lora_dyn : nullptr,
                qbox_pages[vi]);
        } else {
            launch_mega_local_sconv_prep_store(
                qrgs, k_proj, v_proj, lw.k_sconv_w, lw.v_sconv_w,
                k_ring[vi], v_ring[vi], lw.q_clip_scale, lw.rel_clip_scale,
                static_cast<__nv_bfloat16*>(k_cache[vi]), static_cast<__nv_bfloat16*>(v_cache[vi]),
                kv_cap[vi], batch_size, d_pos, stream, d_tok_meta);
        }

        launch_relative_attention_gated_batched(
            qrgs, lw.rel_logits_proj, k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
            v.is_global ? kv_format : KVFormat::BF16,
            split_buf,
            use_half_dense ? nullptr : attn_gated,
            use_half_dense ? attn_gated_h : nullptr,
            kv_cap[vi], v.is_global ? 0 : SWA_WINDOW,
            batch_size, num_seqs, max_seq_width, d_seq_meta, d_tok_meta,
            v.is_global ? pt_all : nullptr, stream, ctx_bucket,
            v.is_global ? qbox_pages[vi] : nullptr,
            v.is_global ? qbox_sel_pages : nullptr,
            v.is_global ? qbox_sel_counts : nullptr,
            v.is_global ? static_cast<int>(qbox_topk) : 0,
            v.is_global ? static_cast<int>(qbox_sel_stride) : 0);

        if (use_half_dense) {
            launch_linear_h(lw.w_o, attn_gated_h, o_proj, batch_size, false, stream);
        } else {
            launch_linear(lw.w_o, attn_gated, o_proj, batch_size, false, stream);
        }
        lora_o(lrm, l, use_half_dense ? static_cast<const void*>(attn_gated_h) : static_cast<const void*>(attn_gated),
               use_half_dense, o_proj, batch_size);

        const bool is_boundary = (l % BLOCK_LAYERS == 0);
        const AblationSlice attn_abl = ablation_slice(lm, false, vi);
        launch_mega_attn_post_mlp_in(
            o_proj, lw.attn_sconv_w, attn_ring[vi], hidden, partial, blocks, block_count,
            is_boundary, residual, mw.mlp_queries[l],
            use_prior ? nullptr : lw.mlp_norm,
            use_prior ? mlp_in : mlp_normed,
            use_prior ? nullptr : mlp_normed_h,
            batch_size, d_pos, attn_abl.r, attn_abl.d, attn_abl.p, stream, d_tok_meta);
        if (is_boundary) block_count += 1;

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            float* xs1[1] = {mlp_in};
            float* outs1[1] = {mlp_normed};
            __half* outs_h1[1] = {mlp_normed_h};
            const float* cp_q1[3] = {mw.cross_pass_queries + (2 * loc + 1) * HIDDEN, nullptr, nullptr};
            const ControllerWeights* cws1[3] = {&lw.ctrl[3], nullptr, nullptr};
            const __nv_bfloat16* pnorms1[3] = {lw.mlp_norm, nullptr, nullptr};
            if (lw.ctrl[3].down_nvfp4.data != nullptr) {
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, 3, 1);
                launch_controller_nvfp4_batched(
                    xs1, saved, prior_last, cp_q1, cws1, pnorms1, outs1, outs_h1,
                    1, ctrl_msg, reinterpret_cast<__half*>(ctrl_cat), reinterpret_cast<__half*>(ctrl_d),
                    batch_size, stream, lrm.active ? &ch : nullptr);
            } else {
                launch_controller_merge_batched(
                    xs1, saved, prior_last, cp_q1, cws1, pnorms1, outs1, outs_h1,
                    1, ctrl_msg, ctrl_cat, ctrl_d, batch_size, stream);
            }
        }

        if (mw.mode == QuantMode::NVFP4) {
            launch_route_topk_nvfp4(mlp_normed_h, lw.router_nvfp4, lw.router_bias, router_logits, route_ids, route_w, nullptr, nullptr, batch_size, stream);
        } else {
            launch_route_topk(mlp_normed, lw.router_w, lw.router_bias, router_logits, route_ids, route_w, nullptr, nullptr, batch_size, stream);
        }
        launch_moe_gate_up_h(lw.w13, mlp_normed_h, route_ids, nullptr, moe_act_h, batch_size, stream);
        launch_moe_down_h(lw.w2, moe_act_h, route_ids, route_w, nullptr, moe_down, batch_size, stream, true);

        if (vi == 17 || vi == 29) {
            const AblationSlice mlp_abl = ablation_slice(lm, true, vi);
            launch_mega_mlp_post_res(
                moe_down, false, lw.mlp_sconv_w, mlp_ring[vi], residual, hidden,
                batch_size, d_pos, mlp_abl.r, mlp_abl.d, mlp_abl.p, stream, d_tok_meta);
            prev_mlp_pending = false;
        } else {
            prev_mlp_pending = true;
        }
    }

    const AblationSlice last_mlp_abl = ablation_slice(lm, true, NUM_VISITS - 1);
    launch_mega_mlp_post_next_depth_norm(
        moe_down, false, mw.layers[schedule[NUM_VISITS - 1].physical_layer].mlp_sconv_w,
        mlp_ring[NUM_VISITS - 1], residual, hidden, nullptr,
        commit_dspark ? (taps + 3 * b_usize * HIDDEN) : nullptr,
        nullptr, blocks, block_count, mw.output_query,
        mw.final_norm, nullptr, nullptr, mlp_normed, nullptr, nullptr,
        nullptr, nullptr, nullptr, 1, batch_size, d_pos,
        last_mlp_abl.r, last_mlp_abl.d, last_mlp_abl.p, stream, d_tok_meta);

    const int32_t* ds_pt_all = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? d_page_table : nullptr;
    if (compute_lm_head) {
        if (commit_dspark && mw.dspark.loaded) {
            CUDA_CHECK(cudaEventRecord(fork_event, stream));
            CUDA_CHECK(cudaStreamWaitEvent(aux_stream, fork_event, 0));
            launch_dspark_commit(
                mw.dspark, taps, ds_k_cache, ds_v_cache, ds_k_scale, ds_v_scale, ds_kv_cap,
                kv_format, ds_f_ring, ds_mix, ds_kv, batch_size, d_pos, aux_stream, d_tok_meta, ds_pt_all,
                static_cast<int>(max_dspark_slots));
            CUDA_CHECK(cudaEventRecord(join_event, aux_stream));
        }
        launch_lm_head_argmax(
            mw.unembed, mlp_normed, d_next_tokens, lm_logits, lm_blk_val, lm_blk_idx,
            d_sample_cfgs, nullptr,
            is_verify ? d_batch_draft_tokens : nullptr,
            is_verify ? d_draft_probs : nullptr,
            is_verify ? d_draft_q_sel : nullptr,
            is_verify ? d_draft_is_delta : nullptr,
            is_verify ? mw.dspark.inv_draft_vocab_ids : nullptr,
            mw.dspark.draft_vocab_size, batch_size, stream, d_tok_meta);
        if (commit_dspark && mw.dspark.loaded) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, join_event, 0));
        }
    } else if (commit_dspark && mw.dspark.loaded) {
        launch_dspark_commit(
            mw.dspark, taps, ds_k_cache, ds_v_cache, ds_k_scale, ds_v_scale, ds_kv_cap,
            kv_format, ds_f_ring, ds_mix, ds_kv, batch_size, d_pos, stream, d_tok_meta, ds_pt_all,
            static_cast<int>(max_dspark_slots));
    }
}

cudaGraphExec_t Engine::get_or_capture_batch_graph(
    int32_t batch_size, int32_t num_seqs, int32_t max_seq_width, bool commit_dspark, bool is_verify,
    int32_t ctx_bucket, uint64_t draft_sig, const BatchSlotStepIn* spec_slots) {
    if (!use_graphs) return nullptr;
    const int32_t w_bucket = (max_seq_width <= 1) ? 1 : (max_seq_width <= 2) ? 2 : (max_seq_width <= 4) ? 4 : 8;
    for (size_t i = 0; i < BATCH_GRAPH_CACHE_MAX; ++i) {
        auto& e = batch_graphs[i];
        if (e.valid && e.B == batch_size && e.num_seqs == num_seqs && e.w_bucket == w_bucket &&
            e.ctx_bucket == ctx_bucket && e.commit_dspark == commit_dspark &&
            e.is_verify == is_verify && e.draft_sig == draft_sig) {
            e.last_used = ++batch_graph_clock;
            return e.exec;
        }
    }
    size_t free_idx = BATCH_GRAPH_CACHE_MAX;
    for (size_t i = 0; i < BATCH_GRAPH_CACHE_MAX; ++i) {
        if (!batch_graphs[i].valid) { free_idx = i; break; }
    }
    if (free_idx == BATCH_GRAPH_CACHE_MAX) {
        size_t lru_idx = 0;
        for (size_t i = 1; i < BATCH_GRAPH_CACHE_MAX; ++i) {
            if (batch_graphs[i].last_used < batch_graphs[lru_idx].last_used) {
                lru_idx = i;
            }
        }
        if (batch_graphs[lru_idx].exec) {
            CUDA_CHECK(cudaGraphExecDestroy(batch_graphs[lru_idx].exec));
        }
        batch_graphs[lru_idx] = BatchGraphEntry{};
        free_idx = lru_idx;
    }

    const ModelWeights& mw = model->mw;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (draft_sig != 0 && spec_slots != nullptr) {
        const __half* ds_ks_const[MTP_LAYERS] = {ds_k_scale[0], ds_k_scale[1], ds_k_scale[2]};
        const __half* ds_vs_const[MTP_LAYERS] = {ds_v_scale[0], ds_v_scale[1], ds_v_scale[2]};
        const uint64_t vd = static_cast<uint64_t>(mw.dspark.draft_vocab_size);
        const bool ds_paged = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max));
        DsparkSlotDraftDesc descs[MAX_DSPARK_SLOTS]{};
        int n_draft = 0;
        int32_t b_off = 0;
        for (int si = 0; si < num_seqs; ++si) {
            const auto& s = spec_slots[si];
            const int32_t w = static_cast<int32_t>(1u + s.drafts_k);
            if (s.drafts_k > 0) {
                auto& d = descs[n_draft++];
                d.d_anchor_token = d_slot_anchor + s.slot_id;
                d.d_pos = d_slot_pos + s.slot_id;
                d.num_drafts = static_cast<int>(s.drafts_k);
                for (int ml = 0; ml < MTP_LAYERS; ++ml) {
                    if (is_mtp_local_layer(ml)) {
                        d.ctx_k[ml] = static_cast<__nv_bfloat16*>(ds_k_cache[ml]) + static_cast<size_t>(s.slot_id) * ds_kv_cap[ml] * KV_DIM;
                        d.ctx_v[ml] = static_cast<__nv_bfloat16*>(ds_v_cache[ml]) + static_cast<size_t>(s.slot_id) * ds_kv_cap[ml] * KV_DIM;
                    } else {
                        d.ctx_k[ml] = ds_k_cache[ml];
                        d.ctx_v[ml] = ds_v_cache[ml];
                    }
                }
                d.ds_page_table = ds_paged ? (d_page_table + static_cast<size_t>(s.slot_id) * MAX_KV_PAGES) : nullptr;
                d.f_ring = ds_f_ring + static_cast<size_t>(s.slot_id) * SCONV_RING_SLOTS * HIDDEN;
                d.out_draft_tokens = d_slot_drafts + static_cast<size_t>(s.slot_id) * MTP_MAX_DRAFTS;
                d.sample_cfg = d_sample_cfgs + s.slot_id;
                d.out_draft_probs = d_draft_probs + static_cast<size_t>(b_off) * vd;
                d.out_draft_q_sel = d_draft_q_sel + b_off;
            }
            b_off += w;
        }
        const bool can_batched_ds = (n_draft >= 2 &&
                                     mw.dspark.layers[0].w_qkv.kind == WeightKind::NVFP4 &&
                                     mw.dspark.unembed_draft.kind == WeightKind::NVFP4);
        if (can_batched_ds) {
            launch_dspark_draft_batched(
                mw, descs, n_draft, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
                split_buf, ds_ws, d_draft_is_delta, stream);
        } else {
            for (int di = 0; di < n_draft; ++di) {
                const auto& d = descs[di];
                void* dsk[MTP_LAYERS] = {d.ctx_k[0], d.ctx_k[1], d.ctx_k[2]};
                void* dsv[MTP_LAYERS] = {d.ctx_v[0], d.ctx_v[1], d.ctx_v[2]};
                launch_dspark_draft(
                    mw, d.d_anchor_token, d.d_pos, d.num_drafts,
                    dsk, dsv, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
                    split_buf, d.f_ring, ds_ws, d.out_draft_tokens, nullptr, 0.0f,
                    d.sample_cfg, d.out_draft_probs, d.out_draft_q_sel, d_draft_is_delta,
                    stream, d.ds_page_table);
            }
        }
        launch_assemble_batched_verify_tokens(
            d_seq_meta, num_seqs, d_slot_anchor, d_slot_drafts, d_tokens, d_batch_draft_tokens, stream);
    }
    record_batched_target_forward(batch_size, num_seqs, w_bucket, commit_dspark, true, is_verify, ctx_bucket);
    cudaGraphExec_t exec = end_capture_and_instantiate(stream);
    batch_graphs[free_idx] = {true, batch_size, num_seqs, w_bucket, ctx_bucket, commit_dspark, is_verify, draft_sig, ++batch_graph_clock, exec};
    return exec;
}

int32_t Engine::prefill_slot_chunk(
    int slot_id, const int32_t* prompt_tokens, uint32_t start_pos, uint32_t chunk_len,
    bool is_final, bool use_mtp, const SampleParams& sp, float* out_first_logits) {
    select_graph_variant(slot_uses_lora(slot_id));
    SQUID_ASSERT(slot_id >= 0 && static_cast<uint32_t>(slot_id) < max_batch_slots);
    SQUID_ASSERT(chunk_len > 0);
    if (kv_pager.is_active()) kv_pager.pin_slots(1u << slot_id);
    struct SinglePinGuard {
        KvPager* p;
        ~SinglePinGuard() { if (p && p->is_active()) p->unpin_all(); }
    } pin_guard{&kv_pager};
    const bool ok_kv = ensure_slot_kv_written(
        slot_id,
        std::min<uint32_t>(start_pos + chunk_len + 16u, context_tokens_max),
        start_pos);
    SQUID_ASSERT(ok_kv);
    if (kv_pager.is_active()) {
        const uint32_t sp = start_pos / static_cast<uint32_t>(KV_PAGE_SIZE);
        const uint32_t ep = (start_pos + chunk_len + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
        kv_pager.mark_dirty_range(slot_id, sp, ep);
    }

    const bool commit_ds = use_mtp && model->mw.dspark.loaded && static_cast<uint32_t>(slot_id) < max_dspark_slots;
    uint32_t cur = 0;
    while (chunk_len - cur >= 32 && (!is_final || (chunk_len - cur) > 32)) {
        const uint32_t avail = is_final ? (chunk_len - cur - 1) : (chunk_len - cur);
        const uint32_t sub = std::min(PREFILL_BATCH_MAX, avail & ~7u);
        if (sub < 32) break;
        prefill_chunk_batched_slot(slot_id, prompt_tokens + cur, start_pos + cur, sub, commit_ds);
        cur += sub;
    }

    uint32_t last_batch = 0;
    uint32_t sub_iter = 0;
    while (cur < chunk_len) {
        // h_batch_h2d is a ring of BATCH_H2D_RING pinned structs so <= 4 tail sub-batches pipeline without stalling.
        if (sub_iter >= BATCH_H2D_RING && (sub_iter % BATCH_H2D_RING) == 0) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        BatchStepH2D& h2d = h_batch_h2d[sub_iter % BATCH_H2D_RING];
        const uint32_t b = std::min<uint32_t>(MTP_BLOCK_SIZE, chunk_len - cur);
        const bool is_last = is_final && (cur + b == chunk_len);
        const int32_t p0 = static_cast<int32_t>(start_pos + cur);
        h2d.seq_meta[0] = {slot_id, p0, 0, static_cast<int32_t>(b)};
        for (uint32_t j = 0; j < b; ++j) {
            h2d.tokens[j] = prompt_tokens[cur + j];
            h2d.tok_meta[j] = {slot_id, p0 + static_cast<int32_t>(j), static_cast<int32_t>(j), 0};
        }
        if (is_last) {
            const float inv_t = (sp.temperature >= 1e-4f) ? (1.0f / sp.temperature) : (out_first_logits ? -1.0f : 0.0f);
            const bool need_logits = (inv_t != 0.0f) || (out_first_logits != nullptr);
            std::memset(h2d.sample_cfgs, 0, sizeof(h2d.sample_cfgs));
            h2d.sample_cfgs[slot_id] = {inv_t, sp.top_p, sp.top_k, 0u, sp.seed};
            h2d.sample_cfgs[0].pad = need_logits ? 1u : 0u;
            CUDA_CHECK(cudaMemcpyAsync(d_batch_h2d, &h2d, sizeof(BatchStepH2D), cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpyAsync(d_batch_h2d, &h2d, offsetof(BatchStepH2D, slot_pos), cudaMemcpyHostToDevice, stream));
        }
        if (is_last && use_graphs) {
            cudaGraphExec_t exec = get_or_capture_batch_graph(static_cast<int32_t>(b), 1, static_cast<int32_t>(b), commit_ds, false);
            if (exec) {
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
            } else {
                record_batched_target_forward(static_cast<int32_t>(b), 1, static_cast<int32_t>(b), commit_ds, true, false);
            }
        } else {
            record_batched_target_forward(static_cast<int32_t>(b), 1, static_cast<int32_t>(b), commit_ds, is_last, false);
        }
        cur += b;
        last_batch = b;
        ++sub_iter;
    }

    if (!is_final) {
        if (sub_iter > 0) {
            CUDA_CHECK(cudaStreamSynchronize(stream));  // h_batch_h2d is reused by the next call
        }
        return -1;
    }

    if (out_first_logits != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(
            out_first_logits,
            lm_logits + static_cast<size_t>(last_batch - 1) * VOCAB_UNPADDED,
            static_cast<size_t>(VOCAB_UNPADDED) * sizeof(float),
            cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return h_batch_d2h->next_tokens[last_batch - 1];
}

void Engine::prefill_multi_slot_chunk(
    const PrefillSlotChunk* chunks, int num_chunks, int32_t* out_first_tokens) {
    SQUID_ASSERT(num_chunks >= 1 && num_chunks <= static_cast<int>(max_batch_slots));
    uint32_t total_B = 0;
    uint32_t offsets[MAX_BATCH_SLOTS]{};
    for (int ci = 0; ci < num_chunks; ++ci) {
        SQUID_ASSERT(chunks[ci].slot_id >= 0 && static_cast<uint32_t>(chunks[ci].slot_id) < max_batch_slots);
        SQUID_ASSERT(chunks[ci].chunk_len > 0);
        offsets[ci] = total_B;
        total_B += chunks[ci].chunk_len;
        if (out_first_tokens) out_first_tokens[ci] = -1;
    }
    SQUID_ASSERT(total_B <= PREFILL_BATCH_MAX);

    // Tiny single-sequence prompt (<= 8 tokens): cached decode graph is faster than cuBLAS FP16 weight dequant
    if (num_chunks == 1 && total_B <= MTP_BLOCK_SIZE) {
        const auto& c = chunks[0];
        const int32_t tok = prefill_slot_chunk(
            c.slot_id, c.prompt_tokens, c.start_pos, c.chunk_len, c.is_final, c.use_mtp, c.sample);
        if (out_first_tokens) out_first_tokens[0] = tok;
        return;
    }

    const LoadedModel& lm = *model;
    const ModelWeights& mw = lm.mw;
    const int b_i32 = static_cast<int>(total_B);
    const size_t b_usize = total_B;

    int32_t h_tokens[PREFILL_BATCH_MAX];
    int32_t h_pos_vec[PREFILL_SUB_CHUNKS_MAX];
    int pos_base[MAX_BATCH_SLOTS]{};
    int pos_cnt = 0;
    bool any_ds = false;
    bool chunk_ds[MAX_BATCH_SLOTS]{};

    struct PagerPinGuard {
        KvPager* p;
        ~PagerPinGuard() { if (p && p->is_active()) p->unpin_all(); }
    } pin_guard{&kv_pager};
    if (kv_pager.is_active()) {
        uint32_t mask = 0;
        for (int ci = 0; ci < num_chunks; ++ci) mask |= (1u << chunks[ci].slot_id);
        kv_pager.pin_slots(mask);
    }

    for (int ci = 0; ci < num_chunks; ++ci) {
        const auto& c = chunks[ci];
        const bool ok_kv = ensure_slot_kv_written(
            c.slot_id,
            std::min<uint32_t>(c.start_pos + c.chunk_len + 16u, context_tokens_max),
            c.start_pos);
        SQUID_ASSERT(ok_kv);
        if (kv_pager.is_active()) {
            const uint32_t sp = c.start_pos / static_cast<uint32_t>(KV_PAGE_SIZE);
            const uint32_t ep = (c.start_pos + c.chunk_len + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
            kv_pager.mark_dirty_range(c.slot_id, sp, ep);
        }
        std::memcpy(h_tokens + offsets[ci], c.prompt_tokens, static_cast<size_t>(c.chunk_len) * sizeof(int32_t));
        pos_base[ci] = pos_cnt;
        for (uint32_t sub = 0; sub < c.chunk_len; sub += PREFILL_LOCAL_ATTN_SUB) {
            SQUID_ASSERT(pos_cnt < static_cast<int>(PREFILL_SUB_CHUNKS_MAX));
            h_pos_vec[pos_cnt++] = static_cast<int32_t>(c.start_pos + sub);
        }
        chunk_ds[ci] = c.use_mtp && mw.dspark.loaded && static_cast<uint32_t>(c.slot_id) < max_dspark_slots;
        if (chunk_ds[ci]) any_ds = true;
    }

    CUDA_CHECK(cudaMemcpyAsync(p_pos_vec, h_pos_vec, static_cast<size_t>(pos_cnt) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(p_tokens, h_tokens, b_usize * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    bool any_lora = false;
    bool chunk_lora[MAX_BATCH_SLOTS]{};
    if (lora_max > 0) {
        int32_t h_row_slot[PREFILL_BATCH_MAX];
        for (int ci = 0; ci < num_chunks; ++ci) {
            chunk_lora[ci] = h_slot_adapter[chunks[ci].slot_id] >= 0;
            any_lora = any_lora || chunk_lora[ci];
            for (uint32_t r = 0; r < chunks[ci].chunk_len; ++r) h_row_slot[offsets[ci] + r] = chunks[ci].slot_id;
        }
        if (any_lora) {
            CUDA_CHECK(cudaMemcpyAsync(d_lora_row_slot, h_row_slot, b_usize * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        }
    }
    const LoraRowMap lrm = lora_row_map(nullptr, d_lora_row_slot, 0, any_lora);
    launch_embed_norm(mw.embed, mw.embed_norm, p_tokens, p_hidden, b_i32, stream);

    int block_count = 0;
    bool has_prior = false;
    bool prev_mlp_pending = false;

    for (int vi = 0; vi < NUM_VISITS; ++vi) {
        const VisitInfo& v = schedule[vi];
        const int l = v.physical_layer;
        const LayerWeights& lw = mw.layers[l];

        bool capture_prelude = false;
        if (v.is_loop && l == LOOP_START) {
            if (v.pass == 0) {
                capture_prelude = true;
            } else {
                launch_extract_block(p_blocks, 4, 2, p_saved, b_i32, stream);
                launch_rmsnorm(p_hidden, nullptr, p_prior_last, b_i32, HIDDEN, HIDDEN, RMS_EPS, stream);
                CUDA_CHECK(cudaMemcpyAsync(p_hidden, p_prelude, b_usize * HIDDEN * 4, cudaMemcpyDeviceToDevice, stream));
                block_count = 1;
                has_prior = true;
            }
        }
        const bool use_prior = v.is_loop && has_prior;
        const int tap_slot = !any_ds ? -1
                           : (vi == MTP_TARGET_VISITS[0]) ? 0
                           : (vi == MTP_TARGET_VISITS[1]) ? 1
                           : (vi == MTP_TARGET_VISITS[2]) ? 2 : -1;
        const bool distinct_inputs = v.is_global || use_prior;
        const bool is_block_start = (l % BLOCK_LAYERS == 0);

        if (prev_mlp_pending) {
            const LayerWeights& prev_lw = mw.layers[schedule[vi - 1].physical_layer];
            const AblationSlice abl = ablation_slice(lm, true, vi - 1);
            for (int ci = 0; ci < num_chunks; ++ci) {
                const size_t off = offsets[ci];
                const int len = static_cast<int>(chunks[ci].chunk_len);
                const size_t h_ring_off = static_cast<size_t>(chunks[ci].slot_id) * SCONV_RING_SLOTS * HIDDEN;
                launch_prefill_sconv_post_res(
                    p_moe_slot_out + off * HIDDEN, 0, prev_lw.mlp_sconv_w, mlp_ring[vi - 1] + h_ring_off,
                    p_residual + off * HIDDEN, p_hidden + off * HIDDEN,
                    capture_prelude ? (p_prelude + off * HIDDEN) : nullptr,
                    nullptr, nullptr, 0, 0, len, &p_pos_vec[pos_base[ci]], abl.r, abl.d, abl.p, stream);
            }
            if (tap_slot >= 0) {
                launch_prefill_copy_taps(p_hidden, p_taps, tap_slot, b_i32, stream);
            }
        }
        prev_mlp_pending = false;

        const __nv_bfloat16 *n0 = nullptr, *n1 = nullptr, *n2 = nullptr;
        float *o0 = nullptr, *o1 = nullptr, *o2 = nullptr;
        __half *oh0 = nullptr, *oh1 = nullptr, *oh2 = nullptr;
        int n_out = 1;

        if (!distinct_inputs) {
            n0 = lw.attn_norm; oh0 = p_attn_in_h[0]; n_out = 1;
        } else if (v.is_global && !use_prior) {
            n0 = lw.q_in_norm; n1 = lw.k_in_norm; n2 = lw.v_in_norm;
            oh0 = p_attn_in_h[0]; oh1 = p_attn_in_h[1]; oh2 = p_attn_in_h[2];
            n_out = 3;
        } else if (v.is_global) {
            o0 = p_attn_in[0]; o1 = p_attn_in[1]; o2 = p_attn_in[2]; n_out = 3;
        } else {
            o0 = p_mlp_in; n_out = 1;
        }

        launch_fused_depth_norm(
            p_hidden, is_block_start ? p_partial : nullptr, p_blocks, block_count,
            l > 0 ? mw.attn_queries[l - 1] : nullptr,
            n0, n1, n2, o0, o1, o2, oh0, oh1, oh2, n_out, b_i32, stream);

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            const float* cp_q[3] = {
                mw.cross_pass_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc) * HIDDEN,
                mw.cross_pass_kv_queries + (2 * loc + 1) * HIDDEN,
            };
            const __nv_bfloat16* pnorms[3] = {
                v.is_global ? lw.q_in_norm : lw.attn_norm,
                v.is_global ? lw.k_in_norm : lw.attn_norm,
                v.is_global ? lw.v_in_norm : lw.attn_norm,
            };
            for (int cs = 0; cs < 3; ++cs) {
                const float* x_in = v.is_global ? p_attn_in[cs] : p_mlp_in;
                const LoraCtrlHook ch = lora_ctrl_hook(&lrm, l, cs, 1);
                launch_prefill_controller_one(
                    x_in, p_saved, p_prior_last, cp_q[cs], lw.ctrl[cs], pnorms[cs],
                    nullptr, p_attn_in_h[cs], p_ctrl_msg, p_ctrl_cat_h, p_ctrl_d, p_ctrl_d_h,
                    p_ctrl_f, p_ctrl_g, p_ctrl_w_f16, b_i32, stream, lrm.active ? &ch : nullptr);
            }
        }

        const __half* in_qh = p_attn_in_h[0];
        const __half* in_kh = distinct_inputs ? p_attn_in_h[1] : p_attn_in_h[0];
        const __half* in_vh = distinct_inputs ? p_attn_in_h[2] : p_attn_in_h[0];
        launch_prefill_gemm_h(lw.w_qrgs, in_qh, p_qrgs, p_w_f16, b_i32, stream);
        launch_prefill_gemm_h(lw.w_k, in_kh, p_k_proj, p_w_f16, b_i32, stream);
        launch_prefill_gemm_h(lw.w_v, in_vh, p_v_proj, p_w_f16, b_i32, stream);
        lora_attn_in(lrm, l, v.is_global, in_qh, in_kh, in_vh, true, p_qrgs, p_k_proj, p_v_proj, nullptr, b_i32);

        if (v.is_global) {
            for (int ci = 0; ci < num_chunks; ++ci) {
                const size_t off = offsets[ci];
                const int len = static_cast<int>(chunks[ci].chunk_len);
                const int sid = chunks[ci].slot_id;
                const size_t kv_ring_off = static_cast<size_t>(sid) * SCONV_RING_SLOTS * KV_DIM;
                const int32_t* slot_pt = (kv_pool.total_pages > 0)
                    ? (d_page_table + static_cast<size_t>(sid) * MAX_KV_PAGES) : nullptr;
                const LoraRowMap crm = lora_row_map(nullptr, nullptr, sid, chunk_lora[ci]);
                launch_prefill_global_sconv_prep_store(
                    p_qrgs + off * QRGS_OUT_DIM, p_k_proj + off * KV_DIM, p_v_proj + off * KV_DIM,
                    in_kh + off * HIDDEN, in_vh + off * HIDDEN,
                    lw.k_sconv_w, lw.v_sconv_w, lw.k_sconv_proj, lw.v_sconv_proj,
                    k_ring[vi] + kv_ring_off, v_ring[vi] + kv_ring_off, lw.q_clip_scale, lw.rel_clip_scale,
                    k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                    kv_format, kv_cap[vi], p_ctrl_d, p_w_f16, len, &p_pos_vec[pos_base[ci]], stream, slot_pt,
                    &crm, &lora_layers[l].attn[3], &lora_layers[l].attn[4], qbox_pages[vi]);
                launch_prefill_flash_attn_tc(
                    p_qrgs + off * QRGS_OUT_DIM, lw.rel_logits_proj, k_cache[vi], v_cache[vi], k_scale[vi], v_scale[vi],
                    kv_format, p_attn_gated_h + off * Q_DIM, kv_cap[vi], 0, len, &p_pos_vec[pos_base[ci]], stream, slot_pt);
            }
        } else {
            for (int ci = 0; ci < num_chunks; ++ci) {
                const size_t base_off = offsets[ci];
                const uint32_t clen = chunks[ci].chunk_len;
                const int sid = chunks[ci].slot_id;
                const size_t kv_ring_off = static_cast<size_t>(sid) * SCONV_RING_SLOTS * KV_DIM;
                __nv_bfloat16* kc_loc = static_cast<__nv_bfloat16*>(k_cache[vi]) + static_cast<size_t>(sid) * kv_cap[vi] * KV_DIM;
                __nv_bfloat16* vc_loc = static_cast<__nv_bfloat16*>(v_cache[vi]) + static_cast<size_t>(sid) * kv_cap[vi] * KV_DIM;
                int sub_idx = 0;
                for (uint32_t off_u32 = 0; off_u32 < clen; ++sub_idx) {
                    const uint32_t sub_b = std::min(PREFILL_LOCAL_ATTN_SUB, clen - off_u32);
                    const size_t off = base_off + off_u32;
                    const int32_t* d_pos_sub = &p_pos_vec[pos_base[ci] + sub_idx];
                    float* qrgs_sub = p_qrgs + off * QRGS_OUT_DIM;
                    float* k_sub = p_k_proj + off * KV_DIM;
                    float* v_sub = p_v_proj + off * KV_DIM;
                    launch_prefill_local_sconv_prep_store(
                        qrgs_sub, k_sub, v_sub, lw.k_sconv_w, lw.v_sconv_w,
                        k_ring[vi] + kv_ring_off, v_ring[vi] + kv_ring_off, lw.q_clip_scale, lw.rel_clip_scale,
                        kc_loc, vc_loc, kv_cap[vi], static_cast<int>(sub_b), d_pos_sub, stream);
                    launch_prefill_flash_attn_tc(
                        qrgs_sub, lw.rel_logits_proj, kc_loc, vc_loc, nullptr, nullptr,
                        KVFormat::BF16, p_attn_gated_h + off * Q_DIM,
                        kv_cap[vi], SWA_WINDOW, static_cast<int>(sub_b), d_pos_sub, stream, nullptr);
                    off_u32 += sub_b;
                }
            }
        }

        launch_prefill_gemm_h(lw.w_o, p_attn_gated_h, p_o_proj, p_w_f16, b_i32, stream);
        lora_o(lrm, l, p_attn_gated_h, true, p_o_proj, b_i32);

        const bool is_boundary = (l % BLOCK_LAYERS == 0);
        const AblationSlice attn_abl = ablation_slice(lm, false, vi);
        for (int ci = 0; ci < num_chunks; ++ci) {
            const size_t off = offsets[ci];
            const int len = static_cast<int>(chunks[ci].chunk_len);
            const size_t h_ring_off = static_cast<size_t>(chunks[ci].slot_id) * SCONV_RING_SLOTS * HIDDEN;
            launch_prefill_sconv_post_res(
                p_o_proj + off * HIDDEN, 0, lw.attn_sconv_w, attn_ring[vi] + h_ring_off,
                p_hidden + off * HIDDEN, p_residual + off * HIDDEN, nullptr,
                p_blocks + off * 4 * HIDDEN, p_partial + off * HIDDEN,
                block_count, is_boundary ? 1 : 0, len, &p_pos_vec[pos_base[ci]],
                attn_abl.r, attn_abl.d, attn_abl.p, stream);
        }
        if (is_boundary) block_count += 1;

        launch_fused_depth_norm(
            p_residual, nullptr, p_blocks, block_count, mw.mlp_queries[l],
            use_prior ? nullptr : lw.mlp_norm, nullptr, nullptr,
            use_prior ? p_mlp_in : nullptr, nullptr, nullptr,
            use_prior ? nullptr : p_mlp_normed_h, nullptr, nullptr,
            1, b_i32, stream);

        if (use_prior) {
            const size_t loc = static_cast<size_t>(l - LOOP_START);
            const LoraCtrlHook ch3 = lora_ctrl_hook(&lrm, l, 3, 1);
            launch_prefill_controller_one(
                p_mlp_in, p_saved, p_prior_last, mw.cross_pass_queries + (2 * loc + 1) * HIDDEN,
                lw.ctrl[3], lw.mlp_norm, nullptr, p_mlp_normed_h,
                p_ctrl_msg, p_ctrl_cat_h, p_ctrl_d, p_ctrl_d_h, p_ctrl_f, p_ctrl_g, p_ctrl_w_f16,
                b_i32, stream, lrm.active ? &ch3 : nullptr);
        }

        LinearWeight router_lw{};
        if (mw.mode == QuantMode::NVFP4) {
            router_lw = lw.router_nvfp4;
        } else {
            router_lw.kind = WeightKind::BF16;
            router_lw.rows = NUM_EXPERTS;
            router_lw.cols = HIDDEN;
            router_lw.data = lw.router_w;
        }
        launch_prefill_gemm_h(router_lw, p_mlp_normed_h, p_router_logits, p_w_f16, b_i32, stream);
        launch_prefill_route_and_sort(
            p_router_logits, lw.router_bias, p_route_ids, p_route_w,
            p_exp_offsets, p_sorted_tok, p_sorted_slot, p_sorted_w, b_i32, stream);
        launch_prefill_moe_gate_up_h(lw.w13, p_mlp_normed_h, p_exp_offsets, p_sorted_tok, p_sorted_slot, p_moe_act_h, b_i32, stream);
        launch_prefill_moe_down_h(lw.w2, p_moe_act_h, p_exp_offsets, p_sorted_tok, p_sorted_slot, p_sorted_w, p_moe_slot_out, b_i32, stream);

        if (vi == 17 || vi == 29) {
            const AblationSlice mlp_abl = ablation_slice(lm, true, vi);
            for (int ci = 0; ci < num_chunks; ++ci) {
                const size_t off = offsets[ci];
                const int len = static_cast<int>(chunks[ci].chunk_len);
                const size_t h_ring_off = static_cast<size_t>(chunks[ci].slot_id) * SCONV_RING_SLOTS * HIDDEN;
                launch_prefill_sconv_post_res(
                    p_moe_slot_out + off * HIDDEN, 0, lw.mlp_sconv_w, mlp_ring[vi] + h_ring_off,
                    p_residual + off * HIDDEN, p_hidden + off * HIDDEN, nullptr,
                    nullptr, nullptr, 0, 0, len, &p_pos_vec[pos_base[ci]], mlp_abl.r, mlp_abl.d, mlp_abl.p, stream);
            }
            prev_mlp_pending = false;
        } else {
            prev_mlp_pending = true;
        }
    }

    const LayerWeights& last_lw = mw.layers[schedule[NUM_VISITS - 1].physical_layer];
    const AblationSlice last_mlp_abl = ablation_slice(lm, true, NUM_VISITS - 1);
    for (int ci = 0; ci < num_chunks; ++ci) {
        const size_t off = offsets[ci];
        const int len = static_cast<int>(chunks[ci].chunk_len);
        const size_t h_ring_off = static_cast<size_t>(chunks[ci].slot_id) * SCONV_RING_SLOTS * HIDDEN;
        launch_prefill_sconv_post_res(
            p_moe_slot_out + off * HIDDEN, 0, last_lw.mlp_sconv_w, mlp_ring[NUM_VISITS - 1] + h_ring_off,
            p_residual + off * HIDDEN, p_hidden + off * HIDDEN, nullptr,
            nullptr, nullptr, 0, 0, len, &p_pos_vec[pos_base[ci]], last_mlp_abl.r, last_mlp_abl.d, last_mlp_abl.p, stream);
    }
    launch_fused_depth_norm(
        p_hidden, nullptr, p_blocks, block_count, mw.output_query,
        mw.final_norm, nullptr, nullptr, p_mlp_normed, nullptr, nullptr,
        nullptr, nullptr, nullptr, 1, b_i32, stream);

    // Gather final-token hidden states BEFORE DSpark commit overwrites p_attn_in_h[0] (which aliases p_mlp_normed!)
    int final_chunks[MAX_BATCH_SLOTS];
    int n_final = 0;
    bool any_stoch = false;
    BatchStepH2D& h2d = h_batch_h2d[0];
    std::memset(h2d.sample_cfgs, 0, sizeof(h2d.sample_cfgs));
    for (int ci = 0; ci < num_chunks; ++ci) {
        if (!chunks[ci].is_final) continue;
        const auto& c = chunks[ci];
        const size_t last_idx = static_cast<size_t>(offsets[ci] + c.chunk_len - 1u);
        CUDA_CHECK(cudaMemcpyAsync(
            mlp_normed + static_cast<size_t>(n_final) * HIDDEN,
            p_mlp_normed + last_idx * HIDDEN,
            static_cast<size_t>(HIDDEN) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        const float inv_t = (c.sample.temperature >= 1e-4f) ? (1.0f / c.sample.temperature) : 0.0f;
        if (inv_t > 0.0f) any_stoch = true;
        h2d.sample_cfgs[c.slot_id] = {inv_t, c.sample.top_p, c.sample.top_k, 0u, c.sample.seed};
        h2d.tok_meta[n_final] = {c.slot_id, static_cast<int32_t>(c.start_pos + c.chunk_len - 1u), 0, n_final};
        final_chunks[n_final++] = ci;
    }

    if (any_ds) {
        launch_prefill_copy_taps(p_mlp_normed, p_taps, 3, b_i32, stream);
        for (int ci = 0; ci < num_chunks; ++ci) {
            if (!chunk_ds[ci]) continue;
            const int sid = chunks[ci].slot_id;
            const int len = static_cast<int>(chunks[ci].chunk_len);
            const size_t h_ring_off = static_cast<size_t>(sid) * SCONV_RING_SLOTS * HIDDEN;
            void* dsk[MTP_LAYERS];
            void* dsv[MTP_LAYERS];
            for (int ml = 0; ml < MTP_LAYERS; ++ml) {
                if (is_mtp_local_layer(ml)) {
                    dsk[ml] = static_cast<__nv_bfloat16*>(ds_k_cache[ml]) + static_cast<size_t>(sid) * ds_kv_cap[ml] * KV_DIM;
                    dsv[ml] = static_cast<__nv_bfloat16*>(ds_v_cache[ml]) + static_cast<size_t>(sid) * ds_kv_cap[ml] * KV_DIM;
                } else {
                    dsk[ml] = ds_k_cache[ml];
                    dsv[ml] = ds_v_cache[ml];
                }
            }
            const int32_t* slot_pt = (kv_pool.total_pages > 0)
                ? (d_page_table + static_cast<size_t>(sid) * MAX_KV_PAGES) : nullptr;
            const int32_t* ds_pt = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max)) ? slot_pt : nullptr;
            launch_prefill_dspark_commit(
                mw.dspark, p_taps, dsk, dsv, ds_k_scale, ds_v_scale, ds_kv_cap,
                kv_format, ds_f_ring + h_ring_off, p_attn_in_h[0], p_qrgs, p_w_f16,
                len, &p_pos_vec[pos_base[ci]], stream, ds_pt, b_i32, static_cast<int>(offsets[ci]));
        }
    }

    if (n_final == 0) return;

    h2d.sample_cfgs[0].pad = any_stoch ? 1u : 0u;
    CUDA_CHECK(cudaMemcpyAsync(d_batch_h2d, &h2d, sizeof(BatchStepH2D), cudaMemcpyHostToDevice, stream));
    launch_lm_head_argmax(
        mw.unembed, mlp_normed, d_next_tokens, lm_logits, lm_blk_val, lm_blk_idx,
        d_sample_cfgs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        mw.dspark.draft_vocab_size, n_final, stream, d_tok_meta);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (out_first_tokens) {
        for (int fi = 0; fi < n_final; ++fi) {
            out_first_tokens[final_chunks[fi]] = h_batch_d2h->next_tokens[fi];
        }
    }
}

SingleAdaptiveStepOut Engine::step_single_adaptive_slot0(
    int32_t pos, int32_t anchor, uint32_t max_rem,
    const SampleParams& sp, PromptLookupIndex* lookup,
    bool* draft_in_flight, bool* sample_cfg_uploaded) {
    select_graph_variant(slot_uses_lora(0));
    SingleAdaptiveStepOut out{};
    if (kv_pager.is_active()) kv_pager.pin_slots(1u);
    struct Slot0PinGuard {
        KvPager* p;
        ~Slot0PinGuard() { if (p && p->is_active()) p->unpin_all(); }
    } pin_guard{&kv_pager};
    const bool ok_kv = ensure_slot_kv_written(
        0,
        std::min<uint32_t>(static_cast<uint32_t>(pos) + MTP_BLOCK_SIZE + 8u, context_tokens_max),
        static_cast<uint32_t>(pos));
    SQUID_ASSERT(ok_kv);
    if (kv_pager.is_active()) {
        const uint32_t sp = static_cast<uint32_t>(pos) / static_cast<uint32_t>(KV_PAGE_SIZE);
        const uint32_t ep = (static_cast<uint32_t>(pos) + static_cast<uint32_t>(MTP_BLOCK_SIZE) + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
        kv_pager.mark_dirty_range(0, sp, ep);
    }

    if (!*sample_cfg_uploaded) {
        const float inv_t = (sp.temperature >= 1e-4f) ? (1.0f / sp.temperature) : 0.0f;
        const SampleConfig cfg_h{inv_t, sp.top_p, sp.top_k, 0u, sp.seed};
        CUDA_CHECK(cudaMemcpyAsync(d_sample_cfg, &cfg_h, sizeof(SampleConfig), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_pos, &pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_anchor, &anchor, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        ensure_adaptive_graphs();
        *sample_cfg_uploaded = true;
    }

    bool lookup_hit = false;
    if (use_prompt_lookup && lookup != nullptr && lookup->match(h_lookup_draft->tokens)) {
        lookup_hit = true;
        CUDA_CHECK(cudaMemcpyAsync(d_lookup_draft, h_lookup_draft, sizeof(LookupDraft), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaGraphLaunch(verify_b8_graph_exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        *draft_in_flight = false;
    }
    if (!lookup_hit) {
        if (!*draft_in_flight) {
            CUDA_CHECK(cudaGraphLaunch(draft_graph_exec, stream));
        }
        CUDA_CHECK(adaptive_graph_launch(adaptive_graph, stream));
        CUDA_CHECK(cudaEventRecord(done_event, stream));
        const bool next_draft = (max_rem > 1) && (static_cast<uint32_t>(pos) + 2u * MTP_BLOCK_SIZE < context_tokens_max);
        // Ensure pages for the speculative next draft won't exceed allocated pages before launching it
        if (next_draft && ensure_slot_kv_written(
                0,
                std::min<uint32_t>(static_cast<uint32_t>(pos) + 2u * MTP_BLOCK_SIZE + 8u, context_tokens_max),
                static_cast<uint32_t>(pos))) {
            if (kv_pager.is_active()) {
                const uint32_t sp = static_cast<uint32_t>(pos) / static_cast<uint32_t>(KV_PAGE_SIZE);
                const uint32_t ep = (static_cast<uint32_t>(pos) + 2u * static_cast<uint32_t>(MTP_BLOCK_SIZE) + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
                kv_pager.mark_dirty_range(0, sp, ep);
            }
            CUDA_CHECK(cudaGraphLaunch(draft_graph_exec, stream));
            *draft_in_flight = true;
        } else {
            *draft_in_flight = false;
        }
        CUDA_CHECK(cudaEventSynchronize(done_event));
    }

    const int32_t n_acc_i32 = h_decode_result->accepted_count;
    const int32_t chosen_w = lookup_hit ? MTP_BLOCK_SIZE : h_decode_result->verify_width;
    SQUID_ASSERT(n_acc_i32 >= 1 && n_acc_i32 <= chosen_w);
    out.count = static_cast<uint32_t>(n_acc_i32);
    out.drafts = static_cast<uint32_t>(chosen_w - 1);
    out.accepted = static_cast<uint32_t>(n_acc_i32 - 1);
    out.used_lookup = lookup_hit;
    for (uint32_t i = 0; i < out.count; ++i) out.tokens[i] = h_decode_result->tokens[i];
    return out;
}

void Engine::sync_stream_for_batch() {
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void Engine::step_batch_decode(
    const BatchSlotStepIn* slots, int num_seqs, bool commit_dspark_when_k0, BatchSlotStepOut* out) {
    {
        bool any = false;
        for (int i = 0; i < num_seqs; ++i) any = any || slot_uses_lora(slots[i].slot_id);
        select_graph_variant(any);
    }
    SQUID_ASSERT(num_seqs >= 1 && num_seqs <= static_cast<int>(max_batch_slots));
    const ModelWeights& mw = model->mw;

    int32_t total_B = 0;
    int32_t max_w = 1;
    int32_t max_end = 0;
    bool any_spec = false;
    bool any_stochastic = false;
    bool any_ds_commit = false;

    BatchStepH2D& h2d = h_batch_h2d[0];
    std::memset(h2d.sample_cfgs, 0, sizeof(h2d.sample_cfgs));

    struct PagerPinGuard {
        KvPager* p;
        ~PagerPinGuard() { if (p && p->is_active()) p->unpin_all(); }
    } pin_guard{&kv_pager};
    if (kv_pager.is_active()) {
        uint32_t mask = 0;
        for (int si = 0; si < num_seqs; ++si) mask |= (1u << slots[si].slot_id);
        kv_pager.pin_slots(mask);
    }

    for (int si = 0; si < num_seqs; ++si) {
        const auto& s = slots[si];
        const int32_t w = static_cast<int32_t>(1u + s.drafts_k);
        SQUID_ASSERT(total_B + w <= MTP_BLOCK_SIZE);
        const bool ok_kv = ensure_slot_kv_written(
            s.slot_id,
            std::min<uint32_t>(static_cast<uint32_t>(s.pos + w) + 8u, context_tokens_max),
            static_cast<uint32_t>(s.pos));
        SQUID_ASSERT(ok_kv);
        if (kv_pager.is_active()) {
            const uint32_t sp = static_cast<uint32_t>(s.pos) / static_cast<uint32_t>(KV_PAGE_SIZE);
            const uint32_t ep = (static_cast<uint32_t>(s.pos + w) + static_cast<uint32_t>(KV_PAGE_SIZE) - 1u) / static_cast<uint32_t>(KV_PAGE_SIZE);
            kv_pager.mark_dirty_range(s.slot_id, sp, ep);
        }

        if (s.drafts_k > 0) any_spec = true;
        if (w > max_w) max_w = w;
        if (s.pos + w > max_end) max_end = s.pos + w;
        const float inv_t = (s.sample.temperature >= 1e-4f) ? (1.0f / s.sample.temperature) : 0.0f;
        if (inv_t > 0.0f) any_stochastic = true;
        if (s.use_mtp && mw.dspark.loaded && static_cast<uint32_t>(s.slot_id) < max_dspark_slots) {
            any_ds_commit = true;
        }

        h2d.sample_cfgs[s.slot_id] = {inv_t, s.sample.top_p, s.sample.top_k, 0u, s.sample.seed};
        h2d.slot_pos[s.slot_id] = s.pos;
        h2d.slot_anchor[s.slot_id] = s.anchor;
        h2d.seq_meta[si] = {s.slot_id, s.pos, total_B, w};
        for (int32_t j = 0; j < w; ++j) {
            h2d.tok_meta[total_B + j] = {s.slot_id, s.pos + j, j, si};
            h2d.tokens[total_B + j] = (j == 0) ? s.anchor : 0;
        }
        total_B += w;
    }
    h2d.sample_cfgs[0].pad = any_stochastic ? 1u : 0u;

    CUDA_CHECK(cudaMemcpyAsync(d_batch_h2d, &h2d, sizeof(BatchStepH2D), cudaMemcpyHostToDevice, stream));

    const int32_t ctx_bucket = (max_end <= 256) ? 0 : (max_end <= REL_EXTENT) ? 1 : 2;

    if (any_spec) {
        // Pack drafting topology into a 64-bit signature so draft + assemble + verify target run in ONE CUDA Graph!
        uint64_t draft_sig = 0;
        int d_cnt = 0;
        for (int si = 0; si < num_seqs; ++si) {
            const auto& s = slots[si];
            if (s.drafts_k == 0) continue;
            SQUID_ASSERT(static_cast<uint32_t>(s.slot_id) < max_dspark_slots);
            SQUID_ASSERT(d_cnt < MAX_DSPARK_SLOTS);
            const uint64_t b_off = static_cast<uint64_t>(h2d.seq_meta[si].batch_off) & 15ull;
            const uint64_t entry = (static_cast<uint64_t>(s.slot_id) << 8) |
                                   (static_cast<uint64_t>(s.drafts_k) << 4) | b_off;
            draft_sig |= (entry << (12 * d_cnt));
            ++d_cnt;
        }
        draft_sig |= (static_cast<uint64_t>(d_cnt) << 56);

        cudaGraphExec_t exec = get_or_capture_batch_graph(
            total_B, num_seqs, max_w, /*commit_dspark=*/true, /*is_verify=*/true, ctx_bucket, draft_sig, slots);
        if (exec) {
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        } else {
            const __half* ds_ks_const[MTP_LAYERS] = {ds_k_scale[0], ds_k_scale[1], ds_k_scale[2]};
            const __half* ds_vs_const[MTP_LAYERS] = {ds_v_scale[0], ds_v_scale[1], ds_v_scale[2]};
            const uint64_t vd = static_cast<uint64_t>(mw.dspark.draft_vocab_size);
            const bool ds_paged = (kv_pool.total_pages > 0 && ds_kv_cap[1] == static_cast<int>(context_tokens_max));
            DsparkSlotDraftDesc descs[MAX_DSPARK_SLOTS]{};
            int n_draft = 0;
            for (int si = 0; si < num_seqs; ++si) {
                const auto& s = slots[si];
                if (s.drafts_k == 0) continue;
                auto& d = descs[n_draft++];
                d.d_anchor_token = d_slot_anchor + s.slot_id;
                d.d_pos = d_slot_pos + s.slot_id;
                d.num_drafts = static_cast<int>(s.drafts_k);
                for (int ml = 0; ml < MTP_LAYERS; ++ml) {
                    if (is_mtp_local_layer(ml)) {
                        d.ctx_k[ml] = static_cast<__nv_bfloat16*>(ds_k_cache[ml]) + static_cast<size_t>(s.slot_id) * ds_kv_cap[ml] * KV_DIM;
                        d.ctx_v[ml] = static_cast<__nv_bfloat16*>(ds_v_cache[ml]) + static_cast<size_t>(s.slot_id) * ds_kv_cap[ml] * KV_DIM;
                    } else {
                        d.ctx_k[ml] = ds_k_cache[ml];
                        d.ctx_v[ml] = ds_v_cache[ml];
                    }
                }
                const int32_t b_off = h2d.seq_meta[si].batch_off;
                d.ds_page_table = ds_paged ? (d_page_table + static_cast<size_t>(s.slot_id) * MAX_KV_PAGES) : nullptr;
                d.f_ring = ds_f_ring + static_cast<size_t>(s.slot_id) * SCONV_RING_SLOTS * HIDDEN;
                d.out_draft_tokens = d_slot_drafts + static_cast<size_t>(s.slot_id) * MTP_MAX_DRAFTS;
                d.sample_cfg = d_sample_cfgs + s.slot_id;
                d.out_draft_probs = d_draft_probs + static_cast<size_t>(b_off) * vd;
                d.out_draft_q_sel = d_draft_q_sel + b_off;
            }
            if (n_draft >= 2 && mw.dspark.layers[0].w_qkv.kind == WeightKind::NVFP4 && mw.dspark.unembed_draft.kind == WeightKind::NVFP4) {
                launch_dspark_draft_batched(
                    mw, descs, n_draft, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
                    split_buf, ds_ws, d_draft_is_delta, stream);
            } else {
                for (int di = 0; di < n_draft; ++di) {
                    const auto& d = descs[di];
                    void* dsk[MTP_LAYERS] = {d.ctx_k[0], d.ctx_k[1], d.ctx_k[2]};
                    void* dsv[MTP_LAYERS] = {d.ctx_v[0], d.ctx_v[1], d.ctx_v[2]};
                    launch_dspark_draft(
                        mw, d.d_anchor_token, d.d_pos, d.num_drafts,
                        dsk, dsv, ds_ks_const, ds_vs_const, ds_kv_cap, kv_format,
                        split_buf, d.f_ring, ds_ws, d.out_draft_tokens, nullptr, 0.0f,
                        d.sample_cfg, d.out_draft_probs, d.out_draft_q_sel, d_draft_is_delta,
                        stream, d.ds_page_table);
                }
            }
            launch_assemble_batched_verify_tokens(
                d_seq_meta, num_seqs, d_slot_anchor, d_slot_drafts, d_tokens, d_batch_draft_tokens, stream);
            record_batched_target_forward(total_B, num_seqs, max_w, true, true, true, ctx_bucket);
        }

        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int si = 0; si < num_seqs; ++si) {
            const int32_t b_off = h2d.seq_meta[si].batch_off;
            const int32_t w = h2d.seq_meta[si].width;
            BatchSlotStepOut& res = out[si];
            res.count = 0;
            res.drafts = static_cast<uint32_t>(w - 1);
            res.accepted = 0;
            bool all_ok = true;
            for (int32_t j = 0; j < w - 1; ++j) {
                const int32_t tp = h_batch_d2h->next_tokens[b_off + j];
                res.tokens[res.count++] = tp;
                if (tp != h_batch_d2h->draft_tokens[b_off + j]) {
                    all_ok = false;
                    break;
                }
                res.accepted += 1;
            }
            if (all_ok) {
                res.tokens[res.count++] = h_batch_d2h->next_tokens[b_off + w - 1];
            }
        }
        return;
    }

    // Pure continuous batching step (all drafts_k == 0, total_B == num_seqs, max_w == 1)
    const bool commit_ds = commit_dspark_when_k0 && any_ds_commit;
    cudaGraphExec_t exec = get_or_capture_batch_graph(total_B, num_seqs, 1, commit_ds, /*is_verify=*/false, ctx_bucket);
    if (exec) {
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
    } else {
        record_batched_target_forward(total_B, num_seqs, 1, commit_ds, true, false, ctx_bucket);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int si = 0; si < num_seqs; ++si) {
        out[si].tokens[0] = h_batch_d2h->next_tokens[si];
        out[si].count = 1;
        out[si].drafts = 0;
        out[si].accepted = 0;
    }
}


// --- Runtime LoRA adapters -------------------------------------------------------------------

std::mutex& lora_slots_mutex() {
    static std::mutex mu;
    return mu;
}

namespace {

void lora_set_dims(LoraModule& m, int K, int N, std::initializer_list<int> seg_ends) {
    m.K = K;
    m.N = N;
    m.nseg = static_cast<int>(seg_ends.size());
    int i = 0;
    for (int e : seg_ends) m.seg_end[i++] = e;
}

template <class Fn>
void for_each_lora_module(LoraLayerModules (&layers)[NUM_LAYERS], Fn&& fn) {
    for (int l = 0; l < NUM_LAYERS; ++l) {
        LoraLayerModules& lm = layers[l];
        for (auto& m : lm.attn) fn(l, m);
        fn(l, lm.o);
        for (int s = 0; s < 4; ++s) {
            fn(l, lm.ctrl_down[s]);
            fn(l, lm.ctrl_forget[s]);
            fn(l, lm.ctrl_gain[s]);
        }
    }
}

size_t align256(size_t x) { return (x + 255) & ~size_t(255); }
} // namespace

uint64_t Engine::lora_vram_bytes_for(int max_adapters, int max_rank) {
    if (max_adapters <= 0 || max_adapters > LORA_MAX_ADAPTERS ||
        max_rank <= 0 || max_rank > 64 || (max_rank % 8) != 0) {
        return 0ULL;
    }
    const int R = max_rank <= 8 ? 8 : max_rank <= 16 ? 16 : max_rank <= 32 ? 32 : 64;
    LoraLayerModules tmp_layers[NUM_LAYERS]{};
    for (int l = 0; l < NUM_LAYERS; ++l) {
        LoraLayerModules& lm = tmp_layers[l];
        lora_set_dims(lm.attn[0], HIDDEN, QRGS_OUT_DIM, {Q_DIM, Q_DIM + R_DIM, 2 * Q_DIM + R_DIM, QRGS_OUT_DIM});
        lora_set_dims(lm.attn[1], HIDDEN, KV_DIM, {KV_DIM});
        lora_set_dims(lm.attn[2], HIDDEN, KV_DIM, {KV_DIM});
        if (is_global_layer(l)) {
            lora_set_dims(lm.attn[3], HIDDEN, NUM_KV_HEADS * CONV_TAPS, {NUM_KV_HEADS * CONV_TAPS});
            lora_set_dims(lm.attn[4], HIDDEN, NUM_KV_HEADS * CONV_TAPS, {NUM_KV_HEADS * CONV_TAPS});
        }
        lora_set_dims(lm.o, Q_DIM, HIDDEN, {HIDDEN});
        if (l >= LOOP_START && l < LOOP_END) {
            for (int s = 0; s < 4; ++s) {
                lora_set_dims(lm.ctrl_down[s], 2 * HIDDEN, GATE_RANK, {GATE_RANK});
                lora_set_dims(lm.ctrl_forget[s], GATE_RANK, HIDDEN, {HIDDEN});
                lora_set_dims(lm.ctrl_gain[s], GATE_RANK, HIDDEN, {HIDDEN});
            }
        }
    }
    size_t total = 0;
    for_each_lora_module(tmp_layers, [&](int, LoraModule& m) {
        if (m.K == 0) return;
        total += align256(static_cast<size_t>(max_adapters) * m.nseg * R * m.K * 2);
        total += align256(static_cast<size_t>(max_adapters) * m.N * R * 2);
    });
    const size_t tmp_floats = static_cast<size_t>(LORA_MAX_JOBS) * PREFILL_BATCH_MAX * LORA_MAX_SEGS * R;
    const size_t extra = align256(tmp_floats * 4) + align256(PREFILL_BATCH_MAX * 4) + align256(MAX_BATCH_SLOTS * 4) +
                         align256(LORA_MAX_ADAPTERS * 4) + align256(MTP_BLOCK_SIZE * 64 * 4) +
                         2 * align256(3 * MTP_BLOCK_SIZE * HIDDEN * 4);
    return static_cast<uint64_t>(total + extra);
}

bool Engine::init_lora(int max_adapters, int max_rank, std::string* err) {
    SQUID_ASSERT(model != nullptr && lora_max == 0);
    if (max_adapters <= 0) return true;
    if (max_adapters > LORA_MAX_ADAPTERS) { *err = "--max-loras is at most 8"; return false; }
    if (max_rank <= 0 || max_rank > 64 || (max_rank % 8) != 0) { *err = "--max-lora-rank must be 8..64 and a multiple of 8"; return false; }
    if (model->mw.mode != QuantMode::NVFP4) { *err = "LoRA adapters need --mode nvfp4"; return false; }
    // The kernels are specialised for power-of-two ranks; smaller adapters are zero-padded to R.
    const int R = max_rank <= 8 ? 8 : max_rank <= 16 ? 16 : max_rank <= 32 ? 32 : 64;
    for (int l = 0; l < NUM_LAYERS; ++l) {
        LoraLayerModules& lm = lora_layers[l];
        lora_set_dims(lm.attn[0], HIDDEN, QRGS_OUT_DIM, {Q_DIM, Q_DIM + R_DIM, 2 * Q_DIM + R_DIM, QRGS_OUT_DIM});
        lora_set_dims(lm.attn[1], HIDDEN, KV_DIM, {KV_DIM});
        lora_set_dims(lm.attn[2], HIDDEN, KV_DIM, {KV_DIM});
        if (is_global_layer(l)) {
            lora_set_dims(lm.attn[3], HIDDEN, NUM_KV_HEADS * CONV_TAPS, {NUM_KV_HEADS * CONV_TAPS});
            lora_set_dims(lm.attn[4], HIDDEN, NUM_KV_HEADS * CONV_TAPS, {NUM_KV_HEADS * CONV_TAPS});
        }
        lora_set_dims(lm.o, Q_DIM, HIDDEN, {HIDDEN});
        if (l >= LOOP_START && l < LOOP_END) {
            for (int s = 0; s < 4; ++s) {
                if (model->mw.layers[l].ctrl[s].down_nvfp4.data == nullptr) { *err = "LoRA needs NVFP4 controllers"; return false; }
                lora_set_dims(lm.ctrl_down[s], 2 * HIDDEN, GATE_RANK, {GATE_RANK});
                lora_set_dims(lm.ctrl_forget[s], GATE_RANK, HIDDEN, {HIDDEN});
                lora_set_dims(lm.ctrl_gain[s], GATE_RANK, HIDDEN, {HIDDEN});
            }
        }
    }
    size_t total = 0;
    for_each_lora_module(lora_layers, [&](int, LoraModule& m) {
        if (m.K == 0) return;
        total += align256(static_cast<size_t>(max_adapters) * m.nseg * R * m.K * 2);
        total += align256(static_cast<size_t>(max_adapters) * m.N * R * 2);
    });
    const size_t tmp_floats = static_cast<size_t>(LORA_MAX_JOBS) * PREFILL_BATCH_MAX * LORA_MAX_SEGS * R;
    const size_t extra = align256(tmp_floats * 4) + align256(PREFILL_BATCH_MAX * 4) + align256(MAX_BATCH_SLOTS * 4) +
                         align256(LORA_MAX_ADAPTERS * 4) + align256(MTP_BLOCK_SIZE * 64 * 4) +
                         2 * align256(3 * MTP_BLOCK_SIZE * HIDDEN * 4);
    if (!check_device_memory(model->arena.capacity_bytes + arena.capacity_bytes, total + extra)) {
        *err = "not enough GPU memory for LoRA adapters";
        return false;
    }
    if (cudaMalloc(&lora_arena, total + extra) != cudaSuccess) {
        (void)cudaGetLastError();
        *err = "not enough GPU memory for LoRA adapters";
        return false;
    }
    lora_arena_bytes = total + extra;
    CUDA_CHECK(cudaMemset(lora_arena, 0, lora_arena_bytes));
    uint8_t* p = static_cast<uint8_t*>(lora_arena);
    for_each_lora_module(lora_layers, [&](int, LoraModule& m) {
        if (m.K == 0) return;
        m.A = reinterpret_cast<__nv_bfloat16*>(p);
        p += align256(static_cast<size_t>(max_adapters) * m.nseg * R * m.K * 2);
        m.B = reinterpret_cast<__nv_bfloat16*>(p);
        p += align256(static_cast<size_t>(max_adapters) * m.N * R * 2);
    });
    d_lora_tmp = reinterpret_cast<float*>(p); p += align256(tmp_floats * 4);
    d_lora_row_slot = reinterpret_cast<int32_t*>(p); p += align256(PREFILL_BATCH_MAX * 4);
    d_slot_adapter = reinterpret_cast<int32_t*>(p); p += align256(MAX_BATCH_SLOTS * 4);
    d_lora_scale = reinterpret_cast<float*>(p); p += align256(LORA_MAX_ADAPTERS * 4);
    d_lora_dyn = reinterpret_cast<float*>(p); p += align256(MTP_BLOCK_SIZE * 64 * 4);
    d_lora_f = reinterpret_cast<float*>(p); p += align256(3 * MTP_BLOCK_SIZE * HIDDEN * 4);
    d_lora_g = reinterpret_cast<float*>(p); p += align256(3 * MTP_BLOCK_SIZE * HIDDEN * 4);
    CUDA_CHECK(cudaMallocHost(&h_slot_adapter, MAX_BATCH_SLOTS * sizeof(int32_t)));
    for (int s = 0; s < MAX_BATCH_SLOTS; ++s) h_slot_adapter[s] = -1;
    CUDA_CHECK(cudaMemcpy(d_slot_adapter, h_slot_adapter, MAX_BATCH_SLOTS * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamCreateWithFlags(&lora_stream, cudaStreamNonBlocking));
    for (int a = 0; a < max_adapters; ++a) {
        CUDA_CHECK(cudaEventCreateWithFlags(&lora_detach_events[a], cudaEventDisableTiming));
        lora_detach_recorded[a] = false;
    }
    lora_max = max_adapters;
    lora_rank = R;
    printf("[lora] %d adapter slots, rank <= %d, %.1f MiB\n", max_adapters, R, static_cast<double>(lora_arena_bytes) / (1 << 20));
    return true;
}

void Engine::deinit_lora() {
    auto destroy_set = [](TargetGraphSet& g) {
        if (g.b1) CUDA_CHECK(cudaGraphExecDestroy(g.b1));
        for (auto& e : g.spec) if (e) CUDA_CHECK(cudaGraphExecDestroy(e));
        if (g.verify_b8) CUDA_CHECK(cudaGraphExecDestroy(g.verify_b8));
        if (g.adaptive) adaptive_graph_destroy(g.adaptive);
        for (auto& e : g.prefill_b8) if (e) CUDA_CHECK(cudaGraphExecDestroy(e));
        for (auto& e : g.batch) if (e.exec) CUDA_CHECK(cudaGraphExecDestroy(e.exec));
        g = TargetGraphSet{};
    };
    destroy_set(other_graphs);
    for (int a = 0; a < LORA_MAX_ADAPTERS; ++a) {
        if (lora_detach_events[a]) CUDA_CHECK(cudaEventDestroy(lora_detach_events[a]));
        lora_detach_events[a] = nullptr;
        lora_detach_recorded[a] = false;
    }
    if (lora_stream) CUDA_CHECK(cudaStreamDestroy(lora_stream));
    if (h_slot_adapter) CUDA_CHECK(cudaFreeHost(h_slot_adapter));
    if (lora_arena) CUDA_CHECK(cudaFree(lora_arena));
    lora_stream = nullptr;
    h_slot_adapter = nullptr;
    lora_arena = nullptr;
    lora_max = 0;
}

int Engine::lora_load(const std::string& name, const std::string& dir, std::string* err) {
    if (lora_max == 0) { *err = "LoRA is disabled (start the server with --max-loras N or --lora)"; return -1; }
    if (name.empty() || name.size() > 128) { *err = "lora_name must be 1..128 characters"; return -1; }
    LoraAdapterData data;
    if (!lora_read_adapter(dir, &data, err)) return -1;
    if (data.rank > lora_rank) {
        *err = "adapter rank " + std::to_string(data.rank) + " exceeds --max-lora-rank " + std::to_string(lora_rank);
        return -1;
    }
    int slot = -1;
    {
        std::lock_guard<std::mutex> lk(lora_slots_mutex());
        for (int a = 0; a < lora_max; ++a) {
            if (lora_slots[a].name == name) { *err = "an adapter named '" + name + "' is already loaded"; return -1; }
        }
        for (int a = 0; a < lora_max; ++a) {
            if (!lora_slots[a].loaded && lora_slots[a].name.empty()) { slot = a; break; }
        }
        if (slot < 0) { *err = "all " + std::to_string(lora_max) + " adapter slots are in use"; return -1; }
        lora_slots[slot].name = name; // reserves the slot; not selectable until loaded
    }
    // No request maps to this slot, so its weights can be rewritten while others run. The
    // scheduler may be capturing a graph (global capture mode) on another thread: relaxed mode
    // lets this thread's async copies on its own stream proceed.
    cudaStreamCaptureMode capture_mode = cudaStreamCaptureModeRelaxed;
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&capture_mode));
    {
        bool need_wait = false;
        {
            std::lock_guard<std::mutex> lk(lora_slots_mutex());
            need_wait = lora_detach_recorded[slot];
            lora_detach_recorded[slot] = false;
        }
        if (need_wait && lora_detach_events[slot]) {
            CUDA_CHECK(cudaStreamWaitEvent(lora_stream, lora_detach_events[slot], 0));
        }
    }
    const int R = lora_rank;
    const int r = data.rank;
    for_each_lora_module(lora_layers, [&](int, LoraModule& m) {
        if (m.K == 0) return;
        CUDA_CHECK(cudaMemsetAsync(m.A + static_cast<size_t>(slot) * m.nseg * R * m.K, 0, static_cast<size_t>(m.nseg) * R * m.K * 2, lora_stream));
        CUDA_CHECK(cudaMemsetAsync(m.B + static_cast<size_t>(slot) * m.N * R, 0, static_cast<size_t>(m.N) * R * 2, lora_stream));
    });
    std::vector<uint16_t> bpad;
    for (const LoraTensorPair& pr : data.pairs) {
        LoraLayerModules& lm = lora_layers[pr.layer];
        LoraModule* m = nullptr;
        switch (pr.target) {
            case LoraTarget::Qrgs: m = &lm.attn[0]; break;
            case LoraTarget::K: m = &lm.attn[1]; break;
            case LoraTarget::V: m = &lm.attn[2]; break;
            case LoraTarget::KTaps: m = &lm.attn[3]; break;
            case LoraTarget::VTaps: m = &lm.attn[4]; break;
            case LoraTarget::O: m = &lm.o; break;
            case LoraTarget::CtrlDown: m = &lm.ctrl_down[pr.seg]; break;
            case LoraTarget::CtrlForget: m = &lm.ctrl_forget[pr.seg]; break;
            case LoraTarget::CtrlGain: m = &lm.ctrl_gain[pr.seg]; break;
        }
        SQUID_ASSERT(m != nullptr && m->K == pr.in_dim);
        const int seg = (pr.target == LoraTarget::Qrgs) ? pr.seg : 0;
        const int seg_start = seg > 0 ? m->seg_end[seg - 1] : 0;
        SQUID_ASSERT(m->seg_end[seg] - seg_start == pr.out_dim);
        // A rows [seg*R, seg*R + r) <- lora_A [r, K]
        __nv_bfloat16* a_dst = m->A + (static_cast<size_t>(slot) * m->nseg * R + static_cast<size_t>(seg) * R) * m->K;
        CUDA_CHECK(cudaMemcpyAsync(a_dst, pr.a, static_cast<size_t>(r) * m->K * 2, cudaMemcpyHostToDevice, lora_stream));
        // B rows [seg_start, seg_end) <- lora_B [out, r], padded to R columns
        bpad.assign(static_cast<size_t>(pr.out_dim) * R, 0);
        for (int n = 0; n < pr.out_dim; ++n) {
            std::memcpy(&bpad[static_cast<size_t>(n) * R], pr.b + static_cast<size_t>(n) * r, static_cast<size_t>(r) * 2);
        }
        __nv_bfloat16* b_dst = m->B + (static_cast<size_t>(slot) * m->N + seg_start) * R;
        CUDA_CHECK(cudaMemcpyAsync(b_dst, bpad.data(), bpad.size() * 2, cudaMemcpyHostToDevice, lora_stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(d_lora_scale + slot, &data.scale, sizeof(float), cudaMemcpyHostToDevice, lora_stream));
    CUDA_CHECK(cudaStreamSynchronize(lora_stream));
    CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&capture_mode));
    uint8_t adapter_fp[32]{};
    {
        Sha256State fp_sha;
        fp_sha.init();
        fp_sha.update(data.file.data(), data.file.size());
        fp_sha.update(&data.rank, sizeof(data.rank));
        fp_sha.update(&data.alpha, sizeof(data.alpha));
        fp_sha.update(&data.scale, sizeof(data.scale));
        fp_sha.finish(adapter_fp);
    }
    {
        std::lock_guard<std::mutex> lk(lora_slots_mutex());
        LoraAdapterSlot& s = lora_slots[slot];
        s.path = dir;
        s.rank = data.rank;
        s.alpha = data.alpha;
        s.scale = data.scale;
        s.uid = lora_next_uid++;
        std::memcpy(s.fingerprint, adapter_fp, 32);
        s.refs = 0;
        s.loaded = true;
    }
    printf("[lora] loaded '%s' from %s into slot %d (r=%d, alpha=%g, %zu modules)\n",
           name.c_str(), dir.c_str(), slot, data.rank, static_cast<double>(data.alpha), data.pairs.size());
    std::fflush(stdout);
    return slot;
}

bool Engine::lora_unload(const std::string& name, std::string* err) {
    std::lock_guard<std::mutex> lk(lora_slots_mutex());
    for (int a = 0; a < lora_max; ++a) {
        LoraAdapterSlot& s = lora_slots[a];
        if (!s.loaded || s.name != name) continue;
        if (s.refs > 0) { *err = "adapter '" + name + "' is in use by " + std::to_string(s.refs) + " request(s)"; return false; }
        s = LoraAdapterSlot{};
        printf("[lora] unloaded '%s' from slot %d\n", name.c_str(), a);
        std::fflush(stdout);
        return true;
    }
    *err = "no adapter named '" + name + "' is loaded";
    return false;
}

int Engine::lora_acquire(const std::string& name) {
    std::lock_guard<std::mutex> lk(lora_slots_mutex());
    for (int a = 0; a < lora_max; ++a) {
        if (lora_slots[a].loaded && lora_slots[a].name == name) {
            ++lora_slots[a].refs;
            return a;
        }
    }
    return -1;
}

void Engine::lora_release(int adapter) {
    if (adapter < 0) return;
    std::lock_guard<std::mutex> lk(lora_slots_mutex());
    if (lora_slots[adapter].refs > 0) --lora_slots[adapter].refs;
}

void Engine::set_slot_adapter(int slot, int adapter) {
    SQUID_ASSERT(slot >= 0 && slot < MAX_BATCH_SLOTS);
    if (lora_max == 0) { SQUID_ASSERT(adapter < 0); return; }
    const int prev = h_slot_adapter[slot];
    if (prev == adapter) return;
    h_slot_adapter[slot] = adapter;
    const int32_t v = adapter; // pageable source: staged before the call returns
    CUDA_CHECK(cudaMemcpyAsync(d_slot_adapter + slot, &v, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    if (prev >= 0 && prev < lora_max && lora_detach_events[prev]) {
        std::lock_guard<std::mutex> lk(lora_slots_mutex());
        CUDA_CHECK(cudaEventRecord(lora_detach_events[prev], stream));
        lora_detach_recorded[prev] = true;
    }
}

uint64_t Engine::active_adapter_uid(int slot) const {
    if (lora_max == 0 || h_slot_adapter == nullptr) return 0;
    const int a = h_slot_adapter[slot];
    return a < 0 ? 0 : lora_slots[a].uid;
}

void Engine::active_adapter_info(int slot, uint64_t* out_uid, std::string* out_name, uint8_t out_fp[32]) const {
    if (out_uid) *out_uid = 0;
    if (out_name) out_name->clear();
    if (out_fp) std::memset(out_fp, 0, 32);
    if (lora_max == 0 || h_slot_adapter == nullptr) return;
    const int a = h_slot_adapter[slot];
    if (a < 0) return;
    std::lock_guard<std::mutex> lk(lora_slots_mutex());
    if (!lora_slots[a].loaded) return;
    if (out_uid) *out_uid = lora_slots[a].uid;
    if (out_name) *out_name = lora_slots[a].name;
    if (out_fp) std::memcpy(out_fp, lora_slots[a].fingerprint, 32);
}

void Engine::select_graph_variant(bool lora) {
    if (lora == graph_lora) return;
    SQUID_ASSERT(!lora || lora_max > 0);
    TargetGraphSet& o = other_graphs;
    std::swap(b1_graph_exec, o.b1);
    for (int i = 0; i <= MTP_MAX_DRAFTS; ++i) std::swap(spec_graph_exec[i], o.spec[i]);
    std::swap(verify_b8_graph_exec, o.verify_b8);
    std::swap(adaptive_graph, o.adaptive);
    std::swap(adaptive_graph_threshold, o.adaptive_threshold);
    for (int i = 0; i < 2; ++i) std::swap(prefill_b8_graph_exec[i], o.prefill_b8[i]);
    for (size_t i = 0; i < BATCH_GRAPH_CACHE_MAX; ++i) std::swap(batch_graphs[i], o.batch[i]);
    graph_lora = lora;
}

LoraRowMap Engine::lora_row_map(const BatchTokenMeta* tok_meta, const int32_t* row_slot, int fixed_slot, bool active) const {
    LoraRowMap rm;
    rm.active = active && lora_max > 0;
    rm.slot_adapter = d_slot_adapter;
    rm.scale = d_lora_scale;
    rm.tok_meta = tok_meta;
    rm.row_slot = row_slot;
    rm.fixed_slot = fixed_slot;
    rm.R = lora_rank;
    rm.tmp = d_lora_tmp;
    return rm;
}

void Engine::lora_attn_in(const LoraRowMap& rm, int layer, bool is_global, const void* xq, const void* xk, const void* xv,
                          bool x_half, float* q_out, float* k_out, float* v_out, float* taps_out, int M) {
    if (!rm.active) return;
    const LoraLayerModules& lm = lora_layers[layer];
    LoraJob jobs[5];
    int nj = 0;
    if (q_out != nullptr) jobs[nj++] = {&lm.attn[0], xq, HIDDEN, q_out, QRGS_OUT_DIM, false};
    if (k_out != nullptr) jobs[nj++] = {&lm.attn[1], xk, HIDDEN, k_out, KV_DIM, false};
    if (v_out != nullptr) jobs[nj++] = {&lm.attn[2], xv, HIDDEN, v_out, KV_DIM, false};
    if (is_global && taps_out != nullptr) {
        jobs[nj++] = {&lm.attn[3], xk, HIDDEN, taps_out, 64, true};
        jobs[nj++] = {&lm.attn[4], xv, HIDDEN, taps_out + 32, 64, true};
    }
    if (nj > 0) launch_lora(rm, jobs, nj, x_half, false, M, stream);
}

void Engine::lora_o(const LoraRowMap& rm, int layer, const void* x, bool x_half, float* y, int M) {
    if (!rm.active) return;
    const LoraJob job{&lora_layers[layer].o, x, Q_DIM, y, HIDDEN, false};
    launch_lora(rm, &job, 1, x_half, false, M, stream);
}

LoraCtrlHook Engine::lora_ctrl_hook(const LoraRowMap* rm, int layer, int first_stream, int n_streams) const {
    LoraCtrlHook h;
    h.rm = rm;
    const LoraLayerModules& lm = lora_layers[layer];
    for (int s = 0; s < n_streams; ++s) {
        h.down[s] = &lm.ctrl_down[first_stream + s];
        h.forget[s] = &lm.ctrl_forget[first_stream + s];
        h.gain[s] = &lm.ctrl_gain[first_stream + s];
    }
    h.f_delta = d_lora_f;
    h.g_delta = d_lora_g;
    return h;
}

} // namespace squid
