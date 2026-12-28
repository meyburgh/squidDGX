#include "config.hpp"
#include "kernels.hpp"
#include "kernels_common.cuh"
#include "kv_d4_lattice.cuh"
#include "kv_qbox.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace squid;

namespace {

static uint64_t rng_next(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 0x2545F4914F6CDD1DULL;
}

static float rng_uniform(uint64_t& s, float lo, float hi) {
    const double u = static_cast<double>(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
    return static_cast<float>(lo + (hi - lo) * u);
}

#define TEST_CHECK(cond, msg, ...)                                                    \
    do {                                                                              \
        if (!(cond)) {                                                                \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            return false;                                                             \
        }                                                                             \
    } while (0)

// ============================================================================
// Test (a): Q4D4 store_kv_head_128<3> + load_kv_{4elems,8elems_h2x4,1elem}<3>
// ============================================================================

__global__ void test_store_q4d4_kernel(
    const float* __restrict__ src,
    void* __restrict__ cache,
    __half* __restrict__ scales) {
    const int slot = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float sm[4];
    const float val = src[((size_t)slot * NUM_KV_HEADS + h) * HEAD_DIM + tid];
    store_kv_head_128<3>(val, slot, h, tid, cache, scales, sm);
}

__global__ void test_load_q4d4_4elems_kernel(
    const void* __restrict__ cache,
    const __half* __restrict__ scales,
    float* __restrict__ out) {
    const int slot = blockIdx.x;
    const int h = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int d_off = lane * 4;
    float2 f0, f1;
    load_kv_4elems<3>(cache, scales, slot, h, d_off, f0, f1);
    float* dst = out + ((size_t)slot * NUM_KV_HEADS + h) * HEAD_DIM + d_off;
    dst[0] = f0.x;
    dst[1] = f0.y;
    dst[2] = f1.x;
    dst[3] = f1.y;
}

__global__ void test_load_q4d4_8elems_kernel(
    const void* __restrict__ cache,
    const __half* __restrict__ scales,
    float* __restrict__ out) {
    const int slot = blockIdx.x;
    const int h = blockIdx.y;
    const int sub = threadIdx.x; // 0..15
    const uint4 u = load_kv_8elems_h2x4<3>(cache, scales, slot, h, sub);
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    float* dst = out + ((size_t)slot * NUM_KV_HEADS + h) * HEAD_DIM + sub * 8;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __half22float2(h2[i]);
        dst[i * 2 + 0] = f.x;
        dst[i * 2 + 1] = f.y;
    }
}

__global__ void test_load_q4d4_1elem_kernel(
    const void* __restrict__ cache,
    const __half* __restrict__ scales,
    float* __restrict__ out) {
    const int slot = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    out[((size_t)slot * NUM_KV_HEADS + h) * HEAD_DIM + tid] =
        load_kv_1elem<3>(cache, scales, slot, h, tid);
}

static bool test_q4d4_store_and_loads() {
    constexpr int NUM_SLOTS = 4;
    constexpr size_t TOTAL_ELEMS = static_cast<size_t>(NUM_SLOTS) * NUM_KV_HEADS * HEAD_DIM;
    constexpr size_t CACHE_BYTES = static_cast<size_t>(NUM_SLOTS) * (KV_DIM / 2);
    constexpr size_t SCALE_ELEMS = static_cast<size_t>(NUM_SLOTS) * KV_Q4_SCALES_PER_TOK;

    std::vector<float> h_src(TOTAL_ELEMS);
    uint64_t rng = 0x51A0D4F012345678ULL;
    for (int s = 0; s < NUM_SLOTS; ++s) {
        for (int h = 0; h < NUM_KV_HEADS; ++h) {
            for (int d = 0; d < HEAD_DIM; ++d) {
                float v = 0.0f;
                if (s == 0) {
                    v = rng_uniform(rng, -2.0f, 2.0f);
                } else if (s == 1) {
                    v = (d % 17 == 0) ? rng_uniform(rng, -24.0f, 24.0f) : rng_uniform(rng, -0.5f, 0.5f);
                } else if (s == 2) {
                    v = (d % 5 == 0) ? 0.0f : rng_uniform(rng, -0.02f, 0.02f);
                } else {
                    v = rng_uniform(rng, -0.5f, 3.5f);
                }
                h_src[(static_cast<size_t>(s) * NUM_KV_HEADS + h) * HEAD_DIM + d] = v;
            }
        }
    }

    float* d_src = nullptr;
    uint8_t* d_cache = nullptr;
    __half* d_scales = nullptr;
    float* d_out4 = nullptr;
    float* d_out8 = nullptr;
    float* d_out1 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_src, TOTAL_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cache, CACHE_BYTES));
    CUDA_CHECK(cudaMalloc(&d_scales, SCALE_ELEMS * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_out4, TOTAL_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out8, TOTAL_ELEMS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out1, TOTAL_ELEMS * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_src, h_src.data(), TOTAL_ELEMS * sizeof(float), cudaMemcpyHostToDevice));
    test_store_q4d4_kernel<<<dim3(NUM_SLOTS, NUM_KV_HEADS), HEAD_DIM>>>(d_src, d_cache, d_scales);
    test_load_q4d4_4elems_kernel<<<dim3(NUM_SLOTS, NUM_KV_HEADS), 32>>>(d_cache, d_scales, d_out4);
    test_load_q4d4_8elems_kernel<<<dim3(NUM_SLOTS, NUM_KV_HEADS), 16>>>(d_cache, d_scales, d_out8);
    test_load_q4d4_1elem_kernel<<<dim3(NUM_SLOTS, NUM_KV_HEADS), HEAD_DIM>>>(d_cache, d_scales, d_out1);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_cache(CACHE_BYTES);
    std::vector<__half> h_scales(SCALE_ELEMS);
    std::vector<float> h_out4(TOTAL_ELEMS), h_out8(TOTAL_ELEMS), h_out1(TOTAL_ELEMS);
    CUDA_CHECK(cudaMemcpy(h_cache.data(), d_cache, CACHE_BYTES, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_scales.data(), d_scales, SCALE_ELEMS * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out4.data(), d_out4, TOTAL_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out8.data(), d_out8, TOTAL_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_out1.data(), d_out1, TOTAL_ELEMS * sizeof(float), cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaFree(d_src));
    CUDA_CHECK(cudaFree(d_cache));
    CUDA_CHECK(cudaFree(d_scales));
    CUDA_CHECK(cudaFree(d_out4));
    CUDA_CHECK(cudaFree(d_out8));
    CUDA_CHECK(cudaFree(d_out1));

    // 1. load_kv_4elems<3> vs load_kv_8elems_h2x4<3> must be bit-identical
    float max_diff_4_vs_8 = 0.0f;
    for (size_t i = 0; i < TOTAL_ELEMS; ++i) {
        const float d = fabsf(h_out4[i] - h_out8[i]);
        if (d > max_diff_4_vs_8) max_diff_4_vs_8 = d;
    }
    TEST_CHECK(max_diff_4_vs_8 == 0.0f, "load_kv_4elems vs load_kv_8elems_h2x4 mismatch: %g", max_diff_4_vs_8);

    // 2. Host kv_d4_dequantize_group64 on GPU-packed words vs load_kv_1elem<3> and load_kv_4elems<3>
    float max_diff_1_vs_host_deq = 0.0f;
    float max_rel_4_vs_host_deq = 0.0f;
    float max_scale_rel_err = 0.0f;
    double gpu_sq_err = 0.0, host_sq_err = 0.0, ref_sq = 0.0;
    double dot_gpu_ref = 0.0, norm_gpu = 0.0;

    for (int s = 0; s < NUM_SLOTS; ++s) {
        for (int h = 0; h < NUM_KV_HEADS; ++h) {
            for (int g = 0; g < 2; ++g) {
                const size_t base = (static_cast<size_t>(s) * NUM_KV_HEADS + h) * HEAD_DIM + g * KV_Q4_GROUP;
                const uint16_t* gpu_words = reinterpret_cast<const uint16_t*>(
                    h_cache.data() + static_cast<size_t>(s) * (KV_DIM / 2) + h * 64 + g * 32);
                const float gpu_sc = __half2float(h_scales[static_cast<size_t>(s) * KV_Q4_SCALES_PER_TOK + h * 2 + g]);

                float host_deq_from_gpu[KV_Q4_GROUP];
                kv_d4_dequantize_group64(gpu_words, gpu_sc, host_deq_from_gpu);

                uint16_t host_words[KV_Q4_GROUP / 4];
                float host_sc = 0.0f;
                kv_d4_quantize_group64(&h_src[base], host_words, &host_sc);
                float host_deq[KV_Q4_GROUP];
                kv_d4_dequantize_group64(host_words, host_sc, host_deq);

                const float sc_rel = fabsf(gpu_sc - host_sc) / fmaxf(host_sc, 1e-6f);
                if (sc_rel > max_scale_rel_err) max_scale_rel_err = sc_rel;

                for (int i = 0; i < KV_Q4_GROUP; ++i) {
                    const float ref = h_src[base + i];
                    const float g1 = h_out1[base + i];
                    const float g4 = h_out4[base + i];
                    const float hd = host_deq_from_gpu[i];

                    const float d1 = fabsf(g1 - hd);
                    if (d1 > max_diff_1_vs_host_deq) max_diff_1_vs_host_deq = d1;

                    const float r4 = fabsf(g4 - hd) / fmaxf(fabsf(hd), 1e-2f);
                    if (r4 > max_rel_4_vs_host_deq) max_rel_4_vs_host_deq = r4;

                    gpu_sq_err += static_cast<double>(g1 - ref) * (g1 - ref);
                    host_sq_err += static_cast<double>(host_deq[i] - ref) * (host_deq[i] - ref);
                    ref_sq += static_cast<double>(ref) * ref;
                    dot_gpu_ref += static_cast<double>(g1) * ref;
                    norm_gpu += static_cast<double>(g1) * g1;
                }
            }
        }
    }

    const double cos_sim = dot_gpu_ref / (sqrt(norm_gpu) * sqrt(ref_sq));
    const double rmse_gpu = sqrt(gpu_sq_err / static_cast<double>(TOTAL_ELEMS));
    const double rmse_host = sqrt(host_sq_err / static_cast<double>(TOTAL_ELEMS));

    TEST_CHECK(max_diff_1_vs_host_deq < 1e-5f, "load_kv_1elem vs host dequant diff too large: %g", max_diff_1_vs_host_deq);
    TEST_CHECK(max_rel_4_vs_host_deq < 5e-3f, "load_kv_4elems vs host dequant rel err too large: %g", max_rel_4_vs_host_deq);
    TEST_CHECK(max_scale_rel_err < 2e-3f, "GPU vs host Q4D4 scale rel err too large: %g", max_scale_rel_err);
    TEST_CHECK(cos_sim > 0.995, "Q4D4 GPU round-trip cosine too low: %.6f", cos_sim);
    TEST_CHECK(fabs(rmse_gpu - rmse_host) < 1e-2, "GPU RMSE (%.6f) diverged from host RMSE (%.6f)", rmse_gpu, rmse_host);

    printf("[PASS] test_q4d4_store_and_loads: diff(4,8)=%.1e, diff(1,host)=%.1e, rel(4,host)=%.2e, cos=%.6f, rmse_gpu=%.5f vs host=%.5f\n",
           max_diff_4_vs_8, max_diff_1_vs_host_deq, max_rel_4_vs_host_deq, cos_sim, rmse_gpu, rmse_host);
    return true;
}

// ============================================================================
// Test (b): qbox_build_one_page_128 + qbox_select_bulk_pages_kernel on 512 pages
// ============================================================================

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    return x;
}

// Fill [0 .. total_tokens) of Q4D4 K/V cache with deterministic pseudo-random keys,
// planting a strong needle aligned with query `q_needle[kvh]` at (needle_pages[kvh], t=123).
__global__ void test_fill_qbox_kv_kernel(
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    const float* __restrict__ q_needle,   // [NUM_KV_HEADS, HEAD_DIM]
    const int32_t* __restrict__ needle_pages, // [NUM_KV_HEADS]
    int total_tokens) {
    const int slot = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = threadIdx.x; // 0..127
    if (slot >= total_tokens) return;

    const int page = slot >> KV_PAGE_SHIFT;
    const int tok_in_page = slot & (KV_PAGE_SIZE - 1);
    float kv;
    if (page == needle_pages[h] && tok_in_page == 123) {
        kv = q_needle[h * HEAD_DIM + tid] * 4.5f;
    } else {
        const uint32_t hv = hash_u32(static_cast<uint32_t>(slot) * 1024u + static_cast<uint32_t>(h) * 128u + static_cast<uint32_t>(tid));
        kv = (static_cast<float>(hv & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f) * 0.35f;
    }
    __shared__ float sm[4];
    store_kv_head_128<3>(kv, slot, h, tid, k_cache, k_scale, sm);
    __syncthreads();
    store_kv_head_128<3>(kv * 0.5f, slot, h, tid, v_cache, v_scale, sm);
}

// Verify UB soundness on GPU across EVERY token in ALL 512 bulk pages x 8 KV heads x 3 GQA heads.
__global__ void test_verify_qbox_ub_soundness_kernel(
    const float* __restrict__ qrgs,
    const void* __restrict__ k_cache,
    const __half* __restrict__ k_scale,
    const KVPageBox* __restrict__ qbox_pages,
    int num_pages,
    int32_t* __restrict__ d_violations) {
    const int p = blockIdx.x;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x; // 0..255 (one thread per token in the page)
    if (p >= num_pages || t >= KV_PAGE_SIZE) return;

    const KVPageBox& box = qbox_pages[(size_t)p * NUM_KV_HEADS + kvh];
    const int slot = (p << KV_PAGE_SHIFT) + t;

    float k_vec[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; d += 4) {
        float2 f0, f1;
        load_kv_4elems<3>(k_cache, k_scale, slot, kvh, d, f0, f1);
        k_vec[d + 0] = f0.x;
        k_vec[d + 1] = f0.y;
        k_vec[d + 2] = f1.x;
        k_vec[d + 3] = f1.y;
    }

    for (int gqa = 0; gqa < GQA_RATIO; ++gqa) {
        const int h = kvh * GQA_RATIO + gqa;
        float q_vec[HEAD_DIM];
        float dot = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            const float qd = qrgs[h * HEAD_DIM + d] * INV_SQRT_HEAD_DIM;
            q_vec[d] = qd;
            dot += qd * k_vec[d];
        }
        float ub = 0.0f, mid = 0.0f;
        qbox_score_single_query(q_vec, box, &ub, &mid);
        if (dot > ub) {
            atomicAdd(d_violations, 1);
        }
    }
}

static bool test_qbox_build_and_select() {
    constexpr int NUM_PAGES = 512;
    constexpr int BULK_TOKENS = NUM_PAGES * KV_PAGE_SIZE; // 131072
    constexpr int KV_CAP = BULK_TOKENS + REL_EXTENT;      // 132096
    constexpr int POS0 = BULK_TOKENS + REL_EXTENT - 1;    // tail_start = BULK_TOKENS -> 512 bulk pages
    constexpr int QBOX_TOPK = 32;
    const int sel_stride = static_cast<int>(qbox_sel_capacity(QBOX_TOPK));
    constexpr int QRGS_STRIDE = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;

    uint64_t rng = 0x9B0C123456789ABCULL;
    std::vector<float> h_qrgs(QRGS_STRIDE, 0.0f);
    std::vector<float> h_q_needle(NUM_KV_HEADS * HEAD_DIM, 0.0f);
    int32_t h_needle_pages[NUM_KV_HEADS];
    for (int kvh = 0; kvh < NUM_KV_HEADS; ++kvh) {
        h_needle_pages[kvh] = 37 + kvh * 57; // interior pages in [1 .. 509]
        for (int d = 0; d < HEAD_DIM; ++d) {
            const float qv = rng_uniform(rng, -1.0f, 1.0f);
            h_q_needle[kvh * HEAD_DIM + d] = qv;
            // Make GQA head 0 align strongly with needle; heads 1,2 independent
            h_qrgs[(kvh * GQA_RATIO + 0) * HEAD_DIM + d] = qv;
            h_qrgs[(kvh * GQA_RATIO + 1) * HEAD_DIM + d] = rng_uniform(rng, -0.5f, 0.5f);
            h_qrgs[(kvh * GQA_RATIO + 2) * HEAD_DIM + d] = rng_uniform(rng, -0.5f, 0.5f);
        }
    }

    const size_t kv_bytes = static_cast<size_t>(KV_CAP) * (KV_DIM / 2);
    const size_t sc_bytes = static_cast<size_t>(KV_CAP) * KV_Q4_SCALES_PER_TOK * sizeof(__half);
    const size_t box_bytes = static_cast<size_t>(NUM_PAGES) * NUM_KV_HEADS * sizeof(KVPageBox);

    void* d_k_cache = nullptr;
    void* d_v_cache = nullptr;
    __half* d_k_scale = nullptr;
    __half* d_v_scale = nullptr;
    KVPageBox* d_qbox_pages = nullptr;
    float* d_qrgs = nullptr;
    float* d_q_needle = nullptr;
    int32_t* d_needle_pages = nullptr;
    __nv_bfloat16* d_rel_proj = nullptr;
    float* d_split_buf = nullptr;
    float* d_out_gated = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_sel_pages = nullptr;
    int32_t* d_sel_counts = nullptr;
    int32_t* d_violations = nullptr;

    CUDA_CHECK(cudaMalloc(&d_k_cache, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_v_cache, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_k_scale, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_v_scale, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_qbox_pages, box_bytes));
    CUDA_CHECK(cudaMalloc(&d_qrgs, QRGS_STRIDE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q_needle, h_q_needle.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_needle_pages, NUM_KV_HEADS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rel_proj, 16 * 1024 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_split_buf, static_cast<size_t>(SPLIT_BUFFER_FLOATS) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_gated, Q_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_pages, static_cast<size_t>(NUM_KV_HEADS) * sel_stride * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sel_counts, NUM_KV_HEADS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_violations, sizeof(int32_t)));

    CUDA_CHECK(cudaMemset(d_rel_proj, 0, 16 * 1024 * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_violations, 0, sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpy(d_qrgs, h_qrgs.data(), QRGS_STRIDE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q_needle, h_q_needle.data(), h_q_needle.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_needle_pages, h_needle_pages, NUM_KV_HEADS * sizeof(int32_t), cudaMemcpyHostToDevice));
    const int32_t pos0_val = POS0;
    CUDA_CHECK(cudaMemcpy(d_pos, &pos0_val, sizeof(int32_t), cudaMemcpyHostToDevice));

    // 1. Populate Q4D4 KV cache on GPU
    test_fill_qbox_kv_kernel<<<dim3(KV_CAP, NUM_KV_HEADS), HEAD_DIM>>>(
        d_k_cache, d_v_cache, d_k_scale, d_v_scale, d_q_needle, d_needle_pages, KV_CAP);

    // 2. Build all 512 QBox pages on GPU via real launch_qbox_build_prefill_pages (calls qbox_build_one_page_128<3>)
    launch_qbox_build_prefill_pages(
        d_k_cache, d_k_scale, KVFormat::Q4D4, KV_CAP, 0, BULK_TOKENS, nullptr, d_qbox_pages, nullptr);

    // 3. Verify 0 UB violations across ALL 512 pages x 256 tokens x 8 KV heads x 3 GQA heads
    test_verify_qbox_ub_soundness_kernel<<<dim3(NUM_PAGES, NUM_KV_HEADS), KV_PAGE_SIZE>>>(
        d_qrgs, d_k_cache, d_k_scale, d_qbox_pages, NUM_PAGES, d_violations);

    // 4. Run real qbox_select_bulk_pages_kernel<1> via launch_relative_attention_gated
    launch_relative_attention_gated(
        d_qrgs, d_rel_proj, d_k_cache, d_v_cache, d_k_scale, d_v_scale,
        KVFormat::Q4D4, d_split_buf, d_out_gated, nullptr,
        KV_CAP, 0, 1, d_pos, nullptr, nullptr,
        d_qbox_pages, d_sel_pages, d_sel_counts, QBOX_TOPK, sel_stride);

    CUDA_CHECK(cudaDeviceSynchronize());

    int32_t h_violations = -1;
    std::vector<KVPageBox> h_boxes(NUM_PAGES * NUM_KV_HEADS);
    std::vector<int32_t> h_sel_counts(NUM_KV_HEADS);
    std::vector<int32_t> h_sel_pages(static_cast<size_t>(NUM_KV_HEADS) * sel_stride);
    CUDA_CHECK(cudaMemcpy(&h_violations, d_violations, sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_boxes.data(), d_qbox_pages, box_bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sel_counts.data(), d_sel_counts, NUM_KV_HEADS * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sel_pages.data(), d_sel_pages, h_sel_pages.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    // Also copy back raw K cache & scales for selected pages to verify bit-exact qbox_build_one_page_128<3> vs host qbox_pack_keys_page
    const int check_pages[] = {0, 1, h_needle_pages[0], h_needle_pages[3], 255, 511};
    std::vector<uint8_t> h_page_k(KV_PAGE_SIZE * (KV_DIM / 2));
    std::vector<__half> h_page_sc(KV_PAGE_SIZE * KV_Q4_SCALES_PER_TOK);
    std::vector<float> h_keys_f32(KV_PAGE_SIZE * HEAD_DIM);

    for (int cp : check_pages) {
        CUDA_CHECK(cudaMemcpy(h_page_k.data(),
                              static_cast<const uint8_t*>(d_k_cache) + static_cast<size_t>(cp) * KV_PAGE_SIZE * (KV_DIM / 2),
                              h_page_k.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_page_sc.data(),
                              d_k_scale + static_cast<size_t>(cp) * KV_PAGE_SIZE * KV_Q4_SCALES_PER_TOK,
                              h_page_sc.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (int kvh = 0; kvh < NUM_KV_HEADS; ++kvh) {
            for (int t = 0; t < KV_PAGE_SIZE; ++t) {
                for (int g = 0; g < 2; ++g) {
                    const __half sc = h_page_sc[static_cast<size_t>(t) * KV_Q4_SCALES_PER_TOK + kvh * 2 + g];
                    const __half2 hsc_c = __half2half2(__hmul(__float2half(0.5f), sc));
                    const __half2 hsc_f = __half2half2(__hmul(__float2half(0.25f), sc));
                    const uint16_t* qw = reinterpret_cast<const uint16_t*>(
                        h_page_k.data() + static_cast<size_t>(t) * (KV_DIM / 2) + kvh * 64 + g * 32);
                    for (int q = 0; q < 16; ++q) {
                        __half2 h01, h23;
                        kv_d4_dequant_quad_h2(qw[q], hsc_c, hsc_f, &h01, &h23);
                        const float2 f01 = __half22float2(h01);
                        const float2 f23 = __half22float2(h23);
                        float* dst = &h_keys_f32[static_cast<size_t>(t) * HEAD_DIM + g * 64 + q * 4];
                        dst[0] = f01.x; dst[1] = f01.y; dst[2] = f23.x; dst[3] = f23.y;
                    }
                }
            }
            KVPageBox host_box{};
            qbox_pack_keys_page(h_keys_f32.data(), KV_PAGE_SIZE, &host_box);
            const KVPageBox& gpu_box = h_boxes[static_cast<size_t>(cp) * NUM_KV_HEADS + kvh];
            TEST_CHECK(gpu_box.count == host_box.count, "page %d kvh %d count mismatch: gpu=%u host=%u",
                       cp, kvh, gpu_box.count, host_box.count);
            TEST_CHECK(gpu_box.scale_bits == host_box.scale_bits, "page %d kvh %d scale_bits mismatch: gpu=0x%04x host=0x%04x",
                       cp, kvh, gpu_box.scale_bits, host_box.scale_bits);
            TEST_CHECK(std::memcmp(gpu_box.k_min, host_box.k_min, HEAD_DIM) == 0,
                       "page %d kvh %d k_min mismatch", cp, kvh);
            TEST_CHECK(std::memcmp(gpu_box.k_max, host_box.k_max, HEAD_DIM) == 0,
                       "page %d kvh %d k_max mismatch", cp, kvh);
        }
    }

    CUDA_CHECK(cudaFree(d_k_cache));
    CUDA_CHECK(cudaFree(d_v_cache));
    CUDA_CHECK(cudaFree(d_k_scale));
    CUDA_CHECK(cudaFree(d_v_scale));
    CUDA_CHECK(cudaFree(d_qbox_pages));
    CUDA_CHECK(cudaFree(d_qrgs));
    CUDA_CHECK(cudaFree(d_q_needle));
    CUDA_CHECK(cudaFree(d_needle_pages));
    CUDA_CHECK(cudaFree(d_rel_proj));
    CUDA_CHECK(cudaFree(d_split_buf));
    CUDA_CHECK(cudaFree(d_out_gated));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_sel_pages));
    CUDA_CHECK(cudaFree(d_sel_counts));
    CUDA_CHECK(cudaFree(d_violations));

    TEST_CHECK(h_violations == 0, "QBox UB soundness violations: %d (expected 0)", h_violations);

    // 5. Compare GPU qbox_select_bulk_pages_kernel against host qbox_select_pages_dual_channel + check 100% needle recall
    int needle_hits = 0;
    for (int kvh = 0; kvh < NUM_KV_HEADS; ++kvh) {
        float ub_scores[NUM_PAGES];
        float mid_scores[NUM_PAGES];
        for (int p = 0; p < NUM_PAGES; ++p) {
            const KVPageBox& box = h_boxes[static_cast<size_t>(p) * NUM_KV_HEADS + kvh];
            float best_ub = -1e30f;
            float best_mid = -1e30f;
            for (int gqa = 0; gqa < GQA_RATIO; ++gqa) {
                const int h = kvh * GQA_RATIO + gqa;
                float q_vec[HEAD_DIM];
                for (int d = 0; d < HEAD_DIM; ++d) {
                    q_vec[d] = h_qrgs[h * HEAD_DIM + d] * INV_SQRT_HEAD_DIM;
                }
                float ub = 0.0f, mid = 0.0f;
                qbox_score_single_query(q_vec, box, &ub, &mid);
                if (ub > best_ub) best_ub = ub;
                if (mid > best_mid) best_mid = mid;
            }
            ub_scores[p] = best_ub;
            mid_scores[p] = best_mid;
        }

        std::vector<int32_t> host_sel(sel_stride, -1);
        const int host_cnt = qbox_select_pages_dual_channel(
            ub_scores, mid_scores, NUM_PAGES, QBOX_TOPK, QBOX_SINK_PAGES, QBOX_LOCAL_PAGES,
            host_sel.data(), sel_stride);

        const int gpu_cnt = h_sel_counts[kvh];
        TEST_CHECK(gpu_cnt == host_cnt, "kvh %d selected count mismatch: gpu=%d host=%d", kvh, gpu_cnt, host_cnt);

        const int32_t* gpu_sel = &h_sel_pages[static_cast<size_t>(kvh) * sel_stride];
        bool found_needle = false;
        for (int i = 0; i < gpu_cnt; ++i) {
            TEST_CHECK(gpu_sel[i] == host_sel[i], "kvh %d sel[%d] mismatch: gpu=%d host=%d",
                       kvh, i, gpu_sel[i], host_sel[i]);
            if (gpu_sel[i] == h_needle_pages[kvh]) found_needle = true;
        }
        if (found_needle) ++needle_hits;
    }

    TEST_CHECK(needle_hits == NUM_KV_HEADS, "QBox needle recall %d/%d (expected %d/%d)",
               needle_hits, NUM_KV_HEADS, NUM_KV_HEADS, NUM_KV_HEADS);

    printf("[PASS] test_qbox_build_and_select: 512 pages, 0 UB violations (3,145,728 checks), bit-exact box parity, %d/%d (100%%) needle recall, exact GPU==host selection\n",
           needle_hits, NUM_KV_HEADS);
    return true;
}

// ============================================================================
// Test (c): launch_dspark_commit OOB guard with max_dspark_slots = 1
// ============================================================================

static bool test_dspark_commit_oob_guard() {
    constexpr int B = 3;
    constexpr int ALLOC_SLOTS = 3;
    constexpr int CAP = 64;
    constexpr uint16_t CANARY_BF16 = 0xA5A5u;
    constexpr float CANARY_F32 = 123456.75f;

    // Minimal DsparkWeights (BF16) on device
    DsparkWeights dw{};
    std::vector<float> h_alpha(16, 0.25f);
    std::vector<__nv_bfloat16> h_ones_hidden(HIDDEN, __float2bfloat16(1.0f));
    std::vector<__nv_bfloat16> h_ones_head(HEAD_DIM, __float2bfloat16(1.0f));
    std::vector<__nv_bfloat16> h_w_kv(static_cast<size_t>(2 * KV_DIM) * HIDDEN, __float2bfloat16(0.02f));

    CUDA_CHECK(cudaMalloc(&dw.fuse_alpha, 16 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(dw.fuse_alpha, h_alpha.data(), 16 * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&dw.markov_dflare_norm, HIDDEN * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(dw.markov_dflare_norm, h_ones_hidden.data(), HIDDEN * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    __nv_bfloat16* d_w_kv_shared = nullptr;
    __nv_bfloat16* d_k_norm_shared = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_kv_shared, h_w_kv.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_w_kv_shared, h_w_kv.data(), h_w_kv.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMalloc(&d_k_norm_shared, HEAD_DIM * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemcpy(d_k_norm_shared, h_ones_head.data(), HEAD_DIM * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    for (int l = 0; l < MTP_LAYERS; ++l) {
        dw.layers[l].is_local = (l != 1);
        dw.layers[l].dflare_norm = dw.markov_dflare_norm;
        dw.layers[l].k_norm_ctx = d_k_norm_shared;
        dw.layers[l].w_kv_ctx.kind = WeightKind::BF16;
        dw.layers[l].w_kv_ctx.rows = 2 * KV_DIM;
        dw.layers[l].w_kv_ctx.cols = HIDDEN;
        dw.layers[l].w_kv_ctx.data = d_w_kv_shared;
    }

    // Allocate caches with canary sentinels for slots 1 & 2 (local) and unpaged positions (global)
    void* ctx_k[MTP_LAYERS]{};
    void* ctx_v[MTP_LAYERS]{};
    __half* ctx_ks[MTP_LAYERS]{};
    __half* ctx_vs[MTP_LAYERS]{};
    int ctx_cap[MTP_LAYERS] = {CAP, CAP, CAP};

    const size_t local_elems = static_cast<size_t>(ALLOC_SLOTS) * CAP * KV_DIM;
    const size_t global_elems = static_cast<size_t>(CAP) * KV_DIM;
    std::vector<uint16_t> h_canary_local(local_elems, CANARY_BF16);
    std::vector<uint16_t> h_canary_global(global_elems, CANARY_BF16);

    for (int l = 0; l < MTP_LAYERS; ++l) {
        const size_t elems = (l == 1) ? global_elems : local_elems;
        const auto& src = (l == 1) ? h_canary_global : h_canary_local;
        CUDA_CHECK(cudaMalloc(&ctx_k[l], elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMalloc(&ctx_v[l], elems * sizeof(uint16_t)));
        CUDA_CHECK(cudaMemcpy(ctx_k[l], src.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(ctx_v[l], src.data(), elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
    }

    const size_t f_ring_elems = static_cast<size_t>(ALLOC_SLOTS) * SCONV_RING_SLOTS * HIDDEN;
    std::vector<float> h_canary_f(f_ring_elems, CANARY_F32);
    float* d_f_ring = nullptr;
    CUDA_CHECK(cudaMalloc(&d_f_ring, f_ring_elems * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_f_ring, h_canary_f.data(), f_ring_elems * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_taps(static_cast<size_t>(4) * B * HIDDEN, 1.5f);
    float* d_taps = nullptr;
    float* d_scratch_mix = nullptr;
    float* d_scratch_kv = nullptr;
    int32_t* d_pos = nullptr;
    BatchTokenMeta* d_tok_meta = nullptr;
    CUDA_CHECK(cudaMalloc(&d_taps, h_taps.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch_mix, static_cast<size_t>(4) * B * HIDDEN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch_kv, static_cast<size_t>(B) * 2 * KV_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pos, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_meta, B * sizeof(BatchTokenMeta)));

    CUDA_CHECK(cudaMemcpy(d_taps, h_taps.data(), h_taps.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int32_t pos_zero = 0;
    CUDA_CHECK(cudaMemcpy(d_pos, &pos_zero, sizeof(int32_t), cudaMemcpyHostToDevice));

    // Batch tokens for slots 0 (pos=0), 1 (pos=5), 2 (pos=10) with max_dspark_slots = 1
    BatchTokenMeta h_meta[B] = {
        {0, 0, 0, 0},
        {1, 5, 0, 1},
        {2, 10, 0, 2},
    };
    CUDA_CHECK(cudaMemcpy(d_tok_meta, h_meta, sizeof(h_meta), cudaMemcpyHostToDevice));

    launch_dspark_commit(
        dw, d_taps, ctx_k, ctx_v, ctx_ks, ctx_vs, ctx_cap, KVFormat::BF16,
        d_f_ring, d_scratch_mix, d_scratch_kv, B, d_pos, nullptr, d_tok_meta, nullptr,
        /*max_dspark_slots=*/1);

    // Also test negative slot_id = -1 at pos=3 (must be ignored)
    BatchTokenMeta h_neg_meta[1] = {{-1, 3, 0, 0}};
    CUDA_CHECK(cudaMemcpy(d_tok_meta, h_neg_meta, sizeof(h_neg_meta), cudaMemcpyHostToDevice));
    launch_dspark_commit(
        dw, d_taps, ctx_k, ctx_v, ctx_ks, ctx_vs, ctx_cap, KVFormat::BF16,
        d_f_ring, d_scratch_mix, d_scratch_kv, 1, d_pos, nullptr, d_tok_meta, nullptr,
        /*max_dspark_slots=*/1);

    CUDA_CHECK(cudaDeviceSynchronize());

    // Verify local layers 0 & 2: slot 0 pos=0 written, slots 1 & 2 completely untouched
    std::vector<uint16_t> h_k_loc(local_elems), h_v_loc(local_elems);
    for (int l : {0, 2}) {
        CUDA_CHECK(cudaMemcpy(h_k_loc.data(), ctx_k[l], local_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_v_loc.data(), ctx_v[l], local_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));

        int slot0_k_changed = 0, slot0_v_changed = 0;
        for (int d = 0; d < KV_DIM; ++d) {
            if (h_k_loc[d] != CANARY_BF16) ++slot0_k_changed;
            if (h_v_loc[d] != CANARY_BF16) ++slot0_v_changed;
        }
        TEST_CHECK(slot0_k_changed == KV_DIM && slot0_v_changed == KV_DIM,
                   "local layer %d slot 0 pos=0 not fully written (%d, %d)", l, slot0_k_changed, slot0_v_changed);

        // Slots 1 & 2 must remain 100% canary
        for (size_t i = static_cast<size_t>(CAP) * KV_DIM; i < local_elems; ++i) {
            TEST_CHECK(h_k_loc[i] == CANARY_BF16, "OOB write detected in local layer %d ds_k_cache at idx %zu", l, i);
            TEST_CHECK(h_v_loc[i] == CANARY_BF16, "OOB write detected in local layer %d ds_v_cache at idx %zu", l, i);
        }
        // Slot 0 pos=3 (negative slot_id test) must remain 100% canary
        for (int d = 0; d < KV_DIM; ++d) {
            TEST_CHECK(h_k_loc[3 * KV_DIM + d] == CANARY_BF16, "unexpected write at local layer %d pos=3", l);
            TEST_CHECK(h_v_loc[3 * KV_DIM + d] == CANARY_BF16, "unexpected write at local layer %d pos=3", l);
        }
    }

    // Verify unpaged global layer 1: pos=0 written, pos=3/5/10 (and all pos!=0) completely untouched
    std::vector<uint16_t> h_k_glob(global_elems), h_v_glob(global_elems);
    CUDA_CHECK(cudaMemcpy(h_k_glob.data(), ctx_k[1], global_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_v_glob.data(), ctx_v[1], global_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    for (int d = 0; d < KV_DIM; ++d) {
        TEST_CHECK(h_k_glob[d] != CANARY_BF16 && h_v_glob[d] != CANARY_BF16, "global layer 1 pos=0 not written");
    }
    for (size_t i = KV_DIM; i < global_elems; ++i) {
        TEST_CHECK(h_k_glob[i] == CANARY_BF16, "slot collision write in global layer 1 ds_k_cache at idx %zu", i);
        TEST_CHECK(h_v_glob[i] == CANARY_BF16, "slot collision write in global layer 1 ds_v_cache at idx %zu", i);
    }

    // Verify f_ring: slot 0 pos=0 written, slots 1 & 2 completely untouched
    std::vector<float> h_f(f_ring_elems);
    CUDA_CHECK(cudaMemcpy(h_f.data(), d_f_ring, f_ring_elems * sizeof(float), cudaMemcpyDeviceToHost));
    for (int d = 0; d < HIDDEN; ++d) {
        TEST_CHECK(h_f[d] != CANARY_F32, "f_ring slot 0 pos=0 not written at d=%d", d);
    }
    for (size_t i = static_cast<size_t>(SCONV_RING_SLOTS) * HIDDEN; i < f_ring_elems; ++i) {
        TEST_CHECK(h_f[i] == CANARY_F32, "OOB write detected in ds_f_ring past slot 0 at idx %zu", i);
    }

    // Cleanup
    CUDA_CHECK(cudaFree(dw.fuse_alpha));
    CUDA_CHECK(cudaFree(dw.markov_dflare_norm));
    CUDA_CHECK(cudaFree(d_w_kv_shared));
    CUDA_CHECK(cudaFree(d_k_norm_shared));
    for (int l = 0; l < MTP_LAYERS; ++l) {
        CUDA_CHECK(cudaFree(ctx_k[l]));
        CUDA_CHECK(cudaFree(ctx_v[l]));
    }
    CUDA_CHECK(cudaFree(d_f_ring));
    CUDA_CHECK(cudaFree(d_taps));
    CUDA_CHECK(cudaFree(d_scratch_mix));
    CUDA_CHECK(cudaFree(d_scratch_kv));
    CUDA_CHECK(cudaFree(d_pos));
    CUDA_CHECK(cudaFree(d_tok_meta));

    printf("[PASS] test_dspark_commit_oob_guard: max_dspark_slots=1 with slots {0,1,2,-1} -> slot 0 written, 0 canary corruptions\n");
    return true;
}

} // namespace

int main() {
    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    printf("Running CUDA kernel verification on %s (sm_%d%d, %.0f MiB)\n",
           prop.name, prop.major, prop.minor, static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0));

    bool ok = true;
    ok &= test_q4d4_store_and_loads();
    ok &= test_qbox_build_and_select();
    ok &= test_dspark_commit_oob_guard();

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error after tests: %s\n", cudaGetErrorString(err));
        return 1;
    }
    if (!ok) return 1;
    printf("ALL CUDA KERNEL TESTS PASSED (0 CUDA errors).\n");
    return 0;
}
