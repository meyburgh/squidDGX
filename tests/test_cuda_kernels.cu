#include "config.hpp"
#include "kernels.hpp"
#include "kernels_common.cuh"
#include "kv_d4_lattice.cuh"
#include "kv_qbox.cuh"

#include <algorithm>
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

// ============================================================================
// Parity helpers: device buffers freed on scope exit, random inputs, row-wise comparison
// ============================================================================

template <typename T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    explicit DevBuf(size_t count) : n(count) {
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
    explicit DevBuf(const std::vector<T>& host) : n(host.size()) {
        CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
        set(host);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() { CUDA_CHECK(cudaFree(p)); }
    void set(const std::vector<T>& host) {
        CUDA_CHECK(cudaMemcpy(p, host.data(), n * sizeof(T), cudaMemcpyHostToDevice));
    }
    void zero() {
        CUDA_CHECK(cudaMemset(p, 0, n * sizeof(T)));
    }
    std::vector<T> host() const {
        std::vector<T> h(n);
        CUDA_CHECK(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
    operator T*() const { return p; }
};

static uint64_t g_rng = 0x5EED0123456789ABULL;

static float rng_normal() {
    const float u = rng_uniform(g_rng, 1e-7f, 1.0f);
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * rng_uniform(g_rng, 0.0f, 1.0f));
}

static std::vector<__nv_bfloat16> rand_bf16(size_t n, float sigma, float mean = 0.0f) {
    std::vector<__nv_bfloat16> v(n);
    for (auto& x : v) x = __float2bfloat16(mean + sigma * rng_normal());
    return v;
}

static std::vector<__half> rand_half(size_t n, float sigma) {
    std::vector<__half> v(n);
    for (auto& x : v) x = __float2half(sigma * rng_normal());
    return v;
}

static std::vector<float> rand_f32(size_t n, float sigma, float mean = 0.0f) {
    std::vector<float> v(n);
    for (auto& x : v) x = mean + sigma * rng_normal();
    return v;
}

static std::vector<float> to_f32(const std::vector<__half>& h) {
    std::vector<float> v(h.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = __half2float(h[i]);
    return v;
}

static std::vector<uint8_t> rand_u8(size_t n) {
    std::vector<uint8_t> v(n);
    for (auto& x : v) x = static_cast<uint8_t>(rng_next(g_rng) >> 24);
    return v;
}

static std::vector<uint8_t> rand_u8_range(size_t n, int lo, int count) {
    std::vector<uint8_t> v = rand_u8(n);
    for (auto& x : v) x = static_cast<uint8_t>(lo + x % count);
    return v;
}

static float as_f32(float x) { return x; }
static float as_f32(__half x) { return __half2float(x); }
static float as_f32(__nv_bfloat16 x) { return __bfloat162float(x); }

struct RelErr {
    double total = 0.0;   // ||a - b|| / ||b|| over everything
    double worst = 0.0;   // the same for the worst row
    double max_abs = 0.0;
    bool finite = true;
};

template <typename T>
static RelErr rel_err(const std::vector<T>& a, const std::vector<T>& b, size_t row, const std::vector<char>* skip = nullptr) {
    RelErr r;
    double e_all = 0.0, s_all = 0.0;
    for (size_t i = 0; i < a.size() / row; ++i) {
        if (skip && (*skip)[i]) continue;
        double e = 0.0, s = 0.0;
        for (size_t j = i * row; j < (i + 1) * row; ++j) {
            const double x = as_f32(a[j]), y = as_f32(b[j]);
            // nvcc's --use_fast_math covers device code only, so isfinite works here.
            if (!std::isfinite(x) || !std::isfinite(y)) r.finite = false;
            e += (x - y) * (x - y);
            s += y * y;
            r.max_abs = std::max(r.max_abs, std::fabs(x - y));
        }
        r.worst = std::max(r.worst, std::sqrt(e / (s + 1e-30)));
        e_all += e;
        s_all += s;
    }
    if (s_all == 0.0) r.finite = false; // an all-zero reference would make every check vacuous
    r.total = std::sqrt(e_all / (s_all + 1e-30));
    return r;
}

// Prints the measured error, so that tolerances can be reviewed, and fails above the limits.
// Limits are 1.5-3x the largest error seen over 8 random seeds on an RTX 5090.
static bool check_err(const char* what, const RelErr& r, double tol_total, double tol_worst) {
    printf("    %-44s rel %.1e (max %.0e)  worst row %.1e (max %.0e)\n", what, r.total, tol_total, r.worst, tol_worst);
    TEST_CHECK(r.finite, "%s: non-finite values or all-zero reference", what);
    TEST_CHECK(r.total <= tol_total && r.worst <= tol_worst, "%s: error above tolerance", what);
    return true;
}

static int decode_width(int step) { return 1 + (step * 5) % MTP_BLOCK_SIZE; }

static LinearWeight nvfp4_weight(const DevBuf<uint8_t>& data, const DevBuf<uint8_t>& scales, int rows, int cols) {
    LinearWeight w;
    w.kind = WeightKind::NVFP4;
    w.rows = rows;
    w.cols = cols;
    w.data = data.p;
    w.scales = scales.p;
    w.global_scale = 0.004f;
    return w;
}

// E4M3 block scales 0.25..0.94.
static std::vector<uint8_t> rand_nvfp4_scales(size_t n) { return rand_u8_range(n, 0x28, 16); }

// ============================================================================
// Test (d): prefill kernels vs decode kernels on the same random inputs
// ============================================================================

static bool test_prefill_decode_dense(cudaStream_t stream) {
    constexpr int B = 45; // 32-row tile + partial tile
    struct Shape { int rows, cols; };
    for (const Shape sh : {Shape{HIDDEN, Q_DIM}, Shape{Q_DIM + R_DIM + Q_DIM + NUM_HEADS, HIDDEN}}) {
        const size_t elems = static_cast<size_t>(sh.rows) * sh.cols;
        const std::vector<__half> xh = rand_half(static_cast<size_t>(B) * sh.cols, 1.0f);
        DevBuf<__half> x_h(xh);
        DevBuf<float> x_f(to_f32(xh));
        DevBuf<__half> w_scratch(elems);
        for (const WeightKind kind : {WeightKind::NVFP4, WeightKind::FP8, WeightKind::BF16}) {
            DevBuf<uint8_t> nv_data(kind == WeightKind::NVFP4 ? rand_u8(elems / 2) : std::vector<uint8_t>(1));
            DevBuf<uint8_t> nv_scales(kind == WeightKind::NVFP4 ? rand_nvfp4_scales(elems / 16) : std::vector<uint8_t>(1));
            // E4M3 codes 0x00..0x77: finite and positive or, with the sign bit, negative.
            std::vector<uint8_t> codes(1);
            if (kind == WeightKind::FP8) {
                codes = rand_u8(elems);
                for (auto& c : codes) c = static_cast<uint8_t>((c & 0x80) | ((c & 0x7f) % 0x78));
            }
            DevBuf<uint8_t> fp8_data(codes);
            DevBuf<float> fp8_scales(std::vector<float>(sh.rows, 1e-4f));
            DevBuf<__nv_bfloat16> bf_data(kind == WeightKind::BF16 ? rand_bf16(elems, 0.02f) : std::vector<__nv_bfloat16>(1));

            LinearWeight w = nvfp4_weight(nv_data, nv_scales, sh.rows, sh.cols);
            w.kind = kind;
            if (kind == WeightKind::FP8) { w.data = fp8_data.p; w.row_scales = fp8_scales.p; }
            if (kind == WeightKind::BF16) w.data = bf_data.p;

            DevBuf<float> y_pre(static_cast<size_t>(B) * sh.rows), y_dec(static_cast<size_t>(B) * sh.rows);
            launch_prefill_gemm_h(w, x_h, y_pre, w_scratch, B, stream);
            for (int p = 0, step = 0; p < B; ++step) {
                const int b = std::min(decode_width(step), B - p);
                const size_t xo = static_cast<size_t>(p) * sh.cols, yo = static_cast<size_t>(p) * sh.rows;
                if (kind == WeightKind::BF16) launch_linear(w, x_f + xo, y_dec + yo, b, false, stream);
                else launch_linear_h(w, x_h + xo, y_dec + yo, b, false, stream);
                p += b;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            char name[96];
            snprintf(name, sizeof(name), "dense %s %dx%d",
                     kind == WeightKind::NVFP4 ? "nvfp4" : kind == WeightKind::FP8 ? "fp8" : "bf16", sh.rows, sh.cols);
            if (!check_err(name, rel_err(y_pre.host(), y_dec.host(), sh.rows), 5e-4, 1e-3)) return false;
        }
    }
    printf("[PASS] test_prefill_decode_dense\n");
    return true;
}

static bool test_prefill_decode_controller(cudaStream_t stream) {
    constexpr int B = 40;
    constexpr size_t N = static_cast<size_t>(B) * HIDDEN;
    constexpr int DOWN_K = 2 * HIDDEN;
    DevBuf<uint8_t> dd(rand_u8(GATE_RANK * DOWN_K / 2)), ds(rand_nvfp4_scales(GATE_RANK * DOWN_K / 16));
    DevBuf<uint8_t> fd(rand_u8(HIDDEN * GATE_RANK / 2)), fs(rand_nvfp4_scales(HIDDEN * GATE_RANK / 16));
    DevBuf<uint8_t> gd(rand_u8(HIDDEN * GATE_RANK / 2)), gs(rand_nvfp4_scales(HIDDEN * GATE_RANK / 16));
    ControllerWeights cw;
    cw.down_nvfp4 = nvfp4_weight(dd, ds, GATE_RANK, DOWN_K);
    cw.forget_nvfp4 = nvfp4_weight(fd, fs, HIDDEN, GATE_RANK);
    cw.gain_nvfp4 = nvfp4_weight(gd, gs, HIDDEN, GATE_RANK);

    DevBuf<float> x(rand_f32(N, 1.0f)), saved(rand_f32(N, 1.0f)), prior(rand_f32(N, 1.0f)), query(rand_f32(HIDDEN, 1.0f));
    DevBuf<__nv_bfloat16> post_norm(rand_bf16(HIDDEN, 0.1f, 1.0f));
    DevBuf<float> msg(N), d(B * GATE_RANK), f(N), g(N), out(N);
    DevBuf<__half> cat(2 * N), d_h(B * GATE_RANK), w_scratch(GATE_RANK * DOWN_K), h_pre(N), h_dec(N);

    launch_prefill_controller_one(x, saved, prior, query, cw, post_norm, nullptr, h_pre, msg, cat, d, d_h, f, g,
                                  w_scratch, B, stream);
    for (int p = 0, step = 0; p < B; ++step) {
        const int b = std::min(decode_width(step), B - p);
        const size_t o = static_cast<size_t>(p) * HIDDEN;
        float* xs[3] = {x + o, nullptr, nullptr};
        float* outs[3] = {out + o, nullptr, nullptr};
        __half* outs_h[3] = {h_dec + o, nullptr, nullptr};
        const float* queries[3] = {query, nullptr, nullptr};
        const ControllerWeights* cws[3] = {&cw, nullptr, nullptr};
        const __nv_bfloat16* norms[3] = {post_norm, nullptr, nullptr};
        launch_controller_nvfp4_batched(xs, saved + o, prior + o, queries, cws, norms, outs, outs_h, 1, msg, cat, d_h, b, stream);
        p += b;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!check_err("controller nvfp4", rel_err(h_pre.host(), h_dec.host(), HIDDEN), 3e-4, 5e-4)) return false;
    printf("[PASS] test_prefill_decode_controller\n");
    return true;
}

static bool test_prefill_decode_sconv(cudaStream_t stream) {
    // Chunks below, between and above the 16-slot ring and 32-row sizes, with and without ablation.
    std::vector<float> dir = rand_f32(HIDDEN, 1.0f);
    double norm = 0.0;
    for (float v : dir) norm += static_cast<double>(v) * v;
    for (float& v : dir) v = static_cast<float>(v / std::sqrt(norm));
    DevBuf<float> abl_r(dir), abl_d(rand_f32(HIDDEN, 0.02f)), abl_p(std::vector<float>{0.8f, 0.1f, -1e9f, 0.0f});
    DevBuf<__nv_bfloat16> w(rand_bf16(HIDDEN * 4, 0.3f));
    DevBuf<int32_t> d_pos(1);
    for (const int chunk : {8, 24, 40}) {
        for (const bool ablate : {false, true}) {
            const int total = 3 * chunk;
            const size_t n = static_cast<size_t>(total) * HIDDEN;
            DevBuf<float> src(rand_f32(n, 1.0f)), res(rand_f32(n, 1.0f)), o_pre(n), o_dec(n);
            DevBuf<float> r_pre(SCONV_RING_SLOTS * HIDDEN), r_dec(SCONV_RING_SLOTS * HIDDEN);
            const float* ar = ablate ? abl_r.p : nullptr;
            const float* ad = ablate ? abl_d.p : nullptr;
            const float* ap = ablate ? abl_p.p : nullptr;
            for (int p = 0; p < total; p += chunk) {
                const size_t o = static_cast<size_t>(p) * HIDDEN;
                d_pos.set({p});
                launch_prefill_sconv_post_res(src + o, 0, w, r_pre, res + o, o_pre + o, nullptr, nullptr, nullptr, 0, 0,
                                              chunk, d_pos, ar, ad, ap, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            for (int p = 0, step = 0; p < total; ++step) {
                const int b = std::min(decode_width(step), total - p);
                const size_t o = static_cast<size_t>(p) * HIDDEN;
                d_pos.set({p});
                launch_mega_mlp_post_res(src + o, false, w, r_dec, res + o, o_dec + o, b, d_pos, ar, ad, ap, stream);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                p += b;
            }
            char name[96];
            snprintf(name, sizeof(name), "sconv residual chunk=%d ablate=%d", chunk, ablate ? 1 : 0);
            if (!check_err(name, rel_err(o_pre.host(), o_dec.host(), HIDDEN), 1e-7, 1e-7)) return false;
            TEST_CHECK(r_pre.host() == r_dec.host(), "%s: sconv rings differ", name);
        }
    }
    printf("[PASS] test_prefill_decode_sconv\n");
    return true;
}

// Weights shared by the attention tests.
struct AttnWeights {
    DevBuf<__nv_bfloat16> ks{rand_bf16(4 * KV_DIM, 0.3f)}, vs{rand_bf16(4 * KV_DIM, 0.3f)};
    DevBuf<__nv_bfloat16> kp{rand_bf16(32 * HIDDEN, 0.005f)}, vp{rand_bf16(32 * HIDDEN, 0.005f)};
    DevBuf<__nv_bfloat16> q_clip{rand_bf16(Q_DIM, 0.1f, 1.0f)}, r_clip{rand_bf16(R_DIM, 0.1f, 1.0f)};
    DevBuf<__nv_bfloat16> rel{rand_bf16(D_REL * REL_EXTENT, 0.2f)};
};

constexpr size_t QRGS_ROW = Q_DIM + R_DIM + Q_DIM + NUM_HEADS;
constexpr int LOCAL_CHUNK_MAX = 256; // same as PREFILL_LOCAL_ATTN_SUB in src/engine.hpp
constexpr int LOCAL_CAP = SWA_WINDOW + LOCAL_CHUNK_MAX;

// Caches, rings and outputs of one attention path. BF16 is the largest format, so it sizes the caches.
struct AttnState {
    DevBuf<float> k_ring, v_ring, qrgs;
    DevBuf<uint8_t> kc, vc;
    DevBuf<__half> k_sc, v_sc, out;
    AttnState(int slots, size_t cache_tokens, size_t rows)
        : k_ring(static_cast<size_t>(slots) * SCONV_RING_SLOTS * KV_DIM),
          v_ring(static_cast<size_t>(slots) * SCONV_RING_SLOTS * KV_DIM), qrgs(rows * QRGS_ROW),
          kc(cache_tokens * KV_DIM * 2), vc(cache_tokens * KV_DIM * 2),
          k_sc(cache_tokens * KV_Q4_SCALES_PER_TOK), v_sc(cache_tokens * KV_Q4_SCALES_PER_TOK), out(rows * Q_DIM) {}
};

// Shuffled physical pages: a wrong page lookup must not go unnoticed.
static std::vector<int32_t> shuffled_pages(int n) {
    std::vector<int32_t> p(n);
    for (int i = 0; i < n; ++i) p[i] = i;
    for (int i = n - 1; i > 0; --i) std::swap(p[i], p[rng_next(g_rng) % static_cast<uint64_t>(i + 1)]);
    return p;
}

static double differing_fraction(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) d += a[i] != b[i];
    return static_cast<double>(d) / static_cast<double>(a.size());
}

static bool run_prefill_decode_attention(const AttnWeights& w, bool global, KVFormat fmt, int T, int chunk, cudaStream_t stream) {
    const int cap = global ? 2048 : LOCAL_CAP; // local: T > cap also covers the cache wrap
    std::vector<int32_t> pt_host = shuffled_pages(cap / KV_PAGE_SIZE);
    pt_host.resize(MAX_KV_PAGES, 0);
    DevBuf<int32_t> page_table(pt_host);
    const int32_t* pt = global ? page_table.p : nullptr;
    const int window = global ? 0 : SWA_WINDOW;

    // The dynamic sconv taps come from FP16 inputs in prefill and FP32 inputs in decode. FP16-exact
    // inputs remove that rounding difference, so quantized caches can be compared tightly.
    const std::vector<__half> kin = rand_half(static_cast<size_t>(T) * HIDDEN, 1.0f), vin = rand_half(static_cast<size_t>(T) * HIDDEN, 1.0f);
    DevBuf<__half> kin_h(kin), vin_h(vin);
    DevBuf<float> kin_f(to_f32(kin)), vin_f(to_f32(vin));
    DevBuf<float> k_proj(rand_f32(static_cast<size_t>(T) * KV_DIM, 1.0f)), v_proj(rand_f32(static_cast<size_t>(T) * KV_DIM, 1.0f));
    const std::vector<float> qrgs = rand_f32(static_cast<size_t>(T) * QRGS_ROW, 1.0f);
    AttnState pre(1, cap, T), dec(1, cap, T);
    pre.qrgs.set(qrgs);
    dec.qrgs.set(qrgs);
    DevBuf<float> taps(static_cast<size_t>(chunk) * 64), split(SPLIT_BUFFER_FLOATS);
    DevBuf<__half> w_scratch(32 * HIDDEN);
    DevBuf<int32_t> d_pos(1);

    for (int p = 0; p < T;) {
        const int b = std::min(chunk, T - p);
        d_pos.set({p});
        float* q = pre.qrgs + static_cast<size_t>(p) * QRGS_ROW;
        float* kp = k_proj + static_cast<size_t>(p) * KV_DIM;
        float* vp = v_proj + static_cast<size_t>(p) * KV_DIM;
        if (global) {
            launch_prefill_global_sconv_prep_store(
                q, kp, vp, kin_h + static_cast<size_t>(p) * HIDDEN, vin_h + static_cast<size_t>(p) * HIDDEN,
                w.ks, w.vs, w.kp, w.vp, pre.k_ring, pre.v_ring, w.q_clip, w.r_clip, pre.kc, pre.vc, pre.k_sc, pre.v_sc,
                fmt, cap, taps, w_scratch, b, d_pos, stream, pt);
        } else {
            launch_prefill_local_sconv_prep_store(
                q, kp, vp, w.ks, w.vs, pre.k_ring, pre.v_ring, w.q_clip, w.r_clip,
                reinterpret_cast<__nv_bfloat16*>(pre.kc.p), reinterpret_cast<__nv_bfloat16*>(pre.vc.p), cap, b, d_pos, stream);
        }
        launch_prefill_flash_attn_tc(q, w.rel, pre.kc, pre.vc, pre.k_sc, pre.v_sc, fmt, pre.out + static_cast<size_t>(p) * Q_DIM,
                                     cap, window, b, d_pos, stream, pt);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        p += b;
    }
    for (int p = 0, step = 0; p < T; ++step) {
        const int b = std::min(decode_width(step), T - p);
        d_pos.set({p});
        float* q = dec.qrgs + static_cast<size_t>(p) * QRGS_ROW;
        const float* kp = k_proj + static_cast<size_t>(p) * KV_DIM;
        const float* vp = v_proj + static_cast<size_t>(p) * KV_DIM;
        if (global) {
            launch_mega_global_sconv_prep_store(
                q, kp, vp, kin_f + static_cast<size_t>(p) * HIDDEN, vin_f + static_cast<size_t>(p) * HIDDEN,
                w.ks, w.vs, w.kp, w.vp, dec.k_ring, dec.v_ring, w.q_clip, w.r_clip, dec.kc, dec.vc, dec.k_sc, dec.v_sc,
                fmt, cap, b, d_pos, stream, nullptr, pt);
        } else {
            launch_mega_local_sconv_prep_store(
                q, kp, vp, w.ks, w.vs, dec.k_ring, dec.v_ring, w.q_clip, w.r_clip,
                reinterpret_cast<__nv_bfloat16*>(dec.kc.p), reinterpret_cast<__nv_bfloat16*>(dec.vc.p), cap, b, d_pos, stream);
        }
        launch_relative_attention_gated(q, w.rel, dec.kc, dec.vc, dec.k_sc, dec.v_sc, fmt, split, nullptr,
                                        dec.out + static_cast<size_t>(p) * Q_DIM, cap, window, b, d_pos, stream, pt);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        p += b;
    }

    char name[96];
    snprintf(name, sizeof(name), "%s attention %s T=%d chunk=%d", global ? "global" : "local", kv_format_name(fmt), T, chunk);
    // Rounding can still move a few cached codes by one step, which shows up in single heads.
    const bool q4 = fmt == KVFormat::Q4 || fmt == KVFormat::Q4D4;
    const double tol_total = q4 ? 1.5e-3 : 5e-4;
    const double tol_head = q4 ? 6e-2 : fmt == KVFormat::FP8 ? 1.5e-2 : 2e-3;
    if (!check_err(name, rel_err(pre.out.host(), dec.out.host(), HEAD_DIM), tol_total, tol_head)) return false;
    TEST_CHECK(pre.qrgs.host() == dec.qrgs.host(), "%s: clipped Q/R differ", name);
    TEST_CHECK(pre.k_ring.host() == dec.k_ring.host() && pre.v_ring.host() == dec.v_ring.host(), "%s: K/V rings differ", name);
    const double dk = differing_fraction(pre.kc.host(), dec.kc.host()), dv = differing_fraction(pre.vc.host(), dec.vc.host());
    TEST_CHECK(dk <= 5e-4 && dv <= 5e-4, "%s: cache bytes differ (K %.1e, V %.1e)", name, dk, dv);
    return true;
}

static bool test_prefill_decode_attention(cudaStream_t stream) {
    const AttnWeights w;
    // T crosses the 1024-token relative extent / window, and the local cache wrap at 1280.
    if (!run_prefill_decode_attention(w, false, KVFormat::BF16, 1400, 24, stream)) return false;
    if (!run_prefill_decode_attention(w, false, KVFormat::BF16, 1400, LOCAL_CHUNK_MAX, stream)) return false;
    for (const KVFormat fmt : {KVFormat::BF16, KVFormat::FP8, KVFormat::Q4, KVFormat::Q4D4}) {
        if (!run_prefill_decode_attention(w, true, fmt, 1400, fmt == KVFormat::Q4 ? 37 : 1024, stream)) return false;
    }
    printf("[PASS] test_prefill_decode_attention\n");
    return true;
}

static bool test_prefill_decode_moe(cudaStream_t stream) {
    // The router bias confines routing to the first E experts, so only those need weights.
    constexpr int E = 12;
    constexpr int B = 520; // several tiles per expert plus partial tiles
    constexpr size_t UP = static_cast<size_t>(E) * 2 * INTERMEDIATE * HIDDEN;
    constexpr size_t DOWN = static_cast<size_t>(E) * HIDDEN * INTERMEDIATE;
    std::vector<float> bias = rand_f32(NUM_EXPERTS, 0.05f);
    for (int e = 0; e < E; ++e) bias[e] += 2.0f;
    DevBuf<float> d_bias(bias);
    DevBuf<uint8_t> rd(rand_u8(NUM_EXPERTS * HIDDEN / 2)), rs(rand_nvfp4_scales(NUM_EXPERTS * HIDDEN / 16));
    const LinearWeight router = nvfp4_weight(rd, rs, NUM_EXPERTS, HIDDEN);
    DevBuf<__half> x(rand_half(static_cast<size_t>(B) * HIDDEN, 0.3f)), w_scratch(NUM_EXPERTS * HIDDEN);

    for (const bool nvfp4 : {true, false}) {
        auto codes = [&](size_t n) {
            std::vector<uint8_t> c = rand_u8(nvfp4 ? n / 2 : n);
            if (!nvfp4) for (auto& v : c) v = static_cast<uint8_t>((v & 0x80) | ((v & 0x7f) % 0x78));
            return c;
        };
        auto scales = [&](size_t n) { return nvfp4 ? rand_nvfp4_scales(n / 16) : rand_u8_range(n / 32, 127 - 12, 4); };
        DevBuf<uint8_t> up_d(codes(UP)), up_s(scales(UP)), down_d(codes(DOWN)), down_s(scales(DOWN));
        std::vector<float> es(NUM_EXPERTS);
        for (int e = 0; e < NUM_EXPERTS; ++e) es[e] = 0.004f * static_cast<float>(1 + e % 4);
        DevBuf<float> expert_scale(es);
        ExpertBank up, down;
        up.is_nvfp4 = down.is_nvfp4 = nvfp4;
        up.rows = 2 * INTERMEDIATE; up.cols = HIDDEN; up.data = up_d; up.scales = up_s;
        down.rows = HIDDEN; down.cols = INTERMEDIATE; down.data = down_d; down.scales = down_s;
        up.expert_scale = down.expert_scale = nvfp4 ? expert_scale.p : nullptr;

        constexpr size_t R = static_cast<size_t>(B) * TOP_K;
        DevBuf<float> logits(static_cast<size_t>(B) * NUM_EXPERTS), logits_dec(MTP_BLOCK_SIZE * NUM_EXPERTS);
        DevBuf<int32_t> ids_pre(R), ids_dec(R), offsets(1024), sorted_tok(R), sorted_slot(R);
        DevBuf<float> w_pre(R), w_dec(R), sorted_w(R), o_pre(static_cast<size_t>(B) * HIDDEN), o_dec(static_cast<size_t>(B) * HIDDEN);
        DevBuf<__half> act(R * INTERMEDIATE), act_dec(static_cast<size_t>(MTP_BLOCK_SIZE) * TOP_K * INTERMEDIATE);

        launch_prefill_gemm_h(router, x, logits, w_scratch, B, stream);
        launch_prefill_route_and_sort(logits, d_bias, ids_pre, w_pre, offsets, sorted_tok, sorted_slot, sorted_w, B, stream);
        launch_prefill_moe_gate_up_h(up, x, offsets, sorted_tok, sorted_slot, act, B, stream);
        launch_prefill_moe_down_h(down, act, offsets, sorted_tok, sorted_slot, sorted_w, o_pre, B, stream);
        for (int p = 0, step = 0; p < B; ++step) {
            const int b = std::min(decode_width(step), B - p);
            const __half* xb = x + static_cast<size_t>(p) * HIDDEN;
            int32_t* ids = ids_dec + p * TOP_K;
            float* rw = w_dec + p * TOP_K;
            launch_route_topk_nvfp4(xb, router, d_bias, logits_dec, ids, rw, nullptr, nullptr, b, stream);
            launch_moe_gate_up_h(up, xb, ids, nullptr, act_dec, b, stream);
            launch_moe_down_h(down, act_dec, ids, rw, nullptr, o_dec + static_cast<size_t>(p) * HIDDEN, b, stream, true);
            p += b;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Router logits of the two paths round differently, so near-ties may pick another 8th expert.
        std::vector<int32_t> ia = ids_pre.host(), ib = ids_dec.host();
        const std::vector<float> lg = logits.host();
        std::vector<char> differs(B, 0);
        int n_diff = 0;
        for (int r = 0; r < B; ++r) {
            std::sort(ia.begin() + r * TOP_K, ia.begin() + (r + 1) * TOP_K);
            std::sort(ib.begin() + r * TOP_K, ib.begin() + (r + 1) * TOP_K);
            TEST_CHECK(ia[r * TOP_K] >= 0 && ia[(r + 1) * TOP_K - 1] < E, "row %d routed outside the biased experts", r);
            if (std::equal(ia.begin() + r * TOP_K, ia.begin() + (r + 1) * TOP_K, ib.begin() + r * TOP_K)) continue;
            differs[r] = 1;
            ++n_diff;
            std::vector<float> score(NUM_EXPERTS);
            for (int e = 0; e < NUM_EXPERTS; ++e) score[e] = 1.0f / (1.0f + std::exp(-lg[static_cast<size_t>(r) * NUM_EXPERTS + e])) + bias[e];
            std::sort(score.begin(), score.end(), [](float a, float b) { return a > b; });
            TEST_CHECK(score[TOP_K - 1] - score[TOP_K] <= 2e-4f, "row %d: expert sets differ with a score gap of %.1e", r, score[TOP_K - 1] - score[TOP_K]);
        }
        TEST_CHECK(n_diff <= B / 50, "%d of %d rows route differently", n_diff, B);
        // MXFP8 decode rounds activations and weights to BF16, prefill to FP16: about 3e-3.
        const double tol = nvfp4 ? 5e-4 : 6e-3;
        if (!check_err(nvfp4 ? "moe nvfp4" : "moe mxfp8", rel_err(o_pre.host(), o_dec.host(), HIDDEN, &differs), tol, tol)) return false;

        // The order in which experts and rows are summed must not show in the result.
        const std::vector<float> want = o_pre.host();
        const std::vector<int32_t> off = offsets.host(), tok0 = sorted_tok.host(), slot0 = sorted_slot.host();
        const std::vector<float> w0 = sorted_w.host();
        for (int run = 0; run < 8; ++run) {
            std::vector<int32_t> tok = tok0, slot = slot0;
            std::vector<float> w = w0;
            for (int e = 0; e < NUM_EXPERTS; ++e) {
                const int n = off[e + 1] - off[e];
                for (int i = 0; i < n; ++i) {
                    const int src = off[e] + (i + run * 37) % n, dst = off[e] + (run & 1 ? n - 1 - i : i);
                    tok[dst] = tok0[src]; slot[dst] = slot0[src]; w[dst] = w0[src];
                }
            }
            DevBuf<int32_t> d_tok(tok), d_slot(slot);
            DevBuf<float> d_w(w);
            launch_prefill_moe_gate_up_h(up, x, offsets, d_tok, d_slot, act, B, stream);
            launch_prefill_moe_down_h(down, act, offsets, d_tok, d_slot, d_w, o_pre, B, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const std::vector<float> got = o_pre.host();
            TEST_CHECK(std::memcmp(got.data(), want.data(), got.size() * sizeof(float)) == 0, "moe output depends on summing order (run %d)", run);
        }
    }
    printf("[PASS] test_prefill_decode_moe\n");
    return true;
}

// ============================================================================
// Test (e): batched decode attention equals single-slot decode attention bit for bit
// ============================================================================

struct BatchCase {
    std::vector<int> pos, width;
    int ctx_bucket;
    int qbox_topk;
};

static bool run_batched_vs_single(const AttnWeights& w, bool global, KVFormat fmt, const BatchCase& c, cudaStream_t stream) {
    const int n_seq = static_cast<int>(c.pos.size());
    const int cap = global ? 8192 : LOCAL_CAP;
    const size_t cache_tokens = global ? cap : static_cast<size_t>(MAX_BATCH_SLOTS) * cap;
    const bool qbox = c.qbox_topk > 0;

    std::vector<int32_t> pages = shuffled_pages(cap / KV_PAGE_SIZE), pt(static_cast<size_t>(MAX_BATCH_SLOTS) * MAX_KV_PAGES, 0);
    std::vector<int> slot(n_seq);
    std::vector<BatchSeqMeta> seq_meta;
    std::vector<BatchTokenMeta> tok_meta;
    size_t next_page = 0;
    int max_w = 0;
    for (int i = 0; i < n_seq; ++i) {
        slot[i] = (i * 3 + 1) % MAX_BATCH_SLOTS;
        if (global) {
            for (int p = 0; p * KV_PAGE_SIZE < c.pos[i] + c.width[i]; ++p) {
                TEST_CHECK(next_page < pages.size(), "test cache too small");
                pt[static_cast<size_t>(slot[i]) * MAX_KV_PAGES + p] = pages[next_page++];
            }
        }
        seq_meta.push_back({slot[i], c.pos[i], static_cast<int32_t>(tok_meta.size()), c.width[i]});
        for (int j = 0; j < c.width[i]; ++j) tok_meta.push_back({slot[i], c.pos[i] + j, j, i});
        max_w = std::max(max_w, c.width[i]);
    }
    const int B = static_cast<int>(tok_meta.size());
    TEST_CHECK(B <= MTP_BLOCK_SIZE, "at most %d rows per batched step", MTP_BLOCK_SIZE);
    DevBuf<int32_t> page_table(pt), d_pos(1);
    DevBuf<BatchSeqMeta> d_seq(seq_meta);
    DevBuf<BatchTokenMeta> d_tok(tok_meta);

    const std::vector<float> qrgs = rand_f32(B * QRGS_ROW, 1.0f);
    DevBuf<float> k_proj(rand_f32(static_cast<size_t>(B) * KV_DIM, 1.0f)), v_proj(rand_f32(static_cast<size_t>(B) * KV_DIM, 1.0f));
    DevBuf<float> k_in(rand_f32(static_cast<size_t>(B) * HIDDEN, 1.0f)), v_in(rand_f32(static_cast<size_t>(B) * HIDDEN, 1.0f));
    // History blocks are reused with a rotating offset to keep the inputs small.
    constexpr int HIST = 256;
    DevBuf<float> hk(rand_f32(HIST * KV_DIM, 1.0f)), hv(rand_f32(HIST * KV_DIM, 1.0f)), hx(rand_f32(HIST * HIDDEN, 1.0f));
    DevBuf<float> hq(MTP_BLOCK_SIZE * QRGS_ROW), split(SPLIT_BUFFER_FLOATS);

    const int sel_stride = static_cast<int>(qbox_sel_capacity(static_cast<uint32_t>(c.qbox_topk)));
    DevBuf<int32_t> sel_pages(static_cast<size_t>(MAX_BATCH_SLOTS) * NUM_KV_HEADS * std::max(1, sel_stride));
    DevBuf<int32_t> sel_counts(MAX_BATCH_SLOTS * NUM_KV_HEADS);

    AttnState batched(MAX_BATCH_SLOTS, cache_tokens, B), single(MAX_BATCH_SLOTS, cache_tokens, B);
    for (AttnState* s : {&batched, &single}) {
        s->qrgs.set(qrgs);
        DevBuf<KVPageBox> boxes(static_cast<size_t>(cap / KV_PAGE_SIZE) * NUM_KV_HEADS);
        KVPageBox* qb = qbox ? boxes.p : nullptr;
        auto store_one = [&](int i, int p, int b, float* q, const float* kp, const float* vp, const float* ki, const float* vi) {
            const size_t ring = static_cast<size_t>(slot[i]) * SCONV_RING_SLOTS * KV_DIM;
            const size_t local = static_cast<size_t>(slot[i]) * cap * KV_DIM;
            d_pos.set({p});
            if (global) {
                launch_mega_global_sconv_prep_store(
                    q, kp, vp, ki, vi, w.ks, w.vs, w.kp, w.vp, s->k_ring + ring, s->v_ring + ring, w.q_clip, w.r_clip,
                    s->kc, s->vc, s->k_sc, s->v_sc, fmt, cap, b, d_pos, stream, nullptr,
                    page_table + static_cast<size_t>(slot[i]) * MAX_KV_PAGES, nullptr, qb);
            } else {
                launch_mega_local_sconv_prep_store(
                    q, kp, vp, w.ks, w.vs, s->k_ring + ring, s->v_ring + ring, w.q_clip, w.r_clip,
                    reinterpret_cast<__nv_bfloat16*>(s->kc.p) + local, reinterpret_cast<__nv_bfloat16*>(s->vc.p) + local,
                    cap, b, d_pos, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        };
        for (int i = 0; i < n_seq; ++i) {
            for (int p = 0; p < c.pos[i];) {
                const int b = std::min(MTP_BLOCK_SIZE, c.pos[i] - p);
                const size_t o = static_cast<size_t>((p * 5 + i * 24) % (HIST - MTP_BLOCK_SIZE));
                store_one(i, p, b, hq, hk + o * KV_DIM, hv + o * KV_DIM, hx + o * HIDDEN, hx + o * HIDDEN);
                p += b;
            }
        }
        if (s == &batched) {
            if (global) {
                launch_mega_global_sconv_prep_store(
                    s->qrgs, k_proj, v_proj, k_in, v_in, w.ks, w.vs, w.kp, w.vp, s->k_ring, s->v_ring, w.q_clip, w.r_clip,
                    s->kc, s->vc, s->k_sc, s->v_sc, fmt, cap, B, d_pos, stream, d_tok, page_table, nullptr, qb);
            } else {
                launch_mega_local_sconv_prep_store(
                    s->qrgs, k_proj, v_proj, w.ks, w.vs, s->k_ring, s->v_ring, w.q_clip, w.r_clip,
                    reinterpret_cast<__nv_bfloat16*>(s->kc.p), reinterpret_cast<__nv_bfloat16*>(s->vc.p), cap, B, d_pos, stream, d_tok);
            }
            launch_relative_attention_gated_batched(
                s->qrgs, w.rel, s->kc, s->vc, s->k_sc, s->v_sc, fmt, split, nullptr, s->out, cap, global ? 0 : SWA_WINDOW,
                B, n_seq, max_w, d_seq, d_tok, global ? page_table.p : nullptr, stream, c.ctx_bucket,
                qb, sel_pages, sel_counts, c.qbox_topk, sel_stride);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            continue;
        }
        for (int i = 0; i < n_seq; ++i) {
            const size_t o = static_cast<size_t>(seq_meta[i].batch_off);
            store_one(i, c.pos[i], c.width[i], s->qrgs + o * QRGS_ROW, k_proj + o * KV_DIM, v_proj + o * KV_DIM,
                      k_in + o * HIDDEN, v_in + o * HIDDEN);
            const size_t local = global ? 0 : static_cast<size_t>(slot[i]) * cap * KV_DIM * 2;
            launch_relative_attention_gated(
                s->qrgs + o * QRGS_ROW, w.rel, s->kc + local, s->vc + local, s->k_sc, s->v_sc, fmt, split, nullptr,
                s->out + o * Q_DIM, cap, global ? 0 : SWA_WINDOW, c.width[i], d_pos, stream,
                global ? page_table + static_cast<size_t>(slot[i]) * MAX_KV_PAGES : nullptr,
                qb, sel_pages, sel_counts, c.qbox_topk, sel_stride);
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }

    const std::vector<__half> a = batched.out.host(), b = single.out.host();
    char name[96];
    snprintf(name, sizeof(name), "%s %s seqs=%d rows=%d bucket=%d qbox=%d", global ? "global" : "local",
             kv_format_name(fmt), n_seq, B, c.ctx_bucket, c.qbox_topk);
    if (!check_err(name, rel_err(a, b, HEAD_DIM), 0.0, 0.0)) return false;
    TEST_CHECK(batched.kc.host() == single.kc.host() && batched.vc.host() == single.vc.host(), "%s: caches differ", name);
    return true;
}

static bool test_batched_vs_single_attention(cudaStream_t stream) {
    const AttnWeights w;
    for (const KVFormat fmt : {KVFormat::BF16, KVFormat::FP8, KVFormat::Q4, KVFormat::Q4D4}) {
        if (!run_batched_vs_single(w, true, fmt, {{300, 1100, 2490, 1023}, {1, 3, 2, 2}, 2, 0}, stream)) return false;
        if (!run_batched_vs_single(w, true, fmt, {{1500, 3000}, {7, 1}, 2, 2}, stream)) return false;
    }
    if (!run_batched_vs_single(w, true, KVFormat::FP8, {{1016, 511}, {4, 4}, 1, 0}, stream)) return false;
    if (!run_batched_vs_single(w, true, KVFormat::FP8, {{40, 200, 100, 9}, {2, 2, 2, 2}, 0, 0}, stream)) return false;
    if (!run_batched_vs_single(w, false, KVFormat::BF16, {{300, 1100, 1276, 2490}, {1, 3, 2, 2}, 2, 0}, stream)) return false;
    if (!run_batched_vs_single(w, false, KVFormat::BF16, {{2559}, {8}, 2, 0}, stream)) return false;
    if (!run_batched_vs_single(w, false, KVFormat::BF16, {{40, 200, 100, 9}, {2, 2, 2, 2}, 0, 0}, stream)) return false;
    printf("[PASS] test_batched_vs_single_attention\n");
    return true;
}

// ============================================================================
// Test (f): vision attention against a plain FP32 online-softmax reference, and encoder failure handling
// ============================================================================

// One query row per warp, scalar FP32. Grid = dim3(ceil(S / 4), VIS_HEADS), Block = 128.
__global__ void __launch_bounds__(128)
test_vis_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int S) {
    const int head = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= S) return;
    const size_t head_off = (size_t)head * S * VIS_HEAD_DIM;
    const __nv_bfloat16* qp = q + head_off + (size_t)row * VIS_HEAD_DIM + lane;
    const float q0 = __bfloat162float(qp[0]) * 0.125f, q1 = __bfloat162float(qp[32]) * 0.125f;
    float m = -1e30f, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int j = 0; j < S; ++j) {
        const __nv_bfloat16* kp = k + head_off + (size_t)j * VIS_HEAD_DIM + lane;
        const __nv_bfloat16* vp = v + head_off + (size_t)j * VIS_HEAD_DIM + lane;
        const float s = warp_sum(q0 * __bfloat162float(kp[0]) + q1 * __bfloat162float(kp[32]));
        const float m_new = fmaxf(m, s);
        const float alpha = __expf(m - m_new);
        const float p = __expf(s - m_new);
        l = l * alpha + p;
        o0 = o0 * alpha + p * __bfloat162float(vp[0]);
        o1 = o1 * alpha + p * __bfloat162float(vp[32]);
        m = m_new;
    }
    __nv_bfloat16* dst = out + (size_t)row * VIS_HIDDEN + head * VIS_HEAD_DIM + lane;
    dst[0] = __float2bfloat16(o0 / l);
    dst[32] = __float2bfloat16(o1 / l);
}

static bool test_vision_attention(cudaStream_t stream) {
    constexpr int GUARD = 256;
    // Query scales give flat, mixed, peaked and near one-hot attention.
    for (const float q_sigma : {1.0f, 4.0f, 12.0f, 300.0f}) {
        RelErr worst;
        for (const int S : {1, 5, 16, 17, 63, 64, 65, 127, 128, 129, 1025}) {
            const size_t n = static_cast<size_t>(S) * VIS_HIDDEN;
            DevBuf<__nv_bfloat16> q(rand_bf16(n, q_sigma)), k(rand_bf16(n, 1.5f)), v(rand_bf16(n, 1.0f, 0.2f));
            DevBuf<__nv_bfloat16> ref(n), out(n + GUARD);
            CUDA_CHECK(cudaMemset(out, 0x5a, (n + GUARD) * 2));
            test_vis_attn_ref_kernel<<<dim3((S + 3) / 4, VIS_HEADS), 128, 0, stream>>>(q, k, v, ref, S);
            launch_vision_attention(q, k, v, out, S, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<__nv_bfloat16> got = out.host();
            for (int i = 0; i < GUARD; ++i) TEST_CHECK(__bfloat16_as_ushort(got[n + i]) == 0x5a5a, "S=%d: write past the output", S);
            got.resize(n);
            const RelErr r = rel_err(got, ref.host(), VIS_HEAD_DIM);
            worst.finite &= r.finite;
            worst.total = std::max(worst.total, r.total);
            worst.worst = std::max(worst.worst, r.worst);
        }
        char name[96];
        snprintf(name, sizeof(name), "vision attention q_sigma=%g, S=1..1025", q_sigma);
        // BF16 output rounding alone gives about 1.7e-3 against exact arithmetic.
        if (!check_err(name, worst, 3e-3, 8e-3)) return false;
    }
    printf("[PASS] test_vision_attention\n");
    return true;
}

static bool test_vision_encode_alloc_failure(cudaStream_t stream) {
    DevBuf<__nv_bfloat16> vec(rand_bf16(VIS_INTERMEDIATE, 0.1f, 1.0f)), bias(rand_bf16(VIS_INTERMEDIATE, 0.02f));
    DevBuf<__nv_bfloat16> mat(rand_bf16(static_cast<size_t>(VIS_PROJ_HIDDEN) * VIS_PROJ_HIDDEN, 0.02f));
    VisionWeights vw; // every tensor aliases one of three random buffers
    vw.loaded = true;
    vw.class_embedding = vw.cls_position_embedding = vw.ln_pre_w = vec;
    vw.ln_pre_b = bias;
    vw.patch_embedding = vw.position_embedding = vw.proj_in = vw.proj_out = mat;
    for (VisionLayerWeights& l : vw.layers) {
        l.ln_1_w = l.ln_2_w = vec;
        l.ls_1_gamma = l.ls_2_gamma = l.ln_1_b = l.ln_2_b = l.qkv_b = l.out_proj_b = l.c_fc_b = l.c_proj_b = bias;
        l.qkv_w = l.out_proj_w = l.c_fc_w = l.c_proj_w = mat;
    }
    constexpr int ROWS = 3, COLS = 5;
    DevBuf<__nv_bfloat16> patches(rand_bf16(static_cast<size_t>(ROWS) * COLS * VIS_MERGE_SIZE * VIS_MERGE_SIZE * VIS_PATCH_DIM, 1.0f));
    DevBuf<float> before(ROWS * COLS * HIDDEN), after(ROWS * COLS * HIDDEN);
    TEST_CHECK(launch_vision_encode(vw, patches, ROWS, COLS, before, stream) == cudaSuccess, "encode failed");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 4096 x 4096 tokens need over 1 TiB of workspace. The call must fail before touching any input.
    const cudaError_t err = launch_vision_encode(vw, patches, 4096, 4096, after, stream);
    TEST_CHECK(err != cudaSuccess, "oversized encode reported success");
    TEST_CHECK(cudaGetLastError() == cudaSuccess, "allocation failure left the last error set");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    TEST_CHECK(launch_vision_encode(vw, patches, ROWS, COLS, after, stream) == cudaSuccess, "encode after failure failed");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (!check_err("vision encode after failed allocation", rel_err(after.host(), before.host(), HIDDEN), 0.0, 0.0)) return false;
    printf("[PASS] test_vision_encode_alloc_failure: returned \"%s\"\n", cudaGetErrorString(err));
    return true;
}

// ============================================================================
// Speculative decoding: width selector, and the distribution of what draft + verify emit
// ============================================================================

__global__ void test_mark_branch_kernel(int32_t* out, int32_t value) { *out = value; }

static bool test_adaptive_selector(cudaStream_t stream) {
    constexpr float TH = 0.5f; // width 2 needs conf[0] >= 0.85 * TH = 0.425
    const struct { float conf[MTP_MAX_DRAFTS]; int32_t width; } cases[] = {
        {{0.42f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 1}, // later values are stale and must not count
        {{0.43f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 2},
        {{0.9f, 0.49f, 0.9f, 0.9f, 0.9f, 0.9f, 0.9f}, 2},
        {{0.5f, 0.5f, 0.49f, 0.9f, 0.9f, 0.9f, 0.9f}, 3},
        {{0.9f, 0.9f, 0.9f, 0.49f, 0.9f, 0.9f, 0.9f}, 4},
        {{0.9f, 0.9f, 0.9f, 0.9f, 0.49f, 0.9f, 0.9f}, 5}, // conf[4] has seen draft 3, so draft 3 must be verified
        {{0.9f, 0.9f, 0.9f, 0.5f, 0.5f, 0.0f, 0.0f}, 8},
    };
    DevBuf<int32_t> anchor(std::vector<int32_t>{100}), drafts(std::vector<int32_t>{101, 102, 103, 104, 105, 106, 107});
    DevBuf<int32_t> tokens(MTP_BLOCK_SIZE), width(1), branch(1);
    DevBuf<float> conf(MTP_MAX_DRAFTS);
    AdaptiveGraph* graph = nullptr;
    CUDA_CHECK(adaptive_graph_create(anchor, drafts, conf, TH, tokens, width, stream, &graph));
    for (int bi = 0; bi < ADAPTIVE_BRANCHES; ++bi) {
        CUDA_CHECK(adaptive_graph_branch_begin(graph, bi, stream));
        test_mark_branch_kernel<<<1, 1, 0, stream>>>(branch, ADAPTIVE_WIDTHS[bi]);
        CUDA_CHECK(adaptive_graph_branch_end(stream));
    }
    CUDA_CHECK(adaptive_graph_instantiate(graph));
    for (const auto& c : cases) {
        conf.set(std::vector<float>(c.conf, c.conf + MTP_MAX_DRAFTS));
        tokens.set(std::vector<int32_t>(MTP_BLOCK_SIZE, -7));
        branch.set({-1});
        CUDA_CHECK(adaptive_graph_launch(graph, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const int32_t w = width.host()[0], ran = branch.host()[0];
        TEST_CHECK(w == c.width && ran == c.width, "expected width %d, selector chose %d and ran branch %d", c.width, w, ran);
        const std::vector<int32_t> t = tokens.host();
        for (int i = 0; i < MTP_BLOCK_SIZE; ++i)
            TEST_CHECK(t[i] == (i < w ? 100 + i : -7), "width %d: token %d is %d", w, i, t[i]);
    }
    adaptive_graph_destroy(graph);
    printf("[PASS] test_adaptive_selector: all %d branches\n", ADAPTIVE_BRANCHES);
    return true;
}

// Observed tokens against p, pooling every token whose expected count is below 5.
static bool check_distribution(const char* name, const std::vector<int32_t>& seen, const std::vector<double>& p) {
    std::vector<double> count(p.size(), 0.0);
    for (const int32_t t : seen) {
        TEST_CHECK(t >= 0 && t < static_cast<int32_t>(p.size()) && p[t] > 0.0, "%s: token %d has probability 0", name, t);
        count[t] += 1.0;
    }
    const double n = static_cast<double>(seen.size());
    double chi2 = 0.0, rest_e = 0.0, rest_c = 0.0;
    int df = -1;
    for (size_t i = 0; i < p.size(); ++i) {
        const double e = p[i] * n;
        if (e < 5.0) { rest_e += e; rest_c += count[i]; continue; }
        chi2 += (count[i] - e) * (count[i] - e) / e;
        df += 1;
    }
    if (rest_e >= 5.0) { chi2 += (rest_c - rest_e) * (rest_c - rest_e) / rest_e; df += 1; }
    const double limit = df + 5.0 * std::sqrt(2.0 * df) + 10.0; // seeds are fixed; chance level is far below 1e-6
    printf("  %-34s n=%-6.0f chi2=%.1f df=%d limit=%.1f\n", name, n, chi2, df, limit);
    TEST_CHECK(df > 0 && chi2 < limit, "%s: wrong distribution, chi2 %.1f over limit %.1f (df %d)", name, chi2, limit, df);
    return true;
}

// Runs launch_dspark_draft, the adaptive selector and the verify step on a model whose p and q are known:
// all weights are zero except the biases, plus one Markov term that makes the drafter confident after STICKY.
static bool test_speculative_distribution(cudaStream_t stream) {
    constexpr int V = 20000, VD = 18000, HOT = 40, STICKY = 0, STEPS = 6000; // V spans every sampling block
    constexpr float TH = 0.5f;
    std::vector<float> lp(V, -40.0f), lq(VD);
    for (int i = 0; i < HOT; ++i) lp[i * 487] = rng_normal();
    lp[STICKY] = 3.0f;
    // The draft vocabulary drops every 10th token, except token 0.
    std::vector<int32_t> ids, inv(V, -1);
    for (int v = 0; v < V; ++v) {
        if (v % 10 == 9 || static_cast<int>(ids.size()) == VD) continue;
        inv[v] = static_cast<int32_t>(ids.size());
        ids.push_back(v);
    }
    TEST_CHECK(static_cast<int>(ids.size()) == VD && inv[STICKY] == STICKY, "bad draft vocabulary");
    for (int j = 0; j < VD; ++j) lq[j] = lp[ids[j]] + (j == STICKY ? 0.0f : 0.7f * rng_normal());

    std::vector<__nv_bfloat16> unembed(static_cast<size_t>(V) * HIDDEN, __float2bfloat16(0.0f));
    for (int v = 0; v < V; ++v) {
        unembed[static_cast<size_t>(v) * HIDDEN] = __float2bfloat16(lp[v]);
        lp[v] = FINAL_SOFTCAP * tanhf(__bfloat162float(unembed[static_cast<size_t>(v) * HIDDEN]) / FINAL_SOFTCAP);
    }
    std::vector<__nv_bfloat16> fold(static_cast<size_t>(VD) * 256, __float2bfloat16(0.0f));
    fold[static_cast<size_t>(STICKY) * 256] = __float2bfloat16(2.5f);
    std::vector<__nv_bfloat16> w1(static_cast<size_t>(V) * MTP_MARKOV_RANK, __float2bfloat16(0.0f));
    w1[static_cast<size_t>(STICKY) * MTP_MARKOV_RANK] = __float2bfloat16(4.0f);
    std::vector<__nv_bfloat16> rnn(768 * 512, __float2bfloat16(0.0f));
    rnn[512 * 512 + 256] = __float2bfloat16(1.0f); // lat[0] = tanh(w1[prev][0])

    DevBuf<__nv_bfloat16> zero(static_cast<size_t>(2 * MTP_INTERMEDIATE) * HIDDEN), d_unembed(unembed), d_fold(fold), d_w1(w1), d_rnn(rnn);
    DevBuf<float> d_lq(lq);
    DevBuf<int32_t> d_ids(ids), d_inv(inv);
    const auto linear = [](int rows, int cols, __nv_bfloat16* data) {
        LinearWeight w;
        w.rows = rows; w.cols = cols; w.data = data;
        return w;
    };
    ModelWeights mw;
    mw.embed = mw.embed_norm = zero;
    DsparkWeights& dw = mw.dspark;
    dw.loaded = true;
    dw.mask_embed = dw.norm_w = dw.rnn_w_h = dw.rnn_w_f = dw.rnn_bias = zero;
    dw.markov_w1 = d_w1;
    dw.rnn_w_sp = d_rnn;
    dw.draft_vocab_size = VD;
    dw.draft_vocab_ids = d_ids;
    dw.unembed_draft = linear(VD, HIDDEN, zero);
    dw.fold_w = linear(VD, MTP_MARKOV_RANK, d_fold);
    dw.fold_b = d_lq;
    for (int l = 0; l < MTP_LAYERS; ++l) {
        DsparkLayerWeights& dl = dw.layers[l];
        dl.is_local = is_mtp_local_layer(l);
        dl.input_norm = dl.post_norm = dl.q_norm = dl.k_norm = zero;
        dl.w_qkv = linear(DSPARK_QKV_OUT_DIM, HIDDEN, zero);
        dl.w_o = linear(HIDDEN, Q_DIM, zero);
        dl.w_gu = linear(2 * MTP_INTERMEDIATE, HIDDEN, zero);
        dl.w_down = linear(HIDDEN, MTP_INTERMEDIATE, zero);
    }
    const LinearWeight head = linear(V, HIDDEN, d_unembed);

    constexpr int CAP = 2 * SWA_WINDOW;
    DevBuf<__nv_bfloat16> kv(static_cast<size_t>(CAP) * KV_DIM);
    void* ctx[MTP_LAYERS] = {kv, kv, kv};
    const __half* ctx_scale[MTP_LAYERS] = {};
    int cap[MTP_LAYERS] = {CAP, CAP, CAP};
    std::vector<float> xh(MTP_BLOCK_SIZE * HIDDEN, 0.0f);
    for (int b = 0; b < MTP_BLOCK_SIZE; ++b) xh[b * HIDDEN] = 1.0f;
    DevBuf<float> x(xh), split(SPLIT_BUFFER_FLOATS), ring(SCONV_RING_SLOTS * HIDDEN), ws((1 << 20) + MTP_MAX_DRAFTS * VD);
    DevBuf<float> conf(MTP_MAX_DRAFTS), probs(static_cast<size_t>(MTP_BLOCK_SIZE) * VD), q_sel(MTP_BLOCK_SIZE);
    DevBuf<float> logits(static_cast<size_t>(MTP_BLOCK_SIZE) * V), blk_val(MTP_BLOCK_SIZE * 1024);
    DevBuf<int32_t> blk_idx(MTP_BLOCK_SIZE * 1024), anchor(1), pos(1), drafts(MTP_BLOCK_SIZE), is_delta(1);
    DevBuf<int32_t> fed(MTP_BLOCK_SIZE), next(MTP_BLOCK_SIZE), emitted(MTP_BLOCK_SIZE), n_emitted(1), width(1);
    DevBuf<SampleConfig> cfg(1);

    const auto verify = [&](int B) {
        launch_lm_head_argmax(head, x, next, logits, blk_val, blk_idx, cfg, pos, drafts, probs, q_sel, is_delta, d_inv, VD, B, stream);
        launch_spec_verify(next, drafts, B, emitted, n_emitted, pos, anchor, stream);
    };
    cudaGraph_t g = nullptr;
    cudaGraphExec_t draft_exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch_dspark_draft(mw, anchor, pos, MTP_MAX_DRAFTS, ctx, ctx, ctx_scale, ctx_scale, cap, KVFormat::BF16, split, ring, ws,
                        drafts, conf, TH, cfg, probs, q_sel, is_delta, stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &g));
    CUDA_CHECK(cudaGraphInstantiate(&draft_exec, g, 0));
    CUDA_CHECK(cudaGraphDestroy(g));
    AdaptiveGraph* graph = nullptr;
    CUDA_CHECK(adaptive_graph_create(anchor, drafts, conf, TH, fed, width, stream, &graph));
    for (int bi = 0; bi < ADAPTIVE_BRANCHES; ++bi) {
        CUDA_CHECK(adaptive_graph_branch_begin(graph, bi, stream));
        verify(ADAPTIVE_WIDTHS[bi]);
        CUDA_CHECK(adaptive_graph_branch_end(stream));
    }
    CUDA_CHECK(adaptive_graph_instantiate(graph));

    struct Step { int32_t next[MTP_BLOCK_SIZE], emitted[MTP_BLOCK_SIZE], n, width; };
    const auto set_step = [&](const SampleConfig& c) {
        cfg.set({c});
        pos.set({100});
        anchor.set({STICKY});
    };
    const auto read_step = [&] {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        Step s{};
        const auto nx = next.host(), em = emitted.host();
        std::copy(nx.begin(), nx.end(), s.next);
        std::copy(em.begin(), em.end(), s.emitted);
        s.n = n_emitted.host()[0];
        s.width = width.host()[0];
        return s;
    };
    const auto spec_step = [&](const SampleConfig& c) {
        set_step(c);
        CUDA_CHECK(cudaGraphLaunch(draft_exec, stream));
        CUDA_CHECK(adaptive_graph_launch(graph, stream));
        return read_step();
    };

    const int32_t top = static_cast<int32_t>(std::max_element(lp.begin(), lp.end()) - lp.begin());
    for (const SampleConfig& c : {SampleConfig{0.0f, 1.0f, 0, 0, 1}, SampleConfig{1.0f, 1.0f, 1, 0, 1}}) {
        const Step s = spec_step(c);
        TEST_CHECK(s.n >= 1 && s.n <= s.width, "greedy: %d tokens from width %d", s.n, s.width);
        for (int b = 0; b < s.width; ++b) TEST_CHECK(s.next[b] == top, "greedy row %d is %d, expected %d", b, s.next[b], top);
    }

    const struct { const char* name; float temp, top_p; int32_t top_k; } modes[] = {
        {"T=1", 1.0f, 1.0f, 0}, {"T=0.7 top_p=0.8", 0.7f, 0.8f, 0}, {"T=1.3 top_k=12", 1.3f, 1.0f, 12}};
    for (const auto& m : modes) {
        const auto config = [&](int i) { return SampleConfig{1.0f / m.temp, m.top_p, m.top_k, 0u, 7919ull * i + 13ull}; };
        // Reference: the kernels cut whole bins of 1/12.8 below the top scaled logit, over a range of 20.
        std::vector<double> p(V, 0.0), mass(256, 0.0);
        std::vector<int> bin(V), count(256, 0);
        double total = 0.0, kept = 0.0;
        for (int v = 0; v < V; ++v) {
            const float d = (lp[top] - lp[v]) / m.temp;
            bin[v] = static_cast<int>(d * 12.8f);
            p[v] = std::exp(-static_cast<double>(d));
            if (bin[v] < 256) { mass[bin[v]] += p[v]; count[bin[v]] += 1; total += p[v]; }
        }
        int cut = 0, n_kept = count[0];
        for (kept = mass[0]; cut < 255; kept += mass[++cut], n_kept += count[cut])
            if ((m.top_p < 1.0f && kept >= m.top_p * total) || (m.top_k > 0 && n_kept >= m.top_k)) break;
        for (int v = 0; v < V; ++v) p[v] = (bin[v] <= cut) ? p[v] / kept : 0.0;

        std::vector<int32_t> all, row3, lookup;
        std::vector<Step> first;
        for (int i = 0; i < STEPS; ++i) {
            const Step s = spec_step(config(i));
            TEST_CHECK(s.n >= 1 && s.n <= s.width, "%d tokens from width %d", s.n, s.width);
            all.insert(all.end(), s.emitted, s.emitted + s.n);
            // Biased if draft 3 decides whether draft 3 is verified.
            if (s.width >= 4) row3.push_back(s.next[3]);
            if (i < 20) first.push_back(s);
        }
        for (int i = 0; i < 20; ++i) {
            const Step s = spec_step(config(i));
            TEST_CHECK(s.n == first[i].n && s.width == first[i].width && std::equal(s.next, s.next + s.width, first[i].next),
                       "seed %d does not reproduce", i);
        }
        // Prompt lookup: fixed drafts with q = 1 at the draft.
        for (int i = 0; i < STEPS / 4; ++i) {
            set_step(config(i));
            drafts.set({top, STICKY, 487, 974, top, 1, 9, 0});
            is_delta.set({1});
            verify(MTP_BLOCK_SIZE);
            const Step s = read_step();
            lookup.insert(lookup.end(), s.next, s.next + MTP_BLOCK_SIZE);
        }
        char name[64];
        const struct { const char* what; const std::vector<int32_t>& seen; } checks[] = {{"emitted", all}, {"position 3", row3}, {"lookup", lookup}};
        for (const auto& c : checks) {
            snprintf(name, sizeof(name), "%s, %s", m.name, c.what);
            if (!check_distribution(name, c.seen, p)) return false;
        }
    }
    adaptive_graph_destroy(graph);
    CUDA_CHECK(cudaGraphExecDestroy(draft_exec));
    printf("[PASS] test_speculative_distribution\n");
    return true;
}

bool test_swa_replay_preserve_global_kv(cudaStream_t stream) {
    // 1. Verify launch_prefill_global_sconv_prep_store(..., preserve_global_kv=true) leaves
    //    global KV cache, scales, and QBox pages bit-exact untouched across all 4 KV formats,
    //    still clips Q/R identically, and commits trailing k_proj/v_proj into k_ring/v_ring.
    constexpr int T_TOTAL = 1536;
    constexpr int REPLAY_START = 512;
    constexpr int REPLAY_B = 1024;
    constexpr int KV_CAP = 2048;
    constexpr int NUM_PAGES = KV_CAP / KV_PAGE_SIZE;

    uint64_t rng = 20261229ULL;
    auto next_u = [&]() -> float { return rng_uniform(rng, -0.5f, 0.5f); };
    auto mk_f32 = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = next_u();
        return v;
    };
    auto mk_bf16 = [&](size_t n, float scale = 0.5f) {
        std::vector<__nv_bfloat16> v(n);
        for (__nv_bfloat16& x : v) x = __float2bfloat16(next_u() * scale);
        return v;
    };

    const std::vector<float> h_qrgs_init = mk_f32(static_cast<size_t>(REPLAY_B) * QRGS_OUT_DIM);
    const std::vector<float> h_k_proj_orig = mk_f32(static_cast<size_t>(T_TOTAL) * KV_DIM);
    const std::vector<float> h_v_proj_orig = mk_f32(static_cast<size_t>(T_TOTAL) * KV_DIM);
    const std::vector<float> h_k_proj_poison(static_cast<size_t>(T_TOTAL) * KV_DIM, 77.0f);
    const std::vector<float> h_v_proj_poison(static_cast<size_t>(T_TOTAL) * KV_DIM, -63.0f);

    std::vector<__half> h_in_h(static_cast<size_t>(T_TOTAL) * HIDDEN);
    for (size_t i = 0; i < h_in_h.size(); ++i) h_in_h[i] = __float2half(next_u());

    const auto h_k_sw = mk_bf16(4 * KV_DIM);
    const auto h_v_sw = mk_bf16(4 * KV_DIM);
    const auto h_k_sp = mk_bf16(32 * HIDDEN);
    const auto h_v_sp = mk_bf16(32 * HIDDEN);
    const auto h_q_cs = mk_bf16(Q_DIM, 2.0f);
    const auto h_r_cs = mk_bf16(R_DIM, 2.0f);

    DevBuf<float> d_qrgs(static_cast<size_t>(T_TOTAL) * QRGS_OUT_DIM);
    DevBuf<float> d_qrgs_ref(static_cast<size_t>(REPLAY_B) * QRGS_OUT_DIM);
    DevBuf<float> d_k_proj(static_cast<size_t>(T_TOTAL) * KV_DIM);
    DevBuf<float> d_v_proj(static_cast<size_t>(T_TOTAL) * KV_DIM);
    DevBuf<__half> d_in_h(h_in_h.size());
    DevBuf<__nv_bfloat16> d_k_sw(h_k_sw.size()), d_v_sw(h_v_sw.size());
    DevBuf<__nv_bfloat16> d_k_sp(h_k_sp.size()), d_v_sp(h_v_sp.size());
    DevBuf<__nv_bfloat16> d_q_cs(h_q_cs.size()), d_r_cs(h_r_cs.size());
    DevBuf<float> d_k_ring(SCONV_RING_SLOTS * KV_DIM), d_v_ring(SCONV_RING_SLOTS * KV_DIM);
    DevBuf<float> d_taps(static_cast<size_t>(T_TOTAL) * 64);
    DevBuf<__half> d_w_f16(32 * HIDDEN);
    DevBuf<int32_t> d_pos0(1), d_pos_rep(1);
    DevBuf<KVPageBox> d_qbox(static_cast<size_t>(NUM_PAGES) * NUM_KV_HEADS);

    d_in_h.set(h_in_h);
    d_k_sw.set(h_k_sw); d_v_sw.set(h_v_sw);
    d_k_sp.set(h_k_sp); d_v_sp.set(h_v_sp);
    d_q_cs.set(h_q_cs); d_r_cs.set(h_r_cs);
    d_pos0.set({0});
    d_pos_rep.set({REPLAY_START});

    const KVFormat fmts[4] = {KVFormat::BF16, KVFormat::FP8, KVFormat::Q4, KVFormat::Q4D4};
    float normal_ms = 0.0f, replay_ms = 0.0f;

    for (KVFormat fmt : fmts) {
        const size_t data_bytes = (fmt == KVFormat::BF16) ? (static_cast<size_t>(KV_CAP) * KV_DIM * 2)
                                : (fmt == KVFormat::FP8)  ? (static_cast<size_t>(KV_CAP) * KV_DIM)
                                                          : (static_cast<size_t>(KV_CAP) * (KV_DIM / 2));
        const size_t scale_elems = (fmt == KVFormat::BF16) ? 0
                                 : (fmt == KVFormat::FP8)  ? (static_cast<size_t>(KV_CAP) * NUM_KV_HEADS)
                                                           : (static_cast<size_t>(KV_CAP) * KV_Q4_SCALES_PER_TOK);
        DevBuf<uint8_t> d_kc(data_bytes), d_vc(data_bytes);
        DevBuf<__half> d_ks(std::max<size_t>(scale_elems, 1)), d_vs(std::max<size_t>(scale_elems, 1));
        d_kc.zero(); d_vc.zero(); d_ks.zero(); d_vs.zero();
        d_k_ring.zero(); d_v_ring.zero(); d_qbox.zero();
        d_k_proj.set(h_k_proj_orig);
        d_v_proj.set(h_v_proj_orig);

        // Initial full prefill [0, T_TOTAL)
        launch_prefill_global_sconv_prep_store(
            d_qrgs.p, d_k_proj.p, d_v_proj.p, d_in_h.p, d_in_h.p,
            d_k_sw.p, d_v_sw.p, d_k_sp.p, d_v_sp.p, d_k_ring.p, d_v_ring.p,
            d_q_cs.p, d_r_cs.p, d_kc.p, d_vc.p,
            scale_elems ? d_ks.p : nullptr, scale_elems ? d_vs.p : nullptr,
            fmt, KV_CAP, d_taps.p, d_w_f16.p, T_TOTAL, d_pos0.p, stream, nullptr,
            nullptr, nullptr, nullptr, d_qbox.p, false);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const auto kc_before = d_kc.host();
        const auto vc_before = d_vc.host();
        const auto ks_before = d_ks.host();
        const auto vs_before = d_vs.host();
        const auto qb_before = d_qbox.host();

        // Compute reference Q/R clipping with preserve_global_kv=false on a throwaway cache
        DevBuf<uint8_t> d_kc_tmp(data_bytes), d_vc_tmp(data_bytes);
        d_qrgs_ref.set(h_qrgs_init);
        d_k_proj.set(h_k_proj_poison);
        d_v_proj.set(h_v_proj_poison);
        launch_prefill_global_sconv_prep_store(
            d_qrgs_ref.p, d_k_proj.p, d_v_proj.p, d_in_h.p, d_in_h.p,
            d_k_sw.p, d_v_sw.p, d_k_sp.p, d_v_sp.p, d_k_ring.p, d_v_ring.p,
            d_q_cs.p, d_r_cs.p, d_kc_tmp.p, d_vc_tmp.p,
            scale_elems ? d_ks.p : nullptr, scale_elems ? d_vs.p : nullptr,
            fmt, KV_CAP, d_taps.p, d_w_f16.p, REPLAY_B, d_pos_rep.p, stream, nullptr,
            nullptr, nullptr, nullptr, nullptr, false);
        // Restore scales after tmp run
        d_ks.set(ks_before); d_vs.set(vs_before);

        // Now run SWA replay with preserve_global_kv=true using poisoned k_proj/v_proj
        d_k_ring.zero(); d_v_ring.zero();
        CUDA_CHECK(cudaMemcpyAsync(d_qrgs.p, h_qrgs_init.data(), h_qrgs_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        launch_prefill_global_sconv_prep_store(
            d_qrgs.p, d_k_proj.p, d_v_proj.p, d_in_h.p, d_in_h.p,
            d_k_sw.p, d_v_sw.p, d_k_sp.p, d_v_sp.p, d_k_ring.p, d_v_ring.p,
            d_q_cs.p, d_r_cs.p, d_kc.p, d_vc.p,
            scale_elems ? d_ks.p : nullptr, scale_elems ? d_vs.p : nullptr,
            fmt, KV_CAP, d_taps.p, d_w_f16.p, REPLAY_B, d_pos_rep.p, stream, nullptr,
            nullptr, nullptr, nullptr, d_qbox.p, true);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (d_kc.host() != kc_before || d_vc.host() != vc_before ||
            d_ks.host() != ks_before || d_vs.host() != vs_before ||
            std::memcmp(d_qbox.host().data(), qb_before.data(), qb_before.size() * sizeof(KVPageBox)) != 0) {
            fprintf(stderr, "[FAIL] test_swa_replay_preserve_global_kv (%s): global KV or QBox modified during replay!\n",
                    kv_format_name(fmt));
            return false;
        }
        const auto qrgs_got = d_qrgs.host();
        const auto qrgs_exp = d_qrgs_ref.host();
        for (size_t i = 0; i < qrgs_exp.size(); ++i) {
            if (qrgs_got[i] != qrgs_exp[i]) {
                fprintf(stderr, "[FAIL] test_swa_replay_preserve_global_kv (%s): qrgs mismatch at %zu\n",
                        kv_format_name(fmt), i);
                return false;
            }
        }
        const auto kr = d_k_ring.host();
        const auto vr = d_v_ring.host();
        for (int p = T_TOTAL - 3; p < T_TOTAL; ++p) {
            const size_t slot = static_cast<size_t>(p & 15) * KV_DIM;
            if (kr[slot] != 77.0f || vr[slot] != -63.0f) {
                fprintf(stderr, "[FAIL] test_swa_replay_preserve_global_kv (%s): k/v_ring not updated at pos %d\n",
                        kv_format_name(fmt), p);
                return false;
            }
        }

        if (fmt == KVFormat::BF16) {
            cudaEvent_t e0, e1;
            CUDA_CHECK(cudaEventCreate(&e0));
            CUDA_CHECK(cudaEventCreate(&e1));
            constexpr int ITERS = 50;
            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < ITERS; ++it) {
                launch_prefill_global_sconv_prep_store(
                    d_qrgs.p, d_k_proj.p, d_v_proj.p, d_in_h.p, d_in_h.p,
                    d_k_sw.p, d_v_sw.p, d_k_sp.p, d_v_sp.p, d_k_ring.p, d_v_ring.p,
                    d_q_cs.p, d_r_cs.p, d_kc_tmp.p, d_vc_tmp.p, nullptr, nullptr,
                    fmt, KV_CAP, d_taps.p, d_w_f16.p, REPLAY_B, d_pos_rep.p, stream, nullptr,
                    nullptr, nullptr, nullptr, d_qbox.p, false);
            }
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&normal_ms, e0, e1));
            normal_ms /= ITERS;

            CUDA_CHECK(cudaEventRecord(e0, stream));
            for (int it = 0; it < ITERS; ++it) {
                launch_prefill_global_sconv_prep_store(
                    d_qrgs.p, d_k_proj.p, d_v_proj.p, d_in_h.p, d_in_h.p,
                    d_k_sw.p, d_v_sw.p, d_k_sp.p, d_v_sp.p, d_k_ring.p, d_v_ring.p,
                    d_q_cs.p, d_r_cs.p, d_kc.p, d_vc.p, nullptr, nullptr,
                    fmt, KV_CAP, d_taps.p, d_w_f16.p, REPLAY_B, d_pos_rep.p, stream, nullptr,
                    nullptr, nullptr, nullptr, d_qbox.p, true);
            }
            CUDA_CHECK(cudaEventRecord(e1, stream));
            CUDA_CHECK(cudaEventSynchronize(e1));
            CUDA_CHECK(cudaEventElapsedTime(&replay_ms, e0, e1));
            replay_ms /= ITERS;
            CUDA_CHECK(cudaEventDestroy(e0));
            CUDA_CHECK(cudaEventDestroy(e1));
        }
    }

    // 2. Verify local SWA FlashAttention with min_k_pos=REPLAY_START completely ignores
    //    stale/poisoned slots < REPLAY_START in the 1024-slot local KV ring.
    constexpr int LOC_B = 256;
    std::vector<__nv_bfloat16> h_loc_poison(static_cast<size_t>(SWA_WINDOW) * KV_DIM, __float2bfloat16(50.0f));
    std::vector<__nv_bfloat16> h_loc_clean(static_cast<size_t>(SWA_WINDOW) * KV_DIM, __float2bfloat16(0.0f));
    for (int p = REPLAY_START; p < REPLAY_START + LOC_B; ++p) {
        const size_t off = static_cast<size_t>(p % SWA_WINDOW) * KV_DIM;
        for (int c = 0; c < KV_DIM; ++c) {
            const __nv_bfloat16 val = __float2bfloat16(next_u());
            h_loc_poison[off + c] = val;
            h_loc_clean[off + c] = val;
        }
    }
    const auto h_rel_proj = mk_bf16(REL_EXTENT * D_REL);
    DevBuf<__nv_bfloat16> d_loc_k_p(h_loc_poison.size()), d_loc_v_p(h_loc_poison.size());
    DevBuf<__nv_bfloat16> d_loc_k_c(h_loc_clean.size()), d_loc_v_c(h_loc_clean.size());
    DevBuf<__nv_bfloat16> d_rel_p(h_rel_proj.size());
    DevBuf<__half> d_out_p(static_cast<size_t>(LOC_B) * Q_DIM), d_out_c(static_cast<size_t>(LOC_B) * Q_DIM);
    d_loc_k_p.set(h_loc_poison); d_loc_v_p.set(h_loc_poison);
    d_loc_k_c.set(h_loc_clean);  d_loc_v_c.set(h_loc_clean);
    d_rel_p.set(h_rel_proj);
    CUDA_CHECK(cudaMemcpyAsync(d_qrgs.p, h_qrgs_init.data(), static_cast<size_t>(LOC_B) * QRGS_OUT_DIM * sizeof(float),
                               cudaMemcpyHostToDevice, stream));

    launch_prefill_flash_attn_tc(
        d_qrgs.p, d_rel_p.p, d_loc_k_p.p, d_loc_v_p.p, nullptr, nullptr,
        KVFormat::BF16, d_out_p.p, SWA_WINDOW, SWA_WINDOW, LOC_B, d_pos_rep.p, stream, nullptr, REPLAY_START);
    launch_prefill_flash_attn_tc(
        d_qrgs.p, d_rel_p.p, d_loc_k_c.p, d_loc_v_c.p, nullptr, nullptr,
        KVFormat::BF16, d_out_c.p, SWA_WINDOW, SWA_WINDOW, LOC_B, d_pos_rep.p, stream, nullptr, REPLAY_START);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const auto out_p = d_out_p.host();
    const auto out_c = d_out_c.host();
    for (size_t i = 0; i < out_p.size(); ++i) {
        if (__half2float(out_p[i]) != __half2float(out_c[i])) {
            fprintf(stderr, "[FAIL] test_swa_replay_preserve_global_kv: local SWA boundary leak at %zu (%f vs %f)\n",
                    i, __half2float(out_p[i]), __half2float(out_c[i]));
            return false;
        }
    }

    printf("[PASS] test_swa_replay_preserve_global_kv: 4 KV formats bit-exact preserved, local min_k_pos boundary exact (prep_store B=1024: normal=%.3f ms vs replay=%.3f ms)\n",
           normal_ms, replay_ms);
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

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    ok &= test_prefill_decode_dense(stream);
    ok &= test_prefill_decode_controller(stream);
    ok &= test_prefill_decode_sconv(stream);
    ok &= test_prefill_decode_attention(stream);
    ok &= test_prefill_decode_moe(stream);
    ok &= test_batched_vs_single_attention(stream);
    ok &= test_vision_attention(stream);
    ok &= test_vision_encode_alloc_failure(stream);
    ok &= test_adaptive_selector(stream);
    ok &= test_speculative_distribution(stream);
    ok &= test_swa_replay_preserve_global_kv(stream);
    CUDA_CHECK(cudaStreamDestroy(stream));

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error after tests: %s\n", cudaGetErrorString(err));
        return 1;
    }
    if (!ok) return 1;
    printf("ALL CUDA KERNEL TESTS PASSED (0 CUDA errors).\n");
    return 0;
}
