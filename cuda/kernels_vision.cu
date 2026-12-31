#include "kernels.hpp"
#include "kernels_common.cuh"
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>

namespace squid {

cublasHandle_t get_shared_cublas();

namespace {

// Row-major BF16 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (FP32 accumulation on Tensor Cores).
// Returns false when cuBLAS cannot allocate workspace.
[[nodiscard]] static bool vis_gemm_bf16(
    cublasHandle_t h,
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* y,
    int M, int N, int K) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        h,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        w, CUDA_R_16BF, K,
        x, CUDA_R_16BF, K,
        &beta,
        y, CUDA_R_16BF, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st == CUBLAS_STATUS_ALLOC_FAILED) return false;
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[vision] cublasGemmEx failed: %d (M=%d N=%d K=%d)\n",
                static_cast<int>(st), M, N, K);
        std::exit(1);
    }
    return true;
}

// Populate CLS token at X[0] and add bilinearly interpolated 2D position embeddings to X[1..N_patch].
// Grid = (N_patch + 1), Block = 256 (each thread handles 4 channels of VIS_HIDDEN=1024).
__global__ void vis_embed_add_posemb_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ class_embed,
    const __nv_bfloat16* __restrict__ cls_pos_embed,
    const __nv_bfloat16* __restrict__ pos_embed,
    int grid_rows,
    int grid_cols) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;

    if (s == 0) {
        for (int c = tid; c < VIS_HIDDEN; c += blockDim.x) {
            float v = __bfloat162float(class_embed[c]) + __bfloat162float(cls_pos_embed[c]);
            x[c] = __float2bfloat16(v);
        }
        return;
    }

    const int i = s - 1;
    const int tok = i >> 2;
    const int sub = i & 3;
    const int br = tok / grid_cols;
    const int bc = tok % grid_cols;
    const int row = br * VIS_MERGE_SIZE + (sub >> 1);
    const int col = bc * VIS_MERGE_SIZE + (sub & 1);
    const int hp = grid_rows * VIS_MERGE_SIZE;
    const int wp = grid_cols * VIS_MERGE_SIZE;

    constexpr int SIDE = VIS_POSEMB_GRID;
    const float src_h = (static_cast<float>(row) + 0.5f) * static_cast<float>(SIDE) / static_cast<float>(hp) - 0.5f;
    const float src_w = (static_cast<float>(col) + 0.5f) * static_cast<float>(SIDE) / static_cast<float>(wp) - 0.5f;
    const float fh = floorf(src_h);
    const float fw = floorf(src_w);
    const int ih = static_cast<int>(fh);
    const int iw = static_cast<int>(fw);
    const int h0 = max(0, min(SIDE - 1, ih));
    const int h1 = max(0, min(SIDE - 1, ih + 1));
    const int w0 = max(0, min(SIDE - 1, iw));
    const int w1 = max(0, min(SIDE - 1, iw + 1));
    const float dh = src_h - fh;
    const float dw = src_w - fw;
    const float wh0 = 1.0f - dh;
    const float wh1 = dh;
    const float ww0 = 1.0f - dw;
    const float ww1 = dw;

    const float wt00 = wh0 * ww0;
    const float wt01 = wh0 * ww1;
    const float wt10 = wh1 * ww0;
    const float wt11 = wh1 * ww1;

    const __nv_bfloat16* p00 = pos_embed + (size_t)(h0 * SIDE + w0) * VIS_HIDDEN;
    const __nv_bfloat16* p01 = pos_embed + (size_t)(h0 * SIDE + w1) * VIS_HIDDEN;
    const __nv_bfloat16* p10 = pos_embed + (size_t)(h1 * SIDE + w0) * VIS_HIDDEN;
    const __nv_bfloat16* p11 = pos_embed + (size_t)(h1 * SIDE + w1) * VIS_HIDDEN;
    __nv_bfloat16* dst = x + (size_t)s * VIS_HIDDEN;

    for (int c = tid; c < VIS_HIDDEN; c += blockDim.x) {
        float pe = wt00 * __bfloat162float(p00[c])
                 + wt01 * __bfloat162float(p01[c])
                 + wt10 * __bfloat162float(p10[c])
                 + wt11 * __bfloat162float(p11[c]);
        dst[c] = __float2bfloat16(__bfloat162float(dst[c]) + pe);
    }
}

// Exact FP32 LayerNorm (eps=1e-5) for VIS_HIDDEN=1024: BF16 -> BF16 (safe in-place when in == out).
// Grid = S, Block = 256.
__global__ void vis_layernorm_kernel(
    const __nv_bfloat16* in,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    __nv_bfloat16* out) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xp = in + (size_t)s * VIS_HIDDEN;
    __nv_bfloat16* yp = out + (size_t)s * VIS_HIDDEN;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        v[k] = __bfloat162float(xp[c]);
        sum += v[k];
    }
    sum = warp_sum(sum);
    __shared__ float sm[8];
    __shared__ float s_mean, s_inv_std;
    if (lane == 0) sm[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_mean = t * (1.0f / static_cast<float>(VIS_HIDDEN));
    }
    __syncthreads();
    const float mean = s_mean;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float d = v[k] - mean;
        v[k] = d;
        var_sum += d * d;
    }
    var_sum = warp_sum(var_sum);
    if (lane == 0) sm[warp] = var_sum;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_inv_std = rsqrtf(t * (1.0f / static_cast<float>(VIS_HIDDEN)) + VIS_LN_EPS);
    }
    __syncthreads();
    const float inv_std = s_inv_std;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int c = tid + k * 256;
        float res = v[k] * inv_std * __bfloat162float(weight[c]) + __bfloat162float(bias[c]);
        yp[c] = __float2bfloat16(res);
    }
}

// Add QKV bias, apply exact Axial 2D RoPE to Q & K (width on channels 0..31, height on 32..63),
// and transpose Q, K, V from [S, 3*1024] -> [H=16, S, D=64] BF16!
// Grid = S, Block = 512 (16 heads * 32 pairs = 512 threads).
__global__ void vis_add_bias_rope_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv_in,  // [S, 3072]
    const __nv_bfloat16* __restrict__ qkv_b,   // [3072]
    __nv_bfloat16* __restrict__ q_out,         // [16, S, 64]
    __nv_bfloat16* __restrict__ k_out,         // [16, S, 64]
    __nv_bfloat16* __restrict__ v_out,         // [16, S, 64]
    int S,
    int grid_cols) {
    const int s = blockIdx.x;
    const int tid = threadIdx.x;
    const int h = tid >> 5;   // 0..15
    const int p = tid & 31;   // 0..31 (pair of channels 2*p, 2*p+1)

    float pos_h = 0.0f;
    float pos_w = 0.0f;
    if (s > 0) {
        const int i = s - 1;
        const int tok = i >> 2;
        const int sub = i & 3;
        const int br = tok / grid_cols;
        const int bc = tok % grid_cols;
        const int row = br * VIS_MERGE_SIZE + (sub >> 1);
        const int col = bc * VIS_MERGE_SIZE + (sub & 1);
        pos_h = static_cast<float>(row + 1);
        pos_w = static_cast<float>(col + 1);
    }

    // Axial 2D RoPE: channels 0..31 (p=0..15) use pos_w; channels 32..63 (p=16..31) use pos_h.
    const int freq_idx = p & 15;
    const float inv_freq = __powf(VIS_ROPE_THETA, -static_cast<float>(2 * freq_idx) / static_cast<float>(VIS_HEAD_DIM / 2));
    const float angle = ((p < 16) ? pos_w : pos_h) * inv_freq;
    float sn, cs;
    __sincosf(angle, &sn, &cs);

    const int pair_idx = h * (VIS_HEAD_DIM / 2) + p;
    constexpr int HIDDEN_PAIRS = VIS_HIDDEN / 2;
    const __nv_bfloat162* row_in2 = reinterpret_cast<const __nv_bfloat162*>(qkv_in + (size_t)s * (3 * VIS_HIDDEN));
    const __nv_bfloat162* qkv_b2  = reinterpret_cast<const __nv_bfloat162*>(qkv_b);

    float2 qi = __bfloat1622float2(row_in2[pair_idx]);
    float2 qb = __bfloat1622float2(__ldg(&qkv_b2[pair_idx]));
    float q0 = qi.x + qb.x;
    float q1 = qi.y + qb.y;

    float2 ki = __bfloat1622float2(row_in2[HIDDEN_PAIRS + pair_idx]);
    float2 kb = __bfloat1622float2(__ldg(&qkv_b2[HIDDEN_PAIRS + pair_idx]));
    float k0 = ki.x + kb.x;
    float k1 = ki.y + kb.y;

    float2 vi = __bfloat1622float2(row_in2[2 * HIDDEN_PAIRS + pair_idx]);
    float2 vb = __bfloat1622float2(__ldg(&qkv_b2[2 * HIDDEN_PAIRS + pair_idx]));
    float v0 = vi.x + vb.x;
    float v1 = vi.y + vb.y;

    const size_t dst_pair = ((size_t)h * S + s) * (VIS_HEAD_DIM / 2) + p;
    reinterpret_cast<__nv_bfloat162*>(q_out)[dst_pair] = __floats2bfloat162_rn(q0 * cs - q1 * sn, q1 * cs + q0 * sn);
    reinterpret_cast<__nv_bfloat162*>(k_out)[dst_pair] = __floats2bfloat162_rn(k0 * cs - k1 * sn, k1 * cs + k0 * sn);
    reinterpret_cast<__nv_bfloat162*>(v_out)[dst_pair] = __floats2bfloat162_rn(v0, v1);
}

// Bidirectional tensor-core FlashAttention for VIS_HEAD_DIM=64 (O(S) memory, online softmax).
// Each block owns one head x 128 query rows (16 per warp); every tile of 64 keys is loaded into SMEM
// once and shared by all of them. Scores and outputs accumulate in FP32. P is rounded to BF16 for the
// P @ V MMA and the denominator sums the same rounded values, so the weights stay normalized.
// Grid = dim3(ceil(S / VIS_ATTN_QUERIES), VIS_HEADS), Block = VIS_ATTN_WARPS * 32.
constexpr int VIS_ATTN_WARPS = 8;
constexpr int VIS_ATTN_QUERIES = VIS_ATTN_WARPS * 16;
constexpr int VIS_ATTN_KEYS = 64;

__global__ void __launch_bounds__(VIS_ATTN_WARPS * 32)
vis_flash_attn_kernel(
    const __nv_bfloat16* __restrict__ q,   // [16, S, 64]
    const __nv_bfloat16* __restrict__ k,   // [16, S, 64]
    const __nv_bfloat16* __restrict__ v,   // [16, S, 64]
    __nv_bfloat16* __restrict__ out,       // [S, 1024]
    int S) {
    constexpr int THREADS = VIS_ATTN_WARPS * 32;
    constexpr int KT = VIS_HEAD_DIM / 16;  // k16 steps of Q @ K^T
    constexpr int NT = VIS_HEAD_DIM / 8;   // n8 column tiles of P @ V
    constexpr int ROW_U4 = VIS_HEAD_DIM / 8; // uint4 per 64-dim BF16 row
    constexpr float SCALE = 0.125f;        // 1 / sqrt(64)
    constexpr float MASKED = -1e30f;

    const int head = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int tid4 = lane & 3;
    const size_t head_off = (size_t)head * S * VIS_HEAD_DIM;
    const uint4* k_head = reinterpret_cast<const uint4*>(k + head_off);
    const uint4* v_head = reinterpret_cast<const uint4*>(v + head_off);

    // This warp's 16 query rows; thread fragments cover rows q0 and q1.
    const int q_base = blockIdx.x * VIS_ATTN_QUERIES + (tid >> 5) * 16;
    const int q0 = q_base + grp;
    const int q1 = q0 + 8;
    const bool warp_active = q_base < S;
    const int c0 = tid4 * 2;

    auto load_q2 = [&](int row, int col) -> uint32_t {
        return (row < S) ? *reinterpret_cast<const uint32_t*>(q + head_off + (size_t)row * VIS_HEAD_DIM + col) : 0u;
    };
    uint32_t q_reg[KT][4];
    #pragma unroll
    for (int kt = 0; kt < KT; ++kt) {
        q_reg[kt][0] = load_q2(q0, kt * 16 + c0);
        q_reg[kt][1] = load_q2(q1, kt * 16 + c0);
        q_reg[kt][2] = load_q2(q0, kt * 16 + c0 + 8);
        q_reg[kt][3] = load_q2(q1, kt * 16 + c0 + 8);
    }

    __shared__ alignas(16) __nv_bfloat16 s_k[VIS_ATTN_KEYS][VIS_HEAD_DIM + 8];
    __shared__ alignas(16) __nv_bfloat16 s_v[VIS_ATTN_KEYS][VIS_HEAD_DIM + 8];

    float m0 = MASKED, m1 = MASKED;
    float d0 = 0.0f, d1 = 0.0f;
    float o[NT][4];
    #pragma unroll
    for (int nt = 0; nt < NT; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;

    for (int t0 = 0; t0 < S; t0 += VIS_ATTN_KEYS) {
        const int tile_len = min(VIS_ATTN_KEYS, S - t0);
        #pragma unroll
        for (int idx = tid; idx < VIS_ATTN_KEYS * ROW_U4; idx += THREADS) {
            const int r = idx / ROW_U4;
            const int c = (idx % ROW_U4) * 8;
            const bool valid = r < tile_len;
            const size_t src = (size_t)t0 * ROW_U4 + idx;
            *reinterpret_cast<uint4*>(&s_k[r][c]) = valid ? k_head[src] : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&s_v[r][c]) = valid ? v_head[src] : make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        for (int t_base = 0; warp_active && t_base < tile_len; t_base += 16) {
            const int w_len = tile_len - t_base;

            // Q @ K^T for 16 queries x 16 keys: row q0 -> a0, a1, b0, b1; row q1 -> a2, a3, b2, b3.
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            const int k_row = t_base + ((lane & 16) >> 1) + (lane & 7);
            const int k_col = lane & 8;
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4(kb0, kb1, kb2, kb3, &s_k[k_row][kt * 16 + k_col]);
                mma_m16n8k16_f32_bf16(a0, a1, a2, a3,
                                      q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                      kb0, kb1, a0, a1, a2, a3);
                mma_m16n8k16_f32_bf16(b0, b1, b2, b3,
                                      q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                      kb2, kb3, b0, b1, b2, b3);
            }
            float s[8] = {a0 * SCALE, a1 * SCALE, b0 * SCALE, b1 * SCALE,
                          a2 * SCALE, a3 * SCALE, b2 * SCALE, b3 * SCALE};
            if (w_len < 16) {
                if (c0 >= w_len)     s[0] = s[4] = MASKED;
                if (c0 + 1 >= w_len) s[1] = s[5] = MASKED;
                if (c0 + 8 >= w_len) s[2] = s[6] = MASKED;
                if (c0 + 9 >= w_len) s[3] = s[7] = MASKED;
            }

            float n0 = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
            float n1 = fmaxf(fmaxf(s[4], s[5]), fmaxf(s[6], s[7]));
            n0 = fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, 1));
            n1 = fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, 1));
            n0 = fmaxf(m0, fmaxf(n0, __shfl_xor_sync(0xffffffffu, n0, 2)));
            n1 = fmaxf(m1, fmaxf(n1, __shfl_xor_sync(0xffffffffu, n1, 2)));
            const float alpha0 = __expf(m0 - n0);
            const float alpha1 = __expf(m1 - n1);
            m0 = n0;
            m1 = n1;

            // Masked keys give exp(-huge) = 0.
            const __nv_bfloat162 p0 = __floats2bfloat162_rn(__expf(s[0] - n0), __expf(s[1] - n0));
            const __nv_bfloat162 p1 = __floats2bfloat162_rn(__expf(s[4] - n1), __expf(s[5] - n1));
            const __nv_bfloat162 p2 = __floats2bfloat162_rn(__expf(s[2] - n0), __expf(s[3] - n0));
            const __nv_bfloat162 p3 = __floats2bfloat162_rn(__expf(s[6] - n1), __expf(s[7] - n1));
            const float2 f0 = __bfloat1622float2(p0), f1 = __bfloat1622float2(p1);
            const float2 f2 = __bfloat1622float2(p2), f3 = __bfloat1622float2(p3);
            float r0 = f0.x + f0.y + f2.x + f2.y;
            float r1 = f1.x + f1.y + f3.x + f3.y;
            r0 += __shfl_xor_sync(0xffffffffu, r0, 1);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 1);
            r0 += __shfl_xor_sync(0xffffffffu, r0, 2);
            r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
            d0 = d0 * alpha0 + r0;
            d1 = d1 * alpha1 + r1;

            const uint32_t pa0 = *reinterpret_cast<const uint32_t*>(&p0);
            const uint32_t pa1 = *reinterpret_cast<const uint32_t*>(&p1);
            const uint32_t pa2 = *reinterpret_cast<const uint32_t*>(&p2);
            const uint32_t pa3 = *reinterpret_cast<const uint32_t*>(&p3);
            const int v_row = t_base + (lane & 15);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &s_v[v_row][nt * 8]);
                mma_m16n8k16_f32_bf16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                      pa0, pa1, pa2, pa3, vb0, vb1,
                                      o[nt][0] * alpha0, o[nt][1] * alpha0, o[nt][2] * alpha1, o[nt][3] * alpha1);
            }
        }
        __syncthreads();
    }

    // The largest weight of every row is exactly 1 when added, so d0 and d1 are positive for valid rows.
    auto store_row = [&](int row, float inv_d, int frag) {
        if (row >= S) return;
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(out + (size_t)row * VIS_HIDDEN + head * VIS_HEAD_DIM);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            dst[nt * 4 + tid4] = __floats2bfloat162_rn(o[nt][frag] * inv_d, o[nt][frag + 1] * inv_d);
        }
    };
    store_row(q0, 1.0f / d0, 0);
    store_row(q1, 1.0f / d1, 2);
}

// Fused bias + LayerScale + residual: x[s, c] = bf16(float(x[s, c]) + float(gamma[c]) * (float(y[s, c]) + float(bias[c]))).
// Grid = S, Block = VIS_HIDDEN / 8 = 128 (8 BF16/thread via uint4).
__global__ void vis_bias_layerscale_res_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ y,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ gamma) {
    const int s = blockIdx.x;
    const int c8 = threadIdx.x; // 0..127
    const size_t off8 = (size_t)s * (VIS_HIDDEN >> 3) + c8;
    const uint4 xu = reinterpret_cast<const uint4*>(x)[off8];
    const uint4 yu = reinterpret_cast<const uint4*>(y)[off8];
    const uint4 bu = __ldg(reinterpret_cast<const uint4*>(bias) + c8);
    const uint4 gu = __ldg(reinterpret_cast<const uint4*>(gamma) + c8);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
    const __nv_bfloat162* y2 = reinterpret_cast<const __nv_bfloat162*>(&yu);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bu);
    const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&gu);
    __nv_bfloat162 o2[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf = __bfloat1622float2(x2[j]);
        const float2 yf = __bfloat1622float2(y2[j]);
        const float2 bf = __bfloat1622float2(b2[j]);
        const float2 gf = __bfloat1622float2(g2[j]);
        o2[j] = __floats2bfloat162_rn(
            fmaf(gf.x, yf.x + bf.x, xf.x),
            fmaf(gf.y, yf.y + bf.y, xf.y));
    }
    reinterpret_cast<uint4*>(x)[off8] = *reinterpret_cast<const uint4*>(o2);
}

// Fused optional bias + exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
// Grid = dim3(rows, ceil((width / 8) / 256)), Block = 256 (8 BF16/thread via uint4, no div/mod).
__global__ void vis_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias, // optional (nullptr for proj_in)
    int width) {
    const int row = blockIdx.x;
    const int col = (blockIdx.y * blockDim.x + threadIdx.x) << 3;
    if (col >= width) return;
    const size_t off = (size_t)row * width + col;
    if (col + 7 < width) {
        const uint4 xu = *reinterpret_cast<const uint4*>(x + off);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
        uint4 bu;
        const __nv_bfloat162* b2 = nullptr;
        if (bias) {
            bu = __ldg(reinterpret_cast<const uint4*>(bias + col));
            b2 = reinterpret_cast<const __nv_bfloat162*>(&bu);
        }
        __nv_bfloat162 o2[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(x2[j]);
            if (b2) {
                const float2 bf = __bfloat1622float2(b2[j]);
                xf.x += bf.x;
                xf.y += bf.y;
            }
            xf.x = 0.5f * xf.x * (1.0f + erff(xf.x * 0.7071067811865475f));
            xf.y = 0.5f * xf.y * (1.0f + erff(xf.y * 0.7071067811865475f));
            o2[j] = __floats2bfloat162_rn(xf.x, xf.y);
        }
        *reinterpret_cast<uint4*>(x + off) = *reinterpret_cast<const uint4*>(o2);
    } else {
        for (int c = col; c < width && c < col + 8; ++c) {
            float v = __bfloat162float(x[(size_t)row * width + c]);
            if (bias) v += __bfloat162float(bias[c]);
            v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
            x[(size_t)row * width + c] = __float2bfloat16(v);
        }
    }
}

__global__ void vis_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ in,
    float* __restrict__ out,
    int total_elems) {
    const int idx = (blockIdx.x * blockDim.x + threadIdx.x) << 3;
    if (idx >= total_elems) return;
    if (idx + 7 < total_elems) {
        const uint4 xu = *reinterpret_cast<const uint4*>(in + idx);
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xu);
        const float2 f0 = __bfloat1622float2(x2[0]);
        const float2 f1 = __bfloat1622float2(x2[1]);
        const float2 f2 = __bfloat1622float2(x2[2]);
        const float2 f3 = __bfloat1622float2(x2[3]);
        float4* dst = reinterpret_cast<float4*>(out + idx);
        dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
        dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
    } else {
        for (int i = idx; i < total_elems && i < idx + 8; ++i) {
            out[i] = __bfloat162float(in[i]);
        }
    }
}

// Scatter encoded vision embeddings into LLM hidden states after embed_norm.
// Grid = n_slots, Block = 256 (each thread copies 9 floats of HIDDEN=2304).
__global__ void scatter_vision_embeds_kernel(
    float* __restrict__ hidden,            // [B, HIDDEN]
    const float* __restrict__ vis_embeds,  // [total_img_tokens, HIDDEN]
    const int32_t* __restrict__ dst_rows,  // [n_slots] batch index in 0..B-1
    const int32_t* __restrict__ src_rows,  // [n_slots] image embed index
    int n_slots) {
    const int slot = blockIdx.x;
    if (slot >= n_slots) return;
    const int dst_b = dst_rows[slot];
    const int src_i = src_rows[slot];
    const float4* src = reinterpret_cast<const float4*>(vis_embeds + (size_t)src_i * HIDDEN);
    float4* dst = reinterpret_cast<float4*>(hidden + (size_t)dst_b * HIDDEN);
    constexpr int VEC_LEN = HIDDEN / 4; // 576
    for (int c = threadIdx.x; c < VEC_LEN; c += blockDim.x) {
        dst[c] = src[c];
    }
}

} // namespace

void launch_vision_attention(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    __nv_bfloat16* out, int S, cudaStream_t stream) {
    const dim3 grid((S + VIS_ATTN_QUERIES - 1) / VIS_ATTN_QUERIES, VIS_HEADS);
    vis_flash_attn_kernel<<<grid, VIS_ATTN_WARPS * 32, 0, stream>>>(q, k, v, out, S);
}

cudaError_t launch_vision_encode(
    const VisionWeights& vw,
    const __nv_bfloat16* d_patches,
    int grid_rows,
    int grid_cols,
    float* d_out_embeds,
    cudaStream_t stream) {
    const int n_tok = grid_rows * grid_cols;
    const int n_patch = n_tok * VIS_MERGE_SIZE * VIS_MERGE_SIZE;
    const int S = n_patch + 1;

    cublasHandle_t h = get_shared_cublas();
    if (!h) {
        (void)cudaGetLastError();
        return cudaErrorMemoryAllocation;
    }
    cublasSetStream(h, stream);

    // Allocate compact temporary workspace (freed on exit -> 0 permanent VRAM overhead).
    const size_t x_bytes    = (size_t)S * VIS_HIDDEN * sizeof(__nv_bfloat16);
    const size_t qkv_bytes  = (size_t)S * (3 * VIS_HIDDEN) * sizeof(__nv_bfloat16);
    const size_t mlp_bytes  = (size_t)S * VIS_INTERMEDIATE * sizeof(__nv_bfloat16);
    const size_t proj_bytes = (size_t)n_tok * VIS_PROJ_HIDDEN * sizeof(__nv_bfloat16);
    const size_t out_b_bytes = (size_t)n_tok * HIDDEN * sizeof(__nv_bfloat16);
    const size_t big_tmp    = max(max(qkv_bytes, mlp_bytes), proj_bytes);

    auto align256 = [](size_t v) -> size_t { return (v + 255) & ~size_t(255); };
    const size_t off_x    = 0;
    const size_t off_h    = off_x + align256(x_bytes);
    const size_t off_tmp  = off_h + align256(x_bytes);
    const size_t off_q    = off_tmp + align256(big_tmp);
    const size_t off_k    = off_q + align256(x_bytes);
    const size_t off_v    = off_k + align256(x_bytes);
    const size_t off_attn = off_v + align256(x_bytes);
    const size_t total_ws = off_attn + align256(max(x_bytes, out_b_bytes));

    uint8_t* ws = nullptr;
    bool ws_async = true;
    cudaError_t alloc_err = cudaMallocAsync(&ws, total_ws, stream);
    if (alloc_err == cudaErrorNotSupported) {
        ws_async = false;
        alloc_err = cudaMalloc(&ws, total_ws);
    }
    if (alloc_err != cudaSuccess) {
        (void)cudaGetLastError();
        return alloc_err;
    }

    auto* d_x    = reinterpret_cast<__nv_bfloat16*>(ws + off_x);
    auto* d_h    = reinterpret_cast<__nv_bfloat16*>(ws + off_h);
    auto* d_tmp  = reinterpret_cast<__nv_bfloat16*>(ws + off_tmp);
    auto* d_q    = reinterpret_cast<__nv_bfloat16*>(ws + off_q);
    auto* d_k    = reinterpret_cast<__nv_bfloat16*>(ws + off_k);
    auto* d_v    = reinterpret_cast<__nv_bfloat16*>(ws + off_v);
    auto* d_attn = reinterpret_cast<__nv_bfloat16*>(ws + off_attn);

    // On a cuBLAS workspace failure: drain and free the workspace, then report it to the caller.
    auto release_ws = [&]() {
        if (ws_async) {
            CUDA_CHECK(cudaFreeAsync(ws, stream));
        } else {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaFree(ws));
        }
    };
    auto gemm_alloc_failed = [&]() {
        (void)cudaGetLastError();
        release_ws();
        return cudaErrorMemoryAllocation;
    };

    // 1. Patch embedding: X[1..N_patch] = patches[N_patch, 1200] @ patch_embedding[1024, 1200]^T
    if (!vis_gemm_bf16(h, d_patches, vw.patch_embedding, d_x + VIS_HIDDEN, n_patch, VIS_HIDDEN, VIS_PATCH_DIM)) return gemm_alloc_failed();

    // 2. CLS token + bilinear interpolated 2D position embeddings
    vis_embed_add_posemb_kernel<<<S, 256, 0, stream>>>(
        d_x, vw.class_embedding, vw.cls_position_embedding, vw.position_embedding, grid_rows, grid_cols);

    // 3. Pre-LayerNorm in-place (d_x -> d_x)
    vis_layernorm_kernel<<<S, 256, 0, stream>>>(d_x, vw.ln_pre_w, vw.ln_pre_b, d_x);

    const dim3 mlp_grid(S, ((VIS_INTERMEDIATE >> 3) + 255) / 256);

    // 4. 23 ViT Encoder Layers
    for (int l = 0; l < VIS_LAYERS; ++l) {
        const VisionLayerWeights& lw = vw.layers[l];

        // Attention block
        vis_layernorm_kernel<<<S, 256, 0, stream>>>(d_x, lw.ln_1_w, lw.ln_1_b, d_h);
        if (!vis_gemm_bf16(h, d_h, lw.qkv_w, d_tmp, S, 3 * VIS_HIDDEN, VIS_HIDDEN)) return gemm_alloc_failed();
        vis_add_bias_rope_qkv_kernel<<<S, 512, 0, stream>>>(d_tmp, lw.qkv_b, d_q, d_k, d_v, S, grid_cols);
        launch_vision_attention(d_q, d_k, d_v, d_attn, S, stream);
        if (!vis_gemm_bf16(h, d_attn, lw.out_proj_w, d_h, S, VIS_HIDDEN, VIS_HIDDEN)) return gemm_alloc_failed();
        vis_bias_layerscale_res_kernel<<<S, VIS_HIDDEN >> 3, 0, stream>>>(d_x, d_h, lw.out_proj_b, lw.ls_1_gamma);

        // MLP block
        vis_layernorm_kernel<<<S, 256, 0, stream>>>(d_x, lw.ln_2_w, lw.ln_2_b, d_h);
        if (!vis_gemm_bf16(h, d_h, lw.c_fc_w, d_tmp, S, VIS_INTERMEDIATE, VIS_HIDDEN)) return gemm_alloc_failed();
        vis_bias_gelu_kernel<<<mlp_grid, 256, 0, stream>>>(d_tmp, lw.c_fc_b, VIS_INTERMEDIATE);
        if (!vis_gemm_bf16(h, d_tmp, lw.c_proj_w, d_h, S, VIS_HIDDEN, VIS_INTERMEDIATE)) return gemm_alloc_failed();
        vis_bias_layerscale_res_kernel<<<S, VIS_HIDDEN >> 3, 0, stream>>>(d_x, d_h, lw.c_proj_b, lw.ls_2_gamma);
    }

    // 5. Spatial merger (drop CLS; X[1..N_patch] is already [n_tok, 4096] in merge-block order!) + 2-layer GELU projector
    if (!vis_gemm_bf16(h, d_x + VIS_HIDDEN, vw.proj_in, d_tmp, n_tok, VIS_PROJ_HIDDEN, VIS_MERGE_SIZE * VIS_MERGE_SIZE * VIS_HIDDEN)) return gemm_alloc_failed();
    const dim3 proj_grid(n_tok, ((VIS_PROJ_HIDDEN >> 3) + 255) / 256);
    vis_bias_gelu_kernel<<<proj_grid, 256, 0, stream>>>(d_tmp, nullptr, VIS_PROJ_HIDDEN);
    if (!vis_gemm_bf16(h, d_tmp, vw.proj_out, d_attn, n_tok, HIDDEN, VIS_PROJ_HIDDEN)) return gemm_alloc_failed();

    // 6. Convert BF16 -> FP32 [n_tok, HIDDEN]
    const int out_elems = n_tok * HIDDEN;
    const int out_v8 = (out_elems + 7) >> 3;
    vis_bf16_to_f32_kernel<<<(out_v8 + 255) / 256, 256, 0, stream>>>(d_attn, d_out_embeds, out_elems);

    release_ws();
    return cudaSuccess;
}

void launch_scatter_vision_embeds(
    float* hidden,
    const float* vis_embeds,
    const int32_t* d_dst_rows,
    const int32_t* d_src_rows,
    int n_slots,
    cudaStream_t stream) {
    if (n_slots <= 0) return;
    scatter_vision_embeds_kernel<<<n_slots, 256, 0, stream>>>(hidden, vis_embeds, d_dst_rows, d_src_rows, n_slots);
}

} // namespace squid
