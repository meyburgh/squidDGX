#include "kernels.hpp"
#include "kernels_common.cuh"

namespace squid {

namespace {

// Mix 4 target taps [4, B, HIDDEN] using fuse_alpha[m, 0..3], RMSNorm + dflare_norm -> out_mix[m, b, HIDDEN]
// m = 0,1,2 -> draft layers 0..2 (writes __half when out_mix_h != nullptr for fast linear_h TC!);
// m = 3 -> markov f stored into f_ring[(pos+b) & 15]
// Zero-SMEM float4 vectorized: Grid = dim3(B, 4), Block = 576 (HIDDEN / 4).
__global__ void __launch_bounds__(576) dspark_mix_kernel(
    const float* __restrict__ taps,       // [4, B, HIDDEN]
    int B,
    const float* __restrict__ fuse_alpha, // [4, 4]
    const __nv_bfloat16* __restrict__ n0,
    const __nv_bfloat16* __restrict__ n1,
    const __nv_bfloat16* __restrict__ n2,
    const __nv_bfloat16* __restrict__ n3,
    float* __restrict__ out_mix,          // [3, B, HIDDEN] (when out_mix_h == nullptr)
    __half* __restrict__ out_mix_h,       // [3, B, HIDDEN] (when NVFP4/FP8 linear_h used)
    float* __restrict__ f_ring,           // [16, HIDDEN] (or [max_dspark_slots*16, HIDDEN])
    const int32_t* __restrict__ d_pos,
    const BatchTokenMeta* __restrict__ tok_meta,
    int max_dspark_slots) {
    const int b = blockIdx.x;
    const int m = blockIdx.y; // 0..3
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c4 = tid << 2;

    const float a0 = fuse_alpha[m * 4 + 0];
    const float a1 = fuse_alpha[m * 4 + 1];
    const float a2 = fuse_alpha[m * 4 + 2];
    const float a3 = fuse_alpha[m * 4 + 3];

    const float4 v0 = *reinterpret_cast<const float4*>(taps + ((size_t)0 * B + b) * HIDDEN + c4);
    const float4 v1 = *reinterpret_cast<const float4*>(taps + ((size_t)1 * B + b) * HIDDEN + c4);
    const float4 v2 = *reinterpret_cast<const float4*>(taps + ((size_t)2 * B + b) * HIDDEN + c4);
    const float4 v3 = *reinterpret_cast<const float4*>(taps + ((size_t)3 * B + b) * HIDDEN + c4);

    const float4 v = make_float4(
        a0 * v0.x + a1 * v1.x + a2 * v2.x + a3 * v3.x,
        a0 * v0.y + a1 * v1.y + a2 * v2.y + a3 * v3.y,
        a0 * v0.z + a1 * v1.z + a2 * v2.z + a3 * v3.z,
        a0 * v0.w + a1 * v1.w + a2 * v2.w + a3 * v3.w);

    const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
    __shared__ float sm[18];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        const float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();

    const __nv_bfloat16* nw = (m == 0) ? n0 : (m == 1 ? n1 : (m == 2 ? n2 : n3));
    const uint2 nw4 = *reinterpret_cast<const uint2*>(nw + c4);
    const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw4);
    const float2 nf0 = __bfloat1622float2(nb[0]);
    const float2 nf1 = __bfloat1622float2(nb[1]);
    const float ir = inv_rms;
    const float4 o = make_float4(v.x * ir * nf0.x, v.y * ir * nf0.y, v.z * ir * nf1.x, v.w * ir * nf1.y);

    if (m == 3) {
        const int slot_id = tok_meta ? tok_meta[b].slot_id : 0;
        const int pos = tok_meta ? tok_meta[b].pos : ((*d_pos) + b);
        if (slot_id >= 0 && slot_id < max_dspark_slots) {
            float* dst = f_ring + ((size_t)slot_id * SCONV_RING_SLOTS + (size_t)(pos & 15)) * HIDDEN + c4;
            *reinterpret_cast<float4*>(dst) = o;
        }
    } else if (out_mix_h != nullptr) {
        __half* dst_h = out_mix_h + ((size_t)m * B + b) * HIDDEN + c4;
        *reinterpret_cast<__half2*>(dst_h)     = __floats2half2_rn(o.x, o.y);
        *reinterpret_cast<__half2*>(dst_h + 2) = __floats2half2_rn(o.z, o.w);
    } else {
        float* dst = out_mix + ((size_t)m * B + b) * HIDDEN + c4;
        *reinterpret_cast<float4*>(dst) = o;
    }
}

// NeoX RoPE (theta = 1e6) + per-head RMSNorm -> store ctx K & V into draft KV cache (BF16/FP8/Q4!)
// Input kv [B, 2*KV_DIM] (K at 0..1023, V at 1024..2047)
template <int KV_FMT>
__global__ void dspark_store_ctx_kv_kernel(
    const float* __restrict__ kv,
    const __nv_bfloat16* __restrict__ k_norm, // [128]
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int cap,
    bool is_local,
    const int32_t* __restrict__ d_pos,
    const BatchTokenMeta* __restrict__ tok_meta,
    const int32_t* __restrict__ ds_page_table,
    int max_dspark_slots) {
    int b = blockIdx.x;
    int h = blockIdx.y; // 0..7
    int tid = threadIdx.x; // 0..127 (full head_dim!)
    int slot_id = tok_meta ? tok_meta[b].slot_id : 0;
    if (slot_id < 0 || slot_id >= max_dspark_slots) return;
    int pos = tok_meta ? tok_meta[b].pos : ((*d_pos) + b);
    int slot;
    if (is_local) {
        slot = slot_id * cap + (pos % cap);
    } else {
        const int32_t* pt = ds_page_table ? (ds_page_table + (size_t)slot_id * MAX_KV_PAGES) : nullptr;
        slot = kv_phys_slot(pt, pos, cap);
    }

    const float* kp = kv + (size_t)b * (2 * KV_DIM) + h * HEAD_DIM;
    const float* vp = kv + (size_t)b * (2 * KV_DIM) + KV_DIM + h * HEAD_DIM;

    __shared__ float sm[4];
    // Store V
    store_kv_head_128<KV_FMT>(vp[tid], slot, h, tid, v_cache, v_scale, sm);
    __syncthreads();

    // RMSNorm K per head
    float kv_val = kp[tid];
    float sq = warp_sum(kv_val * kv_val);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) {
        inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(HEAD_DIM) + RMS_EPS);
    }
    __syncthreads();

    __shared__ float kn[HEAD_DIM];
    kn[tid] = kv_val * inv_rms * __bfloat162float(k_norm[tid]);
    __syncthreads();

    // NeoX RoPE: pair (i, i + 64) for i in 0..63 (FP64 freq + range reduction avoids >100K ctx drift under --use_fast_math)
    if (tid < 64) {
        static_assert(MTP_ROPE_THETA == 1000000.0f && HEAD_DIM == 128, "update kNegLnThetaOver64");
        constexpr double kNegLnThetaOver64 = -0.21586735246819178287664024839481; // -ln(1e6) / 64
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double freq = exp(kNegLnThetaOver64 * double(tid));
        double turns = double(pos) * freq * kInvTwoPi;
        float ang = static_cast<float>((turns - rint(turns)) * kTwoPi);
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = kn[tid], x1 = kn[tid + 64];
        kn[tid]      = x0 * c - x1 * s;
        kn[tid + 64] = x0 * s + x1 * c;
    }
    __syncthreads();
    store_kv_head_128<KV_FMT>(kn[tid], slot, h, tid, k_cache, k_scale, sm);
}

// Initialize DSpark 8-row block: row 0 = embed_norm(anchor), rows 1..7 = mask_embed
// Vectorized: Grid = MTP_BLOCK_SIZE, Block = 576 (HIDDEN / 4).
__global__ void __launch_bounds__(576) dspark_init_block_kernel(
    const __nv_bfloat16* __restrict__ embed,
    const __nv_bfloat16* __restrict__ embed_norm,
    const __nv_bfloat16* __restrict__ mask_embed,
    const int32_t* __restrict__ d_anchor,
    float* __restrict__ block_x) { // [8, HIDDEN]
    const int r = blockIdx.x; // 0..7
    const int tid = threadIdx.x; // 0..575
    const int c4 = tid << 2;
    float* dst = block_x + (size_t)r * HIDDEN + c4;
    if (r == 0) {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int tok = *d_anchor;
        const uint2 raw = *reinterpret_cast<const uint2*>(embed + (size_t)tok * HIDDEN + c4);
        const __nv_bfloat162* rb = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(rb[0]);
        const float2 f1 = __bfloat1622float2(rb[1]);
        const float sq = warp_sum(fmaf(f0.x, f0.x, fmaf(f0.y, f0.y, fmaf(f1.x, f1.x, f1.y * f1.y))));
        __shared__ float sm[18];
        if (lane == 0) sm[warp] = sq;
        __syncthreads();
        __shared__ float inv_rms;
        if (warp == 0) {
            const float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
            if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
        }
        __syncthreads();
        const float s = inv_rms;
        const uint2 nw = *reinterpret_cast<const uint2*>(embed_norm + c4);
        const __nv_bfloat162* nb = reinterpret_cast<const __nv_bfloat162*>(&nw);
        const float2 n0 = __bfloat1622float2(nb[0]);
        const float2 n1 = __bfloat1622float2(nb[1]);
        *reinterpret_cast<float4*>(dst) = make_float4(
            f0.x * s * n0.x, f0.y * s * n0.y, f1.x * s * n1.x, f1.y * s * n1.y);
    } else {
        const uint2 mw = *reinterpret_cast<const uint2*>(mask_embed + c4);
        const __nv_bfloat162* mb = reinterpret_cast<const __nv_bfloat162*>(&mw);
        const float2 m0 = __bfloat1622float2(mb[0]);
        const float2 m1 = __bfloat1622float2(mb[1]);
        *reinterpret_cast<float4*>(dst) = make_float4(m0.x, m0.y, m1.x, m1.y);
    }
}

// DSpark Q/K RMSNorm + NeoX RoPE on the 8-row block (positions p..p+7)
// qkv layout: [8, 5120] (Q: 0..3071, K: 3072..4095, V: 4096..5119)
__global__ void dspark_block_qk_rope_kernel(
    float* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ q_norm,
    const __nv_bfloat16* __restrict__ k_norm,
    const int32_t* __restrict__ d_pos) {
    int r = blockIdx.x; // 0..7
    int h = blockIdx.y; // 0..23: Q, 24..31: K
    int tid = threadIdx.x; // 0..127
    int pos = (*d_pos) + r;
    constexpr int QKV_STRIDE = Q_DIM + 2 * KV_DIM;

    float* vec = (h < 24)
        ? (qkv + (size_t)r * QKV_STRIDE + h * HEAD_DIM)
        : (qkv + (size_t)r * QKV_STRIDE + Q_DIM + (h - 24) * HEAD_DIM);
    const __nv_bfloat16* nw = (h < 24) ? q_norm : k_norm;

    float val = vec[tid];
    float sq = warp_sum(val * val);
    __shared__ float sm[4];
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (tid == 0) inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(HEAD_DIM) + RMS_EPS);
    __syncthreads();

    __shared__ float vn[HEAD_DIM];
    vn[tid] = val * inv_rms * __bfloat162float(nw[tid]);
    __syncthreads();

    if (tid < 64) {
        static_assert(MTP_ROPE_THETA == 1000000.0f && HEAD_DIM == 128, "update kNegLnThetaOver64");
        constexpr double kNegLnThetaOver64 = -0.21586735246819178287664024839481; // -ln(1e6) / 64
        constexpr double kTwoPi    = 6.283185307179586476925286766559;
        constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
        double freq = exp(kNegLnThetaOver64 * double(tid));
        double turns = double(pos) * freq * kInvTwoPi;
        float ang = static_cast<float>((turns - rint(turns)) * kTwoPi);
        float s, c;
        __sincosf(ang, &s, &c);
        float x0 = vn[tid], x1 = vn[tid + 64];
        vec[tid]      = x0 * c - x1 * s;
        vec[tid + 64] = x0 * s + x1 * c;
    }
}

// Fast vectorized RMSNorm producing __half directly for DSpark's NVFP4 linear_h layers!
// Block = 576 (HIDDEN / 4, float4 loads, single-pass register reuse).
__global__ void __launch_bounds__(576) dspark_rmsnorm_h_kernel(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f,
    __half* __restrict__ out_h) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int c4 = tid << 2;
    const float4 v = *reinterpret_cast<const float4*>(x + (size_t)r * HIDDEN + c4);
    const float sq = warp_sum(fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, v.w * v.w))));
    __shared__ float sm[18];
    if (lane == 0) sm[warp] = sq;
    __syncthreads();
    __shared__ float inv_rms;
    if (warp == 0) {
        const float tot = warp_sum((lane < 18) ? sm[lane] : 0.0f);
        if (lane == 0) inv_rms = rsqrtf(tot / float(HIDDEN) + RMS_EPS);
    }
    __syncthreads();
    const float ir = inv_rms;
    const uint2 ww = *reinterpret_cast<const uint2*>(w + c4);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&ww);
    const float2 w0 = __bfloat1622float2(wb[0]);
    const float2 w1 = __bfloat1622float2(wb[1]);
    const float4 o = make_float4(v.x * ir * w0.x, v.y * ir * w0.y, v.z * ir * w1.x, v.w * ir * w1.y);
    __half* oh = out_h + (size_t)r * HIDDEN + c4;
    *reinterpret_cast<__half2*>(oh)     = __floats2half2_rn(o.x, o.y);
    *reinterpret_cast<__half2*>(oh + 2) = __floats2half2_rn(o.z, o.w);
    if (out_f) {
        *reinterpret_cast<float4*>(out_f + (size_t)r * HIDDEN + c4) = o;
    }
}

constexpr int DSPARK_LOCAL_SPLITS = 8;

// Blackwell Tensor Core (m16n8k16) Split-K FlashDecoding for BOTH Local (SWA=1024, 8 splits)
// and Global (64 splits) DSpark layers! Reads every KV token ONCE across all 24 DSpark queries
// (24x less KV bandwidth) and prunes empty splits dynamically using *d_pos!
template <int KV_FMT, int MAX_SPLITS>
__global__ void __launch_bounds__(128)
dspark_attn_bulk_splitk_kernel(
    const float* __restrict__ qkv, // [8, 5120]
    const void* __restrict__ ck,
    const void* __restrict__ cv,
    const __half* __restrict__ cks,
    const __half* __restrict__ cvs,
    int cap, int window,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ split_buf,
    const int32_t* __restrict__ page_table) {
    int p = *d_pos;
    if (p <= 0) return;

    int first;
    if (window > 0) {
        first = (p > window) ? (p - window) : 0;
    } else {
        int max_win = max(0, cap - MTP_MAX_DRAFTS);
        first = (p > max_win) ? (p - max_win) : 0;
    }
    int total_len = p - first;
    int chunk = max(32, (total_len + MAX_SPLITS - 1) / MAX_SPLITS);
    int split = blockIdx.y;
    int t_start = first + split * chunk;
    if (t_start >= p) return;
    int t_end = min(p, t_start + chunk);

    constexpr int QKV_STRIDE = Q_DIM + 2 * KV_DIM;
    run_tc_bulk_splitk<KV_FMT, 24, QKV_STRIDE, 128>(
        qkv, ck, cv, cks, cvs, cap, blockIdx.x, split, t_start, t_end, split_buf, page_table);
}

// DSpark Block Attention writing __half directly for w_o linear_h!
// Merges 8 bidirectional block rows with the active Tensor Core Split-K context partials!
__global__ void __launch_bounds__(256)
dspark_block_attn_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ split_buf,
    int cap, int window,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ out,
    __half* __restrict__ out_h) {
    int h = blockIdx.x;
    int r = blockIdx.y;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int kvh = h / GQA_RATIO;
    constexpr int QKV_STRIDE = Q_DIM + 2 * KV_DIM;

    int p = *d_pos;
    int n_act = 0;
    if (split_buf != nullptr && p > 0) {
        int max_splits = (window > 0) ? DSPARK_LOCAL_SPLITS : KV_SPLIT_K;
        int first;
        if (window > 0) {
            first = (p > window) ? (p - window) : 0;
        } else {
            int max_win = max(0, cap - MTP_MAX_DRAFTS);
            first = (p > max_win) ? (p - max_win) : 0;
        }
        int total_len = p - first;
        int chunk = max(32, (total_len + max_splits - 1) / max_splits);
        n_act = min(max_splits, (total_len + chunk - 1) / chunk);
    }

    int d_off = lane * 4;
    const float* qp = qkv + (size_t)r * QKV_STRIDE + h * HEAD_DIM;
    float4 qv = *reinterpret_cast<const float4*>(qp + d_off);

    // Bidirectional block KV (all 8 rows: warp `w` handles block row `w`!)
    float4 bkv = *reinterpret_cast<const float4*>(qkv + (size_t)warp * QKV_STRIDE + Q_DIM + kvh * HEAD_DIM + d_off);
    float4 bvv = *reinterpret_cast<const float4*>(qkv + (size_t)warp * QKV_STRIDE + Q_DIM + KV_DIM + kvh * HEAD_DIM + d_off);
    float dot = fmaf(qv.x, bkv.x, fmaf(qv.y, bkv.y, fmaf(qv.z, bkv.z, qv.w * bkv.w)));
    float m_val = warp_sum(dot) * INV_SQRT_HEAD_DIM;

    __shared__ float sm_m[8], sm_acc[8][HEAD_DIM + 4];
    if (lane == 0) sm_m[warp] = m_val;
    sm_acc[warp][d_off + 0] = bvv.x;
    sm_acc[warp][d_off + 1] = bvv.y;
    sm_acc[warp][d_off + 2] = bvv.z;
    sm_acc[warp][d_off + 3] = bvv.w;
    __syncthreads();

    if (tid < HEAD_DIM) {
        float g_m = sm_m[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) g_m = fmaxf(g_m, sm_m[w]);

        int base_hr = (h * MAX_VERIFY_B + r) * KV_TOTAL_SPLITS;
        const float* s_m_in = split_buf + SPLIT_M_OFF;
        const float* s_d_in = split_buf + SPLIT_D_OFF;
        const float* s_o_in = split_buf + SPLIT_O_OFF;
        for (int s = 0; s < n_act; ++s) {
            g_m = fmaxf(g_m, s_m_in[base_hr + s]);
        }

        float g_d = 0.0f, g_o = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = __expf(sm_m[w] - g_m);
            g_d += sc;
            g_o += sm_acc[w][tid] * sc;
        }
        for (int s = 0; s < n_act; ++s) {
            float sd = s_d_in[base_hr + s];
            if (sd > 0.0f) {
                float sc = __expf(s_m_in[base_hr + s] - g_m);
                g_d += sd * sc;
                g_o += s_o_in[(size_t)(base_hr + s) * HEAD_DIM + tid] * sc;
            }
        }
        float val = g_o / g_d;
        size_t oidx = (size_t)r * Q_DIM + h * HEAD_DIM + tid;
        if (out) out[oidx] = val;
        if (out_h) out_h[oidx] = __float2half(val);
    }
}

// Standard SwiGLU for DSpark MLP writing __half directly for w_down linear_h!
// Vectorized 2D grid: Grid = dim3((MTP_INTERMEDIATE / 4 + 255) / 256, B), Block = 256 (no div/mod).
__global__ void dspark_swiglu_kernel(const float* __restrict__ gu, float* __restrict__ out, __half* __restrict__ out_h) {
    const int j4 = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (j4 >= MTP_INTERMEDIATE) return;
    const int b = blockIdx.y;
    const float4 g = *reinterpret_cast<const float4*>(gu + (size_t)b * (2 * MTP_INTERMEDIATE) + j4);
    const float4 u = *reinterpret_cast<const float4*>(gu + (size_t)b * (2 * MTP_INTERMEDIATE) + MTP_INTERMEDIATE + j4);
    const float4 v = make_float4(
        (g.x * fast_sigmoid(g.x)) * u.x,
        (g.y * fast_sigmoid(g.y)) * u.y,
        (g.z * fast_sigmoid(g.z)) * u.z,
        (g.w * fast_sigmoid(g.w)) * u.w);
    const size_t off = (size_t)b * MTP_INTERMEDIATE + j4;
    if (out) *reinterpret_cast<float4*>(out + off) = v;
    if (out_h) {
        __half* dst_h = out_h + off;
        *reinterpret_cast<__half2*>(dst_h)     = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(dst_h + 2) = __floats2half2_rn(v.z, v.w);
    }
}

// Coalesced 24-block Markov RNN projection:
// raw[768] = rnn_bias + c_h[i] + c_f + rnn_w_sp @ [state; w1[prev_tok]]
// Grid: 24 blocks, Block: 128 threads (4 warps/block -> 8 rows/warp = 768 rows, 100% coalesced uint4!)
// Adaptive verification picks {1, 2, 3, 4, 5, 8} target positions in adaptive_select_width_kernel
// using per-step confidence thresholds (conf[0] >= 0.85 * threshold for width 2, then
// conf[0..k] >= threshold for widths 3, 4, 5, 8). Gate step s >= 1 on every prior step
// 0..min(s-1, 4) meeting confidence[i] >= threshold (skipping up to 6 Markov passes when an
// earlier draft falls below threshold).
__device__ __forceinline__ bool need_markov_step(
    const float* confidence, float threshold, int step) {
    if (!confidence || step == 0) return true;
    if (!(confidence[0] >= threshold)) return false;
    if (step == 1) return true;
    if (!(confidence[1] >= threshold)) return false;
    if (step == 2) return true;
    if (!(confidence[2] >= threshold)) return false;
    if (step == 3) return true;
    if (!(confidence[3] >= threshold)) return false;
    if (step == 4) return true;
    return (confidence[4] >= threshold);
}

__global__ void __launch_bounds__(128)
markov_rnn_proj_kernel(
    const __nv_bfloat16* __restrict__ rnn_w_sp,  // [768, 512]
    const __nv_bfloat16* __restrict__ rnn_bias,  // [768]
    const __nv_bfloat16* __restrict__ markov_w1, // [201024, 256]
    const float* __restrict__ c_h_i,             // [768]
    const float* __restrict__ c_f,               // [768]
    const int32_t* __restrict__ prev_tok_ptr,    // [1]
    const float* __restrict__ state,             // [256]
    float* __restrict__ out_raw,                 // [768]
    const float* confidence, float threshold, int step) {
    if (!need_markov_step(confidence, threshold, step)) return;
    __shared__ float sp[512];
    int tid = threadIdx.x;
    int prev_tok = *prev_tok_ptr;
    const __nv_bfloat16* w1_row = markov_w1 + (size_t)prev_tok * MTP_MARKOV_RANK;
    sp[tid]       = state[tid];
    sp[128 + tid] = state[128 + tid];
    sp[256 + tid] = __bfloat162float(w1_row[tid]);
    sp[384 + tid] = __bfloat162float(w1_row[128 + tid]);
    __syncthreads();

    int warp = tid >> 5;
    int lane = tid & 31;
    int base_r = blockIdx.x * 32 + warp * 8;
    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        int r = base_r + rr;
        const uint4* wr = reinterpret_cast<const uint4*>(rnn_w_sp + (size_t)r * 512);
        float acc = 0.0f;
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int v = lane + iter * 32; // 0..63 (64 * 8 = 512)
            uint4 w8 = __ldg(wr + v);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]), wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]), wf3 = __bfloat1622float2(wb[3]);
            const float4* xf = reinterpret_cast<const float4*>(sp + (v << 3));
            float4 x0 = xf[0], x1 = xf[1];
            acc = fmaf(wf0.x, x0.x, acc); acc = fmaf(wf0.y, x0.y, acc);
            acc = fmaf(wf1.x, x0.z, acc); acc = fmaf(wf1.y, x0.w, acc);
            acc = fmaf(wf2.x, x1.x, acc); acc = fmaf(wf2.y, x1.y, acc);
            acc = fmaf(wf3.x, x1.z, acc); acc = fmaf(wf3.y, x1.w, acc);
        }
        float val = warp_sum(acc);
        if (lane == 0) {
            out_raw[r] = val + __bfloat162float(rnn_bias[r]) + c_h_i[r] + c_f[r];
        }
    }
}

// Persistent 192-block (4 blocks/SM x 48 SMs = 24 warps/SM, zero s_xh SMEM!) NVFP4 base_logits[K, Vd] in FP16!
constexpr int DSPARK_UNEMBED_BLOCKS = 192;

template <int K_CONST>
__global__ void __launch_bounds__(256)
dspark_base_logits_nvfp4_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    const __half* __restrict__ normed_h, // [K_CONST, HIDDEN]
    const float* __restrict__ fold_b,    // [V]
    __half* __restrict__ out_base_h,     // [K_CONST, V]
    int V) {
    __shared__ __half s_xh[K_CONST * HIDDEN];
    int tid = threadIdx.x;
    int total_x = K_CONST * HIDDEN;
    for (int i = tid; i < total_x; i += 256) s_xh[i] = normed_h[i];
    __syncthreads();

    int hw = tid >> 4;   // 0..15 (16 rows/CTA!)
    int lane = tid & 15; // 0..15 (9 EXACT iters!)
    int global_r = blockIdx.x * 16 + hw;
    int total_r = gridDim.x * 16;

    for (int row = global_r; row < V; row += total_r) {
        const uint2* wr = reinterpret_cast<const uint2*>(w_data + (size_t)row * (HIDDEN >> 1));
        const uint8_t* sr = w_scales + (size_t)row * (HIDDEN >> 4);
        float acc[K_CONST];
        #pragma unroll
        for (int k = 0; k < K_CONST; ++k) acc[k] = 0.0f;

        #pragma unroll
        for (int iter = 0; iter < 9; ++iter) {
            int blk = lane + iter * 16;
            uint2 w8 = ld_stream_u2(wr + blk);
            float sc = cvt_e4m3_to_float(ld_scale_u8(sr + blk));
            __half2 wh[8];
            cvt_e2m1x8_to_half2x4(w8.x, wh[0], wh[1], wh[2], wh[3]);
            cvt_e2m1x8_to_half2x4(w8.y, wh[4], wh[5], wh[6], wh[7]);
            int koff = blk << 4;
            #pragma unroll
            for (int k = 0; k < K_CONST; ++k) {
                const __half2* xb = reinterpret_cast<const __half2*>(s_xh + k * HIDDEN + koff);
                __half2 p0 = __hmul2(wh[0], xb[0]), p1 = __hmul2(wh[1], xb[1]);
                p0 = __hfma2(wh[2], xb[2], p0); p1 = __hfma2(wh[3], xb[3], p1);
                p0 = __hfma2(wh[4], xb[4], p0); p1 = __hfma2(wh[5], xb[5], p1);
                p0 = __hfma2(wh[6], xb[6], p0); p1 = __hfma2(wh[7], xb[7], p1);
                float2 pf = __half22float2(__hadd2(p0, p1));
                acc[k] = fmaf(pf.x + pf.y, sc, acc[k]);
            }
        }
        float fb = (lane == 0 && fold_b) ? fold_b[row] : 0.0f;
        #pragma unroll
        for (int k = 0; k < K_CONST; ++k) {
            float val = half_warp_sum(acc[k]) * gscale;
            if (lane == 0) out_base_h[(size_t)k * V + row] = __float2half(val + fb);
        }
    }
}

// Blackwell Tensor Core (mma.m16n8k16) NVFP4 Draft Unembed for K_CONST = 2..7!
// 192 threads (SPLITK=6 warps, U=3 steps of 128 cols/warp = 2304 exact), persistent across V!
template <int K_CONST>
__global__ void __launch_bounds__(192)
dspark_base_logits_nvfp4_mma_kernel(
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scales,
    float gscale,
    const __half* __restrict__ normed_h, // [K_CONST, HIDDEN]
    const float* __restrict__ fold_b,    // [V]
    __half* __restrict__ out_base_h,     // [K_CONST, V]
    int V, uint32_t zero) {
    constexpr int SPLITK = 6;
    constexpr int U = 3;
    constexpr int CB = HIDDEN >> 1;
    constexpr int SB = HIDDEN >> 4;
    __shared__ float cs[SPLITK][16][9];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int c_base = warp * (4 * U) + t;

    pdl_wait_fenced(zero);
    pdl_trigger();

    uint32_t xw[U][16];
    const bool lx = (g < K_CONST);
    const __half* xg = lx ? (normed_h + (size_t)g * HIDDEN) : nullptr;
    #pragma unroll
    for (int u = 0; u < U; ++u) {
        int col = (c_base + 4 * u) * 32;
        if (lx) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                uint4 q = ld_dep_u4(xg + col + 8 * v);
                xw[u][4 * v + 0] = q.x; xw[u][4 * v + 1] = q.y;
                xw[u][4 * v + 2] = q.z; xw[u][4 * v + 3] = q.w;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < 16; ++v) xw[u][v] = 0;
        }
    }

    auto decode32 = [](uint4 q, uint16_t s, uint32_t (&o)[16]) {
        const __half2 sc = cvt_e4m3x2_to_half2(s);
        const __half2 slo = __low2half2(sc), shi = __high2half2(sc);
        const uint32_t words[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            __half2 h0, h1, h2, h3;
            cvt_e2m1x8_to_half2x4(words[w], h0, h1, h2, h3);
            const __half2 sm = (w < 2) ? slo : shi;
            __half2 p0 = __hmul2(h0, sm), p1 = __hmul2(h1, sm), p2 = __hmul2(h2, sm), p3 = __hmul2(h3, sm);
            o[4 * w + 0] = *reinterpret_cast<uint32_t*>(&p0);
            o[4 * w + 1] = *reinterpret_cast<uint32_t*>(&p1);
            o[4 * w + 2] = *reinterpret_cast<uint32_t*>(&p2);
            o[4 * w + 3] = *reinterpret_cast<uint32_t*>(&p3);
        }
    };

    int n_tiles = (V + 15) / 16;
    for (int tile = blockIdx.x; tile < n_tiles; tile += gridDim.x) {
        int r0 = tile * 16;
        int ra = r0 + g, rb = r0 + g + 8;
        bool la = (ra < V), lb = (rb < V);

        uint4 aq[U], bq[U];
        uint16_t as[U], bs[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            int c = c_base + 4 * u;
            if (la) {
                aq[u] = ld_stream_u4(w_data + (size_t)ra * CB + (size_t)c * 16);
                as[u] = ld_scale_u16(w_scales + (size_t)ra * SB + (size_t)c * 2);
            } else { aq[u] = make_uint4(0, 0, 0, 0); as[u] = 0; }
            if (lb) {
                bq[u] = ld_stream_u4(w_data + (size_t)rb * CB + (size_t)c * 16);
                bs[u] = ld_scale_u16(w_scales + (size_t)rb * SB + (size_t)c * 2);
            } else { bq[u] = make_uint4(0, 0, 0, 0); bs[u] = 0; }
        }
        uint32_t dep = 0;
        #pragma unroll
        for (int u = 0; u < U; ++u) dep ^= aq[u].x ^ aq[u].w ^ bq[u].x ^ bq[u].w;
        dep &= zero;

        float d[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            uint32_t a[16], b[16];
            decode32(aq[u], as[u], a);
            decode32(bq[u], bs[u], b);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                mma_m16n8k16_f32_f16(d[0], d[1], d[2], d[3],
                                     a[2 * i], b[2 * i], a[2 * i + 1], b[2 * i + 1],
                                     xw[u][2 * i] ^ dep, xw[u][2 * i + 1],
                                     d[0], d[1], d[2], d[3]);
            }
        }
        cs[warp][g][2 * t]     = d[0];
        cs[warp][g][2 * t + 1] = d[1];
        cs[warp][g + 8][2 * t]     = d[2];
        cs[warp][g + 8][2 * t + 1] = d[3];
        __syncthreads();

        if (tid < 16 * K_CONST) {
            int k = tid >> 4;
            int r = tid & 15;
            int row = r0 + r;
            if (row < V) {
                float s = cs[0][r][k] + cs[1][r][k] + cs[2][r][k]
                        + cs[3][r][k] + cs[4][r][k] + cs[5][r][k];
                float fb = fold_b ? __ldg(fold_b + row) : 0.0f;
                out_base_h[(size_t)k * V + row] = __float2half(s * gscale + fb);
            }
        }
        __syncthreads();
    }
}

static_assert(sizeof(SampleScratch) <= MTP_BLOCK_SIZE * HIDDEN * sizeof(float));

constexpr int MARKOV_BLOCKS = 192; // 4 blocks/SM x 48 SMs = 1.00 exact wave on GB10

template <int KIND> // 0=BF16 (f32 base_logits), 2=NVFP4 (fp16 base_logits_h + ld_stream)
__global__ void __launch_bounds__(256)
markov_fold_argmax_stage1_kernel(
    const void* __restrict__ fold_data,
    const uint8_t* __restrict__ fold_scales,
    float fold_gscale,
    const void* __restrict__ base_logits,  // [V]: __half* when base_is_fp16 else float*
    bool base_is_fp16,
    const float* __restrict__ fold_b,      // optional [V]
    const float* __restrict__ raw_rnn,     // [768]: gate[0..255], cand[256..511], lat[512..767]
    float* __restrict__ state,             // [256] updated by block 0!
    float* __restrict__ blk_val,
    int32_t* __restrict__ blk_idx,
    float* __restrict__ blk_cm,
    float* __restrict__ blk_csum,
    float* __restrict__ out_step_probs,
    SampleScratch* __restrict__ scratch,
    const SampleConfig* __restrict__ sample_cfg,
    int V, const float* confidence, float threshold, int step) {
    if (!need_markov_step(confidence, threshold, step)) return;
    const bool need_conf = (confidence != nullptr);
    const bool write_logits = (out_step_probs != nullptr) && (sample_cfg != nullptr && sample_cfg->inv_temp > 0.0f && sample_cfg->top_k != 1);
    __shared__ __half s_lh[256];
    __shared__ float s_lf[256];
    int tid = threadIdx.x;
    float lat_v = fast_tanh(raw_rnn[512 + tid]);
    s_lf[tid] = lat_v;
    s_lh[tid] = __float2half(lat_v);
    if (blockIdx.x == 0) {
        float gate = fast_sigmoid(raw_rnn[tid]);
        float cand = fast_tanh(raw_rnn[256 + tid]);
        state[tid] = gate * state[tid] + (1.0f - gate) * cand;
        if (write_logits) scratch->hist[tid] = 0ull;
    }
    __syncthreads();

    constexpr int TPR = (KIND == 2) ? 16 : 32;
    constexpr int RPB = 256 / TPR; // 16 rows/block for NVFP4 (0% idle!), 8 for BF16
    int r_in_blk = (TPR == 16) ? (tid >> 4) : (tid >> 5);
    int lane = tid & (TPR - 1);
    int gr = blockIdx.x * RPB + r_in_blk;
    int tr = gridDim.x * RPB;

    float bv = -1e30f;
    int32_t bi = 0;
    float cm = -1e30f;
    float csum = 0.0f;

    for (int row = gr; row < V; row += tr) {
        float acc = 0.0f;
        if constexpr (KIND == 2) {
            // HALF-WARP: K = 256 -> 16 blocks of 16 -> 1 EXACT block per lane, L2-streaming!
            const uint2* wr = reinterpret_cast<const uint2*>(
                static_cast<const uint8_t*>(fold_data) + (size_t)row * 128);
            const uint8_t* sr = fold_scales + (size_t)row * 16;
            uint2 w8 = ld_stream_u2(wr + lane);
            float sc = cvt_e4m3_to_float(ld_scale_u8(sr + lane));
            const __half2* xh = reinterpret_cast<const __half2*>(s_lh + (lane << 4));
            acc = half_warp_sum(nvfp4_block16_dot(w8, xh) * sc) * fold_gscale;
        } else {
            // BF16: K = 256 -> 32 uint4 vectors (1 per lane!)
            const uint4* wr = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(fold_data) + (size_t)row * 256);
            uint4 w8 = __ldg(wr + lane);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            float2 wf0 = __bfloat1622float2(wb[0]);
            float2 wf1 = __bfloat1622float2(wb[1]);
            float2 wf2 = __bfloat1622float2(wb[2]);
            float2 wf3 = __bfloat1622float2(wb[3]);
            const float4* xf = reinterpret_cast<const float4*>(s_lf + (lane << 3));
            float4 x0 = xf[0], x1 = xf[1];
            acc = fmaf(wf0.x, x0.x, acc); acc = fmaf(wf0.y, x0.y, acc);
            acc = fmaf(wf1.x, x0.z, acc); acc = fmaf(wf1.y, x0.w, acc);
            acc = fmaf(wf2.x, x1.x, acc); acc = fmaf(wf2.y, x1.y, acc);
            acc = fmaf(wf3.x, x1.z, acc); acc = fmaf(wf3.y, x1.w, acc);
            acc = warp_sum(acc);
        }
        if (lane == 0) {
            float bl = base_is_fp16
                ? __half2float(__ldg(static_cast<const __half*>(base_logits) + row))
                : static_cast<const float*>(base_logits)[row];
            float total = bl + (fold_b ? fold_b[row] : 0.0f) + acc;
            if (total > bv) { bv = total; bi = row; }
            if (need_conf || write_logits) {
                float cap = fast_tanh(total * (1.0f / FINAL_SOFTCAP)) * FINAL_SOFTCAP;
                if (write_logits) out_step_probs[row] = cap;
                if (need_conf) {
                    if (cap > cm) {
                        csum = (csum > 0.0f) ? (csum * __expf(cm - cap) + 1.0f) : 1.0f;
                        cm = cap;
                    } else {
                        csum += __expf(cap - cm);
                    }
                }
            }
        }
    }

    __shared__ float sv[RPB], scm[RPB], scs[RPB];
    __shared__ int32_t si[RPB];
    if (lane == 0) {
        sv[r_in_blk] = bv; si[r_in_blk] = bi;
        if (need_conf) { scm[r_in_blk] = cm; scs[r_in_blk] = csum; }
    }
    __syncthreads();
    if (tid == 0) {
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < RPB; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        blk_val[blockIdx.x] = bv;
        blk_idx[blockIdx.x] = bi;
        if (need_conf) {
            cm = scm[0]; csum = scs[0];
            for (int w = 1; w < RPB; ++w) {
                if (scs[w] > 0.0f) {
                    float nm = fmaxf(cm, scm[w]);
                    csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + scs[w] * __expf(scm[w] - nm);
                    cm = nm;
                }
            }
            blk_cm[blockIdx.x] = cm;
            blk_csum[blockIdx.x] = csum;
        }
    }
}

__global__ void markov_fold_argmax_stage2_kernel(
    const float* __restrict__ blk_val,
    const int32_t* __restrict__ blk_idx,
    const float* __restrict__ blk_cm,
    const float* __restrict__ blk_csum,
    const int32_t* __restrict__ draft_vocab_ids, // optional remap to real vocab ID
    int32_t* __restrict__ out_tok,
    float* __restrict__ confidence,
    const float* __restrict__ step_logits, // softcapped, from stage 1
    SampleScratch* __restrict__ scratch,
    float* __restrict__ out_q_sel,
    int32_t* __restrict__ d_draft_is_delta,
    const SampleConfig* __restrict__ sample_cfg,
    int step_idx,
    int V, float threshold) {
    if (!need_markov_step(confidence, threshold, step_idx)) return;
    // Greedy and top_k == 1 need one block. The target is greedy then too and never reads q.
    const bool do_sample = (sample_cfg != nullptr && sample_cfg->inv_temp > 0.0f && sample_cfg->top_k != 1 && step_logits != nullptr);
    if (!do_sample && blockIdx.x != 0) return;
    const bool need_conf = (confidence != nullptr);
    float* out_conf = need_conf ? confidence + step_idx : nullptr;
    int tid = threadIdx.x;
    float bv = -1e30f;
    int32_t bi = 0;
    float cm = -1e30f;
    float csum = 0.0f;
    for (int i = tid; i < MARKOV_BLOCKS; i += 256) {
        float v = blk_val[i];
        int32_t idx = blk_idx[i];
        if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
        if (need_conf) {
            float bcm = blk_cm[i], bcs = blk_csum[i];
            if (bcs > 0.0f) {
                float nm = fmaxf(cm, bcm);
                csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + bcs * __expf(bcm - nm);
                cm = nm;
            }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        if (need_conf) {
            float om = __shfl_xor_sync(0xffffffffu, cm, off);
            float os = __shfl_xor_sync(0xffffffffu, csum, off);
            if (os > 0.0f) {
                float nm = fmaxf(cm, om);
                csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + os * __expf(om - nm);
                cm = nm;
            }
        }
    }
    __shared__ float sv[8], scm[8], scs[8];
    __shared__ int32_t si[8];
    if ((tid & 31) == 0) {
        sv[tid >> 5] = bv; si[tid >> 5] = bi;
        if (need_conf) { scm[tid >> 5] = cm; scs[tid >> 5] = csum; }
    }
    __syncthreads();

    __shared__ unsigned long long histogram[256];
    __shared__ float s_max_cap;
    if (tid == 0) {
        bv = sv[0]; bi = si[0];
        for (int w = 1; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) { bv = sv[w]; bi = si[w]; }
        }
        if (need_conf) {
            cm = scm[0]; csum = scs[0];
            for (int w = 1; w < 8; ++w) {
                if (scs[w] > 0.0f) {
                    float nm = fmaxf(cm, scm[w]);
                    csum = (csum > 0.0f ? csum * __expf(cm - nm) : 0.0f) + scs[w] * __expf(scm[w] - nm);
                    cm = nm;
                }
            }
            s_max_cap = cm;
        } else {
            s_max_cap = do_sample ? (fast_tanh(bv * (1.0f / FINAL_SOFTCAP)) * FINAL_SOFTCAP) : 0.0f;
        }
        if (blockIdx.x == 0) {
            if (out_conf) *out_conf = (csum > 0.0f) ? (1.0f / csum) : 0.0f;
            if (step_idx == 0 && d_draft_is_delta) *d_draft_is_delta = 0;
            if (do_sample) {
                scratch->best = 0ull;
                scratch->done = 0u;
                scratch->max_val = s_max_cap;
                scratch->greedy = bi;
            } else {
                *out_tok = draft_vocab_ids ? draft_vocab_ids[bi] : bi;
                if (out_q_sel) *out_q_sel = 1.0f;
            }
        }
    }
    if (!do_sample) return;
    __syncthreads();
    sample_accumulate(step_logits, V, s_max_cap, sample_cfg, histogram, scratch);
}

// Draws the draft token and replaces the step's logits by the normalized q it was drawn from.
__global__ void markov_sample_kernel(
    const int32_t* __restrict__ draft_vocab_ids,
    int32_t* __restrict__ out_tok,
    const float* __restrict__ confidence,
    float* __restrict__ step_probs,
    float* __restrict__ out_q_sel,
    SampleScratch* __restrict__ scratch,
    const SampleConfig* __restrict__ sample_cfg,
    const int32_t* __restrict__ d_pos,
    int step_idx, int V, float threshold) {
    if (sample_cfg == nullptr || !(sample_cfg->inv_temp > 0.0f) || sample_cfg->top_k == 1 || step_probs == nullptr) return;
    if (!need_markov_step(confidence, threshold, step_idx)) return;
    __shared__ unsigned long long s[256];
    const SampleCut cut = sample_cut(sample_cfg, scratch, s);
    const float max_cap = scratch->max_val, inv_temp = sample_cfg->inv_temp;
    const uint64_t draft_seed = sample_cfg->seed ^ 0xD5A2C1B39E3779B9ULL;
    const int32_t pos = (d_pos ? (*d_pos) : 0) + step_idx;
    unsigned long long best = 0ull;
    for (int row = blockIdx.x * 256 + threadIdx.x; row < V; row += SAMPLE_BLOCKS * 256) {
        const float d = (max_cap - step_probs[row]) * inv_temp;
        if (d * SAMPLE_HIST_SCALE < cut.limit) {
            step_probs[row] = __expf(-d) * cut.inv_z;
            best = max(best, sample_key(hash_gumbel(draft_seed, pos, row) - d, row));
        } else {
            step_probs[row] = 0.0f;
        }
    }
    int32_t pk;
    if (sample_merge(best, scratch, &pk)) {
        if (pk < 0) pk = scratch->greedy;
        *out_tok = draft_vocab_ids ? draft_vocab_ids[pk] : pk;
        if (out_q_sel) *out_q_sel = *static_cast<const volatile float*>(step_probs + pk);
    }
}

__global__ void copy_f_prev_zero_state_kernel(
    const float* __restrict__ f_ring, const int32_t* __restrict__ d_pos,
    float* __restrict__ out_f, float* __restrict__ state) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < HIDDEN) {
        int prev_p = (*d_pos) - 1;
        out_f[i] = (prev_p >= 0) ? f_ring[(size_t)(prev_p & 15) * HIDDEN + i] : 0.0f;
    }
    if (i < MTP_MARKOV_RANK) state[i] = 0.0f;
}

__global__ void spec_verify_kernel(
    const int32_t* __restrict__ target_preds,
    const int32_t* __restrict__ draft_tokens,
    int B,
    int32_t* __restrict__ out_accepted,
    int32_t* __restrict__ out_num_accepted,
    int32_t* __restrict__ d_pos,
    int32_t* __restrict__ d_next_anchor) {
    if (threadIdx.x != 0) return;
    int n_acc = 0;
    for (int i = 0; i < B - 1; ++i) {
        int32_t tp = target_preds[i];
        out_accepted[n_acc++] = tp;
        if (tp != draft_tokens[i]) {
            *out_num_accepted = n_acc;
            *d_pos += n_acc;
            *d_next_anchor = tp;
            return;
        }
    }
    // All B-1 drafts matched! Emit bonus token target_preds[B-1]!
    int32_t bonus = target_preds[B - 1];
    out_accepted[n_acc++] = bonus;
    *out_num_accepted = n_acc;
    *d_pos += n_acc;
    *d_next_anchor = bonus;
}

} // namespace

void launch_dspark_commit(
    const DsparkWeights& dw, const float* taps,
    void* ctx_k[MTP_LAYERS], void* ctx_v[MTP_LAYERS],
    __half* ctx_ks[MTP_LAYERS], __half* ctx_vs[MTP_LAYERS],
    int ctx_cap[MTP_LAYERS], KVFormat global_kv_fmt,
    float* f_ring, float* scratch_mix, float* scratch_kv,
    int B, const int32_t* d_pos, cudaStream_t stream,
    const BatchTokenMeta* tok_meta, const int32_t* ds_page_table,
    int max_dspark_slots) {
    const int eff_max_slots = (max_dspark_slots < MAX_DSPARK_SLOTS) ? max_dspark_slots : MAX_DSPARK_SLOTS;
    if (eff_max_slots <= 0) return;
    const bool use_half = (dw.layers[0].w_kv_ctx.kind != WeightKind::BF16);
    __half* mix_h_base = use_half ? reinterpret_cast<__half*>(scratch_mix) : nullptr;
    dspark_mix_kernel<<<dim3(B, 4), 576, 0, stream>>>(
        taps, B, dw.fuse_alpha,
        dw.layers[0].dflare_norm, dw.layers[1].dflare_norm, dw.layers[2].dflare_norm,
        dw.markov_dflare_norm, scratch_mix, mix_h_base, f_ring, d_pos, tok_meta, eff_max_slots);
    for (int l = 0; l < MTP_LAYERS; ++l) {
        if (use_half) {
            const __half* mix_lh = mix_h_base + (size_t)l * B * HIDDEN;
            launch_linear_h(dw.layers[l].w_kv_ctx, mix_lh, scratch_kv, B, false, stream);
        } else {
            const float* mix_l = scratch_mix + (size_t)l * B * HIDDEN;
            launch_linear(dw.layers[l].w_kv_ctx, mix_l, scratch_kv, B, false, stream);
        }
        const bool is_loc = dw.layers[l].is_local;
        KVFormat lfmt = is_loc ? KVFormat::BF16 : global_kv_fmt;
        const int32_t* pt = is_loc ? nullptr : ds_page_table;
        if (lfmt == KVFormat::FP8) {
            dspark_store_ctx_kv_kernel<1><<<dim3(B, NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
                scratch_kv, dw.layers[l].k_norm_ctx, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], is_loc, d_pos, tok_meta, pt, eff_max_slots);
        } else if (lfmt == KVFormat::Q4) {
            dspark_store_ctx_kv_kernel<2><<<dim3(B, NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
                scratch_kv, dw.layers[l].k_norm_ctx, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], is_loc, d_pos, tok_meta, pt, eff_max_slots);
        } else if (lfmt == KVFormat::Q4D4) {
            dspark_store_ctx_kv_kernel<3><<<dim3(B, NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
                scratch_kv, dw.layers[l].k_norm_ctx, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], is_loc, d_pos, tok_meta, pt, eff_max_slots);
        } else {
            dspark_store_ctx_kv_kernel<0><<<dim3(B, NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
                scratch_kv, dw.layers[l].k_norm_ctx, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], is_loc, d_pos, tok_meta, pt, eff_max_slots);
        }
    }
}

void launch_dspark_draft(
    const ModelWeights& mw, const int32_t* d_anchor_token, const int32_t* d_pos, int num_drafts,
    void* ctx_k[MTP_LAYERS], void* ctx_v[MTP_LAYERS],
    const __half* ctx_ks[MTP_LAYERS], const __half* ctx_vs[MTP_LAYERS],
    int ctx_cap[MTP_LAYERS], KVFormat global_kv_fmt, float* split_buf,
    const float* f_ring, float* ws, int32_t* out_draft_tokens, float* out_draft_conf, float threshold,
    const SampleConfig* sample_cfg, float* out_draft_probs, float* out_draft_q_sel,
    int32_t* out_draft_is_delta, cudaStream_t stream, const int32_t* ds_page_table) {
    const DsparkWeights& dw = mw.dspark;

    // Partition preallocated DSpark workspace (in floats):
    float* block_x     = ws;
    float* normed      = block_x + MTP_BLOCK_SIZE * HIDDEN;
    __half* normed_h   = reinterpret_cast<__half*>(normed + MTP_BLOCK_SIZE * HIDDEN);
    float* qkv         = reinterpret_cast<float*>(normed_h + MTP_BLOCK_SIZE * HIDDEN);
    float* attn_out    = qkv + MTP_BLOCK_SIZE * (Q_DIM + 2 * KV_DIM);
    __half* attn_out_h = reinterpret_cast<__half*>(attn_out + MTP_BLOCK_SIZE * Q_DIM);
    float* gu          = reinterpret_cast<float*>(attn_out_h + MTP_BLOCK_SIZE * Q_DIM);
    float* swiglu      = gu + MTP_BLOCK_SIZE * (2 * MTP_INTERMEDIATE);
    __half* swiglu_h   = reinterpret_cast<__half*>(swiglu + MTP_BLOCK_SIZE * MTP_INTERMEDIATE);
    float* f_prev      = reinterpret_cast<float*>(swiglu_h + MTP_BLOCK_SIZE * MTP_INTERMEDIATE);
    float* c_f         = f_prev + HIDDEN;
    float* c_h         = c_f + 3 * MTP_MARKOV_RANK;
    float* state       = c_h + MTP_MAX_DRAFTS * (3 * MTP_MARKOV_RANK);
    float* raw_rnn     = state + MTP_MARKOV_RANK;
    float* blk_val     = raw_rnn + 3 * MTP_MARKOV_RANK;
    int32_t* blk_idx   = reinterpret_cast<int32_t*>(blk_val + MARKOV_BLOCKS);
    float* blk_cm      = reinterpret_cast<float*>(blk_idx + MARKOV_BLOCKS);
    float* blk_csum    = blk_cm + MARKOV_BLOCKS;
    float* base_logits = blk_csum + MARKOV_BLOCKS;
    // block_x is dead once the final norm has run; the Markov steps reuse it.
    auto* scratch = reinterpret_cast<SampleScratch*>(block_x);

    bool use_half = (dw.layers[0].w_qkv.kind != WeightKind::BF16);

    // 1. Build 8-row block [anchor, mask x7]
    dspark_init_block_kernel<<<MTP_BLOCK_SIZE, 576, 0, stream>>>(
        mw.embed, mw.embed_norm, dw.mask_embed, d_anchor_token, block_x);

    // 2. Run 3 dense DSpark layers over all 8 rows (ZERO inner-loop F32->F16 conversions!)
    for (int l = 0; l < MTP_LAYERS; ++l) {
        const DsparkLayerWeights& dl = dw.layers[l];
        if (use_half) {
            dspark_rmsnorm_h_kernel<<<MTP_BLOCK_SIZE, 576, 0, stream>>>(block_x, dl.input_norm, nullptr, normed_h);
            launch_linear_h(dl.w_qkv, normed_h, qkv, MTP_BLOCK_SIZE, false, stream);
        } else {
            launch_rmsnorm(block_x, dl.input_norm, normed, MTP_BLOCK_SIZE, HIDDEN, HIDDEN, RMS_EPS, stream);
            launch_linear(dl.w_qkv, normed, qkv, MTP_BLOCK_SIZE, false, stream);
        }
        dspark_block_qk_rope_kernel<<<dim3(MTP_BLOCK_SIZE, NUM_HEADS + NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
            qkv, dl.q_norm, dl.k_norm, d_pos);
        if (dl.is_local) {
            dim3 sgrid(NUM_KV_HEADS, DSPARK_LOCAL_SPLITS);
            dspark_attn_bulk_splitk_kernel<0, DSPARK_LOCAL_SPLITS><<<sgrid, 128, 0, stream>>>(
                qkv, ctx_k[l], ctx_v[l], nullptr, nullptr, ctx_cap[l], SWA_WINDOW, d_pos, split_buf, nullptr);
        } else {
            dim3 sgrid(NUM_KV_HEADS, KV_SPLIT_K);
            if (global_kv_fmt == KVFormat::FP8) {
                dspark_attn_bulk_splitk_kernel<1, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                    qkv, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], 0, d_pos, split_buf, ds_page_table);
            } else if (global_kv_fmt == KVFormat::Q4) {
                dspark_attn_bulk_splitk_kernel<2, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                    qkv, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], 0, d_pos, split_buf, ds_page_table);
            } else if (global_kv_fmt == KVFormat::Q4D4) {
                dspark_attn_bulk_splitk_kernel<3, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                    qkv, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], 0, d_pos, split_buf, ds_page_table);
            } else {
                dspark_attn_bulk_splitk_kernel<0, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                    qkv, ctx_k[l], ctx_v[l], ctx_ks[l], ctx_vs[l], ctx_cap[l], 0, d_pos, split_buf, ds_page_table);
            }
        }
        dspark_block_attn_kernel<<<dim3(NUM_HEADS, MTP_BLOCK_SIZE), 256, 0, stream>>>(
            qkv, split_buf, ctx_cap[l], dl.is_local ? SWA_WINDOW : 0, d_pos,
            use_half ? nullptr : attn_out, use_half ? attn_out_h : nullptr);
        if (use_half) launch_linear_h(dl.w_o, attn_out_h, block_x, MTP_BLOCK_SIZE, true, stream);
        else          launch_linear(dl.w_o, attn_out, block_x, MTP_BLOCK_SIZE, true, stream);

        if (use_half) {
            dspark_rmsnorm_h_kernel<<<MTP_BLOCK_SIZE, 576, 0, stream>>>(block_x, dl.post_norm, nullptr, normed_h);
            launch_linear_h(dl.w_gu, normed_h, gu, MTP_BLOCK_SIZE, false, stream);
            dspark_swiglu_kernel<<<dim3(((MTP_INTERMEDIATE >> 2) + 255) / 256, MTP_BLOCK_SIZE), 256, 0, stream>>>(
                gu, nullptr, swiglu_h);
            launch_linear_h(dl.w_down, swiglu_h, block_x, MTP_BLOCK_SIZE, true, stream);
        } else {
            launch_rmsnorm(block_x, dl.post_norm, normed, MTP_BLOCK_SIZE, HIDDEN, HIDDEN, RMS_EPS, stream);
            launch_linear(dl.w_gu, normed, gu, MTP_BLOCK_SIZE, false, stream);
            dspark_swiglu_kernel<<<dim3(((MTP_INTERMEDIATE >> 2) + 255) / 256, MTP_BLOCK_SIZE), 256, 0, stream>>>(
                gu, swiglu, nullptr);
            launch_linear(dl.w_down, swiglu, block_x, MTP_BLOCK_SIZE, true, stream);
        }
    }

    // 3. Final norm on rows 1..num_drafts -> normed (F32 for rnn_w_h) + normed_h (F16 for unembed_draft!)
    dspark_rmsnorm_h_kernel<<<num_drafts, 576, 0, stream>>>(block_x + HIDDEN, dw.norm_w, normed, normed_h);

    // 4. Precompute Markov inputs + zero RNN state in ONE kernel (no cudaMemsetAsync!)
    copy_f_prev_zero_state_kernel<<<(HIDDEN + 255) / 256, 256, 0, stream>>>(f_ring, d_pos, f_prev, state);
    launch_bf16_linear(dw.rnn_w_f, f_prev, c_f, 1, 3 * MTP_MARKOV_RANK, HIDDEN, stream);
    launch_bf16_linear(dw.rnn_w_h, normed, c_h, num_drafts, 3 * MTP_MARKOV_RANK, HIDDEN, stream);

    // 5. Precompute base_logits[0..num_drafts-1, 0..Vd-1] (+ fold_b inline in FP16 for NVFP4!)
    int Vd = dw.draft_vocab_size;
    bool fold_b_in_base = false;
    bool base_is_fp16 = false;
    __half* base_logits_h = reinterpret_cast<__half*>(base_logits);
    if (dw.unembed_draft.kind == WeightKind::NVFP4) {
        fold_b_in_base = true;
        base_is_fp16 = true;
        const auto* wd = static_cast<const uint8_t*>(dw.unembed_draft.data);
        const auto* ws_sc = dw.unembed_draft.scales;
        float gs = dw.unembed_draft.global_scale;
        switch (num_drafts) {
            case 1: dspark_base_logits_nvfp4_kernel<1><<<DSPARK_UNEMBED_BLOCKS, 256, 0, stream>>>(wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd); break;
            case 2: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<2>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
            case 3: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<3>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
            case 4: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<4>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
            case 5: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<5>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
            case 6: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<6>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
            case 7: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<7>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, normed_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        }
    } else if (dw.unembed_draft.kind != WeightKind::BF16) {
        launch_linear_h(dw.unembed_draft, normed_h, base_logits, num_drafts, false, stream);
    } else {
        launch_linear(dw.unembed_draft, normed, base_logits, num_drafts, false, stream);
    }

    // 6. Run num_drafts sequential Markov steps (24-block coalesced RNN + half-warp fused argmax + exact confidence!)
    const float* fb_arg = fold_b_in_base ? nullptr : dw.fold_b;
    for (int i = 0; i < num_drafts; ++i) {
        const int32_t* prev_ptr = (i == 0) ? d_anchor_token : (out_draft_tokens + i - 1);
        markov_rnn_proj_kernel<<<24, 128, 0, stream>>>(
            dw.rnn_w_sp, dw.rnn_bias, dw.markov_w1,
            c_h + i * (3 * MTP_MARKOV_RANK), c_f, prev_ptr, state, raw_rnn,
            out_draft_conf, threshold, i);

        const void* bl_i = base_is_fp16
            ? static_cast<const void*>(base_logits_h + (size_t)i * Vd)
            : static_cast<const void*>(base_logits + (size_t)i * Vd);
        float* dp_i = out_draft_probs ? (out_draft_probs + (size_t)i * Vd) : nullptr;
        if (dw.fold_w.kind == WeightKind::NVFP4) {
            markov_fold_argmax_stage1_kernel<2><<<MARKOV_BLOCKS, 256, 0, stream>>>(
                dw.fold_w.data, dw.fold_w.scales, dw.fold_w.global_scale,
                bl_i, base_is_fp16, fb_arg, raw_rnn, state, blk_val, blk_idx, blk_cm, blk_csum,
                dp_i, scratch, sample_cfg, Vd, out_draft_conf, threshold, i);
        } else {
            markov_fold_argmax_stage1_kernel<0><<<MARKOV_BLOCKS, 256, 0, stream>>>(
                dw.fold_w.data, nullptr, 1.0f,
                bl_i, base_is_fp16, fb_arg, raw_rnn, state, blk_val, blk_idx, blk_cm, blk_csum,
                dp_i, scratch, sample_cfg, Vd, out_draft_conf, threshold, i);
        }
        float* qs_i = out_draft_q_sel ? (out_draft_q_sel + i) : nullptr;
        markov_fold_argmax_stage2_kernel<<<SAMPLE_BLOCKS, 256, 0, stream>>>(
            blk_val, blk_idx, blk_cm, blk_csum, dw.draft_vocab_ids,
            out_draft_tokens + i, out_draft_conf, dp_i, scratch, qs_i, out_draft_is_delta,
            sample_cfg, i, Vd, threshold);
        markov_sample_kernel<<<SAMPLE_BLOCKS, 256, 0, stream>>>(
            dw.draft_vocab_ids, out_draft_tokens + i, out_draft_conf, dp_i, qs_i, scratch,
            sample_cfg, d_pos, i, Vd, threshold);
    }
}

void launch_dspark_draft_batched(
    const ModelWeights& mw,
    const DsparkSlotDraftDesc* slots,
    int n_slots,
    const __half* ctx_ks[MTP_LAYERS],
    const __half* ctx_vs[MTP_LAYERS],
    int ctx_cap[MTP_LAYERS],
    KVFormat global_kv_fmt,
    float* split_buf,
    float* ws,
    int32_t* out_draft_is_delta,
    cudaStream_t stream) {
    const DsparkWeights& dw = mw.dspark;
    if (n_slots <= 0 || n_slots > MAX_DSPARK_SLOTS) {
        fprintf(stderr, "launch_dspark_draft_batched: invalid n_slots=%d (max %d)\n", n_slots, MAX_DSPARK_SLOTS);
        std::abort();
    }
    if (dw.unembed_draft.kind != WeightKind::NVFP4) {
        fprintf(stderr, "launch_dspark_draft_batched: requires NVFP4 unembed_draft (got kind=%d)\n",
                static_cast<int>(dw.unembed_draft.kind));
        std::abort();
    }
    const int tot_rows = n_slots * MTP_BLOCK_SIZE; // 16, 24, or 32
    int total_drafts = 0;
    int draft_off[MAX_DSPARK_SLOTS]{};
    for (int di = 0; di < n_slots; ++di) {
        if (slots[di].num_drafts <= 0) {
            fprintf(stderr, "launch_dspark_draft_batched: invalid slots[%d].num_drafts=%d\n",
                    di, slots[di].num_drafts);
            std::abort();
        }
        draft_off[di] = total_drafts;
        total_drafts += slots[di].num_drafts;
    }
    if (total_drafts < 1 || total_drafts > MTP_MAX_DRAFTS) {
        fprintf(stderr, "launch_dspark_draft_batched: total_drafts=%d out of bounds [1..%d]\n",
                total_drafts, MTP_MAX_DRAFTS);
        std::abort();
    }

    // Partition expanded DSpark workspace for up to 4 concurrent 8-row blocks (32 rows total):
    float* block_x      = ws;
    __half* normed_h    = reinterpret_cast<__half*>(block_x + tot_rows * HIDDEN);
    float* qkv          = reinterpret_cast<float*>(normed_h + tot_rows * HIDDEN);
    __half* attn_out_h  = reinterpret_cast<__half*>(qkv + tot_rows * (Q_DIM + 2 * KV_DIM));
    float* gu           = reinterpret_cast<float*>(attn_out_h + tot_rows * Q_DIM);
    __half* swiglu_h    = reinterpret_cast<__half*>(gu + tot_rows * (2 * MTP_INTERMEDIATE));
    float* final_norm   = reinterpret_cast<float*>(swiglu_h + tot_rows * MTP_INTERMEDIATE);
    __half* final_norm_h = reinterpret_cast<__half*>(final_norm + total_drafts * HIDDEN);
    float* f_prev       = reinterpret_cast<float*>(final_norm_h + ((total_drafts * HIDDEN + 1) & ~1));
    float* c_f          = f_prev + HIDDEN;
    float* c_h          = c_f + 3 * MTP_MARKOV_RANK;
    float* state        = c_h + MTP_MAX_DRAFTS * (3 * MTP_MARKOV_RANK);
    float* raw_rnn      = state + MTP_MARKOV_RANK;
    float* blk_val      = raw_rnn + 3 * MTP_MARKOV_RANK;
    int32_t* blk_idx    = reinterpret_cast<int32_t*>(blk_val + MARKOV_BLOCKS);
    float* blk_cm       = reinterpret_cast<float*>(blk_idx + MARKOV_BLOCKS);
    float* blk_csum     = blk_cm + MARKOV_BLOCKS;
    __half* base_logits_h = reinterpret_cast<__half*>(blk_csum + MARKOV_BLOCKS);
    // block_x is dead once the final norm has run; the Markov steps reuse it.
    auto* scratch = reinterpret_cast<SampleScratch*>(block_x);

    constexpr int QKV_STRIDE = Q_DIM + 2 * KV_DIM;

    // 1. Build 8-row block [anchor, mask x7] for each slot
    for (int di = 0; di < n_slots; ++di) {
        dspark_init_block_kernel<<<MTP_BLOCK_SIZE, 576, 0, stream>>>(
            mw.embed, mw.embed_norm, dw.mask_embed, slots[di].d_anchor_token,
            block_x + (size_t)di * MTP_BLOCK_SIZE * HIDDEN);
    }

    // 2. Run 3 DSpark layers loading EVERY NVFP4 layer weight ONCE across all n_slots!
    for (int l = 0; l < MTP_LAYERS; ++l) {
        const DsparkLayerWeights& dl = dw.layers[l];
        dspark_rmsnorm_h_kernel<<<tot_rows, 576, 0, stream>>>(block_x, dl.input_norm, nullptr, normed_h);
        launch_linear_h(dl.w_qkv, normed_h, qkv, tot_rows, false, stream);

        for (int di = 0; di < n_slots; ++di) {
            float* qkv_d = qkv + (size_t)di * MTP_BLOCK_SIZE * QKV_STRIDE;
            __half* ao_d = attn_out_h + (size_t)di * MTP_BLOCK_SIZE * Q_DIM;
            dspark_block_qk_rope_kernel<<<dim3(MTP_BLOCK_SIZE, NUM_HEADS + NUM_KV_HEADS), HEAD_DIM, 0, stream>>>(
                qkv_d, dl.q_norm, dl.k_norm, slots[di].d_pos);
            if (dl.is_local) {
                dim3 sgrid(NUM_KV_HEADS, DSPARK_LOCAL_SPLITS);
                dspark_attn_bulk_splitk_kernel<0, DSPARK_LOCAL_SPLITS><<<sgrid, 128, 0, stream>>>(
                    qkv_d, slots[di].ctx_k[l], slots[di].ctx_v[l], nullptr, nullptr,
                    ctx_cap[l], SWA_WINDOW, slots[di].d_pos, split_buf, nullptr);
            } else {
                dim3 sgrid(NUM_KV_HEADS, KV_SPLIT_K);
                if (global_kv_fmt == KVFormat::FP8) {
                    dspark_attn_bulk_splitk_kernel<1, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                        qkv_d, slots[di].ctx_k[l], slots[di].ctx_v[l], ctx_ks[l], ctx_vs[l],
                        ctx_cap[l], 0, slots[di].d_pos, split_buf, slots[di].ds_page_table);
                } else if (global_kv_fmt == KVFormat::Q4) {
                    dspark_attn_bulk_splitk_kernel<2, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                        qkv_d, slots[di].ctx_k[l], slots[di].ctx_v[l], ctx_ks[l], ctx_vs[l],
                        ctx_cap[l], 0, slots[di].d_pos, split_buf, slots[di].ds_page_table);
                } else if (global_kv_fmt == KVFormat::Q4D4) {
                    dspark_attn_bulk_splitk_kernel<3, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                        qkv_d, slots[di].ctx_k[l], slots[di].ctx_v[l], ctx_ks[l], ctx_vs[l],
                        ctx_cap[l], 0, slots[di].d_pos, split_buf, slots[di].ds_page_table);
                } else {
                    dspark_attn_bulk_splitk_kernel<0, KV_SPLIT_K><<<sgrid, 128, 0, stream>>>(
                        qkv_d, slots[di].ctx_k[l], slots[di].ctx_v[l], ctx_ks[l], ctx_vs[l],
                        ctx_cap[l], 0, slots[di].d_pos, split_buf, slots[di].ds_page_table);
                }
            }
            dspark_block_attn_kernel<<<dim3(NUM_HEADS, MTP_BLOCK_SIZE), 256, 0, stream>>>(
                qkv_d, split_buf, ctx_cap[l], dl.is_local ? SWA_WINDOW : 0, slots[di].d_pos,
                nullptr, ao_d);
        }

        launch_linear_h(dl.w_o, attn_out_h, block_x, tot_rows, true, stream);
        dspark_rmsnorm_h_kernel<<<tot_rows, 576, 0, stream>>>(block_x, dl.post_norm, nullptr, normed_h);
        launch_linear_h(dl.w_gu, normed_h, gu, tot_rows, false, stream);
        dspark_swiglu_kernel<<<dim3(((MTP_INTERMEDIATE >> 2) + 255) / 256, tot_rows), 256, 0, stream>>>(
            gu, nullptr, swiglu_h);
        launch_linear_h(dl.w_down, swiglu_h, block_x, tot_rows, true, stream);
    }

    // 3. Final norm for all drafting rows packed contiguously [0..total_drafts-1]
    for (int di = 0; di < n_slots; ++di) {
        dspark_rmsnorm_h_kernel<<<slots[di].num_drafts, 576, 0, stream>>>(
            block_x + ((size_t)di * MTP_BLOCK_SIZE + 1) * HIDDEN,
            dw.norm_w,
            final_norm + (size_t)draft_off[di] * HIDDEN,
            final_norm_h + (size_t)draft_off[di] * HIDDEN);
    }

    // 4. ONE SINGLE unembed_draft pass (259 MB NVFP4 loaded ONCE for all slots!)
    const int Vd = dw.draft_vocab_size;
    const auto* wd = static_cast<const uint8_t*>(dw.unembed_draft.data);
    const auto* ws_sc = dw.unembed_draft.scales;
    const float gs = dw.unembed_draft.global_scale;
    switch (total_drafts) {
        case 1: dspark_base_logits_nvfp4_kernel<1><<<DSPARK_UNEMBED_BLOCKS, 256, 0, stream>>>(wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd); break;
        case 2: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<2>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        case 3: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<3>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        case 4: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<4>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        case 5: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<5>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        case 6: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<6>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        case 7: launch_pdl(dspark_base_logits_nvfp4_mma_kernel<7>, dim3(DSPARK_UNEMBED_BLOCKS), 192, stream, wd, ws_sc, gs, final_norm_h, dw.fold_b, base_logits_h, Vd, 0u); break;
        default: std::abort();
    }

    // 5. Run Markov RNN + fold argmax/sample per slot using precomputed base_logits_h
    launch_bf16_linear(dw.rnn_w_h, final_norm, c_h, total_drafts, 3 * MTP_MARKOV_RANK, HIDDEN, stream);
    for (int di = 0; di < n_slots; ++di) {
        const auto& sl = slots[di];
        copy_f_prev_zero_state_kernel<<<(HIDDEN + 255) / 256, 256, 0, stream>>>(sl.f_ring, sl.d_pos, f_prev, state);
        launch_bf16_linear(dw.rnn_w_f, f_prev, c_f, 1, 3 * MTP_MARKOV_RANK, HIDDEN, stream);
        for (int i = 0; i < sl.num_drafts; ++i) {
            const int g_idx = draft_off[di] + i;
            const int32_t* prev_ptr = (i == 0) ? sl.d_anchor_token : (sl.out_draft_tokens + i - 1);
            markov_rnn_proj_kernel<<<24, 128, 0, stream>>>(
                dw.rnn_w_sp, dw.rnn_bias, dw.markov_w1,
                c_h + g_idx * (3 * MTP_MARKOV_RANK), c_f, prev_ptr, state, raw_rnn,
                nullptr, 0.0f, i);
            const void* bl_i = static_cast<const void*>(base_logits_h + (size_t)g_idx * Vd);
            float* dp_i = sl.out_draft_probs ? (sl.out_draft_probs + (size_t)i * Vd) : nullptr;
            if (dw.fold_w.kind == WeightKind::NVFP4) {
                markov_fold_argmax_stage1_kernel<2><<<MARKOV_BLOCKS, 256, 0, stream>>>(
                    dw.fold_w.data, dw.fold_w.scales, dw.fold_w.global_scale,
                    bl_i, true, nullptr, raw_rnn, state, blk_val, blk_idx, blk_cm, blk_csum,
                    dp_i, scratch, sl.sample_cfg, Vd, nullptr, 0.0f, i);
            } else {
                markov_fold_argmax_stage1_kernel<0><<<MARKOV_BLOCKS, 256, 0, stream>>>(
                    dw.fold_w.data, nullptr, 1.0f,
                    bl_i, true, nullptr, raw_rnn, state, blk_val, blk_idx, blk_cm, blk_csum,
                    dp_i, scratch, sl.sample_cfg, Vd, nullptr, 0.0f, i);
            }
            float* qs_i = sl.out_draft_q_sel ? (sl.out_draft_q_sel + i) : nullptr;
            markov_fold_argmax_stage2_kernel<<<SAMPLE_BLOCKS, 256, 0, stream>>>(
                blk_val, blk_idx, blk_cm, blk_csum, dw.draft_vocab_ids,
                sl.out_draft_tokens + i, nullptr, dp_i, scratch, qs_i,
                (di == 0) ? out_draft_is_delta : nullptr, sl.sample_cfg, i, Vd, 0.0f);
            markov_sample_kernel<<<SAMPLE_BLOCKS, 256, 0, stream>>>(
                dw.draft_vocab_ids, sl.out_draft_tokens + i, nullptr, dp_i, qs_i, scratch,
                sl.sample_cfg, sl.d_pos, i, Vd, 0.0f);
        }
    }
}

void launch_spec_verify(
    const int32_t* target_preds, const int32_t* draft_tokens, int B,
    int32_t* out_accepted_tokens, int32_t* out_num_accepted,
    int32_t* d_pos, int32_t* d_next_anchor, cudaStream_t stream) {
    spec_verify_kernel<<<1, 1, 0, stream>>>(
        target_preds, draft_tokens, B, out_accepted_tokens, out_num_accepted, d_pos, d_next_anchor);
}

} // namespace squid
