#pragma once

#include "config.hpp"
#include "kv_d4_lattice.cuh"
#include "kv_qbox.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <utility>

namespace squid {

// ============================================================================
// Blackwell Programmatic Dependent Launch (PDL) & Streaming Weight Load Primitives
// Adapted from satellitedown/inkling-2-mini-abliterated-ingine (Apache-2.0).
// Note: L2::cache_hint is intentionally omitted on CUDA 13.1 due to ptxas 13.1 bug.
// ============================================================================

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero) {
#if __CUDA_ARCH__ >= 900
    #pragma unroll 1
    for (uint32_t i = 0; i <= zero; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero;
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Programmatic dependent launch needs compute capability 9.0+ (H100, Blackwell). On older GPUs
// (A10G, L40S) the launch is a plain stream-ordered launch and pdl_wait/pdl_trigger compile to no-ops.
inline bool device_supports_pdl() {
    static const bool supported = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
    }();
    return supported;
}

template <class... KArgs, class... Args>
inline void launch_pdl(void (*kernel)(KArgs...), dim3 grid, int block, cudaStream_t stream, Args&&... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(block);
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = device_supports_pdl() ? 1 : 0;
    CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...));
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint16_t ld_scale_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ uint8_t ld_scale_u8(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint8_t>(v);
}

// Coherent, non-hoistable loads for activations/indices produced by a PDL predecessor.
__device__ __forceinline__ uint4 ld_dep_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int32_t ld_dep_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float ld_dep_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// cvt.*.e2m1x2 exists only on arch/family-specific Blackwell targets (sm_100a, sm_120a, sm_121a, ...);
// plain sm_120 PTX and pre-Blackwell GPUs take the software decode below.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define SQUID_HW_FP4_CVT 1
#else
#define SQUID_HW_FP4_CVT 0
#endif

// Software e2m1x2 decode for GPUs without cvt.e2m1x2. Placing the nibble's 3 magnitude bits at
// FP16 bits [11:9] (2 exponent bits + 1 mantissa bit) and its sign at bit 15 yields exactly
// value * 2^-14 (code 1 lands on the FP16 subnormal 2^-15), so one HMUL2 by 2^14 restores
// {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign. Low nibble -> low half, high nibble -> high half.
__device__ __forceinline__ uint32_t e2m1x2_bits_to_half2_scaled(uint32_t t) {
    return ((t << 9) & 0x00000E00u) | ((t << 12) & 0x00008000u) |
           ((t << 21) & 0x0E000000u) | ((t << 24) & 0x80000000u);
}

// Hardware Blackwell PTX FP4 (e2m1x2) -> half2 conversion!
// Single-instruction hardware decode on Blackwell (zero LUT / bitshift overhead).
__device__ __forceinline__ __half2 cvt_e2m1x2_to_half2(uint32_t byte_val) {
    uint32_t out;
#if SQUID_HW_FP4_CVT
    uint16_t tmp = static_cast<uint16_t>(byte_val);
    asm("{ .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0; }\n"
        : "=r"(out) : "h"(tmp));
#else
    out = e2m1x2_bits_to_half2_scaled(byte_val);
    return __hmul2(*reinterpret_cast<__half2*>(&out), __half2half2(__ushort_as_half(0x7400u))); // x 2^14
#endif
    return *reinterpret_cast<__half2*>(&out);
}

// Unpack 8 FP4 weights (1 uint32) into 4x half2 with ZERO shifts/masks on GB10.
__device__ __forceinline__ void cvt_e2m1x8_to_half2x4(
    uint32_t w, __half2& h0, __half2& h1, __half2& h2, __half2& h3) {
#if SQUID_HW_FP4_CVT
    uint32_t r0, r1, r2, r3;
    asm("{ .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.f16x2.e2m1x2 %3, b3; }\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(w));
    h0 = *reinterpret_cast<__half2*>(&r0);
    h1 = *reinterpret_cast<__half2*>(&r1);
    h2 = *reinterpret_cast<__half2*>(&r2);
    h3 = *reinterpret_cast<__half2*>(&r3);
#else
    const __half2 k = __half2half2(__ushort_as_half(0x7400u)); // 2^14
    uint32_t r0 = e2m1x2_bits_to_half2_scaled(w);
    uint32_t r1 = e2m1x2_bits_to_half2_scaled(w >> 8);
    uint32_t r2 = e2m1x2_bits_to_half2_scaled(w >> 16);
    uint32_t r3 = e2m1x2_bits_to_half2_scaled(w >> 24);
    h0 = __hmul2(*reinterpret_cast<__half2*>(&r0), k);
    h1 = __hmul2(*reinterpret_cast<__half2*>(&r1), k);
    h2 = __hmul2(*reinterpret_cast<__half2*>(&r2), k);
    h3 = __hmul2(*reinterpret_cast<__half2*>(&r3), k);
#endif
}

// Hardware Blackwell/Hopper/Ada FP8 E4M3x2 -> half2 conversion
__device__ __forceinline__ __half2 cvt_e4m3x2_to_half2(uint16_t packed) {
    uint32_t out;
#if __CUDA_ARCH__ >= 890
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(packed));
#else
    __nv_fp8x2_e4m3 v;
    v.__x = packed;
    __half2 h = static_cast<__half2>(v);
    out = *reinterpret_cast<uint32_t*>(&h);
#endif
    return *reinterpret_cast<__half2*>(&out);
}

__device__ __forceinline__ float cvt_e4m3_to_float(uint8_t code) {
    __nv_fp8_e4m3 v;
    v.__x = code;
    return static_cast<float>(v);
}

__device__ __forceinline__ uint8_t float_to_e4m3(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float cvt_ue8m0_to_float(uint8_t e) {
    uint32_t bits = (e == 0) ? 0x00400000u : (e == 255 ? 0x7fc00000u : (uint32_t(e) << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint16_t float_to_bf16_bits(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<uint16_t*>(&b);
}

__device__ __forceinline__ float round_bf16(float f) {
    return __bfloat162float(__float2bfloat16(f));
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

constexpr float SAMPLE_HIST_RANGE = 20.0f;
constexpr float SAMPLE_HIST_SCALE = 256.0f / SAMPLE_HIST_RANGE;

// Low bits count vocabulary entries. The count cannot carry into the
// fixed-point mass, so one shared atomic adds both quantities exactly.
constexpr int SAMPLE_HIST_COUNT_BITS = 18;
constexpr unsigned SAMPLE_HIST_COUNT_MASK = (1u << SAMPLE_HIST_COUNT_BITS) - 1;
static_assert(VOCAB_UNPADDED <= SAMPLE_HIST_COUNT_MASK);

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float half_warp_sum(float v) {
    const unsigned mask = (threadIdx.x & 16) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// Compute dot product of 16 elements: 8 bytes (uint2) of packed e2m1 weights x 16 halfs (4x half2 pairs),
// accumulated in half2 and returned as float (to be multiplied by E4M3 block scale).
__device__ __forceinline__ float nvfp4_block16_dot(uint2 w8, const __half2* __restrict__ xh) {
    __half2 h0, h1, h2, h3, h4, h5, h6, h7;
    cvt_e2m1x8_to_half2x4(w8.x, h0, h1, h2, h3);
    cvt_e2m1x8_to_half2x4(w8.y, h4, h5, h6, h7);
    __half2 p0 = __hmul2(h0, xh[0]);
    __half2 p1 = __hmul2(h1, xh[1]);
    p0 = __hfma2(h2, xh[2], p0);
    p1 = __hfma2(h3, xh[3], p1);
    p0 = __hfma2(h4, xh[4], p0);
    p1 = __hfma2(h5, xh[5], p1);
    p0 = __hfma2(h6, xh[6], p0);
    p1 = __hfma2(h7, xh[7], p1);
    float2 f = __half22float2(__hadd2(p0, p1));
    return f.x + f.y;
}

// Hardware FP16 Tensor Core MMA: D[16,8] = A[16,16] * B[16,8] + C[16,8] (FP32 accumulate)
__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
}

// Translate logical token index `t` to physical KV slot index.
// When `page_table == nullptr`, uses contiguous modular indexing `t % kv_cap`.
__device__ __forceinline__ int kv_phys_slot(
    const int32_t* __restrict__ page_table, int t, int kv_cap) {
    if (!page_table) return t % kv_cap;
    return (page_table[t >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (t & KV_PAGE_MASK);
}

// Store one 128-dim KV head using 128 threads (tid = 0..127, 4 warps, caller provides sm[4]).
// KV_FMT: 0 = BF16, 1 = FP8 (E4M3 + per-head half scale), 2 = Q4 ([-7..7]+7 + group-64 half scale),
//         3 = Q4D4 (FWHT-4 + Conway-Sloane D4 dual-shell lattice 4-bit + group-64 half scale).
template <int KV_FMT>
__device__ __forceinline__ void store_kv_head_128(
    float val, int slot, int h, int tid,
    void* __restrict__ cache, __half* __restrict__ scales, float* sm) {
    if constexpr (KV_FMT == 0) {
        static_cast<__nv_bfloat16*>(cache)[(size_t)slot * KV_DIM + h * HEAD_DIM + tid] = __float2bfloat16(val);
    } else if constexpr (KV_FMT == 1) {
        int warp = tid >> 5;
        int lane = tid & 31;
        float wm = warp_max(fabsf(val));
        if (lane == 0) sm[warp] = wm;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        __half sc_h = __float2half(fminf(fmaxf(amax / 448.0f, 1e-7f), 65504.0f));
        if (tid == 0) scales[(size_t)slot * NUM_KV_HEADS + h] = sc_h;
        float sc = __half2float(sc_h);
        static_cast<uint8_t*>(cache)[(size_t)slot * KV_DIM + h * HEAD_DIM + tid] = float_to_e4m3(val / sc);
    } else if constexpr (KV_FMT == 2) {
        int warp = tid >> 5;
        int lane = tid & 31;
        float wm = warp_max(fabsf(val));
        if (lane == 0) sm[warp] = wm;
        __syncthreads();
        int g = tid >> 6; // 0 (dims 0..63) or 1 (dims 64..127)
        float gmax = fmaxf(sm[g * 2], sm[g * 2 + 1]);
        __half sc_h = __float2half(fminf(fmaxf(gmax / 7.0f, 1e-7f), 65504.0f));
        if ((tid & 63) == 0) scales[(size_t)slot * KV_Q4_SCALES_PER_TOK + h * 2 + g] = sc_h;
        float sc = __half2float(sc_h);
        int q = max(-7, min(7, __float2int_rn(val / sc))) + 7; // 0..14
        int q_odd = __shfl_xor_sync(0xffffffffu, q, 1);
        if ((tid & 1) == 0) {
            static_cast<uint8_t*>(cache)[(size_t)slot * (KV_DIM >> 1) + h * 64 + (tid >> 1)] =
                static_cast<uint8_t>(q | (q_odd << 4));
        }
    } else {
        // KV_FMT == 3: Q4D4 (warp-shuffle FWHT-4 + group-64 scale + dual-shell Conway-Sloane D4 lattice)
        int lane4 = tid & 3;
        float p1 = __shfl_xor_sync(0xffffffffu, val, 1);
        float t1 = (lane4 & 1) ? (p1 - val) : (val + p1);
        float p2 = __shfl_xor_sync(0xffffffffu, t1, 2);
        float y = 0.5f * ((lane4 & 2) ? (p2 - t1) : (t1 + p2));

        int warp = tid >> 5;
        int lane = tid & 31;
        float wm = warp_max(fabsf(y));
        if (lane == 0) sm[warp] = wm;
        __syncthreads();
        int g = tid >> 6; // 0 (dims 0..63) or 1 (dims 64..127)
        float gmax = fmaxf(sm[g * 2], sm[g * 2 + 1]);
        __half sc_h = __float2half(fminf(fmaxf(gmax / 7.0f, 1e-7f), 65504.0f));
        if ((tid & 63) == 0) scales[(size_t)slot * KV_Q4_SCALES_PER_TOK + h * 2 + g] = sc_h;
        float sc = __half2float(sc_h);

        float ys = y / sc;
        float qv[4];
        qv[0] = ys;
        qv[1] = __shfl_down_sync(0xffffffffu, ys, 1);
        qv[2] = __shfl_down_sync(0xffffffffu, ys, 2);
        qv[3] = __shfl_down_sync(0xffffffffu, ys, 3);
        if (lane4 == 0) {
            uint16_t word = kv_d4_pack_coset(qv);
            reinterpret_cast<uint16_t*>(
                static_cast<uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + h * 64)[tid >> 2] = word;
        }
    }
}

// Load 4 contiguous KV elements at (slot, kvh, d_off = lane*4) into two float2s.
template <int KV_FMT>
__device__ __forceinline__ void load_kv_4elems(
    const void* __restrict__ cache, const __half* __restrict__ scales,
    int slot, int kvh, int d_off, float2& out0, float2& out1) {
    if constexpr (KV_FMT == 0) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            static_cast<const __nv_bfloat16*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM + d_off));
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
        out0 = __bfloat1622float2(b[0]);
        out1 = __bfloat1622float2(b[1]);
    } else if constexpr (KV_FMT == 1) {
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM + d_off));
        float sc = __half2float(__ldg(scales + (size_t)slot * NUM_KV_HEADS + kvh));
        float2 f0 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw & 0xFFFFu)));
        float2 f1 = __half22float2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw >> 16)));
        out0 = make_float2(f0.x * sc, f0.y * sc);
        out1 = make_float2(f1.x * sc, f1.y * sc);
    } else if constexpr (KV_FMT == 2) {
        uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64 + (d_off >> 1)));
        float sc = __half2float(__ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (d_off >> 6)));
        out0 = make_float2((float(int(raw & 0xFu) - 7)) * sc, (float(int((raw >> 4) & 0xFu) - 7)) * sc);
        out1 = make_float2((float(int((raw >> 8) & 0xFu) - 7)) * sc, (float(int((raw >> 12) & 0xFu) - 7)) * sc);
    } else {
        uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64 + (d_off >> 1)));
        __half sc = __ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (d_off >> 6));
        __half2 hsc_cf = __hmul2(__half2half2(sc), __floats2half2_rn(0.5f, 0.25f));
        __half2 h01, h23;
        kv_d4_dequant_quad_h2(raw, __low2half2(hsc_cf), __high2half2(hsc_cf), &h01, &h23);
        out0 = __half22float2(h01);
        out1 = __half22float2(h23);
    }
}

// Cooperative loader: load 8 contiguous KV elements at (slot, kvh, sub*8) into 4x half2 (128-bit uint4)!
template <int KV_FMT>
__device__ __forceinline__ uint4 load_kv_8elems_h2x4(
    const void* __restrict__ cache, const __half* __restrict__ scales,
    int slot, int kvh, int sub) {
    __half2 h[4];
    if constexpr (KV_FMT == 0) {
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            static_cast<const __nv_bfloat16*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM) + sub);
        const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&raw);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __bfloat1622float2(b[i]);
            h[i] = __floats2half2_rn(f.x, f.y);
        }
    } else if constexpr (KV_FMT == 1) {
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM) + sub);
        __half sc = __ldg(scales + (size_t)slot * NUM_KV_HEADS + kvh);
        __half2 hsc = __half2half2(sc);
        h[0] = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x & 0xFFFFu)), hsc);
        h[1] = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.x >> 16)), hsc);
        h[2] = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y & 0xFFFFu)), hsc);
        h[3] = __hmul2(cvt_e4m3x2_to_half2(static_cast<uint16_t>(raw.y >> 16)), hsc);
    } else if constexpr (KV_FMT == 2) {
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64) + sub);
        __half sc = __ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (sub >> 3));
        __half2 hsc = __half2half2(sc);
        __half2 h1031 = __float2half2_rn(1031.0f);
        // Fast exact FP16 magic-bias nibble unpack: (0x6400 | n) = 1024+n -> sub 1031 = n-7 -> mul sc!
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t pair = (raw >> (i * 8)) & 0xFFu;
            uint32_t u32 = (0x6400u | (pair & 0xFu)) | ((0x6400u | (pair >> 4)) << 16);
            h[i] = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&u32), h1031), hsc);
        }
    } else {
        uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64) + sub);
        __half sc = __ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (sub >> 3));
        __half2 hsc_cf = __hmul2(__half2half2(sc), __floats2half2_rn(0.5f, 0.25f));
        __half2 hsc_c = __low2half2(hsc_cf);
        __half2 hsc_f = __high2half2(hsc_cf);
        kv_d4_dequant_quad_h2(static_cast<uint16_t>(raw & 0xFFFFu), hsc_c, hsc_f, &h[0], &h[1]);
        kv_d4_dequant_quad_h2(static_cast<uint16_t>(raw >> 16), hsc_c, hsc_f, &h[2], &h[3]);
    }
    return *reinterpret_cast<uint4*>(h);
}

// Load 1 KV element at (slot, kvh, dim) for 128-thread cooperative QBox page summarization.
template <int KV_FMT>
__device__ __forceinline__ float load_kv_1elem(
    const void* __restrict__ cache, const __half* __restrict__ scales,
    int slot, int kvh, int dim) {
    if constexpr (KV_FMT == 0) {
        return __bfloat162float(__ldg(
            static_cast<const __nv_bfloat16*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM + dim));
    } else if constexpr (KV_FMT == 1) {
        uint8_t b = __ldg(static_cast<const uint8_t*>(cache) + (size_t)slot * KV_DIM + kvh * HEAD_DIM + dim);
        float sc = __half2float(__ldg(scales + (size_t)slot * NUM_KV_HEADS + kvh));
        return __half2float(__low2half(cvt_e4m3x2_to_half2(static_cast<uint16_t>(b)))) * sc;
    } else if constexpr (KV_FMT == 2) {
        uint8_t byte = __ldg(static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64 + (dim >> 1));
        int nib = (dim & 1) ? ((byte >> 4) & 0xFu) : (byte & 0xFu);
        float sc = __half2float(__ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (dim >> 6)));
        return static_cast<float>(nib - 7) * sc;
    } else {
        const int quad_off = dim & ~3;
        uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(cache) + (size_t)slot * (KV_DIM >> 1) + kvh * 64 + (quad_off >> 1)));
        float sc = __half2float(__ldg(scales + (size_t)slot * KV_Q4_SCALES_PER_TOK + kvh * 2 + (dim >> 6)));
        float v[4];
        kv_d4_dequant_quad(raw, sc, v);
        return v[dim & 3];
    }
}

// 128-thread cooperative builder for one KVPageBox from `n_toks` (1..KV_PAGE_SIZE) tokens in `phys_page`.
template <int KV_FMT>
__device__ __forceinline__ void qbox_build_one_page_128(
    const void* __restrict__ k_cache,
    const __half* __restrict__ k_scale,
    int phys_page,
    int kvh,
    int n_toks,
    KVPageBox* __restrict__ qbox_pages) {
    const int tid = threadIdx.x; // 0..127
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base_slot = phys_page << KV_PAGE_SHIFT;

    float lo = 1e30f;
    float hi = -1e30f;
    if constexpr (KV_FMT == 3) {
        const int lane4 = tid & 3;
        const int quad_leader = lane & ~3;
        const int quad_byte_off = kvh * 64 + ((tid & ~3) >> 1);
        const int scale_off = kvh * 2 + (tid >> 6);
        for (int t = 0; t < n_toks; ++t) {
            const int slot = base_slot + t;
            uint32_t p01 = 0u, p23 = 0u;
            if (lane4 == 0) {
                uint16_t raw = __ldg(reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(k_cache) + (size_t)slot * (KV_DIM >> 1) + quad_byte_off));
                __half sc = __ldg(k_scale + (size_t)slot * KV_Q4_SCALES_PER_TOK + scale_off);
                __half2 hsc_cf = __hmul2(__half2half2(sc), __floats2half2_rn(0.5f, 0.25f));
                __half2 h01, h23;
                kv_d4_dequant_quad_h2(raw, __low2half2(hsc_cf), __high2half2(hsc_cf), &h01, &h23);
                p01 = *reinterpret_cast<const uint32_t*>(&h01);
                p23 = *reinterpret_cast<const uint32_t*>(&h23);
            }
            const uint32_t s01 = __shfl_sync(0xffffffffu, p01, quad_leader);
            const uint32_t s23 = __shfl_sync(0xffffffffu, p23, quad_leader);
            const uint32_t pair = (lane4 < 2) ? s01 : s23;
            const __half2 hp = *reinterpret_cast<const __half2*>(&pair);
            const float v = __half2float((lane4 & 1) ? __high2half(hp) : __low2half(hp));
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
    } else {
        for (int t = 0; t < n_toks; ++t) {
            const float v = load_kv_1elem<KV_FMT>(k_cache, k_scale, base_slot + t, kvh, tid);
            lo = fminf(lo, v);
            hi = fmaxf(hi, v);
        }
    }
    if (n_toks <= 0 || !(lo <= hi)) { lo = 0.0f; hi = 0.0f; }

    __shared__ float sm_amax[4];
    float wm = warp_max(fmaxf(fabsf(lo), fabsf(hi)));
    if (lane == 0) sm_amax[warp] = wm;
    __syncthreads();

    __shared__ uint16_t s_scale_bits;
    __shared__ float s_scale_f32;
    if (tid == 0) {
        float amax = fmaxf(fmaxf(sm_amax[0], sm_amax[1]), fmaxf(sm_amax[2], sm_amax[3]));
        uint16_t sb = fp16_scale_ceil(amax);
        s_scale_bits = sb;
        s_scale_f32 = fp16_bits_to_f32(sb);
    }
    __syncthreads();

    KVPageBox* dst = qbox_pages + (size_t)phys_page * NUM_KV_HEADS + kvh;
    dst->k_min[tid] = qbox_pack_lo(lo, s_scale_f32);
    dst->k_max[tid] = qbox_pack_hi(hi, s_scale_f32);
    if (tid == 0) {
        dst->scale_bits = s_scale_bits;
        dst->count = static_cast<uint16_t>(n_toks);
        dst->pad[0] = 0u;
        dst->pad[1] = 0u;
        dst->pad[2] = 0u;
    }
}

// Shared Blackwell FP16 Tensor Core (m16n8k16 + ldmatrix.x4 / ldmatrix.x2.trans) Split-K Bulk Engine!
// TILE_T = 32 (2 slices x 16 tokens): 17.4 KB SMEM (s_k + s_v together -> ONLY 2 syncs/tile, 4-5 blocks/SM!).
// NM = 1 (THREADS=64) for Q_CNT <= 16 (B=1..5); NM = 2 (THREADS=128) for Q_CNT <= 32 (B=6..8, DSpark).
// When `USE_QBOX && sel_pages != nullptr`, iterates over selected logical pages [p_start .. p_end) clamped to `t_end` (tail_start).
template <int KV_FMT, int Q_CNT, int Q_STRIDE, int THREADS, bool USE_QBOX = false>
__device__ __forceinline__ void run_tc_bulk_splitk(
    const float* __restrict__ q_base_ptr,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    int kv_cap,
    int kvh, int split_slot, int t_start, int t_end,
    float* __restrict__ split_buf,
    const int32_t* __restrict__ page_table = nullptr,
    int b_out_off = 0,
    int q_cnt_rt = Q_CNT,
    const int32_t* __restrict__ sel_pages = nullptr,
    int p_start = 0,
    int p_end = 0) {
    constexpr int NM = (Q_CNT > 16) ? 2 : 1;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;   // 0..7
    int tid4 = lane & 3;   // 0..3
    int slice = warp & 1;  // 0..1 (2 warps split TILE_T=32 into 16 tokens each!)
    int m_tile = warp >> 1;// 0 (or 1 when NM==2)

    float* s_m_out = split_buf + SPLIT_M_OFF;
    float* s_d_out = split_buf + SPLIT_D_OFF;
    float* s_o_out = split_buf + SPLIT_O_OFF;

    bool empty_work = (t_start >= t_end);
    if constexpr (USE_QBOX) {
        if (sel_pages != nullptr) empty_work = (p_start >= p_end);
    }
    if (empty_work) {
        if (tid < q_cnt_rt) {
            int gqa = tid % GQA_RATIO;
            int b = b_out_off + tid / GQA_RATIO;
            int h = kvh * GQA_RATIO + gqa;
            int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
            s_m_out[idx] = -1e30f;
            s_d_out[idx] = 0.0f;
        }
        return;
    }

    int q0 = m_tile * 16 + grp;
    int q1 = m_tile * 16 + grp + 8;
    const float* qp0 = nullptr;
    const float* qp1 = nullptr;
    if (q0 < q_cnt_rt) {
        int h0 = kvh * GQA_RATIO + (q0 % GQA_RATIO);
        int b0 = b_out_off + q0 / GQA_RATIO;
        qp0 = q_base_ptr + (size_t)b0 * Q_STRIDE + h0 * HEAD_DIM;
    }
    if (q1 < q_cnt_rt) {
        int h1 = kvh * GQA_RATIO + (q1 % GQA_RATIO);
        int b1 = b_out_off + q1 / GQA_RATIO;
        qp1 = q_base_ptr + (size_t)b1 * Q_STRIDE + h1 * HEAD_DIM;
    }

    uint32_t q_reg[8][4];
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        int k_off = kt * 16;
        if (qp0) {
            __half2 h0 = __floats2half2_rn(qp0[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h2 = __floats2half2_rn(qp0[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp0[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][0] = *reinterpret_cast<uint32_t*>(&h0);
            q_reg[kt][2] = *reinterpret_cast<uint32_t*>(&h2);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (qp1) {
            __half2 h1 = __floats2half2_rn(qp1[k_off + tid4 * 2] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 1] * INV_SQRT_HEAD_DIM);
            __half2 h3 = __floats2half2_rn(qp1[k_off + tid4 * 2 + 8] * INV_SQRT_HEAD_DIM,
                                           qp1[k_off + tid4 * 2 + 9] * INV_SQRT_HEAD_DIM);
            q_reg[kt][1] = *reinterpret_cast<uint32_t*>(&h1);
            q_reg[kt][3] = *reinterpret_cast<uint32_t*>(&h3);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }

    float m0 = -1e30f, m1 = -1e30f;
    float d0 = 0.0f, d1 = 0.0f;
    float o[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.0f;
    }

    // Only 17.4 KB SMEM with BOTH s_k AND s_v resident together -> 2 syncs/tile + 4-5 blocks/SM!
    __shared__ alignas(16) union {
        struct {
            __half s_k[32][HEAD_DIM + 8]; // 8,704 B
            __half s_v[32][HEAD_DIM + 8]; // 8,704 B
        } kv;
        struct {
            float m[16][2];
            float d[16][2];
            float o[2][16][HEAD_DIM + 8]; // 17,408 B (padded to avoid 8-way bank conflicts)
        } red;
    } smem;

    int c0 = tid4 * 2;
    int c1 = tid4 * 2 + 1;
    int c4 = tid4 * 2 + 8;
    int c5 = tid4 * 2 + 9;
    int t_base = slice * 16;
    int k_ld_row = t_base + ((lane & 16) >> 1) + (lane & 7);
    int k_ld_col = (lane & 8);
    int v_ld_row = t_base + (lane & 15);

    auto process_range = [&](int cur_start, int cur_end) {
        for (int t0 = cur_start; t0 < cur_end; t0 += 32) {
            int tile_len = min(32, cur_end - t0);
        // 1. Load K AND V together in one coalesced HBM burst (512 tasks: 32 tok x 16 sub)
        #pragma unroll
        for (int idx = tid; idx < 512; idx += THREADS) {
            int t_loc = idx >> 4;
            int sub = idx & 15;
            if (t_loc < tile_len) {
                int slot = kv_phys_slot(page_table, t0 + t_loc, kv_cap);
                *reinterpret_cast<uint4*>(&smem.kv.s_k[t_loc][sub * 8]) =
                    load_kv_8elems_h2x4<KV_FMT>(k_cache, k_scale, slot, kvh, sub);
                *reinterpret_cast<uint4*>(&smem.kv.s_v[t_loc][sub * 8]) =
                    load_kv_8elems_h2x4<KV_FMT>(v_cache, v_scale, slot, kvh, sub);
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.s_k[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.kv.s_v[t_loc][sub * 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        int w_len = min(16, max(0, tile_len - t_base));
        if (w_len > 0) {
            // 2. QK^T via 8x ldmatrix.x4 + 16x m16n8k16 MMAs
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t kb0, kb1, kb2, kb3;
                ldmatrix_x4(kb0, kb1, kb2, kb3, &smem.kv.s_k[k_ld_row][kt * 16 + k_ld_col]);
                mma_m16n8k16_f32_f16(s0, s1, s2, s3,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb0, kb1, s0, s1, s2, s3);
                mma_m16n8k16_f32_f16(s4, s5, s6, s7,
                                     q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
                                     kb2, kb3, s4, s5, s6, s7);
            }

            if (w_len < 16) {
                if (c0 >= w_len) { s0 = -1e30f; s2 = -1e30f; }
                if (c1 >= w_len) { s1 = -1e30f; s3 = -1e30f; }
                if (c4 >= w_len) { s4 = -1e30f; s6 = -1e30f; }
                if (c5 >= w_len) { s5 = -1e30f; s7 = -1e30f; }
            }

            float rmax0 = fmaxf(fmaxf(s0, s1), fmaxf(s4, s5));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
            rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
            float rmax1 = fmaxf(fmaxf(s2, s3), fmaxf(s6, s7));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
            rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

            float m0_new = fmaxf(m0, rmax0);
            float m1_new = fmaxf(m1, rmax1);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o[nt][0] *= alpha0;
                o[nt][1] *= alpha0;
                o[nt][2] *= alpha1;
                o[nt][3] *= alpha1;
            }

            float ps0 = (c0 < w_len) ? __expf(s0 - m0_new) : 0.0f;
            float ps1 = (c1 < w_len) ? __expf(s1 - m0_new) : 0.0f;
            float ps4 = (c4 < w_len) ? __expf(s4 - m0_new) : 0.0f;
            float ps5 = (c5 < w_len) ? __expf(s5 - m0_new) : 0.0f;
            float ps2 = (c0 < w_len) ? __expf(s2 - m1_new) : 0.0f;
            float ps3 = (c1 < w_len) ? __expf(s3 - m1_new) : 0.0f;
            float ps6 = (c4 < w_len) ? __expf(s6 - m1_new) : 0.0f;
            float ps7 = (c5 < w_len) ? __expf(s7 - m1_new) : 0.0f;

            float rsum0 = ps0 + ps1 + ps4 + ps5;
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
            rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
            float rsum1 = ps2 + ps3 + ps6 + ps7;
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
            rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
            d0 = d0 * alpha0 + rsum0; m0 = m0_new;
            d1 = d1 * alpha1 + rsum1; m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(ps0, ps1);
            __half2 hp1 = __floats2half2_rn(ps2, ps3);
            __half2 hp2 = __floats2half2_rn(ps4, ps5);
            __half2 hp3 = __floats2half2_rn(ps6, ps7);
            uint32_t pa0 = *reinterpret_cast<uint32_t*>(&hp0);
            uint32_t pa1 = *reinterpret_cast<uint32_t*>(&hp1);
            uint32_t pa2 = *reinterpret_cast<uint32_t*>(&hp2);
            uint32_t pa3 = *reinterpret_cast<uint32_t*>(&hp3);

            // 3. P @ V via 16x hardware ldmatrix.x2.trans + 16x m16n8k16 MMAs!
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                uint32_t vb0, vb1;
                ldmatrix_x2_trans(vb0, vb1, &smem.kv.s_v[v_ld_row][nt * 8]);
                mma_m16n8k16_f32_f16(o[nt][0], o[nt][1], o[nt][2], o[nt][3],
                                     pa0, pa1, pa2, pa3,
                                     vb0, vb1,
                                     o[nt][0], o[nt][1], o[nt][2], o[nt][3]);
            }
        }
        __syncthreads();
        }
    };
    if constexpr (USE_QBOX) {
        int seg_lo = sel_pages ? p_start : 0;
        int seg_hi = sel_pages ? p_end : 1;
        for (int seg = seg_lo; seg < seg_hi; ++seg) {
            int cur_start = sel_pages ? (sel_pages[seg] << KV_PAGE_SHIFT) : t_start;
            int cur_end   = sel_pages ? min(t_end, cur_start + KV_PAGE_SIZE) : t_end;
            process_range(cur_start, cur_end);
        }
    } else {
        process_range(t_start, t_end);
    }

    // 4. Reduce the 2 token-slices per M-tile (all 16 queries at once in 16.4 KB SMEM!)
    for (int mt = 0; mt < NM; ++mt) {
        if (m_tile == mt) {
            if (tid4 == 0) {
                smem.red.m[grp][slice]     = m0;
                smem.red.d[grp][slice]     = d0;
                smem.red.m[grp + 8][slice] = m1;
                smem.red.d[grp + 8][slice] = d1;
            }
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                smem.red.o[slice][grp][nt * 8 + c0]     = o[nt][0];
                smem.red.o[slice][grp][nt * 8 + c1]     = o[nt][1];
                smem.red.o[slice][grp + 8][nt * 8 + c0] = o[nt][2];
                smem.red.o[slice][grp + 8][nt * 8 + c1] = o[nt][3];
            }
        }
        __syncthreads();

        for (int i = tid; i < 16 * HEAD_DIM; i += THREADS) {
            int qi = i >> 7;
            int dim = i & 127;
            int q_glob = mt * 16 + qi;
            if (q_glob < q_cnt_rt) {
                int gqa = q_glob % GQA_RATIO;
                int b = b_out_off + q_glob / GQA_RATIO;
                int h = kvh * GQA_RATIO + gqa;
                int idx = (h * 8 + b) * KV_TOTAL_SPLITS + split_slot;
                float gm = fmaxf(smem.red.m[qi][0], smem.red.m[qi][1]);
                float gd = 0.0f, go = 0.0f;
                if (smem.red.d[qi][0] > 0.0f) {
                    float sc = __expf(smem.red.m[qi][0] - gm);
                    gd += smem.red.d[qi][0] * sc;
                    go += smem.red.o[0][qi][dim] * sc;
                }
                if (smem.red.d[qi][1] > 0.0f) {
                    float sc = __expf(smem.red.m[qi][1] - gm);
                    gd += smem.red.d[qi][1] * sc;
                    go += smem.red.o[1][qi][dim] * sc;
                }
                if (dim == 0) { s_m_out[idx] = gm; s_d_out[idx] = gd; }
                s_o_out[(size_t)idx * HEAD_DIM + dim] = go;
            }
        }
        if (mt + 1 < NM) __syncthreads();
    }
}

// Stateless SplitMix64 uniform (0, 1) and Gumbel(0, 1) noise helpers for CUDA-graph sampling.
// Strictly inside [2^-24, 1 - 2^-24] in float32 -> never produces 0.0f, 1.0f, NaN, or Inf.
__device__ __forceinline__ uint64_t hash_mix(uint64_t seed, int32_t pos, int32_t tok) {
    uint64_t h = seed ^ ((uint64_t)(uint32_t)pos * 0x9E3779B97F4A7C15ULL)
                      ^ ((uint64_t)(uint32_t)tok * 0xBF58476D1CE4E5B9ULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

__device__ __forceinline__ float hash_u01(uint64_t seed, int32_t pos, int32_t tok) {
    return ((float)(hash_mix(seed, pos, tok) >> 41) + 0.5f) * (1.0f / 8388608.0f);
}

// 1 - u keeps full float precision near 0. With u = hash_u01 the largest score had probability 2^-23,
// so tokens far down the tail were drawn several times too often.
__device__ __forceinline__ float hash_gumbel(uint64_t seed, int32_t pos, int32_t tok) {
    const float v = ((float)(uint32_t)(hash_mix(seed, pos, tok) >> 32) + 0.5f) * (1.0f / 4294967296.0f);
    return -__logf(-log1pf(-fminf(v, 0.99999994f)));  // v can round up to 1
}

// Sampling runs in two launches after stage 1: stage 2 (max, then histogram or partition sum) and the
// sampling pass, each split over SAMPLE_BLOCKS blocks per row. SampleScratch carries the results between them.
// Shared by the draft and target heads: both must cut the distribution alike.
constexpr int SAMPLE_BLOCKS = 32;
constexpr float SAMPLE_MASS_ONE = 134217728.0f; // 2^27: 2^18 rows still fit above the count bits

struct SampleScratch {
    unsigned long long hist[256]; // zeroed by stage 1
    unsigned long long best;      // running maximum of sample_key
    float z[SAMPLE_BLOCKS];       // partition sum of each block's rows when nothing is cut
    float max_val;
    int32_t greedy;
    uint32_t done;
    uint32_t unused;
};

__device__ __forceinline__ bool sample_needs_cut(const SampleConfig* sc) {
    return (sc->top_p > 0.0f && sc->top_p < 0.9999f) || sc->top_k > 0;
}

// Stage 2: accumulate this block's rows. `s` is the block's shared 256-bin histogram.
__device__ __forceinline__ void sample_accumulate(
    const float* logits, int V, float max_val, const SampleConfig* sc, unsigned long long* s, SampleScratch* out) {
    const int tid = threadIdx.x;
    const float inv_temp = sc->inv_temp;
    if (sample_needs_cut(sc)) {
        s[tid] = 0ull;
        __syncthreads();
        for (int row = blockIdx.x * 256 + tid; row < V; row += SAMPLE_BLOCKS * 256) {
            const float d = (max_val - ld_dep_f32(logits + row)) * inv_temp;
            const float t = d * SAMPLE_HIST_SCALE;
            if (!(t < 256.0f)) continue;
            const auto mass = static_cast<unsigned long long>(__expf(-d) * SAMPLE_MASS_ONE + 0.5f);
            atomicAdd(&s[max(0, static_cast<int>(t))], (mass << SAMPLE_HIST_COUNT_BITS) | 1ull);
        }
        __syncthreads();
        if (s[tid] != 0ull) atomicAdd(&out->hist[tid], s[tid]);
        return;
    }
    float z = 0.0f;
    for (int row = blockIdx.x * 256 + tid; row < V; row += SAMPLE_BLOCKS * 256) {
        const float d = (max_val - ld_dep_f32(logits + row)) * inv_temp;
        if (d * SAMPLE_HIST_SCALE < 256.0f) z += __expf(-d);
    }
    z = warp_sum(z);
    float* sz = reinterpret_cast<float*>(s);
    if ((tid & 31) == 0) sz[tid >> 5] = z;
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) z += sz[w];
        out->z[blockIdx.x] = z;
    }
}

// Sampling pass, all 256 threads: rows with (max - logit) * inv_temp * SAMPLE_HIST_SCALE < limit are kept,
// and inv_z normalizes exactly those rows. Every block computes the same values.
struct SampleCut { float limit, inv_z; };

__device__ __forceinline__ SampleCut sample_cut(const SampleConfig* sc, const SampleScratch* in, unsigned long long* s) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (!sample_needs_cut(sc)) {
        float z = 0.0f;
        for (int i = 0; i < SAMPLE_BLOCKS; ++i) z += in->z[i];
        return {256.0f, z > 0.0f ? 1.0f / z : 0.0f};
    }
    unsigned long long cum = in->hist[tid];
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned long long v = __shfl_up_sync(0xffffffffu, cum, off);
        if (lane >= off) cum += v;
    }
    if (lane == 31) s[warp] = cum;
    if (tid == 0) s[8] = 255ull; // cut bin
    __syncthreads();
    unsigned long long total = 0ull;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w == warp) cum += total;
        total += s[w];
    }
    const double mass = static_cast<double>(cum >> SAMPLE_HIST_COUNT_BITS);
    const bool hit_p = sc->top_p > 0.0f && sc->top_p < 0.9999f &&
                       mass >= static_cast<double>(sc->top_p) * static_cast<double>(total >> SAMPLE_HIST_COUNT_BITS);
    const bool hit_k = sc->top_k > 0 && static_cast<uint32_t>(cum & SAMPLE_HIST_COUNT_MASK) >= static_cast<uint32_t>(sc->top_k);
    if (hit_p || hit_k) atomicMin(&s[8], static_cast<unsigned long long>(tid));
    __syncthreads();
    const int cut = static_cast<int>(s[8]);
    if (tid == cut) s[9] = cum >> SAMPLE_HIST_COUNT_BITS;
    __syncthreads();
    const float z = static_cast<float>(s[9]) * (1.0f / SAMPLE_MASS_ONE);
    return {static_cast<float>(cut + 1), z > 0.0f ? 1.0f / z : 0.0f};
}

// Orders by score, then by lower row. 0 is below every real key.
__device__ __forceinline__ unsigned long long sample_key(float score, int32_t row) {
    const uint32_t u = __float_as_uint(score);
    return (static_cast<unsigned long long>((u >> 31) ? ~u : (u | 0x80000000u)) << 32) | ~static_cast<uint32_t>(row);
}

// Merges each thread's best key. Returns true in thread 0 of the last block to arrive, with the winner in
// *row (-1 if no row was kept). Never waits for another block.
__device__ __forceinline__ bool sample_merge(unsigned long long key, SampleScratch* sc, int32_t* row) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) key = max(key, __shfl_xor_sync(0xffffffffu, key, off));
    if ((threadIdx.x & 31) == 0) atomicMax(&sc->best, key);
    __threadfence();
    __syncthreads();
    if (threadIdx.x != 0 || atomicAdd(&sc->done, 1u) != SAMPLE_BLOCKS - 1) return false;
    __threadfence();
    const unsigned long long best = atomicMax(&sc->best, 0ull);
    *row = best ? static_cast<int32_t>(~static_cast<uint32_t>(best)) : -1;
    return true;
}

} // namespace squid
