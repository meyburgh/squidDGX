#pragma once

// FWHT-4 + Conway-Sloane D4 Dual-Shell Lattice 4-bit KV Quantization (KVFormat::Q4D4).
// Dual-compiled (__host__ __device__) with zero LUTs and identical VRAM footprint to KVFormat::Q4
// (group-64 FP16 scale + 16 bits per 4-tuple = 4.0 bits/elem payload + 2 bytes per 64 elems scale).

#include "config.hpp"
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>

#ifdef __CUDACC__
#define KV_D4_HD __host__ __device__ __forceinline__
#else
#define KV_D4_HD inline
#endif

namespace squid {

// Exact 4-point Fast Walsh-Hadamard Transform involution: H4(H4(x)) == x.
// Spreads single-coordinate spikes across 4 lanes (up to 2.0x crest-factor reduction).
// Safe when `in` and `out` alias.
KV_D4_HD void kv_d4_fwht4(const float in[4], float out[4]) {
    const float a = in[0] + in[1];
    const float b = in[0] - in[1];
    const float c = in[2] + in[3];
    const float d = in[2] - in[3];
    out[0] = 0.5f * (a + c);
    out[1] = 0.5f * (b + d);
    out[2] = 0.5f * (a - c);
    out[3] = 0.5f * (b - d);
}

// Sanitize non-finite / extreme-magnitude inputs before int32 lattice quantization:
//   - NaN -> 0.0f
//   - +/-Inf and |v| > 16384.0f -> +/-16384.0f (preserves sign, well inside int32 & sqrt(FLT_MAX))
KV_D4_HD float kv_d4_sanitize(float v) {
#ifdef __CUDA_ARCH__
    if (!isfinite(v)) return isnan(v) ? 0.0f : ((v > 0.0f) ? 16384.0f : -16384.0f);
#else
    if (!std::isfinite(v)) return std::isnan(v) ? 0.0f : ((v > 0.0f) ? 16384.0f : -16384.0f);
#endif
    if (v > 16384.0f) return 16384.0f;
    if (v < -16384.0f) return -16384.0f;
    return v;
}

// Zero-LUT Conway-Sloane D4 nearest-lattice-point quantizer:
// Finds q in Z^4 with (q[0] + q[1] + q[2] + q[3]) % 2 == 0 minimizing ||x - q||_2.
KV_D4_HD void kv_d4_nearest(const float x[4], int32_t out[4]) {
    float sx[4];
    int32_t sum = 0;
    int worst_i = 0;
    float worst_gap = -1.0f;
    for (int i = 0; i < 4; ++i) {
        const float xi = kv_d4_sanitize(x[i]);
        sx[i] = xi;
        const int32_t r = (xi >= 0.0f) ? static_cast<int32_t>(xi + 0.5f)
                                       : static_cast<int32_t>(xi - 0.5f);
        out[i] = r;
        sum += r;
        float gap = xi - static_cast<float>(r);
        if (gap < 0.0f) gap = -gap;
        if (gap > worst_gap) {
            worst_gap = gap;
            worst_i = i;
        }
    }
    if ((sum & 1) != 0) {
        out[worst_i] += (sx[worst_i] >= static_cast<float>(out[worst_i])) ? 1 : -1;
    }
}

// Clamp D4 lattice point into [-8..+7]^4 while strictly preserving even parity (sum & 1 == 0)
// and minimizing exact L2 quantization distortion against target x[4].
KV_D4_HD void kv_d4_clamp_i4(int32_t q[4], const float x[4]) {
    int32_t sum = 0;
    for (int i = 0; i < 4; ++i) {
        if (q[i] < -8) q[i] = -8;
        else if (q[i] > 7) q[i] = 7;
        sum += q[i];
    }
    if ((sum & 1) != 0) {
        int best_i = 0;
        int best_dir = (q[0] < 7) ? 1 : -1;
        float best_delta = 1e30f;
        for (int i = 0; i < 4; ++i) {
            const float xi = kv_d4_sanitize(x[i]);
            const float err = xi - static_cast<float>(q[i]);
            if (q[i] < 7) {
                // Exact overflow-free L2 delta: (err - 1)^2 - err^2 = 1 - 2 * err
                const float d = 1.0f - 2.0f * err;
                if (d < best_delta) {
                    best_delta = d;
                    best_i = i;
                    best_dir = 1;
                }
            }
            if (q[i] > -8) {
                // Exact overflow-free L2 delta: (err + 1)^2 - err^2 = 1 + 2 * err
                const float d = 1.0f + 2.0f * err;
                if (d < best_delta) {
                    best_delta = d;
                    best_i = i;
                    best_dir = -1;
                }
            }
        }
        q[best_i] += best_dir;
    }
}

// Dual-shell Conway-Sloane D4 lattice packer into exact 16 bits (4.0 bits/elem):
//   - Bit 15 = 0: Fine inner D4 shell (0.5x step, covers [-4, +3.5]^4)
//   - Bit 15 = 1: Coarse outer D4 shell (1.0x step, covers [-8, +7]^4)
// Parity bit of u3 is recovered algebraically as (u0 ^ u1 ^ u2) & 1.
KV_D4_HD uint16_t kv_d4_pack_coset(const float x[4]) {
    const float xs[4] = {
        kv_d4_sanitize(x[0]), kv_d4_sanitize(x[1]),
        kv_d4_sanitize(x[2]), kv_d4_sanitize(x[3])
    };
    const float xf[4] = { 2.0f * xs[0], 2.0f * xs[1], 2.0f * xs[2], 2.0f * xs[3] };
    int32_t a[4], b[4];
    kv_d4_nearest(xf, a);
    kv_d4_clamp_i4(a, xf);

    kv_d4_nearest(xs, b);
    kv_d4_clamp_i4(b, xs);

    float da = 0.0f;
    float db = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float ea = xs[i] - 0.5f * static_cast<float>(a[i]);
        const float eb = xs[i] - static_cast<float>(b[i]);
        da += ea * ea;
        db += eb * eb;
    }
    const uint32_t coarse = (db < da) ? 1u : 0u;
    const int32_t* q = coarse ? b : a;
    const uint32_t u0 = static_cast<uint32_t>(q[0] + 8) & 0xFu;
    const uint32_t u1 = static_cast<uint32_t>(q[1] + 8) & 0xFu;
    const uint32_t u2 = static_cast<uint32_t>(q[2] + 8) & 0xFu;
    const uint32_t u3 = static_cast<uint32_t>(q[3] + 8) & 0xFu;
    return static_cast<uint16_t>(u0 | (u1 << 4u) | (u2 << 8u) | ((u3 >> 1u) << 12u) | (coarse << 15u));
}

// Unpack raw integer D4 lattice coordinates q_out[0..3] in [-8..+7] (guaranteed even sum).
KV_D4_HD void kv_d4_unpack_i4(uint16_t word, int32_t q_out[4], bool* is_coarse = nullptr) {
    const uint32_t u0 = word & 0xFu;
    const uint32_t u1 = (word >> 4u) & 0xFu;
    const uint32_t u2 = (word >> 8u) & 0xFu;
    const uint32_t u3 = (((word >> 12u) & 0x7u) << 1u) | ((u0 ^ u1 ^ u2) & 1u);
    q_out[0] = static_cast<int32_t>(u0) - 8;
    q_out[1] = static_cast<int32_t>(u1) - 8;
    q_out[2] = static_cast<int32_t>(u2) - 8;
    q_out[3] = static_cast<int32_t>(u3) - 8;
    if (is_coarse != nullptr) {
        *is_coarse = (word & 0x8000u) != 0u;
    }
}

// Unpack a 16-bit dual-shell D4 word into 4 FWHT-domain floats scaled by `scale`.
KV_D4_HD void kv_d4_unpack_coset(uint16_t word, float scale, float out[4]) {
    const uint32_t u0 = word & 0xFu;
    const uint32_t u1 = (word >> 4u) & 0xFu;
    const uint32_t u2 = (word >> 8u) & 0xFu;
    const uint32_t u3 = (((word >> 12u) & 0x7u) << 1u) | ((u0 ^ u1 ^ u2) & 1u);
    const float s = (word & 0x8000u) ? scale : (0.5f * scale);
    out[0] = static_cast<float>(static_cast<int>(u0) - 8) * s;
    out[1] = static_cast<float>(static_cast<int>(u1) - 8) * s;
    out[2] = static_cast<float>(static_cast<int>(u2) - 8) * s;
    out[3] = static_cast<float>(static_cast<int>(u3) - 8) * s;
}

// Dequantize one 16-bit D4 word and apply inverse FWHT-4 back to original KV domain.
KV_D4_HD void kv_d4_dequant_quad(uint16_t word, float scale, float out[4]) {
    float tmp[4];
    kv_d4_unpack_coset(word, scale, tmp);
    kv_d4_fwht4(tmp, out);
}

// Pure FP16x2 FWHT-4 + D4 dequantization of one 16-bit dual-shell word into two __half2s:
//   *out01 = (v[0], v[1]), *out23 = (v[2], v[3]).
// Caller passes pre-scaled group scales:
//   hsc_coarse = __half2half2(__hmul(__float2half(0.5f), sc))   (for bit15 == 1)
//   hsc_fine   = __half2half2(__hmul(__float2half(0.25f), sc))  (for bit15 == 0)
// Since q_i in [-8..7] and (q0+q1+q2+q3) is even, all FWHT-4 butterfly sums lie in [-32..30]
// and are exact integers in FP16.
KV_D4_HD void kv_d4_dequant_quad_h2(
    uint16_t word, __half2 hsc_coarse, __half2 hsc_fine, __half2* out01, __half2* out23) {
    const uint32_t u0 = word & 0xFu;
    const uint32_t u1 = (word >> 4u) & 0xFu;
    const uint32_t u2 = (word >> 8u) & 0xFu;
    const uint32_t u3 = ((word >> 11u) & 0xEu) | ((u0 ^ u1 ^ u2) & 1u);

    // Exact FP16 magic-bias nibble unpack: (0x6400 | u) = 1024 + u -> sub 1032 = u - 8 in [-8..7].
    const uint32_t p02_bits = (0x6400u | u0) | ((0x6400u | u2) << 16u);
    const uint32_t p13_bits = (0x6400u | u1) | ((0x6400u | u3) << 16u);
    const __half2 hsc = (word & 0x8000u) ? hsc_coarse : hsc_fine;

#ifdef __CUDA_ARCH__
    const __half2 h1032 = __float2half2_rn(1032.0f);
    const __half2 q02 = __hsub2(*reinterpret_cast<const __half2*>(&p02_bits), h1032); // (q0, q2)
    const __half2 q13 = __hsub2(*reinterpret_cast<const __half2*>(&p13_bits), h1032); // (q1, q3)
    const __half2 ac  = __hadd2(q02, q13);                                            // (a, c)
    const __half2 bd  = __hsub2(q02, q13);                                            // (b, d)
    const __half2 ab  = __lows2half2(ac, bd);                                         // (a, b)
    const __half2 cd  = __highs2half2(ac, bd);                                        // (c, d)
    *out01 = __hmul2(__hadd2(ab, cd), hsc);                                           // (a+c, b+d) * s_eff
    *out23 = __hmul2(__hsub2(ab, cd), hsc);                                           // (a-c, b-d) * s_eff
#else
    auto bits_to_f = [](uint16_t b) -> float {
        __half_raw hr;
        hr.x = b;
        return __half2float(__half(hr));
    };
    const float q0 = bits_to_f(static_cast<uint16_t>(p02_bits & 0xFFFFu)) - 1032.0f;
    const float q2 = bits_to_f(static_cast<uint16_t>(p02_bits >> 16u)) - 1032.0f;
    const float q1 = bits_to_f(static_cast<uint16_t>(p13_bits & 0xFFFFu)) - 1032.0f;
    const float q3 = bits_to_f(static_cast<uint16_t>(p13_bits >> 16u)) - 1032.0f;
    const float a = q0 + q1;
    const float b = q0 - q1;
    const float c = q2 + q3;
    const float d = q2 - q3;
    const float s = __half2float(__low2half(hsc));
    *out01 = __floats2half2_rn((a + c) * s, (b + d) * s);
    *out23 = __floats2half2_rn((a - c) * s, (b - d) * s);
#endif
}

// Quantize a group of KV_Q4_GROUP (64) floats using FWHT-4 + dual-shell D4 lattice.
// Produces 16 packed uint16_t words (32 bytes) and 1 group scale.
KV_D4_HD void kv_d4_quantize_group64(
    const float in[KV_Q4_GROUP], uint16_t out_words[KV_Q4_GROUP / 4], float* out_scale) {
    float transformed[KV_Q4_GROUP];
    float gmax = 0.0f;
    for (int q = 0; q < KV_Q4_GROUP / 4; ++q) {
        float y[4];
        kv_d4_fwht4(in + q * 4, y);
        for (int i = 0; i < 4; ++i) {
            transformed[q * 4 + i] = y[i];
            const float ay = fabsf(y[i]);
            if (ay > gmax && ay <= 3.402823466e+38f) gmax = ay;
        }
    }
    float sc = (gmax / 7.0f > 1e-7f) ? (gmax / 7.0f) : 1e-7f;
    if (sc > 65504.0f) sc = 65504.0f;
    const float inv_sc = 1.0f / sc;
    for (int q = 0; q < KV_Q4_GROUP / 4; ++q) {
        const float scaled[4] = {
            transformed[q * 4 + 0] * inv_sc,
            transformed[q * 4 + 1] * inv_sc,
            transformed[q * 4 + 2] * inv_sc,
            transformed[q * 4 + 3] * inv_sc
        };
        out_words[q] = kv_d4_pack_coset(scaled);
    }
    *out_scale = sc;
}

// Dequantize a group of KV_Q4_GROUP (64) floats from 16 packed D4 words + 1 group scale.
KV_D4_HD void kv_d4_dequantize_group64(
    const uint16_t words[KV_Q4_GROUP / 4], float scale, float out[KV_Q4_GROUP]) {
    for (int q = 0; q < KV_Q4_GROUP / 4; ++q) {
        kv_d4_dequant_quad(words[q], scale, out + q * 4);
    }
}

} // namespace squid

#undef KV_D4_HD
