#pragma once

// FWHT-4 + Conway-Sloane D4 Dual-Shell Lattice 4-bit KV Quantization (KVFormat::Q4D4).
// Dual-compiled (__host__ __device__) with zero LUTs and identical VRAM footprint to KVFormat::Q4
// (group-64 FP16 scale + 16 bits per 4-tuple = 4.0 bits/elem payload + 2 bytes per 64 elems scale).

#include "config.hpp"
#include <cmath>
#include <cstdint>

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

// Zero-LUT Conway-Sloane D4 nearest-lattice-point quantizer:
// Finds q in Z^4 with (q[0] + q[1] + q[2] + q[3]) % 2 == 0 minimizing ||x - q||_2.
KV_D4_HD void kv_d4_nearest(const float x[4], int32_t out[4]) {
    int32_t sum = 0;
    int worst_i = 0;
    float worst_gap = -1.0f;
    for (int i = 0; i < 4; ++i) {
        const float xi = x[i];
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
        out[worst_i] += (x[worst_i] >= static_cast<float>(out[worst_i])) ? 1 : -1;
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
        int best_dir = -1;
        float best_delta = 1e30f;
        for (int i = 0; i < 4; ++i) {
            if (q[i] < 7) {
                const float e0 = x[i] - static_cast<float>(q[i]);
                const float e1 = x[i] - static_cast<float>(q[i] + 1);
                const float d = e1 * e1 - e0 * e0;
                if (d < best_delta) {
                    best_delta = d;
                    best_i = i;
                    best_dir = 1;
                }
            }
            if (q[i] > -8) {
                const float e0 = x[i] - static_cast<float>(q[i]);
                const float e1 = x[i] - static_cast<float>(q[i] - 1);
                const float d = e1 * e1 - e0 * e0;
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
    const float xf[4] = { 2.0f * x[0], 2.0f * x[1], 2.0f * x[2], 2.0f * x[3] };
    int32_t a[4], b[4];
    kv_d4_nearest(xf, a);
    kv_d4_clamp_i4(a, xf);

    kv_d4_nearest(x, b);
    kv_d4_clamp_i4(b, x);

    float da = 0.0f;
    float db = 0.0f;
    for (int i = 0; i < 4; ++i) {
        const float ea = x[i] - 0.5f * static_cast<float>(a[i]);
        const float eb = x[i] - static_cast<float>(b[i]);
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
            if (ay > gmax) gmax = ay;
        }
    }
    const float sc = (gmax / 7.0f > 1e-7f) ? (gmax / 7.0f) : 1e-7f;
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
