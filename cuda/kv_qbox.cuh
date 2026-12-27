#pragma once

// Per-page (KV_PAGE_SIZE=256) Dual-Channel Box-Bound (QBox) sparse global attention primitives.
// Dual-compiled (__host__ __device__) for CUDA kernels and pure C++20 unit tests (-fno-exceptions -fno-rtti).
//
// Guarantees IEEE-754 float32 outward-rounded upper bounds:
//   float(k_min[d]) * float(scale) <= k_t[d] <= float(k_max[d]) * float(scale)
// and Higham Cauchy-Schwarz dot-product soundness:
//   <q, k_t> <= UB(q, box) for every token k_t in the page.

#include "config.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define QBOX_HD __host__ __device__ __forceinline__
#else
#define QBOX_HD inline
#endif

namespace squid {

constexpr uint16_t QBOX_FP16_MIN_POS_BITS = 0x0001u; // 2^-24 ~= 5.9604645e-8
constexpr uint16_t QBOX_FP16_MAX_BITS     = 0x7BFFu; // 65504.0
constexpr float    QBOX_MAX_AMAX          = 127.0f * 65504.0f; // 8319008.0f

// Higham Cauchy-Schwarz float32 dot-product rounding factor: (D + 4) * 2^-22
constexpr float QBOX_CAUCHY_C_D = static_cast<float>(HEAD_DIM + 4) * (1.0f / 4194304.0f);

// Default pinned pages always retained by the Dual-Channel selector:
// page 0 (attention sink) and the trailing bulk pages adjacent to the 1024-token local tail.
constexpr int QBOX_SINK_PAGES  = 1;
constexpr int QBOX_LOCAL_PAGES = 2;

// Per-page (256-token), per-KV-head int8 [k_min, k_max] + fp16 outward-rounded ceiling scale.
// 16-byte aligned (272 bytes) for vectorized GPU loads.
struct alignas(16) KVPageBox {
    int8_t   k_min[HEAD_DIM]; // 128 B
    int8_t   k_max[HEAD_DIM]; // 128 B
    uint16_t scale_bits;      // 2 B (IEEE-754 binary16 outward-rounded ceiling scale)
    uint16_t count;           // 2 B (number of valid tokens summarized, 0..KV_PAGE_SIZE)
    uint32_t pad[3];          // 12 B -> total 272 B
};

static_assert(sizeof(KVPageBox) == 272, "KVPageBox must be 272 bytes (16-byte aligned)");
static_assert(alignof(KVPageBox) == 16, "KVPageBox must be 16-byte aligned");

QBOX_HD uint32_t qbox_sel_capacity(uint32_t qbox_topk) {
    if (qbox_topk == 0u) return 0u;
    const uint32_t cap = qbox_topk + static_cast<uint32_t>(QBOX_SINK_PAGES + QBOX_LOCAL_PAGES);
    return (cap > static_cast<uint32_t>(MAX_KV_PAGES)) ? static_cast<uint32_t>(MAX_KV_PAGES) : cap;
}

QBOX_HD uint32_t qbox_float_to_u32(float f) {
#if defined(__CUDA_ARCH__)
    return __float_as_uint(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

QBOX_HD float qbox_u32_to_float(uint32_t u) {
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

// Bit-exact IEEE-754 binary16 -> float32 conversion (identical on host and device).
QBOX_HD float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;
    if (exp == 0u) {
        if (mant == 0u) return qbox_u32_to_float(sign);
        // Subnormal: mant * 2^-24 (exact in float32)
        const float mag = static_cast<float>(mant) * (1.0f / 16777216.0f);
        return sign ? -mag : mag;
    }
    if (exp == 31u) {
        return qbox_u32_to_float(sign | 0x7F800000u | (mant << 13));
    }
    return qbox_u32_to_float(sign | ((exp + 112u) << 23) | (mant << 13));
}

// Bit-exact IEEE-754 float32 -> binary16 round-to-nearest-even conversion.
QBOX_HD uint16_t f32_to_fp16_bits_rn(float x) {
    const uint32_t u    = qbox_float_to_u32(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp  = (u >> 23) & 0xFFu;
    const uint32_t mant = u & 0x7FFFFFu;

    if (exp == 0xFFu) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (e >= -14) {
        const uint32_t h_exp  = static_cast<uint32_t>(e + 15) << 10;
        uint32_t       h_mant = mant >> 13;
        const uint32_t rem    = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
            h_mant += 1u;
        }
        return static_cast<uint16_t>(sign | (h_exp + h_mant));
    }
    if (e >= -25) {
        const uint32_t full_mant = 0x00800000u | mant;
        const uint32_t shift     = static_cast<uint32_t>(-14 - e) + 13u; // 14..24
        uint32_t       h_mant    = full_mant >> shift;
        const uint32_t half_bit  = 1u << (shift - 1u);
        const uint32_t rem       = full_mant & ((1u << shift) - 1u);
        if (rem > half_bit || (rem == half_bit && (h_mant & 1u))) {
            h_mant += 1u;
        }
        return static_cast<uint16_t>(sign | h_mant);
    }
    return static_cast<uint16_t>(sign);
}

// Outward-rounded fp16 ceiling scale: guarantees 127.0f * fp16_bits_to_f32(scale) >= amax
// at the IEEE-754 float32 bit level for all finite 0 <= amax <= 127 * 65504.
QBOX_HD uint16_t fp16_scale_ceil(float amax) {
    if (amax != amax) return QBOX_FP16_MAX_BITS; // NaN guard
    if (!(amax > 0.0f)) return QBOX_FP16_MIN_POS_BITS;
    if (amax >= QBOX_MAX_AMAX) return QBOX_FP16_MAX_BITS;

    const float raw_f = static_cast<float>(static_cast<double>(amax) / 127.0);
    uint16_t bits = f32_to_fp16_bits_rn(raw_f);
    if (bits < QBOX_FP16_MIN_POS_BITS) bits = QBOX_FP16_MIN_POS_BITS;
    if (bits > QBOX_FP16_MAX_BITS) bits = QBOX_FP16_MAX_BITS;
    // Positive fp16 values are strictly monotonic as uint16_t (0x0001..0x7BFF), so bits+1 is exact nextafter(+inf).
    // Product fp16 * 127 has 11 + 7 = 18 <= 24 significand bits, so it is exact in IEEE-754 float32.
    while (bits < QBOX_FP16_MAX_BITS && (fp16_bits_to_f32(bits) * 127.0f < amax)) {
        bits = static_cast<uint16_t>(bits + 1u);
    }
    return bits;
}

// Outward-rounded int8 lower bound: guarantees float(q) * scale_f32 <= xmin.
QBOX_HD int8_t qbox_pack_lo(float xmin, float scale_f32) {
    const double s64 = static_cast<double>(scale_f32);
    int q = static_cast<int>(floor(static_cast<double>(xmin) / s64));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    if (static_cast<float>(q) * scale_f32 > xmin && q > -127) --q;
    return static_cast<int8_t>(q);
}

// Outward-rounded int8 upper bound: guarantees float(q) * scale_f32 >= xmax.
QBOX_HD int8_t qbox_pack_hi(float xmax, float scale_f32) {
    const double s64 = static_cast<double>(scale_f32);
    int q = static_cast<int>(ceil(static_cast<double>(xmax) / s64));
    if (q < -127) q = -127;
    if (q > 127) q = 127;
    if (static_cast<float>(q) * scale_f32 < xmax && q < 127) ++q;
    return static_cast<int8_t>(q);
}

// Pack coordinate-wise float32 [xmin, xmax] into an outward-rounded KVPageBox.
QBOX_HD void qbox_pack_box(
    const float xmin[HEAD_DIM],
    const float xmax[HEAD_DIM],
    KVPageBox* out,
    uint16_t count = static_cast<uint16_t>(KV_PAGE_SIZE)) {
    float amax = 0.0f;
    for (int d = 0; d < HEAD_DIM; ++d) {
        const float a0 = fabsf(xmin[d]);
        const float a1 = fabsf(xmax[d]);
        const float m  = (a0 > a1) ? a0 : a1;
        if (m > amax) amax = m;
    }
    const uint16_t s_bits = fp16_scale_ceil(amax);
    const float s_f32 = fp16_bits_to_f32(s_bits);
    for (int d = 0; d < HEAD_DIM; ++d) {
        out->k_min[d] = qbox_pack_lo(xmin[d], s_f32);
        out->k_max[d] = qbox_pack_hi(xmax[d], s_f32);
    }
    out->scale_bits = s_bits;
    out->count = count;
    out->pad[0] = 0u;
    out->pad[1] = 0u;
    out->pad[2] = 0u;
}

// Pack `num_keys` (1..KV_PAGE_SIZE) contiguous float32 key vectors [num_keys, HEAD_DIM] into KVPageBox.
QBOX_HD void qbox_pack_keys_page(const float* keys, int num_keys, KVPageBox* out) {
    if (num_keys <= 0) {
        for (int d = 0; d < HEAD_DIM; ++d) {
            out->k_min[d] = 0;
            out->k_max[d] = 0;
        }
        out->scale_bits = QBOX_FP16_MIN_POS_BITS;
        out->count = 0;
        out->pad[0] = out->pad[1] = out->pad[2] = 0u;
        return;
    }
    float xmin[HEAD_DIM];
    float xmax[HEAD_DIM];
    for (int d = 0; d < HEAD_DIM; ++d) {
        const float v = keys[d];
        xmin[d] = v;
        xmax[d] = v;
    }
    for (int t = 1; t < num_keys; ++t) {
        const float* kt = keys + static_cast<size_t>(t) * HEAD_DIM;
        for (int d = 0; d < HEAD_DIM; ++d) {
            const float v = kt[d];
            if (v < xmin[d]) xmin[d] = v;
            if (v > xmax[d]) xmax[d] = v;
        }
    }
    qbox_pack_box(xmin, xmax, out, static_cast<uint16_t>(num_keys));
}

// Single-query Dual-Channel scores for one KVPageBox:
//   ub_out  = s * sum_d (q^+ * k_hi + q^- * k_lo) + c_D * ||q||_2 * (s * ||max(|k_lo|, |k_hi|)||_2)
//   mid_out = (0.5 * s) * sum_d q_d * (k_lo[d] + k_hi[d])
QBOX_HD void qbox_score_single_query(
    const float q[HEAD_DIM],
    const KVPageBox& box,
    float* ub_out,
    float* mid_out) {
    const float s = fp16_bits_to_f32(box.scale_bits);
    float ub_acc = 0.0f;
    float mid_acc = 0.0f;
    float q_amax = 0.0f;
    float k_sq = 0.0f;

    for (int d = 0; d < HEAD_DIM; ++d) {
        const float qd = q[d];
        const float aq = fabsf(qd);
        if (aq > q_amax) q_amax = aq;
        const float lo = static_cast<float>(box.k_min[d]);
        const float hi = static_cast<float>(box.k_max[d]);
        ub_acc += (qd >= 0.0f) ? (qd * hi) : (qd * lo);
        mid_acc += qd * (lo + hi);
        const float alo = fabsf(lo);
        const float ahi = fabsf(hi);
        const float ak = (alo > ahi) ? alo : ahi;
        k_sq += ak * ak;
    }

    // Overflow/underflow-safe L2 norm of q
    float q_l2 = 0.0f;
    if (q_amax > 0.0f) {
        const float inv_q = 1.0f / q_amax;
        float q_scaled_sq = 0.0f;
        for (int d = 0; d < HEAD_DIM; ++d) {
            const float r = q[d] * inv_q;
            q_scaled_sq += r * r;
        }
        q_l2 = q_amax * sqrtf(q_scaled_sq);
    }
    const float k_l2 = sqrtf(k_sq);
    const float margin = QBOX_CAUCHY_C_D * q_l2 * (s * k_l2);

    *ub_out  = ub_acc * s + margin;
    *mid_out = mid_acc * (0.5f * s);
}

namespace detail {

QBOX_HD void qbox_bitset_set(uint32_t* bits, int idx) {
    bits[idx >> 5] |= (1u << (idx & 31));
}

QBOX_HD bool qbox_bitset_get(const uint32_t* bits, int idx) {
    return ((bits[idx >> 5] >> (idx & 31)) & 1u) != 0u;
}

// Mark top-`k` pages in [lo, hi) by `scores` into `out_bits` using a stack min-heap (zero heap allocs).
QBOX_HD void qbox_mark_topk_channel(
    const float* scores,
    int lo,
    int hi,
    int k,
    uint32_t* out_bits) {
    if (k <= 0 || lo >= hi) return;
    const int n_avail = hi - lo;
    if (k >= n_avail) {
        for (int p = lo; p < hi; ++p) qbox_bitset_set(out_bits, p);
        return;
    }

    constexpr int kHeapCap = 256;
    float   h_val[kHeapCap];
    int32_t h_idx[kHeapCap];

    // If k <= 256 (common case: topk <= 512), a single O(N log K) pass suffices.
    if (k <= kHeapCap) {
        int h_sz = 0;
        for (int p = lo; p < hi; ++p) {
            const float v = scores[p];
            if (h_sz < k) {
                int i = h_sz++;
                while (i > 0) {
                    const int par = (i - 1) >> 1;
                    if (h_val[par] <= v) break;
                    h_val[i] = h_val[par];
                    h_idx[i] = h_idx[par];
                    i = par;
                }
                h_val[i] = v;
                h_idx[i] = p;
            } else if (v > h_val[0]) {
                int i = 0;
                for (;;) {
                    const int l = (i << 1) + 1;
                    if (l >= h_sz) break;
                    const int r = l + 1;
                    const int sm = (r < h_sz && h_val[r] < h_val[l]) ? r : l;
                    if (v <= h_val[sm]) break;
                    h_val[i] = h_val[sm];
                    h_idx[i] = h_idx[sm];
                    i = sm;
                }
                h_val[i] = v;
                h_idx[i] = p;
            }
        }
        for (int i = 0; i < h_sz; ++i) qbox_bitset_set(out_bits, h_idx[i]);
        return;
    }

    // For k > 256, run batched top-256 passes excluding pages already picked by this channel.
    constexpr int kBitWords = (MAX_KV_PAGES + 31) / 32;
    uint32_t chan_bits[kBitWords];
    for (int w = 0; w < kBitWords; ++w) chan_bits[w] = 0u;

    int rem = k;
    while (rem > 0) {
        const int batch = (rem < kHeapCap) ? rem : kHeapCap;
        int h_sz = 0;
        for (int p = lo; p < hi; ++p) {
            if (qbox_bitset_get(chan_bits, p)) continue;
            const float v = scores[p];
            if (h_sz < batch) {
                int i = h_sz++;
                while (i > 0) {
                    const int par = (i - 1) >> 1;
                    if (h_val[par] <= v) break;
                    h_val[i] = h_val[par];
                    h_idx[i] = h_idx[par];
                    i = par;
                }
                h_val[i] = v;
                h_idx[i] = p;
            } else if (v > h_val[0]) {
                int i = 0;
                for (;;) {
                    const int l = (i << 1) + 1;
                    if (l >= h_sz) break;
                    const int r = l + 1;
                    const int sm = (r < h_sz && h_val[r] < h_val[l]) ? r : l;
                    if (v <= h_val[sm]) break;
                    h_val[i] = h_val[sm];
                    h_idx[i] = h_idx[sm];
                    i = sm;
                }
                h_val[i] = v;
                h_idx[i] = p;
            }
        }
        if (h_sz == 0) break;
        for (int i = 0; i < h_sz; ++i) {
            qbox_bitset_set(chan_bits, h_idx[i]);
            qbox_bitset_set(out_bits, h_idx[i]);
        }
        rem -= h_sz;
    }
}

} // namespace detail

// Dual-Channel page selector:
//   pinned_sink [0 .. sink_pages)
//   U top-ceil(K/2) by UB score (Channel A)
//   U top-floor(K/2) by Midpoint score (Channel B)
//   U pinned_local [num_pages - local_pages .. num_pages)
// Writes sorted, deduplicated logical page indices into `out_pages[0 .. ret-1]`.
QBOX_HD int qbox_select_pages_dual_channel(
    const float* ub_scores,
    const float* mid_scores,
    int num_pages,
    int topk,
    int sink_pages,
    int local_pages,
    int32_t* out_pages,
    int max_out) {
    if (num_pages <= 0 || max_out <= 0) return 0;
    if (num_pages > MAX_KV_PAGES) num_pages = MAX_KV_PAGES;
    if (sink_pages < 0) sink_pages = 0;
    if (sink_pages > num_pages) sink_pages = num_pages;
    if (local_pages < 0) local_pages = 0;
    if (local_pages > num_pages) local_pages = num_pages;
    if (topk < 0) topk = 0;

    const int interior_lo = sink_pages;
    const int interior_hi = (num_pages > local_pages) ? (num_pages - local_pages) : 0;
    if (interior_lo >= interior_hi || topk >= (interior_hi - interior_lo)) {
        const int n = (num_pages < max_out) ? num_pages : max_out;
        for (int p = 0; p < n; ++p) out_pages[p] = p;
        return n;
    }

    constexpr int kBitWords = (MAX_KV_PAGES + 31) / 32;
    uint32_t sel_bits[kBitWords];
    for (int w = 0; w < kBitWords; ++w) sel_bits[w] = 0u;

    for (int p = 0; p < sink_pages; ++p) detail::qbox_bitset_set(sel_bits, p);
    for (int p = interior_hi; p < num_pages; ++p) detail::qbox_bitset_set(sel_bits, p);

    const int k_ub  = (topk + 1) / 2;
    const int k_mid = topk - k_ub;
    detail::qbox_mark_topk_channel(ub_scores, interior_lo, interior_hi, k_ub, sel_bits);
    detail::qbox_mark_topk_channel(mid_scores, interior_lo, interior_hi, k_mid, sel_bits);

    int out_cnt = 0;
    for (int p = 0; p < num_pages && out_cnt < max_out; ++p) {
        if (detail::qbox_bitset_get(sel_bits, p)) {
            out_pages[out_cnt++] = p;
        }
    }
    return out_cnt;
}

} // namespace squid
