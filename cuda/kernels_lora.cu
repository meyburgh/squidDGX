// Runtime LoRA: a BF16 low-rank delta applied next to the (NVFP4/FP8/BF16) base projections.
// Every row picks its adapter through its batch slot, so base and adapter requests share batches.
#include "kernels.hpp"
#include "kernels_common.cuh"

namespace squid {

#define SQUID_CHECK_LORA(cond)                                                     \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "LoRA check failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                          \
        }                                                                          \
    } while (0)

namespace {

struct LoraJobDev {
    int K;
    int N;
    int nseg;
    int seg_end[LORA_MAX_SEGS];
    const __nv_bfloat16* A;
    const __nv_bfloat16* B;
    const void* x;
    int x_stride;
    void* y;
    int y_stride;
    int store;
};

struct LoraJobsDev {
    LoraJobDev j[LORA_MAX_JOBS];
};

__device__ __forceinline__ int lora_row_adapter(const LoraRowMap& rm, int m) {
    const int slot = rm.row_slot ? rm.row_slot[m] : (rm.tok_meta ? rm.tok_meta[m].slot_id : rm.fixed_slot);
    return rm.slot_adapter[slot];
}

// Shrink: t[j][m][r] = A_a(m)[r, :] . x_j[m, :]
// Grid (ceil(nrows / RB), ceil(M / TM), njobs), 256 threads. A block stages TM rows of x (KC columns at a
// time) in shared memory; each warp computes RB / 8 rows of A against all of them. Per chunk a lane issues
// its KC / 256 A loads for an adapter at once and applies them to every tile row using that adapter, so an
// A row is read once per tile and adapter rather than once per input row.
template <bool XH, int TM, int KC, int RB>
__global__ void __launch_bounds__(256) lora_shrink_kernel(LoraRowMap rm, LoraJobsDev jd, int M) {
    pdl_wait();      // inputs come from the previous kernel; launched with PDL so its tail overlaps our launch
    pdl_trigger();
    const LoraJobDev& job = jd.j[blockIdx.z];
    const int nrows = job.nseg * rm.R;
    const int r0 = blockIdx.x * RB;
    if (r0 >= nrows) return;
    const int m0 = blockIdx.y * TM;
    const int mt = min(TM, M - m0);
    __shared__ int s_a[TM];
    __shared__ int s_first[TM];   // first tile row with the same adapter (-1: base row)
    __shared__ __align__(16) float xs[TM][KC];
    if (threadIdx.x < TM) s_a[threadIdx.x] = (threadIdx.x < mt) ? lora_row_adapter(rm, m0 + threadIdx.x) : -1;
    __syncthreads();
    if (threadIdx.x < TM) {
        const int a = s_a[threadIdx.x];
        int f = -1;
        if (a >= 0) {
            f = threadIdx.x;
            for (int v = 0; v < (int)threadIdx.x; ++v)
                if (s_a[v] == a) { f = v; break; }
        }
        s_first[threadIdx.x] = f;
    }
    bool any = false;
    #pragma unroll
    for (int m = 0; m < TM; ++m) any |= (s_a[m] >= 0);
    if (!any) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    constexpr int RPW = RB / 8;
    constexpr int KQ = KC / 256;
    float acc[RPW][TM];
    #pragma unroll
    for (int i = 0; i < RPW; ++i)
        #pragma unroll
        for (int m = 0; m < TM; ++m) acc[i][m] = 0.0f;

    const int K = job.K;
    for (int kc = 0; kc < K; kc += KC) {
        const int kn = min(KC, K - kc);
        __syncthreads();
        for (int idx = threadIdx.x; idx < mt * kn; idx += 256) {
            const int m = idx / kn;
            const int k = idx - m * kn;
            float v = 0.0f;
            if (s_a[m] >= 0) {
                const size_t off = (size_t)(m0 + m) * job.x_stride + kc + k;
                v = XH ? __half2float(static_cast<const __half*>(job.x)[off]) : static_cast<const float*>(job.x)[off];
            }
            xs[m][k] = v;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < RPW; ++i) {
            const int r = r0 + warp * RPW + i;
            if (r >= nrows) continue;
            for (int u = 0; u < mt; ++u) {
                if (s_first[u] != u) continue;   // base row, or adapter already handled
                const int a = s_a[u];
                const __nv_bfloat16* ar = job.A + ((size_t)a * nrows + r) * K + kc;
                uint4 w8[KQ];
                #pragma unroll
                for (int q = 0; q < KQ; ++q) {
                    const int k = lane * 8 + q * 256;
                    w8[q] = (k < kn) ? *reinterpret_cast<const uint4*>(ar + k) : make_uint4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int q = 0; q < KQ; ++q) {
                    const int k = lane * 8 + q * 256;
                    if (k >= kn) continue;
                    float w[8];
                    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8[q]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 f = __bfloat1622float2(wb[j]);
                        w[2 * j] = f.x;
                        w[2 * j + 1] = f.y;
                    }
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        if (s_first[m] != u) continue;
                        const float4 x0 = *reinterpret_cast<const float4*>(&xs[m][k]);
                        const float4 x1 = *reinterpret_cast<const float4*>(&xs[m][k + 4]);
                        float d = acc[i][m];
                        d = fmaf(w[0], x0.x, d); d = fmaf(w[1], x0.y, d); d = fmaf(w[2], x0.z, d); d = fmaf(w[3], x0.w, d);
                        d = fmaf(w[4], x1.x, d); d = fmaf(w[5], x1.y, d); d = fmaf(w[6], x1.z, d); d = fmaf(w[7], x1.w, d);
                        acc[i][m] = d;
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int r = r0 + warp * RPW + i;
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float v = warp_sum(acc[i][m]);
            if (lane == 0 && r < nrows && s_a[m] >= 0)
                rm.tmp[((size_t)blockIdx.z * M + m0 + m) * (LORA_MAX_SEGS * rm.R) + r] = v;
        }
    }
}

// Shrink for decode / verify (M <= 8): grid (ceil(nrows / 8), njobs), one A row per warp, no staging. Loads
// are issued straight from global memory (x rows sit in L1/L2) with several iterations in flight, since at
// this size the kernel is bound by latency, not bandwidth.
template <bool XH>
__global__ void __launch_bounds__(256) lora_shrink_small_kernel(LoraRowMap rm, LoraJobsDev jd, int M) {
    pdl_wait();
    pdl_trigger();
    const LoraJobDev& job = jd.j[blockIdx.y];
    const int nrows = job.nseg * rm.R;
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (r >= nrows) return;
    const int lane = threadIdx.x & 31;
    const int K = job.K;
    for (int m = 0; m < M; ++m) {
        const int a = lora_row_adapter(rm, m);
        if (a < 0) continue;
        const __nv_bfloat16* ar = job.A + ((size_t)a * nrows + r) * K;
        float acc = 0.0f;
        #pragma unroll 6
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 w8 = *reinterpret_cast<const uint4*>(ar + k);
            float xv[8];
            if constexpr (XH) {
                const uint4 h8 = *reinterpret_cast<const uint4*>(static_cast<const __half*>(job.x) + (size_t)m * job.x_stride + k);
                const __half2* hp = reinterpret_cast<const __half2*>(&h8);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hp[j]);
                    xv[2 * j] = f.x;
                    xv[2 * j + 1] = f.y;
                }
            } else {
                const float* xr = static_cast<const float*>(job.x) + (size_t)m * job.x_stride + k;
                const float4 x0 = *reinterpret_cast<const float4*>(xr);
                const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                xv[0] = x0.x; xv[1] = x0.y; xv[2] = x0.z; xv[3] = x0.w;
                xv[4] = x1.x; xv[5] = x1.y; xv[6] = x1.z; xv[7] = x1.w;
            }
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(wb[j]);
                acc = fmaf(f.x, xv[2 * j], acc);
                acc = fmaf(f.y, xv[2 * j + 1], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) rm.tmp[((size_t)blockIdx.y * M + m) * (LORA_MAX_SEGS * rm.R) + r] = acc;
    }
}

// Expand: y_j[m, n] (+)= scale_a * B_a[n, :] . t[j][m][seg(n)]
// Grid (ceil(maxN / 256), ceil(M / TM), njobs), 256 threads; a thread keeps its B row in registers across the
// TM rows of its tile and reloads it only when the adapter changes.
template <bool YH, int R, int TM>
__global__ void __launch_bounds__(256) lora_expand_kernel(LoraRowMap rm, LoraJobsDev jd, int M) {
    pdl_wait();
    pdl_trigger();
    const LoraJobDev& job = jd.j[blockIdx.z];
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= job.N) return;
    int seg = 0;
    while (seg + 1 < job.nseg && n >= job.seg_end[seg]) ++seg;
    const int m0 = blockIdx.y * TM;
    const int m1 = min(M, m0 + TM);
    float b[R];
    int prev = -1;
    for (int m = m0; m < m1; ++m) {
        const int a = lora_row_adapter(rm, m);
        const size_t idx = (size_t)m * job.y_stride + n;
        if (a < 0) {
            if (job.store) {
                if constexpr (YH) static_cast<__half*>(job.y)[idx] = __float2half(0.0f);
                else static_cast<float*>(job.y)[idx] = 0.0f;
            }
            continue;
        }
        if (a != prev) {
            const uint4* br = reinterpret_cast<const uint4*>(job.B + ((size_t)a * job.N + n) * R);
            #pragma unroll
            for (int q = 0; q < R / 8; ++q) {
                const uint4 w8 = br[q];
                const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(wb[j]);
                    b[q * 8 + 2 * j] = f.x;
                    b[q * 8 + 2 * j + 1] = f.y;
                }
            }
            prev = a;
        }
        const float4* t4 = reinterpret_cast<const float4*>(rm.tmp + ((size_t)blockIdx.z * M + m) * (LORA_MAX_SEGS * R) + seg * R);
        float d = 0.0f;
        #pragma unroll
        for (int q = 0; q < R / 4; ++q) {
            const float4 t = t4[q];
            d = fmaf(b[4 * q], t.x, d); d = fmaf(b[4 * q + 1], t.y, d);
            d = fmaf(b[4 * q + 2], t.z, d); d = fmaf(b[4 * q + 3], t.w, d);
        }
        d *= rm.scale[a];
        if constexpr (YH) {
            __half* y = static_cast<__half*>(job.y);
            y[idx] = __float2half(job.store ? d : (__half2float(y[idx]) + d));
        } else {
            float* y = static_cast<float*>(job.y);
            y[idx] = job.store ? d : (y[idx] + d);
        }
    }
}

template <int R, int TM>
void launch_expand(bool y_half, const LoraRowMap& rm, const LoraJobsDev& jd, int njobs, int max_n, int M,
                   cudaStream_t stream) {
    const dim3 g((max_n + 255) / 256, (M + TM - 1) / TM, njobs);
    if (y_half) launch_pdl(lora_expand_kernel<true, R, TM>, g, 256, stream, rm, jd, M);
    else        launch_pdl(lora_expand_kernel<false, R, TM>, g, 256, stream, rm, jd, M);
}

template <int TM>
void launch_expand_r(bool y_half, const LoraRowMap& rm, const LoraJobsDev& jd, int njobs, int max_n, int M,
                     cudaStream_t stream) {
    switch (rm.R) {
        case 8:  launch_expand<8, TM>(y_half, rm, jd, njobs, max_n, M, stream); break;
        case 16: launch_expand<16, TM>(y_half, rm, jd, njobs, max_n, M, stream); break;
        case 32: launch_expand<32, TM>(y_half, rm, jd, njobs, max_n, M, stream); break;
        case 64: launch_expand<64, TM>(y_half, rm, jd, njobs, max_n, M, stream); break;
        default: SQUID_CHECK_LORA(false && "LoRA rank must be 8, 16, 32 or 64");
    }
}

} // namespace

void launch_lora(const LoraRowMap& rm, const LoraJob* jobs, int njobs, bool x_half, bool y_half,
                 int M, cudaStream_t stream) {
    if (!rm.active || njobs <= 0 || M <= 0) return;
    SQUID_CHECK_LORA(njobs <= LORA_MAX_JOBS);
    LoraJobsDev jd{};
    int max_n = 0;
    for (int i = 0; i < njobs; ++i) {
        const LoraModule& mod = *jobs[i].mod;
        SQUID_CHECK_LORA(mod.K > 0 && mod.K <= LORA_MAX_K && (mod.K % 8) == 0 && mod.nseg >= 1 && mod.nseg <= LORA_MAX_SEGS);
        LoraJobDev& d = jd.j[i];
        d.K = mod.K;
        d.N = mod.N;
        d.nseg = mod.nseg;
        for (int s = 0; s < LORA_MAX_SEGS; ++s) d.seg_end[s] = mod.seg_end[s];
        d.A = mod.A;
        d.B = mod.B;
        d.x = jobs[i].x;
        d.x_stride = jobs[i].x_stride;
        d.y = jobs[i].y;
        d.y_stride = jobs[i].y_stride;
        d.store = jobs[i].store ? 1 : 0;
        if (mod.N > max_n) max_n = mod.N;
    }
    int max_rows = 0;
    for (int i = 0; i < njobs; ++i) max_rows = max(max_rows, jobs[i].mod->nseg * rm.R);
    bool x_vec_ok = true;   // the small kernel loads x 8 elements at a time
    for (int i = 0; i < njobs; ++i)
        x_vec_ok &= (reinterpret_cast<uintptr_t>(jobs[i].x) % 16 == 0) && (jobs[i].x_stride % 8 == 0);
    if (M <= 8 && !x_vec_ok) {
        const dim3 g((max_rows + 7) / 8, 1, njobs);
        if (x_half) launch_pdl(lora_shrink_kernel<true, 8, 1024, 8>, g, 256, stream, rm, jd, M);
        else        launch_pdl(lora_shrink_kernel<false, 8, 1024, 8>, g, 256, stream, rm, jd, M);
        launch_expand_r<8>(y_half, rm, jd, njobs, max_n, M, stream);
    } else if (M <= 8) {   // decode / verify
        const dim3 g((max_rows + 7) / 8, njobs);
        if (x_half) launch_pdl(lora_shrink_small_kernel<true>, g, 256, stream, rm, jd, M);
        else        launch_pdl(lora_shrink_small_kernel<false>, g, 256, stream, rm, jd, M);
        launch_expand_r<8>(y_half, rm, jd, njobs, max_n, M, stream);
    } else {        // prefill: tile rows so each A / B row is reused across 32 inputs
        const dim3 g((max_rows + 15) / 16, (M + 31) / 32, njobs);
        if (x_half) launch_pdl(lora_shrink_kernel<true, 32, 256, 16>, g, 256, stream, rm, jd, M);
        else        launch_pdl(lora_shrink_kernel<false, 32, 256, 16>, g, 256, stream, rm, jd, M);
        launch_expand_r<32>(y_half, rm, jd, njobs, max_n, M, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace squid
