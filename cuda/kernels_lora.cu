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

// Grid (M, njobs), 256 threads: t[j][m][r] = A_a[r, :] . x_j[m, :]
template <bool XH>
__global__ void __launch_bounds__(256) lora_shrink_kernel(LoraRowMap rm, LoraJobsDev jd, int M) {
    const int m = blockIdx.x;
    const LoraJobDev& job = jd.j[blockIdx.y];
    const int a = lora_row_adapter(rm, m);
    if (a < 0) return;
    __shared__ __align__(16) float xs[LORA_MAX_K];
    const int K = job.K;
    if constexpr (XH) {
        const __half* xr = static_cast<const __half*>(job.x) + (size_t)m * job.x_stride;
        for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = __half2float(xr[k]);
    } else {
        const float* xr = static_cast<const float*>(job.x) + (size_t)m * job.x_stride;
        for (int k = threadIdx.x; k < K; k += blockDim.x) xs[k] = xr[k];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nrows = job.nseg * rm.R;
    const __nv_bfloat16* A = job.A + (size_t)a * nrows * K;
    float* t = rm.tmp + ((size_t)blockIdx.y * M + m) * (LORA_MAX_SEGS * rm.R);
    for (int r = warp; r < nrows; r += 8) {
        const __nv_bfloat16* ar = A + (size_t)r * K;
        float acc = 0.0f;
        for (int k = lane * 8; k < K; k += 256) {
            const uint4 w8 = *reinterpret_cast<const uint4*>(ar + k);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&w8);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 wf = __bfloat1622float2(wb[i]);
                acc = fmaf(wf.x, xs[k + 2 * i], acc);
                acc = fmaf(wf.y, xs[k + 2 * i + 1], acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) t[r] = acc;
    }
}

// Grid (ceil(maxN / 256), M, njobs), 256 threads: y_j[m, n] (+)= scale_a * B_a[n, :] . t[j][m][seg(n)]
template <bool YH>
__global__ void __launch_bounds__(256) lora_expand_kernel(LoraRowMap rm, LoraJobsDev jd, int M) {
    const int m = blockIdx.y;
    const LoraJobDev& job = jd.j[blockIdx.z];
    const int n = blockIdx.x * 256 + threadIdx.x;
    if (n >= job.N) return;
    const int a = lora_row_adapter(rm, m);
    if (a < 0 && !job.store) return;
    float d = 0.0f;
    if (a >= 0) {
        int seg = 0;
        while (seg + 1 < job.nseg && n >= job.seg_end[seg]) ++seg;
        const int R = rm.R;
        const __nv_bfloat16* br = job.B + ((size_t)a * job.N + n) * R;
        const float* t = rm.tmp + ((size_t)blockIdx.z * M + m) * (LORA_MAX_SEGS * R) + seg * R;
        for (int r = 0; r < R; ++r) d = fmaf(__bfloat162float(br[r]), t[r], d);
        d *= rm.scale[a];
    }
    const size_t idx = (size_t)m * job.y_stride + n;
    if constexpr (YH) {
        __half* y = static_cast<__half*>(job.y);
        y[idx] = __float2half(job.store ? d : (__half2float(y[idx]) + d));
    } else {
        float* y = static_cast<float*>(job.y);
        y[idx] = job.store ? d : (y[idx] + d);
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
    if (x_half) lora_shrink_kernel<true><<<dim3(M, njobs), 256, 0, stream>>>(rm, jd, M);
    else        lora_shrink_kernel<false><<<dim3(M, njobs), 256, 0, stream>>>(rm, jd, M);
    const dim3 eg((max_n + 255) / 256, M, njobs);
    if (y_half) lora_expand_kernel<true><<<eg, 256, 0, stream>>>(rm, jd, M);
    else        lora_expand_kernel<false><<<eg, 256, 0, stream>>>(rm, jd, M);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace squid
