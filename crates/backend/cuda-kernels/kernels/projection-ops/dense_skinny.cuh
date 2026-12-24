// Dense BF16 projections with at most `SKINNY_MAX_OUTPUTS` outputs over F32 or BF16 rows, such as
// hyper-connection stream mixing and shared-expert gates. The work is a few FLOPs per input
// element, so the kernel reads each input row once as float4 vectors from CUDA cores while the
// small weight matrix stays cached. `SKINNY_SPLITS` warps share one row's reduction so even a
// narrow batch fills the device, and their partial sums combine in a fixed order: every output
// depends only on its own row, whatever the batch width.
#pragma once

namespace {

constexpr int SKINNY_MAX_OUTPUTS = 8;
constexpr int SKINNY_SPLITS = 8;
constexpr int SKINNY_ROWS = 1;
constexpr int SKINNY_THREADS = SKINNY_SPLITS * SKINNY_ROWS * 32;
constexpr int SKINNY_VECTOR = 4;

// `out[rows, outputs] = x[rows, cols] * w[outputs, cols]^T` with exactly widened inputs and F32
// accumulation. Requires `outputs <= SKINNY_MAX_OUTPUTS`, `cols % 4 == 0`, a four-element
// aligned `x` and an 8-byte aligned `w`. Grid: `ceil(rows / SKINNY_ROWS)` blocks of `SKINNY_THREADS`.
// Two resident blocks per SM bound the registers the unrolled reads may hold, which keeps every
// toolkit from spilling while wide prompt batches still overlap blocks.
template <typename T>
__device__ __forceinline__ void project_skinny(
    T* __restrict__ out,
    const T* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    int rows,
    int outputs,
    int cols
) {
    __shared__ float partial[SKINNY_ROWS][SKINNY_SPLITS][SKINNY_MAX_OUTPUTS];
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int local_row = warp / SKINNY_SPLITS;
    const int split = warp % SKINNY_SPLITS;
    const int row = static_cast<int>(blockIdx.x) * SKINNY_ROWS + local_row;
    float acc[SKINNY_MAX_OUTPUTS];
#pragma unroll
    for (int n = 0; n < SKINNY_MAX_OUTPUTS; ++n) {
        acc[n] = 0.0f;
    }
    if (row < rows) {
        const int vectors = cols / SKINNY_VECTOR;
        const T* xr = x + static_cast<int64_t>(row) * cols;
        // Unrolled so one warp keeps several independent reads in flight: the reduction is short
        // enough that memory latency, not bandwidth, bounds it.
#pragma unroll 4
        for (int v = split * 32 + lane; v < vectors; v += SKINNY_SPLITS * 32) {
            const float4 xv = load_quad(xr, v);
#pragma unroll
            for (int n = 0; n < SKINNY_MAX_OUTPUTS; ++n) {
                if (n < outputs) {
                    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(
                        w + static_cast<int64_t>(n) * cols + static_cast<int64_t>(v) * SKINNY_VECTOR));
                    const float2 lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.x));
                    const float2 hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed.y));
                    acc[n] = fmaf(xv.x, lo.x, acc[n]);
                    acc[n] = fmaf(xv.y, lo.y, acc[n]);
                    acc[n] = fmaf(xv.z, hi.x, acc[n]);
                    acc[n] = fmaf(xv.w, hi.y, acc[n]);
                }
            }
        }
    }
#pragma unroll
    for (int n = 0; n < SKINNY_MAX_OUTPUTS; ++n) {
        if (n < outputs) {
            const float sum = warp_sum(acc[n]);
            if (lane == 0) {
                partial[local_row][split][n] = sum;
            }
        }
    }
    __syncthreads();
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < SKINNY_ROWS * SKINNY_MAX_OUTPUTS) {
        const int r = tid / SKINNY_MAX_OUTPUTS;
        const int n = tid % SKINNY_MAX_OUTPUTS;
        const int target = static_cast<int>(blockIdx.x) * SKINNY_ROWS + r;
        if (target < rows && n < outputs) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < SKINNY_SPLITS; ++s) {
                sum += partial[r][s][n];
            }
            store_act(out + static_cast<int64_t>(target) * outputs + n, sum);
        }
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(SKINNY_THREADS, 2) proj_dense_bf16_skinny(
    float* __restrict__ out, const float* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    int rows, int outputs, int cols) {
    project_skinny(out, x, w, rows, outputs, cols);
}

extern "C" __global__ void __launch_bounds__(SKINNY_THREADS, 2) proj_dense_bf16_skinny_io(
    uint16_t* __restrict__ out, const uint16_t* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, int rows, int outputs, int cols) {
    project_skinny(out, x, w, rows, outputs, cols);
}
