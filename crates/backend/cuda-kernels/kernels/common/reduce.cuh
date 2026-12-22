// Shared CUDA warp and block reductions with explicit butterfly order.
//
// Every warp reduction uses a full-warp XOR butterfly (`__shfl_xor_sync(0xffffffffu, ...)` with
// unrolled offsets `16 -> 8 -> 4 -> 2 -> 1`), so all 32 lanes must be active and every lane
// observes the bit-identical result. Block reductions require `blockDim.x` to be a multiple of
// `WARP_SIZE` (at most `WARP_SIZE * WARP_SIZE`) and `shared` to hold at least
// `blockDim.x / WARP_SIZE` floats.
#pragma once

#include <math.h>

namespace infer_cuda {

constexpr int WARP_SIZE = 32;
constexpr float NEG_INF_F32 = -3.4028234663852886e+38f;

// Full-warp sum using XOR butterfly order (offsets 16, 8, 4, 2, 1).
__device__ __forceinline__ float warp_sum(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// Full-warp maximum using XOR butterfly order (offsets 16, 8, 4, 2, 1).
__device__ __forceinline__ float warp_max(float val) {
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
    }
    return val;
}

// Block sum across `blockDim.x` threads; fast-paths single-warp blocks without shared memory.
// Callers reusing `shared` inside a loop must synchronize before the next iteration or call
// `block_sum_reusable`.
__device__ __forceinline__ float block_sum(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    val = warp_sum(val);
    if (static_cast<int>(blockDim.x) <= WARP_SIZE) {
        return val;
    }
    const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    val = (tid < active_warps) ? shared[tid] : 0.0f;
    if (warp == 0) {
        val = warp_sum(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

// Block maximum across `blockDim.x` threads; fast-paths single-warp blocks without shared memory.
__device__ __forceinline__ float block_max(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    val = warp_max(val);
    if (static_cast<int>(blockDim.x) <= WARP_SIZE) {
        return val;
    }
    const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    val = (tid < active_warps) ? shared[tid] : NEG_INF_F32;
    if (warp == 0) {
        val = warp_max(val);
        if (lane == 0) {
            shared[0] = val;
        }
    }
    __syncthreads();
    return shared[0];
}

// Loop-reusable block sum: synchronizes before writing `shared[warp]` and reduces in every warp
// after a single barrier, avoiding a trailing broadcast barrier.
__device__ __forceinline__ float block_sum_reusable(float val, float* shared) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    val = warp_sum(val);
    __syncthreads();
    if (lane == 0) {
        shared[warp] = val;
    }
    __syncthreads();
    const int active_warps = static_cast<int>(blockDim.x) / WARP_SIZE;
    val = (lane < active_warps) ? shared[lane] : 0.0f;
    return warp_sum(val);
}

}  // namespace infer_cuda
