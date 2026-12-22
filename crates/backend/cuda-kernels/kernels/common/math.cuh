// Shared CUDA scalar activation and bounded-exponential helpers.
//
// Preserves the exact algebraic evaluation order of the existing kernel families:
//   - `sigmoid_f` / `silu_f`: overflow-safe two-branch logistic sigmoid.
//   - `silu_f32`: single-branch `x / (1.0f + expf(-x))` matching `core_ops` / `recurrent_ops`.
//   - `safe_exp2`: underflow-clamped base-2 exponential (`<= -126.0f -> 0.0f`).
#pragma once

#include <math.h>

namespace infer_cuda {

// Overflow-safe logistic sigmoid using two branches around zero.
__device__ __forceinline__ float sigmoid_f(float x) {
    return x >= 0.0f ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

// SiLU evaluated via the overflow-safe `sigmoid_f` helper.
__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

// Single-branch SiLU matching `core_ops` and `recurrent_ops` rounding order.
__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Base-2 exponential clamped to zero below the F32 normal exponent floor.
__device__ __forceinline__ float safe_exp2(float x) {
    return x <= -126.0f ? 0.0f : exp2f(x);
}

}  // namespace infer_cuda
