// Scalar element math shared by the CUDA C++ and MSL kernels; maintained by hand.
//
// Each function is the per-element meaning of an operator in the `TensorOp` documentation, with
// F32 operations rounded one at a time in the order written: kernels are compiled without fused
// multiply-add contraction or fast math, so both backends round alike. Kernels keep their own
// indexing, reductions and launch shape and call these for the arithmetic.
#ifndef INFER_MATH_H
#define INFER_MATH_H

#if defined(__METAL_VERSION__)
#include <metal_stdlib>
#define INFER_FN inline
#define INFER_EXP(x) metal::exp(x)
#define INFER_LOG(x) metal::log(x)
#define INFER_TANH(x) metal::tanh(x)
#define INFER_ERF(x) infer_metal_erf(x)
#define INFER_MIN(a, b) metal::fmin(a, b)
#define INFER_MAX(a, b) metal::fmax(a, b)
// Portable F32 erf approximation (Abramowitz & Stegun 7.1.26, max error < 1.5e-7).
inline float infer_metal_erf(float x) {
    const float sign = x < 0.0f ? -1.0f : 1.0f;
    const float ax = metal::fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * ax);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t + 0.254829592f) * t;
    return sign * (1.0f - poly * metal::exp(-ax * ax));
}
#elif defined(__CUDACC__)
#define INFER_FN static __device__ __forceinline__
#define INFER_EXP(x) expf(x)
#define INFER_LOG(x) logf(x)
#define INFER_TANH(x) tanhf(x)
#define INFER_ERF(x) erff(x)
#define INFER_MIN(a, b) fminf(a, b)
#define INFER_MAX(a, b) fmaxf(a, b)
#else
#error "infer_math.h supports MSL and CUDA C++"
#endif

// Added to an L2 norm before it divides a clip threshold.
#define INFER_CLIP_EPSILON 1e-6f

// Logistic sigmoid, evaluated on the side that cannot overflow.
INFER_FN float infer_sigmoid(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + INFER_EXP(-x));
    }
    const float e = INFER_EXP(x);
    return e / (1.0f + e);
}

INFER_FN float infer_silu(float x) { return x * infer_sigmoid(x); }

// GELU with the tanh approximation; saturated outside [-20, 20].
INFER_FN float infer_gelu_tanh(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return 0.0f;
    }
    const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + INFER_TANH(inner));
}

// Exact GELU via the Gauss error function.
INFER_FN float infer_gelu_erf(float x) {
    return 0.5f * x * (1.0f + INFER_ERF(x * 0.7071067811865476f));
}

// `tanh(x / cap) * cap`.
INFER_FN float infer_softcap(float x, float cap) { return INFER_TANH(x / cap) * cap; }

// Softcapped gated linear unit of one gate/up pair.
INFER_FN float infer_softcap_glu(float gate, float up, float gate_cap, float up_cap) {
    const float capped_gate = infer_softcap(gate, gate_cap);
    const float capped_up = infer_softcap(up, up_cap);
    return capped_gate * infer_sigmoid(gate) * capped_up;
}

// `x - tanh(forget) * x + tanh(gain) * message`.
INFER_FN float infer_gated_update(float x, float message, float forget, float gain) {
    const float forgotten = INFER_TANH(forget) * x;
    const float kept = x - forgotten;
    const float gained = INFER_TANH(gain) * message;
    return kept + gained;
}

// The factor that clips a vector of L2 norm `norm` to at most `threshold`.
INFER_FN float infer_clip_factor(float norm, float threshold) {
    return INFER_MIN(threshold / (norm + INFER_CLIP_EPSILON), 1.0f);
}

// Long-context gain `1 + alpha * ln(max((position + 1) / floor, 1))`; an idle row (negative
// position) counts as position 0.
INFER_FN float infer_position_gain(int position, float alpha, float floor) {
    const float ratio = ((float)(position < 0 ? 0 : position) + 1.0f) / floor;
    return 1.0f + alpha * INFER_LOG(INFER_MAX(ratio, 1.0f));
}

#endif
