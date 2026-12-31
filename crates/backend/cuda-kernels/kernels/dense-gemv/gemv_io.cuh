// What single-row projections read and where their outputs go.
//
// `load4` reads an input's columns for the BF16 row walk. A grouped tile reads its
// input through `load_column` and hands its sums to a store: `request(row)` starts the loads the
// store needs, so that they overlap the ones of the tile, and `finish(row, begun, sum)` writes one
// output.
#pragma once

namespace {

// The input row a launch projects, optionally RMS-normalized (`inverse`, 1 when not) and then
// scaled by `weight + offset` per value.
struct Input {
    const float* row;
    float inverse;
    const float* weight;
    float offset;
};

// Four consecutive input values from column `c`, a multiple of four.
__device__ __forceinline__ float4 load4(const Input& in, int c) {
    float4 v = *reinterpret_cast<const float4*>(in.row + c);
    v.x *= in.inverse;
    v.y *= in.inverse;
    v.z *= in.inverse;
    v.w *= in.inverse;
    if (in.weight != nullptr) {
        const float4 w = *reinterpret_cast<const float4*>(in.weight + c);
        v.x *= w.x + in.offset;
        v.y *= w.y + in.offset;
        v.z *= w.z + in.offset;
        v.w *= w.w + in.offset;
    }
    return v;
}

// The input row a launch projects, scaled by `weight + offset` per value when it has a weight.
// `normalize` divides it by its RMS: the projection is linear, so the warps add up the squares of
// the values they load anyway and the writer scales the sums, instead of every CTA reading the
// whole row before it can request a weight.
struct NormedInput {
    const float* row;
    const float* weight;
    float offset;
    float epsilon;
    bool normalize;
    static constexpr bool NORMED = true;

    __device__ __forceinline__ float load_column(int c, float& square) const {
        const float v = __ldg(row + c);
        square = v * v;
        return weight != nullptr ? v * (__ldg(weight + c) + offset) : v;
    }

    __device__ __forceinline__ float scale(float squares, int columns) const {
        return normalize ? 1.f / sqrtf(squares / static_cast<float>(columns) + epsilon) : 1.f;
    }
};

// A row, scaled by the SiLU of `gate` when it has one.
template <typename T>
struct ProductInput {
    const T* x;
    const T* gate;
    static constexpr bool NORMED = false;

    __device__ __forceinline__ float load_column(int c, float&) const {
        const float v = load_act(x[c]);
        return gate != nullptr ? v * infer_cuda::silu_f(load_act(gate[c])) : v;
    }
};

template <typename T>
__device__ __forceinline__ float4 load4(const ProductInput<T>& in, int c) {
    float4 v = load_quad(in.x, c / 4);
    if (in.gate != nullptr) {
        const float4 g = load_quad(in.gate, c / 4);
        v.x *= infer_cuda::silu_f(g.x);
        v.y *= infer_cuda::silu_f(g.y);
        v.z *= infer_cuda::silu_f(g.z);
        v.w *= infer_cuda::silu_f(g.w);
    }
    return v;
}

// Stores an output as it is.
struct PlainStore {
    struct Begun {};
    float* out;
    __device__ __forceinline__ Begun request(int) const { return {}; }
    __device__ __forceinline__ void finish(int row, Begun, float sum) const { out[row] = sum; }
};

// Adds an output to a residual, over a second block output when there is one.
template <typename T>
struct BlockSum {
    T* out;
    const T* residual;
    const T* block;
    const T* scale;

    // The values around the projection, requested before its first span returns.
    struct Begun {
        float residual;
        float block;
        float scale;
    };

    __device__ __forceinline__ Begun request(int row) const {
        const float kept = load_act(residual[row]);
        if (block == nullptr) return {kept, 0.0f, 1.0f};
        return {kept, load_act(block[row]), load_act(*scale)};
    }

    __device__ __forceinline__ void finish(int row, const Begun& begun, float sum) const {
        if (block != nullptr) sum = begun.block + sigmoid_f(begun.scale) * sum;
        store_act(out + row, begun.residual + sum);
    }
};

}  // namespace
