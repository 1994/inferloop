// The projection that closes a residual block, with the steps around it in the same launch.
//
//     row[c] = silu(gate[c]) * x[c]              (`gate == nullptr`: x[c])
//     sum[r] = weight[r, :] . row
//     out[r] = residual[r] + sum[r]              (`block == nullptr`)
//     out[r] = residual[r] + (block[r] + sigmoid(scale) * sum[r])
//
// Every CTA reads the inputs it needs itself, so the product, the gated sum and the residual
// update cost no launch of their own. `out` may be `residual` or `block`: the thread that writes
// output r is the only one that reads their value r.
//
// Numeric contract: as `gemv_core.cuh`; the steps around the projection stay in F32 and only the
// stored output is rounded.
#pragma once

namespace {

// One BF16 matrix: `SPLIT` warps share a row, as in `project`.
template <int SPLIT, int WARP_COUNT, typename T>
__device__ __forceinline__ void project_block(
    const ProductInput<T>& x, const BlockSum<T>& store, const __nv_bfloat16* weight, int columns,
    int rows) {
    __shared__ float partial[WARP_COUNT];
    const int warp = static_cast<int>(threadIdx.x) / WARP;
    const int lane = static_cast<int>(threadIdx.x) % WARP;
    const int part = warp % SPLIT;
    const int row = static_cast<int>(blockIdx.x) * (WARP_COUNT / SPLIT) + warp / SPLIT;
    // Rows past the end still join the block barrier below.
    const bool live = row < rows;
    const bool writer = live && part == 0 && lane == 0;
    typename BlockSum<T>::Begun begun{};
    if (writer) begun = store.request(row);
    const float sum = live ? bf16_row(x, weight, columns, row, part, SPLIT, lane) : 0.0f;
    if constexpr (SPLIT == 1) {
        if (writer) store.finish(row, begun, sum);
        return;
    }
    if (lane == 0) partial[warp] = sum;
    __syncthreads();
    if (writer) {
        float total = partial[warp];
#pragma unroll
        for (int p = 1; p < SPLIT; ++p) total += partial[warp + p];
        store.finish(row, begun, total);
    }
}

}  // namespace

#define DENSE_GEMV_BLOCK_PARAMETERS(T)                                                           \
    T *out, const T *x, const T *gate, const T *residual, const T *block, const T *scale,        \
        int columns, int rows, int storage, const void *weight, const float *factors,            \
        const float *biases

#define DENSE_GEMV_BLOCK_ENTRY(NAME, T, SPLIT, WARP_COUNT)                                       \
    extern "C" __global__ void __launch_bounds__(WARP_COUNT * WARP)                              \
    NAME(DENSE_GEMV_BLOCK_PARAMETERS(T)) {                                                       \
        await_predecessor();                                                                     \
        project_block<SPLIT, WARP_COUNT>(ProductInput<T>{x, gate},                               \
                                         BlockSum<T>{out, residual, block, scale},               \
                                         static_cast<const __nv_bfloat16*>(weight), columns,     \
                                         rows);                                                  \
    }

DENSE_GEMV_BLOCK_ENTRY(dense_gemv_block_s1, float, 1, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_block_s2, float, 2, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_block_s4, float, 4, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_block_s8, float, 8, WARPS_S8)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_bf16_block_s1, uint16_t, 1, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_bf16_block_s2, uint16_t, 2, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_bf16_block_s4, uint16_t, 4, WARPS)
DENSE_GEMV_BLOCK_ENTRY(dense_gemv_bf16_block_s8, uint16_t, 8, WARPS_S8)

extern "C" __global__ void __launch_bounds__(THREADS_S8, GROUPED_OCCUPANCY)
dense_gemv_grouped_block_s8(DENSE_GEMV_BLOCK_PARAMETERS(float)) {
    await_predecessor();
    __shared__ GroupedStage stage;
    const uint8_t* codes = static_cast<const uint8_t*>(weight);
    const GroupedMatrix p{
        codes,
        // The bits above the nibbles follow the whole matrix's nibbles.
        reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(rows) * columns / 2),
        factors, biases, columns, storage >> 16};
    grouped_kind_tile((storage >> 8) & 0xff, p, ProductInput<float>{x, gate},
                      static_cast<int>(blockIdx.x), BlockSum<float>{out, residual, block, scale},
                      stage);
}
