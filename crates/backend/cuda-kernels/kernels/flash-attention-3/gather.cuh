// Gathers the paged keys and values one launch attends into contiguous rows.
#pragma once

namespace infer_fa3_wide {

constexpr int kPageRows = 32;
constexpr int kRowBytes = kDim * sizeof(cutlass::bfloat16_t);
constexpr int kUnitsPerRow = kRowBytes / sizeof(uint4);
constexpr int kUnitsPerPage = kPageRows * kUnitsPerRow;
constexpr int kCausalRows = std::get<1>(Wide<false, true>::kTile);
constexpr int kWindowRows = std::get<1>(Wide<true, true>::kTile);
constexpr int kTailRows = kCausalRows > kWindowRows ? kCausalRows : kWindowRows;

}  // namespace infer_fa3_wide

// `[kv_heads][source_rows][dim]` pages become `[kv_heads][rows][dim]` in logical order. Only rows
// some query attends are read: up to `used[1]`, and from the KV tile of the first query's window in
// a windowed launch. The hardware copies load whole tiles, so the rest of the last tile is zeroed: a
// masked weight of zero times whatever an earlier launch left there need not be zero.
extern "C" __global__ void infer_fa3_gather_kv_bf16_256(
    uint4 const* __restrict__ keys, uint4 const* __restrict__ values,
    int const* __restrict__ pages, int const* __restrict__ used, uint4* __restrict__ keys_out,
    uint4* __restrict__ values_out, unsigned source_rows, unsigned rows, unsigned kv_heads,
    int window_left) {
    using namespace infer_fa3_wide;
    const int end = min(used[1], int(rows));
    if (used[0] <= 0 || end <= 0) {
        return;
    }
    int first_page = 0;
    if (window_left >= 0) {
        const int first_row = max(0, end - used[0] - window_left);
        first_page = first_row / kWindowRows * kWindowRows / kPageRows;
    }
    const int filled = min(int(rows), end + kTailRows);
    const int page_count = (filled + kPageRows - 1) / kPageRows - first_page;
    const int items = page_count * int(kv_heads);
    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int page = first_page + item / int(kv_heads);
        const size_t head = item % int(kv_heads);
        const int live_rows = end - page * kPageRows;
        const size_t target =
            (head * rows + size_t(page) * kPageRows) * kUnitsPerRow;
        const size_t source =
            live_rows > 0 ? (head * source_rows + size_t(pages[page]) * kPageRows) * kUnitsPerRow : 0;
        for (int unit = threadIdx.x; unit < kUnitsPerPage; unit += blockDim.x) {
            const bool live = unit / kUnitsPerRow < live_rows;
            const uint4 key = live ? keys[source + unit] : make_uint4(0, 0, 0, 0);
            const uint4 value = live ? values[source + unit] : make_uint4(0, 0, 0, 0);
            keys_out[target + unit] = key;
            values_out[target + unit] = value;
        }
    }
}
