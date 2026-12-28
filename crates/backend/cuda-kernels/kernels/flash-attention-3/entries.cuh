// Instantiations of the vendored kernel, one per window mode.
#pragma once

namespace infer_fa3_wide {

constexpr int kStages = 2;
constexpr int kDim = 256;
constexpr int kBlockM = 128;

// Tile sizes, the register-sourced value product and the overlapped warpgroups are what upstream's
// `tile_size_fwd_sm90` picks for 256-column BF16 heads. `Varlen` takes the lengths from device
// memory, and packing the query heads of a group into the tile rows shares every key and value load
// between them. Neither the queries nor the paged cache use the hardware tensor copies, so a launch
// carries no descriptor.
template <bool Windowed>
struct Wide {
    static constexpr auto kTile =
        tile_size_fwd_sm90(kDim, kDim, !Windowed, Windowed, sizeof(cutlass::bfloat16_t),
                           /*v_colmajor=*/false, /*paged_kv_non_TMA=*/true, /*softcap=*/false);
    static_assert(std::get<0>(kTile) == kBlockM);
    using TileShape = cute::Shape<cute::Int<kBlockM>, cute::Int<std::get<1>(kTile)>,
                                  cute::Int<kDim>>;
    using OutputShape = cute::Shape<cute::Int<kBlockM>, cute::Int<kDim>,
                                    cute::Int<std::get<1>(kTile)>>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Mainloop = flash::CollectiveMainloopFwdSm90<
        kStages, Cluster, TileShape, kDim, cutlass::bfloat16_t, float, cutlass::arch::Sm90,
        /*Is_causal=*/!Windowed, /*Is_local=*/Windowed, /*Has_softcap=*/false, /*Varlen=*/true,
        /*PagedKVNonTMA=*/true, /*AppendKV=*/false, /*HasQv=*/false, std::get<2>(kTile),
        std::get<3>(kTile), /*PackGQA=*/true, /*Split=*/false, /*V_colmajor=*/false>;
    using Epilogue = flash::CollectiveEpilogueFwd<
        OutputShape, Cluster, cutlass::bfloat16_t, cutlass::arch::Sm90,
        Mainloop::NumMmaThreads, /*Varlen=*/true, /*PackGQA=*/true, /*Split=*/false>;
    using Kernel = flash::FlashAttnFwdSm90<Mainloop, Epilogue, UsedTileScheduler<kBlockM>>;
    using Params = typename Kernel::Params;
};

template <typename Attention>
__device__ __forceinline__ void run_wide(typename Attention::Params const& params) {
    extern __shared__ char shared[];
    typename Attention::Kernel kernel;
    kernel(params, shared);
}

}  // namespace infer_fa3_wide

// The launch bounds tell `ptxas` the register count at entry, without which it drops the
// producer/consumer register split the warpgroups run on.
#define INFER_FA3_WIDE_BOUNDS(ATTENTION)                         \
    __launch_bounds__(ATTENTION::Kernel::MaxThreadsPerBlock,     \
                      ATTENTION::Kernel::MinBlocksPerMultiprocessor)

extern "C" __global__ INFER_FA3_WIDE_BOUNDS(infer_fa3_wide::Wide<false>)
void infer_fa3_wide_bf16_256_causal(
    CUTE_GRID_CONSTANT infer_fa3_wide::Wide<false>::Params const params) {
    infer_fa3_wide::run_wide<infer_fa3_wide::Wide<false>>(params);
}

extern "C" __global__ INFER_FA3_WIDE_BOUNDS(infer_fa3_wide::Wide<true>)
void infer_fa3_wide_bf16_256_window(
    CUTE_GRID_CONSTANT infer_fa3_wide::Wide<true>::Params const params) {
    infer_fa3_wide::run_wide<infer_fa3_wide::Wide<true>>(params);
}
