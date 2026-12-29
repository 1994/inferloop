// Instantiations of the vendored kernel, one per window mode.
#pragma once

namespace infer_fa3_wide {

constexpr int kStages = 2;
constexpr int kDim = 256;
constexpr int kBlockM = 128;

// Tile sizes, the register-sourced value product and the overlapped warpgroups are what upstream's
// `tile_size_fwd_sm90` picks for 256-column BF16 heads. `Varlen` takes the lengths from device
// memory, and packing the query heads of a group into the tile rows shares every key and value load
// between them. Queries never use the hardware tensor copies. A paged cache cannot either: they need
// pages of whole KV tiles. A `Gathered` cache is contiguous and does, which takes a descriptor each
// for the keys and the values.
template <bool Windowed, bool Gathered>
struct Wide {
    static constexpr auto kTile =
        tile_size_fwd_sm90(kDim, kDim, !Windowed, Windowed, sizeof(cutlass::bfloat16_t),
                           /*v_colmajor=*/false, /*paged_kv_non_TMA=*/!Gathered, /*softcap=*/false);
    static_assert(std::get<0>(kTile) == kBlockM);
    using TileShape = cute::Shape<cute::Int<kBlockM>, cute::Int<std::get<1>(kTile)>,
                                  cute::Int<kDim>>;
    using OutputShape = cute::Shape<cute::Int<kBlockM>, cute::Int<kDim>,
                                    cute::Int<std::get<1>(kTile)>>;
    using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
    using Mainloop = flash::CollectiveMainloopFwdSm90<
        kStages, Cluster, TileShape, kDim, cutlass::bfloat16_t, float, cutlass::arch::Sm90,
        /*Is_causal=*/!Windowed, /*Is_local=*/Windowed, /*Has_softcap=*/false, /*Varlen=*/true,
        /*PagedKVNonTMA=*/!Gathered, /*AppendKV=*/false, /*HasQv=*/false, std::get<2>(kTile),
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

namespace infer_fa3_wide {
using PagedCausal = Wide<false, false>;
using PagedWindow = Wide<true, false>;
using GatheredCausal = Wide<false, true>;
using GatheredWindow = Wide<true, true>;
}  // namespace infer_fa3_wide

// The launch bounds tell `ptxas` the register count at entry, without which it drops the
// producer/consumer register split the warpgroups run on.
#define INFER_FA3_WIDE_ENTRY(NAME, ATTENTION)                                              \
    extern "C" __global__ __launch_bounds__(                                               \
        infer_fa3_wide::ATTENTION::Kernel::MaxThreadsPerBlock,                             \
        infer_fa3_wide::ATTENTION::Kernel::MinBlocksPerMultiprocessor)                     \
    void NAME(CUTE_GRID_CONSTANT infer_fa3_wide::ATTENTION::Params const params) {         \
        infer_fa3_wide::run_wide<infer_fa3_wide::ATTENTION>(params);                       \
    }

INFER_FA3_WIDE_ENTRY(infer_fa3_wide_bf16_256_causal, PagedCausal)
INFER_FA3_WIDE_ENTRY(infer_fa3_wide_bf16_256_window, PagedWindow)
INFER_FA3_WIDE_ENTRY(infer_fa3_gathered_bf16_256_causal, GatheredCausal)
INFER_FA3_WIDE_ENTRY(infer_fa3_gathered_bf16_256_window, GatheredWindow)

#undef INFER_FA3_WIDE_ENTRY
