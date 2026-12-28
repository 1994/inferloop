// Tile schedule of one request whose lengths live in device memory.
#pragma once

namespace infer_fa3_wide {

// Every block of a persistent grid walks the (packed query tile, KV head) pairs with its own
// stride. Upstream sizes its schedule on the host; a captured graph replays with a different query
// length each time, so the schedule is derived from `used` here.
template <int kBlockM>
class UsedTileScheduler {
public:
    using SharedStorage = int;

    struct Params {
        // `[query rows, KV rows]` in use this replay.
        int const* used;
        int32_t kv_heads;
        // Query heads sharing one KV head: rows of one packed query position.
        int32_t group;
    };

    struct WorkTileInfo {
        int work;
        int tiles;

        CUTLASS_DEVICE bool is_valid(Params const& params) const {
            return work < tiles * params.kv_heads;
        }

        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t, int32_t> get_block_coord(
            Params const& params) const {
            // Longest causal tiles first (LPT), KV heads interleaved within a wave.
            return {tiles - 1 - work / params.kv_heads, work % params.kv_heads, /*bidb=*/0,
                    /*split_idx=*/0};
        }
    };

    CUTLASS_DEVICE UsedTileScheduler(SharedStorage*) {}

    CUTLASS_DEVICE void init_consumer() const {}
    CUTLASS_DEVICE void prefetch_next_work(Params const&, WorkTileInfo&) const {}

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& params) const {
        const int rows = params.used[0] * params.group;
        return {static_cast<int>(blockIdx.x), (rows + kBlockM - 1) / kBlockM};
    }

    template <bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const&, WorkTileInfo const& current) const {
        return {current.work + static_cast<int>(gridDim.x), current.tiles};
    }
};

}  // namespace infer_fa3_wide
