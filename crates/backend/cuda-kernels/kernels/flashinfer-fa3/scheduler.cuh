// Tile schedule of one request whose lengths live in device memory.
#pragma once

namespace infer_fa3 {

// Every block of a persistent grid walks the (query tile, head) pairs with its own stride, as
// upstream's `BatchPrefillPersistentTileScheduler` walks the plan its host code writes. The plan is
// derived here instead, because a captured graph replays with a different query length each time.
template <int CTA_Q>
struct UsedTileScheduler {
    struct Params {
        // `[query rows, KV rows]` in use this replay.
        const int32_t* used;
        int32_t heads;
        // Query heads sharing one KV head.
        int32_t group;
    };

    struct WorkTileInfo {
        int work;
        int tiles;
        int qo_len;
        int kv_len;

        CUTLASS_DEVICE bool is_valid(Params const& params) const {
            return work < tiles * params.heads;
        }

        CUTLASS_DEVICE auto get_block_coord(Params const& params) const {
            // Schedule longest causal Q-tiles first globally (LPT), keeping sibling GQA heads
            // contiguous for L2 KV reuse within each wave.
            const int q_tile = tiles - 1 - (work / params.heads);
            const int head = work % params.heads;
            const int kv_head = head / params.group;
            return cute::tuple{q_tile, head, kv_head, /*qo_indptr=*/0,
                               /*kv_indptr=*/0, qo_len, kv_len, /*batch_idx=*/0};
        }
    };

    CUTLASS_DEVICE UsedTileScheduler() {}

    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& params) const {
        const int qo_len = params.used[0];
        const int kv_len = params.used[1];
        return {static_cast<int>(blockIdx.x), (qo_len + CTA_Q - 1) / CTA_Q, qo_len, kv_len};
    }

    CUTLASS_DEVICE void init_consumer() const {}
    CUTLASS_DEVICE void prefetch_next_work(Params const&, WorkTileInfo&) const {}
    CUTLASS_DEVICE void broadcast_next_work(WorkTileInfo&) const {}

    template <bool is_producer = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const&, WorkTileInfo const& current) const {
        return {current.work + static_cast<int>(gridDim.x), current.tiles, current.qo_len,
                current.kv_len};
    }
};

}  // namespace infer_fa3
