// CUTLASS fused multi-head attention (the SM80 `mma.sync` forward kernel) over the packed
// bidirectional encoder layout: `[rows, heads, head_dim]` BF16 with per-sequence `cu_seqlens`.
//
// The upstream kernel walks a `(query block, head, batch)` grid. These wrappers instead read the
// encoder's query-tile work list, so one launch covers sequences of any lengths with no padding,
// and map each query head to its KV head, so grouped-query layouts need no copy. The kernel body
// is upstream's unmodified `AttentionKernel::attention_kernel`; only the parameter setup
// (`advance_to_block` upstream) is done here. Sliding windows are not supported: the catalog
// cell declares that and the host rejects a window before launch.
#include <cuda_bf16.h>
#include <cstdint>

#include "kernel_forward.h"

namespace {

// Query rows per work-list tile (`ENCODER_ATTN_BR` on the host). A kernel whose query block is
// shorter runs several sub-blocks per tile, as the native compact tiles do.
constexpr int32_t kWorkRows = 64;

template <typename Kernel>
constexpr uint32_t sub_blocks() {
  static_assert(kWorkRows % Kernel::kQueriesPerBlock == 0, "query block must split a work tile");
  return kWorkRows / Kernel::kQueriesPerBlock;
}

template <typename Kernel>
__device__ __forceinline__ void packed_bidirectional(
    uint16_t* __restrict__ out,
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint32_t* __restrict__ cu_seqlens,
    const uint32_t* __restrict__ work_seq,
    const uint32_t* __restrict__ work_qtile,
    int q_heads,
    int kv_heads,
    float scale) {
  using Element = cutlass::bfloat16_t;
  constexpr int32_t kHeadDim = Kernel::kMaxK;
  const uint32_t tile = blockIdx.x / sub_blocks<Kernel>();
  const int32_t sub = static_cast<int32_t>(blockIdx.x % sub_blocks<Kernel>());
  const int32_t head = static_cast<int32_t>(blockIdx.y);
  const uint32_t sequence = work_seq[tile];
  const int64_t start = cu_seqlens[sequence];
  const int32_t length = static_cast<int32_t>(cu_seqlens[sequence + 1] - cu_seqlens[sequence]);
  const int32_t first =
      static_cast<int32_t>(work_qtile[tile]) * kWorkRows + sub * Kernel::kQueriesPerBlock;
  if (first >= length) {
    return;
  }
  const int32_t kv_head = head / (q_heads / kv_heads);
  const int32_t q_stride = q_heads * kHeadDim;
  const int32_t kv_stride = kv_heads * kHeadDim;

  typename Kernel::Params p;
  p.query_ptr = reinterpret_cast<Element*>(const_cast<uint16_t*>(q)) +
                (start + first) * q_stride + head * kHeadDim;
  p.key_ptr = reinterpret_cast<Element*>(const_cast<uint16_t*>(k)) + start * kv_stride +
              kv_head * kHeadDim;
  p.value_ptr = reinterpret_cast<Element*>(const_cast<uint16_t*>(v)) + start * kv_stride +
                kv_head * kHeadDim;
  p.output_ptr = reinterpret_cast<Element*>(out) + (start + first) * q_stride + head * kHeadDim;
  // As upstream does without an accumulator buffer; with the output kept in registers
  // (`kSingleValueIteration`) the kernel never accumulates through it.
  p.output_accum_ptr = reinterpret_cast<typename Kernel::output_accum_t*>(p.output_ptr);
  p.logsumexp_ptr = nullptr;
  p.head_dim = kHeadDim;
  p.head_dim_value = kHeadDim;
  p.num_queries = length - first;
  p.num_keys = length;
  p.num_keys_absolute = length;
  p.scale = scale;
  p.q_strideM = q_stride;
  p.k_strideM = kv_stride;
  p.v_strideM = kv_stride;
  p.o_strideM = q_stride;
  p.num_heads = q_heads;
  p.num_batches = 0;
  p.custom_mask_type = Kernel::NoCustomMask;
  Kernel::attention_kernel(p);
}

}  // namespace

// `Wide` runs one 64-row query block per work tile, `Compact` two 32-row blocks, matching the
// native tiles' occupancy trade.
using WideD64 = AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 64, 64, 64, false, false>;
using CompactD64 =
    AttentionKernel<cutlass::bfloat16_t, cutlass::arch::Sm80, true, 32, 128, 64, false, false>;
static_assert(WideD64::kSingleValueIteration && CompactD64::kSingleValueIteration,
              "the wrappers keep the output in registers");

#define INFER_CUTLASS_FMHA_ENTRY(NAME, KERNEL)                                              \
  extern "C" __global__ void __launch_bounds__(KERNEL::kNumThreads, KERNEL::kMinBlocksPerSm) \
      NAME(uint16_t* __restrict__ out,                                                      \
           const uint16_t* __restrict__ q,                                                  \
           const uint16_t* __restrict__ k,                                                  \
           const uint16_t* __restrict__ v,                                                  \
           const uint32_t* __restrict__ cu_seqlens,                                         \
           const uint32_t* __restrict__ work_seq,                                           \
           const uint32_t* __restrict__ work_qtile,                                         \
           int q_heads,                                                                     \
           int kv_heads,                                                                    \
           float scale) {                                                                   \
    packed_bidirectional<KERNEL>(                                                           \
        out, q, k, v, cu_seqlens, work_seq, work_qtile, q_heads, kv_heads, scale);         \
  }

INFER_CUTLASS_FMHA_ENTRY(cutlass_fmha_bf16_d64, WideD64)
INFER_CUTLASS_FMHA_ENTRY(cutlass_fmha_bf16_d64_br32, CompactD64)

// Launch facts the host cannot derive: per entry, dynamic shared bytes, warps per block and
// sub-blocks per work tile, in entry order. Read once per device when the module loads.
extern "C" __global__ void cutlass_fmha_launch_facts(uint32_t* __restrict__ facts) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    facts[0] = static_cast<uint32_t>(sizeof(typename WideD64::SharedStorage));
    facts[1] = static_cast<uint32_t>(WideD64::kNumWarpsPerBlock);
    facts[2] = sub_blocks<WideD64>();
    facts[3] = static_cast<uint32_t>(sizeof(typename CompactD64::SharedStorage));
    facts[4] = static_cast<uint32_t>(CompactD64::kNumWarpsPerBlock);
    facts[5] = sub_blocks<CompactD64>();
  }
}
