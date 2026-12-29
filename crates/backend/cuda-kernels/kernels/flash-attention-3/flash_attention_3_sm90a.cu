// FlashAttention-3 paged prefill for `sm_90a` with the wide KV tile of 256-column heads.
//
// The mainloop, epilogue and kernel body are the vendored upstream templates, instantiated
// unmodified. This file adds what upstream's host launcher provides: a tile scheduler that reads
// the lengths a captured graph only learns at replay, the checked layout of the by-value launch
// parameters, and the gather that lets a paged cache use the hardware tensor copies.

#include "cutlass_subset.cuh"

// Upstream's `utils.h` names a Blackwell tensor-core operation as the plain type it was in older
// CUTLASS releases, in a helper no `sm_90a` kernel calls. Declaring that type where the helper looks
// first lets the header parse against the vendored CUTLASS.
namespace flash {
struct SM100_MMA_F8F6F4_SS;
}

#include "hopper/named_barrier.hpp"
#include "hopper/tile_scheduler.hpp"
#include "hopper/tile_size.h"

#include "hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp"
#include "hopper/epilogue_fwd.hpp"
#include "hopper/flash_fwd_kernel_sm90.h"

#include "scheduler.cuh"
#include "entries.cuh"
#include "params.cuh"
#include "gather.cuh"
