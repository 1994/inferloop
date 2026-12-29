// The CUTLASS headers the vendored DeepGEMM kernel uses.
//
// The vendored sources include these themselves; this list is what `sync_vendored.py` follows to
// vendor the CUTLASS closure of this kernel.
#pragma once

// The extended tile widths use the types of the base header without including it.
#include <cute/arch/mma_sm90_gmma.hpp>

#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm100_tma.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/numeric/math.hpp>
#include <cute/util/type_traits.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/detail/helper_macros.hpp>
#include <cutlass/float_subbyte.h>
#include <cutlass/numeric_types.h>
