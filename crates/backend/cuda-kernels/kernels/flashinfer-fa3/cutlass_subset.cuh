// The CUTLASS headers the vendored FlashInfer Hopper kernels use.
//
// Upstream reaches them through `cutlass_utils.cuh`, which also pulls CUTLASS's host-side test
// tooling. Claiming its include guard keeps that tooling out of the build; this list is also what
// `sync_vendored.py` follows to vendor the CUTLASS closure of these kernels.
#pragma once

#define FLASHINFER_CUTLASS_UTILS_CUH_

// CUTLASS headers are not self-contained in every order: the tensor core comes first.
#include <cute/tensor.hpp>

#include <cute/algorithm/copy.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/layout/layout.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include <cutlass/pipeline/pipeline.hpp>
