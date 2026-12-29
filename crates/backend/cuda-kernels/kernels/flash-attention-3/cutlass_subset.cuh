// The CUTLASS headers the vendored FlashAttention-3 kernels use.
//
// The vendored sources include these themselves; this list is what `sync_vendored.py` follows to
// vendor the CUTLASS closure of these kernels.
#pragma once

// CUTLASS headers are not self-contained in every order: the tensor core comes first.
#include <cute/tensor.hpp>

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/grid_dependency_control.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/collective/builders/sm90_common.inl>
#include <cutlass/fast_math.h>
#include <cutlass/gemm/collective/builders/sm90_common.inl>
#include <cutlass/kernel_hardware_info.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>
#include <cutlass/pipeline/pipeline.hpp>
#include <cutlass/pipeline/sm90_pipeline.hpp>
