// Official FlashInfer FlashAttention-3 paged prefill for `sm_90a`.
//
// The kernels, main loops, epilogues and softmax updaters are the vendored upstream templates,
// instantiated unmodified with the tile sizes upstream's paged dispatch picks. This file adds what
// upstream's host plan provides in a CUDA-runtime build: a tile scheduler that reads the lengths a
// captured graph only learns at replay, and the checked layout of the by-value launch parameters.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "flashinfer-prefill/fastdiv.cuh"
#include "cutlass_subset.cuh"

#include <flashinfer/attention/hopper/prefill_sm90.cuh>
#include <flashinfer/attention/hopper/quantization/prefill_sm90.cuh>
#include <flashinfer/attention/hopper/variants.cuh>

#include "scheduler.cuh"
#include "entries.cuh"
#include "params.cuh"
