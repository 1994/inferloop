// Shared CUDA programmatic dependent launch (PDL) helpers.
//
// On SM90+ these emit `griddepcontrol` PTX instructions so a kernel launched with programmatic
// stream serialization can overlap grid teardown with its predecessor. On older architectures they
// compile to no-ops and the host relies on normal stream ordering.
#pragma once

namespace infer_cuda {

// Wait until the predecessor kernel's programmatic dependency completes on SM90+.
__device__ __forceinline__ void wait_predecessor() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

// Release dependent kernels on SM90+ once this kernel's shared outputs are ready.
__device__ __forceinline__ void release_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

// Wait for the predecessor kernel and immediately signal dependent launches on SM90+.
__device__ __forceinline__ void await_predecessor() {
    wait_predecessor();
    release_dependents();
}

}  // namespace infer_cuda
