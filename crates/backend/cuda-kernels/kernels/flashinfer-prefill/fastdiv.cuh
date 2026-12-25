// Division helper the vendored FlashInfer headers name `flashinfer::uint_fastdiv`.
//
// Upstream wraps `cuda::fast_mod_div`, whose constructor is host-only and whose layout belongs to
// the CUDA Toolkit in use. This one is built inside device kernels, so wrappers with GPU-resident
// lengths need no CPU readback, and has a layout the host can write in by-value parameters.
#pragma once

#include <stdint.h>

#define FLASHINFER_FASTDIV_CUH_

namespace flashinfer {
struct uint_fastdiv {
    uint32_t d;
    uint32_t shift;
    bool is_pow2;

    __host__ __device__ constexpr uint_fastdiv() : d(0), shift(0), is_pow2(false) {}

    __host__ __device__ __forceinline__ explicit uint_fastdiv(uint32_t divisor) : d(divisor) {
        const uint32_t safe = divisor ? divisor : 1u;
        is_pow2 = (safe & (safe - 1u)) == 0u;
#if defined(__CUDA_ARCH__)
        shift = 31u - static_cast<uint32_t>(__clz(safe));
#else
        uint32_t s = 0u;
        for (uint32_t x = safe; x > 1u; x >>= 1u) {
            ++s;
        }
        shift = s;
#endif
    }

    __host__ __device__ __forceinline__ operator unsigned int() const { return d; }

    __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
        if (is_pow2) {
            q = n >> shift;
            r = n & (d - 1u);
        } else {
            q = n / d;
            r = n - q * d;
        }
    }
};

__host__ __device__ __forceinline__ uint32_t operator/(const uint32_t n, const uint_fastdiv& div) {
    uint32_t q, r;
    div.divmod(n, q, r);
    return q;
}

__host__ __device__ __forceinline__ uint32_t operator%(const uint32_t n, const uint_fastdiv& div) {
    uint32_t q, r;
    div.divmod(n, q, r);
    return r;
}
}  // namespace flashinfer
