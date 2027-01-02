// Sort keys that rank a score, then the lower index, as one unsigned integer.
#pragma once

#include <stdint.h>

namespace infer_cuda {

constexpr uint32_t ORDER_KEY_SIGN = 0x80000000u;
constexpr uint32_t ORDER_KEY_MAX_ID = 0x7fffffffu;

// A larger key is a larger value or, among equals, a lower id; both zeros are equal. Every key of
// a number is above zero, so zero means no candidate. `value` must not be NaN
// and `id` must not be negative.
__device__ __forceinline__ uint64_t order_key(float value, int id) {
    const uint32_t bits = __float_as_uint(value + 0.0f);
    const uint32_t ordered = (bits & ORDER_KEY_SIGN) != 0 ? ~bits : (bits | ORDER_KEY_SIGN);
    return (static_cast<uint64_t>(ordered) << 32) | (ORDER_KEY_MAX_ID - static_cast<uint32_t>(id));
}

__device__ __forceinline__ float order_key_value(uint64_t key) {
    const uint32_t ordered = static_cast<uint32_t>(key >> 32);
    const uint32_t bits = (ordered & ORDER_KEY_SIGN) != 0 ? (ordered ^ ORDER_KEY_SIGN) : ~ordered;
    return __uint_as_float(bits);
}

__device__ __forceinline__ int order_key_id(uint64_t key) {
    return static_cast<int>(ORDER_KEY_MAX_ID - static_cast<uint32_t>(key));
}

}  // namespace infer_cuda
