// The parameter layout `contract/fa3.rs` writes by value, checked against the upstream structs.
#pragma once

#include <stddef.h>

namespace infer_fa3 {

constexpr size_t kLoadBytes = 512;
constexpr size_t kStoreBytes = 64;
constexpr size_t kScheduleBytes = 16;
constexpr size_t kDescriptorOffset = 128;
constexpr size_t kPointerOffset = 384;

template <typename Load, typename Store, typename Traits, typename Tiles, size_t SharedBytes>
constexpr bool matches_host() {
    static_assert(sizeof(typename Load::Params) == kLoadBytes);
    static_assert(offsetof(typename Load::Params, tma_load_Q) == kDescriptorOffset);
    static_assert(offsetof(typename Load::Params, K_ptr) == kPointerOffset);
    static_assert(sizeof(typename Store::Params) == kStoreBytes);
    static_assert(sizeof(typename Tiles::Params) == kScheduleBytes);
    static_assert(sizeof(typename Traits::SharedStorage) == SharedBytes);
    return true;
}

static_assert(matches_host<Load64, Store64, Traits64, Tiles64, 73808>());
static_assert(matches_host<Load128, Store128, Traits128, Tiles128, 131152>());
static_assert(matches_host<Load256, Store256, Traits256, Tiles256, 163920>());
static_assert(matches_host<Load8128, Store8128, Traits8128, Tiles8128, 114800>());
static_assert(matches_host<Load8256, Store8256, Traits8256, Tiles8256, 163952>());

}  // namespace infer_fa3
