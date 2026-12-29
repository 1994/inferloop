// The parameter layout `contract/fa3_wide.rs` writes by value, checked against the upstream structs.
#pragma once

#include <stddef.h>

#include <type_traits>

namespace infer_fa3_wide {

constexpr size_t kParamsBytes = 2560;
constexpr size_t kMainloop = 0;
constexpr size_t kEpilogue = 2048;
constexpr size_t kScheduler = 2488;

template <typename Attention, size_t SharedBytes>
constexpr bool matches_host() {
    using Params = typename Attention::Params;
    using Load = typename Attention::Mainloop::Params;
    using Store = typename Attention::Epilogue::Params;
    static_assert(sizeof(Params) == kParamsBytes);
    static_assert(offsetof(Params, mainloop) == kMainloop);
    static_assert(offsetof(Params, epilogue) == kEpilogue);
    static_assert(offsetof(Params, scheduler) == kScheduler);
    static_assert(sizeof(typename Attention::Kernel::SharedStorage) == SharedBytes);

    static_assert(offsetof(Load, ptr_Q) == 0);
    static_assert(offsetof(Load, shape_Q) == 8);
    static_assert(offsetof(Load, stride_Q) == 24);
    static_assert(offsetof(Load, shape_Q_packed) == 48);
    static_assert(offsetof(Load, stride_Q_packed) == 72);
    static_assert(offsetof(Load, ptr_K) == 104);
    static_assert(offsetof(Load, shape_K) == 112);
    static_assert(offsetof(Load, stride_K) == 128);
    static_assert(offsetof(Load, ptr_V) == 152);
    static_assert(offsetof(Load, headdim_v) == 160);
    static_assert(offsetof(Load, stride_V) == 168);
    static_assert(offsetof(Load, shape_K_new) == 200);
    static_assert(offsetof(Load, shape_Qv_packed) == 304);
    static_assert(offsetof(Load, ptr_pagetable) == 408);
    static_assert(offsetof(Load, shape_pagetable) == 416);
    static_assert(offsetof(Load, page_size_divmod) == 432);
    static_assert(offsetof(Load, blockN_per_page_size_divmod) == 444);
    static_assert(offsetof(Load, qhead_per_khead_divmod) == 456);
    // Each copy is its 128-byte descriptor and coordinate strides known at compile time.
    static_assert(offsetof(Load, tma_load_K) == 768);
    static_assert(offsetof(Load, tma_load_V) == 1024);
    static_assert(std::is_empty_v<decltype(Load::tma_load_K.aux_params_.g_stride_)>);
    static_assert(std::is_empty_v<decltype(Load::tma_load_V.aux_params_.g_stride_)>);
    static_assert(offsetof(Load, softmax_scale_log2) == 1800);
    static_assert(offsetof(Load, window_size_left) == 1884);
    static_assert(offsetof(Load, window_size_right) == 1888);
    static_assert(offsetof(Load, num_splits) == 1904);
    static_assert(offsetof(Load, seqused_q) == 1944);
    static_assert(offsetof(Load, seqused_k) == 1952);

    static_assert(offsetof(Store, ptr_O) == 0);
    static_assert(offsetof(Store, shape_O) == 8);
    static_assert(offsetof(Store, stride_O) == 32);
    static_assert(offsetof(Store, shape_O_packed) == 64);
    static_assert(offsetof(Store, stride_O_packed) == 88);
    static_assert(offsetof(Store, ptr_LSE) == 208);
    static_assert(offsetof(Store, stride_LSE) == 216);
    static_assert(offsetof(Store, shape_LSE_packed) == 240);
    static_assert(offsetof(Store, stride_LSE_packed) == 264);
    static_assert(offsetof(Store, qhead_per_khead_divmod) == 360);
    static_assert(offsetof(Store, seqused) == 392);
    return true;
}

static_assert(matches_host<Wide<false, false>, 232448>());
static_assert(matches_host<Wide<true, false>, 199680>());
static_assert(matches_host<Wide<false, true>, 232448>());
static_assert(matches_host<Wide<true, true>, 199680>());

}  // namespace infer_fa3_wide
