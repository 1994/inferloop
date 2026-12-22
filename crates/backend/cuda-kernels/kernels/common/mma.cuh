// Shared CUDA tensor-core, shared-memory descriptor, and async-copy PTX wrappers.
//
// Each wrapper is guarded by its exact minimum SM capability:
//   - SM80+: `cp.async`, `ldmatrix`, `mma.sync.m16n8k16` (BF16/FP16)
//   - SM89+: `mma.sync.m16n8k32` (FP8 E4M3)
//   - SM90a (`__CUDA_ARCH_FEAT_SM90_ALL`): `wgmma` fence/commit/wait/mma_async
// Pure descriptor arithmetic (`make_desc_sw128`, `sw128_off`) compiles on every SM.
#pragma once

#include <stdint.h>

namespace infer_cuda {

// Convert a generic pointer targeting shared memory into a 32-bit CTA shared address.
__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
#if defined(__CUDA_ARCH__)
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
#else
    (void)ptr;
    return 0u;
#endif
}

// Build a 128B-swizzled GMMA descriptor (layout_type = 1, SBO = 1024 B => 64).
__device__ __forceinline__ uint64_t make_desc_sw128(uint32_t smem_addr) {
    uint64_t desc = 0u;
    desc |= static_cast<uint64_t>((smem_addr >> 4u) & 0x3FFFu);
    desc |= static_cast<uint64_t>(64u) << 32u;
    desc |= static_cast<uint64_t>(1u) << 62u;
    return desc;
}

// Byte offset within a 128B-swizzled shared-memory tile row.
__device__ __forceinline__ uint32_t sw128_off(int row, int col_byte) {
    return static_cast<uint32_t>(row * 128 + (col_byte ^ ((row & 7) << 4)));
}

// Predicated 16-byte global-to-shared async copy (bypassing L1 cache) on SM80+.
__device__ __forceinline__ void cp_async_cg_16(
    uint32_t smem_addr,
    const void* gmem_ptr,
    bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(bytes));
#else
    (void)smem_addr;
    (void)gmem_ptr;
    (void)pred;
#endif
}

// Commit prior `cp.async` copies into a completion group on SM80+.
__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

// Wait until at most `N` committed `cp.async` groups remain in flight on SM80+.
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Map a logical KV position through a page table to a physical KV row, or -1 if out of range.
__device__ __forceinline__ int paged_kv_row(
    const int* __restrict__ page_table,
    int kv_pos,
    int page_size,
    int capacity) {
    if (kv_pos < 0 || kv_pos >= capacity) {
        return -1;
    }
    const int page_idx = kv_pos / page_size;
    const int page_off = kv_pos - page_idx * page_size;
    return page_table[page_idx] * page_size + page_off;
}

// Load four 8x8 b16 matrices from shared memory into warp registers on SM80+.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem_addr));
#else
    (void)d;
    (void)smem_addr;
#endif
}

// Scalar-reference overload for `ldmatrix_x4` taking a shared-memory address.
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    uint32_t smem_addr) {
    uint32_t d[4] = {0u, 0u, 0u, 0u};
    ldmatrix_x4(d, smem_addr);
    r0 = d[0];
    r1 = d[1];
    r2 = d[2];
    r3 = d[3];
}

// Scalar-reference overload for `ldmatrix_x4` taking a generic shared-memory pointer.
__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
    ldmatrix_x4(r0, r1, r2, r3, smem_u32(smem_ptr));
}

// Load four transposed 8x8 b16 matrices from shared memory into warp registers on SM80+.
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&d)[4], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(smem_addr));
#else
    (void)d;
    (void)smem_addr;
#endif
}

// Scalar-reference overload for `ldmatrix_x4_trans` taking a generic shared-memory pointer.
__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0,
    uint32_t& r1,
    uint32_t& r2,
    uint32_t& r3,
    const void* smem_ptr) {
    uint32_t d[4] = {0u, 0u, 0u, 0u};
    ldmatrix_x4_trans(d, smem_u32(smem_ptr));
    r0 = d[0];
    r1 = d[1];
    r2 = d[2];
    r3 = d[3];
}

// Load two 8x8 b16 matrices from shared memory into warp registers on SM80+.
__device__ __forceinline__ void ldmatrix_x2(uint32_t (&d)[2], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(smem_addr));
#else
    (void)d;
    (void)smem_addr;
#endif
}

// Scalar-reference overload for `ldmatrix_x2`.
__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t smem_addr) {
    uint32_t d[2] = {0u, 0u};
    ldmatrix_x2(d, smem_addr);
    r0 = d[0];
    r1 = d[1];
}

// Load two transposed 8x8 b16 matrices from shared memory into warp registers on SM80+.
__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t (&d)[2], uint32_t smem_addr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(d[0]), "=r"(d[1])
        : "r"(smem_addr));
#else
    (void)d;
    (void)smem_addr;
#endif
}

// Warp-level `m16n8k16` BF16 MMA accumulating into F32 registers on SM80+.
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Array-B overload for `mma_bf16_m16n8k16`.
__device__ __forceinline__ void mma_bf16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    const uint32_t (&b)[2]) {
    mma_bf16_m16n8k16(d, a, b[0], b[1]);
}

// Warp-level `m16n8k16` FP16 MMA accumulating into F32 registers on SM80+.
__device__ __forceinline__ void mma_f16_m16n8k16(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Scalar-A overload for `mma_f16_m16n8k16`.
__device__ __forceinline__ void mma_f16_m16n8k16(
    float (&d)[4],
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
    const uint32_t a[4] = {a0, a1, a2, a3};
    mma_f16_m16n8k16(d, a, b0, b1);
}

// Warp-level `m16n8k32` FP8 E4M3 MMA accumulating into F32 registers on SM89+.
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float (&d)[4],
    const uint32_t (&a)[4],
    uint32_t b0,
    uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

// Scalar-reference overload for `mma_fp8_m16n8k32`.
__device__ __forceinline__ void mma_fp8_m16n8k32(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
    float d[4] = {d0, d1, d2, d3};
    const uint32_t a[4] = {a0, a1, a2, a3};
    mma_fp8_m16n8k32(d, a, b0, b1);
    d0 = d[0];
    d1 = d[1];
    d2 = d[2];
    d3 = d[3];
}

// Fence shared-memory async-proxy writes before issuing SM90a WGMMA instructions.
__device__ __forceinline__ void wgmma_fence() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

// Commit prior SM90a WGMMA operations into a group.
__device__ __forceinline__ void wgmma_commit() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
#endif
}

// Wait until at most `N` committed SM90a WGMMA groups remain in flight.
template <int N>
__device__ __forceinline__ void wgmma_wait() {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory");
#endif
}

// Warpgroup-level `m64n64k16` BF16 SS WGMMA accumulating into F32 registers on SM90a.
template <int ScaleD>
__device__ __forceinline__ void wgmma_bf16_ss(float d[32], uint64_t desc_a, uint64_t desc_b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "%32, %33, p, 1, 1, 0, 0;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
          "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b), "r"(ScaleD));
#else
    (void)d;
    (void)desc_a;
    (void)desc_b;
#endif
}

// Warpgroup-level `m64n64k16` BF16 RS (MN-major B) WGMMA accumulating into F32 registers on SM90a.
template <int ScaleD>
__device__ __forceinline__ void wgmma_bf16_rs_mn(
    float d[32],
    const uint32_t a[4],
    uint64_t desc_b) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    asm volatile(
        "{\n"
        ".reg .pred p;\n"
        "setp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,  %1,  %2,  %3,  %4,  %5,  %6,  %7,  "
        " %8,  %9,  %10, %11, %12, %13, %14, %15, "
        " %16, %17, %18, %19, %20, %21, %22, %23, "
        " %24, %25, %26, %27, %28, %29, %30, %31}, "
        "{%32, %33, %34, %35}, %36, p, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]),
          "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]),
          "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]),
          "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(ScaleD));
#else
    (void)d;
    (void)a;
    (void)desc_b;
#endif
}

}  // namespace infer_cuda
