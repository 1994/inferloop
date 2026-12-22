// Compiled after the generated kernel ABI header (infer_abi.h), which declares the parameter
// blocks, binding slots and encoding codes used below, and the shared element math
// (infer_math.h).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The device address of one run's recurrent state; recurrent kernels bind one per run.
struct StateRef {
    device float* data;
};

// The device address of one source activation a kernel reaches through an address table.
struct SourceRef {
    device const float* data;
};

#define BUFFERS(ARGS) \
    device const float* x [[buffer(INFER_BIND_INPUT0)]], \
    device const float* w [[buffer(INFER_BIND_INPUT1)]], \
    device const float* v [[buffer(INFER_BIND_INPUT2)]], \
    device const float* z [[buffer(INFER_BIND_INPUT3)]], \
    device const float* bias [[buffer(INFER_BIND_INPUT4)]], \
    device const float* u [[buffer(INFER_BIND_INPUT5)]], \
    device float* state [[buffer(INFER_BIND_STATE)]], \
    device float* out [[buffer(INFER_BIND_OUTPUT)]], \
    constant ARGS& p [[buffer(INFER_BIND_ARGS)]], \
    constant RowSpan& s [[buffer(INFER_BIND_SPAN)]], \
    device const uint* page_table [[buffer(INFER_BIND_PAGE_TABLE)]], \
    device const RowInfo* row_info [[buffer(INFER_BIND_ROWS)]], \
    device const RunInfo* runs [[buffer(INFER_BIND_RUNS)]]

#define RECURRENT(ARGS) \
    device const float* x [[buffer(INFER_BIND_INPUT0)]], \
    device const float* w [[buffer(INFER_BIND_INPUT1)]], \
    device const float* v [[buffer(INFER_BIND_INPUT2)]], \
    device const float* z [[buffer(INFER_BIND_INPUT3)]], \
    device const float* bias [[buffer(INFER_BIND_INPUT4)]], \
    device const float* u [[buffer(INFER_BIND_INPUT5)]], \
    device const StateRef* states [[buffer(INFER_BIND_STATE)]], \
    device float* out [[buffer(INFER_BIND_OUTPUT)]], \
    constant ARGS& p [[buffer(INFER_BIND_ARGS)]], \
    constant RowSpan& s [[buffer(INFER_BIND_SPAN)]], \
    device const uint* page_table [[buffer(INFER_BIND_PAGE_TABLE)]], \
    device const RowInfo* row_info [[buffer(INFER_BIND_ROWS)]], \
    device const RunInfo* runs [[buffer(INFER_BIND_RUNS)]]

#define THREAD \
    uint t [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint lanes [[threads_per_simdgroup]]

#define GROUP \
    uint group [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint threads [[threads_per_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], \
    uint sgs [[simdgroups_per_threadgroup]]

// Exact zero-extension from BF16 raw bits to F32.
inline float bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

// Exact zero-extension of four packed BF16 raw values to F32.
inline float4 bf16x4_to_f32x4(ushort4 bits) {
    return float4(
        bf16_to_f32(bits.x),
        bf16_to_f32(bits.y),
        bf16_to_f32(bits.z),
        bf16_to_f32(bits.w));
}

inline float weight(device const float* data, uint at, uint input, uint encodings) {
    uint format = (encodings >> (input * INFER_ENCODING_BITS)) & INFER_ENCODING_MASK;
    if (format == INFER_ENCODING_BF16) {
        return bf16_to_f32(reinterpret_cast<device const ushort*>(data)[at]);
    }
    if (format == INFER_ENCODING_F16) {
        return float(reinterpret_cast<device const half*>(data)[at]);
    }
    return data[at];
}

inline float4 weight4(device const float* data, uint at, uint input, uint encodings) {
    uint format = (encodings >> (input * INFER_ENCODING_BITS)) & INFER_ENCODING_MASK;
    if (format == INFER_ENCODING_BF16) {
        device const ushort* raw = reinterpret_cast<device const ushort*>(data) + at;
        return bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(raw));
    }
    if (format == INFER_ENCODING_F16) {
        device const half* raw = reinterpret_cast<device const half*>(data) + at;
        return float4(*reinterpret_cast<device const half4*>(raw));
    }
    return *reinterpret_cast<device const float4*>(data + at);
}

// MAX_SIMDGROUPS (host-defined) bounds the SIMD groups of any group kernel's threadgroup.
// Sum over the whole threadgroup; every thread must call it and receives the total.
inline float group_sum(float value, threadgroup float* partials, uint sg, uint lane, uint sgs) {
    value = simd_sum(value);
    if (lane == 0) {
        partials[sg] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < sgs ? partials[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float activate(uint function, float value) {
    return function == INFER_UNARY_SILU ? infer_silu(value)
        : function == INFER_UNARY_GELU_TANH ? infer_gelu_tanh(value)
        : function == INFER_UNARY_GELU_ERF ? infer_gelu_erf(value)
        : infer_sigmoid(value);
}
