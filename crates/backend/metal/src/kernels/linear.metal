// Projections: SIMD-row and vectorized GEMV, block-quantized GEMV, tiled and matrix-unit prefill.

// One SIMD group cooperatively reduces a matrix row. All rows reuse resident weights.
kernel void linear(BUFFERS(LinearArgs), THREAD) {
    uint cell = t / lanes;
    if (cell >= p.outputs * s.rows) {
        return;
    }
    uint row = cell / p.outputs + s.first_row;
    uint col = cell % p.outputs;
    float sum = 0;
    for (uint i = lane; i < p.inputs; i += lanes) {
        sum += x[row * p.inputs + i] * weight(w, col * p.inputs + i, 1, p.encodings);
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        out[cell] = sum;
    }
}

// Vectorized projection. Each SIMD group computes GEMV_OUTPUTS (host-defined) adjacent outputs
// for R consecutive token rows; lanes read four consecutive inputs at a time and reuse each weight
// vector across the R rows. Every (row, output) accumulates the same fma sequence for any R, so a
// decode step (R = 1) and a prefill chunk (R = GEMV_ROWS) produce bit-identical rows. Requires
// inputs % 4 == 0 so every row starts 16-byte aligned for activations and weights.
struct F32Weights {
    static float4 load(device const float* data, uint at) {
        return *reinterpret_cast<device const float4*>(data + at);
    }
};

struct Bf16Weights {
    static float4 load(device const float* data, uint at) {
        device const ushort* raw = reinterpret_cast<device const ushort*>(data) + at;
        return bf16x4_to_f32x4(*reinterpret_cast<device const ushort4*>(raw));
    }
};

struct F16Weights {
    static float4 load(device const float* data, uint at) {
        device const half* raw = reinterpret_cast<device const half*>(data) + at;
        return float4(*reinterpret_cast<device const half4*>(raw));
    }
};

template <typename W, uint R>
kernel void linear_vector(BUFFERS(LinearArgs), GROUP) {
    uint per_group = sgs * GEMV_OUTPUTS;
    uint groups_per_block = (p.outputs + per_group - 1) / per_group;
    uint first = (group / groups_per_block) * R;
    uint column = (group % groups_per_block) * per_group + sg * GEMV_OUTPUTS;
    float sums[R][GEMV_OUTPUTS] = {};
    for (uint k = lane * 4; k < p.inputs; k += 128) {
        float4 weights[GEMV_OUTPUTS];
        for (uint o = 0; o < GEMV_OUTPUTS; o++) {
            weights[o] = column + o < p.outputs
                ? W::load(w, (column + o) * p.inputs + k)
                : float4(0.0f);
        }
        for (uint r = 0; r < R; r++) {
            if (first + r >= s.rows) {
                break;
            }
            uint x_off = (first + r + s.first_row) * p.inputs + k;
            float4 a = *reinterpret_cast<device const float4*>(x + x_off);
            for (uint o = 0; o < GEMV_OUTPUTS; o++) {
                sums[r][o] = accumulate4(sums[r][o], a, weights[o]);
            }
        }
    }
    for (uint r = 0; r < R; r++) {
        for (uint o = 0; o < GEMV_OUTPUTS; o++) {
            float sum = simd_sum(sums[r][o]);
            if (lane == 0 && first + r < s.rows && column + o < p.outputs) {
                out[(first + r) * p.outputs + column + o] = sum;
            }
        }
    }
}

template [[host_name("linear_vector_f32")]]
kernel void linear_vector<F32Weights, 1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_vector_bf16")]]
kernel void linear_vector<Bf16Weights, 1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_vector_f16")]]
kernel void linear_vector<F16Weights, 1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_f32")]]
kernel void linear_vector<F32Weights, GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_bf16")]]
kernel void linear_vector<Bf16Weights, GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_f16")]]
kernel void linear_vector<F16Weights, GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);

// Grouped-integer projection: each SIMD group computes GEMV_OUTPUTS adjacent outputs for R token
// rows. Lanes take 32-value row chunks. Multi-row groups take their outputs BLOCK_PASS at a time
// (host-defined): resolve each output's chunk scales once, walk the chunk in 8-value pieces,
// decode the piece for the pass's outputs, then load each row's activations once and apply them to
// all of them, so activation reads scale with R * GEMV_OUTPUTS / BLOCK_PASS rather than
// R * GEMV_OUTPUTS. The per-(row, output) fma sequence is the same for every R, so decode (R = 1)
// and prefill (R = GEMV_ROWS) rows are bit-identical. Requires inputs % Q::values() == 0.
template <typename Q, uint R>
kernel void linear_grouped(BUFFERS(LinearArgs), GROUP) {
    uint per_group = sgs * GEMV_OUTPUTS;
    uint groups_per_block = (p.outputs + per_group - 1) / per_group;
    uint first = (group / groups_per_block) * R;
    uint column = (group % groups_per_block) * per_group + sg * GEMV_OUTPUTS;
    uint row_bytes = (p.inputs / Q::values()) * Q::bytes();
    device const uchar* matrix = reinterpret_cast<device const uchar*>(w);
    float sums[R][GEMV_OUTPUTS] = {};
    // One row has no activation to share: decode each output's chunk whole, with fewer live
    // registers. The fma sequence per (row, output) matches the multi-row walk below.
    if (R == 1) {
        if (first >= s.rows) {
            return;
        }
        for (uint chunk = lane; chunk < p.inputs / 32; chunk += 32) {
            uint x_off = (first + s.first_row) * p.inputs + chunk * 32;
            device const float4* a = reinterpret_cast<device const float4*>(x + x_off);
            for (uint o = 0; o < GEMV_OUTPUTS; o++) {
                if (column + o >= p.outputs) {
                    break;
                }
                float values[32];
                Q::decode(matrix + (column + o) * row_bytes, chunk, values);
                float sum = sums[0][o];
                for (uint v = 0; v < 8; v++) {
                    float4 w4 = float4(
                        values[4 * v],
                        values[4 * v + 1],
                        values[4 * v + 2],
                        values[4 * v + 3]);
                    sum = accumulate4(sum, a[v], w4);
                }
                sums[0][o] = sum;
            }
        }
    } else {
        for (uint pass = 0; pass < GEMV_OUTPUTS; pass += BLOCK_PASS) {
            float part[R][BLOCK_PASS] = {};
            for (uint chunk = lane; chunk < p.inputs / 32; chunk += 32) {
                typename Q::Span spans[BLOCK_PASS];
                // Outputs past the edge decode the last row; their sums are never stored.
                for (uint o = 0; o < BLOCK_PASS; o++) {
                    uint out_row = min(column + pass + o, p.outputs - 1);
                    spans[o] = Q::span(matrix + out_row * row_bytes, chunk);
                }
                for (uint piece = 0; piece < 32; piece += 8) {
                    float values[BLOCK_PASS][8];
                    for (uint o = 0; o < BLOCK_PASS; o++) {
                        spans[o].decode(piece, 8, values[o]);
                    }
                    for (uint r = 0; r < R; r++) {
                        if (first + r >= s.rows) {
                            break;
                        }
                        uint x_off = (first + r + s.first_row) * p.inputs + chunk * 32 + piece;
                        device const float4* a = reinterpret_cast<device const float4*>(x + x_off);
                        float4 low = a[0];
                        float4 high = a[1];
                        for (uint o = 0; o < BLOCK_PASS; o++) {
                            float4 w_lo = float4(
                                values[o][0],
                                values[o][1],
                                values[o][2],
                                values[o][3]);
                            float4 w_hi = float4(
                                values[o][4],
                                values[o][5],
                                values[o][6],
                                values[o][7]);
                            float sum = accumulate4(part[r][o], low, w_lo);
                            part[r][o] = accumulate4(sum, high, w_hi);
                        }
                    }
                }
            }
            for (uint r = 0; r < R; r++) {
                for (uint o = 0; o < BLOCK_PASS; o++) {
                    sums[r][pass + o] = part[r][o];
                }
            }
        }
    }
    for (uint r = 0; r < R; r++) {
        for (uint o = 0; o < GEMV_OUTPUTS; o++) {
            float sum = simd_sum(sums[r][o]);
            if (lane == 0 && first + r < s.rows && column + o < p.outputs) {
                out[(first + r) * p.outputs + column + o] = sum;
            }
        }
    }
}

#define GROUPED(NAME, TYPE) \
    template [[host_name("linear_grouped_" NAME)]] \
    kernel void linear_grouped<TYPE, 1>(BUFFERS(LinearArgs), GROUP); \
    template [[host_name("linear_grouped_rows_" NAME)]] \
    kernel void linear_grouped<TYPE, GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
#define GROUPED_FORMAT(NAME, TYPE, CODE) GROUPED(NAME, TYPE)
BLOCK_FORMATS(GROUPED_FORMAT)

// Matrix-unit projection for prefill: C[token][output] = sum_k X[token][k] * W[output][k].
// A 128-thread threadgroup computes MMA_OUTPUTS outputs x MMA_TOKENS tokens per MMA_DEPTH-wide K
// step; each SIMD group owns a 32-output x 16-token quadrant as 4 x 2 accumulators of 8 x 8, or,
// for more rows than one such tile, 32 x 32 as 4 x 4.
// Weights decode into threadgroup memory as the stage's `Tile` type (dense element-wise, grouped
// one 32-value chunk per thread): F32 weights stay F32, every other format rounds to half, as
// llama.cpp's matrix kernels do. Activations stage as F32 and accumulation stays F32.
// Requires inputs % 32 == 0.
struct DenseF32 {
    typedef float Tile;
    static void stage(
        device const float* w,
        uint row,
        uint k,
        uint inputs,
        threadgroup Tile* out) {
        device const float4* src = reinterpret_cast<device const float4*>(w + row * inputs + k);
        for (uint v = 0; v < 4; v++) {
            float4 val = src[v];
            out[4 * v] = Tile(val.x);
            out[4 * v + 1] = Tile(val.y);
            out[4 * v + 2] = Tile(val.z);
            out[4 * v + 3] = Tile(val.w);
        }
    }
};

struct DenseBf16 {
    typedef half Tile;
    static void stage(
        device const float* w,
        uint row,
        uint k,
        uint inputs,
        threadgroup Tile* out) {
        device const ushort* raw = reinterpret_cast<device const ushort*>(w) + row * inputs + k;
        device const ushort4* src = reinterpret_cast<device const ushort4*>(raw);
        for (uint v = 0; v < 4; v++) {
            float4 val = bf16x4_to_f32x4(src[v]);
            out[4 * v] = Tile(val.x);
            out[4 * v + 1] = Tile(val.y);
            out[4 * v + 2] = Tile(val.z);
            out[4 * v + 3] = Tile(val.w);
        }
    }
};

struct DenseF16 {
    typedef half Tile;
    static void stage(
        device const float* w,
        uint row,
        uint k,
        uint inputs,
        threadgroup Tile* out) {
        device const half* raw = reinterpret_cast<device const half*>(w) + row * inputs + k;
        device const half4* src = reinterpret_cast<device const half4*>(raw);
        for (uint v = 0; v < 4; v++) {
            float4 val = float4(src[v]);
            out[4 * v] = Tile(val.x);
            out[4 * v + 1] = Tile(val.y);
            out[4 * v + 2] = Tile(val.z);
            out[4 * v + 3] = Tile(val.w);
        }
    }
};

// Dense formats stage 16 values per thread (two threads per row); grouped formats decode one
// 32-value chunk per thread (one thread per row, half the threadgroup idle while staging).
template <typename Q>
struct GroupedStage {
    typedef half Tile;
    static void stage(
        device const float* w,
        uint row,
        uint k,
        uint inputs,
        threadgroup Tile* out) {
        float values[32];
        device const uchar* base =
            reinterpret_cast<device const uchar*>(w) + row * (inputs / Q::values()) * Q::bytes();
        Q::decode(base, k / 32, values);
        threadgroup half4* staged = reinterpret_cast<threadgroup half4*>(out);
#pragma clang loop unroll(full)
        for (uint i = 0; i < 8; i++) {
            staged[i] = half4(reinterpret_cast<thread const packed_float4*>(values)[i]);
        }
    }
};

// Threadgroup floats one OUTS-wide matrix tile needs: the weight tile (in the stage's `Tile`
// type) followed by the F32 activation tile while multiplying, then the F32 result tile when
// storing. Sharing the space keeps enough threadgroups resident per core to hide latency.
template <typename S>
constexpr uint matrix_scratch(uint outs, uint blocks) {
    uint tokens = MMA_THREADS / SIMD_LANES / (outs / 32) * 8 * blocks;
    uint tiles = outs * MMA_DEPTH * sizeof(typename S::Tile) / sizeof(float) + tokens * MMA_DEPTH;
    uint result = tokens * outs;
    return tiles > result ? tiles : result;
}

// The shared matrix-unit tile: OUTS weight rows `bank_row + output0 ..` (up to `outputs`) times
// the token rows `R` supplies, MMA_DEPTH inputs per step. The four SIMD groups each own 32 outputs
// x 8 BLOCKS tokens: with BLOCKS = 2, OUTS = 64 covers 32 tokens and OUTS = 128 covers 16. More
// tokens share each decoded weight. `R::input(i)` is token
// `i`'s activation row or null past the tile, and `R::store(i, output, value)` writes one result.
template <typename S, bool GROUPED, uint OUTS, uint BLOCKS, typename R>
inline void matrix_tile(
    device const float* w,
    uint bank_row,
    uint output0,
    uint outputs,
    uint inputs,
    thread const R& rows,
    threadgroup float* scratch,
    uint tid,
    uint sg) {
    constexpr uint COLUMNS = OUTS / 32;
    constexpr uint TOKS = MMA_THREADS / SIMD_LANES / COLUMNS * 8 * BLOCKS;
    constexpr uint ROW_THREADS = MMA_THREADS / OUTS;
    constexpr uint ROW_VALUES = MMA_DEPTH / ROW_THREADS;
    constexpr uint TOKEN_THREADS = MMA_THREADS / TOKS;
    constexpr uint TOKEN_VALUES = MMA_DEPTH / TOKEN_THREADS;
    uint quadrant_outputs = (sg % COLUMNS) * 32;
    uint quadrant_tokens = (sg / COLUMNS) * 8 * BLOCKS;
    simdgroup_float8x8 acc[4][BLOCKS];
#pragma clang loop unroll(full)
    for (uint i = 0; i < 4; i++) {
#pragma clang loop unroll(full)
        for (uint j = 0; j < BLOCKS; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    device const float* source = rows.input(tid / TOKEN_THREADS);
    typedef typename S::Tile T;
    threadgroup T* tile = reinterpret_cast<threadgroup T*>(scratch);
    threadgroup float* staged = scratch + OUTS * MMA_DEPTH * sizeof(T) / sizeof(float);
    for (uint k0 = 0; k0 < inputs; k0 += MMA_DEPTH) {
        if (GROUPED) {
            if (tid < OUTS) {
                uint row = output0 + tid;
                if (row < outputs) {
                    S::stage(w, bank_row + row, k0, inputs, tile + tid * MMA_DEPTH);
                } else {
                    for (uint i = 0; i < MMA_DEPTH; i++) {
                        tile[tid * MMA_DEPTH + i] = T(0);
                    }
                }
            }
        } else {
            uint row = output0 + tid / ROW_THREADS;
            uint first = (tid % ROW_THREADS) * ROW_VALUES;
            for (uint part = first; part < first + ROW_VALUES; part += 16) {
                threadgroup T* dst = tile + (tid / ROW_THREADS) * MMA_DEPTH + part;
                if (row < outputs) {
                    S::stage(w, bank_row + row, k0 + part, inputs, dst);
                } else {
                    for (uint i = 0; i < 16; i++) {
                        dst[i] = T(0);
                    }
                }
            }
        }
        uint part = (tid % TOKEN_THREADS) * TOKEN_VALUES;
        threadgroup float4* own =
            reinterpret_cast<threadgroup float4*>(staged + tid / TOKEN_THREADS * MMA_DEPTH + part);
        for (uint i = 0; i < TOKEN_VALUES / 4; i++) {
            own[i] = source
                ? reinterpret_cast<device const float4*>(source + k0 + part)[i]
                : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Unrolled, with one activation matrix live at a time: the compiler then keeps every
        // accumulator in registers.
#pragma clang loop unroll(full)
        for (uint k = 0; k < MMA_DEPTH; k += 8) {
            simdgroup_matrix<T, 8, 8> a[4];
#pragma clang loop unroll(full)
            for (uint i = 0; i < 4; i++) {
                simdgroup_load(a[i], tile + (quadrant_outputs + 8 * i) * MMA_DEPTH + k, MMA_DEPTH);
            }
#pragma clang loop unroll(full)
            for (uint j = 0; j < BLOCKS; j++) {
                simdgroup_float8x8 b;
                threadgroup float* b_ptr = staged + (quadrant_tokens + 8 * j) * MMA_DEPTH + k;
                simdgroup_load(b, b_ptr, MMA_DEPTH, ulong2(0, 0), true);
#pragma clang loop unroll(full)
                for (uint i = 0; i < 4; i++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b, acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Stage C^T through the weight tile, then write the in-bounds part.
    threadgroup float* result = scratch;
    for (uint i = 0; i < 4; i++) {
        for (uint j = 0; j < BLOCKS; j++) {
            threadgroup float* dst =
                result + (quadrant_tokens + 8 * j) * OUTS + quadrant_outputs + 8 * i;
            simdgroup_store(acc[i][j], dst, OUTS, ulong2(0, 0), true);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TOKS * OUTS; i += MMA_THREADS) {
        uint token = i / OUTS;
        uint output = output0 + i % OUTS;
        if (output < outputs && rows.input(token)) {
            rows.store(token, output, result[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Consecutive token rows of a projection pass.
struct PassRows {
    device const float* x;
    device float* out;
    uint first;
    uint rows;
    uint offset;
    uint inputs;
    uint outputs;

    device const float* input(uint i) const {
        return first + i < rows ? x + (first + i + offset) * inputs : nullptr;
    }

    void store(uint i, uint output, float value) const {
        out[(first + i) * outputs + output] = value;
    }
};

template <typename S, bool GROUPED, uint BLOCKS>
kernel void linear_matrix(
    BUFFERS(LinearArgs),
    uint2 tile [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[matrix_scratch<S>(MMA_OUTPUTS, BLOCKS)];
    PassRows rows{x, out, tile.y * 16 * BLOCKS, s.rows, s.first_row, p.inputs, p.outputs};
    matrix_tile<S, GROUPED, MMA_OUTPUTS, BLOCKS>(
        w,
        0,
        tile.x * MMA_OUTPUTS,
        p.outputs,
        p.inputs,
        rows,
        scratch,
        tid,
        sg);
}

#define MATRIX(NAME, STAGE, GROUPED_FLAG) \
    template [[host_name("linear_matrix_" NAME)]] \
    kernel void linear_matrix<STAGE, GROUPED_FLAG, MMA_TOKENS / 16>( \
        BUFFERS(LinearArgs), uint2, uint, uint); \
    template [[host_name("linear_matrix_tall_" NAME)]] \
    kernel void linear_matrix<STAGE, GROUPED_FLAG, MMA_TALL_TOKENS / 16>( \
        BUFFERS(LinearArgs), uint2, uint, uint);
MATRIX("f32", DenseF32, false)
MATRIX("bf16", DenseBf16, false)
MATRIX("f16", DenseF16, false)
#define MATRIX_FORMAT(NAME, TYPE, CODE) MATRIX(NAME, GroupedStage<TYPE>, true)
BLOCK_FORMATS(MATRIX_FORMAT)

// 4 token rows x 4 output columns; shared tiles reuse both operands.
// Each SIMD lane preserves the same K-strided accumulation order as decode.
kernel void linear_prefill(
    BUFFERS(LinearArgs),
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint local [[thread_index_in_threadgroup]]) {
    threadgroup float activations[4 * 32];
    threadgroup float weights[4 * 32];
    uint column = group.x * 4 + local / 32;
    uint row_start = group.y * 4;
    float sums[4] = {0, 0, 0, 0};
    for (uint base = 0; base < p.inputs; base += 32) {
        uint input_row = row_start + local / 32;
        uint k = base + local % 32;
        activations[local] = input_row < s.rows && k < p.inputs
            ? x[(input_row + s.first_row) * p.inputs + k]
            : 0;
        weights[local] = column < p.outputs && k < p.inputs
            ? weight(w, column * p.inputs + k, 1, p.encodings)
            : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = 0; row < 4; row++) {
            sums[row] += activations[row * 32 + lane] * weights[local];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint row = 0; row < 4; row++) {
        float sum = simd_sum(sums[row]);
        if (lane == 0 && column < p.outputs && row_start + row < s.rows) {
            out[(row_start + row) * p.outputs + column] = sum;
        }
    }
}
