// Block-quantized weight formats shared by the MSL and CUDA C++ kernels; maintained by hand.
//
// Each format decodes exactly as infer_format's reference decoder: a value is
// factor * (code - zero), factor * code - bias, or a grid magnitude times its group scale.
// `span(row, chunk)` resolves one 32-value chunk's block and sub-block scales once;
// `Span::decode(at, n, out)` then fills `n` values from offset `at` of that chunk, so a kernel
// can walk a chunk in pieces without re-reading its scales. Rows are whole blocks, so a row of
// `width` values is width / values() blocks.
//
// `accumulate(row, chunk, a, asum, sum)` adds one 32-value chunk's dot product with the
// activations at `a` (eight float4, summing to `asum`) to `sum`. The default decodes the chunk and
// applies it value by value; low-bit formats override it with a vectorized form that factors the
// chunk's scale and offset out of the sum, because decoding dominates their GEMV cost.
// `preload()` says whether a kernel should hold the chunk's activations in registers: the
// vectorized forms gain from it, while heavier decoders lose occupancy to the extra registers.
//
// Kernels keep their own indexing, launch shape and reductions. Every floating-point operation
// is written once here, so a backend's results depend only on how it compiles these lines.
// Requires infer_codebooks.h first.
#ifndef INFER_FORMATS_H
#define INFER_FORMATS_H
#ifndef INFER_CODEBOOKS_H
#error "include infer_codebooks.h before infer_formats.h"
#endif

#if defined(__METAL_VERSION__)
#define INFER_GLOBAL device
#define INFER_PRIVATE thread
#define INFER_FMT_FN inline
#define INFER_FMT_MEMBER
#elif defined(__CUDACC__)
#include <cuda_fp16.h>
#define INFER_GLOBAL
#define INFER_PRIVATE
#define INFER_FMT_FN static __device__ __forceinline__
#define INFER_FMT_MEMBER __device__ __forceinline__
#else
#error "infer_formats.h supports MSL and CUDA C++"
#endif

namespace infer_formats {

// Platform primitives. Integer helpers are exact on both backends; the floating-point ones
// (`fma4`, `dot4`) are the only places a backend's vector arithmetic enters.
#if defined(__METAL_VERSION__)
INFER_FMT_FN float half_at(INFER_GLOBAL const uchar* p) { return float(*reinterpret_cast<device const half*>(p)); }
INFER_FMT_FN float bits_float(uint bits) { return as_type<float>(bits); }
INFER_FMT_FN float4 f4(float x, float y, float z, float w) { return float4(x, y, z, w); }
INFER_FMT_FN float dot4(float4 a, float4 b) { return metal::dot(a, b); }
INFER_FMT_FN float fma1(float a, float b, float c) { return metal::fma(a, b, c); }
INFER_FMT_FN float scale_pow2(float x, int e) { return metal::ldexp(x, e); }
// Four unsigned or signed bytes of a little-endian word as floats, first byte in x.
INFER_FMT_FN float4 bytes4(uint word) { return float4(as_type<uchar4>(word)); }
INFER_FMT_FN float4 chars4(uint word) { return float4(as_type<char4>(word)); }
// Negates the lanes whose bit is set in the low four bits of `mask`.
INFER_FMT_FN float4 flip4(float4 v, uint mask) { return metal::select(v, -v, (uint4(mask) & uint4(1, 2, 4, 8)) != 0u); }
typedef char sbyte;
#else
typedef unsigned int uint;
typedef unsigned short ushort;
typedef unsigned char uchar;
typedef signed char sbyte;
INFER_FMT_FN float half_at(const uchar* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }
INFER_FMT_FN float bits_float(uint bits) { return __uint_as_float(bits); }
INFER_FMT_FN float4 f4(float x, float y, float z, float w) { return make_float4(x, y, z, w); }
INFER_FMT_FN float dot4(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
INFER_FMT_FN float fma1(float a, float b, float c) { return fmaf(a, b, c); }
INFER_FMT_FN float scale_pow2(float x, int e) { return ldexpf(x, e); }
INFER_FMT_FN float4 bytes4(uint word) {
    return make_float4(float(word & 255u), float((word >> 8) & 255u), float((word >> 16) & 255u), float(word >> 24));
}
INFER_FMT_FN float4 chars4(uint word) {
    return make_float4(float(int((word & 255u) ^ 128u) - 128), float(int(((word >> 8) & 255u) ^ 128u) - 128),
                       float(int(((word >> 16) & 255u) ^ 128u) - 128), float(int((word >> 24) ^ 128u) - 128));
}
INFER_FMT_FN float4 flip4(float4 v, uint mask) {
    return make_float4((mask & 1u) ? -v.x : v.x, (mask & 2u) ? -v.y : v.y, (mask & 4u) ? -v.z : v.z,
                       (mask & 8u) ? -v.w : v.w);
}
#endif

INFER_FMT_FN uint word_at(INFER_GLOBAL const uchar* p) {
    return uint(p[0]) | uint(p[1]) << 8 | uint(p[2]) << 16 | uint(p[3]) << 24;
}
INFER_FMT_FN float accumulate4(float sum, float4 a, float4 b) {
    return fma1(a.w, b.w, fma1(a.z, b.z, fma1(a.y, b.y, fma1(a.x, b.x, sum))));
}

// The whole-chunk and single-value forms every block type derives from its Span.
#define INFER_SPAN_VALUES                                                                              \
    static INFER_FMT_MEMBER void decode(INFER_GLOBAL const uchar* row, uint chunk, INFER_PRIVATE float* out) { \
        span(row, chunk).decode(0, 32, out);                                                           \
    }                                                                                                  \
    static INFER_FMT_MEMBER float value(INFER_GLOBAL const uchar* row, uint at) {                      \
        float v;                                                                                       \
        span(row, at / 32).decode(at % 32, 1, &v);                                                     \
        return v;                                                                                      \
    }
#define INFER_SPAN_ACCUMULATE(PRELOAD)                                                                 \
    static constexpr INFER_FMT_MEMBER bool preload() { return PRELOAD; }                               \
    template <typename A>                                                                              \
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) { \
        float values[32];                                                                              \
        decode(row, chunk, values);                                                                    \
        for (uint q = 0; q < 8; q++)                                                                   \
            sum = accumulate4(sum, a[q], f4(values[4 * q], values[4 * q + 1], values[4 * q + 2], values[4 * q + 3])); \
        return sum;                                                                                    \
    }
#define INFER_SPAN_FORMS INFER_SPAN_VALUES INFER_SPAN_ACCUMULATE(false)
// Light decoders whose GEMV also gains from register-held activations.
#define INFER_SPAN_FORMS_PRELOAD INFER_SPAN_VALUES INFER_SPAN_ACCUMULATE(true)

struct Q4_0Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 18; }
    struct Span {
        INFER_GLOBAL const uchar* b;
        float d;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, byte = b[2 + v % 16];
                out[i] = d * float(int(v < 16 ? byte & 15 : byte >> 4) - 8);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 18;
        return {b, half_at(b)};
    }
    INFER_SPAN_FORMS_PRELOAD
};
struct Q4_1Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 20; }
    struct Span {
        INFER_GLOBAL const uchar* b;
        float d, bias;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, byte = b[4 + v % 16];
                out[i] = d * float(v < 16 ? byte & 15 : byte >> 4) - bias;
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 20;
        return {b, half_at(b), -half_at(b + 2)};
    }
    INFER_SPAN_FORMS_PRELOAD
};
struct Q5_0Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 22; }
    struct Span {
        INFER_GLOBAL const uchar* b;
        float d;
        uint high;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, byte = b[6 + v % 16];
                out[i] = d * float(int((v < 16 ? byte & 15 : byte >> 4) | ((high >> v) & 1) << 4) - 16);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 22;
        return {b, half_at(b), word_at(b + 2)};
    }
    INFER_SPAN_FORMS_PRELOAD
};
struct Q5_1Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 24; }
    struct Span {
        INFER_GLOBAL const uchar* b;
        float d, bias;
        uint high;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, byte = b[8 + v % 16];
                out[i] = d * float((v < 16 ? byte & 15 : byte >> 4) | ((high >> v) & 1) << 4) - bias;
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 24;
        return {b, half_at(b), -half_at(b + 2), word_at(b + 4)};
    }
    INFER_SPAN_FORMS_PRELOAD
};
struct Q8_0Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 34; }
    struct Span {
        INFER_GLOBAL const sbyte* q;
        float d;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) out[i] = d * float(q[at + i]);
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 34;
        return {reinterpret_cast<INFER_GLOBAL const sbyte*>(b + 2), half_at(b)};
    }
    INFER_SPAN_FORMS
};
// The 6-bit scale and minimum of k-quant group j from the packed 12-byte table.
INFER_FMT_FN void k_scale_min(INFER_GLOBAL const uchar* s, uint j, INFER_PRIVATE uint& scale, INFER_PRIVATE uint& minimum) {
    if (j < 4) {
        scale = s[j] & 63;
        minimum = s[j + 4] & 63;
    } else {
        scale = (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
        minimum = (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    }
}
// Q4_K and Q5_K: chunk `sub` of a 256-value block takes the low (even sub) or high nibble of 32
// code bytes, Q5_K adds bit `sub` of 32 high-bit bytes.
template <bool FIFTH>
struct KBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return FIFTH ? 176 : 144; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        INFER_GLOBAL const uchar* high;
        float factor, bias;
        uint sub;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = at; i < at + n; i++) {
                uint code = sub % 2 == 0 ? q[i] & 15 : q[i] >> 4;
                if (FIFTH) code |= ((high[i] >> sub) & 1) << 4;
                out[i - at] = factor * float(code) - bias;
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        uint sub = chunk % 8;
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * bytes();
        uint scale, minimum;
        k_scale_min(b + 4, sub, scale, minimum);
        return {b + (FIFTH ? 48 : 16) + (sub / 2) * 32, b + 16, half_at(b) * float(scale), half_at(b + 2) * float(minimum), sub};
    }
    INFER_SPAN_FORMS
};
typedef KBlocks<false> Q4_KBlocks;
typedef KBlocks<true> Q5_KBlocks;
struct Q6_KBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 210; }
    struct Span {
        INFER_GLOBAL const uchar* low;
        INFER_GLOBAL const uchar* high;
        INFER_GLOBAL const sbyte* scales;
        float d;
        uint part;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            // Whole aligned pairs read both bytes of low and high as one 16-bit load each (the block
            // keeps every field at an even offset); the arithmetic per value is unchanged.
            if ((at | n) % 2 == 0) {
                INFER_GLOBAL const ushort* low2 = reinterpret_cast<INFER_GLOBAL const ushort*>(low);
                INFER_GLOBAL const ushort* high2 = reinterpret_cast<INFER_GLOBAL const ushort*>(high);
                uint shift = part < 2 ? 0 : 4, hshift = 2 * part;
                for (uint i = at; i < at + n; i += 2) {
                    uint l = low2[i / 2], h = high2[i / 2];
                    float scale = d * float(scales[i / 16]);
                    uint c0 = ((l >> shift) & 15) | ((h >> hshift) & 3) << 4;
                    uint c1 = ((l >> (8 + shift)) & 15) | ((h >> (8 + hshift)) & 3) << 4;
                    out[i - at] = scale * float(int(c0) - 32);
                    out[i - at + 1] = scale * float(int(c1) - 32);
                }
                return;
            }
            for (uint i = at; i < at + n; i++) {
                uint code = (part < 2 ? low[i] & 15 : low[i] >> 4) | ((high[i] >> (2 * part)) & 3) << 4;
                out[i - at] = d * float(scales[i / 16]) * float(int(code) - 32);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 210;
        uint sub = chunk % 8, h = sub / 4, part = sub % 4;
        return {b + h * 64 + (part & 1) * 32, b + 128 + h * 32,
                reinterpret_cast<INFER_GLOBAL const sbyte*>(b + 192) + h * 8 + part * 2, half_at(b + 208), part};
    }
    INFER_SPAN_FORMS
};
INFER_TABLE sbyte INFER_KVALUES_IQ4NL[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
struct IQ4_NLBlocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 18; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float d;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint j = at + i;
                uint nibble = j < 16 ? (q[j] & 15) : (q[j - 16] >> 4);
                out[i] = d * float(INFER_KVALUES_IQ4NL[nibble]);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 18;
        return {b + 2, half_at(b)};
    }
    INFER_SPAN_FORMS
};
struct IQ4_XSBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 136; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float dl;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint j = at + i;
                uint nibble = j < 16 ? (q[j] & 15) : (q[j - 16] >> 4);
                out[i] = dl * float(INFER_KVALUES_IQ4NL[nibble]);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 136;
        uint sub = chunk % 8;
        float d = half_at(b);
        uint sh = uint(b[2]) | (uint(b[3]) << 8);
        uint sl = b[4 + sub / 2];
        int ls = int(((sl >> (4 * (sub & 1))) & 15) | (((sh >> (2 * sub)) & 3) << 4));
        return {b + 8 + sub * 16, d * float(ls - 32)};
    }
    INFER_SPAN_FORMS
};
// MLX affine groups, repacked at load as [scale f32][bias f32][SPAN codes of BITS bits, packed
// little-endian as MLX packs them]; a value is fma(scale, code, bias).
template <uint BITS, uint SPAN>
struct AffineBlocks {
    static INFER_FMT_MEMBER uint values() { return SPAN; }
    static INFER_FMT_MEMBER uint bytes() { return 8 + SPAN * BITS / 8; }
    struct Span {
        INFER_GLOBAL const uchar* codes;
        float scale, bias;
        uint sub;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint j = sub + at + i;
                uint code = BITS == 8 ? uint(codes[j]) : (j % 2 == 0 ? codes[j / 2] & 15 : codes[j / 2] >> 4);
                out[i] = fma1(scale, float(code), bias);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        uint first = chunk * 32;
        INFER_GLOBAL const uchar* b = row + (first / SPAN) * bytes();
        return {b + 8, *reinterpret_cast<INFER_GLOBAL const float*>(b), *reinterpret_cast<INFER_GLOBAL const float*>(b + 4),
                first % SPAN};
    }
    INFER_SPAN_FORMS
};
typedef AffineBlocks<4, 32> Affine4G32Blocks;
typedef AffineBlocks<4, 64> Affine4G64Blocks;
typedef AffineBlocks<4, 128> Affine4G128Blocks;
typedef AffineBlocks<8, 32> Affine8G32Blocks;
typedef AffineBlocks<8, 64> Affine8G64Blocks;
typedef AffineBlocks<8, 128> Affine8G128Blocks;
// Codebook formats (infer_codebooks.h): a value is a grid magnitude times its group scale, with
// the sign applied after the product, as ggml rounds it.
INFER_FMT_FN float signed_product(float scale, uint magnitude, bool negative) {
    float value = scale * float(magnitude);
    return negative ? -value : value;
}
INFER_FMT_FN uint grid_byte(infer_u64 entry, uint j) { return uint(entry >> (8 * j)) & 255; }
// Dot product of eight grid magnitudes, signed by `mask`'s eight bits, with two float4.
template <typename A>
INFER_FMT_FN float signed_grid8(infer_u64 entry, uint mask, A a) {
    return dot4(flip4(bytes4(uint(entry)), mask), a[0]) + dot4(flip4(bytes4(uint(entry >> 32)), mask >> 4), a[1]);
}
struct IQ2_XXSBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 66; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        uint signs;
        float db;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, octet = v / 8, j = v % 8;
                uint mask = infer_sign_mask((signs >> (7 * octet)) & 127);
                out[i] = signed_product(db, grid_byte(INFER_IQ2_XXS_GRID[q[octet]], j), (mask >> j) & 1);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 66;
        INFER_GLOBAL const uchar* q = b + 2 + (chunk % 8) * 8;
        uint signs = word_at(q + 4);
        return {q, signs, half_at(b) * (0.5f + float(signs >> 28)) * 0.25f};
    }
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot8 = 0;
        for (uint o = 0; o < 4; o++)
            dot8 += signed_grid8(INFER_IQ2_XXS_GRID[c.q[o]], infer_sign_mask((c.signs >> (7 * o)) & 127), a + 2 * o);
        return fma1(c.db, dot8, sum);
    }
    INFER_SPAN_VALUES
};
// IQ2_XS and IQ2_S scale each 16 values: a 32-value chunk carries two scales.
struct IQ2_XSBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 74; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float db[2];
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, octet = v / 8, j = v % 8;
                uint code = uint(q[2 * octet]) | uint(q[2 * octet + 1]) << 8;
                uint mask = infer_sign_mask(code >> 9);
                out[i] = signed_product(db[octet / 2], grid_byte(INFER_IQ2_XS_GRID[code & 511], j), (mask >> j) & 1);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 74;
        uint sub = chunk % 8, s = b[66 + sub];
        float d = half_at(b);
        return {b + 2 + sub * 8, {d * (0.5f + float(s & 15)) * 0.25f, d * (0.5f + float(s >> 4)) * 0.25f}};
    }
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot8[2] = {0, 0};
        for (uint o = 0; o < 4; o++) {
            uint code = uint(c.q[2 * o]) | uint(c.q[2 * o + 1]) << 8;
            dot8[o / 2] += signed_grid8(INFER_IQ2_XS_GRID[code & 511], infer_sign_mask(code >> 9), a + 2 * o);
        }
        return fma1(c.db[1], dot8[1], fma1(c.db[0], dot8[0], sum));
    }
    INFER_SPAN_VALUES
};
struct IQ2_SBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 82; }
    struct Span {
        INFER_GLOBAL const uchar* low;
        INFER_GLOBAL const uchar* signs;
        uint high;
        float db[2];
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, octet = v / 8, j = v % 8;
                uint index = uint(low[octet]) | ((high << (8 - 2 * octet)) & 0x300);
                out[i] = signed_product(db[octet / 2], grid_byte(INFER_IQ2_S_GRID[index], j), (signs[octet] >> j) & 1);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 82;
        uint sub = chunk % 8, s = b[74 + sub];
        float d = half_at(b);
        return {b + 2 + sub * 4, b + 34 + sub * 4, uint(b[66 + sub]),
                {d * (0.5f + float(s & 15)) * 0.25f, d * (0.5f + float(s >> 4)) * 0.25f}};
    }
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot8[2] = {0, 0};
        for (uint o = 0; o < 4; o++) {
            uint index = uint(c.low[o]) | ((c.high << (8 - 2 * o)) & 0x300);
            dot8[o / 2] += signed_grid8(INFER_IQ2_S_GRID[index], c.signs[o], a + 2 * o);
        }
        return fma1(c.db[1], dot8[1], fma1(c.db[0], dot8[0], sum));
    }
    INFER_SPAN_VALUES
};
struct IQ3_XXSBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 98; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        uint signs;
        float db;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, octet = v / 8, j = v % 8;
                uint mask = infer_sign_mask((signs >> (7 * octet)) & 127);
                uint entry = INFER_IQ3_XXS_GRID[q[2 * octet + j / 4]];
                out[i] = signed_product(db, (entry >> (8 * (j % 4))) & 255, (mask >> j) & 1);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 98;
        uint sub = chunk % 8, signs = word_at(b + 66 + 4 * sub);
        return {b + 2 + sub * 8, signs, half_at(b) * (0.5f + float(signs >> 28)) * 0.5f};
    }
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot8 = 0;
        for (uint o = 0; o < 4; o++) {
            uint mask = infer_sign_mask((c.signs >> (7 * o)) & 127);
            dot8 += dot4(flip4(bytes4(INFER_IQ3_XXS_GRID[c.q[2 * o]]), mask), a[2 * o])
                  + dot4(flip4(bytes4(INFER_IQ3_XXS_GRID[c.q[2 * o + 1]]), mask >> 4), a[2 * o + 1]);
        }
        return fma1(c.db, dot8, sum);
    }
    INFER_SPAN_VALUES
};
// IQ1_S: ternary grid values shifted by a signed 1/8 per 32 values, `dl * (grid + delta)`.
struct IQ1_SBlocks {
    static INFER_FMT_MEMBER uint values() { return 256; }
    static INFER_FMT_MEMBER uint bytes() { return 50; }
    struct Span {
        INFER_GLOBAL const uchar* low;
        uint high;
        float dl, delta;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, octet = v / 8, j = v % 8;
                uint index = uint(low[octet]) | ((high >> (3 * octet)) & 7) << 8;
                int value = int(grid_byte(INFER_IQ1_S_GRID[index], j) ^ 128u) - 128;
                out[i] = dl * (float(value) + delta);
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 8) * 50;
        uint sub = chunk % 8;
        uint high = uint(b[34 + 2 * sub]) | uint(b[35 + 2 * sub]) << 8;
        return {b + 2 + sub * 4, high, half_at(b) * float(2 * ((high >> 12) & 7) + 1), (high & 0x8000) != 0 ? -0.125f : 0.125f};
    }
    // dl * sum((grid + delta) * a) = dl * (sum(grid * a) + delta * asum).
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot8 = 0;
        for (uint o = 0; o < 4; o++) {
            infer_u64 entry = INFER_IQ1_S_GRID[uint(c.low[o]) | ((c.high >> (3 * o)) & 7) << 8];
            dot8 += dot4(chars4(uint(entry)), a[2 * o]) + dot4(chars4(uint(entry >> 32)), a[2 * o + 1]);
        }
        return fma1(c.dl, fma1(c.delta, asum, dot8), sum);
    }
    INFER_SPAN_VALUES
};
// FP4 formats store doubled E2M1 values; their scales decode halved, as ggml does.
INFER_FMT_FN float e8m0_half(uint e) { return bits_float(e < 2 ? 0x00200000u << e : (e - 1) << 23); }
INFER_FMT_FN float ue4m3_half(uint x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int exponent = int((x >> 3) & 15);
    float mantissa = float(x & 7);
    float raw = exponent == 0 ? scale_pow2(mantissa, -9) : scale_pow2(1.0f + mantissa / 8.0f, exponent - 7);
    return raw * 0.5f;
}
INFER_FMT_FN float fp4(uint nibble) { return float(INFER_FP4_DOUBLED[nibble]); }
// The low (`high` false) or high nibbles of four consecutive bytes as doubled FP4 values.
INFER_FMT_FN float4 fp4x4(INFER_GLOBAL const uchar* p, bool high) {
    uint shift = high ? 4 : 0;
    return f4(fp4((p[0] >> shift) & 15), fp4((p[1] >> shift) & 15), fp4((p[2] >> shift) & 15), fp4((p[3] >> shift) & 15));
}
struct MXFP4Blocks {
    static INFER_FMT_MEMBER uint values() { return 32; }
    static INFER_FMT_MEMBER uint bytes() { return 17; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float d;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, byte = q[v % 16];
                out[i] = fp4(v < 16 ? byte & 15 : byte >> 4) * d;
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + chunk * 17;
        return {b + 1, e8m0_half(b[0])};
    }
    // Low nibbles hold values 0..15 and high nibbles 16..31.
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot32 = 0;
        for (uint i = 0; i < 4; i++)
            dot32 += dot4(fp4x4(c.q + 4 * i, false), a[i]) + dot4(fp4x4(c.q + 4 * i, true), a[4 + i]);
        return fma1(c.d, dot32, sum);
    }
    INFER_SPAN_VALUES
};
// NVFP4: a 32-value chunk is half of a 64-value block and two of its 16-value scales.
struct NVFP4Blocks {
    static INFER_FMT_MEMBER uint values() { return 64; }
    static INFER_FMT_MEMBER uint bytes() { return 36; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float d[2];
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i, sub = v / 16, j = v % 16, byte = q[sub * 8 + j % 8];
                out[i] = fp4(j < 8 ? byte & 15 : byte >> 4) * d[sub];
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 2) * 36;
        uint half_block = chunk % 2;
        return {b + 4 + half_block * 16, {ue4m3_half(b[2 * half_block]), ue4m3_half(b[2 * half_block + 1])}};
    }
    // Each 16-value scale covers eight bytes: low nibbles are its values 0..7, high 8..15.
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        for (uint h = 0; h < 2; h++) {
            float dot16 = 0;
            for (uint i = 0; i < 2; i++) {
                INFER_GLOBAL const uchar* p = c.q + 8 * h + 4 * i;
                dot16 += dot4(fp4x4(p, false), a[4 * h + i]) + dot4(fp4x4(p, true), a[4 * h + 2 + i]);
            }
            sum = fma1(c.d[h], dot16, sum);
        }
        return sum;
    }
    INFER_SPAN_VALUES
};
// Q2_0: 2-bit codes for -1..2 with one F16 scale per 64 values.
struct Q2_0Blocks {
    static INFER_FMT_MEMBER uint values() { return 64; }
    static INFER_FMT_MEMBER uint bytes() { return 18; }
    struct Span {
        INFER_GLOBAL const uchar* q;
        float d;
        INFER_FMT_MEMBER void decode(uint at, uint n, INFER_PRIVATE float* out) const {
            for (uint i = 0; i < n; i++) {
                uint v = at + i;
                out[i] = float(int((q[v / 4] >> (2 * (v % 4))) & 3) - 1) * d;
            }
        }
    };
    static INFER_FMT_MEMBER Span span(INFER_GLOBAL const uchar* row, uint chunk) {
        INFER_GLOBAL const uchar* b = row + (chunk / 2) * 18;
        return {b + 2 + (chunk % 2) * 8, half_at(b)};
    }
    // d * sum((code - 1) * a) = d * (sum(code * a) - asum); byte i holds values 4i..4i+3.
    static constexpr INFER_FMT_MEMBER bool preload() { return true; }
    template <typename A>
    static INFER_FMT_MEMBER float accumulate(INFER_GLOBAL const uchar* row, uint chunk, A a, float asum, float sum) {
        Span c = span(row, chunk);
        float dot32 = 0;
        for (uint i = 0; i < 8; i++) {
            uint q = c.q[i];
            dot32 += dot4(f4(float(q & 3u), float((q >> 2) & 3u), float((q >> 4) & 3u), float((q >> 6) & 3u)), a[i]);
        }
        return fma1(c.d, dot32 - asum, sum);
    }
    INFER_SPAN_VALUES
};

}  // namespace infer_formats

#endif
