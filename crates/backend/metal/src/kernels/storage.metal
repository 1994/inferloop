// Weight storage for Metal kernels: the block decoders live in infer_formats.h (shared with CUDA);
// this file lists the formats Metal instantiates and reads single values of any encoding.
using namespace infer_formats;

// Every block storage Metal executes: kernel-name suffix, decoder and encoding code. Kernel
// families instantiate one entry point per format from this list.
#define BLOCK_FORMATS(X) \
    X("q4_0", Q4_0Blocks, INFER_ENCODING_Q4_0) \
    X("q4_1", Q4_1Blocks, INFER_ENCODING_Q4_1) \
    X("q5_0", Q5_0Blocks, INFER_ENCODING_Q5_0) \
    X("q5_1", Q5_1Blocks, INFER_ENCODING_Q5_1) \
    X("q8_0", Q8_0Blocks, INFER_ENCODING_Q8_0) \
    X("q4_k", Q4_KBlocks, INFER_ENCODING_Q4_K) \
    X("q5_k", Q5_KBlocks, INFER_ENCODING_Q5_K) \
    X("q6_k", Q6_KBlocks, INFER_ENCODING_Q6_K) \
    X("iq2_xxs", IQ2_XXSBlocks, INFER_ENCODING_IQ2_XXS) \
    X("iq2_xs", IQ2_XSBlocks, INFER_ENCODING_IQ2_XS) \
    X("iq3_xxs", IQ3_XXSBlocks, INFER_ENCODING_IQ3_XXS) \
    X("iq1_s", IQ1_SBlocks, INFER_ENCODING_IQ1_S) \
    X("iq4_nl", IQ4_NLBlocks, INFER_ENCODING_IQ4_NL) \
    X("iq2_s", IQ2_SBlocks, INFER_ENCODING_IQ2_S) \
    X("iq4_xs", IQ4_XSBlocks, INFER_ENCODING_IQ4_XS) \
    X("mxfp4", MXFP4Blocks, INFER_ENCODING_MXFP4) \
    X("nvfp4", NVFP4Blocks, INFER_ENCODING_NVFP4) \
    X("q2_0", Q2_0Blocks, INFER_ENCODING_Q2_0) \
    X("affine4g32", Affine4G32Blocks, INFER_ENCODING_AFFINE4G32) \
    X("affine4g64", Affine4G64Blocks, INFER_ENCODING_AFFINE4G64) \
    X("affine4g128", Affine4G128Blocks, INFER_ENCODING_AFFINE4G128) \
    X("affine8g32", Affine8G32Blocks, INFER_ENCODING_AFFINE8G32) \
    X("affine8g64", Affine8G64Blocks, INFER_ENCODING_AFFINE8G64) \
    X("affine8g128", Affine8G128Blocks, INFER_ENCODING_AFFINE8G128)

// The value at (row, col) of a `width`-wide matrix in any storage encoding.
inline float matrix_value(device const float* data, uint row, uint col, uint width, uint encoding) {
    device const uchar* bytes = reinterpret_cast<device const uchar*>(data);
    switch (encoding) {
#define BLOCK_VALUE(NAME, TYPE, CODE) \
    case CODE: { \
        uint row_offset = row * (width / TYPE::values()) * TYPE::bytes(); \
        return TYPE::value(bytes + row_offset, col); \
    }
        BLOCK_FORMATS(BLOCK_VALUE)
#undef BLOCK_VALUE
        default: {
            uint at = row * width + col;
            if (encoding == INFER_ENCODING_BF16) {
                return bf16_to_f32(reinterpret_cast<device const ushort*>(data)[at]);
            }
            if (encoding == INFER_ENCODING_F16) {
                return float(reinterpret_cast<device const half*>(data)[at]);
            }
            return data[at];
        }
    }
}
