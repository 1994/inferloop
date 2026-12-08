// Projections: SIMD-row and vectorized GEMV, block-quantized GEMV, tiled and matrix-unit prefill.
// One SIMD group cooperatively reduces a matrix row. All rows reuse resident weights.
kernel void linear(BUFFERS(LinearArgs), THREAD) {
  uint cell=t/lanes;
  if(cell>=p.outputs*s.rows) return;
  uint row=cell/p.outputs+s.first_row, col=cell%p.outputs;
  float sum=0;
  for(uint i=lane;i<p.inputs;i+=lanes) sum+=x[row*p.inputs+i]*weight(w,col*p.inputs+i,1,p.encodings);
  sum=simd_sum(sum);
  if(lane==0) out[cell]=sum;
}
// Vectorized projection. Each SIMD group computes GEMV_OUTPUTS (host-defined) adjacent outputs
// for R consecutive token rows; lanes read four consecutive inputs at a time and reuse each weight
// vector across the R rows. Every (row, output) accumulates the same fma sequence for any R, so a
// decode step (R = 1) and a prefill chunk (R = GEMV_ROWS) produce bit-identical rows. Requires
// inputs % 4 == 0 so every row starts 16-byte aligned for activations and weights.
struct F32Weights {
  static float4 load(device const float* data, uint at) { return *reinterpret_cast<device const float4*>(data+at); }
};
struct Bf16Weights {
  static float4 load(device const float* data, uint at) {
    ushort4 u=*reinterpret_cast<device const ushort4*>(reinterpret_cast<device const ushort*>(data)+at);
    return float4(as_type<float>(uint(u.x)<<16), as_type<float>(uint(u.y)<<16),
                  as_type<float>(uint(u.z)<<16), as_type<float>(uint(u.w)<<16));
  }
};
struct F16Weights {
  static float4 load(device const float* data, uint at) {
    return float4(*reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(data)+at));
  }
};
inline float accumulate4(float sum, float4 a, float4 b) {
  return fma(a.w,b.w,fma(a.z,b.z,fma(a.y,b.y,fma(a.x,b.x,sum))));
}
template<typename W, uint R>
kernel void linear_vector(BUFFERS(LinearArgs), GROUP) {
  uint per_group=sgs*GEMV_OUTPUTS, groups_per_block=(p.outputs+per_group-1)/per_group;
  uint first=(group/groups_per_block)*R, column=(group%groups_per_block)*per_group+sg*GEMV_OUTPUTS;
  float sums[R][GEMV_OUTPUTS]={};
  for(uint k=lane*4;k<p.inputs;k+=128) {
    float4 weights[GEMV_OUTPUTS];
    for(uint o=0;o<GEMV_OUTPUTS;o++) weights[o]=column+o<p.outputs ? W::load(w,(column+o)*p.inputs+k) : float4(0.0f);
    for(uint r=0;r<R;r++) {
      if(first+r>=s.rows) break;
      float4 a=*reinterpret_cast<device const float4*>(x+(first+r+s.first_row)*p.inputs+k);
      for(uint o=0;o<GEMV_OUTPUTS;o++) sums[r][o]=accumulate4(sums[r][o],a,weights[o]);
    }
  }
  for(uint r=0;r<R;r++) {
    for(uint o=0;o<GEMV_OUTPUTS;o++) {
      float sum=simd_sum(sums[r][o]);
      if(lane==0 && first+r<s.rows && column+o<p.outputs) out[(first+r)*p.outputs+column+o]=sum;
    }
  }
}
template [[host_name("linear_vector_f32")]] kernel void linear_vector<F32Weights,1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_vector_bf16")]] kernel void linear_vector<Bf16Weights,1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_vector_f16")]] kernel void linear_vector<F16Weights,1>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_f32")]] kernel void linear_vector<F32Weights,GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_bf16")]] kernel void linear_vector<Bf16Weights,GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
template [[host_name("linear_rows_f16")]] kernel void linear_vector<F16Weights,GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
// Grouped-integer projection: each SIMD group computes GEMV_OUTPUTS adjacent outputs for R token
// rows. Lanes take 32-value row chunks. Multi-row groups take their outputs BLOCK_PASS at a time
// (host-defined): resolve each output's chunk scales once, walk the chunk in 8-value pieces, decode
// the piece for the pass's outputs, then load each row's activations once and apply them to all of
// them, so activation reads scale with R * GEMV_OUTPUTS / BLOCK_PASS rather than R * GEMV_OUTPUTS. The per-(row, output) fma sequence is the same
// for every R, so decode (R = 1) and prefill (R = GEMV_ROWS) rows are bit-identical. Requires
// inputs % Q::values() == 0.
template<typename Q, uint R>
kernel void linear_grouped(BUFFERS(LinearArgs), GROUP) {
  uint per_group=sgs*GEMV_OUTPUTS, groups_per_block=(p.outputs+per_group-1)/per_group;
  uint first=(group/groups_per_block)*R, column=(group%groups_per_block)*per_group+sg*GEMV_OUTPUTS;
  uint row_bytes=(p.inputs/Q::values())*Q::bytes();
  device const uchar* matrix=reinterpret_cast<device const uchar*>(w);
  float sums[R][GEMV_OUTPUTS]={};
  // One row has no activation to share: decode each output's chunk whole, with fewer live
  // registers. The fma sequence per (row, output) matches the multi-row walk below.
  if(R==1) {
    if(first>=s.rows) return;
    for(uint chunk=lane;chunk<p.inputs/32;chunk+=32) {
      device const float4* a=reinterpret_cast<device const float4*>(x+(first+s.first_row)*p.inputs+chunk*32);
      for(uint o=0;o<GEMV_OUTPUTS;o++) {
        if(column+o>=p.outputs) break;
        float values[32];
        Q::decode(matrix+(column+o)*row_bytes, chunk, values);
        float sum=sums[0][o];
        for(uint v=0;v<8;v++) sum=accumulate4(sum,a[v],float4(values[4*v],values[4*v+1],values[4*v+2],values[4*v+3]));
        sums[0][o]=sum;
      }
    }
  } else for(uint pass=0;pass<GEMV_OUTPUTS;pass+=BLOCK_PASS) {
    float part[R][BLOCK_PASS]={};
    for(uint chunk=lane;chunk<p.inputs/32;chunk+=32) {
      typename Q::Span spans[BLOCK_PASS];
      // Outputs past the edge decode the last row; their sums are never stored.
      for(uint o=0;o<BLOCK_PASS;o++) spans[o]=Q::span(matrix+min(column+pass+o,p.outputs-1)*row_bytes, chunk);
      for(uint piece=0;piece<32;piece+=8) {
        float values[BLOCK_PASS][8];
        for(uint o=0;o<BLOCK_PASS;o++) spans[o].decode(piece, 8, values[o]);
        for(uint r=0;r<R;r++) {
          if(first+r>=s.rows) break;
          device const float4* a=reinterpret_cast<device const float4*>(x+(first+r+s.first_row)*p.inputs+chunk*32+piece);
          float4 low=a[0], high=a[1];
          for(uint o=0;o<BLOCK_PASS;o++) {
            float sum=accumulate4(part[r][o],low,float4(values[o][0],values[o][1],values[o][2],values[o][3]));
            part[r][o]=accumulate4(sum,high,float4(values[o][4],values[o][5],values[o][6],values[o][7]));
          }
        }
      }
    }
    for(uint r=0;r<R;r++) for(uint o=0;o<BLOCK_PASS;o++) sums[r][pass+o]=part[r][o];
  }
  for(uint r=0;r<R;r++) {
    for(uint o=0;o<GEMV_OUTPUTS;o++) {
      float sum=simd_sum(sums[r][o]);
      if(lane==0 && first+r<s.rows && column+o<p.outputs) out[(first+r)*p.outputs+column+o]=sum;
    }
  }
}
#define GROUPED(NAME, TYPE) \
template [[host_name("linear_grouped_" NAME)]] kernel void linear_grouped<TYPE,1>(BUFFERS(LinearArgs), GROUP); \
template [[host_name("linear_grouped_rows_" NAME)]] kernel void linear_grouped<TYPE,GEMV_ROWS>(BUFFERS(LinearArgs), GROUP);
GROUPED("q4_0", Q4_0Blocks)
GROUPED("q4_1", Q4_1Blocks)
GROUPED("q5_0", Q5_0Blocks)
GROUPED("q5_1", Q5_1Blocks)
GROUPED("q8_0", Q8_0Blocks)
GROUPED("q4_k", Q4_KBlocks)
GROUPED("q5_k", Q5_KBlocks)
GROUPED("q6_k", Q6_KBlocks)
GROUPED("iq4_nl", IQ4_NLBlocks)
GROUPED("iq4_xs", IQ4_XSBlocks)
GROUPED("affine4g32", Affine4G32Blocks)
GROUPED("affine4g64", Affine4G64Blocks)
GROUPED("affine4g128", Affine4G128Blocks)
GROUPED("affine8g32", Affine8G32Blocks)
GROUPED("affine8g64", Affine8G64Blocks)
GROUPED("affine8g128", Affine8G128Blocks)
// Matrix-unit projection for prefill: C[token][output] = sum_k X[token][k] * W[output][k].
// A 128-thread threadgroup computes MMA_OUTPUTS outputs x MMA_TOKENS tokens per MMA_DEPTH-wide K
// step; each SIMD group owns a 32-output x 16-token quadrant as 4 x 2 accumulators of 8 x 8.
// Weights decode to F32 in threadgroup memory (dense element-wise, grouped one 32-value chunk per
// thread), activations stage alongside, and accumulation stays F32. Requires inputs % 32 == 0.
struct DenseF32 { static void stage(device const float* w, uint row, uint k, uint inputs, threadgroup float* out) {
  device const float4* src=reinterpret_cast<device const float4*>(w+row*inputs+k);
  for(uint v=0;v<4;v++) { float4 x=src[v]; out[4*v]=x.x; out[4*v+1]=x.y; out[4*v+2]=x.z; out[4*v+3]=x.w; } } };
struct DenseBf16 { static void stage(device const float* w, uint row, uint k, uint inputs, threadgroup float* out) {
  device const ushort4* src=reinterpret_cast<device const ushort4*>(reinterpret_cast<device const ushort*>(w)+row*inputs+k);
  for(uint v=0;v<4;v++) { ushort4 u=src[v];
    out[4*v]=as_type<float>(uint(u.x)<<16); out[4*v+1]=as_type<float>(uint(u.y)<<16);
    out[4*v+2]=as_type<float>(uint(u.z)<<16); out[4*v+3]=as_type<float>(uint(u.w)<<16); } } };
struct DenseF16 { static void stage(device const float* w, uint row, uint k, uint inputs, threadgroup float* out) {
  device const half4* src=reinterpret_cast<device const half4*>(reinterpret_cast<device const half*>(w)+row*inputs+k);
  for(uint v=0;v<4;v++) { float4 x=float4(src[v]); out[4*v]=x.x; out[4*v+1]=x.y; out[4*v+2]=x.z; out[4*v+3]=x.w; } } };
// Dense formats stage 16 values per thread (two threads per row); grouped formats decode one
// 32-value chunk per thread (one thread per row, half the threadgroup idle while staging).
template<typename Q> struct GroupedStage { static void stage(device const float* w, uint row, uint k, uint inputs, threadgroup float* out) {
  float values[32];
  Q::decode(reinterpret_cast<device const uchar*>(w)+row*(inputs/Q::values())*Q::bytes(), k/32, values);
  for(uint i=0;i<32;i++) out[i]=values[i]; } };
template<typename S, bool GROUPED>
kernel void linear_matrix(BUFFERS(LinearArgs), uint2 tile [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float weights[MMA_OUTPUTS*MMA_DEPTH];
  threadgroup float staged[MMA_TOKENS*MMA_DEPTH];
  uint output0=tile.x*MMA_OUTPUTS, token0=tile.y*MMA_TOKENS;
  uint quadrant_outputs=(sg%2)*32, quadrant_tokens=(sg/2)*16;
  simdgroup_float8x8 acc[4][2];
  for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) acc[i][j]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
  for(uint k0=0;k0<p.inputs;k0+=MMA_DEPTH) {
    if(GROUPED) {
      if(tid<MMA_OUTPUTS) {
        uint row=output0+tid;
        if(row<p.outputs) S::stage(w,row,k0,p.inputs,weights+tid*MMA_DEPTH);
        else for(uint i=0;i<MMA_DEPTH;i++) weights[tid*MMA_DEPTH+i]=0.0f;
      }
    } else {
      uint row=output0+tid/2, part=(tid%2)*16;
      if(row<p.outputs) S::stage(w,row,k0+part,p.inputs,weights+(tid/2)*MMA_DEPTH+part);
      else for(uint i=0;i<16;i++) weights[(tid/2)*MMA_DEPTH+part+i]=0.0f;
    }
    {
      uint token=token0+tid/4, part=(tid%4)*8;
      for(uint i=0;i<8;i++)
        staged[(tid/4)*MMA_DEPTH+part+i]=token<s.rows ? x[(token+s.first_row)*p.inputs+k0+part+i] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<MMA_DEPTH;k+=8) {
      simdgroup_float8x8 a[4], b[2];
      for(uint i=0;i<4;i++) simdgroup_load(a[i], weights+(quadrant_outputs+8*i)*MMA_DEPTH+k, MMA_DEPTH);
      for(uint j=0;j<2;j++) simdgroup_load(b[j], staged+(quadrant_tokens+8*j)*MMA_DEPTH+k, MMA_DEPTH, ulong2(0, 0), true);
      for(uint i=0;i<4;i++) for(uint j=0;j<2;j++) simdgroup_multiply_accumulate(acc[i][j],a[i],b[j],acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Stage C^T through the weight tile, then write the in-bounds part.
  threadgroup float* result=weights;
  for(uint i=0;i<4;i++) for(uint j=0;j<2;j++)
    simdgroup_store(acc[i][j], result+(quadrant_tokens+8*j)*MMA_OUTPUTS+quadrant_outputs+8*i, MMA_OUTPUTS, ulong2(0, 0), true);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint i=tid;i<MMA_TOKENS*MMA_OUTPUTS;i+=MMA_THREADS) {
    uint token=token0+i/MMA_OUTPUTS, output=output0+i%MMA_OUTPUTS;
    if(token<s.rows && output<p.outputs) out[token*p.outputs+output]=result[i];
  }
}
#define MATRIX(NAME, STAGE, GROUPED_FLAG) \
template [[host_name("linear_matrix_" NAME)]] kernel void linear_matrix<STAGE,GROUPED_FLAG>(BUFFERS(LinearArgs), uint2, uint, uint);
MATRIX("f32", DenseF32, false)
MATRIX("bf16", DenseBf16, false)
MATRIX("f16", DenseF16, false)
MATRIX("q4_0", GroupedStage<Q4_0Blocks>, true)
MATRIX("q4_1", GroupedStage<Q4_1Blocks>, true)
MATRIX("q5_0", GroupedStage<Q5_0Blocks>, true)
MATRIX("q5_1", GroupedStage<Q5_1Blocks>, true)
MATRIX("q8_0", GroupedStage<Q8_0Blocks>, true)
MATRIX("q4_k", GroupedStage<Q4_KBlocks>, true)
MATRIX("q5_k", GroupedStage<Q5_KBlocks>, true)
MATRIX("q6_k", GroupedStage<Q6_KBlocks>, true)
MATRIX("iq4_nl", GroupedStage<IQ4_NLBlocks>, true)
MATRIX("iq4_xs", GroupedStage<IQ4_XSBlocks>, true)
MATRIX("affine4g32", GroupedStage<Affine4G32Blocks>, true)
MATRIX("affine4g64", GroupedStage<Affine4G64Blocks>, true)
MATRIX("affine4g128", GroupedStage<Affine4G128Blocks>, true)
MATRIX("affine8g32", GroupedStage<Affine8G32Blocks>, true)
MATRIX("affine8g64", GroupedStage<Affine8G64Blocks>, true)
MATRIX("affine8g128", GroupedStage<Affine8G128Blocks>, true)

// 4 token rows x 4 output columns; shared tiles reuse both operands.
// Each SIMD lane preserves the same K-strided accumulation order as decode.
kernel void linear_prefill(BUFFERS(LinearArgs), uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]], uint local [[thread_index_in_threadgroup]]) {
  threadgroup float activations[4*32];
  threadgroup float weights[4*32];
  uint column=group.x*4+local/32, row_start=group.y*4;
  float sums[4]={0,0,0,0};
  for(uint base=0;base<p.inputs;base+=32) {
    uint input_row=row_start+local/32, k=base+local%32;
    activations[local]=input_row<s.rows && k<p.inputs ? x[(input_row+s.first_row)*p.inputs+k] : 0;
    weights[local]=column<p.outputs && k<p.inputs ? weight(w,column*p.inputs+k,1,p.encodings) : 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint row=0;row<4;row++) sums[row]+=activations[row*32+lane]*weights[local];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for(uint row=0;row<4;row++) {
    float sum=simd_sum(sums[row]);
    if(lane==0 && column<p.outputs && row_start+row<s.rows) out[(row_start+row)*p.outputs+column]=sum;
  }
}
