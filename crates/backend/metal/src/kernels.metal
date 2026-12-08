// Compiled after the generated kernel ABI header (infer_abi.h), which declares the parameter
// blocks, binding slots and encoding codes used below.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
// The device address of one run's recurrent state; recurrent kernels bind one per run.
struct StateRef { device float* data; };
// The device address of one source activation a kernel reaches through an address table.
struct SourceRef { device const float* data; };
#define BUFFERS(ARGS) device const float* x [[buffer(INFER_BIND_INPUT0)]], \
device const float* w [[buffer(INFER_BIND_INPUT1)]], device const float* v [[buffer(INFER_BIND_INPUT2)]], \
device const float* z [[buffer(INFER_BIND_INPUT3)]], device const float* bias [[buffer(INFER_BIND_INPUT4)]], \
device const float* u [[buffer(INFER_BIND_INPUT5)]], device float* state [[buffer(INFER_BIND_STATE)]], device float* out [[buffer(INFER_BIND_OUTPUT)]], \
constant ARGS& p [[buffer(INFER_BIND_ARGS)]], constant RowSpan& s [[buffer(INFER_BIND_SPAN)]], \
device const uint* page_table [[buffer(INFER_BIND_PAGE_TABLE)]], device const RowInfo* row_info [[buffer(INFER_BIND_ROWS)]], \
device const RunInfo* runs [[buffer(INFER_BIND_RUNS)]]
#define RECURRENT(ARGS) device const float* x [[buffer(INFER_BIND_INPUT0)]], \
device const float* w [[buffer(INFER_BIND_INPUT1)]], device const float* v [[buffer(INFER_BIND_INPUT2)]], \
device const float* z [[buffer(INFER_BIND_INPUT3)]], device const float* bias [[buffer(INFER_BIND_INPUT4)]], \
device const float* u [[buffer(INFER_BIND_INPUT5)]], device const StateRef* states [[buffer(INFER_BIND_STATE)]], device float* out [[buffer(INFER_BIND_OUTPUT)]], \
constant ARGS& p [[buffer(INFER_BIND_ARGS)]], constant RowSpan& s [[buffer(INFER_BIND_SPAN)]], \
device const uint* page_table [[buffer(INFER_BIND_PAGE_TABLE)]], device const RowInfo* row_info [[buffer(INFER_BIND_ROWS)]], \
device const RunInfo* runs [[buffer(INFER_BIND_RUNS)]]
#define THREAD uint t [[thread_position_in_grid]], \
uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]
inline float weight(device const float* data, uint at, uint input, uint encodings) {
  uint format=(encodings>>(input*INFER_ENCODING_BITS))&INFER_ENCODING_MASK;
  if(format==INFER_ENCODING_BF16) return as_type<float>(uint(reinterpret_cast<device const ushort*>(data)[at])<<16);
  if(format==INFER_ENCODING_F16) return float(reinterpret_cast<device const half*>(data)[at]);
  return data[at];
}
#define GROUP uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
uint threads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
uint lane [[thread_index_in_simdgroup]], uint sgs [[simdgroups_per_threadgroup]]
// MAX_SIMDGROUPS (host-defined) bounds the SIMD groups of any group kernel's threadgroup.
// Sum over the whole threadgroup; every thread must call it and receives the total.
inline float group_sum(float value, threadgroup float* partials, uint sg, uint lane, uint sgs) {
  value=simd_sum(value);
  if(lane==0) partials[sg]=value;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total=simd_sum(lane<sgs ? partials[lane] : 0.0f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return total;
}
inline float sig(float x) { return x>=0 ? 1.0f/(1.0f+exp(-x)) : exp(x)/(1.0f+exp(x)); }
inline float sil(float x) { return x*sig(x); }
inline float gelu_tanh(float x) {
  if(x>20.0f) return x;
  if(x<-20.0f) return 0.0f;
  float inner=0.7978845608028654f*(x+0.044715f*x*x*x);
  return 0.5f*x*(1.0f+tanh(inner));
}
inline float activate(uint function, float value) {
  return function==INFER_UNARY_SILU ? sil(value)
       : function==INFER_UNARY_GELU_TANH ? gelu_tanh(value)
       : sig(value);
}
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
// GGML grouped-integer blocks, decoded exactly as infer_format's reference decoder: a value is
// factor * (code - zero) or factor * code - bias. `span(row, chunk)` resolves one 32-value chunk's
// block and sub-block scales once; `Span::decode(at, n, out)` then fills `n` values from offset
// `at` of that chunk, so a kernel can walk a chunk in pieces without re-reading its scales.
// Rows are whole blocks, so a row of `width` values is width / values() blocks.
inline float half_at(device const uchar* p) { return float(*reinterpret_cast<device const half*>(p)); }
inline uint word_at(device const uchar* p) { return uint(p[0])|uint(p[1])<<8|uint(p[2])<<16|uint(p[3])<<24; }
// The whole-chunk and single-value forms every block type derives from its Span.
#define SPAN_FORMS \
  static void decode(device const uchar* row, uint chunk, thread float* out) { span(row,chunk).decode(0,32,out); } \
  static float value(device const uchar* row, uint at) { float v; span(row,at/32).decode(at%32,1,&v); return v; }
struct Q4_0Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 18; }
  struct Span {
    device const uchar* b; float d;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) { uint v=at+i, byte=b[2+v%16]; out[i]=d*float(int(v<16 ? byte&15 : byte>>4)-8); }
    }
  };
  static Span span(device const uchar* row, uint chunk) { device const uchar* b=row+chunk*18; return {b, half_at(b)}; }
  SPAN_FORMS
};
struct Q4_1Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 20; }
  struct Span {
    device const uchar* b; float d, bias;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) { uint v=at+i, byte=b[4+v%16]; out[i]=d*float(v<16 ? byte&15 : byte>>4)-bias; }
    }
  };
  static Span span(device const uchar* row, uint chunk) { device const uchar* b=row+chunk*20; return {b, half_at(b), -half_at(b+2)}; }
  SPAN_FORMS
};
struct Q5_0Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 22; }
  struct Span {
    device const uchar* b; float d; uint high;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, byte=b[6+v%16];
        out[i]=d*float(int((v<16 ? byte&15 : byte>>4)|((high>>v)&1)<<4)-16);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) { device const uchar* b=row+chunk*22; return {b, half_at(b), word_at(b+2)}; }
  SPAN_FORMS
};
struct Q5_1Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 24; }
  struct Span {
    device const uchar* b; float d, bias; uint high;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, byte=b[8+v%16];
        out[i]=d*float((v<16 ? byte&15 : byte>>4)|((high>>v)&1)<<4)-bias;
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+chunk*24; return {b, half_at(b), -half_at(b+2), word_at(b+4)};
  }
  SPAN_FORMS
};
struct Q8_0Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 34; }
  struct Span {
    device const char* q; float d;
    void decode(uint at, uint n, thread float* out) const { for(uint i=0;i<n;i++) out[i]=d*float(q[at+i]); }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+chunk*34; return {reinterpret_cast<device const char*>(b+2), half_at(b)};
  }
  SPAN_FORMS
};
// The 6-bit scale and minimum of k-quant group j from the packed 12-byte table.
inline void k_scale_min(device const uchar* s, uint j, thread uint& scale, thread uint& minimum) {
  if(j<4) { scale=s[j]&63; minimum=s[j+4]&63; }
  else { scale=(s[j+4]&15)|((s[j-4]>>6)<<4); minimum=(s[j+4]>>4)|((s[j]>>6)<<4); }
}
// Q4_K and Q5_K: chunk `sub` of a 256-value block takes the low (even sub) or high nibble of 32
// code bytes, Q5_K adds bit `sub` of 32 high-bit bytes.
template<bool FIFTH>
struct KBlocks {
  static uint values() { return 256; }
  static uint bytes() { return FIFTH ? 176 : 144; }
  struct Span {
    device const uchar* q; device const uchar* high; float factor, bias; uint sub;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=at;i<at+n;i++) {
        uint code=sub%2==0 ? q[i]&15 : q[i]>>4;
        if(FIFTH) code|=((high[i]>>sub)&1)<<4;
        out[i-at]=factor*float(code)-bias;
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    uint sub=chunk%8;
    device const uchar* b=row+(chunk/8)*bytes();
    uint scale, minimum; k_scale_min(b+4, sub, scale, minimum);
    return {b+(FIFTH ? 48 : 16)+(sub/2)*32, b+16, half_at(b)*float(scale), half_at(b+2)*float(minimum), sub};
  }
  SPAN_FORMS
};
typedef KBlocks<false> Q4_KBlocks;
typedef KBlocks<true> Q5_KBlocks;
struct Q6_KBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 210; }
  struct Span {
    device const uchar* low; device const uchar* high; device const char* scales; float d; uint part;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=at;i<at+n;i++) {
        uint code=(part<2 ? low[i]&15 : low[i]>>4)|((high[i]>>(2*part))&3)<<4;
        out[i-at]=d*float(scales[i/16])*float(int(code)-32);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*210; uint sub=chunk%8, h=sub/4, part=sub%4;
    return {b+h*64+(part&1)*32, b+128+h*32,
            reinterpret_cast<device const char*>(b+192)+h*8+part*2, half_at(b+208), part};
  }
  SPAN_FORMS
};
constant char KVALUES_IQ4NL[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
struct IQ4_NLBlocks {
  static uint values() { return 32; }
  static uint bytes() { return 18; }
  struct Span {
    device const uchar* q; float d;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint j=at+i;
        uint nibble=j<16 ? (q[j]&15) : (q[j-16]>>4);
        out[i]=d*float(KVALUES_IQ4NL[nibble]);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+chunk*18;
    return {b+2, half_at(b)};
  }
  SPAN_FORMS
};
struct IQ4_XSBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 136; }
  struct Span {
    device const uchar* q; float dl;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint j=at+i;
        uint nibble=j<16 ? (q[j]&15) : (q[j-16]>>4);
        out[i]=dl*float(KVALUES_IQ4NL[nibble]);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*136;
    uint sub=chunk%8;
    float d=half_at(b);
    ushort sh=ushort(b[2])|(ushort(b[3])<<8);
    uint sl=b[4+sub/2];
    int ls=int(((sl>>(4*(sub&1)))&15)|(((sh>>(2*sub))&3)<<4));
    return {b+8+sub*16, d*float(ls-32)};
  }
  SPAN_FORMS
};
// MLX affine groups, repacked at load as [scale f32][bias f32][SPAN codes of BITS bits, packed
// little-endian as MLX packs them]; a value is fma(scale, code, bias).
template<uint BITS, uint SPAN>
struct AffineBlocks {
  static uint values() { return SPAN; }
  static uint bytes() { return 8+SPAN*BITS/8; }
  struct Span {
    device const uchar* codes; float scale, bias; uint sub;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint j=sub+at+i;
        uint code=BITS==8 ? uint(codes[j]) : (j%2==0 ? codes[j/2]&15 : codes[j/2]>>4);
        out[i]=fma(scale,float(code),bias);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    uint first=chunk*32;
    device const uchar* b=row+(first/SPAN)*bytes();
    return {b+8, *reinterpret_cast<device const float*>(b), *reinterpret_cast<device const float*>(b+4), first%SPAN};
  }
  SPAN_FORMS
};
typedef AffineBlocks<4,32> Affine4G32Blocks;
typedef AffineBlocks<4,64> Affine4G64Blocks;
typedef AffineBlocks<4,128> Affine4G128Blocks;
typedef AffineBlocks<8,32> Affine8G32Blocks;
typedef AffineBlocks<8,64> Affine8G64Blocks;
typedef AffineBlocks<8,128> Affine8G128Blocks;
// The value at (row, col) of a `width`-wide matrix in any storage encoding.
inline float matrix_value(device const float* data, uint row, uint col, uint width, uint encoding) {
  device const uchar* bytes=reinterpret_cast<device const uchar*>(data);
  switch(encoding) {
    case INFER_ENCODING_Q4_0: return Q4_0Blocks::value(bytes+row*(width/32)*18, col);
    case INFER_ENCODING_Q4_1: return Q4_1Blocks::value(bytes+row*(width/32)*20, col);
    case INFER_ENCODING_Q5_0: return Q5_0Blocks::value(bytes+row*(width/32)*22, col);
    case INFER_ENCODING_Q5_1: return Q5_1Blocks::value(bytes+row*(width/32)*24, col);
    case INFER_ENCODING_Q8_0: return Q8_0Blocks::value(bytes+row*(width/32)*34, col);
    case INFER_ENCODING_Q4_K: return Q4_KBlocks::value(bytes+row*(width/256)*144, col);
    case INFER_ENCODING_Q5_K: return Q5_KBlocks::value(bytes+row*(width/256)*176, col);
    case INFER_ENCODING_Q6_K: return Q6_KBlocks::value(bytes+row*(width/256)*210, col);
    case INFER_ENCODING_IQ4_NL: return IQ4_NLBlocks::value(bytes+row*(width/32)*18, col);
    case INFER_ENCODING_IQ4_XS: return IQ4_XSBlocks::value(bytes+row*(width/256)*136, col);
#define AFFINE_VALUE(CODE, TYPE) case CODE: return TYPE::value(bytes+row*(width/TYPE::values())*TYPE::bytes(), col);
    AFFINE_VALUE(INFER_ENCODING_AFFINE4G32, Affine4G32Blocks)
    AFFINE_VALUE(INFER_ENCODING_AFFINE4G64, Affine4G64Blocks)
    AFFINE_VALUE(INFER_ENCODING_AFFINE4G128, Affine4G128Blocks)
    AFFINE_VALUE(INFER_ENCODING_AFFINE8G32, Affine8G32Blocks)
    AFFINE_VALUE(INFER_ENCODING_AFFINE8G64, Affine8G64Blocks)
    AFFINE_VALUE(INFER_ENCODING_AFFINE8G128, Affine8G128Blocks)
    default: {
      uint at=row*width+col;
      if(encoding==INFER_ENCODING_BF16) return as_type<float>(uint(reinterpret_cast<device const ushort*>(data)[at])<<16);
      if(encoding==INFER_ENCODING_F16) return float(reinterpret_cast<device const half*>(data)[at]);
      return data[at];
    }
  }
}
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

// Mixture of experts. Routes hold, per row, `active` expert ids (exact floats) then their
// probabilities; the expert bank is the node's expert matrices concatenated in order, so expert
// `id`'s row `c` is bank row `id * outputs + c` in any storage encoding.
kernel void moe_route(BUFFERS(MoeRouteArgs), THREAD) {
  if(t>=s.rows) return;
  device const float* scores=x+t*p.experts;
  device float* routes=out+t*2*p.active;
  if(p.sigmoid!=0) {
    // Choose by sigmoid(score) + bias in (value desc, id asc) order; weigh by the sigmoid.
    float previous=INFINITY; int previous_id=-1; float chosen=0;
    for(uint k=0;k<p.active;k++) {
      int id=-1; float best=-INFINITY;
      for(uint e=0;e<p.experts;e++) {
        float candidate=sig(scores[e])+weight(w,e,1,p.encodings);
        bool below=candidate<previous || (candidate==previous && int(e)>previous_id);
        if(below && (id<0 || candidate>best)) { id=int(e); best=candidate; }
      }
      float probability=sig(scores[id]);
      routes[k]=float(id); routes[p.active+k]=probability;
      chosen+=probability; previous=best; previous_id=id;
    }
    float denominator=p.normalize!=0 ? chosen+1e-20f : 1.0f;
    for(uint k=0;k<p.active;k++) routes[p.active+k]=routes[p.active+k]/denominator*p.scale;
    return;
  }
  float best=-INFINITY;
  for(uint e=0;e<p.experts;e++) best=max(best,scores[e]);
  float total=0;
  for(uint e=0;e<p.experts;e++) total+=exp(scores[e]-best);
  // Repeated argmax below the previous choice in (score desc, id asc) order.
  float previous=INFINITY; int previous_id=-1; float chosen=0;
  for(uint k=0;k<p.active;k++) {
    int id=-1; float score=-INFINITY;
    for(uint e=0;e<p.experts;e++) {
      float candidate=scores[e];
      bool below=candidate<previous || (candidate==previous && int(e)>previous_id);
      if(below && (id<0 || candidate>score)) { id=int(e); score=candidate; }
    }
    float probability=exp(score-best);
    routes[k]=float(id); routes[p.active+k]=probability;
    chosen+=probability; previous=score; previous_id=id;
  }
  float denominator=p.normalize!=0 ? chosen : total;
  for(uint k=0;k<p.active;k++) routes[p.active+k]/=denominator;
}
// One threadgroup computes GEMV_OUTPUTS outputs per SIMD group for one (row, rank) task.
template<typename W>
kernel void expert_dense(BUFFERS(ExpertLinearArgs), GROUP) {
  uint per_group=sgs*GEMV_OUTPUTS, groups_per_task=(p.outputs+per_group-1)/per_group;
  uint task=group/groups_per_task, row=task/p.active, rank=task%p.active;
  uint column=(group%groups_per_task)*per_group+sg*GEMV_OUTPUTS;
  uint id=uint(w[row*2*p.active+rank]);
  device const float* input=x+row*(p.routed!=0 ? p.active*p.inputs : p.inputs)+(p.routed!=0 ? rank*p.inputs : 0);
  float sums[GEMV_OUTPUTS]={};
  for(uint k=lane*4;k<p.inputs;k+=128) {
    float4 a=*reinterpret_cast<device const float4*>(input+k);
    for(uint o=0;o<GEMV_OUTPUTS;o++) {
      if(column+o<p.outputs) sums[o]=accumulate4(sums[o],a,W::load(v,(id*p.outputs+column+o)*p.inputs+k));
    }
  }
  for(uint o=0;o<GEMV_OUTPUTS;o++) {
    float sum=simd_sum(sums[o]);
    if(lane==0 && column+o<p.outputs) out[task*p.outputs+column+o]=sum;
  }
}
template<typename Q>
kernel void expert_blocks(BUFFERS(ExpertLinearArgs), GROUP) {
  uint per_group=sgs*GEMV_OUTPUTS, groups_per_task=(p.outputs+per_group-1)/per_group;
  uint task=group/groups_per_task, row=task/p.active, rank=task%p.active;
  uint column=(group%groups_per_task)*per_group+sg*GEMV_OUTPUTS;
  uint id=uint(w[row*2*p.active+rank]);
  device const float* input=x+row*(p.routed!=0 ? p.active*p.inputs : p.inputs)+(p.routed!=0 ? rank*p.inputs : 0);
  uint row_bytes=(p.inputs/Q::values())*Q::bytes();
  device const uchar* bank=reinterpret_cast<device const uchar*>(v);
  float sums[GEMV_OUTPUTS]={};
  for(uint chunk=lane;chunk<p.inputs/32;chunk+=32) {
    device const float4* a=reinterpret_cast<device const float4*>(input+chunk*32);
    for(uint o=0;o<GEMV_OUTPUTS;o++) {
      if(column+o>=p.outputs) break;
      float values[32];
      Q::decode(bank+(id*p.outputs+column+o)*row_bytes, chunk, values);
      float sum=sums[o];
      for(uint q=0;q<8;q++) sum=accumulate4(sum,a[q],float4(values[4*q],values[4*q+1],values[4*q+2],values[4*q+3]));
      sums[o]=sum;
    }
  }
  for(uint o=0;o<GEMV_OUTPUTS;o++) {
    float sum=simd_sum(sums[o]);
    if(lane==0 && column+o<p.outputs) out[task*p.outputs+column+o]=sum;
  }
}
#define EXPERT_DENSE(NAME, TYPE) \
template [[host_name("expert_" NAME)]] kernel void expert_dense<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
#define EXPERT_BLOCKS(NAME, TYPE) \
template [[host_name("expert_" NAME)]] kernel void expert_blocks<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
EXPERT_DENSE("f32", F32Weights)
EXPERT_DENSE("bf16", Bf16Weights)
EXPERT_DENSE("f16", F16Weights)
EXPERT_BLOCKS("q4_0", Q4_0Blocks)
EXPERT_BLOCKS("q4_1", Q4_1Blocks)
EXPERT_BLOCKS("q5_0", Q5_0Blocks)
EXPERT_BLOCKS("q5_1", Q5_1Blocks)
EXPERT_BLOCKS("q8_0", Q8_0Blocks)
EXPERT_BLOCKS("q4_k", Q4_KBlocks)
EXPERT_BLOCKS("q5_k", Q5_KBlocks)
EXPERT_BLOCKS("q6_k", Q6_KBlocks)
EXPERT_BLOCKS("iq4_nl", IQ4_NLBlocks)
EXPERT_BLOCKS("iq4_xs", IQ4_XSBlocks)
EXPERT_BLOCKS("affine4g32", Affine4G32Blocks)
EXPERT_BLOCKS("affine4g64", Affine4G64Blocks)
EXPERT_BLOCKS("affine4g128", Affine4G128Blocks)
EXPERT_BLOCKS("affine8g32", Affine8G32Blocks)
EXPERT_BLOCKS("affine8g64", Affine8G64Blocks)
EXPERT_BLOCKS("affine8g128", Affine8G128Blocks)
kernel void moe_combine(BUFFERS(MoeCombineArgs), THREAD) {
  if(t>=p.hidden*s.rows) return;
  uint row=t/p.hidden, i=t%p.hidden;
  float sum=0;
  for(uint k=0;k<p.active;k++) sum+=x[(row*p.active+k)*p.hidden+i]*w[row*2*p.active+p.active+k];
  out[t]=sum;
}
kernel void scale(BUFFERS(ScaleArgs), THREAD) {
  if(t<p.width*s.rows) {
    float factor=p.scalar!=0 ? weight(w,0,1,p.encodings) : weight(w,t/p.width,1,p.encodings);
    out[t]=x[t]*factor;
  }
}
kernel void scale_const(BUFFERS(ScaleConstArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=x[t]*p.scale;
}
kernel void pool_mean(BUFFERS(ScaleConstArgs), THREAD) {
  if(t>=p.width) return;
  float sum=0;
  for(uint r=0;r<s.rows;r++) sum+=x[(s.first_row+r)*p.width+t];
  out[t]=sum*p.scale;
}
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
// One threadgroup per head group: threads stride the group, then reduce across the threadgroup.
kernel void norm(BUFFERS(NormArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint start=group*p.head_dim;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(group_sum(sum,partials,sg,lane,sgs)/float(p.head_dim)+p.epsilon);
  for(uint i=tid;i<p.head_dim;i+=threads) out[start+i]=x[start+i]*scale*(weight(w,i,1,p.encodings)+p.offset);
}
// Each row's output concatenates the normalized groups of up to five inputs, in input order.
kernel void unit_norm(BUFFERS(UnitNormArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint start=group*p.head_dim, row=start/p.width, column=start%p.width;
  uint source_width=p.width/p.sources, source=column/source_width;
  device const float* inputs[5]={x,w,v,z,bias};
  device const float* in=inputs[source]+row*source_width+column%source_width;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) sum+=in[i]*in[i];
  float scale=rsqrt(group_sum(sum,partials,sg,lane,sgs)/float(p.head_dim)+p.epsilon);
  for(uint i=tid;i<p.head_dim;i+=threads) out[start+i]=in[i]*scale;
}
kernel void split(BUFFERS(SplitArgs), THREAD) {
  if(t>=p.width*s.rows) return;
  uint row=t/p.width, col=t%p.width;
  out[t]=x[row*(p.width/p.part_width)*p.source_width+(col/p.part_width)*p.source_width+p.offset+col%p.part_width];
}
kernel void rope(BUFFERS(RopeArgs), THREAD) {
  if(t>=p.width*s.rows) return;
  uint i=t%p.width%p.head_dim, start=t-i, halfdim=p.rotary_dim/2;
  if(i>=p.rotary_dim) { out[t]=x[t]; return; }
  uint j=i%halfdim;
  float angle=float(row_info[t/p.width].position)/pow(p.theta,float(2*j)/float(p.rotary_dim));
  float sn=sin(angle), c=cos(angle);
  out[t]= i<halfdim ? x[start+j]*c-x[start+j+halfdim]*sn : x[start+j+halfdim]*c+x[start+j]*sn;
}
// KV pools store keys then values as `KV` elements (float or half); kernels accumulate in float.
template<typename KV> kernel void kv_append(BUFFERS(KvAppendArgs), THREAD) {
  if(t>=p.kv_width*s.rows) return;
  device KV* pool=reinterpret_cast<device KV*>(state);
  RowInfo info=row_info[t/p.kv_width];
  uint pos=info.position, col=t%p.kv_width;
  uint row=page_table[info.pages+pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens;
  pool[row*p.kv_width+col]=KV(w[t]); pool[p.pool_pages*p.page_tokens*p.kv_width+row*p.kv_width+col]=KV(v[t]);
}
// ATTENTION_LANE_DIMS head dimensions per SIMD lane bound head_dim to ATTENTION_MAX_HEAD_DIM;
// ATTENTION_SIMDGROUPS SIMD groups per (row, head) threadgroup each scan every
// ATTENTION_SIMDGROUPS-th position. Both are defined by the host before this source.
// One threadgroup per (row, query head). Each SIMD group runs an online softmax over its share of
// the visible positions with lanes splitting the head dimension; the groups then merge their
// running maxima, denominators and accumulators.
template<typename KV> kernel void attention(BUFFERS(AttentionArgs), GROUP) {
  device const KV* pool=reinterpret_cast<device const KV*>(state);
  threadgroup float partial_max[ATTENTION_SIMDGROUPS], partial_sum[ATTENTION_SIMDGROUPS];
  threadgroup float partial_acc[ATTENTION_SIMDGROUPS*ATTENTION_MAX_HEAD_DIM];
  uint batch=group/p.query_heads, head=group%p.query_heads, kh=head/(p.query_heads/p.kv_heads);
  RowInfo info=row_info[batch];
  uint width=p.kv_heads*p.head_dim, q=batch*p.width+head*p.head_dim, position=info.position;
  uint first=p.window>0 && position+1>p.window ? position+1-p.window : 0;
  uint values=p.pool_pages*p.page_tokens*width;
  float scale=rsqrt(float(p.head_dim)), running=-INFINITY, denominator=0;
  float query[ATTENTION_LANE_DIMS], acc[ATTENTION_LANE_DIMS];
  for(uint j=0;j<ATTENTION_LANE_DIMS;j++) {
    uint d=lane+32*j;
    query[j]=d<p.head_dim ? x[q+d] : 0.0f;
    acc[j]=0;
  }
  for(uint pos=first+sg;pos<=position;pos+=sgs) {
    uint base=(page_table[info.pages+pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens)*width+kh*p.head_dim;
    float dot=0;
    for(uint j=0;j<ATTENTION_LANE_DIMS;j++) {
      uint d=lane+32*j;
      if(d<p.head_dim) dot+=query[j]*float(pool[base+d]);
    }
    float score=simd_sum(dot)*scale;
    if(p.rank>0 && position-pos<p.extent) {
      // Relative bias: this head's states (slot 3) against the bank column of the distance.
      float term=0;
      for(uint r=0;r<p.rank;r++)
        term+=z[(batch*p.query_heads+head)*p.rank+r]*weight(bias,r*p.extent+position-pos,4,p.encodings);
      score+=term;
    }
    float next=max(running,score);
    float rescale=exp(running-next), prob=exp(score-next);
    denominator=denominator*rescale+prob;
    for(uint j=0;j<ATTENTION_LANE_DIMS;j++) {
      uint d=lane+32*j;
      if(d<p.head_dim) acc[j]=acc[j]*rescale+prob*float(pool[values+base+d]);
    }
    running=next;
  }
  if(lane==0) { partial_max[sg]=running; partial_sum[sg]=denominator; }
  for(uint j=0;j<ATTENTION_LANE_DIMS;j++) {
    uint d=lane+32*j;
    if(d<p.head_dim) partial_acc[sg*ATTENTION_MAX_HEAD_DIM+d]=acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // A sink logit (slot 5) joins the softmax denominator without contributing a value.
  float sink=p.sinks!=0 ? u[batch*p.query_heads+head] : -INFINITY;
  float best=sink, total=0;
  for(uint g=0;g<sgs;g++) best=max(best,partial_max[g]);
  for(uint g=0;g<sgs;g++) if(partial_sum[g]>0.0f) total+=partial_sum[g]*exp(partial_max[g]-best);
  if(p.sinks!=0) total+=exp(sink-best);
  for(uint d=tid;d<p.head_dim;d+=threads) {
    float sum=0;
    for(uint g=0;g<sgs;g++) if(partial_sum[g]>0.0f) sum+=partial_acc[g*ATTENTION_MAX_HEAD_DIM+d]*exp(partial_max[g]-best);
    out[q+d]=sum/total;
  }
}
#define KV_POOL(NAME, TYPE) \
template [[host_name("kv_append_" NAME)]] kernel void kv_append<TYPE>(BUFFERS(KvAppendArgs), THREAD); \
template [[host_name("attention_" NAME)]] kernel void attention<TYPE>(BUFFERS(AttentionArgs), GROUP);
KV_POOL("f32", float)
KV_POOL("f16", half)
// Bidirectional attention over the rows of each run in the pass. One threadgroup per (row, query
// head); SIMD groups stripe visible key positions within the run (subject to |k - q| <= window
// when window > 0) and merge their online softmax accumulators.
kernel void bidirectional_attention(BUFFERS(BidirectionalAttentionArgs), GROUP) {
  threadgroup float partial_max[BIDIR_ATTENTION_SIMDGROUPS], partial_sum[BIDIR_ATTENTION_SIMDGROUPS];
  threadgroup float partial_acc[BIDIR_ATTENTION_SIMDGROUPS*BIDIR_ATTENTION_MAX_HEAD_DIM];
  uint batch=group/p.query_heads, head=group%p.query_heads, kh=head/(p.query_heads/p.kv_heads);
  RowInfo info=row_info[batch];
  RunInfo run=runs[info.run];
  uint kv_width=p.kv_heads*p.head_dim, q=batch*p.width+head*p.head_dim;
  uint q_pos=batch-run.first_row;
  uint first=p.window>0 && q_pos>p.window ? q_pos-p.window : 0;
  uint last=p.window>0 ? min(run.rows, q_pos+p.window+1) : run.rows;
  float running=-INFINITY, denominator=0;
  float query[BIDIR_ATTENTION_LANE_DIMS], acc[BIDIR_ATTENTION_LANE_DIMS];
  for(uint j=0;j<BIDIR_ATTENTION_LANE_DIMS;j++) {
    uint d=lane+32*j;
    query[j]=d<p.head_dim ? x[q+d] : 0.0f;
    acc[j]=0;
  }
  for(uint pos=first+sg;pos<last;pos+=sgs) {
    uint base=(run.first_row+pos)*kv_width+kh*p.head_dim;
    float dot=0;
    for(uint j=0;j<BIDIR_ATTENTION_LANE_DIMS;j++) {
      uint d=lane+32*j;
      if(d<p.head_dim) dot+=query[j]*w[base+d];
    }
    float score=simd_sum(dot)*p.scale, next=max(running,score);
    float rescale=exp(running-next), prob=exp(score-next);
    denominator=denominator*rescale+prob;
    for(uint j=0;j<BIDIR_ATTENTION_LANE_DIMS;j++) {
      uint d=lane+32*j;
      if(d<p.head_dim) acc[j]=acc[j]*rescale+prob*v[base+d];
    }
    running=next;
  }
  if(lane==0) { partial_max[sg]=running; partial_sum[sg]=denominator; }
  for(uint j=0;j<BIDIR_ATTENTION_LANE_DIMS;j++) {
    uint d=lane+32*j;
    if(d<p.head_dim) partial_acc[sg*BIDIR_ATTENTION_MAX_HEAD_DIM+d]=acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best=-INFINITY, total=0;
  for(uint g=0;g<sgs;g++) best=max(best,partial_max[g]);
  for(uint g=0;g<sgs;g++) if(partial_sum[g]>0.0f) total+=partial_sum[g]*exp(partial_max[g]-best);
  for(uint d=tid;d<p.head_dim;d+=threads) {
    float sum=0;
    for(uint g=0;g<sgs;g++) if(partial_sum[g]>0.0f) sum+=partial_acc[g*BIDIR_ATTENTION_MAX_HEAD_DIM+d]*exp(partial_max[g]-best);
    out[q+d]=sum/total;
  }
}
// Every (channel, run) owns its history and advances it in token order within this dispatch.
kernel void conv(RECURRENT(ConvArgs), THREAD) {
  if(t>=p.channels*s.runs) return;
  RunInfo run=runs[t/p.channels];
  device float* state=states[t/p.channels].data;
  t%=p.channels;
  uint start=t*(p.taps-1);
  for(uint row=run.first_row;row<run.first_row+run.rows;row++) {
    float sum=x[row*p.channels+t]*weight(w,t*p.taps+p.taps-1,1,p.encodings);
    for(uint i=0;i<p.taps-1;i++) sum+=state[start+i]*weight(w,t*p.taps+i,1,p.encodings);
    out[row*p.channels+t]=sil(sum);
    for(uint i=0;i+1<p.taps-1;i++) state[start+i]=state[start+i+1];
    if(p.taps>1) state[start+p.taps-2]=x[row*p.channels+t];
  }
}
// DELTA_MAX_KEY_DIM (defined by the host) bounds the normalized q/k rows in threadgroup memory.
// One threadgroup per value head; thread d owns state column d. Rows advance in token order
// inside the dispatch, and q/k are normalized once per row and shared through threadgroup memory.
// Value head h reads key head h/key_run%key_heads: key_run adjacent value heads share a key head
// (grouped order), or key_run is 1 and the key heads repeat (tiled order).
kernel void delta(RECURRENT(DeltaArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS], query[DELTA_MAX_KEY_DIM], key[DELTA_MAX_KEY_DIM];
  RunInfo run=runs[group/p.value_heads];
  device float* state=states[group/p.value_heads].data;
  uint head=group%p.value_heads, d=tid, kh=head/p.key_run%p.key_heads, ks=p.key_heads*p.key_dim;
  uint base=head*p.key_dim*p.value_dim, channels=2*ks+p.value_heads*p.value_dim;
  for(uint row=run.first_row;row<run.first_row+run.rows;row++) {
    uint qstart=row*channels+kh*p.key_dim, kstart=row*channels+ks+kh*p.key_dim;
    float qsum=0, ksum=0;
    for(uint i=tid;i<p.key_dim;i+=threads) {
      qsum+=x[qstart+i]*x[qstart+i];
      ksum+=x[kstart+i]*x[kstart+i];
    }
    float qscale=rsqrt(group_sum(qsum,partials,sg,lane,sgs)+1e-6f)*rsqrt(float(p.key_dim));
    float kscale=rsqrt(group_sum(ksum,partials,sg,lane,sgs)+1e-6f);
    for(uint i=tid;i<p.key_dim;i+=threads) {
      query[i]=x[qstart+i]*qscale;
      key[i]=x[kstart+i]*kscale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float beta=sig(w[row*p.value_heads+head]), a=v[row*p.value_heads+head]+weight(bias,head,4,p.encodings);
    float soft=a>20 ? a : log(1.0f+exp(a));
    float decay=exp(-exp(weight(z,head,3,p.encodings))*soft);
    if(d<p.value_dim) {
      float predicted=0;
      for(uint i=0;i<p.key_dim;i++) predicted+=state[base+i*p.value_dim+d]*decay*key[i];
      float correction=(x[row*channels+2*ks+head*p.value_dim+d]-predicted)*beta, result=0;
      for(uint i=0;i<p.key_dim;i++) {
        float updated=state[base+i*p.value_dim+d]*decay+key[i]*correction;
        state[base+i*p.value_dim+d]=updated;
        result+=updated*query[i];
      }
      out[row*p.width+head*p.value_dim+d]=result;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void gated_norm(BUFFERS(GatedNormArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint start=group*p.head_dim;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(group_sum(sum,partials,sg,lane,sgs)/float(p.head_dim)+p.epsilon);
  for(uint i=tid;i<p.head_dim;i+=threads) out[start+i]=x[start+i]*scale*weight(v,i,2,p.encodings)*activate(p.gate,w[start+i]);
}
kernel void unary(BUFFERS(UnaryArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=activate(p.function,x[t]);
}
kernel void binary(BUFFERS(BinaryArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=p.function==INFER_BINARY_ADD ? x[t]+w[t] : x[t]*w[t];
}
// A fused activation-times-value run; reads both elements before writing the same index.
kernel void gated_product(BUFFERS(GatedProductArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=activate(p.activation,x[t])*w[t];
}
inline float capped(float value, float cap) { return tanh(value/cap)*cap; }
kernel void softcap(BUFFERS(SoftcapArgs), THREAD) {
  // As the logits head of a pass, it reads the pass's last row.
  if(t<p.width*s.rows) out[t]=capped(x[s.first_row*p.width+t],p.cap);
}
// Output t pairs gate and up values `run` apart within each 2*run input stride.
kernel void softcap_glu(BUFFERS(SoftcapGluArgs), THREAD) {
  if(t>=p.width*s.rows) return;
  uint at=t/p.run*2*p.run+t%p.run;
  float gate=x[at], up=x[at+p.run];
  out[t]=capped(gate,p.gate_cap)*sig(gate)*capped(up,p.up_cap);
}
kernel void gated_update(BUFFERS(GatedUpdateArgs), THREAD) {
  if(t>=p.width*s.rows) return;
  float value=x[t];
  out[t]=fma(tanh(z[t]),w[t],fma(tanh(v[t]),-value,value));
}
// One threadgroup per (row, head): scale (slot 1 when scaled), clip the head's L2 norm to the
// threshold, then apply the position's log gain.
kernel void head_clip(BUFFERS(HeadClipArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint heads=p.width/p.head_dim, row=group/heads, start=group*p.head_dim;
  uint column=start%p.width;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) {
    float value=x[start+i]*(p.scaled!=0 ? weight(w,column+i,1,p.encodings) : 1.0f);
    sum+=value*value;
  }
  float norm=sqrt(group_sum(sum,partials,sg,lane,sgs));
  float clip=min(p.threshold/(norm+1e-6f),1.0f);
  float gain=p.alpha!=0.0f ? 1.0f+p.alpha*log(max(float(row_info[row].position+1)/p.floor,1.0f)) : 1.0f;
  for(uint i=tid;i<p.head_dim;i+=threads) {
    float value=x[start+i]*(p.scaled!=0 ? weight(w,column+i,1,p.encodings) : 1.0f);
    out[start+i]=value*clip*gain;
  }
}
// MAX_DEPTH_SOURCES (host-defined) bounds the sources one mix scores. One threadgroup per row
// mixes query `p.query`: RMS-normalize each source, score it against the query, softmax, sum.
kernel void depth_mix(BUFFERS(DepthMixArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS], scales[MAX_DEPTH_SOURCES], scores[MAX_DEPTH_SOURCES];
  device const SourceRef* sources=reinterpret_cast<device const SourceRef*>(w);
  uint row=group, query=p.query*p.hidden;
  for(uint source=0;source<p.sources;source++) {
    device const float* in=sources[source].data+row*p.hidden;
    float squares=0, dot=0;
    for(uint i=tid;i<p.hidden;i+=threads) {
      squares+=in[i]*in[i];
      dot+=weight(x,query+i,0,p.encodings)*in[i];
    }
    float scale=rsqrt(group_sum(squares,partials,sg,lane,sgs)/float(p.hidden)+p.epsilon);
    float score=group_sum(dot,partials,sg,lane,sgs)*scale*rsqrt(float(p.hidden));
    if(tid==0) { scales[source]=scale; scores[source]=score; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float best=-INFINITY, total=0;
  for(uint source=0;source<p.sources;source++) best=max(best,scores[source]);
  for(uint source=0;source<p.sources;source++) total+=exp(scores[source]-best);
  for(uint i=tid;i<p.hidden;i+=threads) {
    float sum=0;
    for(uint source=0;source<p.sources;source++)
      sum+=exp(scores[source]-best)/total*sources[source].data[row*p.hidden+i]*scales[source];
    out[row*p.hidden+i]=sum;
  }
}
// Every (channel, run) owns its history and advances it in token order within this dispatch.
// Lag 0 is the current input; static weights hold the oldest tap first, dynamic ones (with
// per-token taps in slot 2) are indexed by lag.
kernel void short_conv(RECURRENT(ShortConvArgs), THREAD) {
  if(t>=p.channels*s.runs) return;
  RunInfo run=runs[t/p.channels];
  device float* state=states[t/p.channels].data;
  uint channel=t%p.channels, past=p.window-1, start=channel*past;
  uint group=p.heads>0 ? channel/(p.channels/p.heads) : 0;
  for(uint row=run.first_row;row<run.first_row+run.rows;row++) {
    float current=x[row*p.channels+channel], sum=0;
    for(uint lag=0;lag<p.window;lag++) {
      float input=lag==0 ? current : state[start+past-lag];
      float tap=p.heads==0 ? weight(w,channel*p.window+past-lag,1,p.encodings)
        : weight(w,lag*p.channels+channel,1,p.encodings)+v[(row*p.heads+group)*p.window+lag];
      sum+=tap*input;
    }
    out[row*p.channels+channel]=(sum+current)/p.divisor;
    for(uint i=0;i+1<past;i++) state[start+i]=state[start+i+1];
    if(past>0) state[start+past-1]=current;
  }
}
// Embedding gathers decode the table row in its storage encoding (dense or grouped).
kernel void embedding(BUFFERS(EmbeddingArgs), THREAD) {
  if(t<p.width*s.rows)
    out[t]=matrix_value(x,row_info[t/p.width].token,t%p.width,p.width,p.encodings&INFER_ENCODING_MASK);
}
// Hyper-connection and Engram/PLE operators.
kernel void stream_broadcast(BUFFERS(StreamBroadcastArgs), THREAD) {
  uint total=p.streams*p.hidden;
  if(t<total*s.rows) {
    uint row=t/total, d=t%p.hidden;
    out[t]=x[row*p.hidden+d];
  }
}
kernel void grouped_rms_norm(BUFFERS(GroupedRmsNormArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint start=group*p.head_dim, st=group%p.streams, w_base=st*p.head_dim;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(group_sum(sum,partials,sg,lane,sgs)/float(p.head_dim)+p.epsilon);
  for(uint i=tid;i<p.head_dim;i+=threads)
    out[start+i]=x[start+i]*scale*weight(w,w_base+i,1,p.encodings);
}
kernel void stream_gate_mean(BUFFERS(StreamGateMeanArgs), THREAD) {
  if(t<p.hidden*s.rows) {
    uint row=t/p.hidden, d=t%p.hidden, base=row*p.streams*p.hidden+d;
    float acc=0;
    for(uint st=0;st<p.streams;st++) {
      uint at=base+st*p.hidden;
      acc+=x[at]*sig(w[at]);
    }
    out[t]=acc/float(p.streams);
  }
}
kernel void stream_scatter_add(BUFFERS(StreamScatterAddArgs), THREAD) {
  uint total=p.streams*p.hidden;
  if(t<total*s.rows) {
    uint row=t/total, rem=t%total, st=rem/p.hidden, d=rem%p.hidden;
    float g=2.0f*sig(v[row*p.streams+st]);
    out[t]=x[t]+g*w[row*p.hidden+d];
  }
}
kernel void ple_embed(BUFFERS(PleEmbedArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=state[t];
}
kernel void ple_gate(BUFFERS(PleGateArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint row=group/p.streams, start=group*p.hidden;
  float dot=0;
  for(uint i=tid;i<p.hidden;i+=threads) dot+=x[start+i]*w[start+i];
  float sc=group_sum(dot,partials,sg,lane,sgs)*rsqrt(float(p.hidden));
  float sgn=sc>0.0f ? 1.0f : (sc<0.0f ? -1.0f : 0.0f);
  float g=sig(sgn*sqrt(max(fabs(sc),1e-6f)));
  uint vbase=row*p.hidden;
  for(uint i=tid;i<p.hidden;i+=threads) out[start+i]=g*v[vbase+i];
}
kernel void dilated_conv(RECURRENT(DilatedConvArgs), THREAD) {
  if(t>=p.channels*s.runs) return;
  RunInfo run=runs[t/p.channels];
  device float* state=states[t/p.channels].data;
  t%=p.channels;
  uint hist=(p.taps-1)*p.dilation;
  uint start=t*hist;
  for(uint row=run.first_row;row<run.first_row+run.rows;row++) {
    float cur=x[row*p.channels+t];
    float sum=cur*weight(w,t*p.taps+(p.taps-1),1,p.encodings);
    for(uint k=0;k+1<p.taps;k++) sum+=state[start+k*p.dilation]*weight(w,t*p.taps+k,1,p.encodings);
    out[row*p.channels+t]=sil(sum);
    for(uint i=0;i+1<hist;i++) state[start+i]=state[start+i+1];
    if(hist>0) state[start+hist-1]=cur;
  }
}
