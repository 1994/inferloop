// Compiled after the generated kernel ABI header (infer_abi.h), which declares the parameter
// blocks, binding slots and encoding codes used below.
#include <metal_stdlib>
using namespace metal;
#define BUFFERS(ARGS) device const float* x [[buffer(INFER_BIND_INPUT0)]], \
device const float* w [[buffer(INFER_BIND_INPUT1)]], device const float* v [[buffer(INFER_BIND_INPUT2)]], \
device const float* z [[buffer(INFER_BIND_INPUT3)]], device const float* bias [[buffer(INFER_BIND_INPUT4)]], \
device float* state [[buffer(INFER_BIND_STATE)]], device float* out [[buffer(INFER_BIND_OUTPUT)]], \
constant ARGS& p [[buffer(INFER_BIND_ARGS)]], constant RowSpan& s [[buffer(INFER_BIND_SPAN)]], \
device const uint* page_table [[buffer(INFER_BIND_PAGE_TABLE)]], device const uint* tokens [[buffer(INFER_BIND_TOKENS)]]
#define THREAD uint t [[thread_position_in_grid]], \
uint lane [[thread_index_in_simdgroup]], uint lanes [[threads_per_simdgroup]]
inline float weight(device const float* data, uint at, uint input, uint encodings) {
  uint format=(encodings>>(input*INFER_ENCODING_BITS))&INFER_ENCODING_MASK;
  if(format==INFER_ENCODING_BF16) return as_type<float>(uint(reinterpret_cast<device const ushort*>(data)[at])<<16);
  if(format==INFER_ENCODING_F16) return float(reinterpret_cast<device const half*>(data)[at]);
  return data[at];
}
inline float sig(float x) { return x>=0 ? 1.0f/(1.0f+exp(-x)) : exp(x)/(1.0f+exp(x)); }
inline float sil(float x) { return x*sig(x); }
kernel void embedding(BUFFERS(EmbeddingArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=weight(x,tokens[s.position+t/p.width]*p.width+t%p.width,0,p.encodings);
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
kernel void norm(BUFFERS(NormArgs), THREAD) {
  uint start=t*p.head_dim; if(start>=p.width*s.rows) return;
  float sum=0; for(uint i=0;i<p.head_dim;i++) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(sum/float(p.head_dim)+p.epsilon);
  for(uint i=0;i<p.head_dim;i++) out[start+i]=x[start+i]*scale*(weight(w,i,1,p.encodings)+p.offset);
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
  float angle=float(s.position+t/p.width)/pow(p.theta,float(2*j)/float(p.rotary_dim));
  float sn=sin(angle), c=cos(angle);
  out[t]= i<halfdim ? x[start+j]*c-x[start+j+halfdim]*sn : x[start+j+halfdim]*c+x[start+j]*sn;
}
kernel void kv_append(BUFFERS(KvAppendArgs), THREAD) {
  if(t>=p.kv_width*s.rows) return;
  uint pos=s.position+t/p.kv_width, col=t%p.kv_width;
  uint row=page_table[pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens;
  state[row*p.kv_width+col]=w[t]; state[p.pool_pages*p.page_tokens*p.kv_width+row*p.kv_width+col]=v[t];
}
kernel void attention(BUFFERS(AttentionArgs), THREAD) {
  if(t>=p.query_heads*s.rows) return;
  uint batch=t/p.query_heads, head=t%p.query_heads, kh=head/(p.query_heads/p.kv_heads), width=p.kv_heads*p.head_dim;
  uint q=batch*p.width+head*p.head_dim, position=s.position+batch;
  uint first=p.window>0 && position+1>p.window ? position+1-p.window : 0;
  float maxscore=-INFINITY, scale=rsqrt(float(p.head_dim));
  for(uint pos=first;pos<=position;pos++) {
    uint row=page_table[pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens;
    float score=0; for(uint d=0;d<p.head_dim;d++) score+=x[q+d]*state[row*width+kh*p.head_dim+d];
    maxscore=max(maxscore,score*scale);
  }
  float denominator=0;
  for(uint d=0;d<p.head_dim;d++) out[q+d]=0;
  for(uint pos=first;pos<=position;pos++) {
    uint row=page_table[pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens;
    float score=0; for(uint d=0;d<p.head_dim;d++) score+=x[q+d]*state[row*width+kh*p.head_dim+d];
    float prob=exp(score*scale-maxscore); denominator+=prob;
    for(uint d=0;d<p.head_dim;d++) out[q+d]+=prob*state[p.pool_pages*p.page_tokens*width+row*width+kh*p.head_dim+d];
  }
  for(uint d=0;d<p.head_dim;d++) out[q+d]/=denominator;
}
// Every channel owns its history and advances it in token order within this dispatch.
kernel void conv(BUFFERS(ConvArgs), THREAD) {
  if(t>=p.channels) return;
  uint start=t*(p.taps-1);
  for(uint row=0;row<s.rows;row++) {
    float sum=x[row*p.channels+t]*weight(w,t*p.taps+p.taps-1,1,p.encodings);
    for(uint i=0;i<p.taps-1;i++) sum+=state[start+i]*weight(w,t*p.taps+i,1,p.encodings);
    out[row*p.channels+t]=sil(sum);
    for(uint i=0;i+1<p.taps-1;i++) state[start+i]=state[start+i+1];
    if(p.taps>1) state[start+p.taps-2]=x[row*p.channels+t];
  }
}
// Every value head owns its recurrent state; token order never crosses a dispatch boundary.
// Value head t reads key head t/key_run%key_heads: key_run adjacent value heads share a key head
// (grouped order), or key_run is 1 and the key heads repeat (tiled order).
kernel void delta(BUFFERS(DeltaArgs), THREAD) {
  if(t>=p.value_heads) return;
  uint kh=t/p.key_run%p.key_heads, ks=p.key_heads*p.key_dim, base=t*p.key_dim*p.value_dim;
  uint channels=2*ks+p.value_heads*p.value_dim;
  for(uint row=0;row<s.rows;row++) {
    uint qstart=row*channels+kh*p.key_dim, kstart=row*channels+ks+kh*p.key_dim;
    uint vstart=row*channels+2*ks+t*p.value_dim;
    float qsum=1e-6f, ksum=1e-6f;
    for(uint i=0;i<p.key_dim;i++) { qsum+=x[qstart+i]*x[qstart+i]; ksum+=x[kstart+i]*x[kstart+i]; }
    float qscale=rsqrt(qsum)*rsqrt(float(p.key_dim)), kscale=rsqrt(ksum);
    float beta=sig(w[row*p.value_heads+t]), a=v[row*p.value_heads+t]+weight(bias,t,4,p.encodings);
    float soft=a>20 ? a : log(1.0f+exp(a));
    float decay=exp(-exp(weight(z,t,3,p.encodings))*soft);
    for(uint i=0;i<p.key_dim*p.value_dim;i++) state[base+i]*=decay;
    for(uint d=0;d<p.value_dim;d++) {
      float predicted=0;
      for(uint i=0;i<p.key_dim;i++) predicted+=state[base+i*p.value_dim+d]*x[kstart+i]*kscale;
      float correction=(x[vstart+d]-predicted)*beta, result=0;
      for(uint i=0;i<p.key_dim;i++) {
        state[base+i*p.value_dim+d]+=x[kstart+i]*kscale*correction;
        result+=state[base+i*p.value_dim+d]*x[qstart+i]*qscale;
      }
      out[row*p.width+t*p.value_dim+d]=result;
    }
  }
}
kernel void gated_norm(BUFFERS(GatedNormArgs), THREAD) {
  uint start=t*p.head_dim; if(start>=p.width*s.rows) return;
  float sum=0; for(uint i=0;i<p.head_dim;i++) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(sum/float(p.head_dim)+p.epsilon);
  for(uint i=0;i<p.head_dim;i++) out[start+i]=x[start+i]*scale*weight(v,i,2,p.encodings)*sil(w[start+i]);
}
kernel void unary(BUFFERS(UnaryArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=p.function==INFER_UNARY_SILU ? sil(x[t]) : sig(x[t]);
}
kernel void binary(BUFFERS(BinaryArgs), THREAD) {
  if(t<p.width*s.rows) out[t]=p.function==INFER_BINARY_ADD ? x[t]+w[t] : x[t]*w[t];
}
