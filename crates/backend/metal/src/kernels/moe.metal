// Mixture of experts: routing, routed expert projections and the weighted combine.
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
        float candidate=infer_sigmoid(scores[e])+weight(w,e,1,p.encodings);
        bool below=candidate<previous || (candidate==previous && int(e)>previous_id);
        if(below && (id<0 || candidate>best)) { id=int(e); best=candidate; }
      }
      float probability=infer_sigmoid(scores[id]);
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
