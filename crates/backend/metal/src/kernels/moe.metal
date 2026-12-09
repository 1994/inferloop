// Mixture of experts: routing, routed expert projections and the weighted combine.
// Mixture of experts. Routes hold, per row, `active` expert ids (exact floats) then their
// probabilities; the expert bank is the node's expert matrices concatenated in order, so expert
// `id`'s row `c` is bank row `id * outputs + c` in any storage encoding.
// One SIMD group per row: lanes split the experts, and each of the `active` rounds takes the
// SIMD-wide best candidate below the previous choice in (value desc, id asc) order.
kernel void moe_route(BUFFERS(MoeRouteArgs), GROUP) {
  if(group>=s.rows) return;
  device const float* scores=x+group*p.experts;
  device float* routes=out+group*2*p.active;
  bool sigmoid=p.sigmoid!=0;
  float best=-INFINITY, total=0;
  if(!sigmoid) {
    for(uint e=lane;e<p.experts;e+=SIMD_LANES) best=max(best,scores[e]);
    best=simd_max(best);
    for(uint e=lane;e<p.experts;e+=SIMD_LANES) total+=exp(scores[e]-best);
    total=simd_sum(total);
  }
  float previous=INFINITY; int previous_id=-1; float chosen=0;
  for(uint k=0;k<p.active;k++) {
    int id=-1; float value=-INFINITY;
    for(uint e=lane;e<p.experts;e+=SIMD_LANES) {
      // Sigmoid scoring chooses by sigmoid(score) + bias and weighs by the sigmoid alone.
      float candidate=sigmoid ? infer_sigmoid(scores[e])+weight(w,e,1,p.encodings) : scores[e];
      bool below=candidate<previous || (candidate==previous && int(e)>previous_id);
      if(below && (id<0 || candidate>value)) { id=int(e); value=candidate; }
    }
    float top=simd_max(id<0 ? -INFINITY : value);
    id=int(simd_min(id>=0 && value==top ? uint(id) : UINT_MAX));
    float probability=sigmoid ? infer_sigmoid(scores[id]) : exp(top-best);
    if(lane==0) { routes[k]=float(id); routes[p.active+k]=probability; }
    chosen+=probability; previous=top; previous_id=id;
  }
  if(lane!=0) return;
  float denominator=sigmoid ? (p.normalize!=0 ? chosen+1e-20f : 1.0f) : (p.normalize!=0 ? chosen : total);
  float scale=sigmoid ? p.scale : 1.0f;
  for(uint k=0;k<p.active;k++) routes[p.active+k]=routes[p.active+k]/denominator*scale;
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
  float scale=p.scaled!=0 ? z[id] : 1.0f;
  for(uint o=0;o<GEMV_OUTPUTS;o++) {
    float sum=simd_sum(sums[o]);
    if(lane==0 && column+o<p.outputs) out[task*p.outputs+column+o]=p.scaled!=0 ? sum*scale : sum;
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
    // Only formats that factor offsets out of the sum read it; the rest leave it unused.
    float asum=0;
    for(uint q=0;q<8;q++) asum+=(a[q].x+a[q].y)+(a[q].z+a[q].w);
    float4 held[8];
    if(Q::preload()) for(uint q=0;q<8;q++) held[q]=a[q];
    for(uint o=0;o<GEMV_OUTPUTS;o++) {
      if(column+o>=p.outputs) break;
      device const uchar* weights=bank+(id*p.outputs+column+o)*row_bytes;
      sums[o]=Q::preload() ? Q::accumulate(weights, chunk, held, asum, sums[o])
                           : Q::accumulate(weights, chunk, a, asum, sums[o]);
    }
  }
  float scale=p.scaled!=0 ? z[id] : 1.0f;
  for(uint o=0;o<GEMV_OUTPUTS;o++) {
    float sum=simd_sum(sums[o]);
    if(lane==0 && column+o<p.outputs) out[task*p.outputs+column+o]=p.scaled!=0 ? sum*scale : sum;
  }
}
#define EXPERT_DENSE(NAME, TYPE) \
template [[host_name("expert_" NAME)]] kernel void expert_dense<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
#define EXPERT_BLOCKS(NAME, TYPE) \
template [[host_name("expert_" NAME)]] kernel void expert_blocks<TYPE>(BUFFERS(ExpertLinearArgs), GROUP);
EXPERT_DENSE("f32", F32Weights)
EXPERT_DENSE("bf16", Bf16Weights)
EXPERT_DENSE("f16", F16Weights)
#define EXPERT_FORMAT(NAME, TYPE, CODE) EXPERT_BLOCKS(NAME, TYPE)
BLOCK_FORMATS(EXPERT_FORMAT)
kernel void moe_combine(BUFFERS(MoeCombineArgs), THREAD) {
  if(t>=p.hidden*s.rows) return;
  uint row=t/p.hidden, i=t%p.hidden;
  float sum=0;
  for(uint k=0;k<p.active;k++) sum+=x[(row*p.active+k)*p.hidden+i]*w[row*2*p.active+p.active+k];
  out[t]=sum;
}
