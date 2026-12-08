// RMS normalizations: weighted, unit and SiLU-gated.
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
kernel void gated_norm(BUFFERS(GatedNormArgs), GROUP) {
  threadgroup float partials[MAX_SIMDGROUPS];
  uint start=group*p.head_dim;
  float sum=0;
  for(uint i=tid;i<p.head_dim;i+=threads) sum+=x[start+i]*x[start+i];
  float scale=rsqrt(group_sum(sum,partials,sg,lane,sgs)/float(p.head_dim)+p.epsilon);
  for(uint i=tid;i<p.head_dim;i+=threads) out[start+i]=x[start+i]*scale*weight(v,i,2,p.encodings)*activate(p.gate,w[start+i]);
}
