// Rotary positions, the paged KV append, causal paged attention and bidirectional attention.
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
  device const float* states=z+(batch*p.query_heads+head)*p.rank;
  for(uint pos=first+sg;pos<=position;pos+=sgs) {
    uint base=(page_table[info.pages+pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens)*width+kh*p.head_dim;
    float dot=0;
    for(uint j=0;j<ATTENTION_LANE_DIMS;j++) {
      uint d=lane+32*j;
      if(d<p.head_dim) dot+=query[j]*float(pool[base+d]);
    }
    // Relative bias: this head's states (slot 3) against the bank column of the distance. Lanes
    // split the ranks and reduce them with the dot product, so each position costs one
    // reduction instead of a serial rank loop on every lane.
    float term=0;
    if(position-pos<p.extent)
      for(uint r=lane;r<p.rank;r+=32) term+=states[r]*weight(bias,r*p.extent+position-pos,4,p.encodings);
    float2 sums=simd_sum(float2(dot,term));
    float score=sums.x*scale+sums.y;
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
