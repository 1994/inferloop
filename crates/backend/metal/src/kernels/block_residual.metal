// Block-residual (Inkling 2) operators: head clips and depth mixes.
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
