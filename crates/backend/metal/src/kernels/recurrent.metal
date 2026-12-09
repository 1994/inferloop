// Recurrent operators that advance per-sequence state in token order within one dispatch.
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
    out[row*p.channels+t]=infer_silu(sum);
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
    float beta=infer_sigmoid(w[row*p.value_heads+head]), a=v[row*p.value_heads+head]+weight(bias,head,4,p.encodings);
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
