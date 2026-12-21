// Rotary positions (pair-wise single sincos), paged KV append, GQA decode and causal/bidir attention.
kernel void rope(BUFFERS(RopeArgs), THREAD) {
  uint half_head=(p.head_dim+1)/2, heads=p.width/p.head_dim, pairs_per_row=heads*half_head;
  if(t>=pairs_per_row*s.rows) return;
  uint row=t/pairs_per_row, rem=t%pairs_per_row, head=rem/half_head, pair=rem%half_head;
  uint start=row*p.width+head*p.head_dim, halfdim=p.rotary_dim/2;
  if(pair<halfdim) {
    float angle=float(row_info[row].position)/pow(p.theta,float(2*pair)/float(p.rotary_dim));
    float c;
    float sn=sincos(angle, c);
    float x0=x[start+pair], x1=x[start+pair+halfdim];
    out[start+pair]=x0*c-x1*sn;
    out[start+pair+halfdim]=x1*c+x0*sn;
  } else {
    uint i0=p.rotary_dim+2*(pair-halfdim), i1=i0+1;
    if(i0<p.head_dim) out[start+i0]=x[start+i0];
    if(i1<p.head_dim) out[start+i1]=x[start+i1];
  }
}
// Half-head paired 2D axial rotary embedding reading per-row cos (`w`) and sin (`v`).
kernel void vision_rope(BUFFERS(VisionRopeArgs), THREAD) {
  uint half_head=p.head_dim/2, heads=p.width/p.head_dim, pairs_per_row=heads*half_head;
  if(t>=pairs_per_row*s.rows) return;
  uint row=t/pairs_per_row, rem=t%pairs_per_row, head=rem/half_head, pair=rem%half_head;
  uint start=row*p.width+head*p.head_dim;
  float c=w[row*p.head_dim+pair], sn=v[row*p.head_dim+pair];
  float x0=x[start+pair], x1=x[start+pair+half_head];
  out[start+pair]=x0*c-x1*sn;
  out[start+pair+half_head]=x1*c+x0*sn;
}
// Three-axis multimodal rotary embedding: slot 1 (`w`) holds `[rows, 3]` u32 positions and
// slot 2 (`v`) holds `[rotary_dim / 2]` u32 axis selectors (0=time, 1=height, 2=width).
kernel void mrope(BUFFERS(MropeArgs), THREAD) {
  uint half_head=(p.head_dim+1)/2, heads=p.width/p.head_dim, pairs_per_row=heads*half_head;
  if(t>=pairs_per_row*s.rows) return;
  uint row=t/pairs_per_row, rem=t%pairs_per_row, head=rem/half_head, pair=rem%half_head;
  uint start=row*p.width+head*p.head_dim, halfdim=p.rotary_dim/2;
  if(pair<halfdim) {
    device const uint* pos3=reinterpret_cast<device const uint*>(w);
    device const uint* axis_map=reinterpret_cast<device const uint*>(v);
    uint axis=axis_map[pair];
    float pos=float(pos3[row*3u+axis]);
    float angle=pos/pow(p.theta,float(2*pair)/float(p.rotary_dim));
    float c;
    float sn=sincos(angle, c);
    float x0=x[start+pair], x1=x[start+pair+halfdim];
    out[start+pair]=x0*c-x1*sn;
    out[start+pair+halfdim]=x1*c+x0*sn;
  } else {
    uint i0=p.rotary_dim+2*(pair-halfdim), i1=i0+1;
    if(i0<p.head_dim) out[start+i0]=x[start+i0];
    if(i1<p.head_dim) out[start+i1]=x[start+i1];
  }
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
// Blocked causal attention for prompt chunks. ATTENTION_BLOCK_ROWS consecutive rows of one run
// share a threadgroup per query head: four SIMD groups own eight rows each, held as 8 x 8 query
// matrices (pre-scaled). Key and value tiles of ATTENTION_TILE_VALUES / D positions stage in
// threadgroup memory; scores and the value sum use the matrix units, and each row keeps an
// online softmax whose rescale reaches the output matrices as a diagonal multiply. A block whose
// rows span runs is left to the per-row kernel (`block_covers`), which skips every other row.
// Every threadgroup-memory handoff, including one SIMD group's own scratch, uses a threadgroup
// barrier (all threads reach each one), so no handoff relies on SIMD-group barrier ordering.
inline bool blocked_dim(uint d) {
  uint bit=d/ATTENTION_BLOCK_DIM_STEP;
  return d%ATTENTION_BLOCK_DIM_STEP==0 && bit<64 && ((ulong(ATTENTION_BLOCK_DIM_MASK)>>bit)&1)!=0;
}
// Whether the blocked kernel attends `row` of a pass of `rows` rows: the pass launched it (wide
// enough, supported head width) and the row's block holds rows of one run only.
inline bool block_covers(uint row, uint rows, uint head_dim, device const RowInfo* row_info) {
  if(rows<ATTENTION_BLOCK_ROWS || !blocked_dim(head_dim)) return false;
  uint first=row/ATTENTION_BLOCK_ROWS*ATTENTION_BLOCK_ROWS, last=min(first+ATTENTION_BLOCK_ROWS,rows)-1;
  return row_info[first].run==row_info[last].run;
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
  if(block_covers(batch,s.rows,p.head_dim,row_info)) return;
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
// Grouped-query vectorized decode attention: one threadgroup serves up to ATTENTION_GQA_MAX
// query heads sharing the same KV head, reading each key/value vector once via `vec<KV, 4>`.
template<typename KV, uint CHUNKS> kernel void attention_gqa(BUFFERS(AttentionArgs), GROUP) {
  constexpr uint MAX_DIM=CHUNKS*ATTENTION_GQA_MAX_HEAD_DIM;
  threadgroup float partial_max[ATTENTION_SIMDGROUPS], partial_sum[ATTENTION_SIMDGROUPS];
  threadgroup float partial_acc[ATTENTION_SIMDGROUPS*MAX_DIM];
  uint q_per_kv=p.query_heads/p.kv_heads;
  uint groups_per_kv=(q_per_kv+ATTENTION_GQA_MAX-1)/ATTENTION_GQA_MAX;
  uint tg_per_row=p.kv_heads*groups_per_kv;
  uint batch=group/tg_per_row;
  if(block_covers(batch,s.rows,p.head_dim,row_info)) return;
  uint rem=group%tg_per_row, kh=rem/groups_per_kv, sub=rem%groups_per_kv;
  uint head_base=kh*q_per_kv+sub*ATTENTION_GQA_MAX;
  uint g_count=min(uint(ATTENTION_GQA_MAX), (kh+1)*q_per_kv-head_base);
  RowInfo info=row_info[batch];
  device const KV* pool=reinterpret_cast<device const KV*>(state);
  uint width=p.kv_heads*p.head_dim, position=info.position;
  uint first=p.window>0 && position+1>p.window ? position+1-p.window : 0;
  uint values=p.pool_pages*p.page_tokens*width;
  float scale=rsqrt(float(p.head_dim));
  float4 query[ATTENTION_GQA_MAX][CHUNKS];
  float4 acc[ATTENTION_GQA_MAX][CHUNKS];
  float running[ATTENTION_GQA_MAX], denominator[ATTENTION_GQA_MAX];
  for(uint g=0;g<g_count;g++) {
    uint q=batch*p.width+(head_base+g)*p.head_dim;
    for(uint c=0;c<CHUNKS;c++) {
      uint d=lane*4+c*ATTENTION_GQA_MAX_HEAD_DIM;
      query[g][c]=d<p.head_dim ? *reinterpret_cast<device const float4*>(x+q+d) : float4(0.0f);
      acc[g][c]=float4(0.0f);
    }
    running[g]=-INFINITY;
    denominator[g]=0.0f;
  }
  for(uint pos=first+sg;pos<=position;pos+=sgs) {
    uint base=(page_table[info.pages+pos/p.page_tokens]*p.page_tokens+pos%p.page_tokens)*width+kh*p.head_dim;
    float4 k[CHUNKS], v[CHUNKS];
    for(uint c=0;c<CHUNKS;c++) {
      uint d=lane*4+c*ATTENTION_GQA_MAX_HEAD_DIM;
      k[c]=d<p.head_dim ? float4(*reinterpret_cast<device const vec<KV, 4>*>(pool+base+d)) : float4(0.0f);
      v[c]=d<p.head_dim ? float4(*reinterpret_cast<device const vec<KV, 4>*>(pool+values+base+d)) : float4(0.0f);
    }
    for(uint g=0;g<g_count;g++) {
      float qk=0.0f;
      for(uint c=0;c<CHUNKS;c++) qk+=dot(query[g][c], k[c]);
      float score=simd_sum(qk)*scale;
      float next=max(running[g], score);
      float rescale=exp(running[g]-next), prob=exp(score-next);
      denominator[g]=denominator[g]*rescale+prob;
      for(uint c=0;c<CHUNKS;c++) acc[g][c]=acc[g][c]*rescale+prob*v[c];
      running[g]=next;
    }
  }
  for(uint g=0;g<g_count;g++) {
    uint head=head_base+g;
    if(lane==0) { partial_max[sg]=running[g]; partial_sum[sg]=denominator[g]; }
    for(uint c=0;c<CHUNKS;c++) {
      uint d=lane*4+c*ATTENTION_GQA_MAX_HEAD_DIM;
      if(d<p.head_dim) {
        partial_acc[sg*MAX_DIM+d]=acc[g][c].x;
        partial_acc[sg*MAX_DIM+d+1]=acc[g][c].y;
        partial_acc[sg*MAX_DIM+d+2]=acc[g][c].z;
        partial_acc[sg*MAX_DIM+d+3]=acc[g][c].w;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sink=p.sinks!=0 ? u[batch*p.query_heads+head] : -INFINITY;
    float best=sink, total=0;
    for(uint i=0;i<sgs;i++) best=max(best,partial_max[i]);
    for(uint i=0;i<sgs;i++) if(partial_sum[i]>0.0f) total+=partial_sum[i]*exp(partial_max[i]-best);
    if(p.sinks!=0) total+=exp(sink-best);
    uint q_out=batch*p.width+head*p.head_dim;
    for(uint d=tid;d<p.head_dim;d+=threads) {
      float sum=0;
      for(uint i=0;i<sgs;i++) if(partial_sum[i]>0.0f) sum+=partial_acc[i*MAX_DIM+d]*exp(partial_max[i]-best);
      out[q_out+d]=sum/total;
    }
    if(g+1<g_count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#define KV_POOL(NAME, TYPE) \
template [[host_name("kv_append_" NAME)]] kernel void kv_append<TYPE>(BUFFERS(KvAppendArgs), THREAD); \
template [[host_name("attention_" NAME)]] kernel void attention<TYPE>(BUFFERS(AttentionArgs), GROUP); \
template [[host_name("attention_gqa_" NAME)]] kernel void attention_gqa<TYPE, 1>(BUFFERS(AttentionArgs), GROUP); \
template [[host_name("attention_gqa_wide_" NAME)]] kernel void attention_gqa<TYPE, 2>(BUFFERS(AttentionArgs), GROUP);
KV_POOL("f32", float)
KV_POOL("f16", half)
// Stages `n` positions from `key` on of one KV head (keys, or values at `offset`) as F32 rows of
// D; positions past `top` read as zero.
template<typename KV, uint D>
inline void stage_kv(threadgroup float* tile, device const KV* pool, uint offset, uint key, uint n,
                     uint top, constant AttentionArgs& p, device const uint* page_table, uint pages,
                     uint kh, uint tid) {
  uint width=p.kv_heads*D;
  for(uint i=tid;i<n*D/4;i+=ATTENTION_BLOCK_THREADS) {
    uint j=i/(D/4), d=(i%(D/4))*4, at=key+j;
    float4 v=float4(0.0f);
    if(at<=top) {
      uint base=(page_table[pages+at/p.page_tokens]*p.page_tokens+at%p.page_tokens)*width+kh*D+d;
      v=float4(*reinterpret_cast<device const vec<KV,4>*>(pool+offset+base));
    }
    for(uint c=0;c<4;c++) tile[j*D+d+c]=v[c];
  }
}
template<typename KV, uint D>
kernel void attention_block(BUFFERS(AttentionArgs), uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint K=ATTENTION_TILE_VALUES/D, C=K/4;
  threadgroup float tile[ATTENTION_TILE_VALUES];
  threadgroup float scores[ATTENTION_BLOCK_ROWS/8][8*K];
  threadgroup float scratch[ATTENTION_BLOCK_ROWS/8][64];
  uint block=group/p.query_heads, head=group%p.query_heads, kh=head/(p.query_heads/p.kv_heads);
  uint first_row=block*ATTENTION_BLOCK_ROWS, last_row=min(first_row+ATTENTION_BLOCK_ROWS,s.rows)-1;
  // Uniform across the threadgroup, so returning here skips no barrier another thread waits on.
  if(row_info[first_row].run!=row_info[last_row].run) return;
  device const KV* pool=reinterpret_cast<device const KV*>(state);
  uint pages=row_info[first_row].pages, top=row_info[last_row].position;
  uint bottom=row_info[first_row].position;
  uint start=p.window>0 && bottom+1>p.window ? bottom+1-p.window : 0;
  uint values=p.pool_pages*p.page_tokens*p.kv_heads*D;
  // This lane's softmax row (four lanes per row) and its visible key range.
  uint row=first_row+sg*8+lane/4;
  bool live=row<=last_row;
  uint position=live ? row_info[row].position : 0;
  uint low=p.window>0 && position+1>p.window ? position+1-p.window : 0;
  device const float* states=z+(min(row,last_row)*p.query_heads+head)*p.rank;
  threadgroup float* own=scratch[sg];
  // Query matrices, staged 8 x 8 at a time; rows past the block repeat its last row.
  float scale=rsqrt(float(D));
  simdgroup_float8x8 q[D/8], o[D/8];
  for(uint d=0;d<D/8;d++) {
    for(uint e=lane*2;e<lane*2+2;e++) {
      uint r=min(first_row+sg*8+e/8,last_row);
      own[e]=x[r*p.width+head*D+d*8+e%8]*scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(q[d],own,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    o[d]=make_filled_simdgroup_matrix<float,8,8>(0.0f);
  }
  for(uint e=lane*2;e<lane*2+2;e++) own[e]=0.0f;
  float running=-INFINITY, denominator=0;
  for(uint key=start;key<=top;key+=K) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage_kv<KV,D>(tile,pool,0,key,K,top,p,page_table,pages,kh,tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint c=0;c<K/8;c++) {
      simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.0f), kt;
      for(uint d=0;d<D/8;d++) {
        simdgroup_load(kt,tile+c*8*D+d*8,D,ulong2(0,0),true);
        simdgroup_multiply_accumulate(acc,q[d],kt,acc);
      }
      simdgroup_store(acc,scores[sg]+c*8,K);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* line=scores[sg]+(lane/4)*K+(lane%4)*C;
    float vals[C], local=-INFINITY;
    for(uint j=0;j<C;j++) {
      uint at=key+(lane%4)*C+j;
      float v=-INFINITY;
      if(live && at>=low && at<=position) {
        v=line[j];
        uint distance=position-at;
        if(distance<p.extent) {
          float term=0;
          for(uint r=0;r<p.rank;r++) term+=states[r]*weight(bias,r*p.extent+distance,4,p.encodings);
          v+=term;
        }
      }
      vals[j]=v; local=max(local,v);
    }
    local=max(local,simd_shuffle_xor(local,1));
    local=max(local,simd_shuffle_xor(local,2));
    float next=max(running,local);
    float rescale=next==-INFINITY ? 1.0f : exp(running-next), sum=0;
    for(uint j=0;j<C;j++) {
      float prob=vals[j]==-INFINITY ? 0.0f : exp(vals[j]-next);
      line[j]=prob; sum+=prob;
    }
    sum+=simd_shuffle_xor(sum,1);
    sum+=simd_shuffle_xor(sum,2);
    denominator=denominator*rescale+sum;
    running=next;
    if(lane%4==0) own[(lane/4)*9]=rescale;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 diagonal;
    simdgroup_load(diagonal,own,8);
    for(uint d=0;d<D/8;d++) simdgroup_multiply(o[d],diagonal,o[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    stage_kv<KV,D>(tile,pool,values,key,K,top,p,page_table,pages,kh,tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint c=0;c<K/8;c++) {
      simdgroup_float8x8 probs, v;
      simdgroup_load(probs,scores[sg]+c*8,K);
      for(uint d=0;d<D/8;d++) {
        simdgroup_load(v,tile+c*8*D+d*8,D);
        simdgroup_multiply_accumulate(o[d],probs,v,o[d]);
      }
    }
  }
  // A sink logit (slot 5) joins the denominator without a value. Each lane's two output
  // elements per 8 x 8 matrix lie in its own softmax row.
  float sink=p.sinks!=0 && live ? u[row*p.query_heads+head] : -INFINITY;
  float best=max(running,sink);
  float total=denominator*exp(running-best)+(p.sinks!=0 ? exp(sink-best) : 0.0f);
  float norm=live ? exp(running-best)/total : 0.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for(uint d=0;d<D/8;d++) {
    simdgroup_store(o[d],own,8);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(live) for(uint e=lane*2;e<lane*2+2;e++) out[row*p.width+head*D+d*8+e%8]=own[e]*norm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
#define ATTENTION_BLOCK(NAME, TYPE, DIM) \
template [[host_name("attention_block_" NAME "_" #DIM)]] kernel void attention_block<TYPE,DIM>(BUFFERS(AttentionArgs), uint, uint, uint, uint);
ATTENTION_BLOCK("f32", float, 64)
ATTENTION_BLOCK("f32", float, 128)
ATTENTION_BLOCK("f32", float, 256)
ATTENTION_BLOCK("f16", half, 64)
ATTENTION_BLOCK("f16", half, 128)
ATTENTION_BLOCK("f16", half, 256)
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
