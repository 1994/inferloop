// Elementwise and per-row operators: activations, products, scales, softcaps, splits, gathers.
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
kernel void split(BUFFERS(SplitArgs), THREAD) {
  if(t>=p.width*s.rows) return;
  uint row=t/p.width, col=t%p.width;
  out[t]=x[row*(p.width/p.part_width)*p.source_width+(col/p.part_width)*p.source_width+p.offset+col%p.part_width];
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
// Embedding gathers decode the table row in its storage encoding (dense or grouped).
kernel void embedding(BUFFERS(EmbeddingArgs), THREAD) {
  if(t<p.width*s.rows)
    out[t]=matrix_value(x,row_info[t/p.width].token,t%p.width,p.width,p.encodings&INFER_ENCODING_MASK);
}
