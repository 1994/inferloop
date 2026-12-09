// Weight storage decoders: GGML grouped-integer and MLX affine blocks, and per-value access.
// GGML grouped-integer blocks, decoded exactly as infer_format's reference decoder: a value is
// factor * (code - zero) or factor * code - bias. `span(row, chunk)` resolves one 32-value chunk's
// block and sub-block scales once; `Span::decode(at, n, out)` then fills `n` values from offset
// `at` of that chunk, so a kernel can walk a chunk in pieces without re-reading its scales.
// Rows are whole blocks, so a row of `width` values is width / values() blocks.
inline float half_at(device const uchar* p) { return float(*reinterpret_cast<device const half*>(p)); }
inline uint word_at(device const uchar* p) { return uint(p[0])|uint(p[1])<<8|uint(p[2])<<16|uint(p[3])<<24; }
inline float accumulate4(float sum, float4 a, float4 b) {
  return fma(a.w,b.w,fma(a.z,b.z,fma(a.y,b.y,fma(a.x,b.x,sum))));
}
// The whole-chunk and single-value forms every block type derives from its Span.
#define SPAN_VALUES \
  static void decode(device const uchar* row, uint chunk, thread float* out) { span(row,chunk).decode(0,32,out); } \
  static float value(device const uchar* row, uint at) { float v; span(row,at/32).decode(at%32,1,&v); return v; }
// `accumulate(row, chunk, a, asum, sum)` adds one 32-value chunk's dot product with the
// activations at `a` (eight float4, summing to `asum`) to `sum`. The default decodes the chunk and
// applies it value by value; low-bit formats override it with a vectorized form that factors
// the chunk's scale and offset out of the sum, because decoding dominates their GEMV cost.
// `preload()` says whether a kernel should hold the chunk's activations in registers: the
// vectorized forms gain from it, while heavier decoders lose occupancy to the extra registers.
#define SPAN_ACCUMULATE(PRELOAD) \
  static constexpr bool preload() { return PRELOAD; } \
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) { \
    float values[32]; decode(row, chunk, values); \
    for(uint q=0;q<8;q++) sum=accumulate4(sum,a[q],float4(values[4*q],values[4*q+1],values[4*q+2],values[4*q+3])); \
    return sum; \
  }
#define SPAN_FORMS SPAN_VALUES SPAN_ACCUMULATE(false)
// Light decoders whose GEMV also gains from register-held activations.
#define SPAN_FORMS_PRELOAD SPAN_VALUES SPAN_ACCUMULATE(true)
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
  SPAN_FORMS_PRELOAD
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
  SPAN_FORMS_PRELOAD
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
  SPAN_FORMS_PRELOAD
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
  SPAN_FORMS_PRELOAD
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
      // Whole aligned pairs read both bytes of low and high as one 16-bit load each (the block
      // keeps every field at an even offset); the arithmetic per value is unchanged.
      if((at|n)%2==0) {
        device const ushort* low2=reinterpret_cast<device const ushort*>(low);
        device const ushort* high2=reinterpret_cast<device const ushort*>(high);
        uint shift=part<2 ? 0 : 4, hshift=2*part;
        for(uint i=at;i<at+n;i+=2) {
          uint l=low2[i/2], h=high2[i/2];
          float scale=d*float(scales[i/16]);
          uint c0=((l>>shift)&15)|((h>>hshift)&3)<<4, c1=((l>>(8+shift))&15)|((h>>(8+hshift))&3)<<4;
          out[i-at]=scale*float(int(c0)-32);
          out[i-at+1]=scale*float(int(c1)-32);
        }
        return;
      }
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
// Codebook formats (infer_codebooks.h): a value is a grid magnitude times its group scale, with
// the sign applied after the product, as ggml rounds it.
inline float signed_product(float scale, uint magnitude, bool negative) {
  float value=scale*float(magnitude);
  return negative ? -value : value;
}
inline uint grid_byte(infer_u64 entry, uint j) { return uint(entry>>(8*j))&255; }
// Four unsigned or signed bytes of a little-endian word as floats, first byte in x.
inline float4 bytes4(uint word) { return float4(as_type<uchar4>(word)); }
inline float4 chars4(uint word) { return float4(as_type<char4>(word)); }
// Negates the lanes whose bit is set in the low four bits of `mask`.
inline float4 flip4(float4 v, uint mask) { return select(v,-v,(uint4(mask)&uint4(1,2,4,8))!=0u); }
// Dot product of eight grid magnitudes, signed by `mask`'s eight bits, with two float4.
template<typename A> inline float signed_grid8(infer_u64 entry, uint mask, A a) {
  return dot(flip4(bytes4(uint(entry)),mask),a[0])+dot(flip4(bytes4(uint(entry>>32)),mask>>4),a[1]);
}
struct IQ2_XXSBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 66; }
  struct Span {
    device const uchar* q; uint signs; float db;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, octet=v/8, j=v%8;
        uint mask=infer_sign_mask((signs>>(7*octet))&127);
        out[i]=signed_product(db,grid_byte(INFER_IQ2_XXS_GRID[q[octet]],j),(mask>>j)&1);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*66; device const uchar* q=b+2+(chunk%8)*8;
    uint signs=word_at(q+4);
    return {q, signs, half_at(b)*(0.5f+float(signs>>28))*0.25f};
  }
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot8=0;
    for(uint o=0;o<4;o++) dot8+=signed_grid8(INFER_IQ2_XXS_GRID[c.q[o]],infer_sign_mask((c.signs>>(7*o))&127),a+2*o);
    return fma(c.db,dot8,sum);
  }
  SPAN_VALUES
};
// IQ2_XS and IQ2_S scale each 16 values: a 32-value chunk carries two scales.
struct IQ2_XSBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 74; }
  struct Span {
    device const uchar* q; float db[2];
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, octet=v/8, j=v%8;
        uint code=uint(q[2*octet])|uint(q[2*octet+1])<<8;
        uint mask=infer_sign_mask(code>>9);
        out[i]=signed_product(db[octet/2],grid_byte(INFER_IQ2_XS_GRID[code&511],j),(mask>>j)&1);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*74; uint sub=chunk%8, s=b[66+sub]; float d=half_at(b);
    return {b+2+sub*8, {d*(0.5f+float(s&15))*0.25f, d*(0.5f+float(s>>4))*0.25f}};
  }
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot8[2]={0,0};
    for(uint o=0;o<4;o++) {
      uint code=uint(c.q[2*o])|uint(c.q[2*o+1])<<8;
      dot8[o/2]+=signed_grid8(INFER_IQ2_XS_GRID[code&511],infer_sign_mask(code>>9),a+2*o);
    }
    return fma(c.db[1],dot8[1],fma(c.db[0],dot8[0],sum));
  }
  SPAN_VALUES
};
struct IQ2_SBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 82; }
  struct Span {
    device const uchar* low; device const uchar* signs; uint high; float db[2];
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, octet=v/8, j=v%8;
        uint index=uint(low[octet])|((high<<(8-2*octet))&0x300);
        out[i]=signed_product(db[octet/2],grid_byte(INFER_IQ2_S_GRID[index],j),(signs[octet]>>j)&1);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*82; uint sub=chunk%8, s=b[74+sub]; float d=half_at(b);
    return {b+2+sub*4, b+34+sub*4, uint(b[66+sub]),
            {d*(0.5f+float(s&15))*0.25f, d*(0.5f+float(s>>4))*0.25f}};
  }
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot8[2]={0,0};
    for(uint o=0;o<4;o++) {
      uint index=uint(c.low[o])|((c.high<<(8-2*o))&0x300);
      dot8[o/2]+=signed_grid8(INFER_IQ2_S_GRID[index],c.signs[o],a+2*o);
    }
    return fma(c.db[1],dot8[1],fma(c.db[0],dot8[0],sum));
  }
  SPAN_VALUES
};
struct IQ3_XXSBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 98; }
  struct Span {
    device const uchar* q; uint signs; float db;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, octet=v/8, j=v%8;
        uint mask=infer_sign_mask((signs>>(7*octet))&127);
        uint entry=INFER_IQ3_XXS_GRID[q[2*octet+j/4]];
        out[i]=signed_product(db,(entry>>(8*(j%4)))&255,(mask>>j)&1);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*98; uint sub=chunk%8, signs=word_at(b+66+4*sub);
    return {b+2+sub*8, signs, half_at(b)*(0.5f+float(signs>>28))*0.5f};
  }
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot8=0;
    for(uint o=0;o<4;o++) {
      uint mask=infer_sign_mask((c.signs>>(7*o))&127);
      dot8+=dot(flip4(bytes4(INFER_IQ3_XXS_GRID[c.q[2*o]]),mask),a[2*o])
           +dot(flip4(bytes4(INFER_IQ3_XXS_GRID[c.q[2*o+1]]),mask>>4),a[2*o+1]);
    }
    return fma(c.db,dot8,sum);
  }
  SPAN_VALUES
};
// IQ1_S: ternary grid values shifted by a signed 1/8 per 32 values, `dl * (grid + delta)`.
struct IQ1_SBlocks {
  static uint values() { return 256; }
  static uint bytes() { return 50; }
  struct Span {
    device const uchar* low; uint high; float dl, delta;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, octet=v/8, j=v%8;
        uint index=uint(low[octet])|((high>>(3*octet))&7)<<8;
        char value=as_type<char>(uchar(grid_byte(INFER_IQ1_S_GRID[index],j)));
        out[i]=dl*(float(value)+delta);
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/8)*50; uint sub=chunk%8;
    uint high=uint(b[34+2*sub])|uint(b[35+2*sub])<<8;
    return {b+2+sub*4, high, half_at(b)*float(2*((high>>12)&7)+1), (high&0x8000)!=0 ? -0.125f : 0.125f};
  }
  // dl * sum((grid + delta) * a) = dl * (sum(grid * a) + delta * asum).
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot8=0;
    for(uint o=0;o<4;o++) {
      infer_u64 entry=INFER_IQ1_S_GRID[uint(c.low[o])|((c.high>>(3*o))&7)<<8];
      dot8+=dot(chars4(uint(entry)),a[2*o])+dot(chars4(uint(entry>>32)),a[2*o+1]);
    }
    return fma(c.dl,fma(c.delta,asum,dot8),sum);
  }
  SPAN_VALUES
};
// FP4 formats store doubled E2M1 values; their scales decode halved, as ggml does.
inline float e8m0_half(uint e) { return as_type<float>(e<2 ? 0x00200000u<<e : (e-1)<<23); }
inline float ue4m3_half(uint x) {
  if(x==0 || x==0x7F) return 0.0f;
  int exponent=int((x>>3)&15); float mantissa=float(x&7);
  float raw=exponent==0 ? ldexp(mantissa,-9) : ldexp(1.0f+mantissa/8.0f,exponent-7);
  return raw*0.5f;
}
inline float fp4(uint nibble) { return float(INFER_FP4_DOUBLED[nibble]); }
inline float4 fp4x4(uchar4 n) { return float4(fp4(n.x),fp4(n.y),fp4(n.z),fp4(n.w)); }
struct MXFP4Blocks {
  static uint values() { return 32; }
  static uint bytes() { return 17; }
  struct Span {
    device const uchar* q; float d;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) { uint v=at+i, byte=q[v%16]; out[i]=fp4(v<16 ? byte&15 : byte>>4)*d; }
    }
  };
  static Span span(device const uchar* row, uint chunk) { device const uchar* b=row+chunk*17; return {b+1, e8m0_half(b[0])}; }
  // Low nibbles hold values 0..15 and high nibbles 16..31.
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot32=0;
    for(uint i=0;i<4;i++) {
      uchar4 q=uchar4(c.q[4*i],c.q[4*i+1],c.q[4*i+2],c.q[4*i+3]);
      dot32+=dot(fp4x4(q&uchar4(15)),a[i])+dot(fp4x4(q>>4),a[4+i]);
    }
    return fma(c.d,dot32,sum);
  }
  SPAN_VALUES
};
// NVFP4: a 32-value chunk is half of a 64-value block and two of its 16-value scales.
struct NVFP4Blocks {
  static uint values() { return 64; }
  static uint bytes() { return 36; }
  struct Span {
    device const uchar* q; float d[2];
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) {
        uint v=at+i, sub=v/16, j=v%16, byte=q[sub*8+j%8];
        out[i]=fp4(j<8 ? byte&15 : byte>>4)*d[sub];
      }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/2)*36; uint half_block=chunk%2;
    return {b+4+half_block*16, {ue4m3_half(b[2*half_block]), ue4m3_half(b[2*half_block+1])}};
  }
  // Each 16-value scale covers eight bytes: low nibbles are its values 0..7, high 8..15.
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk);
    for(uint h=0;h<2;h++) {
      float dot16=0;
      for(uint i=0;i<2;i++) {
        device const uchar* p=c.q+8*h+4*i;
        uchar4 q=uchar4(p[0],p[1],p[2],p[3]);
        dot16+=dot(fp4x4(q&uchar4(15)),a[4*h+i])+dot(fp4x4(q>>4),a[4*h+2+i]);
      }
      sum=fma(c.d[h],dot16,sum);
    }
    return sum;
  }
  SPAN_VALUES
};
// Q2_0: 2-bit codes for -1..2 with one F16 scale per 64 values.
struct Q2_0Blocks {
  static uint values() { return 64; }
  static uint bytes() { return 18; }
  struct Span {
    device const uchar* q; float d;
    void decode(uint at, uint n, thread float* out) const {
      for(uint i=0;i<n;i++) { uint v=at+i; out[i]=float(int((q[v/4]>>(2*(v%4)))&3)-1)*d; }
    }
  };
  static Span span(device const uchar* row, uint chunk) {
    device const uchar* b=row+(chunk/2)*18; return {b+2+(chunk%2)*8, half_at(b)};
  }
  // d * sum((code - 1) * a) = d * (sum(code * a) - asum); byte i holds values 4i..4i+3.
  static constexpr bool preload() { return true; }
  template<typename A> static float accumulate(device const uchar* row, uint chunk, A a, float asum, float sum) {
    Span c=span(row,chunk); float dot32=0;
    for(uint i=0;i<8;i++) dot32+=dot(float4((uint4(c.q[i])>>uint4(0,2,4,6))&3u),a[i]);
    return fma(c.d,dot32-asum,sum);
  }
  SPAN_VALUES
};
// Every block storage Metal executes: kernel-name suffix, decoder and encoding code. Kernel
// families instantiate one entry point per format from this list.
#define BLOCK_FORMATS(X) \
  X("q4_0", Q4_0Blocks, INFER_ENCODING_Q4_0) \
  X("q4_1", Q4_1Blocks, INFER_ENCODING_Q4_1) \
  X("q5_0", Q5_0Blocks, INFER_ENCODING_Q5_0) \
  X("q5_1", Q5_1Blocks, INFER_ENCODING_Q5_1) \
  X("q8_0", Q8_0Blocks, INFER_ENCODING_Q8_0) \
  X("q4_k", Q4_KBlocks, INFER_ENCODING_Q4_K) \
  X("q5_k", Q5_KBlocks, INFER_ENCODING_Q5_K) \
  X("q6_k", Q6_KBlocks, INFER_ENCODING_Q6_K) \
  X("iq2_xxs", IQ2_XXSBlocks, INFER_ENCODING_IQ2_XXS) \
  X("iq2_xs", IQ2_XSBlocks, INFER_ENCODING_IQ2_XS) \
  X("iq3_xxs", IQ3_XXSBlocks, INFER_ENCODING_IQ3_XXS) \
  X("iq1_s", IQ1_SBlocks, INFER_ENCODING_IQ1_S) \
  X("iq4_nl", IQ4_NLBlocks, INFER_ENCODING_IQ4_NL) \
  X("iq2_s", IQ2_SBlocks, INFER_ENCODING_IQ2_S) \
  X("iq4_xs", IQ4_XSBlocks, INFER_ENCODING_IQ4_XS) \
  X("mxfp4", MXFP4Blocks, INFER_ENCODING_MXFP4) \
  X("nvfp4", NVFP4Blocks, INFER_ENCODING_NVFP4) \
  X("q2_0", Q2_0Blocks, INFER_ENCODING_Q2_0) \
  X("affine4g32", Affine4G32Blocks, INFER_ENCODING_AFFINE4G32) \
  X("affine4g64", Affine4G64Blocks, INFER_ENCODING_AFFINE4G64) \
  X("affine4g128", Affine4G128Blocks, INFER_ENCODING_AFFINE4G128) \
  X("affine8g32", Affine8G32Blocks, INFER_ENCODING_AFFINE8G32) \
  X("affine8g64", Affine8G64Blocks, INFER_ENCODING_AFFINE8G64) \
  X("affine8g128", Affine8G128Blocks, INFER_ENCODING_AFFINE8G128)
// The value at (row, col) of a `width`-wide matrix in any storage encoding.
inline float matrix_value(device const float* data, uint row, uint col, uint width, uint encoding) {
  device const uchar* bytes=reinterpret_cast<device const uchar*>(data);
  switch(encoding) {
#define BLOCK_VALUE(NAME, TYPE, CODE) case CODE: return TYPE::value(bytes+row*(width/TYPE::values())*TYPE::bytes(), col);
    BLOCK_FORMATS(BLOCK_VALUE)
    default: {
      uint at=row*width+col;
      if(encoding==INFER_ENCODING_BF16) return as_type<float>(uint(reinterpret_cast<device const ushort*>(data)[at])<<16);
      if(encoding==INFER_ENCODING_F16) return float(reinterpret_cast<device const half*>(data)[at]);
      return data[at];
    }
  }
}
