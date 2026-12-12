#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    reason = "test patterns and independent reference scalar math use short math symbols"
)]
use super::{VocoderProgram, VocoderState};
use crate::device::CudaDevice;
use crate::loading::LoadedVocoder;
use infer_core::{Error, Result};
use infer_cuda_kernels::runtime::bf16;
use infer_ir::{
    CausalConv1dLayer, CausalTransConv1dLayer, CodebookEmbed, ConvNeXtBlockSpec, DecoderBlockSpec,
    DecoderResidualSpec, SnakeBetaParams, StreamingVocoder, UpsampleStageSpec,
    VocoderAttentionLayer, VocoderPreTransformer,
};
use infer_reference_ops::erf;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::path::Path;
use std::time::Instant;

fn synthetic_spec() -> StreamingVocoder {
    let conv1d = |in_c, out_c, k, d, g, tag: &str| CausalConv1dLayer {
        in_channels: in_c,
        out_channels: out_c,
        kernel: k,
        dilation: d,
        groups: g,
        weight: format!("{tag}.weight"),
        bias: format!("{tag}.bias"),
    };
    let snake = |c, tag: &str| SnakeBetaParams {
        channels: c,
        alpha: format!("{tag}.alpha"),
        beta: format!("{tag}.beta"),
    };
    let pre_layers = (0..2)
        .map(|l| VocoderAttentionLayer {
            input_norm: format!("pt.{l}.in_norm"),
            q_proj: format!("pt.{l}.q"),
            k_proj: format!("pt.{l}.k"),
            v_proj: format!("pt.{l}.v"),
            o_proj: format!("pt.{l}.o"),
            attn_scale: format!("pt.{l}.as"),
            post_norm: format!("pt.{l}.post_norm"),
            gate_proj: format!("pt.{l}.gate"),
            up_proj: format!("pt.{l}.up"),
            down_proj: format!("pt.{l}.down"),
            mlp_scale: format!("pt.{l}.ms"),
        })
        .collect();
    let upsample = vec![UpsampleStageSpec {
        transconv: CausalTransConv1dLayer {
            in_channels: 32,
            out_channels: 32,
            kernel: 2,
            stride: 2,
            weight: "up0.tc.w".into(),
            bias: "up0.tc.b".into(),
        },
        convnext: ConvNeXtBlockSpec {
            channels: 32,
            intermediate: 64,
            norm_eps: 1e-6,
            dwconv: conv1d(32, 32, 7, 1, 32, "up0.dw"),
            norm_weight: "up0.nw".into(),
            norm_bias: "up0.nb".into(),
            pwconv1_weight: "up0.pw1.w".into(),
            pwconv1_bias: "up0.pw1.b".into(),
            pwconv2_weight: "up0.pw2.w".into(),
            pwconv2_bias: "up0.pw2.b".into(),
            gamma: "up0.gamma".into(),
        },
    }];
    let decoder_blocks = [(32usize, 16usize, 3usize), (16usize, 8usize, 2usize)]
        .into_iter()
        .enumerate()
        .map(|(i, (in_c, out_c, rate))| DecoderBlockSpec {
            act: snake(in_c, &format!("dec{i}.act")),
            transconv: CausalTransConv1dLayer {
                in_channels: in_c,
                out_channels: out_c,
                kernel: 2 * rate,
                stride: rate,
                weight: format!("dec{i}.tc.w"),
                bias: format!("dec{i}.tc.b"),
            },
            residuals: [1usize, 3usize]
                .into_iter()
                .map(|d| DecoderResidualSpec {
                    act1: snake(out_c, &format!("dec{i}.r{d}.a1")),
                    conv1: conv1d(out_c, out_c, 7, d, 1, &format!("dec{i}.r{d}.c1")),
                    act2: snake(out_c, &format!("dec{i}.r{d}.a2")),
                    conv2: conv1d(out_c, out_c, 1, 1, 1, &format!("dec{i}.r{d}.c2")),
                })
                .collect(),
        })
        .collect();
    StreamingVocoder {
        embedding: CodebookEmbed {
            weight: "embed.w".into(),
            num_quantizers: 4,
            codebook_size: 16,
            hidden_size: 32,
        },
        pre_transformer: VocoderPreTransformer {
            layers: pre_layers,
            final_norm: "pt.final".into(),
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 2,
            kv_heads: 2,
            head_dim: 16,
            sliding_window: 4,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        upsample,
        input_conv: conv1d(32, 32, 7, 1, 1, "dec.in"),
        decoder_blocks,
        output_act: snake(8, "dec.out_act"),
        output_conv: conv1d(8, 1, 7, 1, 1, "dec.out"),
        sample_rate: 24_000,
        clamp_abs: 1.0,
    }
}

fn pattern(len: usize, seed: usize, scale: f64) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let v = (((i.wrapping_mul(37).wrapping_add(seed * 19)) % 89) as f64 - 44.0) * scale;
            bf16::from_f32(v as f32).to_f32()
        })
        .collect()
}

fn ones_or_const(len: usize, val: f32) -> Vec<f32> {
    vec![bf16::from_f32(val).to_f32(); len]
}

fn synthetic_weights(v: &StreamingVocoder) -> BTreeMap<String, Vec<f32>> {
    let mut m = BTreeMap::new();
    let e = &v.embedding;
    m.insert(
        e.weight.clone(),
        pattern(e.num_quantizers * e.codebook_size * e.hidden_size, 1, 0.03),
    );
    let pt = &v.pre_transformer;
    let h = pt.hidden_size;
    let inter = pt.intermediate_size;
    for (idx, l) in pt.layers.iter().enumerate() {
        m.insert(l.input_norm.clone(), ones_or_const(h, 1.0));
        m.insert(l.q_proj.clone(), pattern(h * h, 10 + idx, 0.02));
        m.insert(l.k_proj.clone(), pattern(h * h, 20 + idx, 0.02));
        m.insert(l.v_proj.clone(), pattern(h * h, 30 + idx, 0.02));
        m.insert(l.o_proj.clone(), pattern(h * h, 40 + idx, 0.02));
        m.insert(l.attn_scale.clone(), ones_or_const(h, 0.5));
        m.insert(l.post_norm.clone(), ones_or_const(h, 1.0));
        m.insert(l.gate_proj.clone(), pattern(inter * h, 50 + idx, 0.02));
        m.insert(l.up_proj.clone(), pattern(inter * h, 60 + idx, 0.02));
        m.insert(l.down_proj.clone(), pattern(h * inter, 70 + idx, 0.02));
        m.insert(l.mlp_scale.clone(), ones_or_const(h, 0.5));
    }
    m.insert(pt.final_norm.clone(), ones_or_const(h, 1.0));
    for (i, st) in v.upsample.iter().enumerate() {
        let tc = &st.transconv;
        m.insert(
            tc.weight.clone(),
            pattern(tc.in_channels * tc.out_channels * tc.kernel, 100 + i, 0.03),
        );
        m.insert(tc.bias.clone(), pattern(tc.out_channels, 110 + i, 0.01));
        let cn = &st.convnext;
        m.insert(
            cn.dwconv.weight.clone(),
            pattern(cn.channels * cn.dwconv.kernel, 120 + i, 0.03),
        );
        m.insert(cn.dwconv.bias.clone(), pattern(cn.channels, 125 + i, 0.01));
        m.insert(cn.norm_weight.clone(), ones_or_const(cn.channels, 1.0));
        m.insert(cn.norm_bias.clone(), pattern(cn.channels, 130 + i, 0.01));
        m.insert(
            cn.pwconv1_weight.clone(),
            pattern(cn.intermediate * cn.channels, 135 + i, 0.02),
        );
        m.insert(
            cn.pwconv1_bias.clone(),
            pattern(cn.intermediate, 140 + i, 0.01),
        );
        m.insert(
            cn.pwconv2_weight.clone(),
            pattern(cn.channels * cn.intermediate, 145 + i, 0.02),
        );
        m.insert(cn.pwconv2_bias.clone(), pattern(cn.channels, 150 + i, 0.01));
        m.insert(cn.gamma.clone(), ones_or_const(cn.channels, 0.25));
    }
    let ic = &v.input_conv;
    m.insert(
        ic.weight.clone(),
        pattern(ic.out_channels * ic.in_channels * ic.kernel, 200, 0.02),
    );
    m.insert(ic.bias.clone(), pattern(ic.out_channels, 201, 0.01));
    for (bi, b) in v.decoder_blocks.iter().enumerate() {
        m.insert(b.act.alpha.clone(), pattern(b.act.channels, 300 + bi, 0.1));
        m.insert(b.act.beta.clone(), pattern(b.act.channels, 310 + bi, 0.1));
        let tc = &b.transconv;
        m.insert(
            tc.weight.clone(),
            pattern(tc.in_channels * tc.out_channels * tc.kernel, 320 + bi, 0.02),
        );
        m.insert(tc.bias.clone(), pattern(tc.out_channels, 330 + bi, 0.01));
        for (ri, r) in b.residuals.iter().enumerate() {
            let s = 400 + bi * 20 + ri * 5;
            m.insert(r.act1.alpha.clone(), pattern(r.act1.channels, s, 0.1));
            m.insert(r.act1.beta.clone(), pattern(r.act1.channels, s + 1, 0.1));
            m.insert(
                r.conv1.weight.clone(),
                pattern(
                    r.conv1.out_channels * r.conv1.in_channels * r.conv1.kernel,
                    s + 2,
                    0.02,
                ),
            );
            m.insert(
                r.conv1.bias.clone(),
                pattern(r.conv1.out_channels, s + 3, 0.01),
            );
            m.insert(r.act2.alpha.clone(), pattern(r.act2.channels, s + 4, 0.1));
            m.insert(r.act2.beta.clone(), pattern(r.act2.channels, s + 5, 0.1));
            m.insert(
                r.conv2.weight.clone(),
                pattern(
                    r.conv2.out_channels * r.conv2.in_channels * r.conv2.kernel,
                    s + 6,
                    0.02,
                ),
            );
            m.insert(
                r.conv2.bias.clone(),
                pattern(r.conv2.out_channels, s + 7, 0.01),
            );
        }
    }
    m.insert(
        v.output_act.alpha.clone(),
        pattern(v.output_act.channels, 500, 0.1),
    );
    m.insert(
        v.output_act.beta.clone(),
        pattern(v.output_act.channels, 501, 0.1),
    );
    m.insert(
        v.output_conv.weight.clone(),
        pattern(
            v.output_conv.out_channels * v.output_conv.in_channels * v.output_conv.kernel,
            502,
            0.03,
        ),
    );
    m.insert(v.output_conv.bias.clone(), ones_or_const(1, 0.0));
    m
}

fn cpu_rmsnorm(x: &[f64], w: &[f32], cols: usize, eps: f32) -> Vec<f64> {
    x.chunks_exact(cols)
        .flat_map(|row| {
            let ss: f64 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / cols as f64 + f64::from(eps)).sqrt();
            row.iter()
                .zip(w)
                .map(move |(v, wt)| v * inv * f64::from(*wt))
        })
        .collect()
}

fn cpu_linear(
    x: &[f64],
    w: &[f32],
    bias: Option<&[f32]>,
    rows: usize,
    out_c: usize,
    in_c: usize,
) -> Vec<f64> {
    let mut out = vec![0.0; rows * out_c];
    for r in 0..rows {
        for oc in 0..out_c {
            let mut acc = bias.map_or(0.0, |b| f64::from(b[oc]));
            for ic in 0..in_c {
                acc += x[r * in_c + ic] * f64::from(w[oc * in_c + ic]);
            }
            out[r * out_c + oc] = acc;
        }
    }
    out
}

fn cpu_causal_conv_seq(
    x: &[f64],
    len: usize,
    spec: &CausalConv1dLayer,
    w: &[f32],
    b: &[f32],
) -> Vec<f64> {
    let in_per_g = spec.in_channels / spec.groups;
    let out_per_g = spec.out_channels / spec.groups;
    let mut out = vec![0.0; len * spec.out_channels];
    for t in 0..len {
        for oc in 0..spec.out_channels {
            let g = oc / out_per_g;
            let mut acc = f64::from(b[oc]);
            for ic_l in 0..in_per_g {
                let ic = g * in_per_g + ic_l;
                for j in 0..spec.kernel {
                    let back = (spec.kernel - 1 - j) * spec.dilation;
                    if let Some(src_t) = t.checked_sub(back) {
                        let wv = w[(oc * in_per_g + ic_l) * spec.kernel + j];
                        acc += x[src_t * spec.in_channels + ic] * f64::from(wv);
                    }
                }
            }
            out[t * spec.out_channels + oc] = acc;
        }
    }
    out
}

fn cpu_causal_transconv_seq(
    x: &[f64],
    len: usize,
    spec: &CausalTransConv1dLayer,
    w: &[f32],
    b: &[f32],
) -> (Vec<f64>, usize) {
    let raw_len = (len - 1) * spec.stride + spec.kernel;
    let mut raw = vec![0.0; raw_len * spec.out_channels];
    for t in 0..raw_len {
        for (oc, &bv) in b.iter().enumerate() {
            raw[t * spec.out_channels + oc] = f64::from(bv);
        }
    }
    for i_t in 0..len {
        for k in 0..spec.kernel {
            let o_t = i_t * spec.stride + k;
            for ic in 0..spec.in_channels {
                for oc in 0..spec.out_channels {
                    raw[o_t * spec.out_channels + oc] += x[i_t * spec.in_channels + ic]
                        * f64::from(w[(ic * spec.out_channels + oc) * spec.kernel + k]);
                }
            }
        }
    }
    let trim = spec.kernel - spec.stride;
    let out_len = len * spec.stride - trim;
    let kept = raw[trim * spec.out_channels..(trim + out_len) * spec.out_channels].to_vec();
    (kept, out_len)
}

fn cpu_snake(x: &[f64], ch: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
    x.iter()
        .enumerate()
        .map(|(i, &xv)| {
            let c = i % ch;
            let s = (xv * f64::from(a[c]).exp()).sin();
            xv + (s * s) / (f64::from(b[c]).exp() + 1e-9)
        })
        .collect()
}

fn cpu_vocoder_whole(
    v: &StreamingVocoder,
    w: &BTreeMap<String, Vec<f32>>,
    codes: &[u32],
) -> Vec<f32> {
    let frames = codes.len() / v.embedding.num_quantizers;
    let pt = &v.pre_transformer;
    let h = pt.hidden_size;
    let emb_w = &w[&v.embedding.weight];
    let mut x = vec![0.0; frames * h];
    for f in 0..frames {
        for q in 0..v.embedding.num_quantizers {
            let row =
                q * v.embedding.codebook_size + codes[f * v.embedding.num_quantizers + q] as usize;
            for c in 0..h {
                x[f * h + c] += f64::from(emb_w[row * h + c]);
            }
        }
        for c in 0..h {
            x[f * h + c] /= v.embedding.num_quantizers as f64;
        }
    }
    let scale = 1.0 / (pt.head_dim as f64).sqrt();
    let half = pt.head_dim / 2;
    for l in &pt.layers {
        let norm_in = cpu_rmsnorm(&x, &w[&l.input_norm], h, pt.rms_norm_eps);
        let q_raw = cpu_linear(&norm_in, &w[&l.q_proj], None, frames, h, h);
        let k_raw = cpu_linear(
            &norm_in,
            &w[&l.k_proj],
            None,
            frames,
            pt.kv_heads * pt.head_dim,
            h,
        );
        let v_raw = cpu_linear(
            &norm_in,
            &w[&l.v_proj],
            None,
            frames,
            pt.kv_heads * pt.head_dim,
            h,
        );
        let mut q_rot = q_raw.clone();
        let mut k_rot = k_raw.clone();
        for t in 0..frames {
            for head in 0..pt.num_heads {
                for i in 0..half {
                    let ang = t as f64 / pt.rope_theta.powf((2 * i) as f64 / pt.head_dim as f64);
                    let (sv, cv) = ang.sin_cos();
                    let qb = (t * pt.num_heads + head) * pt.head_dim;
                    let (q0, q1) = (q_raw[qb + i], q_raw[qb + half + i]);
                    q_rot[qb + i] = q0 * cv - q1 * sv;
                    q_rot[qb + half + i] = q1 * cv + q0 * sv;
                    if head < pt.kv_heads {
                        let kb = (t * pt.kv_heads + head) * pt.head_dim;
                        let (k0, k1) = (k_raw[kb + i], k_raw[kb + half + i]);
                        k_rot[kb + i] = k0 * cv - k1 * sv;
                        k_rot[kb + half + i] = k1 * cv + k0 * sv;
                    }
                }
            }
        }
        let mut attn = vec![0.0; frames * h];
        for t in 0..frames {
            let start = t.saturating_sub(pt.sliding_window - 1);
            for head in 0..pt.num_heads {
                let kvh = head / (pt.num_heads / pt.kv_heads);
                let mut scores = Vec::with_capacity(t - start + 1);
                for kt in start..=t {
                    let mut d = 0.0;
                    for i in 0..pt.head_dim {
                        d += q_rot[(t * pt.num_heads + head) * pt.head_dim + i]
                            * k_rot[(kt * pt.kv_heads + kvh) * pt.head_dim + i];
                    }
                    scores.push(d * scale);
                }
                let max_s = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let denom: f64 = exps.iter().sum();
                for (off, e_val) in exps.iter().enumerate() {
                    let kt = start + off;
                    let prob = e_val / denom;
                    for i in 0..pt.head_dim {
                        attn[(t * pt.num_heads + head) * pt.head_dim + i] +=
                            prob * v_raw[(kt * pt.kv_heads + kvh) * pt.head_dim + i];
                    }
                }
            }
        }
        let o_out = cpu_linear(&attn, &w[&l.o_proj], None, frames, h, h);
        for i in 0..x.len() {
            x[i] += f64::from(w[&l.attn_scale][i % h]) * o_out[i];
        }
        let post = cpu_rmsnorm(&x, &w[&l.post_norm], h, pt.rms_norm_eps);
        let gate = cpu_linear(
            &post,
            &w[&l.gate_proj],
            None,
            frames,
            pt.intermediate_size,
            h,
        );
        let up = cpu_linear(&post, &w[&l.up_proj], None, frames, pt.intermediate_size, h);
        let act: Vec<f64> = gate
            .iter()
            .zip(up)
            .map(|(&g, u)| (g / (1.0 + (-g).exp())) * u)
            .collect();
        let down = cpu_linear(
            &act,
            &w[&l.down_proj],
            None,
            frames,
            h,
            pt.intermediate_size,
        );
        for i in 0..x.len() {
            x[i] += f64::from(w[&l.mlp_scale][i % h]) * down[i];
        }
    }
    let mut act = cpu_rmsnorm(&x, &w[&pt.final_norm], h, pt.rms_norm_eps);
    let mut len = frames;
    for st in &v.upsample {
        let (up, up_len) = cpu_causal_transconv_seq(
            &act,
            len,
            &st.transconv,
            &w[&st.transconv.weight],
            &w[&st.transconv.bias],
        );
        let cn = &st.convnext;
        let dw = cpu_causal_conv_seq(
            &up,
            up_len,
            &cn.dwconv,
            &w[&cn.dwconv.weight],
            &w[&cn.dwconv.bias],
        );
        let mut ln = vec![0.0; dw.len()];
        for (r_idx, row) in dw.chunks_exact(cn.channels).enumerate() {
            let mean = row.iter().sum::<f64>() / cn.channels as f64;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / cn.channels as f64;
            let inv = 1.0 / (var + f64::from(cn.norm_eps)).sqrt();
            for c in 0..cn.channels {
                ln[r_idx * cn.channels + c] =
                    (row[c] - mean) * inv * f64::from(w[&cn.norm_weight][c])
                        + f64::from(w[&cn.norm_bias][c]);
            }
        }
        let mut pw1 = cpu_linear(
            &ln,
            &w[&cn.pwconv1_weight],
            Some(&w[&cn.pwconv1_bias]),
            up_len,
            cn.intermediate,
            cn.channels,
        );
        for val in &mut pw1 {
            *val = 0.5 * *val * (1.0 + erf(*val * FRAC_1_SQRT_2));
        }
        let pw2 = cpu_linear(
            &pw1,
            &w[&cn.pwconv2_weight],
            Some(&w[&cn.pwconv2_bias]),
            up_len,
            cn.channels,
            cn.intermediate,
        );
        act = up
            .iter()
            .zip(pw2)
            .enumerate()
            .map(|(i, (u, p))| u + p * f64::from(w[&cn.gamma][i % cn.channels]))
            .collect();
        len = up_len;
    }
    act = cpu_causal_conv_seq(
        &act,
        len,
        &v.input_conv,
        &w[&v.input_conv.weight],
        &w[&v.input_conv.bias],
    );
    for b in &v.decoder_blocks {
        let sn = cpu_snake(&act, b.act.channels, &w[&b.act.alpha], &w[&b.act.beta]);
        let (mut blk, blk_len) = cpu_causal_transconv_seq(
            &sn,
            len,
            &b.transconv,
            &w[&b.transconv.weight],
            &w[&b.transconv.bias],
        );
        for r in &b.residuals {
            let a1 = cpu_snake(&blk, r.act1.channels, &w[&r.act1.alpha], &w[&r.act1.beta]);
            let c1 = cpu_causal_conv_seq(
                &a1,
                blk_len,
                &r.conv1,
                &w[&r.conv1.weight],
                &w[&r.conv1.bias],
            );
            let a2 = cpu_snake(&c1, r.act2.channels, &w[&r.act2.alpha], &w[&r.act2.beta]);
            let c2 = cpu_causal_conv_seq(
                &a2,
                blk_len,
                &r.conv2,
                &w[&r.conv2.weight],
                &w[&r.conv2.bias],
            );
            for i in 0..blk.len() {
                blk[i] += c2[i];
            }
        }
        act = blk;
        len = blk_len;
    }
    let out_a = cpu_snake(
        &act,
        v.output_act.channels,
        &w[&v.output_act.alpha],
        &w[&v.output_act.beta],
    );
    let pcm = cpu_causal_conv_seq(
        &out_a,
        len,
        &v.output_conv,
        &w[&v.output_conv.weight],
        &w[&v.output_conv.bias],
    );
    let clamp = f64::from(v.clamp_abs);
    pcm.into_iter()
        .map(|s| s.clamp(-clamp, clamp) as f32)
        .collect()
}

fn diff_stats(a: &[f32], b: &[f32]) -> (f32, f32, f64) {
    assert_eq!(
        a.len(),
        b.len(),
        "length mismatch: {} vs {}",
        a.len(),
        b.len()
    );
    let mut max_abs = 0.0_f32;
    let mut sum_abs = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += f64::from(d);
        dot += f64::from(x) * f64::from(y);
        na += f64::from(x) * f64::from(x);
        nb += f64::from(y) * f64::from(y);
    }
    let mean_abs = (sum_abs / a.len().max(1) as f64) as f32;
    let cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    (max_abs, mean_abs, cos)
}

fn run_chunked(
    program: &VocoderProgram,
    device: &CudaDevice,
    state: &mut VocoderState,
    codes: &[u32],
    chunks: &[usize],
) -> Result<Vec<f32>> {
    state.reset(device)?;
    let max_k = *chunks.iter().max().unwrap_or(&1);
    let mut ws = program.workspace(device, max_k)?;
    let q = program.vocoder().embedding.num_quantizers;
    let mut out = Vec::new();
    let mut pos = 0usize;
    for &k in chunks {
        let end = pos + k * q;
        out.extend_from_slice(&program.step(device, state, &mut ws, &codes[pos..end])?);
        pos = end;
    }
    assert_eq!(pos, codes.len());
    Ok(out)
}

#[test]
#[ignore = "cuda-device: requires a CUDA GPU"]
fn synthetic_vocoder_matches_cpu_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let spec = synthetic_spec();
    let weights = synthetic_weights(&spec);
    let program = VocoderProgram::new_with_chunk(
        &device,
        spec.clone(),
        |slot, _| Ok(weights[slot].clone()),
        1,
    )?;
    let mut state = program.new_state(&device)?;
    let frames = 8usize;
    let codes: Vec<u32> = (0..frames * spec.embedding.num_quantizers)
        .map(|i| ((i * 5 + 3) % spec.embedding.codebook_size) as u32)
        .collect();
    let expected = cpu_vocoder_whole(&spec, &weights, &codes);
    let whole = run_chunked(&program, &device, &mut state, &codes, &[frames])?;
    let chunked = run_chunked(&program, &device, &mut state, &codes, &[1, 2, 3, 2])?;
    let (max_w, mean_w, cos_w) = diff_stats(&whole, &expected);
    let (max_c, mean_c, cos_c) = diff_stats(&chunked, &whole);
    eprintln!(
        "synthetic whole vs cpu: len={} max={max_w:.6} mean={mean_w:.6} cos={cos_w:.6}",
        whole.len()
    );
    eprintln!(
        "synthetic [1,2,3,2] vs [8]: len={} max={max_c:.6} mean={mean_c:.6} cos={cos_c:.6}",
        chunked.len()
    );
    assert_eq!(whole.len(), expected.len());
    assert_eq!(chunked.len(), expected.len());
    assert!(cos_w > 0.999 && max_w < 0.05);
    assert!(cos_c > 0.9999 && max_c < 0.01);
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA GPU"]
fn synthetic_vocoder_streaming_equivalence() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let spec = synthetic_spec();
    let weights = synthetic_weights(&spec);
    let program = VocoderProgram::new_with_chunk(
        &device,
        spec.clone(),
        |slot, _| Ok(weights[slot].clone()),
        1,
    )?;
    let mut state = program.new_state(&device)?;
    let frames = 12usize;
    let codes: Vec<u32> = (0..frames * spec.embedding.num_quantizers)
        .map(|i| ((i * 7 + 1) % spec.embedding.codebook_size) as u32)
        .collect();
    let base = run_chunked(&program, &device, &mut state, &codes, &[frames])?;
    for chunks in [vec![1; 12], vec![3; 4], vec![1, 2, 4, 5]] {
        let got = run_chunked(&program, &device, &mut state, &codes, &chunks)?;
        let (max_d, mean_d, cos_d) = diff_stats(&got, &base);
        eprintln!("synthetic {chunks:?} vs [12]: max={max_d:.6} mean={mean_d:.6} cos={cos_d:.6}");
        assert_eq!(got.len(), base.len());
        assert!(cos_d > 0.9999 && max_d < 0.01);
    }
    Ok(())
}

#[test]
#[ignore = "cuda-model: requires Qwen3-Omni code2wav checkpoint on CUDA GPU"]
fn qwen3_omni_code2wav_streaming_equivalence_and_hf_parity() -> Result<()> {
    let root = Path::new("/home/r/models/Qwen3-Omni-30B-A3B-Instruct-NVFP4/code2wav");
    if !root.exists() {
        eprintln!("skipping: {} missing", root.display());
        return Ok(());
    }
    let device = CudaDevice::new(0)?;
    let program = LoadedVocoder::open(&device, root)?;
    let mut state = program.new_state(&device)?;
    eprintln!(
        "Loaded Qwen3-Omni code2wav: default_chunk_frames={}, carried_bytes={}",
        program.default_chunk_frames(),
        program.carried_bytes()?
    );
    let frames = 20usize;
    let q = program.vocoder().embedding.num_quantizers;
    let cb = program.vocoder().embedding.codebook_size;
    let mut codes = Vec::with_capacity(frames * q);
    for f in 0..frames {
        for qi in 0..q {
            codes.push(((f * 131 + qi * 257 + 17) % cb) as u32);
        }
    }
    let whole = run_chunked(&program, &device, &mut state, &codes, &[frames])?;
    assert_eq!(whole.len(), 1920 * frames - 555);
    for chunks in [vec![1; frames], vec![4; 5], vec![1, 3, 7, 9]] {
        let streamed = run_chunked(&program, &device, &mut state, &codes, &chunks)?;
        let (max_d, mean_d, cos_d) = diff_stats(&streamed, &whole);
        eprintln!(
            "code2wav streaming {chunks:?} vs [20]: len={} max={max_d:.6} mean={mean_d:.6} cos={cos_d:.6}",
            streamed.len()
        );
        assert_eq!(streamed.len(), whole.len());
        assert!(cos_d >= 0.999, "cosine similarity too low: {cos_d}");
    }
    for (label, path) in [
        ("HF BF16 whole-clip", "/tmp/code2wav_hf_bf16.bin"),
        ("HF F32 whole-clip", "/tmp/code2wav_hf_f32.bin"),
    ] {
        let path = Path::new(path);
        if path.exists() {
            let raw = std::fs::read(path).map_err(|err| Error::invalid(err.to_string()))?;
            let hf: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let (max_d, mean_d, cos_d) = diff_stats(&whole, &hf);
            eprintln!(
                "{label} parity: len={} max={max_d:.6} mean={mean_d:.6} cos={cos_d:.6}",
                hf.len()
            );
            assert!(cos_d >= 0.995, "{label} cosine similarity {cos_d} < 0.995");
        }
    }
    let mut bench_ws = program.workspace(&device, 16)?;
    for k in [1usize, 2, 4, 8, 16] {
        state.reset(&device)?;
        let step_codes = vec![0u32; k * q];
        for _ in 0..5 {
            let _ = program.step(&device, &mut state, &mut bench_ws, &step_codes)?;
        }
        let mut times_ms = Vec::with_capacity(30);
        for _ in 0..30 {
            let t0 = Instant::now();
            let _ = program.step(&device, &mut state, &mut bench_ws, &step_codes)?;
            times_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times_ms.sort_by(f64::total_cmp);
        let p50 = times_ms[times_ms.len() / 2];
        let p95 = times_ms[(times_ms.len() * 95) / 100];
        let rtf = p50 / (k as f64 * 80.0);
        eprintln!("bench k={k}: p50={p50:.3}ms p95={p95:.3}ms rtf={rtf:.4}");
    }
    Ok(())
}
