#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Deterministic test fixture generators intentionally narrow small constants to f32/u32"
)]
use super::{MetalVocoder, MetalVocoderConfig, VocoderTensorMap, load_safetensors_dir};
use crate::device::MetalDevice;
use infer_core::{Error, Result};
use infer_ir::{DType, VocoderSpec};
use infer_reference_ops::{causal_conv1d_stream, causal_trans_conv1d_stream, snake_beta};
use std::env;
use std::fs;
use std::path::Path;

fn pseudo_vec(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32).mul_add(0.2, -0.1)
        })
        .collect()
}

fn insert_f32(map: &mut VocoderTensorMap, name: impl Into<String>, shape: Vec<usize>, seed: u32) {
    let elems: usize = shape.iter().product();
    let vals = pseudo_vec(elems, seed);
    let mut bytes = Vec::with_capacity(elems * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    map.insert(name.into(), (shape, DType::F32, bytes));
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

fn tiny_config() -> MetalVocoderConfig {
    MetalVocoderConfig {
        spec: VocoderSpec {
            codebook_size: 16,
            semantic_codebook_size: 16,
            num_quantizers: 4,
            hidden_size: 32,
            decoder_dim: 32,
            upsampling_ratios: vec![2, 2],
            upsample_rates: vec![4, 3, 2, 2],
            upsample_kernel_sizes: vec![8, 6, 4, 4],
            causal_conv_kernel: 7,
            residual_dilations: vec![1, 3, 9],
            snake_eps: 1e-9,
            sample_rate_hz: 24_000,
        },
        layers: 2,
        intermediate_size: 64,
        query_heads: 4,
        kv_heads: 4,
        head_dim: 8,
        sliding_window: 8,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        convnext_eps: 1e-6,
    }
}

fn tiny_weights(cfg: &MetalVocoderConfig) -> VocoderTensorMap {
    let mut map = VocoderTensorMap::new();
    let mut seed = 10u32;
    let mut add = |name: String, shape: Vec<usize>| {
        seed += 17;
        insert_f32(&mut map, name, shape, seed);
    };
    let h = cfg.spec.hidden_size;
    let q_w = cfg.query_heads * cfg.head_dim;
    let kv_w = cfg.kv_heads * cfg.head_dim;
    add(
        "code_embedding.weight".into(),
        vec![cfg.spec.num_quantizers * cfg.spec.codebook_size, h],
    );
    for l in 0..cfg.layers {
        let p = format!("pre_transformer.layers.{l}.");
        add(format!("{p}input_layernorm.weight"), vec![h]);
        add(format!("{p}self_attn.q_proj.weight"), vec![q_w, h]);
        add(format!("{p}self_attn.k_proj.weight"), vec![kv_w, h]);
        add(format!("{p}self_attn.v_proj.weight"), vec![kv_w, h]);
        add(format!("{p}self_attn.o_proj.weight"), vec![h, q_w]);
        add(format!("{p}self_attn_layer_scale.scale"), vec![h]);
        add(format!("{p}post_attention_layernorm.weight"), vec![h]);
        add(
            format!("{p}mlp.gate_proj.weight"),
            vec![cfg.intermediate_size, h],
        );
        add(
            format!("{p}mlp.up_proj.weight"),
            vec![cfg.intermediate_size, h],
        );
        add(
            format!("{p}mlp.down_proj.weight"),
            vec![h, cfg.intermediate_size],
        );
        add(format!("{p}mlp_layer_scale.scale"), vec![h]);
    }
    add("pre_transformer.norm.weight".into(), vec![h]);
    for (i, &ratio) in cfg.spec.upsampling_ratios.iter().enumerate() {
        let p = format!("upsample.{i}");
        add(format!("{p}.0.conv.weight"), vec![h, h, ratio]);
        add(format!("{p}.0.conv.bias"), vec![h]);
        add(format!("{p}.1.dwconv.conv.weight"), vec![h, 1, 7]);
        add(format!("{p}.1.dwconv.conv.bias"), vec![h]);
        add(format!("{p}.1.norm.weight"), vec![h]);
        add(format!("{p}.1.norm.bias"), vec![h]);
        add(format!("{p}.1.pwconv1.weight"), vec![4 * h, h]);
        add(format!("{p}.1.pwconv1.bias"), vec![4 * h]);
        add(format!("{p}.1.pwconv2.weight"), vec![h, 4 * h]);
        add(format!("{p}.1.pwconv2.bias"), vec![h]);
        add(format!("{p}.1.gamma"), vec![h]);
    }
    add(
        "decoder.0.conv.weight".into(),
        vec![cfg.spec.decoder_dim, h, 7],
    );
    add("decoder.0.conv.bias".into(), vec![cfg.spec.decoder_dim]);
    let layer_ch = cfg.spec.layer_channels().unwrap();
    for (i, &(in_ch, out_ch)) in layer_ch.iter().enumerate() {
        let p = format!("decoder.{}.block", i + 1);
        let k = cfg.spec.upsample_kernel_sizes[i];
        add(format!("{p}.0.alpha"), vec![in_ch]);
        add(format!("{p}.0.beta"), vec![in_ch]);
        add(format!("{p}.1.conv.weight"), vec![in_ch, out_ch, k]);
        add(format!("{p}.1.conv.bias"), vec![out_ch]);
        for u in 0..cfg.spec.residual_dilations.len() {
            let up = format!("{p}.{}", u + 2);
            add(format!("{up}.act1.alpha"), vec![out_ch]);
            add(format!("{up}.act1.beta"), vec![out_ch]);
            add(format!("{up}.conv1.conv.weight"), vec![out_ch, out_ch, 7]);
            add(format!("{up}.conv1.conv.bias"), vec![out_ch]);
            add(format!("{up}.act2.alpha"), vec![out_ch]);
            add(format!("{up}.act2.beta"), vec![out_ch]);
            add(format!("{up}.conv2.conv.weight"), vec![out_ch, out_ch, 1]);
            add(format!("{up}.conv2.conv.bias"), vec![out_ch]);
        }
    }
    let last_ch = layer_ch.last().unwrap().1;
    let final_idx = layer_ch.len() + 1;
    add(format!("decoder.{final_idx}.alpha"), vec![last_ch]);
    add(format!("decoder.{final_idx}.beta"), vec![last_ch]);
    add(
        format!("decoder.{}.conv.weight", final_idx + 1),
        vec![1, last_ch, 7],
    );
    add(format!("decoder.{}.conv.bias", final_idx + 1), vec![1]);
    map
}

#[test]
fn vocoder_streaming_chunks_match_oneshot() -> Result<()> {
    let device = MetalDevice::open()?;
    let cfg = tiny_config();
    let weights = tiny_weights(&cfg);
    let vocoder = MetalVocoder::load(device, cfg.clone(), &weights)?;
    let frames = 6usize;
    let q = cfg.spec.num_quantizers;
    let codes: Vec<u32> = (0..frames * q)
        .map(|i| (i % cfg.spec.codebook_size) as u32)
        .collect();
    let expected_len = frames * cfg.spec.total_upsample()? - cfg.spec.initial_drop_samples()?;

    let mut state = vocoder.new_state(frames)?;
    let mut oneshot = Vec::new();
    vocoder.decode_chunk(&mut state, &codes, frames, &mut oneshot)?;
    assert_eq!(oneshot.len(), expected_len);
    assert!(
        oneshot
            .iter()
            .all(|v| v.is_finite() && (-1.0..=1.0).contains(v))
    );

    for chunks in [&[1, 2, 3][..], &[3, 1, 2][..], &[2, 2, 2][..]] {
        state.reset()?;
        let mut streamed = Vec::new();
        let mut tmp = Vec::new();
        let mut pos = 0;
        for &k in chunks {
            vocoder.decode_chunk(&mut state, &codes[pos * q..(pos + k) * q], k, &mut tmp)?;
            streamed.extend_from_slice(&tmp);
            pos += k;
        }
        assert_eq!(streamed.len(), expected_len);
        let diff = max_abs_diff(&oneshot, &streamed);
        assert!(diff < 1e-4, "chunks {chunks:?} diff {diff}");
    }

    // Verify PCM16 helper returns matching length and stays finite.
    state.reset()?;
    let mut pcm16 = Vec::new();
    vocoder.decode_pcm16_into(&mut state, &codes, frames, &mut pcm16)?;
    assert_eq!(pcm16.len(), expected_len);
    Ok(())
}

#[test]
fn reference_ops_vocoder_sanity_compiles_with_metal() {
    let x = pseudo_vec(8, 3);
    let a = pseudo_vec(2, 5);
    let b = pseudo_vec(2, 7);
    let _ = snake_beta(&x, &a, &b, 4, 2, 1e-9);
    let w = pseudo_vec(2 * 2 * 3, 11);
    let mut hist = vec![0.0_f32; 4];
    let _ = causal_conv1d_stream(&x, &w, None, &mut hist, 4, 2, 2, 3, 1, 1);
    let tw = pseudo_vec(2 * 2 * 4, 13);
    let mut prev = vec![0.0_f32; 2];
    let mut has = false;
    let _ = causal_trans_conv1d_stream(&x, &tw, None, &mut prev, &mut has, 4, 2, 2, 4, 2);
}

#[test]
fn hf_fixture_parity() -> Result<()> {
    let Ok(dir) = env::var("INFER_TEST_CODE2WAV_DIR") else {
        return Ok(());
    };
    let dir = Path::new(&dir);
    let device = MetalDevice::open()?;
    let (cfg, weights) = load_safetensors_dir(dir)?;
    let vocoder = MetalVocoder::load(device, cfg.clone(), &weights)?;
    let codes_bytes = fs::read(dir.join("codes.u32.bin"))
        .map_err(|e| Error::invalid(format!("read codes.u32.bin: {e}")))?;
    let codes: Vec<u32> = codes_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let golden_bytes = fs::read(dir.join("golden_wav.f32.bin"))
        .map_err(|e| Error::invalid(format!("read golden_wav.f32.bin: {e}")))?;
    let golden: Vec<f32> = golden_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let frames = codes.len() / cfg.spec.num_quantizers;
    let mut state = vocoder.new_state(frames)?;
    let mut got = Vec::new();
    vocoder.decode_chunk(&mut state, &codes, frames, &mut got)?;
    assert_eq!(got.len(), golden.len());
    let diff = max_abs_diff(&golden, &got);
    println!(
        "Metal HF fixture parity: frames={frames} samples={} max_abs_diff={diff:.6e}",
        got.len()
    );
    assert!(diff < 1e-2, "Metal vs HF max abs diff too large: {diff}");
    Ok(())
}
