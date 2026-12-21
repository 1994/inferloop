use crate::device::MetalDevice;
use crate::executor::vision::MetalVisionTower;
use infer_core::ModelId;
use infer_models::{QuantizedPackage, SafetensorsFile, TensorDtype, TensorHeader};
use infer_spi::media::vision::{
    gather_positions, position_ids, position_taps, rope_frequencies, slots,
};
use infer_spi::{HiddenActivation, ModalityEncoder};
use objc::rc::autoreleasepool;
use std::collections::BTreeMap;
use std::env::temp_dir;
use std::fs::{create_dir_all, read, remove_dir_all, write};
use std::path::{Path, PathBuf};
use std::process::id as process_id;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

fn source_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny")
}

fn det_value(seed: usize, idx: usize) -> f32 {
    let raw = seed
        .wrapping_mul(1_103_515_245)
        .wrapping_add(idx.wrapping_mul(12_345))
        & 0xffff;
    let bucket = u16::try_from(raw).unwrap_or(0);
    (f32::from(bucket) / 65_535.0 - 0.5) * 0.25
}

fn tiny_encoder() -> ModalityEncoder {
    ModalityEncoder {
        prefix: "model.visual.".into(),
        depth: 2,
        hidden_size: 8,
        heads: 2,
        intermediate_size: 16,
        in_channels: 3,
        patch_size: 2,
        temporal_patch_size: 1,
        spatial_merge_size: 2,
        position_embeddings: 16,
        out_hidden_size: 8,
        norm_epsilon: 1e-6,
        rope_theta: 10_000.0,
        hidden_activation: HiddenActivation::GeluTanh,
        deepstack_layers: Vec::new(),
    }
}

fn build_synthetic_vl() -> (TempDir, ModalityEncoder, BTreeMap<String, Vec<f32>>) {
    let root = temp_dir().join(format!(
        "infer-metal-vit-{}-{}",
        process_id(),
        NEXT_DIR.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&root).unwrap();
    let encoder = tiny_encoder();
    let src = source_dir();
    let mut cfg: serde_json::Value =
        serde_json::from_slice(&read(src.join("config.json")).unwrap()).unwrap();
    cfg["vision_config"] = serde_json::json!({
        "depth": encoder.depth,
        "hidden_size": encoder.hidden_size,
        "intermediate_size": encoder.intermediate_size,
        "out_hidden_size": encoder.out_hidden_size,
        "num_heads": encoder.heads,
        "in_channels": encoder.in_channels,
        "patch_size": encoder.patch_size,
        "temporal_patch_size": encoder.temporal_patch_size,
        "spatial_merge_size": encoder.spatial_merge_size,
        "num_position_embeddings": encoder.position_embeddings,
        "hidden_act": "gelu_pytorch_tanh",
        "deepstack_visual_indexes": []
    });
    cfg["image_token_id"] = serde_json::json!(29);
    write(
        root.join("config.json"),
        serde_json::to_vec_pretty(&cfg).unwrap(),
    )
    .unwrap();

    let mut st = SafetensorsFile::open(src.join("model.safetensors")).unwrap();
    let mut headers = BTreeMap::new();
    let mut payload = Vec::new();
    let mut push = |name: String, dtype: TensorDtype, shape: Vec<usize>, floats: &[f32]| {
        let raw: Vec<u8> = floats.iter().flat_map(|val| val.to_le_bytes()).collect();
        let start = payload.len() as u64;
        let end = start + raw.len() as u64;
        payload.extend_from_slice(&raw);
        headers.insert(
            name,
            TensorHeader {
                dtype,
                shape,
                data_offsets: [start, end],
            },
        );
    };
    let names: Vec<String> = st.tensors.keys().cloned().collect();
    for name in &names {
        let hdr = st.tensors[name].clone();
        let data = st.read_f32(name, 1 << 20).unwrap().data;
        push(name.clone(), hdr.dtype, hdr.shape, &data);
    }
    let mut host_weights = BTreeMap::new();
    for (idx, slot) in slots(&encoder).unwrap().into_iter().enumerate() {
        let count: usize = slot.shape.iter().product();
        let vals: Vec<f32> = (0..count)
            .map(|elem| {
                if slot.slot.ends_with(".weight") && slot.slot.contains("norm") {
                    det_value(idx, elem).mul_add(0.2, 1.0)
                } else {
                    det_value(idx + 7, elem)
                }
            })
            .collect();
        push(slot.tensor, TensorDtype::F32, slot.shape, &vals);
        host_weights.insert(slot.slot, vals);
    }
    let mut hdr_bytes = serde_json::to_vec(&headers).unwrap();
    while !hdr_bytes.len().is_multiple_of(8) {
        hdr_bytes.push(b' ');
    }
    let mut file = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
    file.extend_from_slice(&hdr_bytes);
    file.extend_from_slice(&payload);
    write(root.join("model.safetensors"), file).unwrap();
    (TempDir(root), encoder, host_weights)
}

fn scalar_layernorm(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
) -> Vec<f32> {
    let width_f = f32::from(u16::try_from(width).unwrap_or(1));
    let mut out = vec![0.0_f32; rows * width];
    for row_idx in 0..rows {
        let row = &input[row_idx * width..(row_idx + 1) * width];
        let mean: f32 = row.iter().sum::<f32>() / width_f;
        let var: f32 = row
            .iter()
            .map(|val| (val - mean) * (val - mean))
            .sum::<f32>()
            / width_f;
        let inv = (var + eps).sqrt().recip();
        for col in 0..width {
            out[row_idx * width + col] = ((row[col] - mean) * inv).mul_add(weight[col], bias[col]);
        }
    }
    out
}

fn scalar_linear_bias(
    input: &[f32],
    weight: &[f32],
    bias: &[f32],
    rows: usize,
    in_w: usize,
    out_w: usize,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * out_w];
    for row_idx in 0..rows {
        for out_idx in 0..out_w {
            let mut sum = 0.0_f32;
            for in_idx in 0..in_w {
                sum = input[row_idx * in_w + in_idx].mul_add(weight[out_idx * in_w + in_idx], sum);
            }
            out[row_idx * out_w + out_idx] = sum + bias[out_idx];
        }
    }
    out
}

fn scalar_gelu_tanh(input: &[f32]) -> Vec<f32> {
    input
        .iter()
        .map(|&val| {
            let inner = 0.797_884_6_f32 * (0.044_715_f32 * val * val).mul_add(val, val);
            0.5 * val * (1.0 + inner.tanh())
        })
        .collect()
}

fn scalar_erf_approx(val: f32) -> f32 {
    let sign = if val < 0.0 { -1.0_f32 } else { 1.0_f32 };
    let ax = val.abs();
    let term = ax.mul_add(0.327_591_1, 1.0).recip();
    let p1 = term.mul_add(1.061_405_4, -1.453_152);
    let p2 = term.mul_add(p1, 1.421_413_7);
    let p3 = term.mul_add(p2, -0.284_496_75);
    let poly = term.mul_add(p3, 0.254_829_6) * term;
    sign * poly.mul_add(-(-ax * ax).exp(), 1.0)
}

fn scalar_gelu_erf(input: &[f32]) -> Vec<f32> {
    input
        .iter()
        .map(|&val| 0.5 * val * (1.0 + scalar_erf_approx(val * 0.707_106_77)))
        .collect()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "Reference evaluates RoPE angles in f64 and narrows to f32 matching the shader"
)]
fn apply_axial_rope(
    vec_rows: &mut [f32],
    ids: &[[u32; 2]],
    freqs: &[f32],
    heads: usize,
    hidden: usize,
    head: usize,
) {
    let half = head / 2;
    for (tok, id) in ids.iter().enumerate() {
        for head_idx in 0..heads {
            let base = tok * hidden + head_idx * head;
            for lane in 0..half {
                let (axis, freq_idx) = if lane < half / 2 {
                    (id[0], lane)
                } else {
                    (id[1], lane - half / 2)
                };
                let angle = f64::from(axis) * f64::from(freqs[freq_idx]);
                let cos_v = angle.cos() as f32;
                let sin_v = angle.sin() as f32;
                let first = vec_rows[base + lane];
                let second = vec_rows[base + half + lane];
                vec_rows[base + lane] = second.mul_add(-sin_v, first * cos_v);
                vec_rows[base + half + lane] = first.mul_add(sin_v, second * cos_v);
            }
        }
    }
}

fn scalar_bidir_attention(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    frames: usize,
    frame_tokens: usize,
    heads: usize,
    head: usize,
) -> Vec<f32> {
    let hidden = heads * head;
    let scale = f32::from(u16::try_from(head).unwrap_or(1)).sqrt().recip();
    let mut out = vec![0.0_f32; frames * frame_tokens * hidden];
    for frame in 0..frames {
        let start = frame * frame_tokens;
        for q_idx in 0..frame_tokens {
            for head_idx in 0..heads {
                let qb = (start + q_idx) * hidden + head_idx * head;
                let mut scores = Vec::with_capacity(frame_tokens);
                let mut max_s = f32::NEG_INFINITY;
                for k_idx in 0..frame_tokens {
                    let kb = (start + k_idx) * hidden + head_idx * head;
                    let dot: f32 = (0..head).map(|dim| query[qb + dim] * key[kb + dim]).sum();
                    let score = dot * scale;
                    max_s = max_s.max(score);
                    scores.push(score);
                }
                let denom: f32 = scores.iter().map(|score| (score - max_s).exp()).sum();
                for dim in 0..head {
                    let mut acc = 0.0_f32;
                    for (k_idx, score) in scores.iter().enumerate() {
                        let vb = (start + k_idx) * hidden + head_idx * head;
                        acc = ((score - max_s).exp() / denom).mul_add(value[vb + dim], acc);
                    }
                    out[qb + dim] = acc;
                }
            }
        }
    }
    out
}

fn scalar_vit_block(
    state: &mut [f32],
    encoder: &ModalityEncoder,
    weights: &BTreeMap<String, Vec<f32>>,
    layer: usize,
    grid: (usize, usize, usize),
    ids: &[[u32; 2]],
    freqs: &[f32],
) {
    let (frames, height, width) = grid;
    let tokens = frames * height * width;
    let hidden = encoder.hidden_size;
    let head = hidden / encoder.heads;
    let prefix = format!("blocks.{layer}.");
    let norm1 = scalar_layernorm(
        state,
        &weights[&format!("{prefix}norm1.weight")],
        &weights[&format!("{prefix}norm1.bias")],
        tokens,
        hidden,
        encoder.norm_epsilon,
    );
    let qkv = scalar_linear_bias(
        &norm1,
        &weights[&format!("{prefix}attn.qkv.weight")],
        &weights[&format!("{prefix}attn.qkv.bias")],
        tokens,
        hidden,
        hidden * 3,
    );
    let mut query = vec![0.0_f32; tokens * hidden];
    let mut key = vec![0.0_f32; tokens * hidden];
    let mut value = vec![0.0_f32; tokens * hidden];
    for tok in 0..tokens {
        query[tok * hidden..(tok + 1) * hidden]
            .copy_from_slice(&qkv[tok * 3 * hidden..tok * 3 * hidden + hidden]);
        key[tok * hidden..(tok + 1) * hidden]
            .copy_from_slice(&qkv[tok * 3 * hidden + hidden..tok * 3 * hidden + 2 * hidden]);
        value[tok * hidden..(tok + 1) * hidden]
            .copy_from_slice(&qkv[tok * 3 * hidden + 2 * hidden..(tok + 1) * 3 * hidden]);
    }
    apply_axial_rope(&mut query, ids, freqs, encoder.heads, hidden, head);
    apply_axial_rope(&mut key, ids, freqs, encoder.heads, hidden, head);
    let attn = scalar_bidir_attention(
        &query,
        &key,
        &value,
        frames,
        height * width,
        encoder.heads,
        head,
    );
    let proj = scalar_linear_bias(
        &attn,
        &weights[&format!("{prefix}attn.proj.weight")],
        &weights[&format!("{prefix}attn.proj.bias")],
        tokens,
        hidden,
        hidden,
    );
    for (dst, add) in state.iter_mut().zip(&proj) {
        *dst += *add;
    }
    let norm2 = scalar_layernorm(
        state,
        &weights[&format!("{prefix}norm2.weight")],
        &weights[&format!("{prefix}norm2.bias")],
        tokens,
        hidden,
        encoder.norm_epsilon,
    );
    let fc1 = scalar_linear_bias(
        &norm2,
        &weights[&format!("{prefix}mlp.linear_fc1.weight")],
        &weights[&format!("{prefix}mlp.linear_fc1.bias")],
        tokens,
        hidden,
        encoder.intermediate_size,
    );
    let act = scalar_gelu_tanh(&fc1);
    let fc2 = scalar_linear_bias(
        &act,
        &weights[&format!("{prefix}mlp.linear_fc2.weight")],
        &weights[&format!("{prefix}mlp.linear_fc2.bias")],
        tokens,
        encoder.intermediate_size,
        hidden,
    );
    for (dst, add) in state.iter_mut().zip(&fc2) {
        *dst += *add;
    }
}

fn scalar_vit_reference(
    encoder: &ModalityEncoder,
    weights: &BTreeMap<String, Vec<f32>>,
    grid: (usize, usize, usize),
    pixels: &[f32],
) -> Vec<f32> {
    let tokens = grid.0 * grid.1 * grid.2;
    let hidden = encoder.hidden_size;
    let patch_dim = encoder.in_channels * encoder.temporal_patch_size * encoder.patch_size.pow(2);
    let taps = position_taps(grid, encoder).unwrap();
    let pos = gather_positions(&weights["pos_embed.weight"], encoder, &taps).unwrap();
    let mut state = scalar_linear_bias(
        pixels,
        &weights["patch_embed.proj.weight"],
        &weights["patch_embed.proj.bias"],
        tokens,
        patch_dim,
        hidden,
    );
    for (dst, pos_val) in state.iter_mut().zip(&pos) {
        *dst += *pos_val;
    }
    let ids = position_ids(grid, encoder).unwrap();
    let freqs = rope_frequencies(encoder).unwrap();
    for layer in 0..encoder.depth {
        scalar_vit_block(&mut state, encoder, weights, layer, grid, &ids, &freqs);
    }
    let normed = scalar_layernorm(
        &state,
        &weights["merger.norm.weight"],
        &weights["merger.norm.bias"],
        tokens,
        hidden,
        encoder.norm_epsilon,
    );
    let unit = encoder.spatial_merge_size * encoder.spatial_merge_size;
    let merged_rows = tokens / unit;
    let merged_w = hidden * unit;
    let fc1 = scalar_linear_bias(
        &normed,
        &weights["merger.linear_fc1.weight"],
        &weights["merger.linear_fc1.bias"],
        merged_rows,
        merged_w,
        merged_w,
    );
    let act = scalar_gelu_erf(&fc1);
    scalar_linear_bias(
        &act,
        &weights["merger.linear_fc2.weight"],
        &weights["merger.linear_fc2.bias"],
        merged_rows,
        merged_w,
        encoder.out_hidden_size,
    )
}

#[test]
fn metal_vision_tower_matches_independent_scalar_reference() {
    let Ok(gpu) = autoreleasepool(MetalDevice::open) else {
        return;
    };
    let (dir, encoder, weights) = build_synthetic_vl();
    let registry = infer_model_providers::default_registry().unwrap();
    let mut package = QuantizedPackage::open_with(registry, &dir.0, ModelId::ONE).unwrap();
    let tower = MetalVisionTower::load(&gpu, &mut package, 1 << 20)
        .unwrap()
        .expect("vision tower loaded");
    let grid = (1usize, 4usize, 4usize);
    let patch_dim = encoder.in_channels * encoder.temporal_patch_size * encoder.patch_size.pow(2);
    let pixels: Vec<f32> = (0..16 * patch_dim).map(|idx| det_value(99, idx)).collect();

    let result = tower.encode_pixels(&gpu, grid, &pixels).unwrap();
    assert_eq!(result.rows, 4);
    let mut actual = vec![0.0_f32; result.rows * encoder.out_hidden_size];
    MetalDevice::read_into_idle(&result.embeddings, 0, &mut actual).unwrap();

    let expected = scalar_vit_reference(&encoder, &weights, grid, &pixels);
    assert_eq!(actual.len(), expected.len());
    let max_diff = actual
        .iter()
        .zip(&expected)
        .map(|(lhs, rhs)| (lhs - rhs).abs())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff < 1e-4,
        "Metal vision tower max_abs_diff={max_diff} exceeds 1e-4"
    );
}
