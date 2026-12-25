use super::{MetalTalker, MetalTalkerConfig};
use crate::device::MetalDevice;
use infer_core::Result;
use serde::Deserialize;
use std::fs::read;
use std::path::Path;

#[derive(Deserialize)]
struct Golden {
    thinker_hidden: Vec<Vec<f32>>,
    thinker_embed: Vec<Vec<f32>>,
    hidden_proj: Vec<Vec<f32>>,
    text_proj: Vec<Vec<f32>>,
    prefill_embeds: Vec<Vec<f32>>,
    trailing_hidden: Vec<Vec<f32>>,
    tts_pad_embed: Vec<f32>,
    codes: Vec<Vec<u32>>,
    logits0: Vec<Vec<f32>>,
    last_h: Vec<Vec<f32>>,
    next_embeds: Vec<Vec<f32>>,
}

fn flatten(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn config_parses_both_rope_layouts() -> Result<()> {
    let v4 = br#"{
        "thinker_hidden_size": 2048,
        "num_code_groups": 16,
        "text_config": {
            "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000, "vocab_size": 3072,
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 48, "norm_topk_prob": true,
            "rope_scaling": {"interleaved": true, "mrope_section": [4, 2, 2]}
        },
        "code_predictor_config": {
            "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "rope_theta": 1000000, "vocab_size": 2048
        }
    }"#;
    let c = MetalTalkerConfig::from_config_json(v4)?;
    assert!(c.mrope_interleaved);
    assert_eq!(c.mrope_section, [4, 2, 2]);
    assert!((c.rope_theta - 1_000_000.0).abs() < 1e-6);
    Ok(())
}

#[test]
#[ignore = "requires /tmp/tiny_talker_fixture generated from HF Qwen3OmniMoeTalker"]
fn hf_tiny_talker_greedy_parity() -> Result<()> {
    let dir = Path::new("/tmp/tiny_talker_fixture");
    let golden: Golden = serde_json::from_slice(&read(dir.join("golden.json")).unwrap()).unwrap();
    let device = MetalDevice::open()?;
    let talker = MetalTalker::from_safetensors_dir(device, dir, "")?;
    let mut state = talker.new_state(16, 64)?;

    let hp = talker.project_hidden(
        &flatten(&golden.thinker_hidden),
        golden.thinker_hidden.len(),
    )?;
    let tp = talker.project_text(&flatten(&golden.thinker_embed), golden.thinker_embed.len())?;
    let hp_diff = max_abs_diff(&hp, &flatten(&golden.hidden_proj));
    let tp_diff = max_abs_diff(&tp, &flatten(&golden.text_proj));
    assert!(hp_diff < 1e-5, "hidden_proj diff {hp_diff}");
    assert!(tp_diff < 1e-5, "text_proj diff {tp_diff}");

    let prefill_pos: Vec<[u32; 3]> = (0..golden.prefill_embeds.len())
        .map(|i| {
            let p = u32::try_from(i).unwrap();
            [p, p, p]
        })
        .collect();
    let (mut last_h, mut logits0) =
        talker.prefill(&mut state, &flatten(&golden.prefill_embeds), &prefill_pos)?;
    let argmax = |logits: &[f32]| -> u32 {
        logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| u32::try_from(i).unwrap())
    };

    for step in 0..golden.codes.len() {
        let hidden_diff = max_abs_diff(&last_h, &golden.last_h[step]);
        let logits_diff = max_abs_diff(&logits0, &golden.logits0[step]);
        assert!(hidden_diff < 1e-4, "step {step} last_h diff {hidden_diff}");
        assert!(logits_diff < 1e-4, "step {step} logits0 diff {logits_diff}");
        let primary_code = argmax(&logits0[..64]);
        assert_eq!(
            primary_code, golden.codes[step][0],
            "step {step} code0 mismatch"
        );

        let trailing = if step < golden.trailing_hidden.len() {
            golden.trailing_hidden[step].as_slice()
        } else {
            golden.tts_pad_embed.as_slice()
        };
        let (frame_codes, next_emb) = talker.predict_codes_and_next_embed(
            &mut state,
            &last_h,
            primary_code,
            trailing,
            |logits, _group| Ok(argmax(logits)),
        )?;
        assert_eq!(
            frame_codes, golden.codes[step],
            "step {step} codes mismatch"
        );
        let ne_diff = max_abs_diff(&next_emb, &golden.next_embeds[step]);
        assert!(ne_diff < 1e-4, "step {step} next_embed diff {ne_diff}");

        let pos = u32::try_from(prefill_pos.len() + step).unwrap();
        (last_h, logits0) = talker.decode_step(&mut state, &next_emb, &[[pos, pos, pos]])?;
    }
    println!(
        "METAL TINY TALKER PARITY OK: hp_diff={hp_diff:.3e} tp_diff={tp_diff:.3e} codes={:?}",
        golden.codes
    );
    Ok(())
}
