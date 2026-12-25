use super::{CudaTalker, CudaTalkerConfig, FrameSampling};
use crate::device::CudaDevice;
use crate::resident::vocoder::{CudaVocoder, load_safetensors_dir as load_vocoder_dir};
use infer_core::Result;
use serde::Deserialize;
use std::fs::read;
use std::path::Path;
use std::time::Instant;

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
fn cuda_talker_config_parses_both_layouts() -> Result<()> {
    let v5 = br#"{
        "thinker_hidden_size": 48, "num_code_groups": 4,
        "text_config": {
            "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "num_local_experts": 8, "num_experts_per_tok": 2,
            "moe_intermediate_size": 32, "shared_expert_intermediate_size": 48,
            "norm_topk_prob": true, "vocab_size": 3072,
            "rope_parameters": {"rope_theta": 10000.0, "interleaved": true, "mrope_section": [4, 2, 2]}
        },
        "code_predictor_config": {
            "num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rms_norm_eps": 1e-6, "vocab_size": 64,
            "rope_parameters": {"rope_theta": 10000.0}
        }
    }"#;
    let c = CudaTalkerConfig::from_config_json(v5)?;
    assert_eq!(c.num_experts, 8);
    assert!(c.mrope_interleaved);
    Ok(())
}

#[test]
#[ignore = "cuda-model: requires CUDA device and /tmp/tiny_talker_fixture"]
fn cuda_hf_tiny_talker_greedy_parity() -> Result<()> {
    let dir = Path::new("/tmp/tiny_talker_fixture");
    let golden: Golden = serde_json::from_slice(&read(dir.join("golden.json")).unwrap()).unwrap();
    let device = CudaDevice::new(0)?;
    let talker = CudaTalker::from_safetensors_dir(device, dir, "")?;
    let mut state = talker.new_state(1, 16, 64)?;

    let hp = talker.project_hidden(
        &flatten(&golden.thinker_hidden),
        golden.thinker_hidden.len(),
    )?;
    let tp = talker.project_text(&flatten(&golden.thinker_embed), golden.thinker_embed.len())?;
    let hp_diff = max_abs_diff(&hp, &flatten(&golden.hidden_proj));
    let tp_diff = max_abs_diff(&tp, &flatten(&golden.text_proj));
    assert!(hp_diff < 5e-3, "hp_diff={hp_diff}");
    assert!(tp_diff < 5e-3, "tp_diff={tp_diff}");

    let prefill_pos: Vec<[u32; 3]> = (0..golden.prefill_embeds.len())
        .map(|i| {
            let p = u32::try_from(i).unwrap();
            [p, p, p]
        })
        .collect();
    let (mut last_h, mut logits0) =
        talker.prefill(&mut state, &flatten(&golden.prefill_embeds), &prefill_pos)?;

    for step in 0..golden.codes.len() {
        let hidden_diff = max_abs_diff(&last_h, &golden.last_h[step]);
        let logits_diff = max_abs_diff(&logits0, &golden.logits0[step]);
        let trailing = if step < golden.trailing_hidden.len() {
            golden.trailing_hidden[step].as_slice()
        } else {
            golden.tts_pad_embed.as_slice()
        };
        let (codes, extra) = talker.step_frame_batched(
            &mut state,
            1,
            trailing,
            FrameSampling::greedy(u32::MAX, 3072 - 64, step as u64),
            true,
        )?;
        println!(
            "CUDA tiny step {step}: hidden_diff={hidden_diff:.4e} logits_diff={logits_diff:.4e} got={codes:?} exp={:?}",
            golden.codes[step]
        );
        assert_eq!(codes, golden.codes[step], "step {step} codes mismatch");
        if let Some((nlh, nl0)) = extra {
            last_h = nlh;
            logits0 = nl0;
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-model: requires CUDA device and real 30B talker checkpoint"]
fn cuda_real_30b_talker_latency_and_vocoder_sanity() -> Result<()> {
    const FRAMES: u32 = 16;
    let talker_dir = Path::new("/home/r/models/Qwen3-Omni-30B-A3B-Instruct-NVFP4/talker");
    let device = CudaDevice::new(0)?;
    let talker = CudaTalker::from_safetensors_dir(device, talker_dir, "")?;
    let h = talker.config().hidden_size;
    let g = talker.config().num_code_groups;
    let prefill: Vec<f32> = (0..12 * h)
        .map(|i| (f32::from(u8::try_from(i % 97).unwrap()) - 48.0) * 0.002)
        .collect();
    let pos: Vec<[u32; 3]> = (0_u32..12).map(|i| [i; 3]).collect();

    for batch in [1usize, 2, 4, 8] {
        let mut state = talker.new_state(batch, 16, 64)?;
        if batch == 1 {
            let _ = talker.prefill(&mut state, &prefill, &pos)?;
        }
        let trailing = vec![0.0_f32; batch * h];
        // Warmup 2 frames.
        for f in 0..2u64 {
            let _ = talker.step_frame_batched(
                &mut state,
                batch,
                &trailing,
                FrameSampling::greedy(2150, 1024, f),
                false,
            )?;
        }
        let frames = usize::try_from(FRAMES).unwrap();
        let t0 = Instant::now();
        let mut all_codes = Vec::with_capacity(frames * g);
        for f in 0..frames {
            let (c, _) = talker.step_frame_batched(
                &mut state,
                batch,
                &trailing,
                FrameSampling::greedy(2150, 1024, (f + 2) as u64),
                false,
            )?;
            all_codes.extend_from_slice(&c[..g]);
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let batch_u32 = u32::try_from(batch).unwrap();
        println!(
            "CUDA 30B talker batch={batch}: {frames} frames in {ms:.2} ms ({:.3} ms/step, {:.3} ms/frame-seq)",
            ms / f64::from(FRAMES),
            ms / f64::from(FRAMES * batch_u32)
        );
        if batch == 1 {
            println!("  sample frame 0 codes: {:?}", &all_codes[..g]);
            let non_zero = all_codes.iter().filter(|&&c| c != 0).count();
            assert!(non_zero > 0, "all generated codes are zero");
            // Feed 8 non-EOS frames into W4 CudaVocoder to verify finite non-silent audio output.
            let mut voc_codes = Vec::with_capacity(8 * g);
            let mut voc_state = talker.new_state(1, 16, 64)?;
            let _ = talker.prefill(&mut voc_state, &prefill, &pos)?;
            for f in 0..8u64 {
                let (c, _) = talker.step_frame_batched(
                    &mut voc_state,
                    1,
                    &trailing,
                    FrameSampling::greedy(u32::MAX, 1024, f),
                    false,
                )?;
                assert!(
                    c.iter().all(|&id| id < 2048),
                    "codec id out of codebook range: {c:?}"
                );
                voc_codes.extend_from_slice(&c);
            }
            drop(voc_state);
            let voc_dir = Path::new("/home/r/models/Qwen3-Omni-30B-A3B-Instruct-NVFP4/code2wav");
            let (voc_cfg, voc_map) = load_vocoder_dir(voc_dir)?;
            let voc_dev = CudaDevice::new(0)?;
            let vocoder = CudaVocoder::load(voc_dev, voc_cfg, &voc_map)?;
            let wav = vocoder.decode_all(&voc_codes, 8)?;
            let finite = wav.iter().all(|s| s.is_finite());
            let wav_len = f64::from(u32::try_from(wav.len().max(1)).unwrap());
            let energy: f64 = wav.iter().map(|&s| f64::from(s) * f64::from(s)).sum();
            let rms = (energy / wav_len).sqrt();
            println!(
                "  W3->W4 e2e audio: {} samples ({:.3}s), finite={finite}, rms={rms:.5}",
                wav.len(),
                wav_len / 24_000.0
            );
            assert!(finite && wav.len() > 10_000 && rms > 1e-4);
        }
    }
    Ok(())
}
