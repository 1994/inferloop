use super::{CudaTalker, CudaTalkerConfig, FrameSampling, SlotStepInput};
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

#[test]
#[ignore = "cuda-model: requires CUDA device and real 30B talker checkpoint"]
fn slot_batched_cuda_graph_matches_eager_single_slot() -> Result<()> {
    const LEN_A: usize = 3;
    const LEN_B: usize = 5;
    const REQ_A: u64 = 101;
    const REQ_B: u64 = 202;
    const FRAMES: usize = 3;
    const EOS_ID: u32 = 2150;
    const SUPPRESS_TAIL: usize = 1024;

    let talker_dir = Path::new("/home/r/models/Qwen3-Omni-30B-A3B-Instruct-NVFP4/talker");
    let device = CudaDevice::new(0)?;
    let talker = CudaTalker::from_safetensors_dir(device, talker_dir, "")?;
    let h = talker.config().hidden_size;
    let prefill_a: Vec<f32> = (0..LEN_A * h)
        .map(|i| (f32::from(u8::try_from(i % 89).unwrap()) - 44.0) * 0.002)
        .collect();
    let prefill_b: Vec<f32> = (0..LEN_B * h)
        .map(|i| (f32::from(u8::try_from((i + 17) % 83).unwrap()) - 41.0) * 0.002)
        .collect();
    let pos_a: Vec<[u32; 3]> = (0..LEN_A).map(|i| [u32::try_from(i).unwrap(); 3]).collect();
    let pos_b: Vec<[u32; 3]> = (0..LEN_B).map(|i| [u32::try_from(i).unwrap(); 3]).collect();
    let trail_a: Vec<f32> = (0..h)
        .map(|i| (f32::from(u8::try_from(i % 53).unwrap()) - 26.0) * 0.001)
        .collect();
    let trail_b: Vec<f32> = (0..h)
        .map(|i| (f32::from(u8::try_from((i + 7) % 47).unwrap()) - 23.0) * 0.001)
        .collect();

    let mut ref_a = talker.new_state(1, 16, 64)?;
    let mut ref_b = talker.new_state(1, 16, 64)?;
    let _ = talker.prefill(&mut ref_a, &prefill_a, &pos_a)?;
    let _ = talker.prefill(&mut ref_b, &prefill_b, &pos_b)?;
    let mut exp_a = Vec::with_capacity(FRAMES);
    let mut exp_b = Vec::with_capacity(FRAMES);
    for f in 0..FRAMES {
        let f_u64 = u64::try_from(f).unwrap();
        let samp_a = greedy_slot_sampling(SUPPRESS_TAIL, EOS_ID, REQ_A, f_u64);
        let samp_b = greedy_slot_sampling(SUPPRESS_TAIL, EOS_ID, REQ_B, f_u64);
        let (ca, _) = talker.step_frame_batched(&mut ref_a, 1, &trail_a, samp_a, false)?;
        let (cb, _) = talker.step_frame_batched(&mut ref_b, 1, &trail_b, samp_b, false)?;
        exp_a.push(ca);
        exp_b.push(cb);
    }

    let mut s1g = talker.new_state(1, 16, 64)?;
    let base_sampling = greedy_slot_sampling(SUPPRESS_TAIL, EOS_ID, 0, 0);
    talker.warm_step_graphs(&mut s1g, &[1], base_sampling)?;
    assert_eq!(s1g.step_graphs.len(), 1, "batch=1 graph not captured");
    talker.prefill_slot(&mut s1g, 0, &prefill_a, &pos_a)?;
    for (f, exp) in exp_a.iter().enumerate().take(FRAMES) {
        let f_u64 = u64::try_from(f).unwrap();
        let got = talker.step_slots(
            &mut s1g,
            &[SlotStepInput {
                slot: 0,
                request_id: REQ_A,
                frame_idx: f_u64,
                trailing_embed: &trail_a,
            }],
            base_sampling,
        )?;
        assert_eq!(got, *exp, "batch=1 graph frame {f} mismatch");
    }

    assert_slot_isolation_and_batch2_graph(
        &talker,
        SlotLane {
            prefill: &prefill_a,
            pos: &pos_a,
            trailing: &trail_a,
            expected_first: &exp_a[0],
            request_id: REQ_A,
        },
        SlotLane {
            prefill: &prefill_b,
            pos: &pos_b,
            trailing: &trail_b,
            expected_first: &exp_b[0],
            request_id: REQ_B,
        },
        FRAMES,
        base_sampling,
    )
}

#[derive(Clone, Copy)]
struct SlotLane<'a> {
    prefill: &'a [f32],
    pos: &'a [[u32; 3]],
    trailing: &'a [f32],
    expected_first: &'a [u32],
    request_id: u64,
}

fn assert_slot_isolation_and_batch2_graph(
    talker: &CudaTalker,
    lane_a: SlotLane<'_>,
    lane_b: SlotLane<'_>,
    frames: usize,
    sampling: FrameSampling,
) -> Result<()> {
    let mut isolated = talker.new_state(2, 16, 64)?;
    talker.prefill_slot(&mut isolated, 0, lane_a.prefill, lane_a.pos)?;
    talker.prefill_slot(&mut isolated, 1, lane_b.prefill, lane_b.pos)?;
    let a_only = talker.step_slots(
        &mut isolated,
        &[SlotStepInput {
            slot: 0,
            request_id: lane_a.request_id,
            frame_idx: 0,
            trailing_embed: lane_a.trailing,
        }],
        sampling,
    )?;
    let b_only = talker.step_slots(
        &mut isolated,
        &[SlotStepInput {
            slot: 1,
            request_id: lane_b.request_id,
            frame_idx: 0,
            trailing_embed: lane_b.trailing,
        }],
        sampling,
    )?;
    assert_eq!(
        a_only.as_slice(),
        lane_a.expected_first,
        "isolated slot 0 mismatch"
    );
    assert_eq!(
        b_only.as_slice(),
        lane_b.expected_first,
        "isolated slot 1 mismatch"
    );

    let mut eager_s2 = talker.new_state(2, 16, 64)?;
    talker.prefill_slot(&mut eager_s2, 0, lane_a.prefill, lane_a.pos)?;
    talker.prefill_slot(&mut eager_s2, 1, lane_b.prefill, lane_b.pos)?;
    let mut swapped_s2 = talker.new_state(2, 16, 64)?;
    talker.prefill_slot(&mut swapped_s2, 1, lane_a.prefill, lane_a.pos)?;
    talker.prefill_slot(&mut swapped_s2, 0, lane_b.prefill, lane_b.pos)?;
    let mut graph_s2 = talker.new_state(2, 16, 64)?;
    talker.warm_step_graphs(&mut graph_s2, &[1, 2], sampling)?;
    assert_eq!(
        graph_s2.step_graphs.len(),
        2,
        "batch=1,2 graphs not captured"
    );
    talker.prefill_slot(&mut graph_s2, 0, lane_a.prefill, lane_a.pos)?;
    talker.prefill_slot(&mut graph_s2, 1, lane_b.prefill, lane_b.pos)?;

    for f in 0..frames {
        let f_u64 = u64::try_from(f).unwrap();
        let fwd = [
            SlotStepInput {
                slot: 0,
                request_id: lane_a.request_id,
                frame_idx: f_u64,
                trailing_embed: lane_a.trailing,
            },
            SlotStepInput {
                slot: 1,
                request_id: lane_b.request_id,
                frame_idx: f_u64,
                trailing_embed: lane_b.trailing,
            },
        ];
        let rev = [
            SlotStepInput {
                slot: 1,
                request_id: lane_a.request_id,
                frame_idx: f_u64,
                trailing_embed: lane_a.trailing,
            },
            SlotStepInput {
                slot: 0,
                request_id: lane_b.request_id,
                frame_idx: f_u64,
                trailing_embed: lane_b.trailing,
            },
        ];
        let eager = talker.step_slots(&mut eager_s2, &fwd, sampling)?;
        let graph = talker.step_slots(&mut graph_s2, &fwd, sampling)?;
        let swapped = talker.step_slots(&mut swapped_s2, &rev, sampling)?;
        assert_eq!(graph, eager, "batch=2 graph vs eager frame {f} mismatch");
        assert_eq!(swapped, eager, "swapped slot assignment frame {f} mismatch");
    }
    Ok(())
}

fn greedy_slot_sampling(
    suppress_tail: usize,
    eos_id: u32,
    request_id_base: u64,
    frame_idx: u64,
) -> FrameSampling {
    FrameSampling {
        greedy: true,
        code0_temperature: 0.0,
        code0_top_k: 0,
        code0_top_p: 1.0,
        code0_rep_penalty: 1.05,
        suppress_tail,
        eos_id,
        pred_temperature: 0.0,
        pred_top_k: 0,
        pred_top_p: 1.0,
        request_id_base,
        frame_idx,
    }
}
