use super::super::talker::{
    CodecSamplingConfig, TalkerPromptConfig, TalkerPromptInputs, TalkerRowSource, TalkerSampler,
    build_talker_prompt_plan, deterministic_unit_f64,
};

fn prompt_cfg() -> TalkerPromptConfig {
    TalkerPromptConfig {
        accept_hidden_layer: 24,
        speaker_id: 2301,
        tts_bos_token_id: 151_672,
        tts_eos_token_id: 151_673,
        tts_pad_token_id: 151_671,
        codec_bos_id: 2149,
        codec_eos_token_id: 2150,
        codec_pad_id: 2148,
        codec_nothink_id: 2155,
        codec_think_bos_id: 2156,
        codec_think_eos_id: 2157,
    }
}

#[test]
fn prompt_plan_matches_user_multimodal_and_assistant_prefix_contract() {
    let cfg = prompt_cfg();
    let user_positions = [5, 6, 7];
    let user_mask = [false, true, false];
    let assistant_positions = [8, 9, 10, 11, 12, 13];
    let plan = build_talker_prompt_plan(
        &cfg,
        TalkerPromptInputs {
            user_multimodal_mask: &user_mask,
            user_positions: &user_positions,
            assistant_positions: &assistant_positions,
            user_pos_3d: None,
        },
    )
    .expect("valid prompt plan");

    assert_eq!(plan.prefill_rows.len(), 3 + 9);
    assert_eq!(
        plan.prefill_rows[0].text_source,
        TalkerRowSource::TextProjection { thinker_pos: 5 }
    );
    assert_eq!(
        plan.prefill_rows[1].text_source,
        TalkerRowSource::HiddenProjection { thinker_pos: 6 }
    );
    assert_eq!(plan.prefill_rows[3].codec_token, None);
    assert_eq!(plan.prefill_rows[6].text_source, TalkerRowSource::TtsPad);
    assert_eq!(plan.prefill_rows[6].codec_token, Some(cfg.codec_nothink_id));
    assert_eq!(plan.prefill_rows[9].codec_token, Some(cfg.speaker_id));
    assert_eq!(plan.prefill_rows[10].text_source, TalkerRowSource::TtsBos);
    assert_eq!(plan.prefill_rows[10].codec_token, Some(cfg.codec_pad_id));
    assert_eq!(
        plan.prefill_rows[11].text_source,
        TalkerRowSource::TextProjection { thinker_pos: 11 }
    );
    assert_eq!(plan.prefill_rows[11].codec_token, Some(cfg.codec_bos_id));
    assert_eq!(
        plan.trailing_text_sources,
        vec![
            TalkerRowSource::TextProjection { thinker_pos: 12 },
            TalkerRowSource::TextProjection { thinker_pos: 13 },
            TalkerRowSource::TtsEos,
        ]
    );
    assert_eq!(plan.rope_delta, 12);
}

#[test]
fn code0_masks_suppressed_tail_except_eos_and_applies_repetition_penalty() {
    let cfg = CodecSamplingConfig::greedy(2150, 1024);
    let mut sampler = TalkerSampler::new(cfg);
    let mut logits = vec![-1.0_f32; 3072];
    logits[2200] = 99.0; // suppressed tail non-EOS
    logits[42] = 5.0;
    let picked = sampler.sample_code0_into(&logits, &[], 7, 0).expect("ok");
    assert_eq!(picked, 42);

    // Repeating token 42 is penalized (5.0 / 1.05 < 4.9).
    logits[43] = 4.9;
    let picked_rep = sampler.sample_code0_into(&logits, &[42], 7, 0).expect("ok");
    assert_eq!(picked_rep, 43);

    // EOS inside tail remains selectable.
    logits[2150] = 10.0;
    let picked_eos = sampler.sample_code0_into(&logits, &[42], 7, 0).expect("ok");
    assert_eq!(picked_eos, 2150);
}

#[test]
fn sampling_is_deterministic_per_request_frame_group() {
    let mut s1 = TalkerSampler::new(CodecSamplingConfig::default());
    let mut s2 = TalkerSampler::new(CodecSamplingConfig::default());
    let logits: Vec<f32> = (0u16..64).map(|i| f32::from(i) * 0.05).collect();
    let a = s1.sample_residual_into(&logits, 123, 4, 2).expect("ok");
    let b = s2.sample_residual_into(&logits, 123, 4, 2).expect("ok");
    assert_eq!(a, b);
    assert_ne!(
        deterministic_unit_f64(123, 4, 2),
        deterministic_unit_f64(123, 5, 2)
    );
}
