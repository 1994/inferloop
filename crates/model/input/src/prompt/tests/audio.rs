use infer_core::{ModelId, Result};
use infer_ir::{
    BackboneKind, ConvStem, DataflowGraph, FeedForward, Head, MediaPlan, Mixer, Modality, ModelIr,
    PositionSpec, Rotary, StemActivation, StemLayer, TokenBuffer,
};
use infer_spi::media::media_plan_layout;
use infer_spi::{EncoderTower, ImportedModel, ModalityPlan};
use std::iter::repeat_n;

const AUDIO: u32 = 151_675;
const TEXT: u32 = 11;
const BINS: usize = 8;

/// A one-layer stride-2 stem over 10-frame chunks: 5 rows per whole chunk.
fn tower() -> EncoderTower {
    EncoderTower {
        prefix: "audio_tower.".into(),
        stem: ConvStem {
            height: BINS,
            chunk_frames: 10,
            layers: vec![StemLayer {
                in_channels: 1,
                out_channels: 4,
                kernel: [3, 3],
                stride: [2, 2],
                padding: [1, 1],
                weight: "conv.weight".into(),
                bias: "conv.bias".into(),
            }],
            activation: StemActivation::GeluErf,
            projection: "conv_out.weight".into(),
            width: 16,
            positions: None,
        },
        body: DataflowGraph::default(),
        window_chunks: 2,
    }
}

/// A thinker with three-axis rotary positions that declares audio through its tower.
fn imported() -> ImportedModel {
    let model = ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Multimodal,
        vocab_size: 160_000,
        hidden_size: 16,
        max_sequence: 1024,
        mixers: vec![Mixer::Attention {
            query_heads: 1,
            kv_heads: 1,
            head_dim: 16,
            sliding_window: None,
            output_gate: false,
            qk_norm: false,
            sparse_indexer: None,
        }],
        feed_forward: FeedForward::Dense { intermediate: 32 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: vec![2, 3, 3],
            interleaved: true,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text, Modality::Audio],
        state: Vec::new(),
        tied_embeddings: true,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    };
    let mut imported = ImportedModel::new(model, 0);
    imported.modalities = vec![ModalityPlan {
        modality: Modality::Audio,
        placeholder_tokens: vec![AUDIO],
        encoder: None,
        tower: Some(tower()),
    }];
    imported
}

/// `TEXT x2, AUDIO x rows, TEXT` with one clip of `frames` frames.
fn tokens(rows: usize) -> Vec<u32> {
    let mut tokens = vec![TEXT, TEXT];
    tokens.extend(repeat_n(AUDIO, rows));
    tokens.push(TEXT);
    tokens
}

#[test]
fn segmented_audio_matches_whole_clip_tokens_and_keeps_prefix_features_identical() -> Result<()> {
    use super::super::prepare_segmented_audio;
    use crate::audio::LogMel;
    use infer_core::MediaId;

    let extractor = LogMel::new(BINS, 40, 4, 16_000)?;
    let imported = imported();
    let window_frames = tower().window_frames()?;
    assert_eq!(window_frames, 20);

    // Build a deterministic 60-frame audio signal (3 full windows at hop=4 -> 240 samples).
    let samples: Vec<f32> = (0..240_u16)
        .map(|i| {
            let t = f32::from(i);
            (t * 0.03).cos().mul_add(0.2, (t * 0.13).sin() * 0.4)
        })
        .collect();

    // Test growing prefixes: 10, 20, 30, 40, 50, 60 frames (40, 80, 120, 160, 200, 240 samples).
    let mut prev_full_segments: Vec<Vec<f32>> = Vec::new();
    for frames in [10usize, 20, 30, 40, 50, 60] {
        let slice = &samples[..frames * extractor.hop()];
        let segs = prepare_segmented_audio(&extractor, &imported, &[slice])?;
        assert_eq!(segs.clips.len(), 1);
        let seg_clip = &segs.clips[0];
        let seg_tokens: usize = seg_clip.segments.iter().map(|s| s.rows).sum();
        assert_eq!(
            seg_tokens,
            tower().stem.rows(frames)?,
            "frames={frames} token count must equal whole-clip stem rows"
        );
        let expected_segs = frames.div_ceil(window_frames);
        assert_eq!(seg_clip.segments.len(), expected_segs);
        for (idx, prev_feat) in prev_full_segments.iter().enumerate() {
            assert_eq!(
                &seg_clip.segments[idx].features, prev_feat,
                "segment {idx} features changed when clip grew to {frames} frames"
            );
        }
        if frames.is_multiple_of(window_frames) {
            prev_full_segments = seg_clip
                .segments
                .iter()
                .map(|s| s.features.clone())
                .collect();
        }
        let media = seg_clip
            .clone()
            .into_media_input(MediaId::ONE, 2..2 + seg_tokens)?;
        let prompt = TokenBuffer::from(tokens(seg_tokens));
        let plan = MediaPlan::from_sequence(&prompt, &[media])?.expect("media plan");
        let layout = media_plan_layout(&plan, &imported)?;
        assert_eq!(layout.next_rotary, seg_tokens + 3);
    }
    Ok(())
}
