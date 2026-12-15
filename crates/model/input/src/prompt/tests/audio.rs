use infer_core::{ModelId, Result};
use infer_ir::{
    BackboneKind, ConvStem, DataflowGraph, FeedForward, Head, MediaItem, MediaPlan, Mixer,
    Modality, ModelIr, PositionSpec, Rotary, StemActivation, StemLayer, TokenBuffer,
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

fn clip(frames: usize, rows: usize) -> MediaItem {
    MediaItem {
        modality: Modality::Audio,
        pixels: vec![0.5; BINS * frames].into(),
        grid: (1, BINS, frames),
        span: 2..2 + rows,
    }
}

fn plan_of(tokens: Vec<u32>, item: MediaItem) -> Result<MediaPlan> {
    MediaPlan::from_items(&TokenBuffer::from(tokens), [(item, "clip")])
}

fn plan(frames: usize, rows: usize) -> Result<MediaPlan> {
    plan_of(tokens(rows), clip(frames, rows))
}

#[test]
fn an_audio_span_advances_positions_like_text() -> Result<()> {
    // 23 frames: two whole chunks (5 rows each) and a 3-frame tail (2 rows).
    let rows = tower().stem.rows(23)?;
    assert_eq!(rows, 12);
    let layout = media_plan_layout(&plan(23, rows)?, &imported())?;
    assert_eq!(layout.spans.len(), 1);
    assert_eq!(layout.spans[0].range, 2..2 + rows);
    assert!(layout.spans[0].rotary.is_none());
    assert!(layout.positions.is_none());
    assert_eq!(layout.next_rotary, rows + 3);
    Ok(())
}

#[test]
fn an_audio_span_that_disagrees_with_its_features_is_rejected() -> Result<()> {
    assert!(media_plan_layout(&plan(23, 11)?, &imported()).is_err());
    let mut wrong_bins = clip(23, 12);
    wrong_bins.grid = (1, BINS + 1, 23);
    assert!(media_plan_layout(&plan_of(tokens(12), wrong_bins)?, &imported()).is_err());
    Ok(())
}

#[test]
fn a_stray_audio_placeholder_outside_every_span_is_rejected() -> Result<()> {
    let mut stray = tokens(12);
    stray.push(AUDIO);
    assert!(media_plan_layout(&plan_of(stray, clip(23, 12))?, &imported()).is_err());
    Ok(())
}

#[test]
fn windows_cut_each_item_into_whole_window_sequences() -> Result<()> {
    // Windows of two chunks hold 10 rows; 23 frames make 12 rows.
    assert_eq!(tower().windows(23)?, [10, 2]);
    assert_eq!(tower().windows(20)?, [10]);
    Ok(())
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
