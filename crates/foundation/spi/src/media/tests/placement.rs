//! Audio media spans: their alignment with placeholder tokens and their encoder windows.
use super::super::media_plan_layout;
use crate::{EncoderTower, ImportedModel, ModalityPlan};
use infer_core::{ModelId, Result};
use infer_ir::{
    BackboneKind, ConvStem, DataflowGraph, FeedForward, Head, MediaItem, MediaPlan, Mixer,
    Modality, ModelIr, PositionSpec, Rotary, StemActivation, StemLayer, TokenBuffer,
};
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
