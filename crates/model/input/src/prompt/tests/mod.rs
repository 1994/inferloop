mod audio;

use super::*;
use infer_core::ModelId;
use infer_ir::{BackboneKind, FeedForward, Head, Mixer, ModelIr, PositionSpec, Rotary};
use infer_spi::ModalityPlan;

const IMAGE: u32 = 248_056;
const VIDEO: u32 = 248_057;
const VISION_START: u32 = 248_053;
const VISION_END: u32 = 248_054;

fn multimodal_stub() -> ImportedModel {
    let model = ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Multimodal,
        vocab_size: 256_000,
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
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![Head::LanguageModel],
        modalities: vec![Modality::Text, Modality::Image, Modality::Video],
        state: Vec::new(),
        tied_embeddings: true,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    };
    let mut imported = ImportedModel::new(model, 0);
    imported.modalities = vec![
        ModalityPlan {
            modality: Modality::Image,
            placeholder_tokens: vec![IMAGE],
            encoder: None,
            tower: None,
        },
        ModalityPlan {
            modality: Modality::Video,
            placeholder_tokens: vec![VIDEO],
            encoder: None,
            tower: None,
        },
    ];
    imported
}

#[test]
fn foreign_modality_placeholders_are_rejected() -> Result<()> {
    let imported = multimodal_stub();
    let video = placeholders(&imported, &Modality::Video)?[0];
    assert!(
        reject_foreign_placeholders(
            &imported,
            &[VISION_START, video, VISION_END],
            &Modality::Image
        )
        .is_err()
    );
    assert!(
        reject_foreign_placeholders(
            &imported,
            &[VISION_START, IMAGE, VISION_END],
            &Modality::Video
        )
        .is_err()
    );
    reject_foreign_placeholders(
        &imported,
        &[VISION_START, IMAGE, VISION_END],
        &Modality::Image,
    )?;
    Ok(())
}
