//! Pipeline IR construction, serialization round-trip, and validation checks.
use infer_core::{ErrorCode, ModelId, StageId};
use infer_ir::{
    BackboneKind, DType, FeedForward, Head, Link, Mixer, ModelIr, Pipeline, PositionSpec,
    PrecisionPlan, Rotary, Stage, StageKind, Tap,
};
use std::num::NonZeroU64;

const STAGE_TWO: StageId = match NonZeroU64::new(2) {
    Some(id) => StageId::from_nonzero(id),
    None => unreachable!(),
};
const STAGE_THREE: StageId = match NonZeroU64::new(3) {
    Some(id) => StageId::from_nonzero(id),
    None => unreachable!(),
};

fn test_model(layers: usize, head: Head) -> ModelIr {
    ModelIr {
        id: ModelId::ONE,
        backbone: BackboneKind::Decoder,
        vocab_size: 32,
        hidden_size: 16,
        max_sequence: 64,
        mixers: vec![
            Mixer::Attention {
                query_heads: 2,
                kv_heads: 1,
                head_dim: 8,
                sliding_window: None,
                output_gate: false,
                qk_norm: false,
                sparse_indexer: None,
            };
            layers
        ],
        feed_forward: FeedForward::Dense { intermediate: 32 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: Vec::new(),
            interleaved: false,
        }),
        norm_epsilon: 1e-6,
        norm_weight_offset: 0.0,
        heads: vec![head],
        modalities: Vec::new(),
        state: Vec::new(),
        tied_embeddings: false,
        media_features: 0,
        embedding_dim: None,
        default_pooling: None,
        topology: None,
        ple: None,
    }
}

fn three_stages() -> (Vec<Stage>, Vec<Link>) {
    let stages = vec![
        Stage {
            id: StageId::ONE,
            kind: StageKind::Autoregressive,
            model: test_model(4, Head::LanguageModel),
            precision: None,
            weight_prefix: "thinker.".to_owned(),
            component_dir: None,
        },
        Stage {
            id: STAGE_TWO,
            kind: StageKind::Autoregressive,
            model: test_model(2, Head::LanguageModel),
            precision: Some(PrecisionPlan::bf16()),
            weight_prefix: "talker.".to_owned(),
            component_dir: None,
        },
        Stage {
            id: STAGE_THREE,
            kind: StageKind::Streaming {
                carried_bytes: 4096,
            },
            model: test_model(2, Head::Audio),
            precision: Some(PrecisionPlan::bf16()),
            weight_prefix: "code2wav.".to_owned(),
            component_dir: None,
        },
    ];
    let links = vec![
        Link {
            from: (StageId::ONE, Tap::Hidden { layer: 2 }),
            to: STAGE_TWO,
            capacity_rows: 64,
        },
        Link {
            from: (StageId::ONE, Tap::TokenEmbedding),
            to: STAGE_TWO,
            capacity_rows: 32,
        },
        Link {
            from: (STAGE_TWO, Tap::Frames { groups: 16 }),
            to: STAGE_THREE,
            capacity_rows: 16,
        },
    ];
    (stages, links)
}

#[test]
fn single_stage_pipeline_has_one_ar_stage_and_no_links() {
    let model = test_model(2, Head::LanguageModel);
    let pipeline = Pipeline::single(model.clone());
    assert!(pipeline.is_single_stage());
    assert_eq!(pipeline.stages.len(), 1);
    assert_eq!(pipeline.stage(StageId::ONE).map(|s| &s.model), Some(&model));
    assert!(pipeline.stage(STAGE_TWO).is_none());
    assert!(pipeline.validate().is_ok());
}

#[test]
fn three_stage_pipeline_validates_and_roundtrips_json() {
    let (stages, links) = three_stages();
    let pipeline = Pipeline::new(stages, links).unwrap();
    assert!(!pipeline.is_single_stage());
    assert_eq!(pipeline.stages.len(), 3);
    assert_eq!(pipeline.links.len(), 3);
    let json = serde_json::to_string(&pipeline).unwrap();
    let decoded: Pipeline = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, pipeline);
    assert!(decoded.validate().is_ok());
    assert_eq!(
        decoded.stage(STAGE_THREE).map(|s| s.kind),
        Some(StageKind::Streaming {
            carried_bytes: 4096
        })
    );
    assert_eq!(
        decoded.stage(STAGE_THREE).map(|s| s.model.heads.as_slice()),
        Some([Head::Audio].as_slice())
    );
    let _ = DType::Bf16;
}

#[test]
fn pipeline_validation_rejects_structural_and_link_defects() {
    let err = Pipeline::new(Vec::new(), Vec::new()).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidInput);

    // Duplicate stage ID.
    let (mut stages, links) = three_stages();
    stages[1].id = StageId::ONE;
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Zero carried bytes on streaming stage.
    let (mut stages, links) = three_stages();
    stages[2].kind = StageKind::Streaming { carried_bytes: 0 };
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Escaping or nested component_dir.
    for bad in ["", ".", "..", "a/b", r"a\b"] {
        let (mut stages, links) = three_stages();
        stages[0].component_dir = Some(bad.to_owned());
        assert_eq!(
            Pipeline::new(stages, links).unwrap_err().code,
            ErrorCode::InvalidInput,
            "accepted bad component_dir {bad:?}"
        );
    }

    // Zero link capacity.
    let (stages, mut links) = three_stages();
    links[0].capacity_rows = 0;
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Topological violation (backward / self-loop) and unknown stage.
    let (stages, mut links) = three_stages();
    links[0].from.0 = STAGE_TWO;
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    let (stages, mut links) = three_stages();
    let stage_four = StageId::new(4).unwrap();
    links[0].to = stage_four;
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Out-of-range hidden tap layer.
    let (stages, mut links) = three_stages();
    links[0].from.1 = Tap::Hidden { layer: 4 };
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Zero codebook groups on frames tap.
    let (stages, mut links) = three_stages();
    links[2].from.1 = Tap::Frames { groups: 0 };
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );

    // Duplicate link.
    let (stages, mut links) = three_stages();
    let dup = links[0];
    links.push(dup);
    assert_eq!(
        Pipeline::new(stages, links).unwrap_err().code,
        ErrorCode::InvalidInput
    );
}
