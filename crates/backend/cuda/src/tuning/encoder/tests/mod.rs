use super::evidence::INEXACT_MAX_ERROR;
use super::*;
use crate::kernel_source::runtime::bf16;
use crate::tuning::MIN_REPS;
use crate::tuning::TilingTable;
use crate::tuning::resident_gemm::{MeasurementOrder, PairedTimes};
use crate::tuning::scope::DeviceScope;
use crate::tuning::search::{self, Evidence};
use infer_cuda_kernels::contract::{EncoderAttentionKernel, EncoderAttentionTile};
use std::env::temp_dir;
use std::fs::remove_file;
use std::process::id;

mod hardware;

fn sample_times(base_ms: f32, cand_ms: f32) -> PairedTimes {
    PairedTimes {
        baseline_ms: vec![base_ms; MIN_REPS],
        candidate_ms: vec![cand_ms; MIN_REPS],
        baseline_median_ms: base_ms,
        candidate_median_ms: cand_ms,
        speedup: base_ms / cand_ms,
    }
}

fn sample_key(shape: Shape, fingerprint: &str) -> Key {
    Key::scoped(
        DeviceScope {
            hardware: r#"{"architecture":"sm_80","multiprocessors":108}"#.to_owned(),
            driver_version: 13_040,
            driver_build: Some("NVRM version: test-build".to_owned()),
        },
        fingerprint.to_owned(),
        SCHEMA,
        shape,
    )
}

fn sample_entry(shape: Shape, selected: Choice, fingerprint: &str) -> Entry {
    let protocol = shape.protocol();
    let trials = protocol
        .candidates
        .iter()
        .map(|&choice| {
            let cand_ms = if choice == selected { 0.8 } else { 1.05 };
            Trial {
                choice,
                order: MeasurementOrder::BaselineFirst,
                cold: sample_times(1.0, cand_ms),
                warm: sample_times(1.0, cand_ms),
            }
        })
        .collect();
    let confirm_ms = if selected == protocol.baseline {
        1.0
    } else {
        0.8
    };
    Entry {
        key: sample_key(shape, fingerprint),
        evidence: Evidence {
            selected,
            exact_candidates_verified: true,
            trials,
            rejected: Some(Vec::new()),
            confirmation: Trial {
                choice: selected,
                order: MeasurementOrder::CandidateFirst,
                cold: sample_times(1.0, confirm_ms),
                warm: sample_times(1.0, confirm_ms),
            },
            max_error: shape.uses_tolerance().then_some(0.004),
            cell: None,
        },
    }
}

#[test]
fn all_encoder_shapes_have_valid_protocols_and_distinct_candidates() {
    let shapes = [
        Shape::attention(8, 1, 256, 512),
        Shape::attention(4, 1, 512, 0),
        Shape::attention(12, 12, 64, 0),
        Shape::attention(12, 12, 64, 0).admit_cutlass(true),
        Shape::RmsNorm { dim: 512 },
        Shape::PostNormResidual { dim: 512 },
        Shape::PostNormResRmsNorm { dim: 768 },
        Shape::QkvNormRope {
            q_heads: 8,
            kv_heads: 1,
            head_dim: 256,
        },
        Shape::VisionQkvRope2d {
            heads: 12,
            head_dim: 64,
        },
        Shape::GeluTanhMul { inter: 2048 },
        Shape::PleGateMul {
            num_layers: 24,
            hidden: 512,
        },
        Shape::EmbedScale { hidden: 512 },
        Shape::Pool { hidden: 512 },
        Shape::VisionAddPos { hidden: 768 },
        Shape::ScatterRows { hidden: 512 },
    ];
    for shape in shapes {
        assert!(shape.valid(), "{shape:?} should be valid");
        let protocol = shape.protocol();
        assert_ne!(protocol.candidates.len(), 0);
        assert!(!protocol.candidates.contains(&protocol.baseline));
        let winner = protocol.candidates[0];
        let entry = sample_entry(shape, winner, "digest-a");
        assert!(entry.valid(), "{shape:?} sample entry should validate");
    }
}

#[test]
fn invalid_entries_and_stale_ptx_digests_are_rejected() {
    let attn = Shape::attention(8, 1, 256, 512);
    let mut bad = sample_entry(
        attn,
        Choice::Attention(AttentionChoice::Compact),
        "digest-a",
    );
    bad.evidence.max_error = Some(0.001);
    assert!(
        !bad.valid(),
        "bitwise attention family must reject non-exact max_error"
    );

    let norm = Shape::PostNormResRmsNorm { dim: 512 };
    let mut bad_norm = sample_entry(norm, Choice::Norm(NormChoice::Block128Vec), "digest-a");
    bad_norm.evidence.max_error = Some(0.05);
    assert!(
        !bad_norm.valid(),
        "norm family must reject error above tolerance"
    );

    let path = temp_dir().join(format!("infer-encoder-tuning-test-{}.json", id()));
    let _ = remove_file(&path);
    let good = sample_entry(
        attn,
        Choice::Attention(AttentionChoice::Compact),
        "digest-a",
    );
    search::store(Some(&path), FAMILY, &good);
    let table = TilingTable::load(&path).expect("saved table should load");
    let hit = search::lookup(&table, FAMILY, &good.key, Entry::valid);
    assert_eq!(
        hit.map(|e| e.evidence.selected),
        Some(Choice::Attention(AttentionChoice::Compact))
    );
    let stale_key = sample_key(attn, "digest-b");
    assert!(
        search::lookup(&table, FAMILY, &stale_key, Entry::valid).is_none(),
        "different PTX digest must invalidate cached tuning entry"
    );
    let _ = remove_file(&path);
}

#[test]
fn kernel_plan_records_every_operator_family() {
    let mut plan = EncoderKernelPlan::default();
    plan.record(
        Shape::attention(8, 1, 256, 512),
        Choice::Attention(AttentionChoice::Compact),
    );
    plan.record(
        Shape::PostNormResRmsNorm { dim: 512 },
        Choice::Norm(NormChoice::Paired256Vec),
    );
    plan.record(
        Shape::QkvNormRope {
            q_heads: 8,
            kv_heads: 1,
            head_dim: 256,
        },
        Choice::Qkv(QkvChoice::HeadBlock),
    );
    plan.record(
        Shape::VisionQkvRope2d {
            heads: 12,
            head_dim: 64,
        },
        Choice::VisionRope(VisionRopeChoice::Warps4),
    );
    plan.record(
        Shape::GeluTanhMul { inter: 2048 },
        Choice::Block(BlockChoice::Threads512),
    );
    assert_eq!(
        plan.attention.get(&(8, 1, 256, 512)),
        Some(&EncoderAttentionChoice {
            kernel: EncoderAttentionKernel::Native,
            tile: EncoderAttentionTile::Compact,
        })
    );
    assert_eq!(
        plan.post_norm_res_rmsnorm.get(&512),
        Some(&EncoderNormVariant::Paired256Vec)
    );
    assert_eq!(
        plan.qkv_norm_rope.get(&(8, 1, 256)),
        Some(&EncoderQkvVariant::HeadBlock)
    );
    assert_eq!(plan.vision_qkv_warps, EncoderVisionRopeWarps::Warps4);
    assert_eq!(
        plan.gelu_tanh_mul.get(&2048),
        Some(&EncoderBlockThreads::Threads512)
    );
}

#[test]
fn cutlass_candidates_join_only_admitted_full_attention_at_head_dim_64() {
    let cutlass = [
        Choice::Attention(AttentionChoice::CutlassWide),
        Choice::Attention(AttentionChoice::CutlassCompact),
    ];
    let offers = |shape: Shape| {
        let candidates = shape.protocol().candidates;
        cutlass.iter().all(|choice| candidates.contains(choice))
    };
    assert!(offers(Shape::attention(16, 4, 64, 0).admit_cutlass(true)));
    // Not on a device where the cell does not run, nor for shapes outside its geometry.
    assert!(!offers(Shape::attention(16, 4, 64, 0).admit_cutlass(false)));
    assert!(!offers(Shape::attention(8, 1, 256, 0).admit_cutlass(true)));
    assert!(!offers(Shape::attention(8, 1, 64, 512).admit_cutlass(true)));
    // Admission is part of the key, so native-only and CUTLASS records never collide.
    assert_ne!(
        Shape::attention(16, 4, 64, 0),
        Shape::attention(16, 4, 64, 0).admit_cutlass(true)
    );
    // Only a shape offering an inexact candidate records a deviation.
    assert!(
        Shape::attention(16, 4, 64, 0)
            .admit_cutlass(true)
            .uses_tolerance()
    );
    assert!(!Shape::attention(16, 4, 64, 0).uses_tolerance());
}

#[test]
fn admitted_records_need_a_deviation_within_the_inexact_tolerance() {
    let shape = Shape::attention(16, 16, 64, 0).admit_cutlass(true);
    let selected = Choice::Attention(AttentionChoice::CutlassWide);
    let mut entry = sample_entry(shape, selected, "digest-a");
    assert!(entry.valid());
    entry.evidence.max_error = Some(INEXACT_MAX_ERROR);
    assert!(!entry.valid(), "the tolerance bound is exclusive");
    entry.evidence.max_error = None;
    assert!(
        !entry.valid(),
        "an inexact search must record its deviation"
    );
}

#[test]
fn native_choices_verify_exact_bits_and_cutlass_within_tolerance() -> Result<()> {
    let expected = [bf16::from_f32(1.0), bf16::from_f32(-0.5)];
    let nudged = [bf16::from_f32(1.007_812_5), bf16::from_f32(-0.5)];
    let compact = Choice::Attention(AttentionChoice::Compact);
    let cutlass = Choice::Attention(AttentionChoice::CutlassCompact);
    assert!(verify_output(compact, &nudged, &expected).is_err());
    assert_eq!(verify_output(compact, &expected, &expected)?, None);
    assert_eq!(
        verify_output(cutlass, &nudged, &expected)?,
        Some(0.007_812_5)
    );
    let far = [bf16::from_f32(1.5), bf16::from_f32(-0.5)];
    assert!(verify_output(cutlass, &far, &expected).is_err());
    let nan = [bf16::from_f32(f32::NAN), bf16::from_f32(-0.5)];
    assert!(verify_output(cutlass, &nan, &expected).is_err());
    Ok(())
}

#[test]
fn kernel_plan_maps_cutlass_choices_to_the_cutlass_kernel() {
    let mut plan = EncoderKernelPlan::default();
    let shape = Shape::attention(16, 16, 64, 0).admit_cutlass(true);
    plan.record(shape, Choice::Attention(AttentionChoice::CutlassCompact));
    assert_eq!(
        plan.attention.get(&(16, 16, 64, 0)),
        Some(&EncoderAttentionChoice {
            kernel: EncoderAttentionKernel::CutlassFmha,
            tile: EncoderAttentionTile::Compact,
        })
    );
}
