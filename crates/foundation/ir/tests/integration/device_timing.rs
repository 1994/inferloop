use infer_ir::kernel_catalog::CellSource;
use infer_ir::{
    CompileReport, CompiledRegionSummary, DeviceTimingConfig, DeviceTimingMode, DeviceTimingSample,
    DispatchTrack, ExecutionProfileInspection, IdleBreakdown, IdleCause, KernelDispatchEntry,
    OpClass, PassSummary, PrecisionPlan, TensorNode, TensorOp, TimedGraph, TimedInterval,
    TimedPhase, TimedSegment, VendorLibraryStatus,
};

#[test]
fn sampling_reads_one_of_every_n_measured_executions() {
    let every_four = DeviceTimingConfig {
        mode: DeviceTimingMode::Graph,
        sample_every: 4,
    };
    let sampled: Vec<u64> = (0..12).filter(|&n| every_four.samples(n)).collect();
    assert_eq!(sampled, [0, 4, 8]);

    let zero_means_every = DeviceTimingConfig {
        mode: DeviceTimingMode::Node,
        sample_every: 0,
    };
    assert!((0..5).all(|n| zero_means_every.samples(n)));

    let off = DeviceTimingConfig {
        mode: DeviceTimingMode::Off,
        sample_every: 1,
    };
    assert!((0..5).all(|n| !off.samples(n)));
}

#[test]
fn the_default_measures_graphs_and_samples() {
    let config = DeviceTimingConfig::default();
    assert_eq!(config.mode, DeviceTimingMode::Graph);
    assert!(config.sample_every > 1);
    let parsed: DeviceTimingConfig = serde_json::from_str(r#"{"mode":"node"}"#).unwrap();
    assert_eq!(parsed.mode, DeviceTimingMode::Node);
    assert_eq!(parsed.sample_every, config.sample_every);
}

#[test]
fn a_node_segment_takes_its_class_and_layer_from_the_graph() {
    let node = TensorNode {
        id: infer_core::OpId::new(7).unwrap(),
        layer: Some(12),
        op: TensorOp::Attention {
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        },
        inputs: Vec::new(),
        outputs: Vec::new(),
        states: Vec::new(),
    };
    let segment = TimedSegment::of_node(
        TimedPhase::Verify,
        TimedGraph::Target,
        (41, &node),
        (2_000, 5_000),
    );
    assert_eq!(segment.phase, TimedPhase::Verify);
    assert_eq!(segment.node, Some(41));
    assert_eq!(segment.op, OpClass::Attention);
    assert_eq!(segment.layer, Some(12));
    assert_eq!(segment.variant, None);
    assert_eq!((segment.start_ns, segment.duration_ns), (2_000, 5_000));
}

#[test]
fn a_sample_spans_its_intervals_and_round_trips() {
    let sample = DeviceTimingSample {
        rows: 4,
        intervals: vec![
            TimedInterval {
                phase: TimedPhase::Draft,
                start_ns: 0,
                duration_ns: 3_000,
            },
            TimedInterval {
                phase: TimedPhase::Verify,
                start_ns: 3_000,
                duration_ns: 9_000,
            },
        ],
        segments: Vec::new(),
        host: Vec::new(),
        idle: IdleBreakdown::default(),
        inter_step_gap_ns: 0,
    };
    assert_eq!(sample.total_ns(), 12_000);
    assert_eq!(DeviceTimingSample::default().total_ns(), 0);
    let json = serde_json::to_string(&sample).unwrap();
    assert_eq!(
        serde_json::from_str::<DeviceTimingSample>(&json).unwrap(),
        sample
    );
}

#[test]
fn idle_breakdown_conserves_gap_and_deserializes_legacy_samples() {
    let mut idle = IdleBreakdown::default();
    idle.add_gap(0, [100, 200, 300, 400]);
    assert_eq!(idle, IdleBreakdown::default());

    idle.add_gap(50, [0, 0, 0, 0]);
    assert_eq!(idle.total_ns, 50);
    assert_eq!(idle.attributed_ns(), 0);
    assert_eq!(idle.unattributed_ns(), 50);

    idle.add_gap(100, [10, 20, 30, 0]);
    assert_eq!(idle.total_ns, 150);
    assert_eq!(idle.by_cause(IdleCause::Transfer), 10);
    assert_eq!(idle.by_cause(IdleCause::Memory), 20);
    assert_eq!(idle.by_cause(IdleCause::InputPreparation), 30);
    assert_eq!(idle.by_cause(IdleCause::Completion), 0);
    assert_eq!(idle.unattributed_ns(), 90);

    let mut scaled = IdleBreakdown::default();
    scaled.add_gap(100, [100, 100, 100, 0]);
    assert_eq!(scaled.total_ns, 100);
    assert_eq!(scaled.attributed_ns(), 100);
    assert_eq!(scaled.unattributed_ns(), 0);

    let legacy = r#"{"rows":2,"intervals":[],"segments":[],"host":[]}"#;
    let parsed: DeviceTimingSample = serde_json::from_str(legacy).unwrap();
    assert_eq!(parsed.idle, IdleBreakdown::default());
    assert_eq!(parsed.inter_step_gap_ns, 0);
    let reencoded = serde_json::to_string(&parsed).unwrap();
    assert!(!reencoded.contains("inter_step_gap_ns"));
}

#[test]
fn classes_index_their_own_table_positions() {
    for (position, class) in OpClass::ALL.iter().enumerate() {
        assert_eq!(class.index(), position, "{}", class.label());
    }
    assert_eq!(OpClass::of(&TensorOp::Linear), OpClass::Projection);
    assert_eq!(
        OpClass::of(&TensorOp::ExpertLinear {
            experts: 8,
            active: 2,
            input: 64,
            output: 64,
            routed_input: true,
        }),
        OpClass::Projection
    );
}

#[test]
fn execution_profile_audit_fields_are_backward_compatible_and_round_trip() {
    let legacy_json = r#"{
        "prefill_width": 64,
        "batch_width": 1,
        "draft_depth": 0,
        "automatic_prefill": true,
        "arena_budget_bytes": 1024,
        "attention_profile": "bf16"
    }"#;
    let legacy: ExecutionProfileInspection = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(legacy.kernel_dispatches, Vec::new());
    assert_eq!(legacy.vendor_libraries, Vec::new());
    assert_eq!(legacy.compile_report, None);

    let populated = ExecutionProfileInspection {
        concurrency: None,
        prefill_width: 64,
        pooled_prefill_width: None,
        batch_width: 1,
        draft_depth: 0,
        automatic_prefill: true,
        arena_budget_bytes: 1024,
        attention_profile: "bf16".to_owned(),
        precise_prefix_positions: Some(0),
        kernel_dispatches: vec![
            KernelDispatchEntry {
                graph: "target".to_owned(),
                op: "linear".to_owned(),
                format: "fp8-channel".to_owned(),
                variant: "linear:fp8_channel_lt_or_mma".to_owned(),
                count: 28,
                fallback: false,
                reason: None,
                cell: Some("projection.fp8_channel.cublaslt".to_owned()),
                framework: Some("cublaslt".to_owned()),
                source: Some(CellSource::Selected),
            },
            KernelDispatchEntry {
                graph: "target".to_owned(),
                op: "expert_linear".to_owned(),
                format: "fp8-channel".to_owned(),
                variant: "expert:row_fallback".to_owned(),
                count: 84,
                fallback: true,
                reason: Some("unbatched_fp8_expert".to_owned()),
                cell: None,
                framework: None,
                source: None,
            },
        ],
        vendor_libraries: vec![
            VendorLibraryStatus {
                name: "cublas".to_owned(),
                available: true,
                detail: None,
            },
            VendorLibraryStatus {
                name: "cublasLt".to_owned(),
                available: true,
                detail: None,
            },
        ],
        compile_report: Some(CompileReport {
            precision: PrecisionPlan::bf16(),
            total_nodes: 12,
            planned_steps: 9,
            fused_regions: 2,
            absorbed_nodes: 3,
            track_a_steps: 8,
            track_b_steps: 1,
            fallback_steps: 0,
            glue_share_pct_tenths: 25,
            regions: vec![CompiledRegionSummary {
                kind: "gated_product".to_owned(),
                count: 2,
                absorbed_nodes: 2,
                track: DispatchTrack::TrackAAnchor,
            }],
            pass_trace: vec![PassSummary {
                pass: "fusion_partition".to_owned(),
                transformations: 2,
            }],
            warnings: Vec::new(),
        }),
    };
    let encoded = serde_json::to_string(&populated).unwrap();
    let decoded: ExecutionProfileInspection = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, populated);
}
