use super::super::diagnose::{
    DiagnoseReport, EnvironmentSection, FallbackIssue, LibraryDiagnostic, ModelAuditSection,
    PhaseHotspots, RuntimeProbeSection, aggregate_hotspots, aggregate_idle, library_remediation,
    probe_note, remediation_for_reason,
};
use super::super::diagnose_render::render_with_color;
use crate::arguments::{Cli, Command};
use clap::Parser;
use infer_ir::kernel_catalog::{CellSource, KernelSelectionStatus};
use infer_ir::{
    DeviceTimingSample, HardwareCompatibilityRow, HardwareKernelMatrix, IdleBreakdown,
    KernelCompatibilityEntry, KernelDispatchEntry, KernelTierStatus, OpClass, TimedGraph,
    TimedInterval, TimedPhase, TimedSegment,
};
use infer_observe::{DeviceTimelineQuery, StepTimeline};
use std::path::Path;
use std::slice::from_ref;

#[test]
fn remediation_covers_vendor_and_fallback_reasons() {
    let cublas = remediation_for_reason("cublas_unavailable");
    assert!(cublas.contains("libcublas.so"));
    assert!(cublas.contains("LD_LIBRARY_PATH"));

    let cublas_lt = remediation_for_reason("cublaslt_unavailable");
    assert!(cublas_lt.contains("libcublasLt.so"));
    assert!(cublas_lt.contains("FP8"));

    assert!(remediation_for_reason("canonical_attention_profile").contains("bf16"));
    assert!(remediation_for_reason("moe_chunked_recurrent_disabled").contains("WY"));

    let lib_hint = library_remediation("cublasLt", false).unwrap_or_default();
    assert!(lib_hint.contains("LD_LIBRARY_PATH"));
    assert!(library_remediation("cublas", true).is_none());
}

#[test]
fn aggregate_hotspots_groups_sorts_and_computes_shares() {
    let query = DeviceTimelineQuery {
        records: vec![
            StepTimeline {
                sequence: 1,
                step: 1,
                program: 1,
                completed_us: 1000,
                sample: DeviceTimingSample {
                    rows: 128,
                    intervals: vec![TimedInterval {
                        phase: TimedPhase::Prefill,
                        start_ns: 0,
                        duration_ns: 1_000_000,
                    }],
                    segments: vec![
                        TimedSegment {
                            phase: TimedPhase::Prefill,
                            graph: TimedGraph::Target,
                            node: Some(0),
                            op: OpClass::Projection,
                            layer: Some(0),
                            variant: Some(0),
                            start_ns: 0,
                            duration_ns: 600_000,
                        },
                        TimedSegment {
                            phase: TimedPhase::Prefill,
                            graph: TimedGraph::Target,
                            node: Some(1),
                            op: OpClass::Projection,
                            layer: Some(1),
                            variant: Some(0),
                            start_ns: 600_000,
                            duration_ns: 200_000,
                        },
                        TimedSegment {
                            phase: TimedPhase::Prefill,
                            graph: TimedGraph::Target,
                            node: Some(2),
                            op: OpClass::Attention,
                            layer: Some(1),
                            variant: Some(1),
                            start_ns: 800_000,
                            duration_ns: 200_000,
                        },
                    ],
                    host: Vec::new(),
                    ..DeviceTimingSample::default()
                },
            },
            StepTimeline {
                sequence: 2,
                step: 2,
                program: 1,
                completed_us: 2000,
                sample: DeviceTimingSample {
                    rows: 1,
                    intervals: vec![TimedInterval {
                        phase: TimedPhase::Decode,
                        start_ns: 0,
                        duration_ns: 500_000,
                    }],
                    segments: vec![TimedSegment {
                        phase: TimedPhase::Decode,
                        graph: TimedGraph::Target,
                        node: Some(0),
                        op: OpClass::Recurrence,
                        layer: Some(0),
                        variant: None,
                        start_ns: 0,
                        duration_ns: 500_000,
                    }],
                    host: Vec::new(),
                    ..DeviceTimingSample::default()
                },
            },
        ],
        next: 2,
        evicted: 0,
        variants: vec!["fp8_gemm".to_owned(), "flashinfer".to_owned()],
    };

    let phases = aggregate_hotspots(&query);
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].phase, "prefill");
    assert_eq!(phases[0].steps, 1);
    assert_eq!(phases[0].entries.len(), 2);
    assert_eq!(phases[0].entries[0].variant, "fp8_gemm");
    assert_eq!(phases[0].entries[0].calls, 2);
    assert!((phases[0].entries[0].share_pct - 80.0).abs() < 1e-6);
    assert!((phases[0].entries[1].share_pct - 20.0).abs() < 1e-6);

    assert_eq!(phases[1].phase, "decode");
    assert_eq!(phases[1].entries[0].variant, "default");
    assert!((phases[1].entries[0].share_pct - 100.0).abs() < 1e-6);
}

#[test]
fn human_renderer_surfaces_missing_libs_fallbacks_without_python_hints() {
    let report = DiagnoseReport {
        environment: EnvironmentSection {
            backend: "cuda",
            driver_version: Some("CUDA 12.8".to_owned()),
            device: None,
            kernel_matrix: None,
            compatibility: Vec::new(),
            kernel_selections: Vec::new(),
            vendor_libraries: vec![LibraryDiagnostic {
                name: "cublasLt".to_owned(),
                available: false,
                resolved_path: None,
                searched_dirs: vec!["/usr/local/cuda/lib64".to_owned()],
                error: Some("cannot open shared object file".to_owned()),
                remediation: library_remediation("cublasLt", false),
            }],
            tuning_cache: None,
            note: None,
        },
        compatibility_matrix: Vec::new(),
        model: Some(ModelAuditSection {
            path: "/models/Qwen3.5-27B-FP8".to_owned(),
            status: "DEGRADED".to_owned(),
            attention_profile: "bf16".to_owned(),
            prefill_width: 512,
            batch_width: 3,
            draft_depth: 0,
            fast_groups: 13,
            fallback_groups: 1,
            fast_bindings: vec![KernelDispatchEntry {
                graph: "target:prefill".to_owned(),
                op: "attention".to_owned(),
                format: "bf16".to_owned(),
                variant: "attn:flashinfer_bf16".to_owned(),
                count: 16,
                fallback: false,
                reason: None,
                cell: Some("attention.prefill.flashinfer_bf16".to_owned()),
                framework: Some("flashinfer".to_owned()),
                source: Some(CellSource::Baseline),
            }],
            fallbacks: vec![FallbackIssue {
                graph: "target:prefill".to_owned(),
                op: "linear".to_owned(),
                format: "fp8".to_owned(),
                variant: "linear:fp8_channel_no_lt".to_owned(),
                count: 64,
                reason: "cublaslt_unavailable".to_owned(),
                remediation: remediation_for_reason("cublaslt_unavailable").to_owned(),
                cell: Some("projection.fp8_channel.mma".to_owned()),
                source: Some(CellSource::Ineligible),
            }],
            compile: None,
        }),
        runtime_probe: None,
    };
    let rendered = render_with_color(&report, false);
    assert!(rendered.contains("cublasLt"));
    assert!(rendered.contains("MISSING"));
    assert!(rendered.contains("/usr/local/cuda/lib64"));
    assert!(rendered.contains("cublaslt_unavailable"));
    assert!(rendered.contains("cell attention.prefill.flashinfer_bf16 [baseline]"));
    assert!(rendered.contains("cell projection.fp8_channel.mma [ineligible]"));
    assert!(!rendered.contains("kernel-diagnose.py"));
}

#[test]
fn human_renderer_renders_host_compatibility_and_matrix() {
    let report = DiagnoseReport {
        environment: EnvironmentSection {
            backend: "cuda",
            driver_version: Some("CUDA 13.5".to_owned()),
            device: None,
            kernel_matrix: Some(HardwareKernelMatrix {
                architecture: "sm_90".to_owned(),
                tiers: Vec::new(),
            }),
            compatibility: vec![
                KernelCompatibilityEntry {
                    family: "fp8_block_gemm".to_owned(),
                    recipe: "fp8-block-128".to_owned(),
                    status: KernelTierStatus::Active,
                    variant: "proj_gemm_fp8_mma (native m16n8k32)".to_owned(),
                    reason: None,
                },
                KernelCompatibilityEntry {
                    family: "nvfp4_gemm".to_owned(),
                    recipe: "nvfp4".to_owned(),
                    status: KernelTierStatus::Fallback,
                    variant: "proj_gemm_fp4_mma / decoded_bf16".to_owned(),
                    reason: Some("requires sm_100+ (got sm_90)".to_owned()),
                },
            ],
            kernel_selections: vec![
                KernelSelectionStatus {
                    family: "projection".to_owned(),
                    phase: "prefill".to_owned(),
                    profile: "nvfp4".to_owned(),
                    cell: Some("projection.nvfp4.mma".to_owned()),
                    framework: Some("aot".to_owned()),
                    label: Some("proj_gemm_fp4_mma / decoded_bf16".to_owned()),
                    rejected: vec![
                        "projection.nvfp4.cublaslt: requires sm_100+ (got sm_90)".to_owned(),
                    ],
                },
                KernelSelectionStatus {
                    family: "attention".to_owned(),
                    phase: "prefill".to_owned(),
                    profile: "bf16".to_owned(),
                    cell: None,
                    framework: None,
                    label: None,
                    rejected: vec![
                        "attention.prefill.flashinfer_bf16: artifact flashinfer-prefill not built"
                            .to_owned(),
                    ],
                },
            ],
            vendor_libraries: Vec::new(),
            tuning_cache: None,
            note: None,
        },
        compatibility_matrix: vec![HardwareCompatibilityRow {
            architecture: "sm_90".to_owned(),
            label: "Hopper (H100/H200)".to_owned(),
            driver_label: "CUDA 13.2+".to_owned(),
            driver_api: 13_020,
            entries: vec![KernelCompatibilityEntry {
                family: "fp8_block_gemm".to_owned(),
                recipe: "fp8-block-128".to_owned(),
                status: KernelTierStatus::Active,
                variant: "proj_gemm_fp8_mma (native m16n8k32)".to_owned(),
                reason: None,
            }],
        }],
        model: None,
        runtime_probe: None,
    };
    let rendered = render_with_color(&report, false);
    assert!(rendered.contains("Driver        CUDA 13.5"));
    assert!(rendered.contains("[Kernel Compatibility (Current Host)] (1/2 active)"));
    assert!(rendered.contains("fp8_block_gemm"));
    assert!(rendered.contains("requires sm_100+ (got sm_90)"));
    assert!(rendered.contains("[Compatibility Matrix (GPU x CUDA Driver)]"));
    assert!(rendered.contains("Hopper (H100/H200) (sm_90)"));
    assert!(rendered.contains("[Kernel Catalog (Baseline Resolution)]"));
    assert!(rendered.contains("projection prefill nvfp4"));
    assert!(rendered.contains("→ projection.nvfp4.mma [aot]"));
    assert!(rendered.contains("✗ projection.nvfp4.cublaslt: requires sm_100+ (got sm_90)"));
    assert!(rendered.contains("attention prefill bf16"));
    assert!(rendered.contains("→ unsupported"));
}

#[test]
fn cli_parses_diagnose_subcommand_forms() {
    let env_only = Cli::try_parse_from(["infer", "diagnose", "--matrix", "--json"])
        .and_then(Cli::into_command)
        .expect("parse bare diagnose");
    match env_only {
        Command::Diagnose(opts) => {
            assert!(opts.model_path.is_none());
            assert!(opts.matrix);
            assert!(opts.json);
        }
        _ => panic!("expected Diagnose command"),
    }

    let positional = Cli::try_parse_from([
        "infer",
        "diagnose",
        "/models/qwen",
        "--static-only",
        "--prompt-tokens",
        "64",
        "--decode-tokens",
        "8",
    ])
    .and_then(Cli::into_command)
    .expect("parse positional diagnose");
    match positional {
        Command::Diagnose(opts) => {
            assert_eq!(opts.model_path.as_deref(), Some(Path::new("/models/qwen")));
            assert!(opts.static_only);
            assert_eq!(opts.prompt_tokens, 64);
            assert_eq!(opts.decode_tokens, 8);
        }
        _ => panic!("expected Diagnose command"),
    }
}

#[test]
fn aggregate_hotspots_falls_back_to_phase_intervals_without_segments() {
    let query = DeviceTimelineQuery {
        records: vec![StepTimeline {
            sequence: 1,
            step: 1,
            program: 1,
            completed_us: 2500,
            sample: DeviceTimingSample {
                rows: 64,
                intervals: vec![
                    TimedInterval {
                        phase: TimedPhase::Prefill,
                        start_ns: 0,
                        duration_ns: 1_500_000,
                    },
                    TimedInterval {
                        phase: TimedPhase::Decode,
                        start_ns: 1_500_000,
                        duration_ns: 500_000,
                    },
                ],
                segments: Vec::new(),
                host: Vec::new(),
                ..DeviceTimingSample::default()
            },
        }],
        next: 1,
        evicted: 0,
        variants: Vec::new(),
    };
    let phases = aggregate_hotspots(&query);
    assert_eq!(phases.len(), 2);
    assert_eq!(phases[0].phase, "prefill");
    assert_eq!(phases[0].entries[0].op, "phase_total");
    assert!((phases[0].entries[0].total_us - 1500.0).abs() < 1e-6);
    assert_eq!(phases[1].phase, "decode");
    assert!((phases[1].entries[0].total_us - 500.0).abs() < 1e-6);
}

#[test]
fn cli_parses_diagnose_output_and_rejects_removed_profile_subcommand() {
    let parsed = Cli::try_parse_from([
        "infer",
        "diagnose",
        "/models/qwen",
        "--prompt-tokens",
        "128",
        "--output",
        "/tmp/report.json",
    ])
    .and_then(Cli::into_command)
    .expect("parse diagnose with output");
    match parsed {
        Command::Diagnose(opts) => {
            assert_eq!(opts.model_path.as_deref(), Some(Path::new("/models/qwen")));
            assert_eq!(opts.output.as_deref(), Some(Path::new("/tmp/report.json")));
            assert_eq!(opts.prompt_tokens, 128);
        }
        _ => panic!("expected Diagnose command"),
    }

    assert!(
        Cli::try_parse_from(["infer", "profile", "/models/qwen"]).is_err(),
        "redundant `profile` subcommand should be removed"
    );
}

#[test]
fn runtime_probe_note_flags_evictions_and_empty_phases() {
    assert!(probe_note(3, &[]).is_some_and(|n| n.contains("3 step(s) evicted")));
    assert!(probe_note(0, &[]).is_some_and(|n| n.contains("No device timeline records")));
    let dummy_phase = PhaseHotspots {
        phase: "decode".to_owned(),
        steps: 1,
        total_us: 100.0,
        entries: Vec::new(),
    };
    assert!(
        probe_note(2, from_ref(&dummy_phase))
            .is_some_and(|n| n.contains("2 device timeline step(s) evicted"))
    );
    assert!(probe_note(0, &[dummy_phase]).is_none());
}

#[test]
fn runtime_probe_renders_and_serializes_note_when_present() {
    let report = DiagnoseReport {
        environment: EnvironmentSection {
            backend: "cuda",
            driver_version: None,
            device: None,
            kernel_matrix: None,
            compatibility: Vec::new(),
            kernel_selections: Vec::new(),
            vendor_libraries: Vec::new(),
            tuning_cache: None,
            note: None,
        },
        compatibility_matrix: Vec::new(),
        model: None,
        runtime_probe: Some(RuntimeProbeSection {
            prompt_tokens: 1024,
            decode_tokens: 4,
            ttft_ms: Some(12.5),
            tpot_ms: Some(4.0),
            e2e_ms: 28.5,
            decode_tok_s: Some(250.0),
            note: probe_note(0, &[]),
            idle: None,
            phases: Vec::new(),
        }),
    };
    let rendered = render_with_color(&report, false);
    assert!(rendered.contains("No device timeline records collected"));
    let json = serde_json::to_string(&report).expect("serialize report with note");
    assert!(json.contains("\"note\":\"No device timeline records collected"));
}

#[test]
fn aggregate_idle_sums_causes_and_share() {
    let query = DeviceTimelineQuery {
        records: vec![
            StepTimeline {
                sequence: 1,
                step: 1,
                program: 1,
                completed_us: 1000,
                sample: DeviceTimingSample {
                    rows: 16,
                    intervals: vec![TimedInterval {
                        phase: TimedPhase::Prefill,
                        start_ns: 0,
                        duration_ns: 1_000_000,
                    }],
                    idle: IdleBreakdown {
                        total_ns: 200_000,
                        transfer_ns: 50_000,
                        memory_ns: 25_000,
                        input_preparation_ns: 75_000,
                        completion_ns: 30_000,
                    },
                    inter_step_gap_ns: 100_000,
                    ..DeviceTimingSample::default()
                },
            },
            StepTimeline {
                sequence: 2,
                step: 2,
                program: 1,
                completed_us: 2000,
                sample: DeviceTimingSample {
                    rows: 1,
                    intervals: vec![TimedInterval {
                        phase: TimedPhase::Decode,
                        start_ns: 0,
                        duration_ns: 500_000,
                    }],
                    ..DeviceTimingSample::default()
                },
            },
        ],
        next: 2,
        evicted: 0,
        variants: Vec::new(),
    };
    let idle = aggregate_idle(&query).unwrap();
    assert_eq!(idle.steps, 2);
    assert!((idle.idle_total_us - 200.0).abs() < 1e-6);
    assert!((idle.transfer_us - 50.0).abs() < 1e-6);
    assert!((idle.memory_us - 25.0).abs() < 1e-6);
    assert!((idle.input_preparation_us - 75.0).abs() < 1e-6);
    assert!((idle.completion_us - 30.0).abs() < 1e-6);
    assert!((idle.unattributed_us - 20.0).abs() < 1e-6);
    assert!((idle.idle_share_pct - 12.5).abs() < 1e-6);
}
