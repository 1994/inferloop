use super::{
    DiagnosticsConfig, EXECUTION_PROFILE_VAR, GRAPH_ONLY_VAR, GRAPH_PROFILE_VAR, GraphProfileScope,
    OpClassTotals, millis_to_micros,
};
use infer_ir::{OpClass, TimedGraph, TimedPhase, TimedSegment};
use std::ffi::OsString;
use std::path::PathBuf;

fn read(vars: &'static [(&'static str, &'static str)]) -> DiagnosticsConfig {
    DiagnosticsConfig::from_lookup(|name| {
        vars.iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| OsString::from(value))
    })
}

#[test]
fn nothing_set_means_no_diagnostics() {
    assert_eq!(read(&[]), DiagnosticsConfig::default());
}

#[test]
fn paths_are_read_and_an_empty_value_counts_as_unset() {
    let config = read(&[
        (EXECUTION_PROFILE_VAR, "exec.jsonl"),
        (GRAPH_PROFILE_VAR, ""),
    ]);
    assert_eq!(config.execution_profile, Some(PathBuf::from("exec.jsonl")));
    assert_eq!(config.graph_profile, None);
}

#[test]
fn only_the_value_one_selects_whole_graph_timing() {
    assert_eq!(
        read(&[(GRAPH_ONLY_VAR, "1")]).graph_scope,
        GraphProfileScope::Graph
    );
    for value in ["0", "true", ""] {
        let config = DiagnosticsConfig::from_lookup(|name| {
            (name == GRAPH_ONLY_VAR).then(|| OsString::from(value))
        });
        assert_eq!(config.graph_scope, GraphProfileScope::Node, "{value:?}");
    }
}

#[test]
fn op_class_totals_aggregate_every_ir_class_and_empty_is_none() {
    assert_eq!(OpClassTotals::from_segments(&[]), None);
    let segments: Vec<TimedSegment> = OpClass::ALL
        .iter()
        .enumerate()
        .map(|(idx, &op)| TimedSegment {
            phase: TimedPhase::Prefill,
            graph: TimedGraph::Target,
            node: Some(u32::try_from(idx).unwrap()),
            op,
            layer: Some(0),
            variant: None,
            start_ns: 0,
            duration_ns: u64::try_from(idx + 1).unwrap() * 1_000,
        })
        .collect();
    let totals = OpClassTotals::from_segments(&segments).expect("non-empty segments");
    let expected_sum: u64 = (1..=OpClass::ALL.len() as u64).map(|n| n * 1_000).sum();
    assert_eq!(totals.total_ns(), expected_sum);
    let json = serde_json::to_value(totals).unwrap();
    for (idx, class) in OpClass::ALL.iter().enumerate() {
        assert_eq!(json[class.label()], (idx + 1) * 1_000);
    }
}

#[test]
fn millis_to_micros_clamps_non_finite_and_negative() {
    assert_eq!(millis_to_micros(1.25), 1_250);
    assert_eq!(millis_to_micros(0.0), 0);
    assert_eq!(millis_to_micros(-5.0), 0);
    assert_eq!(millis_to_micros(f32::NAN), 0);
    assert_eq!(millis_to_micros(f32::INFINITY), 0);
}
