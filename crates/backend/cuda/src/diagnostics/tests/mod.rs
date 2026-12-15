use super::{
    DiagnosticsConfig, EXECUTION_PROFILE_VAR, GRAPH_ONLY_VAR, GRAPH_PROFILE_VAR, GraphProfileScope,
};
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
