use super::super::tty_log::{
    format_duration_ms, render_compile_line, render_event, render_progress_bar,
    render_readiness_card,
};
use std::collections::BTreeMap;
use tracing::Level;

#[test]
fn formats_durations_and_progress_bars_cleanly() {
    assert_eq!(format_duration_ms(0), "0ms");
    assert_eq!(format_duration_ms(463), "463ms");
    assert_eq!(format_duration_ms(1250), "1.25s");
    assert_eq!(format_duration_ms(12502), "12.50s");

    assert_eq!(render_progress_bar(0), "[--------------------]");
    assert_eq!(render_progress_bar(50), "[##########----------]");
    assert_eq!(render_progress_bar(100), "[####################]");
    assert_eq!(render_progress_bar(180), "[####################]");
}

#[test]
fn renders_compile_summary_with_and_without_color() {
    let mut fields = BTreeMap::new();
    fields.insert("total_nodes", "435".to_owned());
    fields.insert("planned_steps", "279".to_owned());
    fields.insert("fused_regions", "78".to_owned());
    fields.insert("absorbed_nodes", "156".to_owned());
    fields.insert("precision", "Bf16".to_owned());
    fields.insert("glue_share_pct", "0.0".to_owned());

    let plain = render_compile_line(&fields, false);
    assert!(!plain.contains('\x1b'));
    assert!(plain.contains("435 -> 279 steps (78 fused, 156 absorbed, Bf16, glue 0.0%)"));

    let colored = render_compile_line(&fields, true);
    assert!(colored.contains("\x1b[32m[ok]\x1b[0m"));
}

#[test]
fn renders_readiness_card_statuses_and_filters_internal_noise() {
    let mut fields = BTreeMap::new();
    fields.insert("message", "startup kernel readiness report".to_owned());
    fields.insert("status", "FAST_PATH_READY".to_owned());
    fields.insert("backend", "Cuda".to_owned());
    fields.insert("precision", "Bf16".to_owned());
    fields.insert("attention_profile", "bf16".to_owned());
    fields.insert("prefill_width", "512".to_owned());
    fields.insert("batch_width", "1".to_owned());
    fields.insert("fast_groups", "12".to_owned());
    fields.insert("fallback_groups", "0".to_owned());
    fields.insert("vendor_libs", "cublas=ok,cublasLt=ok".to_owned());
    fields.insert(
        "key_bindings",
        "target:prefill/linear=cublas_dense(139), target:decode/attention=split_gqa_decode(6)"
            .to_owned(),
    );
    fields.insert(
        "next_step",
        "all static fast-path bindings active (run kernel-diagnose.py to verify runtime roofline)"
            .to_owned(),
    );

    let card = render_readiness_card(&fields, false);
    assert!(!card.contains('\x1b'));
    assert!(card.contains("[FAST_PATH_READY]"));
    assert!(card.contains("target:prefill/linear=cublas_dense(139)"));
    assert!(card.contains("target:decode/attention=split_gqa_decode(6)"));

    fields.insert("status", "SUBOPTIMAL".to_owned());
    assert!(render_readiness_card(&fields, true).contains("\x1b[1;33m[SUBOPTIMAL]\x1b[0m"));

    fields.insert("status", "DEGRADED".to_owned());
    assert!(render_readiness_card(&fields, true).contains("\x1b[1;31m[DEGRADED]\x1b[0m"));

    let mut internal = BTreeMap::new();
    internal.insert("message", "planned pooled CUDA serving storage".to_owned());
    let rendered = render_event("infer::executor", Level::INFO, &internal, 100, false);
    assert!(rendered.skip);
}
