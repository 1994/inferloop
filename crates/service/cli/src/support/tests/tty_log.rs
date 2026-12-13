use super::super::tty_card::{CARD_OUTER_WIDTH, align_row, render_readiness_card, visible_width};
use super::super::tty_log::{
    PostStartupFilter, TtyLogLayer, format_duration_ms, render_compile_line, render_event,
    render_progress_bar,
};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tracing::subscriber::with_default;
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::layer::{Context, Layer, SubscriberExt};
use tracing_subscriber::{EnvFilter, registry};

#[test]
fn formats_durations_progress_bars_and_visible_alignment() {
    assert_eq!(format_duration_ms(0), "0ms");
    assert_eq!(format_duration_ms(463), "463ms");
    assert_eq!(format_duration_ms(1250), "1.25s");
    assert_eq!(format_duration_ms(12502), "12.50s");

    assert_eq!(render_progress_bar(0), "────────────────────");
    assert_eq!(render_progress_bar(50), "━━━━━━━━━━──────────");
    assert_eq!(render_progress_bar(100), "━━━━━━━━━━━━━━━━━━━━");
    assert_eq!(render_progress_bar(180), "━━━━━━━━━━━━━━━━━━━━");

    let colored = "\x1b[32m✓\x1b[0m Weights";
    assert_eq!(visible_width(colored), 9);
    let aligned = align_row(colored, "\x1b[2m542ms\x1b[0m", 20);
    assert_eq!(visible_width(&aligned), 20);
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
    assert!(plain.contains("435 → 279 steps · 78 fused · 156 absorbed · Bf16 · glue 0.0%"));

    let colored = render_compile_line(&fields, true);
    assert!(colored.contains("\x1b[32m✓\x1b[0m"));
}

#[test]
fn readiness_card_right_borders_align_and_skip_micro_noise() {
    let mut fields = BTreeMap::new();
    fields.insert("message", "startup kernel readiness report".to_owned());
    fields.insert("status", "FAST_PATH_READY".to_owned());
    fields.insert("backend", "Cuda".to_owned());
    fields.insert("precision", "Bf16".to_owned());
    fields.insert("attention_profile", "bf16".to_owned());
    fields.insert("prefill_width", "512".to_owned());
    fields.insert("batch_width", "3".to_owned());
    fields.insert("fast_groups", "13".to_owned());
    fields.insert("fallback_groups", "0".to_owned());
    fields.insert("vendor_libs", "cublas=ok,cublasLt=ok".to_owned());
    fields.insert(
        "key_bindings",
        "target:prefill/attention=attn:flashinfer_bf16(6), target:prefill/delta=delta:chunked_wy(18), target:prefill/linear=linear:cublas_dense(139), target:decode/linear=linear:dense_gemv(187), draft:decode/linear=linear:fp8_channel_gemv(7)"
            .to_owned(),
    );

    for color in [false, true] {
        let card = render_readiness_card(&fields, color);
        for line in card.lines() {
            assert_eq!(
                visible_width(line),
                CARD_OUTER_WIDTH,
                "misaligned row: {line}"
            );
        }
        if !color {
            assert!(!card.contains('\x1b'));
        }
        assert!(card.contains("FAST PATH READY"));
        assert!(card.contains("Prefill"));
        assert!(card.contains("Decode"));
        assert!(card.contains("Draft"));
        assert!(card.contains("flashinfer_bf16(6)"));
    }

    for status in ["FAST_PATH_READY", "SUBOPTIMAL", "DEGRADED"] {
        fields.insert("status", status.to_owned());
        fields.insert("vendor_libs", "cublas=ok,cublasLt=ok".to_owned());
        let card = render_readiness_card(&fields, true);
        assert!(!card.contains("kernel-diagnose.py"));
        assert!(card.contains("infer diagnose"));
        for line in card.lines() {
            assert_eq!(
                visible_width(line),
                CARD_OUTER_WIDTH,
                "misaligned row ({status}): {line}"
            );
        }
    }
    fields.insert("status", "DEGRADED".to_owned());
    fields.insert("vendor_libs", "cublas=missing,cublasLt=missing".to_owned());
    let missing_card = render_readiness_card(&fields, true);
    assert!(missing_card.contains("\x1b[1;31m✖ DEGRADED\x1b[0m"));
    assert!(missing_card.contains("Missing CUDA lib"));
    assert!(!missing_card.contains("kernel-diagnose.py"));
    for line in missing_card.lines() {
        assert_eq!(
            visible_width(line),
            CARD_OUTER_WIDTH,
            "misaligned missing row: {line}"
        );
    }

    fields.insert("status", "SUBOPTIMAL".to_owned());
    fields.insert("vendor_libs", "cublas=ok,cublasLt=ok".to_owned());
    assert!(render_readiness_card(&fields, true).contains("\x1b[1;33m▲ SUBOPTIMAL\x1b[0m"));

    let mut metadata_done = BTreeMap::new();
    metadata_done.insert("phase", "package".to_owned());
    metadata_done.insert("elapsed_ms", "1".to_owned());
    assert!(render_event("infer::load", Level::INFO, &metadata_done, 1, 0, false).skip);

    let mut internal = BTreeMap::new();
    internal.insert("message", "planned pooled CUDA serving storage".to_owned());
    assert!(render_event("infer::executor", Level::INFO, &internal, 10, 0, false).skip);
}

struct CaptureLayer(Arc<Mutex<Vec<&'static str>>>);

impl<S: Subscriber> Layer<S> for CaptureLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        if let Ok(mut seen) = self.0.lock() {
            seen.push(event.metadata().target());
        }
    }
}

#[test]
fn hands_off_to_standard_runtime_logs_immediately_after_listening() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let startup_done = Arc::new(AtomicBool::new(false));
    let startup =
        TtyLogLayer::new(false, Arc::clone(&startup_done)).with_filter(EnvFilter::new("info"));
    let runtime = CaptureLayer(Arc::clone(&seen))
        .with_filter(PostStartupFilter::new(Arc::clone(&startup_done)));
    let subscriber = registry().with(startup).with(runtime);

    with_default(subscriber, || {
        emit_startup_phase(&startup_done);
        emit_post_startup_requests();
    });

    let captured = seen.lock().map(|guard| guard.clone()).unwrap_or_default();
    assert_eq!(captured, vec!["infer::http", "infer::request"]);
}

fn emit_startup_phase(startup_done: &AtomicBool) {
    tracing::info!(target: "infer::compile", "compiled graph plan");
    assert!(!startup_done.load(Ordering::Acquire));
    tracing::info!(target: "infer::serve", listen = "127.0.0.1:18999", "listening for requests");
    assert!(startup_done.load(Ordering::Acquire));
}

fn emit_post_startup_requests() {
    tracing::info!(target: "infer::http", method = "GET", "request");
    tracing::info!(target: "infer::request", request = 1, "request finished");
}

#[test]
fn tuning_and_readiness_warnings_render_concisely_and_deduplicate() {
    let mut tuning_fields = BTreeMap::new();
    tuning_fields.insert("message", "FP8 conservative baseline fallback".to_owned());
    tuning_fields.insert(
        "error",
        "libcublasLt.so missing from search path".to_owned(),
    );
    let rendered = render_event("infer::tuning", Level::WARN, &tuning_fields, 5, 0, false);
    assert!(!rendered.skip);
    assert!(rendered.text.contains("FP8 conservative baseline fallback"));
    assert!(rendered.text.contains("libcublasLt.so missing"));

    let mut fallback_fields = BTreeMap::new();
    fallback_fields.insert("message", "fallback kernel selected at startup".to_owned());
    fallback_fields.insert("graph", "target:prefill".to_owned());
    fallback_fields.insert("op", "linear".to_owned());
    fallback_fields.insert("format", "fp8".to_owned());
    fallback_fields.insert("variant", "linear:fp8_channel_no_lt".to_owned());
    fallback_fields.insert("count", "64".to_owned());
    fallback_fields.insert("reason", "cublaslt_unavailable".to_owned());
    let readiness = render_event(
        "infer::readiness",
        Level::WARN,
        &fallback_fields,
        5,
        0,
        false,
    );
    assert!(readiness.text.contains("Fallback"));
    assert!(readiness.text.contains("cublaslt_unavailable"));

    let key_a = super::super::tty_log::warning_dedup_key("infer::tuning", &tuning_fields);
    let key_b = super::super::tty_log::warning_dedup_key("infer::tuning", &tuning_fields);
    assert_eq!(key_a, key_b);
}
