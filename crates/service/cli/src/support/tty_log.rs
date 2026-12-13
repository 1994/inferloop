//! Interactive TTY presenter for startup phases, compiler plan, and readiness card.

use super::tty_card::{CARD_OUTER_WIDTH, align_row, get_field, render_readiness_card, style};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;
use std::io::{Write, stderr};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tracing::field::{Field, Visit};
use tracing::subscriber::Interest;
use tracing::{Event, Level, Metadata, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::{Context, Filter};

/// Character width of the smooth progress bar shown during weight upload phases.
const PROGRESS_BAR_WIDTH: usize = 20;
/// Milliseconds per second for duration formatting.
const MILLIS_PER_SECOND: u64 = 1000;
/// Milliseconds per centisecond (`0.01s`) for two-decimal duration formatting.
const MILLIS_PER_CENTISECOND: u64 = 10;
/// Upper clamp for percent fields rendered on the progress bar.
const MAX_PERCENT: usize = 100;
/// Width used for right-aligned duration rows outside the readiness card.
const LINE_WIDTH: usize = CARD_OUTER_WIDTH;
/// Column width of step category labels (`Weights`, `Compiler`, `Listening`, ...).
const LABEL_WIDTH: usize = 12;
/// Width of the horizontal divider printed under the startup banner.
const BANNER_RULE_WIDTH: usize = 70;
/// Braille spinner frames cycled for in-place progress updates.
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];
/// Maximum error summary characters printed inline on a TTY warning line.
const MAX_ERROR_PREVIEW: usize = 64;

/// Rendered outcome for one `tracing` event on an interactive terminal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct RenderedLine {
    pub(super) text: String,
    pub(super) in_place: bool,
    pub(super) skip: bool,
}

impl RenderedLine {
    const fn skipped() -> Self {
        Self {
            text: String::new(),
            in_place: false,
            skip: true,
        }
    }

    const fn line(text: String) -> Self {
        Self {
            text,
            in_place: false,
            skip: false,
        }
    }

    const fn updating(text: String) -> Self {
        Self {
            text,
            in_place: true,
            skip: false,
        }
    }
}

#[derive(Default)]
struct TtyState {
    header_printed: bool,
    in_place_line: bool,
    seen_warnings: BTreeSet<String>,
}

/// Filter enabling the post-startup standard log layer once `● Listening` has been printed.
pub(super) struct PostStartupFilter {
    startup_done: Arc<AtomicBool>,
}

impl PostStartupFilter {
    /// Create a filter sharing the startup completion flag with [`TtyLogLayer`].
    pub(super) const fn new(startup_done: Arc<AtomicBool>) -> Self {
        Self { startup_done }
    }
}

impl<S: Subscriber> Filter<S> for PostStartupFilter {
    fn enabled(&self, meta: &Metadata<'_>, _cx: &Context<'_, S>) -> bool {
        self.startup_done.load(Ordering::Acquire) && *meta.level() <= Level::INFO
    }

    fn callsite_enabled(&self, meta: &'static Metadata<'static>) -> Interest {
        if *meta.level() <= Level::INFO {
            Interest::sometimes()
        } else {
            Interest::never()
        }
    }
}

/// Interactive terminal `Layer` that turns structured startup events into progress bars,
/// checkmarks, and a bordered white-box readiness card.
pub(super) struct TtyLogLayer {
    color: bool,
    started: Instant,
    startup_done: Arc<AtomicBool>,
    spinner_tick: AtomicUsize,
    state: Mutex<TtyState>,
}

impl TtyLogLayer {
    /// Create a new interactive presenter writing to stderr until startup completes.
    pub(super) fn new(color: bool, startup_done: Arc<AtomicBool>) -> Self {
        Self {
            color,
            started: Instant::now(),
            startup_done,
            spinner_tick: AtomicUsize::new(0),
            state: Mutex::new(TtyState::default()),
        }
    }
}

#[derive(Default)]
struct FieldCollector {
    fields: BTreeMap<&'static str, String>,
}

impl FieldCollector {
    fn clean(raw: &str) -> String {
        raw.trim_matches('"').to_owned()
    }
}

impl Visit for FieldCollector {
    fn record_debug(&mut self, field: &Field, value: &dyn Debug) {
        self.fields
            .insert(field.name(), Self::clean(&format!("{value:?}")));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.fields.insert(field.name(), value.to_owned());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.fields.insert(field.name(), value.to_string());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.fields.insert(field.name(), value.to_string());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.fields.insert(field.name(), value.to_string());
    }
}

/// Format elapsed milliseconds into `ms` below 1s and seconds above.
pub(super) fn format_duration_ms(ms: u64) -> String {
    if ms < MILLIS_PER_SECOND {
        format!("{ms}ms")
    } else {
        let secs = ms / MILLIS_PER_SECOND;
        let hundredths = (ms % MILLIS_PER_SECOND) / MILLIS_PER_CENTISECOND;
        format!("{secs}.{hundredths:02}s")
    }
}

/// Render a fixed-width smooth bar (`━` filled, `─` remaining) for `percent` clamped to `0..=100`.
pub(super) fn render_progress_bar(percent: u64) -> String {
    let clamped = usize::try_from(percent)
        .unwrap_or(MAX_PERCENT)
        .min(MAX_PERCENT);
    let filled = (clamped * PROGRESS_BAR_WIDTH) / MAX_PERCENT;
    let empty = PROGRESS_BAR_WIDTH.saturating_sub(filled);
    format!("{}{}", "━".repeat(filled), "─".repeat(empty))
}

fn check_row(label: &str, detail: &str, duration: &str, color: bool) -> String {
    let icon = style(color, "32", "✓");
    let left = format!("  {icon} {label:<LABEL_WIDTH$}{detail}");
    if duration.is_empty() {
        left
    } else {
        let right = style(color, "2", duration);
        align_row(&left, &right, LINE_WIDTH)
    }
}

/// Format `infer::compile` into a single aligned checkmark line.
pub(super) fn render_compile_line(fields: &BTreeMap<&'static str, String>, color: bool) -> String {
    let total = get_field(fields, "total_nodes");
    let steps = get_field(fields, "planned_steps");
    let fused = get_field(fields, "fused_regions");
    let absorbed = get_field(fields, "absorbed_nodes");
    let precision = get_field(fields, "precision");
    let glue = get_field(fields, "glue_share_pct");
    let detail = format!(
        "{total} → {steps} steps · {fused} fused · {absorbed} absorbed · {precision} · glue {glue}%"
    );
    check_row("Compiler", &detail, "", color)
}

/// Render any `tracing` event into an interactive terminal line or skip verbose internal noise.
pub(super) fn render_event(
    target: &str,
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    elapsed_total_ms: u64,
    spinner_tick: usize,
    color: bool,
) -> RenderedLine {
    match target {
        "infer::load" => render_load_event(level, fields, spinner_tick, color),
        "infer::tuning" => render_tuning_event(level, fields, spinner_tick, color),
        "infer::compile" => RenderedLine::line(render_compile_line(fields, color)),
        "infer::readiness" => render_readiness_event(level, fields, color),
        "infer::serve" => render_serve_event(fields, elapsed_total_ms, color),
        "infer::cuda_admission" | "infer::executor" | "infer::capture" => {
            if level <= Level::WARN {
                render_generic_event(target, level, fields, color)
            } else {
                RenderedLine::skipped()
            }
        }
        _ => render_generic_event(target, level, fields, color),
    }
}

fn render_load_event(
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    spinner_tick: usize,
    color: bool,
) -> RenderedLine {
    if level <= Level::WARN {
        return render_generic_event("infer::load", level, fields, color);
    }
    let message = get_field(fields, "message");
    if let Some(pct_str) = fields.get("percent") {
        let pct = pct_str.parse::<u64>().unwrap_or(0);
        let spinner = style(
            color,
            "36",
            SPINNER_FRAMES[spinner_tick % SPINNER_FRAMES.len()],
        );
        let bar = style(color, "36", &render_progress_bar(pct));
        let done = get_field(fields, "uploaded_mib");
        let total = get_field(fields, "total_mib");
        let rate = get_field(fields, "rate_mib_s");
        return RenderedLine::updating(format!(
            "  {spinner} {:<LABEL_WIDTH$}{bar} {pct:>3}%  {done}/{total} MiB  {rate} MiB/s",
            "Weights"
        ));
    }
    if let Some(ms_str) = fields.get("elapsed_ms") {
        return render_load_done(fields, message, ms_str.parse::<u64>().unwrap_or(0), color);
    }
    if let Some(phase) = fields.get("phase") {
        return render_load_phase_start(phase, spinner_tick, color);
    }
    render_load_milestone(fields, color)
}

fn render_load_phase_start(phase: &str, spinner_tick: usize, color: bool) -> RenderedLine {
    let Some((label, desc)) = (match phase {
        "weights" => Some(("Weights", "uploading backbone weights...")),
        "draft" => Some(("Draft", "binding MTP draft head...")),
        "vision" => Some(("Vision", "binding multimodal vision tower...")),
        "attention_tuning" => Some(("Attention", "preparing hardware attention choices...")),
        "pool_capture" => Some(("Graphs", "capturing CUDA serving graphs...")),
        _ => None,
    }) else {
        return RenderedLine::skipped();
    };
    let spinner = style(
        color,
        "36",
        SPINNER_FRAMES[spinner_tick % SPINNER_FRAMES.len()],
    );
    RenderedLine::updating(format!("  {spinner} {label:<LABEL_WIDTH$}{desc}"))
}

fn render_load_done(
    fields: &BTreeMap<&'static str, String>,
    message: &str,
    elapsed_ms: u64,
    color: bool,
) -> RenderedLine {
    let duration = format_duration_ms(elapsed_ms);
    let phase = get_field(fields, "phase");
    match phase {
        "package" | "prepare_graph" | "geometry" => RenderedLine::skipped(),
        "attention_tuning" if elapsed_ms == 0 => RenderedLine::skipped(),
        "attention_tuning" => RenderedLine::line(check_row(
            "Attention",
            "hardware attention tuned",
            &duration,
            color,
        )),
        "weights" => {
            let total = get_field(fields, "total_mib");
            let rate = get_field(fields, "rate_mib_s");
            RenderedLine::line(check_row(
                "Weights",
                &format!("{total} MiB loaded ({rate} MiB/s)"),
                &duration,
                color,
            ))
        }
        "draft" => RenderedLine::line(check_row("Draft", "MTP draft head bound", &duration, color)),
        "vision" => RenderedLine::line(check_row(
            "Vision",
            "multimodal vision tower bound",
            &duration,
            color,
        )),
        "pool_capture" => RenderedLine::line(check_row(
            "Graphs",
            "CUDA serving graphs captured",
            &duration,
            color,
        )),
        _ if fields.contains_key("resident") => {
            let resident = get_field(fields, "resident");
            let prefill = get_field(fields, "prefill_width");
            RenderedLine::line(check_row(
                "Loaded",
                &format!("{resident} VRAM resident · prefill {prefill}"),
                &duration,
                color,
            ))
        }
        _ if message.contains("lm_head") => RenderedLine::skipped(),
        _ => RenderedLine::line(check_row("Load", message, &duration, color)),
    }
}

fn render_load_milestone(fields: &BTreeMap<&'static str, String>, color: bool) -> RenderedLine {
    let bullet = style(color, "34", "•");
    if let Some(gpu) = fields.get("gpu") {
        let arch = get_field(fields, "architecture");
        let driver = get_field(fields, "driver");
        let sms = get_field(fields, "sms");
        return RenderedLine::line(format!(
            "  {bullet} {:<LABEL_WIDTH$}{gpu} · {arch} · {sms} SMs · driver {driver}",
            "Device"
        ));
    }
    if let Some(provider) = fields.get("provider") {
        let layers = get_field(fields, "layers");
        let hidden = get_field(fields, "hidden");
        return RenderedLine::line(format!(
            "  {bullet} {:<LABEL_WIDTH$}{provider} · {layers} layers · hidden {hidden}",
            "Model"
        ));
    }
    if let Some(encoded) = fields.get("encoded") {
        let kv = get_field(fields, "kv");
        return RenderedLine::line(format!(
            "  {bullet} {:<LABEL_WIDTH$}{encoded} weights · KV {kv}",
            "Payload"
        ));
    }
    RenderedLine::skipped()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut chars = text.chars();
    let head: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

pub(super) fn warning_dedup_key(target: &str, fields: &BTreeMap<&'static str, String>) -> String {
    let message = get_field(fields, "message");
    if target == "infer::readiness" {
        return format!(
            "{target}::{message}::{}::{}::{}::{}::{}",
            get_field(fields, "graph"),
            get_field(fields, "op"),
            get_field(fields, "variant"),
            get_field(fields, "library"),
            get_field(fields, "code"),
        );
    }
    format!("{target}::{message}")
}

fn render_tuning_event(
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    spinner_tick: usize,
    color: bool,
) -> RenderedLine {
    let message = get_field(fields, "message");
    if level <= Level::WARN {
        let icon = style(color, "33", "⚠");
        let detail = fields
            .get("error")
            .filter(|err| !err.is_empty())
            .map_or_else(String::new, |err| {
                format!(" ({})", truncate_chars(err, MAX_ERROR_PREVIEW))
            });
        return RenderedLine::line(format!(
            "  {icon} {:<LABEL_WIDTH$}{message}{detail}",
            "Tuning"
        ));
    }
    if message.contains("exited") || message.contains("releasing") {
        return RenderedLine::skipped();
    }
    if let Some(ms_str) = fields.get("elapsed_ms") {
        let ms = ms_str.parse::<u64>().unwrap_or(0);
        return RenderedLine::line(check_row(
            "Tuning",
            "CUDA kernel cache ready",
            &format_duration_ms(ms),
            color,
        ));
    }
    if message.contains("reusing") {
        return RenderedLine::line(check_row(
            "Tuning",
            "reusing validated CUDA kernel cache",
            "",
            color,
        ));
    }
    let spinner = style(
        color,
        "36",
        SPINNER_FRAMES[spinner_tick % SPINNER_FRAMES.len()],
    );
    RenderedLine::updating(format!("  {spinner} {:<LABEL_WIDTH$}{message}", "Tuning"))
}

fn render_readiness_event(
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> RenderedLine {
    let message = get_field(fields, "message");
    if message == "startup kernel readiness report" {
        return RenderedLine::line(format!("\n{}", render_readiness_card(fields, color)));
    }
    let icon = style(color, "33", "⚠");
    if message == "fallback kernel selected at startup" {
        let graph = get_field(fields, "graph");
        let op = get_field(fields, "op");
        let format = get_field(fields, "format");
        let variant = get_field(fields, "variant");
        let count = get_field(fields, "count");
        let reason = get_field(fields, "reason");
        return RenderedLine::line(format!(
            "  {icon} {:<LABEL_WIDTH$}{graph}/{op} ({format}) → {variant} [{count}x] ({reason})",
            "Fallback"
        ));
    }
    if message == "optional vendor GEMM library unavailable" {
        let library = get_field(fields, "library");
        let detail = get_field(fields, "detail");
        let suffix = if detail.is_empty() {
            String::new()
        } else {
            format!(" ({})", truncate_chars(detail, MAX_ERROR_PREVIEW))
        };
        return RenderedLine::line(format!(
            "  {icon} {:<LABEL_WIDTH$}{library} unavailable{suffix}",
            "Library"
        ));
    }
    if let Some(code) = fields.get("code") {
        return RenderedLine::line(format!(
            "  {icon} {:<LABEL_WIDTH$}{code}: {message}",
            "Compiler"
        ));
    }
    render_generic_event("infer::readiness", level, fields, color)
}

fn render_serve_event(
    fields: &BTreeMap<&'static str, String>,
    elapsed_total_ms: u64,
    color: bool,
) -> RenderedLine {
    if let Some(listen) = fields.get("listen") {
        let dot = style(color, "1;32", "●");
        let label = style(color, "1;32", &format!("{:<LABEL_WIDTH$}", "Listening"));
        let url = style(color, "1;32", &format!("http://{listen}"));
        let duration = style(
            color,
            "2",
            &format!("ready {}", format_duration_ms(elapsed_total_ms)),
        );
        let left = format!("  {dot} {label}{url}");
        return RenderedLine::line(format!("\n{}\n", align_row(&left, &duration, LINE_WIDTH)));
    }
    let bullet = style(color, "34", "•");
    RenderedLine::line(format!("  {bullet} {}", get_field(fields, "message")))
}

fn render_generic_event(
    target: &str,
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> RenderedLine {
    let badge = match level {
        Level::ERROR => style(color, "1;31", "ERR "),
        Level::WARN => style(color, "1;33", "WARN"),
        _ => style(color, "2", "INFO"),
    };
    let message = get_field(fields, "message");
    let extras: Vec<String> = fields
        .iter()
        .filter(|(k, _)| **k != "message")
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    if extras.is_empty() {
        RenderedLine::line(format!("  {badge} {target}: {message}"))
    } else {
        RenderedLine::line(format!(
            "  {badge} {target}: {message} ({})",
            extras.join(" ")
        ))
    }
}

impl<S: Subscriber> Layer<S> for TtyLogLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        if self.startup_done.load(Ordering::Acquire) {
            return;
        }
        let mut collector = FieldCollector::default();
        event.record(&mut collector);
        let metadata = event.metadata();
        let finished_startup =
            metadata.target() == "infer::serve" && collector.fields.contains_key("listen");
        let elapsed_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let tick = self.spinner_tick.fetch_add(1, Ordering::Relaxed);
        let rendered = render_event(
            metadata.target(),
            *metadata.level(),
            &collector.fields,
            elapsed_ms,
            tick,
            self.color,
        );
        if rendered.skip {
            if finished_startup {
                self.startup_done.store(true, Ordering::Release);
            }
            return;
        }
        let Ok(mut state) = self.state.lock() else {
            if finished_startup {
                self.startup_done.store(true, Ordering::Release);
            }
            return;
        };
        if *metadata.level() <= Level::WARN
            && get_field(&collector.fields, "message") != "startup kernel readiness report"
        {
            let key = warning_dedup_key(metadata.target(), &collector.fields);
            if !state.seen_warnings.insert(key) {
                if finished_startup {
                    self.startup_done.store(true, Ordering::Release);
                }
                return;
            }
        }
        let mut err = stderr().lock();
        if !state.header_printed {
            state.header_printed = true;
            let brand = style(self.color, "1;36", "◆ inferloop");
            let ver = style(self.color, "2", concat!("v", env!("CARGO_PKG_VERSION")));
            let rule = style(self.color, "2", &"─".repeat(BANNER_RULE_WIDTH));
            let _ = writeln!(err, "\n  {brand}  {ver}\n  {rule}");
        }
        if state.in_place_line {
            let _ = write!(err, "\r\x1b[2K");
            state.in_place_line = false;
        }
        if rendered.in_place {
            let _ = write!(err, "{}", rendered.text);
            state.in_place_line = true;
        } else {
            let _ = writeln!(err, "{}", rendered.text);
        }
        let _ = err.flush();
        drop(err);
        drop(state);
        if finished_startup {
            self.startup_done.store(true, Ordering::Release);
        }
    }
}
