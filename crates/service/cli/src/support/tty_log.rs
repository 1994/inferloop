//! Interactive TTY presenter for startup phases, compiler plan, and readiness card.

use std::collections::BTreeMap;
use std::fmt::Debug;
use std::io::{Write, stderr};
use std::sync::Mutex;
use std::time::Instant;
use tracing::field::{Field, Visit};
use tracing::{Event, Level, Subscriber};
use tracing_subscriber::Layer;
use tracing_subscriber::layer::Context;

/// Character width of the ASCII progress bar shown during weight upload phases.
const PROGRESS_BAR_WIDTH: usize = 20;
/// Milliseconds per second for duration formatting.
const MILLIS_PER_SECOND: u64 = 1000;
/// Milliseconds per centisecond (`0.01s`) for two-decimal duration formatting.
const MILLIS_PER_CENTISECOND: u64 = 10;
/// Upper clamp for percent fields rendered on the progress bar.
const MAX_PERCENT: usize = 100;
/// Visible width of the bordered startup readiness card.
const BOX_INNER_WIDTH: usize = 68;
/// Margin subtracted when laying out multi-line key bindings inside the card.
const CARD_LABEL_WIDTH: usize = 17;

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
}

/// Interactive terminal `Layer` that turns structured startup events into progress bars,
/// checkmarks, and a bordered white-box readiness card.
pub(super) struct TtyLogLayer {
    color: bool,
    started: Instant,
    state: Mutex<TtyState>,
}

impl TtyLogLayer {
    /// Create a new interactive presenter writing to stderr.
    pub(super) fn new(color: bool) -> Self {
        Self {
            color,
            started: Instant::now(),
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

/// Render a fixed-width filled/empty bar for `percent` clamped to `0..=100`.
pub(super) fn render_progress_bar(percent: u64) -> String {
    let clamped = usize::try_from(percent)
        .unwrap_or(MAX_PERCENT)
        .min(MAX_PERCENT);
    let filled = (clamped * PROGRESS_BAR_WIDTH) / MAX_PERCENT;
    let empty = PROGRESS_BAR_WIDTH.saturating_sub(filled);
    format!("[{}{}]", "#".repeat(filled), "-".repeat(empty))
}

fn style(color: bool, code: &str, text: &str) -> String {
    if color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

fn get_field<'a>(fields: &'a BTreeMap<&'static str, String>, key: &str) -> &'a str {
    fields.get(key).map_or("", String::as_str)
}

/// Format `infer::compile` into a compact single-line checkmark summary.
pub(super) fn render_compile_line(fields: &BTreeMap<&'static str, String>, color: bool) -> String {
    let check = style(color, "32", "[ok]");
    let total = get_field(fields, "total_nodes");
    let steps = get_field(fields, "planned_steps");
    let fused = get_field(fields, "fused_regions");
    let absorbed = get_field(fields, "absorbed_nodes");
    let precision = get_field(fields, "precision");
    let glue = get_field(fields, "glue_share_pct");
    format!(
        "  {check} Graph compiled   {total} -> {steps} steps ({fused} fused, {absorbed} absorbed, {precision}, glue {glue}%)"
    )
}

/// Format the white-box `infer::readiness` report inside a bordered card.
pub(super) fn render_readiness_card(
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> String {
    let status = get_field(fields, "status");
    let badge = match status {
        "FAST_PATH_READY" => style(color, "1;32", "[FAST_PATH_READY]"),
        "SUBOPTIMAL" => style(color, "1;33", "[SUBOPTIMAL]"),
        _ => style(color, "1;31", "[DEGRADED]"),
    };
    let title = " Kernel Readiness ";
    let rule_len = BOX_INNER_WIDTH.saturating_sub(title.len() + 2);
    let top = format!("+--{title}{}--+", "-".repeat(rule_len));
    let bottom = format!("+{}+", "-".repeat(top.len().saturating_sub(2)));

    let backend = get_field(fields, "backend");
    let precision = get_field(fields, "precision");
    let attention = get_field(fields, "attention_profile");
    let prefill = get_field(fields, "prefill_width");
    let batch = get_field(fields, "batch_width");
    let fast = get_field(fields, "fast_groups");
    let fallback = get_field(fields, "fallback_groups");
    let vendors = get_field(fields, "vendor_libs");
    let bindings = get_field(fields, "key_bindings");
    let next_step = get_field(fields, "next_step");

    let mut lines = vec![
        top,
        format!("|  Status       {badge}"),
        format!("|  Execution    backend={backend}  precision={precision}  attn={attention}"),
        format!("|  Geometry     prefill={prefill}  decode_batch={batch}"),
        format!(
            "|  Kernels      fast_groups={fast}  fallback_groups={fallback}  vendors={vendors}"
        ),
    ];
    push_wrapped_bindings(&mut lines, bindings);
    lines.push(format!("|  Next Step    {next_step}"));
    lines.push(bottom);
    lines.join("\n")
}

fn push_wrapped_bindings(lines: &mut Vec<String>, bindings: &str) {
    let parts: Vec<&str> = bindings.split(", ").filter(|s| !s.is_empty()).collect();
    if parts.is_empty() {
        lines.push("|  Bindings     none".to_owned());
        return;
    }
    let width = BOX_INNER_WIDTH.saturating_sub(CARD_LABEL_WIDTH);
    let mut current = String::new();
    let mut first = true;
    for part in parts {
        let extra = if current.is_empty() { 0 } else { 2 };
        if !current.is_empty() && current.len() + extra + part.len() > width {
            let label = if first { "Bindings  " } else { "          " };
            lines.push(format!("|  {label}   {current}"));
            current.clear();
            first = false;
        }
        if !current.is_empty() {
            current.push_str(", ");
        }
        current.push_str(part);
    }
    if !current.is_empty() {
        let label = if first { "Bindings  " } else { "          " };
        lines.push(format!("|  {label}   {current}"));
    }
}

/// Render any `tracing` event into an interactive terminal line or skip verbose internal lines.
pub(super) fn render_event(
    target: &str,
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    elapsed_total_ms: u64,
    color: bool,
) -> RenderedLine {
    match target {
        "infer::load" => render_load_event(level, fields, color),
        "infer::tuning" => render_tuning_event(level, fields, color),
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
    color: bool,
) -> RenderedLine {
    if level <= Level::WARN {
        return render_generic_event("infer::load", level, fields, color);
    }
    let message = get_field(fields, "message");
    if let Some(pct_str) = fields.get("percent") {
        let pct = pct_str.parse::<u64>().unwrap_or(0);
        let bar = style(color, "36", &render_progress_bar(pct));
        let done = get_field(fields, "uploaded_mib");
        let total = get_field(fields, "total_mib");
        let rate = get_field(fields, "rate_mib_s");
        let arrow = style(color, "36", ">>");
        return RenderedLine::updating(format!(
            "  {arrow} {message}  {bar} {pct:>3}%  {done}/{total} MiB  {rate} MiB/s"
        ));
    }
    if let Some(ms_str) = fields.get("elapsed_ms") {
        let ms = ms_str.parse::<u64>().unwrap_or(0);
        let duration = format_duration_ms(ms);
        let check = style(color, "32", "[ok]");
        let extra = format_load_done_extra(fields);
        return RenderedLine::line(format!("  {check} {message} ({duration}{extra})"));
    }
    if fields.contains_key("phase") {
        let arrow = style(color, "36", ">>");
        return RenderedLine::updating(format!("  {arrow} {message}..."));
    }
    render_load_milestone(fields, message, color)
}

fn format_load_done_extra(fields: &BTreeMap<&'static str, String>) -> String {
    if let Some(rate) = fields.get("rate_mib_s") {
        let total = get_field(fields, "total_mib");
        return format!(", {total} MiB @ {rate} MiB/s");
    }
    if let Some(resident) = fields.get("resident") {
        let prefill = get_field(fields, "prefill_width");
        return format!(", resident={resident}, prefill_width={prefill}");
    }
    String::new()
}

fn render_load_milestone(
    fields: &BTreeMap<&'static str, String>,
    message: &str,
    color: bool,
) -> RenderedLine {
    let bullet = style(color, "34", "*");
    if let Some(gpu) = fields.get("gpu") {
        let arch = get_field(fields, "architecture");
        let driver = get_field(fields, "driver");
        let sms = get_field(fields, "sms");
        return RenderedLine::line(format!(
            "  {bullet} Device          {gpu} ({arch}, {sms} SMs, driver {driver})"
        ));
    }
    if let Some(provider) = fields.get("provider") {
        let layers = get_field(fields, "layers");
        let hidden = get_field(fields, "hidden");
        return RenderedLine::line(format!(
            "  {bullet} Model           {provider} (layers={layers}, hidden={hidden})"
        ));
    }
    if let Some(encoded) = fields.get("encoded") {
        let kv = get_field(fields, "kv");
        return RenderedLine::line(format!(
            "  {bullet} Payload         weights={encoded}  kv={kv}"
        ));
    }
    if let Some(prefill) = fields.get("prefill_width") {
        return RenderedLine::line(format!(
            "  {bullet} Prompt Graph    prefill_width={prefill} ({message})"
        ));
    }
    RenderedLine::skipped()
}

fn render_tuning_event(
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> RenderedLine {
    let message = get_field(fields, "message");
    if level <= Level::WARN {
        let warn = style(color, "33", "[!]");
        return RenderedLine::line(format!("  {warn} {message}"));
    }
    if let Some(ms_str) = fields.get("elapsed_ms") {
        let ms = ms_str.parse::<u64>().unwrap_or(0);
        let check = style(color, "32", "[ok]");
        let duration = format_duration_ms(ms);
        return RenderedLine::line(format!("  {check} {message} ({duration})"));
    }
    let arrow = style(color, "36", ">>");
    RenderedLine::line(format!("  {arrow} {message}"))
}

fn render_readiness_event(
    level: Level,
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> RenderedLine {
    if get_field(fields, "message") == "startup kernel readiness report" {
        return RenderedLine::line(render_readiness_card(fields, color));
    }
    render_generic_event("infer::readiness", level, fields, color)
}

fn render_serve_event(
    fields: &BTreeMap<&'static str, String>,
    elapsed_total_ms: u64,
    color: bool,
) -> RenderedLine {
    if let Some(listen) = fields.get("listen") {
        let check = style(color, "1;32", "[ok]");
        let url = style(color, "1;32", &format!("http://{listen}"));
        let duration = format_duration_ms(elapsed_total_ms);
        return RenderedLine::line(format!(
            "\n  {check} Server ready     {url}  (startup {duration})"
        ));
    }
    let bullet = style(color, "34", "*");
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
        let mut collector = FieldCollector::default();
        event.record(&mut collector);
        let metadata = event.metadata();
        let elapsed_ms = u64::try_from(self.started.elapsed().as_millis()).unwrap_or(u64::MAX);
        let rendered = render_event(
            metadata.target(),
            *metadata.level(),
            &collector.fields,
            elapsed_ms,
            self.color,
        );
        if rendered.skip {
            return;
        }
        let Ok(mut state) = self.state.lock() else {
            return;
        };
        let mut err = stderr().lock();
        if !state.header_printed {
            state.header_printed = true;
            let banner = style(self.color, "1", "inferloop serving startup");
            let _ = writeln!(err, "{banner}");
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
    }
}
