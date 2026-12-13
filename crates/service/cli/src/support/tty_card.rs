//! Bordered Unicode startup readiness card renderer with ANSI-aware column alignment.

use std::collections::BTreeMap;

/// Total outer width of the startup readiness card in terminal columns.
pub(super) const CARD_OUTER_WIDTH: usize = 72;
/// Left (`"│  "`) and right (`"│"`) border chrome columns.
const CARD_CHROME_WIDTH: usize = 4;
/// Space reserved for closing margin (`CARD_CHROME_WIDTH + 1`) when wrapping card rows.
const CARD_ROW_MARGIN: usize = 5;
/// Width of the left field label column inside the card.
const CARD_KEY_WIDTH: usize = 12;
/// Top and bottom outer corner characters (`"╰"` + `"╯"`).
const BOX_CORNERS: usize = 2;

/// Wrap `text` around ANSI style escapes when `color` is enabled.
pub(super) fn style(color: bool, code: &str, text: &str) -> String {
    if color {
        format!("\x1b[{code}m{text}\x1b[0m")
    } else {
        text.to_owned()
    }
}

/// Terminal column width of `text` ignoring ANSI CSI (`\x1b[...m`) color sequences.
pub(super) fn visible_width(text: &str) -> usize {
    let mut width = 0usize;
    let mut in_escape = false;
    for ch in text.chars() {
        if in_escape {
            if ch == 'm' {
                in_escape = false;
            }
            continue;
        }
        if ch == '\x1b' {
            in_escape = true;
            continue;
        }
        width += 1;
    }
    width
}

/// Join `left` and `right` padded so their combined visible width equals `width`.
pub(super) fn align_row(left: &str, right: &str, width: usize) -> String {
    let used = visible_width(left) + visible_width(right);
    let gap = width.saturating_sub(used).max(1);
    format!("{left}{}{right}", " ".repeat(gap))
}

fn box_row(content: &str) -> String {
    let inner = CARD_OUTER_WIDTH.saturating_sub(CARD_CHROME_WIDTH);
    let pad = inner.saturating_sub(visible_width(content));
    format!("│  {content}{}│", " ".repeat(pad))
}

pub(super) fn get_field<'a>(fields: &'a BTreeMap<&'static str, String>, key: &str) -> &'a str {
    fields.get(key).map_or("", String::as_str)
}

/// Render the white-box `infer::readiness` report inside a right-aligned Unicode box.
pub(super) fn render_readiness_card(
    fields: &BTreeMap<&'static str, String>,
    color: bool,
) -> String {
    let inner_wrap = CARD_OUTER_WIDTH.saturating_sub(CARD_ROW_MARGIN);
    let top_head = "╭─ Kernel Readiness ";
    let top_fill = CARD_OUTER_WIDTH.saturating_sub(top_head.chars().count() + 1);
    let top = style(color, "2", &format!("{top_head}{}╮", "─".repeat(top_fill)));
    let bottom = style(
        color,
        "2",
        &format!(
            "╰{}╯",
            "─".repeat(CARD_OUTER_WIDTH.saturating_sub(BOX_CORNERS))
        ),
    );

    let mut lines = vec![top];
    push_status_row(&mut lines, fields, inner_wrap, color);
    push_runtime_row(&mut lines, fields);
    push_vendor_row(&mut lines, fields, color);
    push_grouped_bindings(&mut lines, get_field(fields, "key_bindings"), inner_wrap);
    push_tip_rows(&mut lines, fields, color);
    lines.push(bottom);
    lines.join("\n")
}

fn push_status_row(
    lines: &mut Vec<String>,
    fields: &BTreeMap<&'static str, String>,
    inner_wrap: usize,
    color: bool,
) {
    let status = get_field(fields, "status");
    let badge = match status {
        "FAST_PATH_READY" => style(color, "1;32", "● FAST PATH READY"),
        "SUBOPTIMAL" => style(color, "1;33", "▲ SUBOPTIMAL"),
        _ => style(color, "1;31", "✖ DEGRADED"),
    };
    let fast = get_field(fields, "fast_groups");
    let fallback = get_field(fields, "fallback_groups");
    let counts = style(color, "2", &format!("{fast} fast · {fallback} fallbacks"));
    let left = format!("{:<CARD_KEY_WIDTH$}{badge}", "Status");
    lines.push(box_row(&align_row(&left, &counts, inner_wrap)));
}

fn push_runtime_row(lines: &mut Vec<String>, fields: &BTreeMap<&'static str, String>) {
    let backend = get_field(fields, "backend");
    let precision = get_field(fields, "precision");
    let attention = get_field(fields, "attention_profile");
    let prefill = get_field(fields, "prefill_width");
    let batch = get_field(fields, "batch_width");
    let summary =
        format!("{backend} · {precision} · attn={attention} · prefill={prefill} · batch={batch}");
    lines.push(box_row(&format!("{:<CARD_KEY_WIDTH$}{summary}", "Runtime")));
}

fn push_vendor_row(lines: &mut Vec<String>, fields: &BTreeMap<&'static str, String>, color: bool) {
    let vendors = get_field(fields, "vendor_libs");
    if vendors.is_empty() || vendors == "none" {
        return;
    }
    let formatted: Vec<String> = vendors
        .split(',')
        .filter(|item| !item.is_empty())
        .map(|item| {
            let (name, state) = item.split_once('=').unwrap_or((item, ""));
            if state == "ok" {
                let mark = style(color, "32", "✓");
                format!("{name} {mark}")
            } else {
                let mark = style(color, "31", "✖");
                format!("{name} {mark}")
            }
        })
        .collect();
    lines.push(box_row(&format!(
        "{:<CARD_KEY_WIDTH$}{}",
        "Libraries",
        formatted.join("   ")
    )));
}

fn push_grouped_bindings(lines: &mut Vec<String>, raw: &str, inner_wrap: usize) {
    let groups = group_bindings(raw);
    if groups.is_empty() {
        lines.push(box_row(&format!("{:<CARD_KEY_WIDTH$}none", "Bindings")));
        return;
    }
    let val_width = inner_wrap.saturating_sub(CARD_KEY_WIDTH);
    for (label, items) in groups {
        push_wrapped_group(lines, label, &items, val_width);
    }
}

fn group_bindings(raw: &str) -> Vec<(&'static str, Vec<String>)> {
    let mut order: Vec<(&'static str, Vec<String>)> = Vec::new();
    for entry in raw.split(", ").filter(|item| !item.is_empty()) {
        let Some((lhs, rhs)) = entry.split_once('=') else {
            continue;
        };
        let (graph, _) = lhs.split_once('/').unwrap_or((lhs, ""));
        let label = friendly_graph_label(graph);
        let compact = rhs.split_once(':').map_or(rhs, |(_, tail)| tail).to_owned();
        if let Some((_, list)) = order.iter_mut().find(|(existing, _)| *existing == label) {
            if !list.contains(&compact) {
                list.push(compact);
            }
        } else {
            order.push((label, vec![compact]));
        }
    }
    order
}

fn friendly_graph_label(graph: &str) -> &'static str {
    if graph.contains("draft") {
        "Draft"
    } else if graph.contains("prefill") {
        "Prefill"
    } else if graph.contains("decode") {
        "Decode"
    } else if graph.contains("metal") {
        "Kernels"
    } else {
        "Bindings"
    }
}

fn push_wrapped_group(lines: &mut Vec<String>, label: &str, items: &[String], val_width: usize) {
    let mut current = String::new();
    let mut first = true;
    for item in items {
        let sep = if current.is_empty() { "" } else { " · " };
        if !current.is_empty()
            && visible_width(&current) + sep.len() + visible_width(item) > val_width
        {
            let prefix = if first { label } else { "" };
            lines.push(box_row(&format!("{prefix:<CARD_KEY_WIDTH$}{current}")));
            current.clear();
            first = false;
        }
        if !current.is_empty() {
            current.push_str(" · ");
        }
        current.push_str(item);
    }
    if !current.is_empty() {
        let prefix = if first { label } else { "" };
        lines.push(box_row(&format!("{prefix:<CARD_KEY_WIDTH$}{current}")));
    }
}

fn push_tip_rows(lines: &mut Vec<String>, fields: &BTreeMap<&'static str, String>, color: bool) {
    let status = get_field(fields, "status");
    let vendors = get_field(fields, "vendor_libs");
    let (head, tail) = if vendors.contains("=missing") {
        (
            "Missing CUDA lib (cublas/cublasLt); run infer diagnose",
            "to inspect toolkit search paths and remediation.",
        )
    } else {
        match status {
            "FAST_PATH_READY" => (
                "Static fast paths active; run `infer diagnose <model>`",
                "for runtime per-kernel latency and roofline breakdown.",
            ),
            "SUBOPTIMAL" => (
                "Compiler warnings or glue overhead detected; run",
                "`infer diagnose <model>` to inspect step details.",
            ),
            _ => (
                "Fallback kernel selected; run `infer diagnose <model>`",
                "for exact fallback reasons and remediation hints.",
            ),
        }
    };
    let styled_head = style(color, "2", head);
    let styled_tail = style(color, "2", tail);
    lines.push(box_row(&format!("{:<CARD_KEY_WIDTH$}{styled_head}", "Tip")));
    lines.push(box_row(&format!("{:<CARD_KEY_WIDTH$}{styled_tail}", "")));
}
