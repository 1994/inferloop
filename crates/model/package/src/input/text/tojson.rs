//! Transformers' `tojson` template filter: Python's `json.dumps` with its `ensure_ascii`,
//! `indent`, `separators` and `sort_keys` arguments, and no HTML escaping. Chat templates are
//! written against it, so the rendered prompt must match it byte for byte.
use minijinja::value::{Kwargs, Value};
use minijinja::{Error, ErrorKind};
use serde_json::Value as Json;

/// `json.dumps` separators when `indent` is absent and when it is present.
const INLINE: (&str, &str) = (", ", ": ");
const INDENTED: (&str, &str) = (",", ": ");
/// The control character Python writes as `\b`.
const BACKSPACE: char = '\u{8}';
/// Hex digits per UTF-16 unit, bits per digit, and the mask of one digit.
const UNIT_DIGITS: u16 = 4;
const NIBBLE: u16 = 4;
const NIBBLE_MASK: u16 = 0xf;
/// Lowercase hex digits, as Python writes `\u` escapes.
const HEX: [char; 16] = [
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', 'a', 'b', 'c', 'd', 'e', 'f',
];

struct Style {
    item: String,
    key: String,
    /// The text of one indentation level, when the output is indented.
    indent: Option<String>,
    sort_keys: bool,
    ensure_ascii: bool,
}

/// Render `value` as `json.dumps` would.
///
/// # Errors
/// Rejects an unknown keyword, an argument of the wrong type, or a value with no JSON form.
#[expect(
    clippy::needless_pass_by_value,
    reason = "minijinja hands a filter its keyword arguments by value"
)]
pub(super) fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, Error> {
    let indent = kwargs
        .get::<Option<Value>>("indent")?
        .filter(|level| !level.is_none())
        .map(|level| indent_text(&level))
        .transpose()?;
    let defaults = if indent.is_some() { INDENTED } else { INLINE };
    let (item, key) = match kwargs.get::<Option<Vec<String>>>("separators")? {
        None => (defaults.0.to_owned(), defaults.1.to_owned()),
        Some(pair) => <[String; 2]>::try_from(pair).map(Into::into).map_err(|_| {
            Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a pair",
            )
        })?,
    };
    let style = Style {
        item,
        key,
        indent,
        sort_keys: kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false),
        ensure_ascii: kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false),
    };
    kwargs.assert_all_used()?;
    let json = serde_json::to_value(value)
        .map_err(|error| Error::new(ErrorKind::InvalidOperation, error.to_string()))?;
    let mut out = String::new();
    write_value(&mut out, &json, &style, 0);
    Ok(Value::from_safe_string(out))
}

/// One indentation level: a count of spaces, or the text itself.
fn indent_text(level: &Value) -> Result<String, Error> {
    if let Some(text) = level.as_str() {
        return Ok(text.to_owned());
    }
    usize::try_from(level.clone())
        .map(|spaces| " ".repeat(spaces))
        .map_err(|_| Error::new(ErrorKind::InvalidOperation, "tojson indent"))
}

fn write_value(out: &mut String, value: &Json, style: &Style, depth: usize) {
    match value {
        Json::Array(items) if !items.is_empty() => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                separate(out, style, depth + 1, index);
                write_value(out, item, style, depth + 1);
            }
            close(out, style, depth, ']');
        }
        Json::Object(fields) if !fields.is_empty() => {
            let mut entries: Vec<(&String, &Json)> = fields.iter().collect();
            if style.sort_keys {
                entries.sort_by(|a, b| a.0.cmp(b.0));
            }
            out.push('{');
            for (index, (name, field)) in entries.into_iter().enumerate() {
                separate(out, style, depth + 1, index);
                write_string(out, name, style.ensure_ascii);
                out.push_str(&style.key);
                write_value(out, field, style, depth + 1);
            }
            close(out, style, depth, '}');
        }
        Json::Array(_) => out.push_str("[]"),
        Json::Object(_) => out.push_str("{}"),
        Json::String(text) => write_string(out, text, style.ensure_ascii),
        Json::Null => out.push_str("null"),
        Json::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Json::Number(number) => out.push_str(&number.to_string()),
    }
}

/// The item separator before every element but the first, then the element's line break.
fn separate(out: &mut String, style: &Style, depth: usize, index: usize) {
    if index > 0 {
        out.push_str(&style.item);
    }
    newline(out, style, depth);
}

fn close(out: &mut String, style: &Style, depth: usize, bracket: char) {
    newline(out, style, depth);
    out.push(bracket);
}

fn newline(out: &mut String, style: &Style, depth: usize) {
    if let Some(level) = &style.indent {
        out.push('\n');
        for _ in 0..depth {
            out.push_str(level);
        }
    }
}

/// A JSON string with Python's escapes: the short forms, `\u00XX` for other controls, and
/// `\uXXXX` (surrogate pairs above the BMP) for every non-ASCII character under `ensure_ascii`.
fn write_string(out: &mut String, text: &str, ensure_ascii: bool) {
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            BACKSPACE => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if c < ' ' || (ensure_ascii && !c.is_ascii()) => {
                let mut units = [0u16; 2];
                for unit in c.encode_utf16(&mut units) {
                    out.push_str("\\u");
                    for digit in (0..UNIT_DIGITS).rev() {
                        out.push(HEX[usize::from((*unit >> (digit * NIBBLE)) & NIBBLE_MASK)]);
                    }
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests;
