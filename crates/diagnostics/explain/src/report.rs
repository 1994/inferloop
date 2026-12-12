//! The report a person reads when an operation fails.
use std::fmt;

/// One labelled fact, such as a tensor name or a size, already in human units.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fact {
    pub label: &'static str,
    pub value: String,
}

/// What failed, while doing what, the facts that decided it, why, and what to do next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// One sentence naming what failed.
    pub headline: String,
    /// Steps that were running, outermost first.
    pub context: Vec<String>,
    pub facts: Vec<Fact>,
    /// The likely cause, in terms of what the person controls.
    pub cause: &'static str,
    /// Actions to take, most useful first.
    pub next: Vec<&'static str>,
}

/// Widest label, so values line up in one column.
const LABEL_WIDTH: usize = 7;

impl fmt::Display for Report {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(formatter, "error: {}", self.headline)?;
        if !self.context.is_empty() {
            writeln!(
                formatter,
                "  {:<LABEL_WIDTH$} {}",
                "while:",
                self.context.join(" > ")
            )?;
        }
        for fact in &self.facts {
            let label = format!("{}:", fact.label);
            writeln!(formatter, "  {label:<LABEL_WIDTH$} {}", fact.value)?;
        }
        writeln!(formatter, "  {:<LABEL_WIDTH$} {}", "cause:", self.cause)?;
        for (index, step) in self.next.iter().enumerate() {
            let label = if index == 0 { "next:" } else { "" };
            writeln!(formatter, "  {label:<LABEL_WIDTH$} {step}")?;
        }
        Ok(())
    }
}
