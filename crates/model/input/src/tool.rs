//! Package-bound output dialects, independent of HTTP and device execution.
mod block;
mod function;
mod json;
mod messages;
mod parser;
mod types;
pub use parser::{OutputStreamParser, assemble, parse, parse_with};
#[cfg(test)]
use types::MAX_TOOL_ARGUMENT_BYTES;
pub use types::{
    MAX_TOOL_CALLS, ParsedOutput, ParsedToolCall, REASONING_CLOSE, REASONING_OPEN, StreamEvent,
    TOOL_CALL_CLOSE, TOOL_CALL_OPEN, ToolCall, ToolDialect,
};
#[cfg(test)]
mod tests;
