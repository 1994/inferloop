//! Service-layer extension contracts: protocol adapters, Responses state, record storage, and tools.
//!
//! Kept outside `foundation/spi` so backends, compilers, schedulers, and the core runtime never
//! depend on HTTP serving, record persistence, or `OpenAI` Responses API contracts.
mod protocol;
mod records;
mod responses;
mod tools;

pub use protocol::ProtocolAdapter;
pub use records::{
    LogRecord, Namespace, Precondition, PutOutcome, RECORDS_SPI_VERSION, Record,
    RecordCapabilities, RecordFuture, RecordKey, RecordState, RecordStore, RecordWrite, Retention,
    STATE_PREDICATE_ATTEMPTS, StateSet, UnixMillis, Version, put_by_version,
};
pub use responses::{
    IncompleteReason, RESPONSES_PAYLOAD_VERSION, RESPONSES_SPI_VERSION, ResponseError,
    ResponseEvent, ResponseFuture, ResponseId, ResponseStatus, ResponseStore,
    ResponseStoreCapabilities, ResponseUsage, ResponsesExtensions, StoredResponse, WriteCondition,
};
pub use tools::{
    TOOLS_SPI_VERSION, ToolEffect, ToolExecutor, ToolFuture, ToolInvocation, ToolName, ToolOutput,
    ToolSpec,
};

#[cfg(test)]
mod tests;
