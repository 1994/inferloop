//! The text for every failure people can meet.
use crate::{Fact, Report, human_bytes};
use infer_core::{Error, ErrorCode, Fault};

/// Explain `error` for a person: classified faults get their own text, the rest text by code.
#[must_use]
pub fn explain(error: &Error) -> Report {
    let context = error.context().to_vec();
    match error.fault() {
        Some(fault) => explain_fault(fault, context),
        None => explain_code(error, context),
    }
}

fn explain_fault(fault: &Fault, context: Vec<String>) -> Report {
    match fault {
        Fault::HostStagingExceeded {
            tensor,
            bytes,
            limit,
        } => Report {
            headline: format!("weight {tensor} is too large to copy through host memory"),
            context,
            facts: vec![
                Fact {
                    label: "weight",
                    value: tensor.clone(),
                },
                Fact {
                    label: "size",
                    value: human_bytes(*bytes),
                },
                Fact {
                    label: "limit",
                    value: format!("{} per weight copied on the host", human_bytes(*limit)),
                },
            ],
            cause: "this weight's stored layout needs a host-side copy before upload (a gathered, \
                    GGUF or converted view), and the copy is larger than the per-weight limit",
            next: vec![
                "this is an inferloop limit for this checkpoint layout, not a device-memory \
                 shortage: changing --gpu-memory-utilization or freeing GPU memory will not help",
                "report it with the JSON line below so this layout can be streamed instead of copied",
            ],
        },
    }
}

fn explain_code(error: &Error, context: Vec<String>) -> Report {
    let (cause, next) = match error.code {
        ErrorCode::InvalidInput => (
            "a request, command-line option or model file holds a value inferloop rejects",
            "check the value named above against the command's --help or the model files",
        ),
        ErrorCode::Unsupported => (
            "the model, option or device feature is not implemented on the selected backend; \
             inferloop does not silently fall back",
            "choose a supported option, model format or backend",
        ),
        ErrorCode::Capacity => (
            "a memory, queue or size limit was reached",
            "reduce the load (--max-num-seqs, --max-model-len) or free device memory; the \
             message names the limit",
        ),
        ErrorCode::NotFound => (
            "a file, model, tensor or record named above does not exist",
            "check the path or name",
        ),
        ErrorCode::Conflict => (
            "the operation conflicts with the current state: it already exists, is already \
             running, or changed concurrently",
            "retry after the conflicting operation finishes",
        ),
        ErrorCode::Invariant => (
            "inferloop reached a state its own code rules out; this is a bug",
            "report it with the JSON line below and the command that produced it",
        ),
        ErrorCode::Backend => (
            "the GPU driver, runtime or a kernel failed",
            "check the driver and toolkit versions in the startup log and the device health \
             (nvidia-smi); report it with the JSON line below if it persists",
        ),
    };
    Report {
        headline: error.message.clone(),
        context,
        facts: Vec::new(),
        cause,
        next: vec![next],
    }
}
