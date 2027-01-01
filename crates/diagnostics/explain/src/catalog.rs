//! The text for every failure people can meet.
use crate::{Fact, Report, human_bytes};
use infer_core::{Error, ErrorCode, Fault};
use std::path::Path;

/// Explain `error` for a person: classified faults get their own text, the rest text by code.
#[must_use]
pub fn explain(error: &Error) -> Report {
    let context = error.context();
    match error.fault() {
        Some(fault) => explain_fault(fault, context),
        None => explain_code(error, context),
    }
}

fn explain_fault(fault: &Fault, context: Vec<String>) -> Report {
    let (headline, facts, cause, next) = match fault {
        Fault::HostStagingExceeded {
            tensor,
            bytes,
            limit,
        } => (
            format!("weight {tensor} is too large to copy through host memory"),
            vec![
                fact("weight", tensor.clone()),
                fact("size", human_bytes(*bytes)),
                fact(
                    "limit",
                    format!("{} per weight copied on the host", human_bytes(*limit)),
                ),
            ],
            "this weight's stored layout needs a host-side copy before upload (a gathered, GGUF \
             or converted view), and the copy is larger than the per-weight limit",
            vec![
                "this is an inferloop limit for this checkpoint layout, not a device-memory \
                 shortage: changing --gpu-memory-utilization or freeing GPU memory will not help",
                "report it with the JSON line below so this layout can be streamed instead of copied",
            ],
        ),
        Fault::DeviceMemoryShort {
            what,
            needed,
            available,
        } => (
            format!("{what} does not fit in device memory"),
            vec![
                fact("needs", human_bytes(*needed)),
                fact("budget", human_bytes(*available)),
            ],
            "weights and request state stay resident on the GPU; the budget is the device memory \
             times --gpu-memory-utilization, less what other processes already hold",
            DEVICE_MEMORY_STEPS.to_vec(),
        ),
        Fault::DeviceOutOfMemory { requested, driver } => out_of_memory(*requested, driver),
        Fault::DeviceUnavailable { device, reason } => (
            format!("CUDA device {device} is not available"),
            vec![fact("reason", reason.clone())],
            "the ordinal does not exist, CUDA_VISIBLE_DEVICES hides it, or the driver could not \
             open it",
            vec![
                "check `nvidia-smi` and the --device option against CUDA_VISIBLE_DEVICES",
                "if the driver reports an error, check that its version matches the CUDA Toolkit",
            ],
        ),
        Fault::ToolMissing { tool, found_at } => tool_missing(tool, found_at.as_deref()),
        Fault::LibraryMissing { library, reason } => library_missing(library, reason),
        Fault::TensorMissing { tensor } => (
            format!("the model files have no tensor {tensor}"),
            vec![fact("tensor", tensor.clone())],
            "the checkpoint is incomplete, or its files belong to a different architecture or \
             revision than config.json declares",
            vec![
                "check that every shard in model.safetensors.index.json is present and complete, \
                 and re-download the checkpoint if not",
            ],
        ),
    };
    Report {
        headline,
        context,
        facts,
        cause,
        next,
    }
}

/// Headline, facts, cause and next steps of one fault's report.
type Parts = (String, Vec<Fact>, &'static str, Vec<&'static str>);

/// A driver allocation failure; the request size when the caller knew it.
fn out_of_memory(requested: Option<u64>, driver: &str) -> Parts {
    (
        "the GPU ran out of memory during an allocation".to_owned(),
        requested
            .map(|bytes| fact("request", human_bytes(bytes)))
            .into_iter()
            .chain([fact("driver", driver.to_owned())])
            .collect(),
        "the driver refused an allocation: another process may hold memory, or the load \
         budget underestimated a workspace",
        [
            DEVICE_MEMORY_STEPS.as_slice(),
            &[
                "if the device was otherwise idle, report it with the JSON line below: the \
               budget missed this allocation",
            ],
        ]
        .concat(),
    )
}

/// A load-time tool missing from `PATH`, with a runnable fix when an install was found.
fn tool_missing(tool: &str, found_at: Option<&str>) -> Parts {
    (
        format!("the CUDA JIT compiler `{tool}` is not on PATH"),
        found_at
            .into_iter()
            .flat_map(|path| {
                let directory = Path::new(path)
                    .parent()
                    .map_or_else(String::new, |dir| dir.display().to_string());
                [
                    fact("found", path.to_owned()),
                    fact("fix", format!("export PATH=\"{directory}:$PATH\"")),
                ]
            })
            .collect(),
        concat!(
            "the cuTile backend compiles kernels at load time with `tileiras` from ",
            "CUDA Toolkit 13.2 or later",
        ),
        vec![concat!(
            "install CUDA Toolkit 13.2+ and add its `bin` directory to PATH, or run the ",
            "`fix:` line above when an install was found",
        )],
    )
}

/// A vendor library that the model cannot run without.
fn library_missing(library: &str, reason: &str) -> Parts {
    (
        format!("{library} was not found, and this model needs it"),
        vec![fact("reason", reason.to_owned())],
        "image, video and audio encoders, embedding models and speech output multiply their \
         matrices with a CUDA runtime library that neither the release package nor the GPU \
         driver contains",
        vec![
            concat!(
                "install it in the Python environment that is active when infer starts: ",
                "`pip install nvidia-cublas`, or `pip install nvidia-cublas-cu12` if the driver ",
                "supports only CUDA 12; a CUDA Toolkit also has it",
            ),
            concat!(
                "to use a chat model for text only, add ",
                r#"--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'"#,
            ),
        ],
    )
}

/// Steps for any failure that more device memory would fix.
const DEVICE_MEMORY_STEPS: [&str; 3] = [
    "free GPU memory held by other processes (see `nvidia-smi`)",
    "raise --gpu-memory-utilization, or lower --max-model-len or --max-num-seqs",
    "use a smaller or more quantized checkpoint",
];

const fn fact(label: &'static str, value: String) -> Fact {
    Fact { label, value }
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
