use crate::explain;
use infer_core::{Error, ErrorCode, Fault};

/// The H200 failure: a 2.4 GiB vocabulary table against the 2 GiB host copy limit.
#[test]
fn the_staging_report_names_the_weight_the_numbers_and_rules_out_device_memory() {
    let error = Error::from_fault(Fault::HostStagingExceeded {
        tensor: "model.language_model.embed_tokens.weight".to_owned(),
        bytes: 248_320 * 5120 * 2,
        limit: 2 << 30,
    })
    .with_context("bind 851 backbone weights")
    .with_context("load /models/Qwen3.8-27B-FP8");
    assert_eq!(
        explain(&error).to_string(),
        "\
error: weight model.language_model.embed_tokens.weight is too large to copy through host memory
  while:  load /models/Qwen3.8-27B-FP8 > bind 851 backbone weights
  weight: model.language_model.embed_tokens.weight
  size:   2.4 GiB
  limit:  2.0 GiB per weight copied on the host
  cause:  this weight's stored layout needs a host-side copy before upload (a gathered, GGUF or converted view), and the copy is larger than the per-weight limit
  next:   this is an inferloop limit for this checkpoint layout, not a device-memory shortage: changing --gpu-memory-utilization or freeing GPU memory will not help
          report it with the JSON line below so this layout can be streamed instead of copied
"
    );
}

#[test]
fn an_unclassified_error_keeps_its_message_and_gets_text_for_its_code() {
    let error = Error::invariant("slot table out of sync").with_context("admit request");
    let report = explain(&error);
    assert_eq!(report.headline, "slot table out of sync");
    assert_eq!(report.context, ["admit request"]);
    assert!(report.cause.contains("bug"), "{}", report.cause);
    for code in ErrorCode::ALL {
        let report = explain(&Error::new(*code, "m"));
        assert!(
            !report.cause.is_empty() && !report.next.is_empty(),
            "{code:?}"
        );
    }
}

/// One of each fault, with the object its report must name.
fn every_fault() -> Vec<(Fault, &'static str)> {
    vec![
        (
            Fault::HostStagingExceeded {
                tensor: "w".to_owned(),
                bytes: 3,
                limit: 2,
            },
            "w",
        ),
        (
            Fault::DeviceMemoryShort {
                what: "the expert bank".to_owned(),
                needed: 3 << 30,
                available: 1 << 30,
            },
            "the expert bank",
        ),
        (
            Fault::DeviceOutOfMemory {
                requested: Some(1 << 20),
                driver: "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
            },
            "out of memory",
        ),
        (
            Fault::DeviceUnavailable {
                device: 3,
                reason: "invalid device ordinal".to_owned(),
            },
            "device 3",
        ),
        (
            Fault::ToolMissing {
                tool: "tileiras".to_owned(),
                found_at: Some("/usr/local/cuda-13.4/bin/tileiras".to_owned()),
            },
            "tileiras",
        ),
        (
            Fault::LibraryMissing {
                library: "cuBLAS".to_owned(),
                reason: "libcublas.so: dlopen failed".to_owned(),
            },
            "cuBLAS",
        ),
        (
            Fault::TensorMissing {
                tensor: "lm_head.weight".to_owned(),
            },
            "lm_head.weight",
        ),
    ]
}

#[test]
fn every_fault_names_its_object_and_says_what_to_do() {
    for (fault, object) in every_fault() {
        let report = explain(&Error::from_fault(fault.clone()));
        assert!(
            report.headline.contains(object),
            "{fault:?}: {}",
            report.headline
        );
        assert!(
            !report.cause.is_empty() && !report.next.is_empty(),
            "{fault:?}"
        );
    }
}

#[test]
fn memory_reports_show_both_sizes_and_a_found_tool_gets_a_runnable_fix() {
    let [_, short, _, _, tool, _, _] = every_fault().try_into().unwrap();
    let text = explain(&Error::from_fault(short.0)).to_string();
    assert!(
        text.contains("needs:  3.0 GiB") && text.contains("budget: 1.0 GiB"),
        "{text}"
    );
    let text = explain(&Error::from_fault(tool.0)).to_string();
    assert!(
        text.contains(r#"fix:    export PATH="/usr/local/cuda-13.4/bin:$PATH""#),
        "{text}"
    );
}
