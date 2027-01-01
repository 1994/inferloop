use crate::{Error, ErrorCode, Fault};
use std::mem::size_of;
use tracing::subscriber::with_default;
use tracing_subscriber::layer::SubscriberExt;

fn staging() -> Fault {
    Fault::HostStagingExceeded {
        tensor: "embed_tokens.weight".to_owned(),
        bytes: 3,
        limit: 2,
    }
}

#[test]
fn detail_costs_one_pointer() {
    assert_eq!(
        size_of::<Error>(),
        size_of::<ErrorCode>().next_multiple_of(size_of::<usize>())
            + size_of::<String>()
            + size_of::<usize>()
    );
}

#[test]
fn a_plain_error_keeps_its_wire_shape() -> serde_json::Result<()> {
    let error = Error::invalid("bad");
    assert_eq!(
        serde_json::to_string(&error)?,
        r#"{"code":"InvalidInput","message":"bad"}"#
    );
    let old: Error = serde_json::from_str(r#"{"code":"Capacity","message":"full"}"#)?;
    assert_eq!(old, Error::new(ErrorCode::Capacity, "full"));
    assert!(old.fault().is_none() && old.context().is_empty());
    Ok(())
}

#[test]
fn a_fault_decides_code_and_message_and_round_trips() -> serde_json::Result<()> {
    let error = Error::from_fault(staging()).with_context("bind weights");
    assert_eq!(error.code, ErrorCode::Capacity);
    assert!(
        error.message.contains("embed_tokens.weight"),
        "{}",
        error.message
    );
    let decoded: Error = serde_json::from_str(&serde_json::to_string(&error)?)?;
    assert_eq!(decoded, error);
    assert_eq!(decoded.fault(), Some(&staging()));
    Ok(())
}

#[test]
fn boundary_steps_read_outermost_first() {
    let error = Error::invalid("inner")
        .with_context("bind weight w")
        .with_context("load model");
    assert_eq!(error.context(), ["load model", "bind weight w"]);
    assert_eq!(
        error.to_string(),
        "InvalidInput: load model: bind weight w: inner"
    );
}

#[test]
fn a_fault_kind_is_its_serialized_tag() -> serde_json::Result<()> {
    let faults = [
        staging(),
        Fault::DeviceMemoryShort {
            what: "w".to_owned(),
            needed: 2,
            available: 1,
        },
        Fault::DeviceOutOfMemory {
            requested: None,
            driver: "d".to_owned(),
        },
        Fault::DeviceUnavailable {
            device: 0,
            reason: "r".to_owned(),
        },
        Fault::ToolMissing {
            tool: "t".to_owned(),
            found_at: None,
        },
        Fault::LibraryMissing {
            library: "l".to_owned(),
            reason: "r".to_owned(),
        },
        Fault::TensorMissing {
            tensor: "t".to_owned(),
        },
    ];
    for fault in faults {
        assert_eq!(serde_json::to_value(&fault)?["kind"], fault.kind());
    }
    Ok(())
}

/// Run `work` under a subscriber that records steps, as the CLI installs it.
fn with_steps<T>(work: impl FnOnce() -> T) -> T {
    let subscriber = tracing_subscriber::registry().with(crate::step_layer());
    with_default(subscriber, work)
}

#[test]
fn an_error_names_the_steps_running_when_it_was_created() -> serde_json::Result<()> {
    let error = with_steps(|| {
        let _load = crate::enter_step("load /models/q");
        let _bind = crate::enter_step(format_args!("bind weight {}", "lm_head.weight"));
        Error::invalid("bad shape")
    })
    .with_context("serve");
    // The steps outlive their spans: the report reads them after the stack has unwound.
    assert_eq!(
        error.context(),
        ["serve", "load /models/q", "bind weight lm_head.weight"]
    );
    let wire = serde_json::to_value(&error)?;
    assert_eq!(
        wire["detail"]["context"],
        serde_json::json!(["serve", "load /models/q", "bind weight lm_head.weight"])
    );
    let decoded: Error = serde_json::from_value(wire)?;
    assert_eq!(decoded, error);
    Ok(())
}

#[test]
fn an_error_outside_any_step_carries_no_detail() -> serde_json::Result<()> {
    let error = with_steps(|| Error::invalid("bad"));
    assert_eq!(error.context(), Vec::<String>::new());
    assert_eq!(
        serde_json::to_string(&error)?,
        r#"{"code":"InvalidInput","message":"bad"}"#
    );
    Ok(())
}
