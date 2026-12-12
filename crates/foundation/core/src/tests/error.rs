use crate::{Error, ErrorCode, Fault, Result, ResultExt};
use std::mem::size_of;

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
fn context_reads_outermost_first_and_only_runs_on_failure() {
    let failed: Result<()> = Err(Error::invalid("inner"));
    let error = failed
        .context(|| "bind weight w")
        .context(|| "load model")
        .unwrap_err();
    assert_eq!(error.context(), ["load model", "bind weight w"]);
    assert_eq!(
        error.to_string(),
        "InvalidInput: load model: bind weight w: inner"
    );
    let ok: Result<u8> = Ok(1);
    assert_eq!(
        ok.context(|| -> String { unreachable!("success must not build a step") }),
        Ok(1)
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
        Fault::TensorMissing {
            tensor: "t".to_owned(),
        },
    ];
    for fault in faults {
        assert_eq!(serde_json::to_value(&fault)?["kind"], fault.kind());
    }
    Ok(())
}
