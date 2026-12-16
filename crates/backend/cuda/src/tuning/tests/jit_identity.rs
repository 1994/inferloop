use super::super::jit_identity::JitIdentity;
use crate::kernel_source::jit::CheckOverrides;
use std::ffi::OsString;

fn identity(overrides: CheckOverrides) -> JitIdentity {
    JitIdentity {
        architecture: "sm_120".to_owned(),
        compiler: "aot",
        bytecode_override: None,
        options: "Options".to_owned(),
        overrides,
    }
}

#[test]
fn colon_key_keeps_the_cached_byte_layout() {
    assert_eq!(
        identity(CheckOverrides::default()).colon_key(),
        "sm_120:aot:None:Options:None:None"
    );
    let forced = CheckOverrides {
        disable_hoisting: None,
        force_device_checks: Some(OsString::from("1")),
    };
    assert_eq!(
        identity(forced).colon_key(),
        "sm_120:aot:None:Options:None:Some(\"1\")"
    );
}

#[test]
fn colon_key_prints_every_override_in_place() {
    let mut jit = identity(CheckOverrides {
        disable_hoisting: Some(OsString::from("0")),
        force_device_checks: None,
    });
    jit.bytecode_override = Some(OsString::from("/k.tilebc"));
    assert_eq!(
        jit.colon_key(),
        "sm_120:aot:Some(\"/k.tilebc\"):Options:Some(\"0\"):None"
    );
}

#[test]
fn borrowed_fields_serialize_as_the_owned_tuple_did() -> serde_json::Result<()> {
    let mut jit = identity(CheckOverrides {
        disable_hoisting: None,
        force_device_checks: Some(OsString::from("1")),
    });
    jit.bytecode_override = Some(OsString::from("/k.tilebc"));
    let (architecture, compiler, bytecode, options, hoisting, checks) = jit.fields();
    let borrowed =
        serde_json::to_string(&(architecture, compiler, bytecode, options, hoisting, checks))?;
    let owned: (
        String,
        &str,
        Option<OsString>,
        String,
        Option<OsString>,
        Option<OsString>,
    ) = (
        "sm_120".to_owned(),
        "aot",
        Some(OsString::from("/k.tilebc")),
        "Options".to_owned(),
        None,
        Some(OsString::from("1")),
    );
    assert_eq!(borrowed, serde_json::to_string(&owned)?);
    Ok(())
}
