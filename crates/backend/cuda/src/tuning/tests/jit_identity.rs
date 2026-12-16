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
