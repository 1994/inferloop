use super::*;
use std::fs;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = env::temp_dir().join(format!("{prefix}-{}-{nanos}", process::id()));
        fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[test]
fn target_drives_backend_not_host() {
    let arm = Plan::new("aarch64-unknown-linux-gnu.2.34", "auto").expect("resolve arm64 cuda");
    assert_eq!(arm.arch, "aarch64");
    assert_eq!(arm.backend, "cuda");
    assert_eq!(arm.zig_target, "aarch64-unknown-linux-gnu.2.34");
    assert_eq!(arm.features(), ["cuda"]);

    let x86 = Plan::new("x86_64-unknown-linux-gnu", "auto").expect("resolve x86_64 cuda");
    assert_eq!(x86.zig_target, "x86_64-unknown-linux-gnu.2.28");
    assert_eq!(
        x86.json(),
        r#"{"schema":2,"target":"x86_64-unknown-linux-gnu","zig_target":"x86_64-unknown-linux-gnu.2.28","platform":"linux-cuda","backend":"cuda","arch":"x86_64","features":["cuda"]}"#
    );

    let mac = Plan::new("aarch64-apple-darwin", "macos-metal").expect("resolve macos metal");
    assert_eq!(mac.backend, "metal");
    let no_features: [&str; 0] = [];
    assert_eq!(mac.features(), no_features);
    assert_eq!(mac.zig_target, "aarch64-apple-darwin");
}

#[test]
fn windows_is_a_cuda_target_built_only_on_its_own_host() {
    let plan = Plan::new("x86_64-pc-windows-msvc", "auto").expect("resolve windows cuda");
    assert_eq!(
        plan.json(),
        r#"{"schema":2,"target":"x86_64-pc-windows-msvc","zig_target":"x86_64-pc-windows-msvc","platform":"windows-cuda","backend":"cuda","arch":"x86_64","features":["cuda"]}"#
    );
    assert!(plan.preflight("x86_64-pc-windows-msvc").is_ok());
    assert!(plan.preflight("x86_64-unknown-linux-gnu").is_err());
}

#[test]
fn invalid_platforms_and_abi_fail_closed() {
    for (target, platform) in [
        ("x86_64-unknown-linux-gnu", "macos-metal"),
        ("aarch64-apple-darwin.2.28", "auto"),
        ("x86_64-unknown-linux-gnu.99.99", "auto"),
        ("x86_64-pc-windows-msvc", "linux-cuda"),
        ("x86_64-pc-windows-msvc.2.28", "auto"),
        ("aarch64-pc-windows-msvc", "auto"),
        ("x86_64-pc-windows-gnu", "auto"),
        ("aarch64-unknown-linux-musl", "auto"),
    ] {
        assert!(
            Plan::new(target, platform).is_err(),
            "expected failure for {target} / {platform}"
        );
    }
}

#[test]
fn validate_macos_sdk_checks_required_frameworks() {
    let temp = TempDir::new("infer-build-sdk");
    let err = Plan::validate_macos_sdk(&temp.path).expect_err("missing frameworks");
    assert!(err.contains("SDKROOT has no Metal.framework"), "{err}");

    let frameworks = temp.path.join("System/Library/Frameworks");
    fs::create_dir_all(frameworks.join("Metal.framework")).expect("create Metal.framework");
    let err = Plan::validate_macos_sdk(&temp.path).expect_err("missing Foundation");
    assert!(err.contains("SDKROOT has no Foundation.framework"), "{err}");

    fs::create_dir_all(frameworks.join("Foundation.framework"))
        .expect("create Foundation.framework");
    assert!(Plan::validate_macos_sdk(&temp.path).is_ok());
}
