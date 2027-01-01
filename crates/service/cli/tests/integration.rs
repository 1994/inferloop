use serde_json::{Map, Value};
use std::env::temp_dir;
use std::error::Error;
use std::fs::{copy, create_dir_all, read, read_dir, remove_dir_all, write};
use std::path::{Path, PathBuf};
use std::process::{Command, id};

#[test]
fn cuda_remains_primary_and_explicit_unavailable_backend_does_not_fallback() {
    let binary = env!("CARGO_BIN_EXE_infer");
    let doctor = Command::new(binary).arg("doctor").output().unwrap();
    assert!(doctor.status.success());
    let report: Value = serde_json::from_slice(&doctor.stdout).unwrap();
    assert_eq!(report["backends"]["primary_target"], "cuda");
    assert_eq!(
        report["backends"]["auto_priority"],
        serde_json::json!(["cuda", "metal"])
    );
    assert_eq!(
        report["backends"]["supported"],
        serde_json::json!(["cuda", "metal"])
    );
    assert!(report["backends"].get("host").is_none());
    // Check the built binary against target/feature facts, independently of its cfg aliases.
    assert_eq!(
        report["backends"]["cuda"]["implemented"],
        cfg!(all(
            any(target_os = "linux", target_os = "windows"),
            feature = "cuda"
        ))
    );
    assert_eq!(
        report["backends"]["metal"]["implemented"],
        cfg!(target_os = "macos")
    );
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    let output = Command::new(binary)
        // Make the unavailable-device case deterministic even on GPU hosts.
        .env("CUDA_VISIBLE_DEVICES", "-1")
        .args(["--backend", "cuda", "run", "--package"])
        .arg(root.join("qwen-hybrid-tiny"))
        .arg("--requests")
        .arg(root.join("requests.json"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    let report = stderr.lines().find(|line| line.starts_with("error: "));
    assert!(
        report.is_some(),
        "a failure starts its report with `error:`: {stderr}"
    );
    let last = stderr.lines().last().unwrap_or_default();
    let error: Value = serde_json::from_str(last).unwrap();
    let expected_code = if cfg!(all(
        any(target_os = "linux", target_os = "windows"),
        feature = "cuda"
    )) {
        "Backend"
    } else {
        "Unsupported"
    };
    assert_eq!(error["code"], expected_code, "{error}");
    if cfg!(target_os = "macos") {
        assert_eq!(
            error["message"],
            "CUDA execution requires Linux or Windows and a build with --features cuda"
        );
    }
    assert!(
        output.stdout.is_empty(),
        "failed backend must not emit results"
    );
    for backend in ["metal", "cuda"] {
        let output = Command::new(binary)
            .args(["--backend", backend, "verify"])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("requires --package"));
    }
}

#[test]
fn production_binary_rejects_cpu_choices_and_implicit_fixture_execution() {
    let binary = env!("CARGO_BIN_EXE_infer");
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    for backend in ["host", "cpu", "test-cpu"] {
        let output = Command::new(binary)
            .args(["--backend", backend, "run", "--package"])
            .arg(root.join("qwen-hybrid-tiny"))
            .arg("--requests")
            .arg(root.join("requests.json"))
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("invalid value"));
    }
    let output = Command::new(binary)
        .args(["run", "--requests"])
        .arg(root.join("requests.json"))
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("requires --package"));
    let output = Command::new(binary).arg("--help").output().unwrap();
    assert!(output.status.success());
    let help = String::from_utf8(output.stdout).unwrap();
    assert!(!help.contains("test-cpu") && !help.contains("host-memory-mib"));
}

/// Copy the tiny hybrid package with `embed_tokens` renamed in its safetensors header, so the
/// checkpoint is intact but lacks a tensor the model needs.
fn package_without_embedding() -> Result<PathBuf, Box<dyn Error>> {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny");
    let target = temp_dir().join(format!("infer-missing-tensor-{}", id()));
    create_dir_all(&target)?;
    for entry in read_dir(&source)? {
        let path = entry?.path();
        let name = path.file_name().ok_or("fixture entry has a name")?;
        copy(&path, target.join(name))?;
    }
    let weights = read(source.join("model.safetensors"))?;
    let prefix: [u8; 8] = weights.get(..8).ok_or("header length")?.try_into()?;
    let header_len = usize::try_from(u64::from_le_bytes(prefix))?;
    let stored = weights.get(8..8 + header_len).ok_or("header")?;
    let mut header: Map<String, Value> = serde_json::from_slice(stored)?;
    let entry = header
        .remove("model.embed_tokens.weight")
        .ok_or("fixture has an embedding")?;
    header.insert("model.embed_tokens.renamed".to_owned(), entry);
    let mut header = serde_json::to_vec(&header)?;
    // Keep the payload's alignment: pad the header to its original length with spaces.
    if header.len() > header_len {
        return Err("renamed header grew".into());
    }
    header.resize(header_len, b' ');
    let mut rewritten = prefix.to_vec();
    rewritten.extend_from_slice(&header);
    rewritten.extend_from_slice(&weights[8 + header_len..]);
    write(target.join("model.safetensors"), rewritten)?;
    Ok(target)
}

#[test]
fn a_missing_tensor_ends_in_a_report_naming_it_and_a_typed_json_line() -> Result<(), Box<dyn Error>>
{
    let package = package_without_embedding()?;
    let output = Command::new(env!("CARGO_BIN_EXE_infer"))
        .args(["inspect-package", "--package"])
        .arg(&package)
        .output()?;
    remove_dir_all(&package)?;
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("error: the model files have no tensor embed_tokens.weight"),
        "{stderr}"
    );
    assert!(stderr.contains("  next:"), "{stderr}");
    let error: Value = serde_json::from_str(stderr.lines().last().unwrap_or_default())?;
    assert_eq!(
        error["detail"]["fault"]["kind"], "tensor_missing",
        "{error}"
    );
    assert_eq!(
        error["detail"]["fault"]["tensor"], "embed_tokens.weight",
        "{error}"
    );
    Ok(())
}
