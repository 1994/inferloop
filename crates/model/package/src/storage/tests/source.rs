use crate::constants::{CONFIG_MAX_BYTES, MIB_U64};
use crate::write_safetensors;
use crate::{ModelRegistry, PackageSource, READOUTS_FILE, TensorSet};
use infer_core::ErrorCode;
use infer_format::HostTensor;
use std::env::temp_dir;
use std::fs::{create_dir_all, remove_dir_all, remove_file, write};
use std::path::{Path, PathBuf};
use std::process::id;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn temp() -> PathBuf {
    let path = temp_dir().join(format!(
        "infer-source-{}-{}",
        id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&path).unwrap();
    path
}

#[test]
fn missing_assets_keep_their_error_kind_and_oversized_metadata_is_rejected() {
    let root = temp();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert!(!source.has_text_assets());
    assert_eq!(
        source.require_config().unwrap_err().code,
        ErrorCode::InvalidInput
    );
    assert!(
        TensorSet::open_optional(&root, READOUTS_FILE)
            .unwrap()
            .is_none()
    );
    write(
        root.join("config.json"),
        vec![b' '; usize::try_from(CONFIG_MAX_BYTES).unwrap() + 1],
    )
    .unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(
        source
            .require_config_bounded(CONFIG_MAX_BYTES)
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    write(
        root.join("config.json"),
        vec![b' '; usize::try_from(16 * MIB_U64).unwrap() + 1],
    )
    .unwrap();
    assert_eq!(
        PackageSource::open_with(&ModelRegistry::new(), &root)
            .unwrap_err()
            .code,
        ErrorCode::Capacity
    );
    remove_dir_all(root).unwrap();
}

#[test]
fn chat_template_precedence_and_rejections_match_package_rules() {
    let root = temp();
    write(
        root.join("tokenizer_config.json"),
        r#"{"chat_template":"embedded"}"#,
    )
    .unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(source.chat_template().unwrap().as_deref(), Some("embedded"));

    write(root.join("chat_template.jinja"), "jinja {{ messages }}").unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(
        source.chat_template().unwrap().as_deref(),
        Some("jinja {{ messages }}")
    );

    remove_file(root.join("chat_template.jinja")).unwrap();
    write(
        root.join("tokenizer_config.json"),
        r#"{"chat_template":[{"name":"named","template":"x"}]}"#,
    )
    .unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(
        source.chat_template().unwrap_err().code,
        ErrorCode::Unsupported
    );

    write(root.join("tokenizer_config.json"), r#"{"chat_template":3}"#).unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(
        source.chat_template().unwrap_err().code,
        ErrorCode::InvalidInput
    );

    write(
        root.join("tokenizer_config.json"),
        r#"{"chat_template":[{"name":"default","template":"chosen"}]}"#,
    )
    .unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert_eq!(source.chat_template().unwrap().as_deref(), Some("chosen"));
    remove_dir_all(root).unwrap();
}

#[test]
fn package_source_reads_tokenizer_compat_fallback() {
    let root = temp();
    let compat = root.join("tokenizer-compat");
    create_dir_all(&compat).unwrap();
    write(root.join("config.json"), b"{}").unwrap();
    write(compat.join("tokenizer.json"), br#"{"version":"1.0"}"#).unwrap();
    write(
        compat.join("tokenizer_config.json"),
        br#"{"eos_token":"<|im_end|>"}"#,
    )
    .unwrap();
    write(compat.join("chat_template.jinja"), b"{{ messages }}").unwrap();
    let source = PackageSource::open_with(&ModelRegistry::new(), &root).unwrap();
    assert!(source.has_text_assets());
    assert_eq!(
        source.tokenizer_json().unwrap(),
        Some(br#"{"version":"1.0"}"#.as_slice())
    );
    assert_eq!(
        source.tokenizer_config().unwrap(),
        Some(br#"{"eos_token":"<|im_end|>"}"#.as_slice())
    );
    assert_eq!(
        source.chat_template().unwrap().as_deref(),
        Some("{{ messages }}")
    );
    remove_dir_all(root).unwrap();
}

/// Two F32 tensors of eight elements: 64 decoded bytes together.
fn readout_file(root: &Path, names: [&str; 2]) {
    let tensors = names
        .into_iter()
        .map(|name| {
            let tensor = HostTensor {
                shape: vec![2, 4],
                data: vec![1.0; 8],
            };
            (name.to_owned(), tensor)
        })
        .collect();
    write_safetensors(root.join(READOUTS_FILE), &tensors).unwrap();
}

#[test]
fn readouts_are_read_whole_within_one_budget_for_their_decoded_size() {
    let root = temp();
    readout_file(&root, ["rank.weight", "decision.weight"]);
    let allowed = ["rank.weight", "decision.weight"];
    let mut set = TensorSet::open(&root, READOUTS_FILE).unwrap();
    // The budget covers decoded bytes; each tensor's conversion peak is its own.
    let tensors = set.read_all_f32(&allowed, 64).unwrap();
    assert_eq!(tensors.len(), 2);
    assert!(tensors.values().all(|tensor| tensor.data == [1.0; 8]));
    let error = set.read_all_f32(&allowed, 63).unwrap_err();
    assert_eq!(error.code, ErrorCode::Capacity);
    remove_dir_all(root).unwrap();
}

#[test]
fn readouts_with_an_unknown_tensor_are_rejected_before_reading() {
    let root = temp();
    readout_file(&root, ["rank.weight", "stray.weight"]);
    let mut set = TensorSet::open(&root, READOUTS_FILE).unwrap();
    let error = set.read_all_f32(&["rank.weight"], u64::MAX).unwrap_err();
    assert_eq!(error.code, ErrorCode::InvalidInput);
    assert!(error.to_string().contains("stray.weight"), "{error}");
    remove_dir_all(root).unwrap();
}
