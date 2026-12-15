use crate::constants::{CONFIG_MAX_BYTES, MIB_U64};
use crate::write_safetensors;
use crate::{
    PackageProbe, PackageSource, READOUTS_FILE, TensorSet, default_registry, open_text_assets,
    text_assets_from_source,
};
use infer_core::{ErrorCode, ModelId};
use infer_format::HostTensor;
use infer_model_input::SamplingOverrides;
use std::env::temp_dir;
use std::error::Error;
use std::fs::{create_dir_all, read, remove_dir_all, remove_file, write};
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

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny")
}

#[test]
fn probe_detects_the_provider_and_text_assets() {
    let probe = PackageProbe::open(fixture(), ModelId::ONE).unwrap();
    assert!(probe.has_text_assets());
    assert_ne!(probe.imported().model.mixers.len(), 0);
    assert_ne!(probe.provider().metadata().name, "");
}

#[test]
fn missing_assets_keep_their_error_kind_and_oversized_metadata_is_rejected() {
    let root = temp();
    let source = PackageSource::open(&root).unwrap();
    assert!(!source.has_text_assets());
    assert_eq!(
        source.require_config().unwrap_err().code,
        ErrorCode::InvalidInput
    );
    assert!(matches!(
        text_assets_from_source(default_registry(), &source, 64),
        Err(error) if error.code == ErrorCode::InvalidInput
    ));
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
    let source = PackageSource::open(&root).unwrap();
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
        PackageSource::open(&root).unwrap_err().code,
        ErrorCode::Capacity
    );
    remove_dir_all(root).unwrap();
}

#[test]
fn probe_rejects_missing_config_and_unregistered_architectures() {
    let root = temp();
    assert!(matches!(
        PackageProbe::open(&root, ModelId::ONE),
        Err(error) if error.code == ErrorCode::InvalidInput
    ));
    write(
        root.join("config.json"),
        r#"{"model_type":"not-a-registered-model"}"#,
    )
    .unwrap();
    assert!(matches!(
        PackageProbe::open(&root, ModelId::ONE),
        Err(error) if error.code == ErrorCode::Unsupported
    ));
    remove_dir_all(root).unwrap();
}

#[test]
fn an_empty_text_budget_is_rejected_before_any_asset_read() {
    let root = temp();
    assert!(matches!(
        open_text_assets(&root, 0),
        Err(error) if error.code == ErrorCode::InvalidInput
    ));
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
    let source = PackageSource::open(&root).unwrap();
    assert_eq!(source.chat_template().unwrap().as_deref(), Some("embedded"));

    write(root.join("chat_template.jinja"), "jinja {{ messages }}").unwrap();
    let source = PackageSource::open(&root).unwrap();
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
    let source = PackageSource::open(&root).unwrap();
    assert_eq!(
        source.chat_template().unwrap_err().code,
        ErrorCode::Unsupported
    );

    write(root.join("tokenizer_config.json"), r#"{"chat_template":3}"#).unwrap();
    let source = PackageSource::open(&root).unwrap();
    assert_eq!(
        source.chat_template().unwrap_err().code,
        ErrorCode::InvalidInput
    );

    write(
        root.join("tokenizer_config.json"),
        r#"{"chat_template":[{"name":"default","template":"chosen"}]}"#,
    )
    .unwrap();
    let source = PackageSource::open(&root).unwrap();
    assert_eq!(source.chat_template().unwrap().as_deref(), Some("chosen"));
    remove_dir_all(root).unwrap();
}

#[test]
fn text_assets_share_the_generation_defaults_of_their_source() {
    let root = temp();
    write(
        root.join("tokenizer.json"),
        read(fixture().join("tokenizer.json")).unwrap(),
    )
    .unwrap();
    write(
        root.join("config.json"),
        r#"{"text_config":{"eos_token_id":31}}"#,
    )
    .unwrap();
    write(
        root.join("generation_config.json"),
        r#"{"do_sample":false}"#,
    )
    .unwrap();
    let source = PackageSource::open(&root).unwrap();
    let assets = text_assets_from_source(default_registry(), &source, 128).unwrap();
    let defaults = assets
        .generation
        .resolve(&SamplingOverrides::default())
        .unwrap();
    assert_eq!(defaults.sampling.temperature, 0.0);
    assert_eq!(defaults.sampling.eos_tokens, [31]);
    assert_eq!(
        source.require_config().unwrap(),
        br#"{"text_config":{"eos_token_id":31}}"#.as_slice()
    );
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
    let source = PackageSource::open(&root).unwrap();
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

/// Minimal configuration a registered provider claims as a whole model.
const CLAIMED: &str = r#"{"architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"]}"#;
/// A sibling component no provider claims on its own.
const UNCLAIMED: &str = r#"{"architectures": ["Qwen3OmniMoeTalkerForConditionalGeneration"]}"#;

#[test]
fn a_component_directory_package_reads_the_claimed_component_and_root_assets()
-> Result<(), Box<dyn Error>> {
    let root = temp();
    for (dir, config) in [("thinker", CLAIMED), ("talker", UNCLAIMED)] {
        create_dir_all(root.join(dir))?;
        write(root.join(dir).join("config.json"), config)?;
    }
    write(
        root.join("thinker/generation_config.json"),
        r#"{"top_k": 7}"#,
    )?;
    write(root.join("thinker/hf_quant_config.json"), "{}")?;
    write(root.join("tokenizer.json"), "{}")?;
    let source = PackageSource::open(&root)?;
    assert_eq!(source.require_config()?, CLAIMED.as_bytes());
    assert!(source.has_text_assets());
    assert_eq!(source.tokenizer_json()?, Some(b"{}".as_slice()));
    // What the root lacks comes from the model component.
    assert_eq!(source.generation_config()?["top_k"], 7);
    assert_eq!(source.hf_quant_config()?.as_deref(), Some(b"{}".as_slice()));
    assert_eq!(
        source.component_configs().get("talker").map(Vec::as_slice),
        Some(UNCLAIMED.as_bytes())
    );
    remove_dir_all(&root)?;
    Ok(())
}

#[test]
fn a_package_with_two_claimed_components_names_them_instead_of_guessing()
-> Result<(), Box<dyn Error>> {
    let root = temp();
    for dir in ["a", "b"] {
        create_dir_all(root.join(dir))?;
        write(root.join(dir).join("config.json"), CLAIMED)?;
    }
    let error = PackageSource::open(&root).err();
    assert!(
        error.is_some_and(|error| error.message.contains(r#"["a", "b"]"#)),
        "ambiguous components are reported by name"
    );
    remove_dir_all(&root)?;
    Ok(())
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
