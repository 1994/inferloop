//! Opening packages through the built-in registry: probing, component directories and the text
//! assets a family reads.
use infer_core::{ErrorCode, ModelId};
use infer_model_input::SamplingOverrides;
use infer_model_providers::{default_registry, open_text_assets, text_assets_from_source};
use infer_models::{PackageProbe, PackageSource};
use std::assert_matches;
use std::env::temp_dir;
use std::error::Error;
use std::fs::remove_dir_all;
use std::fs::{create_dir_all, read, write};
use std::io::Result as IoResult;
use std::path::{Path, PathBuf};
use std::process::id;
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(0);

fn temp() -> IoResult<PathBuf> {
    let path = temp_dir().join(format!(
        "infer-providers-source-{}-{}",
        id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    create_dir_all(&path)?;
    Ok(path)
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples/qwen-hybrid-tiny")
}

/// Minimal configuration a registered provider claims as a whole model.
const CLAIMED: &str = r#"{"architectures": ["Qwen3OmniMoeThinkerForConditionalGeneration"]}"#;
/// A sibling component no provider claims on its own.
const UNCLAIMED: &str = r#"{"architectures": ["Qwen3OmniMoeTalkerForConditionalGeneration"]}"#;

#[test]
fn a_package_without_configuration_has_no_text_assets() {
    let root = temp().unwrap();
    let source = PackageSource::open_with(default_registry().unwrap(), &root).unwrap();
    assert_matches!(
        text_assets_from_source(default_registry().unwrap(), &source, 64).err(),
        Some(error) if error.code == ErrorCode::InvalidInput
    );
    remove_dir_all(root).unwrap();
}

#[test]
fn probe_detects_the_provider_and_text_assets() {
    let probe =
        PackageProbe::open_with(default_registry().unwrap(), fixture(), ModelId::ONE).unwrap();
    assert!(probe.has_text_assets());
    assert_ne!(probe.imported().model.mixers.len(), 0);
    assert_ne!(probe.provider().metadata().name, "");
}

#[test]
fn probe_rejects_missing_config_and_unregistered_architectures() {
    let root = temp().unwrap();
    assert_matches!(
        PackageProbe::open_with(default_registry().unwrap(), &root, ModelId::ONE).err(),
        Some(error) if error.code == ErrorCode::InvalidInput
    );
    write(
        root.join("config.json"),
        r#"{"model_type":"not-a-registered-model"}"#,
    )
    .unwrap();
    assert_matches!(
        PackageProbe::open_with(default_registry().unwrap(), &root, ModelId::ONE).err(),
        Some(error) if error.code == ErrorCode::Unsupported
    );
    remove_dir_all(root).unwrap();
}

#[test]
fn an_empty_text_budget_is_rejected_before_any_asset_read() {
    let root = temp().unwrap();
    assert_matches!(
        open_text_assets(&root, 0).err(),
        Some(error) if error.code == ErrorCode::InvalidInput
    );
    remove_dir_all(root).unwrap();
}

#[test]
fn text_assets_share_the_generation_defaults_of_their_source() {
    let root = temp().unwrap();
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
    let source = PackageSource::open_with(default_registry().unwrap(), &root).unwrap();
    let assets = text_assets_from_source(default_registry().unwrap(), &source, 128).unwrap();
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
fn a_component_directory_package_reads_the_claimed_component_and_root_assets()
-> Result<(), Box<dyn Error>> {
    let root = temp().unwrap();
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
    let source = PackageSource::open_with(default_registry()?, &root)?;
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
    let root = temp().unwrap();
    for dir in ["a", "b"] {
        create_dir_all(root.join(dir))?;
        write(root.join(dir).join("config.json"), CLAIMED)?;
    }
    let error = PackageSource::open_with(default_registry()?, &root).err();
    assert!(
        error.is_some_and(|error| error.message.contains(r#"["a", "b"]"#)),
        "ambiguous components are reported by name"
    );
    remove_dir_all(&root)?;
    Ok(())
}
