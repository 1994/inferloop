//! Opening GGUF files: adapter resolution and mmproj discovery.
use super::support::{
    StoredTensor, architecture, container, container_with, metadata, scratch, strings, with,
};
use infer_core::ErrorCode;
use infer_format::{GgufType, Metadata, MetadataValue};
use infer_model_providers::default_registry;
use infer_models::ModelRegistry;
use infer_models::gguf::{GgufArchitecture, GgufPackage, LayerPlan, MappedTensor, TensorSpec};
use std::fs::{create_dir_all, write};
#[cfg(unix)]
use std::os::unix::fs::symlink;
#[cfg(windows)]
use std::os::windows::fs::symlink_file as symlink;

/// A complete `dflash` draft declaration with no tensors: the smallest file every platform stage
/// accepts, and an architecture that takes no mmproj.
fn draft() -> Vec<u8> {
    container(&draft_metadata())
}

fn draft_metadata() -> Metadata {
    let u = MetadataValue::U64;
    let key = |name: &str| format!("dflash.{name}");
    let mut entries: Vec<(String, MetadataValue)> = [
        ("block_count", u(2)),
        ("context_length", u(4096)),
        ("embedding_length", u(64)),
        ("feed_forward_length", u(128)),
        ("attention.head_count", u(4)),
        ("attention.head_count_kv", u(2)),
        ("attention.key_length", u(16)),
        ("attention.sliding_window", u(256)),
        ("block_size", u(8)),
        ("conv_kernel_size", u(2)),
        ("conv_group_size", u(16)),
        ("selector_rank", u(8)),
        ("selector_top_k", u(4)),
    ]
    .into_iter()
    .map(|(name, value)| (key(name), value))
    .collect();
    entries.extend([
        (key("attention.causal"), MetadataValue::Bool(false)),
        (
            key("attention.sliding_window_pattern"),
            MetadataValue::Array(vec![MetadataValue::Bool(true); 2]),
        ),
        (
            key("attention.layer_norm_rms_epsilon"),
            MetadataValue::F32(1e-6),
        ),
        (key("rope.freq_base"), MetadataValue::F32(10_000.0)),
        (key("target_layers"), MetadataValue::Array(vec![u(2), u(5)])),
    ]);
    let mut file = metadata(vec![
        (
            "general.architecture",
            MetadataValue::String("dflash".into()),
        ),
        ("tokenizer.ggml.model", MetadataValue::String("gpt2".into())),
        ("tokenizer.ggml.pre", MetadataValue::String("qwen2".into())),
        ("tokenizer.ggml.tokens", strings(&["a", "b", "ab", "<m>"])),
        ("tokenizer.ggml.merges", strings(&["a b"])),
        (
            "tokenizer.ggml.token_type",
            MetadataValue::Array(vec![u(1), u(1), u(1), u(3)]),
        ),
        ("tokenizer.ggml.mask_token_id", u(3)),
        ("tokenizer.ggml.eos_token_id", u(3)),
        ("tokenizer.ggml.padding_token_id", u(3)),
        (
            "tokenizer.chat_template",
            MetadataValue::String("{{ messages }}".into()),
        ),
    ]);
    for (name, value) in entries {
        file = with(&file, &name, Some(value));
    }
    file
}

#[test]
fn a_file_opens_through_its_adapter() {
    let root = scratch();
    let path = root.join("draft.gguf");
    write(&path, draft()).unwrap();
    let package = GgufPackage::open_in(default_registry().unwrap(), &path).unwrap();
    assert_eq!(package.architecture(), "dflash");
    assert!(package.slots().is_empty());
    let config: serde_json::Value = serde_json::from_slice(package.config()).unwrap();
    assert_eq!(
        config["dflash_config"]["target_layer_ids"],
        serde_json::json!([1, 4])
    );
}

/// `fc.weight` (dense F32, two rows of four) beside an output scale stored as `ty`.
fn scaled_draft(scale: &str, ty: GgufType) -> Vec<u8> {
    let floats = |values: &[f32]| values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let scale_payload = if ty == GgufType::F32 {
        floats(&[0.5])
    } else {
        vec![0; 2]
    };
    container_with(
        &draft_metadata(),
        &[
            StoredTensor {
                name: "fc.weight",
                dims: &[4, 2],
                ty: GgufType::F32,
                payload: floats(&[1.0; 8]),
            },
            StoredTensor {
                name: scale,
                dims: &[1],
                ty,
                payload: scale_payload,
            },
        ],
    )
}

#[test]
fn an_output_scale_maps_beside_the_weight_it_scales() {
    let root = scratch();
    let path = root.join("scaled.gguf");
    write(&path, scaled_draft("fc.scale", GgufType::F32)).unwrap();
    let package = GgufPackage::open_in(default_registry().unwrap(), &path).unwrap();
    let scale = &package.slots()["fc.weight.output_scale"];
    assert_eq!(scale.source, "fc.scale");
    assert_eq!(scale.dtype, GgufType::F32);
    assert_eq!(scale.shape, [1]);

    write(&path, scaled_draft("fc.scale", GgufType::F16)).unwrap();
    let error = GgufPackage::open_in(default_registry().unwrap(), &path)
        .map(|_| ())
        .unwrap_err();
    assert!(error.message.contains("must be F32"), "{error:?}");

    // A `.scale` beside no weight is an ordinary tensor, which this adapter does not map.
    write(&path, scaled_draft("other.scale", GgufType::F32)).unwrap();
    let error = GgufPackage::open_in(default_registry().unwrap(), &path)
        .map(|_| ())
        .unwrap_err();
    assert!(error.message.contains("unmapped"), "{error:?}");
}

#[test]
fn an_architecture_without_an_adapter_is_unsupported() {
    let root = scratch();
    let path = root.join("other.gguf");
    let file = metadata(vec![(
        "general.architecture",
        MetadataValue::String("other".into()),
    )]);
    write(&path, container(&file)).unwrap();
    let error = GgufPackage::open_in(default_registry().unwrap(), &path)
        .map(|_| ())
        .unwrap_err();
    assert_eq!(error.code, ErrorCode::Unsupported);
}

/// The `dflash` adapter, standing in for an architecture that takes an mmproj: discovery is
/// observable as the attempt to open the (empty, so malformed) sibling.
struct TakesVision;

impl GgufArchitecture for TakesVision {
    fn name(&self) -> &'static str {
        "dflash"
    }
    fn config(
        &self,
        text: &Metadata,
        tensors: &[TensorSpec],
        vision: Option<&Metadata>,
    ) -> infer_core::Result<Vec<u8>> {
        architecture("dflash").config(text, tensors, vision)
    }
    fn tensor(
        &self,
        tensor: &TensorSpec,
        layers: &LayerPlan,
        text: &Metadata,
    ) -> Option<MappedTensor> {
        architecture("dflash").tensor(tensor, layers, text)
    }
    fn accepts_vision(&self) -> bool {
        true
    }
}

static TAKES_VISION: TakesVision = TakesVision;

// Windows needs developer mode or an administrator to create the link.
#[test]
fn the_mmproj_is_found_beside_a_linked_model_not_its_target() {
    let root = scratch();
    let (store, deployment) = (root.join("store"), root.join("deployment"));
    create_dir_all(&store).unwrap();
    create_dir_all(&deployment).unwrap();
    write(store.join("model.gguf"), draft()).unwrap();
    let linked = deployment.join("model.gguf");
    symlink(store.join("model.gguf"), &linked).unwrap();
    write(deployment.join("mmproj-model-f16.gguf"), b"").unwrap();
    let mut registry = ModelRegistry::new();
    registry
        .gguf_mut()
        .register_architecture(&TAKES_VISION)
        .unwrap();
    // Found beside the link, the empty sibling fails to open; the target has none beside it.
    assert!(GgufPackage::open_auto_in(&registry, &linked).is_err());
    assert!(GgufPackage::open_auto_in(&registry, store.join("model.gguf")).is_ok());
}

#[test]
fn an_architecture_without_vision_opens_text_only_beside_an_mmproj() {
    let root = scratch();
    write(root.join("model.gguf"), draft()).unwrap();
    write(root.join("mmproj-model-f16.gguf"), b"").unwrap();
    let package =
        GgufPackage::open_auto_in(default_registry().unwrap(), root.join("model.gguf")).unwrap();
    assert!(package.vision().is_none());
    // Asking for vision explicitly still refuses.
    let error = GgufPackage::open_with_vision(
        default_registry().unwrap(),
        root.join("model.gguf"),
        root.join("mmproj-model-f16.gguf"),
    )
    .map(|_| ())
    .unwrap_err();
    assert!(
        error.message.contains("takes no mmproj"),
        "{}",
        error.message
    );
}
