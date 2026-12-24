//! Models commands.
use super::{InspectModelOptions, InspectPackageOptions, TokenizeOptions, print, read_json};
use crate::constants::GIB_U64;
use crate::constants::MIB;
use crate::constants::MIB_U64;
use infer_core::{Error, ModelId, Result};
use infer_model_providers::default_registry;
use infer_models::gguf::{GgufPackage, gguf_requirements};
use infer_models::{ModelPackage, SafetensorsIndex, memory_estimate};
use std::collections::BTreeMap;
use std::fs::read;
use std::path::Path;

/// Conservative expansion factor from native weight storage to F32, applied to the staging
/// budget so an expanded weight chunk still fits its staging allocation.
const F32_EXPANSION_FACTOR: usize = 3;
/// Maximum weight bytes read into staging per load chunk.
const MAX_WEIGHT_CHUNK_BYTES: usize = 4 * MIB;

pub fn inspect_model(options: InspectModelOptions) -> Result<()> {
    let InspectModelOptions {
        config,
        index,
        context_tokens,
        sequences,
        device_memory_gib,
    } = options;
    let bytes = read(config).map_err(|e| Error::invalid(e.to_string()))?;
    let provider = default_registry()?.resolve(&bytes)?;
    let model = provider.import(ModelId::new(1)?, &bytes)?;
    let index: Option<SafetensorsIndex> = index
        .map(|p| {
            read(p)
                .map_err(|e| Error::invalid(e.to_string()))
                .and_then(|b| SafetensorsIndex::parse(&b))
        })
        .transpose()?;
    let bytes = device_memory_gib
        .checked_mul(GIB_U64)
        .ok_or_else(|| Error::invalid("device memory overflow"))?;
    let memory = index
        .as_ref()
        .map(|i| {
            memory_estimate(
                &model.model,
                i.declared_weight_bytes()?.unwrap_or(0),
                context_tokens,
                sequences,
                GIB_U64,
                bytes,
            )
        })
        .transpose()?;
    print(
        &serde_json::json!({"model":model,"memory":memory,"weight_shards":index.map(|i|i.shards()),"execution_supported":false,"next_requirement":"complete Qwen3.8 weight package and RTX 5090 CUDA/quantized execution validation"}),
    )?;

    Ok(())
}
pub fn inspect_package(options: InspectPackageOptions) -> Result<()> {
    if options
        .package
        .extension()
        .is_some_and(|extension| extension == "gguf")
    {
        return inspect_gguf(&options.package);
    }
    let package = ModelPackage::open_with(default_registry()?, options.package, ModelId::new(1)?)?;
    let budget = options
        .host_memory_mib
        .map(|n| {
            n.checked_mul(MIB_U64)
                .ok_or_else(|| Error::invalid("weight memory budget overflow"))
        })
        .transpose()?
        .unwrap_or(u64::MAX);
    let staging = options
        .staging_memory_mib
        .checked_mul(MIB)
        .ok_or_else(|| Error::invalid("weight staging budget overflow"))?;
    let plan = infer_models::WeightLoadPlan::build(
        &package,
        infer_models::LoadOptions {
            storage: if options.weights_f32 {
                infer_models::WeightStorage::F32
            } else {
                infer_models::WeightStorage::Native
            },
            resident_budget_bytes: budget,
            staging_budget_bytes: staging,
            chunk_bytes: (staging
                / if options.weights_f32 {
                    F32_EXPANSION_FACTOR
                } else {
                    1
                })
            .min(MAX_WEIGHT_CHUNK_BYTES),
        },
    )?;
    print(
        &serde_json::json!({"manifest":package.manifest,"program":package.graph,"weight_load":plan,"scope":"metadata preflight; weight residency excludes execution scratch, KV, and request state; vision/MTP excluded"}),
    )?;

    Ok(())
}
/// `inspect-package` output for a GGUF checkpoint.
#[derive(serde::Serialize)]
struct GgufInspection {
    checkpoint: &'static str,
    text_slots: usize,
    /// Slots per grouped-int format label.
    grouped: BTreeMap<&'static str, usize>,
    dense: usize,
    encodings: Vec<infer_ir::ExecutableEncoding>,
    vision: GgufVision,
    tokenizer_bytes: usize,
    config_bytes: usize,
}

/// The attached vision projector, if any; counts are absent when none is attached.
#[derive(serde::Serialize, Default)]
struct GgufVision {
    attached: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    slots: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    patch_slices: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    deepstack: Option<usize>,
}

fn inspect_gguf(path: &Path) -> Result<()> {
    let package = GgufPackage::open_auto_in(default_registry()?, path)?;
    let mut grouped = BTreeMap::new();
    let mut dense = 0usize;
    for slot in package.slots().values() {
        match slot.encoding()? {
            infer_ir::ExecutableEncoding::GroupedInt(format) => {
                *grouped.entry(format.label()).or_default() += 1;
            }
            _ => dense += 1,
        }
    }
    let requirements = gguf_requirements(path)?;
    let vision = package
        .vision()
        .map_or_else(GgufVision::default, |vision| GgufVision {
            attached: true,
            slots: Some(vision.slots().len()),
            patch_slices: Some(vision.patch().iter().flatten().count()),
            deepstack: Some(vision.encoder().deepstack_layers.len()),
        });
    print(&GgufInspection {
        checkpoint: "gguf",
        text_slots: package.slots().len(),
        grouped,
        dense,
        encodings: requirements.encodings,
        vision,
        tokenizer_bytes: package.tokenizer().len(),
        config_bytes: package.config().len(),
    })?;
    Ok(())
}

pub fn tokenize(options: TokenizeOptions) -> Result<()> {
    let TokenizeOptions {
        package,
        text,
        messages,
        enable_thinking,
    } = options;
    let probe =
        infer_models::PackageProbe::open_with(default_registry()?, package, ModelId::new(1)?)?;
    let assets = infer_model_providers::text_assets_from_source(
        default_registry()?,
        probe.source(),
        probe.imported().model.max_sequence,
    )?;
    let (rendered, tokens) = if let Some(text) = text {
        (text.clone(), assets.encode(&text, true)?)
    } else {
        let messages: Vec<infer_model_input::ChatMessage> = read_json(
            messages
                .as_deref()
                .ok_or_else(|| Error::invariant("validated argument"))?,
        )?;
        let rendered = assets.render_chat(
            &messages,
            &infer_model_input::ChatOptions {
                enable_thinking: enable_thinking.then_some(true),
                ..Default::default()
            },
        )?;
        let tokens = assets.encode(&rendered, false)?;
        (rendered, tokens)
    };
    print(
        &serde_json::json!({"rendered":rendered,"tokens":tokens,"tokenizer_fingerprint":assets.fingerprint}),
    )?;

    Ok(())
}
