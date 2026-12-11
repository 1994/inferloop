//! Qwen3-Omni: the thinker is the request-facing language model with its vision tower.
//!
//! Two package layouts carry the same thinker. The released checkpoint stores every component
//! in one package under `thinker.`, `talker.` and `code2wav.` with a combined `qwen3_omni_moe`
//! configuration; a component layout keeps each part in its own directory with its own
//! configuration, so the thinker directory holds a `qwen3_omni_moe_thinker` configuration and
//! unprefixed tensors. The configuration's `model_type` tells the two apart before any tensor
//! is read, so the import fixes the vision prefix and the head name from it.
use self::audio::AudioConfig;
use super::{
    Backbone, Family, QuantizationConfig, TextConfig, VisionConfig, generation, import_backbone,
    modality_placeholders, weight_format,
};
use crate::providers::family::ModelFamily;
use infer_core::{Error, ModelId, ProviderId, Result};
use infer_ir::{Modality, ModelIr};
use infer_model_recipes::decoder::lower;
use infer_spi::{GenerationPolicy, ImportedModel, ModelProvider, ProviderMetadata, SPI_VERSION};
use serde::Deserialize;
use std::num::NonZeroU64;

const PROVIDER: ProviderId = ProviderId::from_nonzero(match NonZeroU64::new(5) {
    Some(id) => id,
    None => unreachable!(),
});

/// `model_type` of the combined configuration that nests the thinker under `thinker_config`.
const COMBINED: &str = "qwen3_omni_moe";
/// `model_type` of a thinker component directory.
const THINKER: &str = "qwen3_omni_moe_thinker";

mod audio;

/// Audio tower prefix in the combined package.
const COMBINED_AUDIO_PREFIX: &str = "thinker.audio_tower.";
/// Audio tower prefix in a thinker component directory.
const THINKER_AUDIO_PREFIX: &str = "audio_tower.";
/// Vision tower prefix in the combined package.
const COMBINED_VISION_PREFIX: &str = "thinker.visual.";
/// Vision tower prefix in a thinker component directory.
const THINKER_VISION_PREFIX: &str = "visual.";
/// Backbone prefix whose presence identifies the combined package.
const COMBINED_BACKBONE_PREFIX: &str = "thinker.model.";
/// Language-model head of the combined package.
const COMBINED_HEAD: &str = "thinker.lm_head.weight";
/// Canonical head slot, which a thinker component directory stores under the same name.
const HEAD_SLOT: &str = "lm_head.weight";

/// Canonical (Qwen3-VL) merger tensor segments and the Qwen3-Omni spelling of each.
const MERGER_RENAMES: [(&str, &str); 3] = [
    ("norm.", "ln_q."),
    ("linear_fc1.", "mlp.0."),
    ("linear_fc2.", "mlp.2."),
];
/// Canonical deepstack merger list and its Qwen3-Omni name.
const DEEPSTACK_LIST: (&str, &str) = ("deepstack_merger_list.", "merger_list.");
/// Canonical main merger module.
const MERGER: &str = "merger.";

#[derive(Deserialize)]
struct Header {
    model_type: String,
    #[serde(default)]
    architectures: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct Combined {
    thinker_config: Thinker,
}

#[derive(Deserialize)]
struct Thinker {
    text_config: TextConfig,
    #[serde(default)]
    vision_config: Option<VisionConfig>,
    #[serde(default)]
    audio_config: Option<AudioConfig>,
    #[serde(default)]
    quantization_config: Option<QuantizationConfig>,
    #[serde(flatten)]
    rest: serde_json::Map<String, serde_json::Value>,
}

/// Qwen3-Omni thinker family.
pub struct QwenOmniProvider;

impl QwenOmniProvider {
    /// Import the thinker of a combined or component Qwen3-Omni configuration.
    ///
    /// # Errors
    /// Returns an invalid-input error for malformed configuration and an unsupported error for
    /// a configuration that is neither layout or that declares unmodeled semantics.
    pub fn import_manifest(&self, id: ModelId, bytes: &[u8]) -> Result<ImportedModel> {
        let header: Header =
            serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?;
        let (thinker, vision_prefix, audio_prefix) = match header.model_type.as_str() {
            COMBINED => {
                let combined: Combined =
                    serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?;
                (
                    combined.thinker_config,
                    COMBINED_VISION_PREFIX,
                    COMBINED_AUDIO_PREFIX,
                )
            }
            THINKER => (
                serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?,
                THINKER_VISION_PREFIX,
                THINKER_AUDIO_PREFIX,
            ),
            other => return Err(Error::unsupported(format!("model type {other}"))),
        };
        let Thinker {
            text_config,
            vision_config,
            audio_config,
            quantization_config,
            rest,
        } = thinker;
        // Audio is declared only with its tower: without one an audio request fails at admission
        // as an unsupported modality instead of reaching the thinker as text.
        let tower = audio_config
            .map(|audio| audio.tower(audio_prefix))
            .transpose()?;
        let placeholders = modality_placeholders(&rest)
            .into_iter()
            .filter_map(|mut plan| {
                if plan.modality == Modality::Audio {
                    plan.tower = Some(tower.clone()?);
                }
                Some(plan)
            })
            .collect();
        import_backbone(
            id,
            Backbone {
                architectures: header.architectures.as_deref().unwrap_or(&[]),
                family: Family::DECODER,
                text: text_config,
                vision: vision_config,
                vision_prefix,
                placeholders,
                format: weight_format(quantization_config.as_ref()),
            },
        )
    }
}

impl ModelProvider for QwenOmniProvider {
    fn metadata(&self) -> ProviderMetadata {
        ProviderMetadata {
            id: PROVIDER,
            name: "qwen-omni-hf-config".into(),
            spi_version: SPI_VERSION,
        }
    }
    fn architectures(&self) -> &'static [&'static str] {
        &[
            COMBINED,
            THINKER,
            "Qwen3OmniMoeForConditionalGeneration",
            "Qwen3OmniMoeThinkerForConditionalGeneration",
        ]
    }
    fn generation_policy(&self, _config: &[u8], card: Option<&str>) -> Result<GenerationPolicy> {
        Ok(generation::policy(card))
    }
    fn import(&self, id: ModelId, config: &[u8]) -> Result<ImportedModel> {
        self.import_manifest(id, config)
    }
    fn graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        lower(model)
    }
    fn weight_prefixes(&self) -> &'static [&'static str] {
        &[COMBINED_BACKBONE_PREFIX, "model."]
    }
    fn weight_source(&self, slot: &str, prefix: &str) -> String {
        match (slot, prefix) {
            (HEAD_SLOT, COMBINED_BACKBONE_PREFIX) => COMBINED_HEAD.to_owned(),
            (HEAD_SLOT, _) => HEAD_SLOT.to_owned(),
            _ => format!("{prefix}{slot}"),
        }
    }
    fn stored_tensor_name(&self, canonical: &str) -> Option<String> {
        stored_merger_name(canonical)
    }
}

impl ModelFamily for QwenOmniProvider {}

/// The Qwen3-Omni name of a canonical vision merger tensor, or `None` for any other tensor.
///
/// Qwen3-Omni builds its mergers as `ln_q` plus an `mlp` list and calls the deepstack list
/// `merger_list`; the tensors are otherwise identical to the canonical Qwen3-VL mergers.
fn stored_merger_name(canonical: &str) -> Option<String> {
    let (head, list, tail) = if let Some((head, tail)) = canonical.split_once(DEEPSTACK_LIST.0) {
        let (index, tail) = tail.split_once('.')?;
        (head, format!("{}{index}.", DEEPSTACK_LIST.1), tail)
    } else {
        let (head, tail) = canonical.split_once(MERGER)?;
        (head, MERGER.to_owned(), tail)
    };
    let (from, to) = MERGER_RENAMES
        .iter()
        .find(|(from, _)| tail.starts_with(from))?;
    Some(format!("{head}{list}{to}{}", &tail[from.len()..]))
}

#[cfg(test)]
mod tests;
