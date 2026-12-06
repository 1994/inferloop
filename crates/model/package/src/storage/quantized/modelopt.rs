//! NVIDIA Model Optimizer packages (`quant_method: modelopt`): `hf_quant_config.json` assigns
//! stored tensors or module prefixes to their quantization encoding.
use infer_core::{Error, Result};
use serde::Deserialize;
use std::collections::BTreeMap;

/// How one stored tensor or module prefix of a modelopt package is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Stored in its compute float type.
    Cast,
    /// Weight-only NVFP4: packed E2M1 pairs, one E4M3 scale per 16 columns, and a per-matrix
    /// factor `amax / outer_scale_denominator`.
    Nvfp4Amax,
    /// Weight-only NVFP4 with direct scalar `weight_scale_2`: packed E2M1 pairs (`U8`),
    /// one E4M3 scale per 16 columns (`weight_scale`), and scalar F32 `weight_scale_2`.
    Nvfp4Scale,
    /// Per-tensor FP8 (`F8_E4M3`) with scalar `weight_scale`.
    Fp8,
    /// MXFP8: E4M3 values with one UE8M0 exponent per 32 columns of a row.
    Mxfp8,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Config {
    ParameterGroups { model: Model },
    MixedPrecision { quantization: Quantization },
}

#[derive(Deserialize)]
struct Model {
    parameter_groups: Vec<Group>,
}

#[derive(Deserialize)]
struct Quantization {
    quant_algo: String,
    #[serde(default)]
    quantized_layers: BTreeMap<String, LayerQuant>,
}

#[derive(Deserialize)]
struct LayerQuant {
    quant_algo: String,
    #[serde(default)]
    group_size: Option<usize>,
}

#[derive(Deserialize)]
struct Group {
    compute_dtype: String,
    #[serde(default)]
    weight_transform: String,
    #[serde(default)]
    weight_block_shape: Vec<usize>,
    #[serde(default)]
    weight_scale_format: Option<String>,
    tensors: Vec<String>,
}

/// Columns of one NVFP4 scale block.
const NVFP4_BLOCK: [usize; 2] = [1, 16];
/// Elements per NVFP4 scale group in `MIXED_PRECISION` layer descriptors.
const NVFP4_GROUP_SIZE: usize = 16;
/// The declared MXFP8 weight block; its scales are stored per row and 32 columns.
const MXFP8_BLOCK: [usize; 2] = [32, 32];

impl Group {
    fn format(&self) -> Result<Format> {
        match (self.compute_dtype.as_str(), self.weight_transform.as_str()) {
            ("float32" | "bfloat16" | "float16", "cast" | "") => Ok(Format::Cast),
            ("nvfp4", "nvfp4_nearest")
                if self.weight_block_shape == NVFP4_BLOCK
                    && self.weight_scale_format.as_deref() == Some("amax_denominator") =>
            {
                Ok(Format::Nvfp4Amax)
            }
            ("mxfp8", "mxfp8_nearest") if self.weight_block_shape == MXFP8_BLOCK => {
                Ok(Format::Mxfp8)
            }
            (dtype, transform) => Err(Error::unsupported(format!(
                "modelopt parameter group {dtype} / {transform} with block {:?}",
                self.weight_block_shape
            ))),
        }
    }
}

impl LayerQuant {
    fn format(&self) -> Result<Format> {
        match self.quant_algo.as_str() {
            "NVFP4" if self.group_size.unwrap_or(NVFP4_GROUP_SIZE) == NVFP4_GROUP_SIZE => {
                Ok(Format::Nvfp4Scale)
            }
            "FP8" => Ok(Format::Fp8),
            other => Err(Error::unsupported(format!(
                "modelopt layer quant_algo {other} with group_size {:?}",
                self.group_size
            ))),
        }
    }
}

/// The encoding of every tensor or module prefix `hf_quant_config.json` lists for the model.
/// # Errors
/// Rejects malformed JSON, an unsupported group or layer algorithm, or a duplicate tensor entry.
pub fn formats(bytes: &[u8]) -> Result<BTreeMap<String, Format>> {
    let config: Config =
        serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))?;
    let mut formats = BTreeMap::new();
    match config {
        Config::ParameterGroups { model } => {
            for group in &model.parameter_groups {
                let format = group.format()?;
                for tensor in &group.tensors {
                    if formats.insert(tensor.clone(), format).is_some() {
                        return Err(Error::invalid(format!("modelopt lists {tensor} twice")));
                    }
                }
            }
        }
        Config::MixedPrecision { quantization } => {
            if quantization.quant_algo != "MIXED_PRECISION" {
                return Err(Error::unsupported(format!(
                    "modelopt quant_algo {}",
                    quantization.quant_algo
                )));
            }
            for (prefix, layer) in &quantization.quantized_layers {
                formats.insert(prefix.clone(), layer.format()?);
            }
        }
    }
    Ok(formats)
}

/// Resolve `tensor` against exact tensor entries first, then dot-delimited module prefixes.
#[must_use]
pub fn lookup(formats: &BTreeMap<String, Format>, tensor: &str) -> Option<Format> {
    if let Some(&format) = formats.get(tensor) {
        return Some(format);
    }
    let mut prefix = tensor;
    while let Some((head, _)) = prefix.rsplit_once('.') {
        if let Some(&format) = formats.get(head) {
            return Some(format);
        }
        prefix = head;
    }
    None
}

#[cfg(test)]
mod tests;
