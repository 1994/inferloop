//! NVIDIA Model Optimizer packages (`quant_method: modelopt`): `hf_quant_config.json` assigns
//! every stored tensor to a parameter group, and the group says how the tensor is encoded.
use infer_core::{Error, Result};
use serde::Deserialize;
use std::collections::BTreeMap;

/// How one stored tensor of a modelopt package is encoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    /// Stored in its compute float type.
    Cast,
    /// Weight-only NVFP4: packed E2M1 pairs, one E4M3 scale per 16 columns, and a per-matrix
    /// factor `amax / outer_scale_denominator`.
    Nvfp4Amax,
    /// MXFP8: E4M3 values with one UE8M0 exponent per 32 columns of a row.
    Mxfp8,
}

#[derive(Deserialize)]
struct Config {
    model: Model,
}

#[derive(Deserialize)]
struct Model {
    parameter_groups: Vec<Group>,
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

/// The encoding of every tensor `hf_quant_config.json` lists for the language model.
/// # Errors
/// Rejects malformed JSON, an unsupported group, or a tensor listed twice.
pub fn formats(bytes: &[u8]) -> Result<BTreeMap<String, Format>> {
    let config: Config =
        serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))?;
    let mut formats = BTreeMap::new();
    for group in &config.model.parameter_groups {
        let format = group.format()?;
        for tensor in &group.tensors {
            if formats.insert(tensor.clone(), format).is_some() {
                return Err(Error::invalid(format!("modelopt lists {tensor} twice")));
            }
        }
    }
    Ok(formats)
}

#[cfg(test)]
mod tests;
