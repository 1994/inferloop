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
    /// Group size of a package-wide algorithm.
    #[serde(default)]
    group_size: Option<usize>,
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

/// Suffix of the per-matrix factor every weight-only NVFP4 module stores beside its weight.
const NVFP4_SCALE_2: &str = ".weight_scale_2";

/// The encoding of every tensor or module prefix of a modelopt package.
///
/// Listed forms (`parameter_groups`, `MIXED_PRECISION` layers) name their modules. A package-wide
/// algorithm (`quant_algo: NVFP4`) names only what it excluded, so its modules are the ones that
/// store the NVFP4 factor among `stored` tensor names; every other module keeps its stored float
/// type, which is exactly what an excluded module holds.
/// # Errors
/// Rejects malformed JSON, an unsupported group or layer algorithm, or a duplicate tensor entry.
pub fn formats<'a>(
    bytes: &[u8],
    stored: impl IntoIterator<Item = &'a str>,
) -> Result<BTreeMap<String, Format>> {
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
        Config::MixedPrecision { quantization } => match quantization.quant_algo.as_str() {
            "MIXED_PRECISION" => {
                for (prefix, layer) in &quantization.quantized_layers {
                    formats.insert(prefix.clone(), layer.format()?);
                }
            }
            algorithm @ "NVFP4" => {
                let format = LayerQuant {
                    quant_algo: algorithm.to_owned(),
                    group_size: quantization.group_size,
                }
                .format()?;
                for module in stored
                    .into_iter()
                    .filter_map(|name| name.strip_suffix(NVFP4_SCALE_2))
                {
                    formats.insert(module.to_owned(), format);
                }
            }
            other => return Err(Error::unsupported(format!("modelopt quant_algo {other}"))),
        },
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
