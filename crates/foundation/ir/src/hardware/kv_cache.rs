//! Storage encodings of attention KV caches: a runtime policy, never a weight encoding.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Bytes of one single-precision element.
const F32_BYTES: usize = 4;
/// Bytes of one half-precision (F16 or BF16) element.
const F16_BYTES: usize = 2;
/// Bytes of one E4M3 element.
const FP8_BYTES: usize = 1;
/// Elements one NVFP4 scale covers, consecutive along the head dimension.
pub const NVFP4_KV_BLOCK: usize = 16;
/// Bytes of one NVFP4 block: sixteen E2M1 codes, two per byte, and one UE4M3 scale.
const NVFP4_BLOCK_BYTES: usize = NVFP4_KV_BLOCK / 2 + 1;

/// How a backend stores attention keys and values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvCacheEncoding {
    /// Unquantized single precision.
    F32,
    /// IEEE half precision.
    F16,
    /// Brain floating point, the dtype most checkpoints compute in.
    Bf16,
    /// E4M3 with per-tensor static scales the checkpoint declares.
    Fp8E4m3,
    /// E2M1 codes with one UE4M3 scale per [`NVFP4_KV_BLOCK`] elements of a head row and a
    /// per-tensor global scale.
    NvFp4,
}

/// The smallest run of stored elements with a whole number of bytes: one element for scalar
/// encodings, one scaled block for NVFP4. Pricing counts these, so no width is fractional.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StorageUnit {
    elements: usize,
    bytes: usize,
}

impl StorageUnit {
    /// One element of `bytes`.
    #[must_use]
    pub const fn scalar(bytes: usize) -> Self {
        Self { elements: 1, bytes }
    }

    /// Elements one unit stores.
    #[must_use]
    pub const fn elements(self) -> usize {
        self.elements
    }

    /// Bytes of one unit.
    #[must_use]
    pub const fn bytes(self) -> usize {
        self.bytes
    }

    /// Units that store `elements`, when they are a whole number of them.
    #[must_use]
    pub const fn units(self, elements: usize) -> Option<usize> {
        if self.elements == 0 || !elements.is_multiple_of(self.elements) {
            None
        } else {
            Some(elements / self.elements)
        }
    }

    /// Exact bytes of `elements`, when they are a whole number of units.
    #[must_use]
    pub const fn bytes_of(self, elements: usize) -> Option<usize> {
        match self.units(elements) {
            Some(units) => units.checked_mul(self.bytes),
            None => None,
        }
    }
}

impl KvCacheEncoding {
    /// Operator-facing name, as `--kv-cache-dtype` accepts it.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::Fp8E4m3 => "fp8",
            Self::NvFp4 => "nvfp4",
        }
    }

    /// The run of elements this encoding stores in a whole number of bytes.
    #[must_use]
    pub const fn storage_unit(self) -> StorageUnit {
        match self {
            Self::F32 => StorageUnit::scalar(F32_BYTES),
            Self::F16 | Self::Bf16 => StorageUnit::scalar(F16_BYTES),
            Self::Fp8E4m3 => StorageUnit::scalar(FP8_BYTES),
            Self::NvFp4 => StorageUnit {
                elements: NVFP4_KV_BLOCK,
                bytes: NVFP4_BLOCK_BYTES,
            },
        }
    }
}

impl FromStr for KvCacheEncoding {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self> {
        match text {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "bf16" => Ok(Self::Bf16),
            "fp8" | "fp8_e4m3" => Ok(Self::Fp8E4m3),
            "nvfp4" => Ok(Self::NvFp4),
            other => Err(Error::invalid(format!(
                "KV cache dtype {other}: expected f32, f16, bf16, fp8 or nvfp4"
            ))),
        }
    }
}
