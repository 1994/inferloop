//! Stored precision of attention KV pages.
use infer_core::{Error, Result};
use infer_ir::KvCacheEncoding;

/// Stored precision of attention keys and values; kernels read either and accumulate in F32.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvElement {
    F32,
    F16,
}

impl KvElement {
    /// Every stored precision, in pipeline-table order.
    pub const ALL: [Self; 2] = [Self::F32, Self::F16];

    /// Device bytes of one stored element.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 => size_of::<f32>(),
            Self::F16 => size_of::<u16>(),
        }
    }

    /// The kernel-name suffix of the KV pipelines that read this precision.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

impl TryFrom<KvCacheEncoding> for KvElement {
    type Error = Error;

    fn try_from(encoding: KvCacheEncoding) -> Result<Self> {
        match encoding {
            KvCacheEncoding::F32 => Ok(Self::F32),
            KvCacheEncoding::F16 => Ok(Self::F16),
            KvCacheEncoding::Fp8E4m3 => Err(Error::unsupported(
                "attention KV in F32 or F16; FP8 KV has no kernel",
            )),
            KvCacheEncoding::Bf16 => Err(Error::unsupported(
                "attention KV in F32 or F16; BF16 KV has no kernel",
            )),
            KvCacheEncoding::NvFp4 => Err(Error::unsupported(
                "attention KV in F32 or F16; NVFP4 KV has no kernel",
            )),
        }
    }
}
