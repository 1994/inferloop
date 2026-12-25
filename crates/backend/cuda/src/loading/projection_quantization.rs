use crate::constants::NVFP4_GROUP_SIZE;
use infer_models::WeightEncoding;

/// Smallest side of a projection worth re-encoding. Narrower ones (residual-stream mixes,
/// routers, adapters) hold few of the bytes and feed gates, where the coarser codes cost accuracy.
const MIN_QUANTIZED_SIDE: usize = 512;

/// How the loader stores projections that the checkpoint keeps in floating point.
///
/// Anything but [`Self::Stored`] changes the model's numerics for speed, so a deployment chooses
/// it; weights the checkpoint already quantized are never touched.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ProjectionQuantization {
    /// Keep the checkpoint's own encoding.
    #[default]
    Stored,
    /// Re-encode large projections as FP8 with one scale per output channel, and quantize their
    /// inputs per token.
    Fp8,
    /// Re-encode large projections as NVFP4, and quantize their inputs per block against one
    /// fixed range. The output head, which drafts share, and projections whose rows do not fill
    /// whole blocks become FP8.
    Nvfp4,
}

/// Encoding one projection is converted to while loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Reencoding {
    Fp8,
    Nvfp4,
}

impl ProjectionQuantization {
    /// The encoding applied to the output head.
    pub(super) const fn for_head(self) -> Self {
        match self {
            Self::Stored => Self::Stored,
            Self::Fp8 | Self::Nvfp4 => Self::Fp8,
        }
    }

    /// What a projection of `shape` that the checkpoint stores as `encoding` is re-encoded as
    /// while loading; `None` keeps it.
    pub(super) fn reencoding(
        self,
        encoding: WeightEncoding,
        shape: &[usize],
    ) -> Option<Reencoding> {
        if encoding != WeightEncoding::Float || shape.iter().min() < Some(&MIN_QUANTIZED_SIDE) {
            return None;
        }
        let whole_blocks = shape
            .last()
            .is_some_and(|columns| columns.is_multiple_of(NVFP4_GROUP_SIZE));
        match self {
            Self::Stored => None,
            Self::Nvfp4 if whole_blocks => Some(Reencoding::Nvfp4),
            Self::Fp8 | Self::Nvfp4 => Some(Reencoding::Fp8),
        }
    }
}
