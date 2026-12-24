use infer_models::WeightEncoding;

/// Smallest side of a projection worth re-encoding. Narrower ones (hyper-connection mixes,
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
}

impl ProjectionQuantization {
    /// Whether a projection of `shape` that the checkpoint stores as `encoding` is re-encoded
    /// as FP8 while loading.
    pub(super) fn reencodes(self, encoding: WeightEncoding, shape: &[usize]) -> bool {
        self == Self::Fp8
            && encoding == WeightEncoding::Float
            && shape.iter().min() >= Some(&MIN_QUANTIZED_SIDE)
    }
}
