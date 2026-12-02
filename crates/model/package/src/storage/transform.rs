//! Value changes checkpoint converters apply to stored tensors, undone when a tensor is decoded.
//!
//! GGUF and MLX converters both bake some families' parameterization into stored values (norm
//! weights stored as `1 + w`, for example); each format's adapters declare the transform per
//! tensor and the package undoes it once at load.

/// The inverse of a value change a converter applied, undone when a float tensor is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueTransform {
    /// Stored as is.
    Identity,
    /// Stored as `1 + w`, as llama.cpp and MLX store the norms of families that scale by
    /// `1 + w`.
    PlusOne,
    /// Stored as `-exp(x)`, as llama.cpp stores gated-delta `A_log`.
    NegatedExp,
}

impl ValueTransform {
    /// Recover the original values in place.
    pub fn undo(self, values: &mut [f32]) {
        match self {
            Self::Identity => {}
            Self::PlusOne => values.iter_mut().for_each(|value| *value -= 1.0),
            Self::NegatedExp => values.iter_mut().for_each(|value| *value = (-*value).ln()),
        }
    }
}
