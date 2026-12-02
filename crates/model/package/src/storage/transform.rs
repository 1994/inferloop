//! Value changes checkpoint converters apply to stored tensors, undone when a tensor is decoded.
//!
//! GGUF and MLX converters both bake some families' parameterization into stored values (norm
//! weights stored as `1 + w`, for example); each format's adapters declare the transform per
//! tensor and the package undoes it once at load.

use infer_core::{Error, Result};

/// The inverse of a change a converter applied, undone when a float tensor is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueTransform {
    /// Stored as is.
    Identity,
    /// Stored as `1 + w`, as llama.cpp and MLX store the norms of families that scale by
    /// `1 + w`.
    PlusOne,
    /// Stored as `-exp(x)`, as llama.cpp stores gated-delta `A_log`.
    NegatedExp,
    /// A canonical `[rows, columns]` matrix stored transposed.
    Transposed { rows: usize, columns: usize },
    /// A canonical `[rows, columns]` matrix stored as `flip(0).T`: llama.cpp stores the static
    /// taps of a dynamic convolution per channel, oldest first, where the model indexes them by
    /// backward distance.
    FlippedTransposed { rows: usize, columns: usize },
}

impl ValueTransform {
    /// Recover the original values in place.
    ///
    /// # Errors
    /// Rejects a layout transform whose dimensions do not cover `values`.
    pub fn undo(self, values: &mut [f32]) -> Result<()> {
        match self {
            Self::Identity => {}
            Self::PlusOne => values.iter_mut().for_each(|value| *value -= 1.0),
            Self::NegatedExp => values.iter_mut().for_each(|value| *value = (-*value).ln()),
            Self::Transposed { rows, columns } | Self::FlippedTransposed { rows, columns } => {
                if rows.checked_mul(columns) != Some(values.len()) {
                    return Err(Error::invalid("layout transform shape"));
                }
                let flipped = matches!(self, Self::FlippedTransposed { .. });
                let stored = values.to_vec();
                for row in 0..rows {
                    // Stored row `c` holds canonical column `c`, rows reversed when flipped.
                    let source_column = if flipped { rows - 1 - row } else { row };
                    for column in 0..columns {
                        values[row * columns + column] = stored[column * rows + source_column];
                    }
                }
            }
        }
        Ok(())
    }
}
