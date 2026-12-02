//! MLX affine group quantization and its backend-neutral geometry.
//!
//! A row of `columns` values is split into groups of `group` consecutive values; each group stores
//! one scale and one bias, and each value an unsigned `bits`-wide code packed little-endian into
//! 32-bit words. A value is `scale * code + bias`.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Bits in one packed code word.
const WORD_BITS: u32 = 32;

/// One supported (`bits`, `group`) combination of MLX affine quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct AffineFormat {
    bits: u32,
    group: u32,
}

impl AffineFormat {
    /// Every combination a backend may execute, in code order. Code widths that do not divide a
    /// 32-bit word (3, 5, 6) pack across words and are not supported.
    pub const ALL: [Self; 6] = [
        Self { bits: 4, group: 32 },
        Self { bits: 4, group: 64 },
        Self {
            bits: 4,
            group: 128,
        },
        Self { bits: 8, group: 32 },
        Self { bits: 8, group: 64 },
        Self {
            bits: 8,
            group: 128,
        },
    ];

    /// The format for a checkpoint's declared code width and group size.
    ///
    /// # Errors
    /// Rejects a combination outside [`Self::ALL`].
    pub fn new(bits: u32, group: u32) -> Result<Self> {
        Self::ALL
            .into_iter()
            .find(|format| format.bits == bits && format.group == group)
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "MLX affine quantization with {bits}-bit codes in groups of {group}"
                ))
            })
    }

    /// Code width in bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.bits
    }

    /// Values sharing one scale and bias.
    #[must_use]
    pub const fn group(self) -> u32 {
        self.group
    }

    /// Codes packed in one 32-bit word.
    #[must_use]
    pub const fn codes_per_word(self) -> u32 {
        WORD_BITS / self.bits
    }

    /// Stable label used in errors, diagnostics and kernel names.
    #[must_use]
    pub fn label(self) -> String {
        format!("affine{}g{}", self.bits, self.group)
    }
}
