//! Grouped integer weight contracts.
//!
//! Every [`GroupedIntFormat`] shares one tile-major layout: rows are tiled by
//! [`GROUPED_INT_TILE_ROWS`], and each 256-value span of a tile stores its codes and the terms of
//! its groups in a [`TermForm`]; a [`CodePacking::NibbleHigh`] matrix stores the bits above the
//! nibbles in a second plane after the whole matrix's nibbles. Formats differ only in
//! [`CodePacking`] and their [`infer_ir::CodeOffset`], so the host packer and the kernels branch
//! on those two properties, never on a format name.
use crate::contract::buffer::Buffer;
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::{CodeOffset, GROUPED_INT_SPAN, GroupedIntFormat};

/// Output rows one grouped-int tile covers.
pub const GROUPED_INT_TILE_ROWS: usize = 16;
/// Activation rows one grouped-int rows-kernel CTA multiplies per decoded weight tile. On the
/// RTX 5090, 64 and 128 rows ran 1.4-3x slower over 128-2048 rows and 16 rows slower still.
pub const GROUPED_INT_GEMM_ROWS: usize = 32;
/// Widest code a nibble packing holds.
const NIBBLE_BITS: u32 = 4;
/// Width of a byte-per-code packing.
const BYTE_BITS: u32 = 8;
/// Code bits one device byte holds.
const BYTE_WIDTH: usize = 8;
/// Values one nibble-packed 64-value group holds in each of its 32 code bytes.
pub const NIBBLE_PAIR_STRIDE: usize = 32;

/// How codes occupy device bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CodePacking {
    /// Two codes per byte: lane `l` of each 64-value group holds value `l` in the low nibble and
    /// value `l + 32` in the high nibble.
    Nibble,
    /// The low four bits of every code as in [`Self::Nibble`], and the `high_bits` above them in
    /// a plane after the whole matrix's nibbles. Each 256-value span of a tile holds
    /// `[32 * high_bits, 4]` little-endian `u32` words: with `slots = 8 / high_bits`, bit
    /// `4 * high_bits * k + high_bits * b + i` of word `(j, w)` is bit `4 + i` of value
    /// `32 * high_bits * k + j` in row `4w + b`.
    NibbleHigh {
        /// Code bits above the nibble: 1 or 2.
        high_bits: u32,
    },
    /// One code per byte.
    Byte,
}

impl CodePacking {
    /// The packing the kernels use for `format`.
    #[must_use]
    pub const fn of(format: GroupedIntFormat) -> Self {
        let bits = format.code_bits();
        if bits <= NIBBLE_BITS {
            Self::Nibble
        } else if bits < BYTE_BITS {
            Self::NibbleHigh {
                high_bits: bits - NIBBLE_BITS,
            }
        } else {
            Self::Byte
        }
    }

    /// Device bits of one code.
    #[must_use]
    pub const fn code_bits(self) -> usize {
        match self {
            Self::Nibble => NIBBLE_BITS as usize,
            Self::NibbleHigh { high_bits } => (NIBBLE_BITS + high_bits) as usize,
            Self::Byte => BYTE_BITS as usize,
        }
    }

    /// Code bytes of `values` codes; `values` is a whole number of spans.
    #[must_use]
    pub const fn code_bytes(self, values: usize) -> usize {
        values / BYTE_WIDTH * self.code_bits()
    }

    /// Codes in `bytes` code bytes; the inverse of [`Self::code_bytes`].
    #[must_use]
    pub const fn code_values(self, bytes: usize) -> usize {
        bytes * BYTE_WIDTH / self.code_bits()
    }

    /// Bytes of the nibble plane that leads the codes of `values` values, when the packing splits
    /// its codes into two planes.
    #[must_use]
    pub const fn nibble_plane(self, values: usize) -> Option<usize> {
        match self {
            Self::NibbleHigh { .. } => Some(values / 2),
            Self::Nibble | Self::Byte => None,
        }
    }
}

/// How the per-group terms of a matrix occupy device memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TermForm {
    /// One F32 factor per group and row, and one F32 bias when the format has them.
    Values,
    /// The stored form of a super-block format. Each 256-value span of a tile holds the F16 base
    /// of its 16 rows, followed by their byte multipliers group by group; a biased format holds
    /// pairs of both, the factor's first. A decoded term is the exact F32 product, so both forms
    /// give the same weights, and this one takes a third to a quarter of the bytes.
    Scaled,
}

impl TermForm {
    /// The smallest form that holds the terms of `format` exactly.
    #[must_use]
    pub const fn smallest(format: GroupedIntFormat) -> Self {
        match format {
            GroupedIntFormat::Q4K | GroupedIntFormat::Q5K | GroupedIntFormat::Q6K => Self::Scaled,
            _ => Self::Values,
        }
    }
}

/// Bytes one row stores per group and per span of a [`TermForm::Scaled`] matrix, for one term.
const MULTIPLIER_BYTES: usize = 1;
const BASE_BYTES: usize = size_of::<u16>();

/// Bytes of the bases and of a whole tile span of a [`TermForm::Scaled`] matrix of `format`.
#[must_use]
pub const fn scaled_span_bytes(format: GroupedIntFormat) -> (usize, usize) {
    let terms = if format.has_biases() { 2 } else { 1 };
    let bases = GROUPED_INT_TILE_ROWS * terms * BASE_BYTES;
    let multipliers = format.span_groups() * GROUPED_INT_TILE_ROWS * terms * MULTIPLIER_BYTES;
    (bases, bases + multipliers)
}

/// Values per term group of the kinds compiled with two high bits, and of all other kinds.
const HIGH_TWO_GROUP: usize = 16;
const WIDE_GROUP: usize = 32;

/// The packing, offset and [`TermForm`] combinations the hand-written kernels are compiled for. Their order
/// indexes entry tables and is the segment kinds of `gemv_grouped.cuh`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum GroupedIntKind {
    /// Nibbles with a zero point.
    NibbleZero,
    /// Nibbles with a bias per group.
    NibbleBias,
    /// Five-bit codes with a zero point.
    HighOneZero,
    /// Five-bit codes with a bias per group.
    HighOneBias,
    /// Six-bit codes with a zero point, in 16-value groups.
    HighTwoZero,
    /// Byte codes with a zero point.
    ByteZero,
    /// Nibbles with scaled factors and biases.
    NibbleScaled,
    /// Five-bit codes with scaled factors and biases.
    HighOneScaled,
    /// Six-bit codes with a zero point and scaled factors, in 16-value groups.
    HighTwoScaled,
}

impl GroupedIntKind {
    /// Number of kinds.
    pub const COUNT: usize = 9;

    /// The kind that reads `format` with its terms in `form`, when one is compiled for its packing,
    /// offset and group.
    #[must_use]
    pub const fn of(format: GroupedIntFormat, form: TermForm) -> Option<Self> {
        let bias = matches!(format.offset(), CodeOffset::Bias);
        let packing = CodePacking::of(format);
        let group = match packing {
            CodePacking::NibbleHigh { high_bits: 2 } => HIGH_TWO_GROUP,
            _ => WIDE_GROUP,
        };
        if format.group_values() != group {
            return None;
        }
        match (form, packing, bias) {
            (TermForm::Values, CodePacking::Nibble, false) => Some(Self::NibbleZero),
            (TermForm::Values, CodePacking::Nibble, true) => Some(Self::NibbleBias),
            (TermForm::Values, CodePacking::NibbleHigh { high_bits: 1 }, false) => {
                Some(Self::HighOneZero)
            }
            (TermForm::Values, CodePacking::NibbleHigh { high_bits: 1 }, true) => {
                Some(Self::HighOneBias)
            }
            (TermForm::Values, CodePacking::NibbleHigh { high_bits: 2 }, false) => {
                Some(Self::HighTwoZero)
            }
            (TermForm::Values, CodePacking::Byte, false) => Some(Self::ByteZero),
            (TermForm::Scaled, CodePacking::Nibble, true) => Some(Self::NibbleScaled),
            (TermForm::Scaled, CodePacking::NibbleHigh { high_bits: 1 }, true) => {
                Some(Self::HighOneScaled)
            }
            (TermForm::Scaled, CodePacking::NibbleHigh { high_bits: 2 }, false) => {
                Some(Self::HighTwoScaled)
            }
            _ => None,
        }
    }
}

/// Element counts of one grouped-int matrix in the tile-major layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedIntLayout {
    /// Code bytes.
    pub codes: usize,
    /// Factors, and biases when the format has them, of [`TermForm::Values`].
    pub terms: usize,
    /// Term bytes of [`TermForm::Scaled`].
    pub scaled: usize,
}

impl GroupedIntLayout {
    /// The layout of an `[outputs, columns]` matrix.
    /// # Errors
    /// Rejects outputs that do not fill whole tiles, columns that are not whole spans, or sizes
    /// that overflow.
    pub fn new(format: GroupedIntFormat, outputs: usize, columns: usize) -> Result<Self> {
        if outputs == 0
            || columns == 0
            || !outputs.is_multiple_of(GROUPED_INT_TILE_ROWS)
            || !columns.is_multiple_of(GROUPED_INT_SPAN)
        {
            return Err(Error::unsupported(format!(
                "{} matrix [{outputs}, {columns}] needs {GROUPED_INT_TILE_ROWS}-row tiles and \
                 {GROUPED_INT_SPAN}-value spans",
                format.label()
            )));
        }
        let values = outputs
            .checked_mul(columns)
            .ok_or_else(|| Error::invalid("grouped-int matrix size overflow"))?;
        Ok(Self {
            codes: CodePacking::of(format).code_bytes(values),
            terms: values / format.group_values(),
            scaled: values / (GROUPED_INT_SPAN * GROUPED_INT_TILE_ROWS)
                * scaled_span_bytes(format).1,
        })
    }
}

/// Geometry of one grouped-integer GEMV launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupedIntPlan {
    /// Output rows one CTA covers; currently 16.
    pub tile_rows: usize,
    /// Reduction length.
    pub columns: usize,
}

/// A grouped-integer matrix in the tile-major device layout.
#[derive(Clone, Copy, Debug)]
pub struct GroupedIntWeight<'a> {
    /// Block family; selects the packing and offset.
    pub format: GroupedIntFormat,
    /// Tile-major codes.
    pub codes: Buffer<'a, u8>,
    /// Tile-major per-group terms.
    pub terms: GroupedIntTerms<'a>,
}

/// The per-group terms of a [`GroupedIntWeight`], by [`TermForm`].
#[derive(Clone, Copy, Debug)]
pub enum GroupedIntTerms<'a> {
    Values {
        factors: Buffer<'a, f32>,
        /// Present exactly when the format has biases.
        biases: Option<Buffer<'a, f32>>,
    },
    Scaled(Buffer<'a, u8>),
}

impl<'a> GroupedIntTerms<'a> {
    /// The form these terms are in.
    #[must_use]
    pub const fn form(&self) -> TermForm {
        match self {
            Self::Values { .. } => TermForm::Values,
            Self::Scaled(_) => TermForm::Scaled,
        }
    }

    /// The factor and bias operands the kernels bind; scaled terms are all in the first.
    #[must_use]
    pub fn addresses(&self) -> (u64, Option<u64>) {
        match self {
            Self::Values { factors, biases } => (factors.address(), biases.map(Buffer::address)),
            Self::Scaled(terms) => (terms.address(), None),
        }
    }

    /// Whether every operand is aligned to `bytes`.
    #[must_use]
    pub fn aligned(&self, bytes: u64) -> bool {
        let (factors, biases) = self.addresses();
        factors.is_multiple_of(bytes) && biases.is_none_or(|biases| biases.is_multiple_of(bytes))
    }

    /// Whether the buffers hold exactly the terms of a matrix of `format` laid out as `layout`.
    #[must_use]
    pub fn fills(&self, format: GroupedIntFormat, layout: &GroupedIntLayout) -> bool {
        match self {
            Self::Values { factors, biases } => {
                factors.len() == layout.terms
                    && biases.map(Buffer::len) == format.has_biases().then_some(layout.terms)
            }
            Self::Scaled(terms) => terms.len() == layout.scaled,
        }
    }

    /// Keep the buffers alive as long as `recording`.
    pub fn retain(&self, recording: &Recording<'_>) {
        match self {
            Self::Values { factors, biases } => {
                recording.retain(*factors);
                if let Some(biases) = biases {
                    recording.retain(*biases);
                }
            }
            Self::Scaled(terms) => recording.retain(*terms),
        }
    }

    /// The factors and biases, for a kernel that reads [`TermForm::Values`] only.
    /// # Errors
    /// Rejects scaled terms.
    pub fn values(&self) -> Result<(Buffer<'a, f32>, Option<Buffer<'a, f32>>)> {
        match self {
            Self::Values { factors, biases } => Ok((*factors, *biases)),
            Self::Scaled(_) => Err(Error::unsupported(
                "this grouped-int kernel does not read scaled terms",
            )),
        }
    }
}

impl GroupedIntWeight<'_> {
    /// The hand-written kernels' kind for this matrix.
    #[must_use]
    pub const fn kind(&self) -> Option<GroupedIntKind> {
        GroupedIntKind::of(self.format, self.terms.form())
    }
}
