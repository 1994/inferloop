//! Tiles of the routed-expert kernels that read raw GGML blocks (`raw_tile.cuh`).
use super::plan::ExpertPlan;
use infer_ir::{GROUPED_INT_SPAN, GroupedIntFormat};

/// Pairs of the narrow and of the wide tile (`BM`).
const FEW_PAIRS: usize = 16;
const MANY_PAIRS: usize = 32;
/// Values of one block of the formats without super-blocks.
const BLOCK: usize = 32;
/// Stored bytes of one block of each format.
const Q8_0_BYTES: usize = 34;
const IQ4_NL_BYTES: usize = 18;
const Q4_K_BYTES: usize = 144;
const Q5_K_BYTES: usize = 176;
const Q6_K_BYTES: usize = 210;
const IQ4_XS_BYTES: usize = 136;
/// Columns of one reduction step (`RAW_STEP`).
const STEP_COLUMNS: usize = 64;
/// Most experts the route sort counts (`PROMPT_MAX_EXPERTS`).
const MAX_EXPERTS: usize = 512;
/// Most pairs or tiles the route sort packs into its 16-bit indices.
const MAX_SORTED: usize = (1 << 15) - 1;
/// Mean pairs per expert from which most wide tiles are at least half full; below it, they would
/// spend their products on padding.
const WIDE_MEAN_PAIRS: usize = 8;
/// Experts per routed pair from which the pairs run one warp per output: so few of them meet in an
/// expert that a tile would decode each weight for one pair and spend its products on padding. On
/// RTX 5090, 32 pairs over 256 experts took 40 us there and 58 us in tiles; 128 pairs of real routes,
/// which repeat experts, took as long in either.
const ROW_EXPERTS_PER_PAIR: usize = 3;

/// The compiled tile of one batch: the pairs of one expert and the outputs a block computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawExpertTile {
    /// Sixteen pairs, for batches whose experts see few pairs each.
    Few,
    /// Thirty-two pairs, for prompt chunks.
    Many,
}

impl RawExpertTile {
    /// Routed pairs one block takes.
    #[must_use]
    pub const fn pairs(self) -> usize {
        match self {
            Self::Few => FEW_PAIRS,
            Self::Many => MANY_PAIRS,
        }
    }

    /// Outputs of `matrices` fused projections (one or two) one block computes; it splits the
    /// weight rows it reads among them.
    #[must_use]
    pub const fn outputs(self, matrices: usize) -> usize {
        self.pairs() * 2 / matrices
    }
}

/// How the kernels take one batch of routed tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawExpertForm {
    /// One warp per output reading its routes directly, for the few pairs of a small batch.
    Rows,
    /// Tensor-core tiles of pairs that share an expert, over a sorted route table.
    Tiles {
        /// Block shape.
        tile: RawExpertTile,
        /// Upper bound on the tiles.
        max_tiles: usize,
        /// Elements of the route table at the front of scratch.
        table: usize,
    },
}

/// One container block of a raw bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawExpertBlock {
    /// Consecutive row values it holds.
    pub values: usize,
    /// Stored bytes.
    pub bytes: usize,
}

/// The block of `format` when the raw-block expert kernels are compiled for it.
#[must_use]
pub const fn raw_expert_block(format: GroupedIntFormat) -> Option<RawExpertBlock> {
    let (values, bytes) = match format {
        GroupedIntFormat::Q8_0 => (BLOCK, Q8_0_BYTES),
        GroupedIntFormat::Iq4Nl => (BLOCK, IQ4_NL_BYTES),
        GroupedIntFormat::Q4K => (GROUPED_INT_SPAN, Q4_K_BYTES),
        GroupedIntFormat::Q5K => (GROUPED_INT_SPAN, Q5_K_BYTES),
        GroupedIntFormat::Q6K => (GROUPED_INT_SPAN, Q6_K_BYTES),
        GroupedIntFormat::Iq4Xs => (GROUPED_INT_SPAN, IQ4_XS_BYTES),
        _ => return None,
    };
    Some(RawExpertBlock { values, bytes })
}

impl ExpertPlan {
    /// The kernels for `tokens` routed tokens over a raw bank of `format`, or `None` when none
    /// takes the shape or `scratch_elements` of F32 scratch cannot hold the sorted route table.
    #[must_use]
    pub fn raw_form(
        &self,
        format: GroupedIntFormat,
        tokens: usize,
        scratch_elements: usize,
    ) -> Option<RawExpertForm> {
        let pairs = tokens.checked_mul(self.active)?;
        if pairs == 0
            || pairs > MAX_SORTED
            || self.rows == 0
            || self.input == 0
            || self.experts == 0
            || self.experts > MAX_EXPERTS
            || !self
                .input
                .is_multiple_of(raw_expert_block(format)?.values.max(STEP_COLUMNS))
        {
            return None;
        }
        if pairs.checked_mul(ROW_EXPERTS_PER_PAIR)? <= self.experts {
            return Some(RawExpertForm::Rows);
        }
        let tile = if pairs >= self.experts.checked_mul(WIDE_MEAN_PAIRS)? {
            RawExpertTile::Many
        } else {
            RawExpertTile::Few
        };
        // No tile is empty, and an expert pads at most one.
        let max_tiles = pairs.min(pairs.div_ceil(tile.pairs()) + self.experts);
        let table = 2 + self.experts + 2 * max_tiles + pairs;
        (table <= scratch_elements).then_some(RawExpertForm::Tiles {
            tile,
            max_tiles,
            table,
        })
    }
}
