//! One lowering for every recurrent node. The node's recurrence, the capture mode and what the
//! prompt workspace prepared decide what records before anything does, so per-lane decode, the
//! pooled replay and token-chunk prefill cannot drift apart: each passes its mode and records
//! the decision.

use crate::constants::CONV_KERNEL_SIZE;
use crate::device::device_error as error;
use infer_core::Result;
use infer_ir::TensorOp;
use infer_kernel_api::abi::NodeArgs;

/// Channels the prompt convolution loads at once; other widths record one step per row.
const CONV_CHANNEL_WORD: usize = 4;

/// The geometry of a gated delta recurrence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) struct Delta {
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Adjacent value heads that share a key head, as the weights' value-head order lays them out.
    pub key_run: usize,
}

impl Delta {
    /// Square power-of-two heads, with whole groups of value heads per key head: what every
    /// resident delta kernel addresses.
    pub(super) const fn supported(self) -> bool {
        self.key_dim == self.value_dim
            && self.key_dim.is_power_of_two()
            && self.key_heads > 0
            && self.value_heads.is_multiple_of(self.key_heads)
    }
}

/// A recurrent node's operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Recurrence {
    /// A causal depthwise convolution over `channels` with the resident kernel width.
    Conv {
        channels: usize,
    },
    Delta(Delta),
}

impl Recurrence {
    /// The recurrence `op` describes, or `None` for any other operation.
    /// # Errors
    /// A convolution width or delta geometry no resident kernel addresses.
    pub(in crate::resident) fn of(op: &TensorOp) -> Result<Option<Self>> {
        match *op {
            TensorOp::Conv { channels, kernel } => {
                if kernel != CONV_KERNEL_SIZE {
                    return Err(error("resident convolution width"));
                }
                Ok(Some(Self::Conv { channels }))
            }
            TensorOp::Delta {
                key_heads,
                value_heads,
                key_dim,
                value_dim,
                value_order,
            } => {
                let delta = Delta {
                    key_heads,
                    value_heads,
                    key_dim,
                    value_dim,
                    key_run: value_order.key_run(key_heads, value_heads),
                };
                if !delta.supported() {
                    return Err(error("resident delta dimensions"));
                }
                Ok(Some(Self::Delta(delta)))
            }
            _ => Ok(None),
        }
    }

    /// The recurrence `args` describes, or `None` for any other operation.
    /// # Errors
    /// A convolution width or delta geometry no resident kernel addresses.
    pub(in crate::resident) fn from_args(args: &NodeArgs) -> Result<Option<Self>> {
        match args {
            NodeArgs::Conv(conv) => {
                if conv.taps as usize != CONV_KERNEL_SIZE {
                    return Err(error("resident convolution width"));
                }
                Ok(Some(Self::Conv {
                    channels: conv.channels as usize,
                }))
            }
            NodeArgs::Delta(delta) => {
                let delta = Delta {
                    key_heads: delta.key_heads as usize,
                    value_heads: delta.value_heads as usize,
                    key_dim: delta.key_dim as usize,
                    value_dim: delta.value_dim as usize,
                    key_run: delta.key_run as usize,
                };
                if !delta.supported() {
                    return Err(error("resident delta dimensions"));
                }
                Ok(Some(Self::Delta(delta)))
            }
            _ => Ok(None),
        }
    }
}

/// The per-row recurrence internal tests compare a chunk against.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) enum Pinned {
    /// The measured lowering.
    #[default]
    No,
    /// Every recurrence records per row.
    Rows,
    /// The delta records per row; the convolution keeps its chunked kernel.
    RowsDelta,
}

/// What the prompt workspace prepared for one recurrent node of a `lanes`-row chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::resident) struct Chunk {
    pub lanes: usize,
    /// The node's projected inputs are activations, not constants.
    pub dynamic: bool,
    /// Head-major scratch exists for this delta's value geometry.
    pub scratch: bool,
    /// The WY chunk path is preferred, so only nodes with a tuned block take it.
    pub prefer_wy: bool,
    /// The tuned or ordered value block of this delta, if any.
    pub wy_block: Option<usize>,
    /// Internal tests pin the per-row recurrence.
    pub pinned: Pinned,
}

/// How a capture mode presents a recurrent node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Mode {
    /// One lane's row against its own state.
    Lane,
    /// The pooled graph over state roots, so one replay advances every busy lane.
    Pooled,
    /// A prompt chunk.
    Prompt(Chunk),
}

/// The value-column block of a chunked delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Block {
    /// A measured or ordered block width.
    Fixed(usize),
    /// The per-lane path's value split.
    Split,
}

/// What records one recurrent node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Lowering {
    /// One lane's step.
    Step,
    /// One launch over every lane's pooled state.
    Lanes,
    /// The convolution over a prompt chunk's rows.
    ConvPrefill,
    /// The delta over a prompt chunk with state held across rows. `wy` takes the chunked WY
    /// form.
    Chunked { block: Block, wy: bool },
    /// Each prompt row records its own step.
    Rows,
}

/// Lower `recurrence` captured in `mode`.
pub(in crate::resident) fn lower(recurrence: Recurrence, mode: Mode) -> Lowering {
    match (mode, recurrence) {
        (Mode::Lane, _) => Lowering::Step,
        (Mode::Pooled, _) => Lowering::Lanes,
        (Mode::Prompt(chunk), _) if chunk.pinned == Pinned::Rows || !chunk.dynamic => {
            Lowering::Rows
        }
        (Mode::Prompt(_), Recurrence::Conv { channels }) => {
            if channels.is_multiple_of(CONV_CHANNEL_WORD) {
                Lowering::ConvPrefill
            } else {
                Lowering::Rows
            }
        }
        (Mode::Prompt(chunk), Recurrence::Delta(delta)) => {
            if chunk.pinned == Pinned::RowsDelta
                || !chunk.scratch
                || (chunk.prefer_wy && chunk.wy_block.is_none())
            {
                return Lowering::Rows;
            }
            // The measured ordered path splits independent value columns without changing sums.
            // Other shapes use their existing qualified block policy.
            let ordered = delta.key_dim == ORDERED_DIM && ordered_width(chunk.lanes);
            let block = if ordered {
                Block::Fixed(ORDERED_BLOCK)
            } else {
                chunk.wy_block.map_or(Block::Split, Block::Fixed)
            };
            Lowering::Chunked {
                block,
                wy: chunk.wy_block.is_some(),
            }
        }
    }
}

/// Tokens per chunk.
pub(super) const CHUNK: usize = 64;

/// Key/value dimension whose scalar F32 reduction trees are preserved.
pub(super) const ORDERED_DIM: usize = 128;

/// Independent value columns per CTA, selected by paired CUDA event measurements.
pub(super) const ORDERED_BLOCK: usize = 16;

/// Whether a prompt graph of `lanes` rows runs the recurrence in whole chunks. Chunks do not
/// depend on how many follow, so every multiple of the chunk computes the same states.
pub const fn ordered_width(lanes: usize) -> bool {
    lanes > 0 && lanes.is_multiple_of(CHUNK)
}
