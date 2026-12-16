//! Serializable keys, choices, protocols, and validation rules for encoder kernel autotuning.
use crate::tuning::MIN_REPS;
use crate::tuning::search::{self, Protocol, Record};
use infer_cuda_kernels::contract::catalog::ENCODER_ATTENTION_CUTLASS;
use infer_cuda_kernels::contract::{
    ENCODER_ATTN_BR, ENCODER_MAX_HEAD_DIM, EncoderAttentionChoice, EncoderAttentionKernel,
    EncoderAttentionTile, EncoderBlockThreads, EncoderNormVariant, EncoderQkvVariant,
    EncoderVisionRopeWarps,
};
use infer_ir::kernel_catalog::AttentionGeometry;
use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

/// Shared tuning table section name for all packed bidirectional encoder kernels.
pub const FAMILY: &str = "encoder_ops";
/// Bump whenever verification contract, fixture sizes, or candidate semantics change.
pub const SCHEMA: &str = "encoder-ops-v2:bf16-io-f32acc:cold-warm-ab-ba:per-choice-verify";
/// Maximum allowed BF16 output deviation against the baseline for a candidate that changes the
/// reduction order: the norm variants, and attention from a different library.
pub const INEXACT_MAX_ERROR: f64 = 0.02;
/// Supported vision attention head dimension.
const HEAD_DIM_64: usize = 64;
/// Supported sliding attention head dimension.
const HEAD_DIM_256: usize = 256;
/// Supported full attention head dimension.
const HEAD_DIM_512: usize = 512;

/// Serializable attention selection matching [`EncoderAttentionChoice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AttentionChoice {
    Wide,
    Compact,
    CutlassWide,
    CutlassCompact,
}

impl AttentionChoice {
    /// Whether this choice reproduces the native output bits; another library's reduction
    /// order is verified within the inexact tolerance instead.
    #[must_use]
    pub const fn exact(self) -> bool {
        matches!(self, Self::Wide | Self::Compact)
    }
}

impl From<AttentionChoice> for EncoderAttentionChoice {
    fn from(choice: AttentionChoice) -> Self {
        let (kernel, tile) = match choice {
            AttentionChoice::Wide => (EncoderAttentionKernel::Native, EncoderAttentionTile::Wide),
            AttentionChoice::Compact => (
                EncoderAttentionKernel::Native,
                EncoderAttentionTile::Compact,
            ),
            AttentionChoice::CutlassWide => (
                EncoderAttentionKernel::CutlassFmha,
                EncoderAttentionTile::Wide,
            ),
            AttentionChoice::CutlassCompact => (
                EncoderAttentionKernel::CutlassFmha,
                EncoderAttentionTile::Compact,
            ),
        };
        Self { kernel, tile }
    }
}

/// Whether the CUTLASS attention cell's declared geometry accepts this attention shape.
#[must_use]
pub fn cutlass_accepts(q_heads: usize, kv_heads: usize, head_dim: usize, window: usize) -> bool {
    ENCODER_ATTENTION_CUTLASS
        .geometry()
        .accepts(&AttentionGeometry {
            query_heads: q_heads,
            kv_heads,
            head_dim,
            lanes: ENCODER_ATTN_BR,
            page_tokens: None,
            window: NonZeroUsize::new(window),
        })
}

/// Serializable fused-norm selection matching [`EncoderNormVariant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum NormChoice {
    Block256,
    Block128Vec,
    Paired256Vec,
}

impl From<NormChoice> for EncoderNormVariant {
    fn from(choice: NormChoice) -> Self {
        match choice {
            NormChoice::Block256 => Self::Block256,
            NormChoice::Block128Vec => Self::Block128Vec,
            NormChoice::Paired256Vec => Self::Paired256Vec,
        }
    }
}

/// Serializable fused text QKV norm + `RoPE` selection matching [`EncoderQkvVariant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QkvChoice {
    RowBlock,
    HeadBlock,
}

impl From<QkvChoice> for EncoderQkvVariant {
    fn from(choice: QkvChoice) -> Self {
        match choice {
            QkvChoice::RowBlock => Self::RowBlock,
            QkvChoice::HeadBlock => Self::HeadBlock,
        }
    }
}

/// Serializable vision 2D `RoPE` warp-packing selection matching [`EncoderVisionRopeWarps`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum VisionRopeChoice {
    Warps1,
    Warps4,
    Warps8,
}

impl From<VisionRopeChoice> for EncoderVisionRopeWarps {
    fn from(choice: VisionRopeChoice) -> Self {
        match choice {
            VisionRopeChoice::Warps1 => Self::Warps1,
            VisionRopeChoice::Warps4 => Self::Warps4,
            VisionRopeChoice::Warps8 => Self::Warps8,
        }
    }
}

/// Serializable 1D elementwise/pooling block width matching [`EncoderBlockThreads`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BlockChoice {
    Threads128,
    Threads256,
    Threads512,
}

impl From<BlockChoice> for EncoderBlockThreads {
    fn from(choice: BlockChoice) -> Self {
        match choice {
            BlockChoice::Threads128 => Self::Threads128,
            BlockChoice::Threads256 => Self::Threads256,
            BlockChoice::Threads512 => Self::Threads512,
        }
    }
}

/// One hardware-selectable choice across any encoder kernel family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Choice {
    Attention(AttentionChoice),
    Norm(NormChoice),
    Qkv(QkvChoice),
    VisionRope(VisionRopeChoice),
    Block(BlockChoice),
}

impl Choice {
    /// Whether this choice must reproduce the baseline's output bits. The norm variants change
    /// the reduction order, as does attention from another library.
    #[must_use]
    pub const fn exact(self) -> bool {
        match self {
            Self::Attention(choice) => choice.exact(),
            Self::Norm(_) => false,
            Self::Qkv(_) | Self::VisionRope(_) | Self::Block(_) => true,
        }
    }
}

/// Concrete encoder operator family and model-derived geometry tuned on the live GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Shape {
    /// `cutlass` records whether the CUTLASS cell runs on the device and accepts this geometry,
    /// so its tiles join the candidates; set it through [`Shape::admit_cutlass`].
    Attention {
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
        cutlass: bool,
    },
    RmsNorm {
        dim: usize,
    },
    PostNormResidual {
        dim: usize,
    },
    PostNormResRmsNorm {
        dim: usize,
    },
    QkvNormRope {
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    },
    VisionQkvRope2d {
        heads: usize,
        head_dim: usize,
    },
    GeluTanhMul {
        inter: usize,
    },
    PleGateMul {
        num_layers: usize,
        hidden: usize,
    },
    EmbedScale {
        hidden: usize,
    },
    Pool {
        hidden: usize,
    },
    VisionAddPos {
        hidden: usize,
    },
    ScatterRows {
        hidden: usize,
    },
}

impl Shape {
    /// An attention shape with only the native candidates.
    #[must_use]
    pub const fn attention(
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: usize,
    ) -> Self {
        Self::Attention {
            q_heads,
            kv_heads,
            head_dim,
            window,
            cutlass: false,
        }
    }

    /// This shape with the CUTLASS candidates when `runs` (the cell runs on the device) and the
    /// cell's geometry accepts it; other shapes are unchanged.
    #[must_use]
    pub fn admit_cutlass(self, runs: bool) -> Self {
        match self {
            Self::Attention {
                q_heads,
                kv_heads,
                head_dim,
                window,
                ..
            } => Self::Attention {
                q_heads,
                kv_heads,
                head_dim,
                window,
                cutlass: runs && cutlass_accepts(q_heads, kv_heads, head_dim, window),
            },
            other => other,
        }
    }

    /// Whether this shape is well-formed and supported by the encoder kernels.
    #[must_use]
    pub fn valid(self) -> bool {
        match self {
            Self::Attention {
                q_heads,
                kv_heads,
                head_dim,
                window,
                cutlass,
            } => {
                q_heads > 0
                    && kv_heads > 0
                    && q_heads.is_multiple_of(kv_heads)
                    && matches!(head_dim, HEAD_DIM_64 | HEAD_DIM_256 | HEAD_DIM_512)
                    && (!cutlass || cutlass_accepts(q_heads, kv_heads, head_dim, window))
            }
            Self::RmsNorm { dim }
            | Self::PostNormResidual { dim }
            | Self::PostNormResRmsNorm { dim } => dim > 0,
            Self::QkvNormRope {
                q_heads,
                kv_heads,
                head_dim,
            } => {
                q_heads > 0
                    && kv_heads > 0
                    && head_dim > 0
                    && head_dim <= ENCODER_MAX_HEAD_DIM
                    && head_dim.is_multiple_of(2)
            }
            Self::VisionQkvRope2d { heads, head_dim } => heads > 0 && head_dim == HEAD_DIM_64,
            Self::GeluTanhMul { inter } => inter > 0,
            Self::PleGateMul { num_layers, hidden } => num_layers > 0 && hidden > 0,
            Self::EmbedScale { hidden }
            | Self::Pool { hidden }
            | Self::VisionAddPos { hidden }
            | Self::ScatterRows { hidden } => hidden > 0,
        }
    }

    /// Whether this shape's evidence records a measured deviation: its candidates include one
    /// that changes the reduction order (a norm variant, or attention from another library).
    #[must_use]
    pub fn uses_tolerance(self) -> bool {
        self.protocol()
            .candidates
            .iter()
            .any(|&choice| !choice.exact())
    }

    /// Baseline choice used unmeasured and when `--no-autotune` has no cached record.
    #[must_use]
    pub const fn baseline(self) -> Choice {
        match self {
            Self::Attention { .. } => Choice::Attention(AttentionChoice::Wide),
            Self::RmsNorm { .. }
            | Self::PostNormResidual { .. }
            | Self::PostNormResRmsNorm { .. } => Choice::Norm(NormChoice::Block256),
            Self::QkvNormRope { .. } => Choice::Qkv(QkvChoice::RowBlock),
            Self::VisionQkvRope2d { .. } => Choice::VisionRope(VisionRopeChoice::Warps1),
            Self::GeluTanhMul { .. }
            | Self::PleGateMul { .. }
            | Self::EmbedScale { .. }
            | Self::Pool { .. }
            | Self::VisionAddPos { .. }
            | Self::ScatterRows { .. } => Choice::Block(BlockChoice::Threads256),
        }
    }

    /// Complete baseline + candidate search protocol for this shape.
    #[must_use]
    pub(crate) fn protocol(self) -> Protocol<Choice> {
        let candidates = match self {
            Self::Attention { cutlass, .. } => {
                let mut candidates = vec![Choice::Attention(AttentionChoice::Compact)];
                if cutlass {
                    candidates.extend([
                        Choice::Attention(AttentionChoice::CutlassWide),
                        Choice::Attention(AttentionChoice::CutlassCompact),
                    ]);
                }
                candidates
            }
            Self::RmsNorm { .. }
            | Self::PostNormResidual { .. }
            | Self::PostNormResRmsNorm { .. } => vec![
                Choice::Norm(NormChoice::Block128Vec),
                Choice::Norm(NormChoice::Paired256Vec),
            ],
            Self::QkvNormRope { .. } => vec![Choice::Qkv(QkvChoice::HeadBlock)],
            Self::VisionQkvRope2d { .. } => vec![
                Choice::VisionRope(VisionRopeChoice::Warps4),
                Choice::VisionRope(VisionRopeChoice::Warps8),
            ],
            Self::GeluTanhMul { .. }
            | Self::PleGateMul { .. }
            | Self::EmbedScale { .. }
            | Self::Pool { .. }
            | Self::VisionAddPos { .. }
            | Self::ScatterRows { .. } => vec![
                Choice::Block(BlockChoice::Threads128),
                Choice::Block(BlockChoice::Threads512),
            ],
        };
        Protocol {
            baseline: self.baseline(),
            candidates,
        }
    }

    /// Whether `choice` belongs to this shape's legal protocol space.
    #[must_use]
    pub fn allows(self, choice: Choice) -> bool {
        let protocol = self.protocol();
        choice == protocol.baseline || protocol.candidates.contains(&choice)
    }
}

/// Complete machine, driver, PTX digest, and operator geometry key for cached evidence.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key {
    pub hardware: String,
    pub driver_version: u32,
    pub driver_build: Option<String>,
    pub kernel_fingerprint: String,
    pub shape: Shape,
}

/// One candidate measured against the baseline, cold and warm, in a recorded arm order.
pub type Trial = search::Trial<Choice>;
/// Persisted evidence record stored in the shared tuning table under [`FAMILY`].
pub type Entry = Record<Key, Choice>;

impl Entry {
    /// Whether this record holds complete, uncorrupted evidence for its shape and key.
    #[must_use]
    pub fn valid(&self) -> bool {
        let protocol = self.key.shape.protocol();
        let numeric_ok = if self.key.shape.uses_tolerance() {
            self.evidence.within(INEXACT_MAX_ERROR)
        } else {
            self.evidence.max_error.is_none()
        };
        self.key.shape.valid()
            && !self.key.hardware.is_empty()
            && !self.key.kernel_fingerprint.is_empty()
            && self.key.driver_build.as_ref().is_none_or(|s| !s.is_empty())
            && self.evidence.sampled(MIN_REPS)
            && numeric_ok
            && self
                .evidence
                .valid(&protocol, |choice| self.key.shape.allows(choice))
    }
}
