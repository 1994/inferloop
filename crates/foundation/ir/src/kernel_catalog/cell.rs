//! Static declaration of one kernel implementation: what it computes, under which numeric
//! contract and geometry, and what a device must provide to run it.
use super::scratch::ScratchFormula;
use crate::hardware::{ComputeCapability, KvCacheEncoding, VendorLib};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// Stable identity of one implementation, such as `gemm.fp8_block.native`.
///
/// Evidence, diagnostics and plan provenance name a cell by this id, so it never changes once
/// published; a changed implementation keeps its id and changes its artifact digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellId(&'static str);

impl CellId {
    #[must_use]
    pub const fn new(id: &'static str) -> Self {
        Self(id)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// Semantic operator group whose cells are interchangeable implementations, such as
/// `attention` or `projection`. Phase, contract and geometry tell its cells apart.
///
/// Families are shared across backends, like numeric profiles: a compiled program names the
/// family an operation selects from, so the set is fixed here rather than spelled by each
/// catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CellFamily(&'static str);

impl CellFamily {
    /// Dense and quantized linear projections.
    pub const PROJECTION: Self = Self("projection");
    /// Dense causal attention over the paged KV cache.
    pub const ATTENTION: Self = Self("attention");
    /// Block-sparse attention over selected KV blocks.
    pub const SPARSE_ATTENTION: Self = Self("sparse_attention");
    /// The fused draft-target input projection of a speculative draft.
    pub const DRAFT_FUSION: Self = Self("draft_fusion");
    /// Bidirectional encoder blocks.
    pub const ENCODER: Self = Self("encoder");
    /// Packed bidirectional attention of an encoder block.
    pub const ENCODER_ATTENTION: Self = Self("encoder_attention");
    /// Image decode-side preprocessing.
    pub const IMAGE_PREPROCESS: Self = Self("image_preprocess");
    /// Every family, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::PROJECTION,
        Self::ATTENTION,
        Self::SPARSE_ATTENTION,
        Self::DRAFT_FUSION,
        Self::ENCODER,
        Self::ENCODER_ATTENTION,
        Self::IMAGE_PREPROCESS,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }

    /// The family named `name`, if it is one.
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|family| family.0 == name)
    }
}

impl Serialize for CellFamily {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.0)
    }
}

impl<'de> Deserialize<'de> for CellFamily {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Self::parse(&name).ok_or_else(|| D::Error::custom(format!("unknown cell family {name}")))
    }
}

/// Where an implementation comes from. It is an attribute for diagnostics and provenance;
/// selection never branches on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelFramework {
    /// Project CUDA C++ compiled ahead of time into a multi-architecture fatbin.
    Aot,
    /// cuTile kernels compiled at load time.
    CuTile,
    /// NVIDIA cuBLAS.
    Cublas,
    /// NVIDIA cuBLASLt.
    CublasLt,
    /// `FlashInfer` kernels built into a project fatbin.
    FlashInfer,
    /// `FlashAttention` kernels built into a project fatbin.
    FlashAttention,
    /// `DeepGEMM` kernels built into a project fatbin.
    DeepGemm,
    /// CUTLASS kernels built into a project fatbin.
    Cutlass,
    /// Project Metal Shading Language kernels compiled at load time.
    Msl,
}

impl KernelFramework {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Aot => "aot",
            Self::CuTile => "cutile",
            Self::Cublas => "cublas",
            Self::CublasLt => "cublaslt",
            Self::FlashInfer => "flashinfer",
            Self::FlashAttention => "flash_attention",
            Self::DeepGemm => "deepgemm",
            Self::Cutlass => "cutlass",
            Self::Msl => "msl",
        }
    }
}

/// Execution phase a cell serves; one request path may use different cells per phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// Prompt rows of a prefill chunk.
    Prefill,
    /// One new row per sequence.
    Decode,
    /// Draft candidates checked by the target model.
    Verify,
    /// Draft model proposal steps.
    Draft,
    /// Bidirectional encoders such as a vision tower.
    Encoder,
}

impl Phase {
    /// Every phase, in declaration order.
    pub const ALL: [Self; 5] = [
        Self::Prefill,
        Self::Decode,
        Self::Verify,
        Self::Draft,
        Self::Encoder,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Prefill => "prefill",
            Self::Decode => "decode",
            Self::Verify => "verify",
            Self::Draft => "draft",
            Self::Encoder => "encoder",
        }
    }

    const fn bit(self) -> u8 {
        1 << self as u8
    }
}

/// The set of phases one cell covers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Phases(u8);

impl Phases {
    /// A cell that is correct in every phase.
    pub const ALL: Self = Self::of(&Phase::ALL);

    /// The phases listed in `phases`.
    #[must_use]
    pub const fn of(phases: &[Phase]) -> Self {
        let mut bits = 0;
        let mut index = 0;
        while index < phases.len() {
            bits |= phases[index].bit();
            index += 1;
        }
        Self(bits)
    }

    #[must_use]
    pub const fn contains(self, phase: Phase) -> bool {
        self.0 & phase.bit() != 0
    }

    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The covered phases in declaration order.
    pub fn iter(self) -> impl Iterator<Item = Phase> {
        Phase::ALL
            .into_iter()
            .filter(move |phase| self.contains(*phase))
    }
}

/// Values one dimension may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DimSet {
    /// Every value.
    Any,
    /// Exactly the listed values, the instantiations an implementation ships.
    OneOf(&'static [usize]),
    /// Every value up to and including the bound.
    UpTo(usize),
    /// Every value at or above the lower bound.
    AtLeast(usize),
    /// Every value inside the inclusive range `[min, max]`.
    Range { min: usize, max: usize },
    /// Every positive multiple of the step, such as whole query tiles.
    MultipleOf(usize),
}

impl DimSet {
    #[must_use]
    /// Whether the set holds `value`. Dimensions are positive, so no set holds zero.
    pub fn contains(self, value: usize) -> bool {
        value > 0
            && match self {
                Self::Any => true,
                Self::OneOf(values) => values.contains(&value),
                Self::UpTo(bound) => value <= bound,
                Self::AtLeast(bound) => value >= bound,
                Self::Range { min, max } => value >= min && value <= max,
                Self::MultipleOf(step) => value.is_multiple_of(step),
            }
    }

    /// Whether the set holds a positive value and only positive ones.
    fn well_formed(self) -> bool {
        match self {
            Self::OneOf(values) => !values.is_empty() && !values.contains(&0),
            Self::UpTo(bound) | Self::AtLeast(bound) | Self::MultipleOf(bound) => bound > 0,
            Self::Range { min, max } => min > 0 && min <= max,
            Self::Any => true,
        }
    }
}

/// Shapes a cell accepts. Launch geometry (tiles, grids) stays inside the implementation;
/// only facts that decide eligibility belong here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellGeometry {
    /// Attention query heads.
    pub query_heads: DimSet,
    /// Attention KV heads.
    pub kv_heads: DimSet,
    /// Query heads per KV head; a shape whose query heads are not a whole multiple of its KV
    /// heads is never accepted.
    pub query_group: DimSet,
    /// Attention head dimensions.
    pub head_dims: DimSet,
    /// Rows recorded per launch (attention lanes or projection input rows).
    pub lanes: DimSet,
    /// Projection output channels (`N`).
    pub outputs: DimSet,
    /// Projection logical input columns (`K`).
    pub columns: DimSet,
    /// KV cache page sizes, in tokens.
    pub page_tokens: DimSet,
    /// Whether the cell implements sliding-window masks; full attention is always accepted.
    pub sliding_window: bool,
}

impl CellGeometry {
    /// No geometric restriction.
    pub const ANY: Self = Self {
        query_heads: DimSet::Any,
        kv_heads: DimSet::Any,
        query_group: DimSet::Any,
        head_dims: DimSet::Any,
        lanes: DimSet::Any,
        outputs: DimSet::Any,
        columns: DimSet::Any,
        page_tokens: DimSet::Any,
        sliding_window: true,
    };

    /// Every dimension set holds a positive value; an empty set would reject every shape.
    pub(super) fn well_formed(&self) -> bool {
        [
            self.query_heads,
            self.kv_heads,
            self.query_group,
            self.head_dims,
            self.lanes,
            self.outputs,
            self.columns,
            self.page_tokens,
        ]
        .into_iter()
        .all(DimSet::well_formed)
    }
}

/// A numeric contract a cell implements: weight encoding, accumulation and rounding together.
///
/// Two cells are interchangeable only under a shared profile; a lower-precision implementation
/// is a different profile, never a silent fallback. Profiles are shared across backends, so
/// the set is fixed here rather than spelled by each catalog.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NumericProfile(&'static str);

impl NumericProfile {
    /// BF16 operands with F32 accumulation.
    pub const BF16: Self = Self("bf16");
    /// Plain FP16 operands with F32 accumulation.
    pub const FP16: Self = Self("fp16");
    /// F32 operands with F32 accumulation.
    pub const F32: Self = Self("f32");
    /// GGML grouped-integer block weights decoded to F32.
    pub const GROUPED_INT: Self = Self("grouped-int");
    /// MLX affine-quantized group weights decoded to F32.
    pub const MLX_AFFINE: Self = Self("mlx-affine");
    /// FP8 E4M3 weights with one scale per 128x128 block.
    pub const FP8_BLOCK_128: Self = Self("fp8-block-128");
    /// FP8 E4M3 weights with one scale per output channel.
    pub const FP8_CHANNEL: Self = Self("fp8-channel");
    /// NVFP4 weights with FP8 group scales.
    pub const NVFP4: Self = Self("nvfp4");
    /// Eight-bit RGB image input.
    pub const RGB8: Self = Self("rgb");

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// Which CUDA architectures an artifact runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaTargets {
    /// A portable binary or JIT source that runs on every architecture from this one on.
    From(ComputeCapability),
    /// An architecture-specialized binary (`sm_90a`) that runs on exactly this capability.
    Exactly(ComputeCapability),
}

impl CudaTargets {
    #[must_use]
    pub fn admits(self, capability: ComputeCapability) -> bool {
        match self {
            Self::From(minimum) => capability >= minimum,
            Self::Exactly(target) => capability == target,
        }
    }
}

/// What a CUDA device and host must provide to run a cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaCellRequirements {
    pub(super) targets: CudaTargets,
    /// Minimum driver API (`major * 1000 + minor * 10`).
    pub(super) driver_api: u32,
    /// Vendor library the implementation calls, resolved at runtime.
    pub(super) library: Option<VendorLib>,
}

impl CudaCellRequirements {
    /// A portable binary or JIT source for `minimum` and every later architecture.
    #[must_use]
    pub const fn portable(minimum: ComputeCapability, driver_api: u32) -> Self {
        Self {
            targets: CudaTargets::From(minimum),
            driver_api,
            library: None,
        }
    }

    /// A binary specialized for exactly `target`, such as `sm_90a`.
    #[must_use]
    pub const fn specialized(target: ComputeCapability, driver_api: u32) -> Self {
        Self {
            targets: CudaTargets::Exactly(target),
            driver_api,
            library: None,
        }
    }

    /// The implementation calls `library`, which must load at runtime.
    #[must_use]
    pub const fn calls(self, library: VendorLib) -> Self {
        Self {
            library: Some(library),
            ..self
        }
    }
}

/// What a Metal device must provide to run a cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalCellRequirements {
    /// Minimum lanes per SIMD group.
    pub(super) min_simd_width: u32,
    /// Whether the implementation uses `simdgroup_matrix` tile instructions.
    pub(super) simdgroup_matrix: bool,
}

impl MetalCellRequirements {
    /// A portable MSL kernel needing at least `min_simd_width` lanes per SIMD group.
    #[must_use]
    pub const fn portable(min_simd_width: u32) -> Self {
        Self {
            min_simd_width,
            simdgroup_matrix: false,
        }
    }

    /// The implementation uses `simdgroup_matrix` tile instructions.
    #[must_use]
    pub const fn with_simdgroup_matrix(self) -> Self {
        Self {
            simdgroup_matrix: true,
            ..self
        }
    }
}

/// Backend requirements of a cell. The variant is the backend discriminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellRequirements {
    Cuda(CudaCellRequirements),
    Metal(MetalCellRequirements),
}

/// One implementation, as its provider declares it.
///
/// Built with [`KernelCell::new`] and chained declarations ([`Self::serves`], [`Self::reads_kv`],
/// [`Self::accepts`], [`Self::loads`], [`Self::allocates`]); fields are private so
/// every cell is declared the same way and validated by the catalog that holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelCell {
    id: CellId,
    family: CellFamily,
    framework: KernelFramework,
    label: &'static str,
    phases: Phases,
    profiles: &'static [NumericProfile],
    kv: &'static [KvCacheEncoding],
    /// Head widths one KV encoding is limited to, when its rows need more than the geometry says.
    kv_heads: Option<(KvCacheEncoding, DimSet)>,
    geometry: CellGeometry,
    requires: CellRequirements,
    artifact: Option<&'static str>,
    scratch: ScratchFormula,
}

impl KernelCell {
    /// A cell of `family` with what it needs to run. It serves nothing until [`Self::serves`]
    /// names its phases and profiles; the catalog rejects a cell that serves nothing.
    #[must_use]
    pub const fn new(
        id: CellId,
        family: CellFamily,
        framework: KernelFramework,
        label: &'static str,
        requires: CellRequirements,
    ) -> Self {
        Self {
            id,
            family,
            framework,
            label,
            phases: Phases(0),
            profiles: &[],
            kv: &[],
            kv_heads: None,
            geometry: CellGeometry::ANY,
            requires,
            artifact: None,
            scratch: ScratchFormula::None,
        }
    }

    /// The phases the cell is correct in, under each of `profiles`.
    #[must_use]
    pub const fn serves(self, phases: Phases, profiles: &'static [NumericProfile]) -> Self {
        Self {
            phases,
            profiles,
            ..self
        }
    }

    /// KV cache encodings the cell reads; a cell that reads none declares nothing.
    #[must_use]
    pub const fn reads_kv(self, kv: &'static [KvCacheEncoding]) -> Self {
        Self { kv, ..self }
    }

    /// Limit one encoding to `head_dims`: a block-quantized row packs only some widths into whole
    /// words. The other encodings keep the cell's geometry.
    #[must_use]
    pub const fn limits_kv(self, encoding: KvCacheEncoding, head_dims: DimSet) -> Self {
        Self {
            kv_heads: Some((encoding, head_dims)),
            ..self
        }
    }

    /// Shapes the cell accepts; the default accepts every shape.
    #[must_use]
    pub const fn accepts(self, geometry: CellGeometry) -> Self {
        Self { geometry, ..self }
    }

    /// Named build artifact the cell loads; its presence is checked before loading, never
    /// discovered by a failed load.
    #[must_use]
    pub const fn loads(self, name: &'static str) -> Self {
        Self {
            artifact: Some(name),
            ..self
        }
    }

    /// Scratch the cell allocates beyond the activation arena, which admission prices from the
    /// same formula; the default allocates none.
    #[must_use]
    pub const fn allocates(self, scratch: ScratchFormula) -> Self {
        Self { scratch, ..self }
    }

    #[must_use]
    pub const fn id(&self) -> CellId {
        self.id
    }

    #[must_use]
    pub const fn family(&self) -> CellFamily {
        self.family
    }

    /// Provenance for diagnostics; selection never reads it.
    #[must_use]
    pub const fn framework(&self) -> KernelFramework {
        self.framework
    }

    /// Human-readable description of the entry points, for diagnostics.
    #[must_use]
    pub const fn label(&self) -> &'static str {
        self.label
    }

    #[must_use]
    pub const fn phases(&self) -> Phases {
        self.phases
    }

    #[must_use]
    pub const fn profiles(&self) -> &'static [NumericProfile] {
        self.profiles
    }

    #[must_use]
    pub const fn kv(&self) -> &'static [KvCacheEncoding] {
        self.kv
    }

    /// Whether the cell reads `encoding` rows of `head_dim` values.
    #[must_use]
    pub fn reads_kv_heads(&self, encoding: KvCacheEncoding, head_dim: usize) -> bool {
        self.kv.contains(&encoding)
            && self
                .kv_heads
                .is_none_or(|(limited, dims)| limited != encoding || dims.contains(head_dim))
    }

    /// Whether a per-encoding limit, if any, names an encoding the cell reads and a usable set.
    pub(super) fn kv_heads_well_formed(&self) -> bool {
        self.kv_heads
            .is_none_or(|(encoding, dims)| self.kv.contains(&encoding) && dims.well_formed())
    }

    #[must_use]
    pub const fn geometry(&self) -> CellGeometry {
        self.geometry
    }

    #[must_use]
    pub const fn requirements(&self) -> CellRequirements {
        self.requires
    }

    #[must_use]
    pub const fn artifact(&self) -> Option<&'static str> {
        self.artifact
    }

    #[must_use]
    pub const fn scratch(&self) -> ScratchFormula {
        self.scratch
    }
}
