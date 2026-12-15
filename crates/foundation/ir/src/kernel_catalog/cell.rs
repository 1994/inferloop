//! Static declaration of one kernel implementation: what it computes, under which numeric
//! contract and geometry, and what a device must provide to run it.
use crate::hardware::{ComputeCapability, KvCacheEncoding, VendorLib};
use serde::Serialize;

/// Stable identity of one implementation, such as `gemm.fp8_block.native`.
///
/// Evidence, diagnostics and plan provenance name a cell by this id, so it never changes once
/// published; a changed implementation keeps its id and changes its artifact digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct CellFamily(&'static str);

impl CellFamily {
    #[must_use]
    pub const fn new(family: &'static str) -> Self {
        Self(family)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

/// Where an implementation comes from. It is an attribute for diagnostics and provenance;
/// selection never branches on it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Framework {
    /// Project CUDA C++ compiled ahead of time into a multi-architecture fatbin.
    Aot,
    /// NVIDIA cuBLAS.
    Cublas,
    /// NVIDIA cuBLASLt.
    CublasLt,
    /// `FlashInfer` kernels built into a project fatbin.
    FlashInfer,
}

impl Framework {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Aot => "aot",
            Self::Cublas => "cublas",
            Self::CublasLt => "cublaslt",
            Self::FlashInfer => "flashinfer",
        }
    }
}

/// Execution phase a cell serves; one request path may use different cells per phase.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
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

impl Serialize for Phases {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

/// Values one dimension may take.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DimSet {
    /// Every value.
    Any,
    /// Exactly the listed values, the instantiations an implementation ships.
    OneOf(&'static [usize]),
    /// Every value up to and including the bound.
    UpTo(usize),
}

impl DimSet {
    #[must_use]
    pub fn contains(self, value: usize) -> bool {
        match self {
            Self::Any => true,
            Self::OneOf(values) => values.contains(&value),
            Self::UpTo(bound) => value <= bound,
        }
    }
}

/// Shapes a cell accepts. Launch geometry (tiles, grids) stays inside the implementation;
/// only facts that decide eligibility belong here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CellGeometry {
    /// Attention head dimensions.
    pub head_dims: DimSet,
    /// Rows per launch must be a multiple of this; one accepts every row count.
    pub lane_multiple: usize,
    /// KV cache page sizes, in tokens.
    pub page_tokens: DimSet,
}

impl CellGeometry {
    /// No geometric restriction.
    pub const ANY: Self = Self {
        head_dims: DimSet::Any,
        lane_multiple: 1,
        page_tokens: DimSet::Any,
    };
}

/// The numeric contract a cell implements. Two cells are interchangeable only under the same
/// profile; a lower-precision implementation is a different profile, never a silent fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct NumericContract {
    /// Stable profile name, such as `fp8-block-128` or `bf16`.
    pub profile: &'static str,
    /// KV cache encodings the cell reads; empty for cells that read no KV cache.
    pub kv: &'static [KvCacheEncoding],
}

/// Which CUDA architectures an artifact runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct CudaCellRequirements {
    pub targets: CudaTargets,
    /// Minimum driver API (`major * 1000 + minor * 10`).
    pub driver_api: u32,
    /// Vendor library the implementation calls, resolved at runtime.
    pub library: Option<VendorLib>,
}

/// Backend requirements of a cell. The variant is the backend discriminator; a Metal variant
/// joins with the first Metal cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CellRequirements {
    Cuda(CudaCellRequirements),
}

/// One implementation, as its provider declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct KernelCell {
    pub id: CellId,
    pub family: CellFamily,
    pub framework: Framework,
    /// Human-readable description of the entry points, for diagnostics.
    pub label: &'static str,
    pub phases: Phases,
    pub contract: NumericContract,
    pub geometry: CellGeometry,
    pub requires: CellRequirements,
    /// Named build artifact the cell loads; its presence is checked before loading, never
    /// discovered by a failed load.
    pub artifact: Option<&'static str>,
}
