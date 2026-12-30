//! Hard-constraint evaluation of one cell against a device and a scenario.
use super::cell::{
    CellFamily, CellGeometry, CellRequirements, CudaCellRequirements, CudaTargets, KernelCell,
    MetalCellRequirements, NumericProfile, Phase,
};
use crate::hardware::{
    ComputeCapability, DeviceBackend, DeviceCapabilities, KvCacheEncoding, VendorLib,
    VendorLibAvailability, format_cuda_driver,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::num::NonZeroUsize;

/// Build artifacts present in this process, with optional content digests for evidence validation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactSet {
    /// Every artifact counts as present without a content digest, for static hardware projections.
    Assumed,
    /// Exactly these artifacts are present, without content digests.
    Present(BTreeSet<&'static str>),
    /// Exactly these artifacts are present, each paired with its content digest.
    Digested(BTreeMap<&'static str, String>),
}

impl ArtifactSet {
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        match self {
            Self::Assumed => true,
            Self::Present(present) => present.contains(name),
            Self::Digested(digests) => digests.contains_key(name),
        }
    }

    /// Content digest of `name`, when this set carries digests and holds `name`.
    #[must_use]
    pub fn digest(&self, name: &str) -> Option<&str> {
        match self {
            Self::Assumed | Self::Present(_) => None,
            Self::Digested(digests) => digests.get(name).map(String::as_str),
        }
    }

    /// Keep only artifacts for which `keep` returns true; `Assumed` is unchanged.
    pub fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) {
        match self {
            Self::Assumed => {}
            Self::Present(present) => present.retain(|name| keep(name)),
            Self::Digested(digests) => digests.retain(|name, _| keep(name)),
        }
    }
}

/// CUDA device and host facts a cell's CUDA requirements are checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaTarget {
    pub capability: ComputeCapability,
    /// Driver API of the running driver; `None` projects the architecture alone.
    pub driver_api: Option<u32>,
    pub libraries: VendorLibAvailability,
}

/// Metal device facts a cell's Metal requirements are checked against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MetalTarget {
    /// Execution width of one SIMD group on this device.
    pub simd_width: u32,
    /// Whether this device supports `simdgroup_matrix` instructions.
    pub simdgroup_matrix: bool,
}

/// Device facts the hard constraints read. The variant is the backend discriminator, paired
/// with the [`CellRequirements`] variant of the same backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetDevice {
    Cuda(CudaTarget),
    Metal(MetalTarget),
}

/// Everything about the device and process a cell's requirements are checked against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellTarget {
    pub device: TargetDevice,
    pub artifacts: ArtifactSet,
}

impl CellTarget {
    /// What the device `capabilities` describe supports by architecture alone, for checks made
    /// before any driver, library or artifact is probed.
    #[must_use]
    pub const fn from_capabilities(capabilities: &DeviceCapabilities) -> Option<Self> {
        match &capabilities.backend {
            DeviceBackend::Cuda(cuda) => Some(Self::cuda_architecture(ComputeCapability::new(
                cuda.architecture.compute_major,
                cuda.architecture.compute_minor,
            ))),
            DeviceBackend::Metal(metal) => Some(Self::metal(metal.simd_width, true)),
        }
    }

    /// What a Metal device supports by SIMD width and matrix-unit capability alone.
    #[must_use]
    pub const fn metal(simd_width: u32, simdgroup_matrix: bool) -> Self {
        Self {
            device: TargetDevice::Metal(MetalTarget {
                simd_width,
                simdgroup_matrix,
            }),
            artifacts: ArtifactSet::Assumed,
        }
    }

    /// What an architecture supports by itself, assuming a new enough driver, every vendor
    /// library and every artifact.
    #[must_use]
    pub const fn cuda_architecture(capability: ComputeCapability) -> Self {
        Self {
            device: TargetDevice::Cuda(CudaTarget {
                capability,
                driver_api: None,
                libraries: VendorLibAvailability::all(),
            }),
            artifacts: ArtifactSet::Assumed,
        }
    }

    /// Content digest carried on this target for `cell`: its declared artifact's digest when it
    /// loads a named artifact, otherwise any digest registered under `cell.id().as_str()`.
    #[must_use]
    pub fn artifact_digest(&self, cell: &KernelCell) -> Option<&str> {
        let key = cell.artifact().unwrap_or_else(|| cell.id().as_str());
        self.artifacts
            .digest(key)
            .filter(|digest| !digest.is_empty())
    }
}

/// Attention geometry a scenario presents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionGeometry {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rows recorded per launch; `None` before launch geometry is chosen, when only the
    /// operation's own constraints are checked.
    pub lanes: Option<usize>,
    /// KV cache page size in tokens, when the step reads a paged cache.
    pub page_tokens: Option<usize>,
    /// Sliding-window width in tokens, when the step masks keys to one; full attention is `None`.
    pub window: Option<NonZeroUsize>,
}

/// Projection geometry a scenario presents (`[rows, outputs, columns]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProjectionGeometry {
    /// Input rows recorded per launch (batch or prompt width).
    pub rows: usize,
    /// Output channels (`N`).
    pub outputs: usize,
    /// Logical input columns (`K`).
    pub columns: usize,
}

/// One point a family must be resolved for: the phase, numeric contract and geometry a step
/// presents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellScenario {
    pub family: CellFamily,
    pub phase: Phase,
    /// Numeric profile the step requires; only cells declaring it are interchangeable.
    pub profile: NumericProfile,
    /// KV cache encoding the step reads, if any.
    pub kv: Option<KvCacheEncoding>,
    pub attention: Option<AttentionGeometry>,
    /// Projection shape the step launches, if any.
    pub projection: Option<ProjectionGeometry>,
}

impl CellScenario {
    /// Construct a scenario without KV or shape constraints.
    #[must_use]
    pub const fn new(family: CellFamily, phase: Phase, profile: NumericProfile) -> Self {
        Self {
            family,
            phase,
            profile,
            kv: None,
            attention: None,
            projection: None,
        }
    }

    /// Attach the KV cache encoding read by this step.
    #[must_use]
    pub const fn with_kv(mut self, kv: KvCacheEncoding) -> Self {
        self.kv = Some(kv);
        self
    }

    /// Attach attention geometry to this scenario.
    #[must_use]
    pub const fn with_attention(mut self, attention: AttentionGeometry) -> Self {
        self.attention = Some(attention);
        self
    }

    /// Attach projection geometry to this scenario.
    #[must_use]
    pub const fn with_projection(mut self, projection: ProjectionGeometry) -> Self {
        self.projection = Some(projection);
        self
    }
}

/// Why a cell cannot serve a device or scenario.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rejection {
    Architecture {
        required: CudaTargets,
        found: ComputeCapability,
    },
    Driver {
        required: u32,
        found: u32,
    },
    Library(VendorLib),
    Artifact(&'static str),
    BackendMismatch,
    SimdWidth {
        required: u32,
        found: u32,
    },
    SimdgroupMatrix,
    Family(CellFamily),
    Phase(Phase),
    Profile(NumericProfile),
    KvEncoding(KvCacheEncoding),
    QueryHeads(usize),
    KvHeads(usize),
    QueryGroup {
        query_heads: usize,
        kv_heads: usize,
    },
    HeadDim(usize),
    Lanes(usize),
    Outputs(usize),
    Columns(usize),
    PageTokens(usize),
    SlidingWindow(usize),
}

impl fmt::Display for Rejection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Architecture {
                required: CudaTargets::From(minimum),
                found,
            } => write!(f, "requires {}+ (got {})", minimum.label(), found.label()),
            Self::Architecture {
                required: CudaTargets::Exactly(target),
                found,
            } => write!(
                f,
                "built for {} only (got {})",
                target.label(),
                found.label()
            ),
            Self::Driver { required, found } => write!(
                f,
                "requires {}+ (got {})",
                format_cuda_driver(required),
                format_cuda_driver(found)
            ),
            Self::Library(lib) => write!(f, "{} unavailable", lib.name()),
            Self::Artifact(name) => write!(f, "artifact {name} not built"),
            Self::BackendMismatch => write!(f, "cell targets a different backend"),
            Self::SimdWidth { required, found } => {
                write!(f, "requires SIMD width {required}+ (got {found})")
            }
            Self::SimdgroupMatrix => write!(f, "simdgroup_matrix unavailable"),
            Self::Family(family) => write!(f, "serves family {}", family.as_str()),
            Self::Phase(phase) => write!(f, "does not serve {}", phase.label()),
            Self::Profile(profile) => write!(f, "does not implement {}", profile.as_str()),
            Self::KvEncoding(kv) => write!(f, "does not read {} KV", kv.label()),
            Self::QueryHeads(heads) => write!(f, "{heads} query heads not instantiated"),
            Self::KvHeads(heads) => write!(f, "{heads} KV heads not instantiated"),
            Self::QueryGroup {
                query_heads,
                kv_heads,
            } => write!(
                f,
                "{query_heads} query heads over {kv_heads} KV heads not supported"
            ),
            Self::HeadDim(dim) => write!(f, "head dim {dim} not instantiated"),
            Self::Lanes(lanes) => write!(f, "{lanes} rows per launch not supported"),
            Self::Outputs(outputs) => write!(f, "{outputs} output channels not supported"),
            Self::Columns(columns) => write!(f, "{columns} input columns not supported"),
            Self::PageTokens(tokens) => write!(f, "page size {tokens} not supported"),
            Self::SlidingWindow(window) => write!(f, "sliding window of {window} not supported"),
        }
    }
}

impl CellGeometry {
    /// Appends the dimensions of `shape` this geometry does not accept.
    pub(super) fn rejections(&self, shape: &AttentionGeometry, rejections: &mut Vec<Rejection>) {
        let checks = [
            (
                self.query_heads,
                shape.query_heads,
                Rejection::QueryHeads as fn(usize) -> Rejection,
            ),
            (self.kv_heads, shape.kv_heads, Rejection::KvHeads),
            (self.head_dims, shape.head_dim, Rejection::HeadDim),
        ];
        for (accepted, value, rejection) in checks {
            if !accepted.contains(value) {
                rejections.push(rejection(value));
            }
        }
        if let Some(lanes) = shape.lanes
            && !self.lanes.contains(lanes)
        {
            rejections.push(Rejection::Lanes(lanes));
        }
        if !self.accepts_group(shape) {
            rejections.push(Rejection::QueryGroup {
                query_heads: shape.query_heads,
                kv_heads: shape.kv_heads,
            });
        }
        if let Some(tokens) = shape.page_tokens
            && !self.page_tokens.contains(tokens)
        {
            rejections.push(Rejection::PageTokens(tokens));
        }
        if let Some(window) = shape.window
            && !self.sliding_window
        {
            rejections.push(Rejection::SlidingWindow(window.get()));
        }
    }

    /// Whether the query heads split evenly over the KV heads into an accepted group size.
    fn accepts_group(&self, shape: &AttentionGeometry) -> bool {
        shape.kv_heads != 0
            && shape.query_heads.is_multiple_of(shape.kv_heads)
            && self
                .query_group
                .contains(shape.query_heads / shape.kv_heads)
    }

    /// Whether this geometry accepts `shape`.
    #[must_use]
    pub fn accepts(&self, shape: &AttentionGeometry) -> bool {
        self.query_heads.contains(shape.query_heads)
            && self.kv_heads.contains(shape.kv_heads)
            && self.accepts_group(shape)
            && self.head_dims.contains(shape.head_dim)
            && shape.lanes.is_none_or(|lanes| self.lanes.contains(lanes))
            && shape
                .page_tokens
                .is_none_or(|tokens| self.page_tokens.contains(tokens))
            && (shape.window.is_none() || self.sliding_window)
    }

    /// Appends the dimensions of projection `shape` this geometry does not accept.
    pub(super) fn projection_rejections(
        &self,
        shape: &ProjectionGeometry,
        rejections: &mut Vec<Rejection>,
    ) {
        if !self.lanes.contains(shape.rows) {
            rejections.push(Rejection::Lanes(shape.rows));
        }
        if !self.outputs.contains(shape.outputs) {
            rejections.push(Rejection::Outputs(shape.outputs));
        }
        if !self.columns.contains(shape.columns) {
            rejections.push(Rejection::Columns(shape.columns));
        }
    }

    /// Whether this geometry accepts projection `shape`.
    #[must_use]
    pub fn accepts_projection(&self, shape: &ProjectionGeometry) -> bool {
        self.lanes.contains(shape.rows)
            && self.outputs.contains(shape.outputs)
            && self.columns.contains(shape.columns)
    }
}

impl CudaCellRequirements {
    /// Appends what `target` lacks for these requirements, in a fixed order.
    fn check(self, target: &CudaTarget, rejections: &mut Vec<Rejection>) {
        if !self.targets.admits(target.capability) {
            rejections.push(Rejection::Architecture {
                required: self.targets,
                found: target.capability,
            });
        }
        if let Some(found) = target.driver_api
            && found < self.driver_api
        {
            rejections.push(Rejection::Driver {
                required: self.driver_api,
                found,
            });
        }
        if let Some(lib) = self.library
            && !target.libraries.has(lib)
        {
            rejections.push(Rejection::Library(lib));
        }
    }
}

impl MetalCellRequirements {
    /// Appends what `target` lacks for these requirements, in a fixed order.
    fn check(self, target: MetalTarget, rejections: &mut Vec<Rejection>) {
        if target.simd_width < self.min_simd_width {
            rejections.push(Rejection::SimdWidth {
                required: self.min_simd_width,
                found: target.simd_width,
            });
        }
        if self.simdgroup_matrix && !target.simdgroup_matrix {
            rejections.push(Rejection::SimdgroupMatrix);
        }
    }
}

impl KernelCell {
    /// Device and process constraints this cell fails on `target`, in a fixed order.
    #[must_use]
    pub fn device_rejections(&self, target: &CellTarget) -> Vec<Rejection> {
        let mut rejections = Vec::new();
        match (self.requirements(), &target.device) {
            (CellRequirements::Cuda(required), TargetDevice::Cuda(device)) => {
                required.check(device, &mut rejections);
            }
            (CellRequirements::Metal(required), TargetDevice::Metal(device)) => {
                required.check(*device, &mut rejections);
            }
            (CellRequirements::Cuda(_), TargetDevice::Metal(_))
            | (CellRequirements::Metal(_), TargetDevice::Cuda(_)) => {
                rejections.push(Rejection::BackendMismatch);
            }
        }
        if let Some(name) = self.artifact()
            && !target.artifacts.contains(name)
        {
            rejections.push(Rejection::Artifact(name));
        }
        rejections
    }

    /// Semantic, contract and geometry constraints this cell fails for `scenario`.
    #[must_use]
    pub fn scenario_rejections(&self, scenario: &CellScenario) -> Vec<Rejection> {
        let mut rejections = Vec::new();
        if self.family() != scenario.family {
            rejections.push(Rejection::Family(self.family()));
        }
        if !self.phases().contains(scenario.phase) {
            rejections.push(Rejection::Phase(scenario.phase));
        }
        if !self.profiles().contains(&scenario.profile) {
            rejections.push(Rejection::Profile(scenario.profile));
        }
        if let Some(kv) = scenario.kv
            && !self.kv().contains(&kv)
        {
            rejections.push(Rejection::KvEncoding(kv));
        }
        if let Some(shape) = scenario.attention {
            self.geometry().rejections(&shape, &mut rejections);
            if let Some(kv) = scenario.kv
                && self.kv().contains(&kv)
                && !self.reads_kv_heads(kv, shape.head_dim)
                && self.geometry().head_dims.contains(shape.head_dim)
            {
                rejections.push(Rejection::HeadDim(shape.head_dim));
            }
        }
        if let Some(shape) = scenario.projection {
            self.geometry()
                .projection_rejections(&shape, &mut rejections);
        }
        rejections
    }

    /// Whether this cell can run on `target` at all.
    #[must_use]
    pub fn runs_on(&self, target: &CellTarget) -> bool {
        self.device_rejections(target).is_empty()
    }
}
