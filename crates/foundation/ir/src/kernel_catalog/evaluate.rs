//! Hard-constraint evaluation of one cell against a device and a scenario.
use super::cell::{CellFamily, CellRequirements, CudaTargets, KernelCell, Phase};
use crate::hardware::{
    ComputeCapability, KvCacheEncoding, VendorLib, VendorLibAvailability, format_cuda_driver,
};
use std::collections::BTreeMap;
use std::fmt;

/// Build artifacts present in this process, with the digest each was built from when known.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArtifactSet {
    /// Every artifact counts as present, for static hardware projections.
    Assumed,
    /// Exactly these artifacts are present.
    Present(BTreeMap<&'static str, Option<String>>),
}

impl ArtifactSet {
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        match self {
            Self::Assumed => true,
            Self::Present(present) => present.contains_key(name),
        }
    }

    /// The digest of a present artifact, when the host knows it.
    #[must_use]
    pub fn digest(&self, name: &str) -> Option<&str> {
        match self {
            Self::Assumed => None,
            Self::Present(present) => present.get(name)?.as_deref(),
        }
    }
}

/// Device facts the hard constraints read. The variant is the backend discriminator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TargetDevice {
    Cuda {
        capability: ComputeCapability,
        /// Driver API of the running driver; `None` projects the architecture alone.
        driver_api: Option<u32>,
        libraries: VendorLibAvailability,
    },
}

/// Everything about the device and process a cell's requirements are checked against.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CellTarget {
    pub device: TargetDevice,
    pub artifacts: ArtifactSet,
}

impl CellTarget {
    /// What an architecture supports by itself, assuming a new enough driver, every vendor
    /// library and every artifact.
    #[must_use]
    pub const fn cuda_architecture(capability: ComputeCapability) -> Self {
        Self {
            device: TargetDevice::Cuda {
                capability,
                driver_api: None,
                libraries: VendorLibAvailability::all(),
            },
            artifacts: ArtifactSet::Assumed,
        }
    }
}

/// Attention geometry a scenario presents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionGeometry {
    pub head_dim: usize,
    /// Rows recorded per launch.
    pub lanes: usize,
    /// KV cache page size, in tokens.
    pub page_tokens: usize,
}

/// One point a family must be resolved for: the phase, numeric contract and geometry a step
/// presents. A plan variant resolves each of its scenarios once and records the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CellScenario<'a> {
    pub family: CellFamily,
    pub phase: Phase,
    /// Numeric profile the step requires; only cells declaring it are interchangeable.
    pub profile: &'a str,
    /// KV cache encoding the step reads, if any.
    pub kv: Option<KvCacheEncoding>,
    pub attention: Option<AttentionGeometry>,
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
    Family(CellFamily),
    Phase(Phase),
    Profile(&'static str),
    KvEncoding(KvCacheEncoding),
    HeadDim(usize),
    Lanes(usize),
    PageTokens(usize),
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
            Self::Family(family) => write!(f, "serves family {}", family.as_str()),
            Self::Phase(phase) => write!(f, "does not serve {}", phase.label()),
            Self::Profile(profile) => write!(f, "implements profile {profile}"),
            Self::KvEncoding(kv) => write!(f, "does not read {} KV", kv.label()),
            Self::HeadDim(dim) => write!(f, "head dim {dim} not instantiated"),
            Self::Lanes(lanes) => write!(f, "{lanes} rows not a supported multiple"),
            Self::PageTokens(tokens) => write!(f, "page size {tokens} not supported"),
        }
    }
}

impl KernelCell {
    /// Device and process constraints this cell fails on `target`, in a fixed order.
    #[must_use]
    pub fn device_rejections(&self, target: &CellTarget) -> Vec<Rejection> {
        let mut rejections = Vec::new();
        let (
            CellRequirements::Cuda(required),
            TargetDevice::Cuda {
                capability,
                driver_api,
                libraries,
            },
        ) = (self.requires, &target.device);
        if !required.targets.admits(*capability) {
            rejections.push(Rejection::Architecture {
                required: required.targets,
                found: *capability,
            });
        }
        if let Some(found) = *driver_api
            && found < required.driver_api
        {
            rejections.push(Rejection::Driver {
                required: required.driver_api,
                found,
            });
        }
        if let Some(lib) = required.library
            && !libraries.has(lib)
        {
            rejections.push(Rejection::Library(lib));
        }
        if let Some(name) = self.artifact
            && !target.artifacts.contains(name)
        {
            rejections.push(Rejection::Artifact(name));
        }
        rejections
    }

    /// Semantic, contract and geometry constraints this cell fails for `scenario`.
    #[must_use]
    pub fn scenario_rejections(&self, scenario: &CellScenario<'_>) -> Vec<Rejection> {
        let mut rejections = Vec::new();
        if self.family != scenario.family {
            rejections.push(Rejection::Family(self.family));
        }
        if !self.phases.contains(scenario.phase) {
            rejections.push(Rejection::Phase(scenario.phase));
        }
        if self.contract.profile != scenario.profile {
            rejections.push(Rejection::Profile(self.contract.profile));
        }
        if let Some(kv) = scenario.kv
            && !self.contract.kv.contains(&kv)
        {
            rejections.push(Rejection::KvEncoding(kv));
        }
        if let Some(shape) = scenario.attention {
            let geometry = self.geometry;
            if !geometry.head_dims.contains(shape.head_dim) {
                rejections.push(Rejection::HeadDim(shape.head_dim));
            }
            if shape.lanes == 0 || !shape.lanes.is_multiple_of(geometry.lane_multiple) {
                rejections.push(Rejection::Lanes(shape.lanes));
            }
            if !geometry.page_tokens.contains(shape.page_tokens) {
                rejections.push(Rejection::PageTokens(shape.page_tokens));
            }
        }
        rejections
    }

    /// Whether this cell can run on `target` at all.
    #[must_use]
    pub fn runs_on(&self, target: &CellTarget) -> bool {
        self.device_rejections(target).is_empty()
    }
}
