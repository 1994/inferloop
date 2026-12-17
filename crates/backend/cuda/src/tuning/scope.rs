//! The scenario a tuning record answers for: device, kernels, measurement protocol and shape.
use super::hardware::HardwareContext;
use super::measure::{MAX_REPS, MIN_CONFIRM_SPEEDUP, MIN_REPS, REP_MS, WARMUP_MS};
use serde::{Deserialize, Serialize};

/// The device and driver a record was measured with.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DeviceScope {
    /// Serialized device profile: architecture, multiprocessors and memory.
    pub hardware: String,
    /// CUDA driver API version.
    pub driver_version: u32,
    /// Driver build, when the platform reports one.
    pub driver_build: Option<String>,
}

impl DeviceScope {
    /// The scope of `hw`.
    #[must_use]
    pub fn of(hw: &HardwareContext) -> Self {
        Self {
            hardware: hw.hardware_json().to_owned(),
            driver_version: hw.driver_api(),
            driver_build: hw.driver_build_owned(),
        }
    }

    /// Whether a record may outlive the process: without a driver build, a driver update could
    /// change the measured code unnoticed, so the decision stays process-local.
    #[must_use]
    pub fn is_persistable(&self) -> bool {
        self.driver_build
            .as_deref()
            .is_some_and(|build| !build.is_empty())
    }

    fn complete(&self) -> bool {
        !self.hardware.is_empty()
            && self
                .driver_build
                .as_ref()
                .is_none_or(|build| !build.is_empty())
    }
}

/// One tuning record's identity: a record answers only for the same device, the same kernel
/// code, the same measurement protocol and the same shape.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct ScenarioKey<S> {
    /// The device and driver.
    #[serde(flatten)]
    pub device: DeviceScope,
    /// Identity of every kernel the family's candidates launch: artifact digests or JIT
    /// identities.
    pub kernels: String,
    /// The family's numeric contract and search protocol, then the shared measurement policy.
    pub protocol: String,
    /// The family's problem shape.
    pub shape: S,
}

impl<S> ScenarioKey<S> {
    /// The key of `shape` on `hw` for kernels identified by `kernels`, measured under the
    /// family's `protocol`.
    #[must_use]
    pub fn new(hw: &HardwareContext, kernels: String, protocol: &str, shape: S) -> Self {
        Self::scoped(DeviceScope::of(hw), kernels, protocol, shape)
    }

    /// The key of `shape` within `device`, for kernels identified by `kernels`, measured
    /// under the family's `protocol`.
    #[must_use]
    pub fn scoped(device: DeviceScope, kernels: String, protocol: &str, shape: S) -> Self {
        Self {
            device,
            kernels,
            protocol: measured_under(protocol),
            shape,
        }
    }

    /// Whether a stored key is complete and was measured under the family's current
    /// `protocol` and the current measurement policy.
    #[must_use]
    pub fn current(&self, protocol: &str) -> bool {
        self.device.complete()
            && !self.kernels.is_empty()
            && self.protocol == measured_under(protocol)
    }

    /// Whether a record under this key may outlive the process.
    #[must_use]
    pub fn is_persistable(&self) -> bool {
        self.device.is_persistable()
    }
}

/// A family protocol joined with the measurement policy every family shares, so a change to
/// that policy re-measures every record.
fn measured_under(protocol: &str) -> String {
    format!(
        "{protocol}|confirm>={MIN_CONFIRM_SPEEDUP}:warmup={WARMUP_MS}ms:window={REP_MS}ms:reps={MIN_REPS}..{MAX_REPS}"
    )
}
