//! Backend-independent inference orchestration and bounded CPU ownership.
pub mod arena;
mod config;
mod constants;
mod cpu;
mod engine;
mod lengths;
mod observation;
mod persistence;
mod pipeline;
pub mod placement;
mod preparation;
mod requests;
mod resource;
pub mod runner;
mod set;
mod stages;

pub use config::RuntimeConfig;
pub use cpu::plans::StepPool as CpuStepPool;
pub use cpu::{CpuRuntimeConfig, CpuRuntimeInspection, OwnerPlacement};
pub use engine::{
    CompletedRequest, Engine, EngineFault, EngineOutput, InFlight, RuntimeInspection, TenantShare,
};
pub use lengths::{LengthLimitSources, LimitSource, ResolvedLengthLimits};
pub use observation::ObservationSnapshot;
pub use persistence::{ReplayAction, RuntimeSnapshot};
pub use pipeline::scheduling::index::ReadyWindow as ReadyWorkBuffer;
pub use preparation::{PreparedRequest, RequestPreparer};
pub use requests::{
    PrefixCut, RequestHandle, RequestRecord, RequestStatus, Termination, TokenContext, WaitReason,
};

#[cfg(test)]
mod tests;
