//! Protocol-independent, serializable planning and execution representations.
mod buffer;
mod compile_plan;
mod dataflow;
mod device_timing;
mod diagnostics;
mod execution;
mod fusion;
mod hardware;
mod image;
pub mod kernel_catalog;
mod model;
mod multimodal;
mod pipeline;
mod ple;
mod precision;
mod request;
mod scheduling;
mod state_recipe;
mod stem;
mod tokens;
mod topology;
mod workload;
pub use compile_plan::{
    AnalyticalCost, BoundRegime, CompileReport, CompileWarning, CompiledGraphPlan,
    CompiledRegionSummary, DispatchTrack, ElementwiseChain, FusedRegion, FusedRegionKind,
    LastRowHeadChain, NormConsumer, NormProjectionRun, NormRope, NormRopePair, PassSummary,
    PlanStep, PlannedStep, SiblingProjectionGroup,
};
pub use dataflow::{
    BufferLifetime, DataflowGraph, LogScale, RelativeBias, RouteScoring, SparseAttention,
    TensorNode, TensorOp, TensorSpec, TensorStorage, tap_projection_slot,
};
pub use device_timing::{
    DeviceTimingConfig, DeviceTimingMode, DeviceTimingSample, IdleBreakdown, IdleCause, OpClass,
    TimedGraph, TimedInterval, TimedPhase, TimedSegment,
};
pub use diagnostics::{
    ConcurrencyInspection, ExecutionProfileInspection, ExecutionStats, KernelDispatchEntry,
    KvCacheInspection, LayerProbe, OpTrace, VendorLibraryStatus,
};
pub use execution::{
    CompiledOp, CostEstimate, DecisionWindow, DeferReason, DeferredWork, ExecutionIr,
    ExecutionProgram, ExecutionRole, ExecutionTask, GraphVariant, ModelOutput, Operation,
    OperationIr, PlannedWork, ReadyWork, ResourceSnapshot, SchedulingDecision, Shared, StepPlan,
    TaskOutput,
};
pub use fusion::{
    AttentionInputKind, AttentionInputs, DenseGroup, DepthMixNorm, ExpertDownCombine, FusedRun,
    GateActivation, GatedAddScatter, GatedProduct, NormGroup, ResidualNorm, RouteExpertSwiGLU,
    ScalePairSilu, ScaleSplitSilu, ScaledSilu, ScatterNorm, SigmoidGatedNorm, StreamGateProjection,
};
pub use hardware::{
    AffineFormat, BackendFormats, BackendKind, BackendRequirements, CapabilityRequirements,
    CheckpointFormat, CodeOffset, ComputeCapability, CudaRequirements, DeviceBackend,
    DeviceCapabilities, DeviceIdentity, ExecutableEncoding, GROUPED_INT_MAX_GROUPS,
    GROUPED_INT_SPAN, GroupedIntFormat, HardwareCompatibilityRow, HardwareKernelMatrix,
    KernelCompatibilityEntry, KernelTierCapability, KernelTierStatus, KvCacheEncoding,
    MetalCapabilities, MetalRequirements, NVFP4_KV_BLOCK, NvidiaArchitecture, NvidiaCapabilities,
    SpeculationCapability, StorageUnit, VendorLib, VendorLibAvailability, format_cuda_driver,
};
pub use image::{
    EncodedImageInfo, EncodedImageInput, ImageEncoding, ImageInput, ImageNormalization,
    ImagePatchLayout, ImageTransform,
};
pub use model::{
    BackboneKind, FeedForward, FeedForwardKind, Head, Mixer, ModelIr, ModelTraits, NormWeightMode,
    PositionSpec, Rotary, RotaryMode, SparseIndexer, StateKind, StateRequirement, ValueHeadOrder,
};
pub use multimodal::{
    MediaInput, MediaItem, MediaNode, MediaPixels, MediaPlan, MediaSegment, MediaStage, Modality,
    MultimodalGraph, is_media_key,
};
pub use pipeline::{Link, Pipeline, Stage, StageKind, Tap, VocoderSpec};
pub use ple::{MAX_PLE_NGRAM, PleNgram};
pub use precision::{
    DType, NVFP4_BLOCK_ELEMENTS, PrecisionPlan, ScaleGranularity, ScaleSpec, TensorLayout,
};
pub use request::{CanonicalRequest, FinishedState, Qos, RequestInput, Sampling};
pub use scheduling::{
    AdmissionConfig, AdmissionDecision, AdmissionInput, AdmissionReason, CostModelConfig,
    CostModelInspection, CostObservation, CostQuery, ExecutionTiming, PageGrowth, PrefillGeometry,
    SchedulerConfig, SelectionEvidence, SelectionReason, TenantQuota, TimingSource,
};
pub use state_recipe::{
    StateExtent, StateLayout, StateMemory, StateRecipe, StateRecipeOptions, StateRegion,
    StateRegionKind, StateRegionLayout, StateReset,
};
pub use stem::{ConvStem, StemActivation, StemLayer, StemPositions};
pub use tokens::{ExecutionInput, OutputReadout, TokenBuffer, TokenSpan};
pub use topology::{
    Application, BlockResidual, GateUpRows, HyperConnection, Loop, MessageQueries, PleEncoder,
    PleVision, Topology,
};
pub use workload::{
    DecisionAnswer, DecisionQuestion, DecisionReadout, DecisionSchema, FeaturePlan, Pooling,
    RankedDocument, SharedOutput, SpeculationPlan, Workload, WorkloadOutput, WorkloadPlan,
};
#[cfg(test)]
mod tests;
