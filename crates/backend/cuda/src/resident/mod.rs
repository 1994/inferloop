//! Fixed device activations and captured, model-independent tensor operations.
pub(crate) mod arena;
mod batch;
pub(crate) mod dense_attention;
mod dispatch;
mod extent;
mod geometry;
pub(crate) mod lane_inputs;
pub(crate) mod launch_eligibility;
mod metadata;
mod pool_vendor;
pub(crate) mod profile;
mod prompt_nodes;
pub(crate) mod prompt_scratch;
mod recurrent_parameters;
mod rope;
pub(crate) mod states;
pub(crate) mod tuning_demand;
pub(crate) mod weights;
pub(crate) use batch::{BatchReadout, HiddenReadout, LaneReadout, SlotLane};
pub use readout::activations::BatchOutput;
mod attention;
mod attention_decode;
pub(crate) use attention_decode::{cell_scratch, sparse_scratch_bytes};
pub(crate) mod attention_lanes;
mod attention_lowering;
pub(crate) mod attention_prefill;
pub(crate) mod batch_projection;
pub(crate) mod block_draft;
pub(crate) mod capture;
mod dense_group;
pub(crate) mod planning;
pub(crate) mod readout;

pub(crate) mod encoder;
pub(crate) mod fp8_gemm;
pub(crate) mod fusion_batch;
pub(crate) mod kernels;
pub(crate) mod linear_batch;
mod lowered;

pub(crate) mod narrow_kv;
pub(crate) mod norm_rope;
pub(crate) mod nvfp4_gemm;
pub(crate) mod prefill_gemm;
mod prefill_projection;

mod program;
mod projection_lowering;

pub(crate) mod ragged_program;
mod recurrent;
mod recurrent_checkpoint;
pub(crate) mod recurrent_lowering;
pub(crate) mod recurrent_prefill;
pub(crate) mod self_draft;
pub(crate) mod shaped;
pub(crate) mod slot_batch;
mod small_gemm;
mod walk;

pub use arena::ActivationArena;
#[cfg(test)]
pub(crate) use batch::lanes_attention_recorded;
pub(crate) use geometry::ProgramGeometry;
pub use narrow_kv::NarrowElement;
pub(crate) use planning::validation::require_kernel_geometry;
pub use program::DeviceProgram;
pub(crate) use program::MediaRows;
pub use prompt_scratch::Registry as PromptScratchRegistry;
pub(crate) use states::SharedPagedKv;
pub(crate) use states::{attention_states, positional_states, sparse_index_states, spec_profile};
pub use weights::activation::{ActivationDtype, BlockFp8Bf16};
pub use weights::{FusionWeights, ProgramWeights, PromptBoundary};

mod conv_prefill;

pub mod moe;
pub mod talker;
pub mod vocoder;

mod reset;

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use attention_decode::tests::taps as attention_prefill_taps;

#[cfg(test)]
pub(crate) use readout::sample_readout::{
    decode_rounds, fallback_lanes, sampled_rounds, with_device_sampling,
};

#[cfg(test)]
pub(crate) use small_gemm::{pool_f32_capture_records, with_pool_f32, with_precise_dense};

pub(crate) mod fp8_quant_reduction;

pub(crate) mod pool_gemv;

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use small_gemm::kernels as small_gemm_kernels;

#[cfg(test)]
pub(crate) use prefill_projection::{narrow_dense_captures, with_dense_reference};

#[cfg(all(test, feature = "cuda"))]
pub(crate) use lowered::parity::{assert_zero_mismatches, verify_captures};

mod norm_lowering;
mod norm_maximum;
#[cfg(test)]
pub(crate) use norm_maximum::{
    captures as norm_maximum_captures, consumptions as norm_maximum_consumptions,
    with_separate as with_separate_norm_maximum,
};

mod norm_fp4;

#[cfg(test)]
pub(crate) use norm_fp4::{
    captures as norm_fp4_captures, consumptions as norm_fp4_consumptions,
    with_separate as with_separate_norm_fp4,
};

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use tests::norm_fp4_kernel::kernels::norm_fp4 as norm_fp4_kernel_entry;

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use norm_lowering::fp4_columns as norm_fp4_columns;

#[cfg(test)]
pub(crate) mod tests;
