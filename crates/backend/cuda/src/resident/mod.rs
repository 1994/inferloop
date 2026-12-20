//! Fixed device activations and captured, model-independent tensor operations.
pub(crate) mod arena;
mod batch;
pub use batch::BatchOutput;
pub(crate) use batch::{BatchReadout, LaneReadout};
mod attention;
mod attention_decode;
pub(crate) mod attention_lanes;
pub(crate) mod attention_mma;
pub(crate) mod attention_oxide;
pub(crate) mod attention_prefill;
mod batch_projection;
pub(crate) mod buffers;
pub(crate) use buffers::buffer as tensor_buffer;
mod attention_lowering;
pub(crate) mod capacity;
mod capture;
mod capture_attention;
mod capture_block_residual;
mod capture_checkpoint;
mod capture_hyper_connection;
pub(crate) mod capture_ple;
mod capture_rope;
mod capture_sparse_attention;
mod capture_state;
mod dense_group;
pub(crate) mod dflash2;
pub(crate) mod dispatch_audit;
pub(crate) mod draft_quote;
pub(crate) mod encoder;
pub(crate) mod encoder_graph;
pub(crate) mod encoder_stem;
mod encoder_vision;
pub(crate) mod fp8_gemm;
pub(crate) mod fusion_batch;
pub(crate) mod kernels;
pub(crate) mod linear_batch;
mod metadata;
pub(crate) mod narrow_kv;
pub(crate) mod norm_rope;
pub(crate) mod nvfp4_gemm;
pub(crate) mod prefill_burst;
pub(crate) mod prefill_gemm;
mod prefill_projection;
pub(crate) mod profile;
mod program;
mod projection_lowering;
pub(crate) mod prompt_logits;
pub(crate) mod prompt_scratch;
pub mod ragged_batch;
#[cfg_attr(
    not(all(test, feature = "cuda-tile")),
    expect(dead_code, reason = "Wired into CudaExecutor in A1-4 (#508)")
)]
pub(crate) mod ragged_program;
mod recurrent;
mod recurrent_checkpoint;
mod recurrent_lowering;
pub(crate) mod recurrent_prefill;
pub(crate) mod shaped;
pub(crate) mod slot_batch;
mod slot_commit;
mod slot_convolution;
mod slot_recurrent;
mod slot_replay;
mod slot_rope;
mod slot_states;
mod slot_verify;
mod slot_verify_attention;
mod small_gemm;
mod validation;
pub use arena::{ActivationArena, ActivationDtype};
pub use narrow_kv::NarrowElement;
pub use program::{DeviceProgram, FusionWeights, ProgramWeights};
pub(crate) use program::{
    MediaRows, ProgramGeometry, SharedPagedKv, attention_states, positional_states,
    sparse_index_states, spec_profile,
};
pub use prompt_scratch::Registry as PromptScratchRegistry;
pub(crate) use validation::require_kernel_geometry;

mod conv_prefill;

pub mod moe;

mod reset;

pub(crate) mod exact_lm_head;
pub(crate) mod greedy;

mod sample_readout;
mod token_readout;

#[cfg(test)]
#[cfg(feature = "cuda-tile")]
pub(crate) use attention_decode::tests::taps as attention_prefill_taps;

#[cfg(test)]
pub(crate) use sample_readout::{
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
pub(crate) use norm_fp4::eligible_columns as norm_fp4_columns;

#[cfg(test)]
pub(crate) mod tests;
