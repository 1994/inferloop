//! Fixed device activations and captured, model-independent tensor operations.
pub(crate) mod arena;
mod batch;
pub use batch::BatchOutput;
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
pub(crate) mod encoder;
#[cfg_attr(
    not(all(test, feature = "cuda")),
    expect(
        dead_code,
        reason = "the audio tower (omni plan OM1c) is the first production caller"
    )
)]
pub(crate) mod encoder_graph;
#[cfg_attr(
    not(all(test, feature = "cuda")),
    expect(
        dead_code,
        reason = "the audio tower (omni plan OM1c) is the first production caller"
    )
)]
pub(crate) mod encoder_stem;
#[cfg(test)]
#[cfg(feature = "cuda")]
mod encoder_tests;
mod encoder_vision;
pub(crate) mod fp8_gemm;
pub(crate) mod fusion_batch;
pub(crate) mod kernels;
pub(crate) mod linear_batch;
mod metadata;
pub(crate) mod narrow_kv;
pub(crate) mod nvfp4_gemm;
pub(crate) mod prefill_burst;
#[cfg(test)]
pub(crate) mod prefill_demand_tests;
pub(crate) mod prefill_gemm;
mod prefill_projection;
mod profile;
mod program;
mod projection_lowering;
pub(crate) mod prompt_logits;
pub(crate) mod prompt_scratch;
mod recurrent;
mod recurrent_checkpoint;
mod recurrent_lowering;
pub(crate) mod recurrent_prefill;
pub(crate) mod shaped;
pub(crate) mod slot_batch;
mod slot_commit;
mod slot_convolution;
mod slot_recurrent;
mod slot_rope;
mod slot_states;
mod slot_verify;
mod slot_verify_attention;
mod small_gemm;
mod validation;
pub use arena::ActivationArena;
pub use narrow_kv::NarrowElement;
pub use program::{DeviceProgram, FusionWeights, ProgramWeights};
pub(crate) use program::{
    MediaRows, ProgramGeometry, SharedPagedKv, attention_states, sparse_index_states,
    spec_state_bytes,
};
pub use prompt_scratch::Registry as PromptScratchRegistry;
pub(crate) use validation::require_kernel_geometry;

mod conv_prefill;

pub mod moe;

mod reset;

pub(crate) mod exact_lm_head;
pub(crate) mod greedy;

mod token_readout;

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) use attention_decode::taps_tests as attention_prefill_taps;

#[cfg(test)]
pub(crate) use small_gemm::{pool_f32_capture_records, with_pool_f32, with_precise_dense};

pub(crate) mod fp8_quant_reduction;

pub(crate) mod pool_gemv;

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) use small_gemm::kernels as small_gemm_kernels;

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) mod gated_norm_discovery_tests;

#[cfg(test)]
pub(crate) use prefill_projection::{narrow_dense_captures, with_dense_reference};

#[cfg(test)]
mod pooled_verify_model_tests;

mod norm_lowering;
mod norm_maximum;
#[cfg(test)]
pub(crate) use norm_maximum::{
    captures as norm_maximum_captures, consumptions as norm_maximum_consumptions,
    with_separate as with_separate_norm_maximum,
};

mod norm_fp4;
#[cfg(test)]
#[cfg(feature = "cuda")]
mod norm_fp4_kernel_tests;

#[cfg(test)]
pub(crate) use norm_fp4::{
    captures as norm_fp4_captures, consumptions as norm_fp4_consumptions,
    with_separate as with_separate_norm_fp4,
};

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) use norm_fp4_kernel_tests::kernels::norm_fp4 as norm_fp4_kernel_entry;

#[cfg(test)]
#[cfg(feature = "cuda")]
pub(crate) use norm_fp4::eligible_columns as norm_fp4_columns;
