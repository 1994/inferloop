//! The AOT / fatbin kernel families: implemented families launch driver-only multi-arch fatbins;
//! remaining families report unsupported until migrated off `tile`.
use crate::contract::Kernels;

cfg_select! {
    all(feature = "fatbin", target_os = "linux") => {
        use super::{
            attention::{FatbinAttention, preload as preload_attention},
            block_residual::FatbinBlockResidual,
            core_module::core_entries,
            draft::{FatbinDraft, preload as preload_draft},
            encoder::FatbinEncoder,
            mlp::FatbinMlp,
            moe::{FatbinMoe, preload as preload_moe},
            norm::FatbinNorm,
            ple::FatbinPle,
            projection::{FatbinProjection, preload as preload_projection},
            recurrent::{FatbinRecurrent, preload as preload_recurrent},
            recurrent_pool::FatbinRecurrentPool,
            rope::FatbinRope,
            sampling::FatbinSampling,
            state::FatbinState,
            stream_residual::{FatbinStreamResidual, preload as preload_hyper},
            vision::{FatbinVision, preload as preload_vision},
        };
    }
    _ => {
        use crate::contract::{
            Attention, BlockResidual, Draft, Encoder, Mlp, Moe, Norm, PleOps, Projection,
            Recurrent, RecurrentPool, Rope, Sampling, State, StreamResidualOps, Vision,
        };

        /// A family whose methods all report they are not provided.
        struct Unavailable;

        impl Vision for Unavailable {}
        impl Draft for Unavailable {}
        impl Attention for Unavailable {}
        impl Projection for Unavailable {}
        impl Rope for Unavailable {}
        impl Norm for Unavailable {}
        impl Mlp for Unavailable {}
        impl State for Unavailable {}
        impl Moe for Unavailable {}
        impl Sampling for Unavailable {}
        impl Recurrent for Unavailable {}
        impl RecurrentPool for Unavailable {}
        impl BlockResidual for Unavailable {}
        impl Encoder for Unavailable {}
        impl StreamResidualOps for Unavailable {}
        impl PleOps for Unavailable {}
    }
}

/// The AOT / fatbin kernels of one device.
#[must_use]
pub fn kernels(ordinal: usize) -> Kernels {
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let _ = core_entries(ordinal);
            preload_attention(ordinal);
            preload_vision(ordinal);
            preload_draft(ordinal);
            preload_moe(ordinal);
            preload_hyper(ordinal);
            preload_recurrent(ordinal);
            let _ = preload_projection(ordinal);
            Kernels {
                vision: Box::new(FatbinVision::new(ordinal)),
                draft: Box::new(FatbinDraft::new(ordinal)),
                attention: Box::new(FatbinAttention::new(ordinal)),
                projection: Box::new(FatbinProjection::new(ordinal)),
                rope: Box::new(FatbinRope::new(ordinal)),
                norm: Box::new(FatbinNorm::new(ordinal)),
                mlp: Box::new(FatbinMlp::new(ordinal)),
                state: Box::new(FatbinState::new(ordinal)),
                recurrent: Box::new(FatbinRecurrent::new(ordinal)),
                recurrent_pool: Box::new(FatbinRecurrentPool::new(ordinal)),
                moe: Box::new(FatbinMoe::new(ordinal)),
                sampling: Box::new(FatbinSampling::new(ordinal)),
                block_residual: Box::new(FatbinBlockResidual::new(ordinal)),
                encoder: Box::new(FatbinEncoder::new(ordinal)),
                stream_residual: Box::new(FatbinStreamResidual::new(ordinal)),
                ple: Box::new(FatbinPle::new(ordinal)),
            }
        }
        _ => {
            let _ = ordinal;
            Kernels {
                vision: Box::new(Unavailable),
                draft: Box::new(Unavailable),
                attention: Box::new(Unavailable),
                projection: Box::new(Unavailable),
                rope: Box::new(Unavailable),
                norm: Box::new(Unavailable),
                mlp: Box::new(Unavailable),
                state: Box::new(Unavailable),
                recurrent: Box::new(Unavailable),
                recurrent_pool: Box::new(Unavailable),
                moe: Box::new(Unavailable),
                sampling: Box::new(Unavailable),
                block_residual: Box::new(Unavailable),
                encoder: Box::new(Unavailable),
                stream_residual: Box::new(Unavailable),
                ple: Box::new(Unavailable),
            }
        }
    }
}
