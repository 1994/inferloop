//! The AOT / fatbin kernel families: implemented families launch driver-only multi-arch fatbins;
//! remaining families report unsupported until migrated off `tile`.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use super::{
    attention::{FatbinAttention, preload as preload_attention},
    block_residual::FatbinBlockResidual,
    core_module::core_entries,
    draft::{FatbinDraft, preload as preload_draft},
    encoder::FatbinEncoder,
    hyper_connection::{FatbinHyperConnection, preload as preload_hyper},
    mlp::FatbinMlp,
    moe::{FatbinMoe, preload as preload_moe},
    norm::FatbinNorm,
    ple::FatbinPle,
    recurrent::{FatbinRecurrent, preload as preload_recurrent},
    recurrent_pool::FatbinRecurrentPool,
    rope::FatbinRope,
    sampling::FatbinSampling,
    state::FatbinState,
    vision::{FatbinVision, preload as preload_vision},
};
use crate::contract::{
    Attention, BlockResidual, Draft, Encoder, HyperConnectionOps, Kernels, Mlp, Moe, Norm, PleOps,
    Projection, Recurrent, RecurrentPool, Rope, Sampling, State, Vision,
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
impl HyperConnectionOps for Unavailable {}
impl PleOps for Unavailable {}

/// The AOT / fatbin kernels of one device.
#[must_use]
pub fn kernels(ordinal: usize) -> Kernels {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        let _ = core_entries(ordinal);
        preload_attention(ordinal);
        preload_vision(ordinal);
        preload_draft(ordinal);
        preload_moe(ordinal);
        preload_hyper(ordinal);
        preload_recurrent(ordinal);
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    let _ = ordinal;
    Kernels {
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        vision: Box::new(FatbinVision::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        vision: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        draft: Box::new(FatbinDraft::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        draft: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        attention: Box::new(FatbinAttention::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        attention: Box::new(Unavailable),
        projection: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        rope: Box::new(FatbinRope::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        rope: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        norm: Box::new(FatbinNorm::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        norm: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        mlp: Box::new(FatbinMlp::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        mlp: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        state: Box::new(FatbinState::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        state: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        recurrent: Box::new(FatbinRecurrent::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        recurrent: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        recurrent_pool: Box::new(FatbinRecurrentPool::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        recurrent_pool: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        moe: Box::new(FatbinMoe::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        moe: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        sampling: Box::new(FatbinSampling::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        sampling: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        block_residual: Box::new(FatbinBlockResidual::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        block_residual: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        encoder: Box::new(FatbinEncoder::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        encoder: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        hyper_connection: Box::new(FatbinHyperConnection::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        hyper_connection: Box::new(Unavailable),
        #[cfg(all(feature = "fatbin", target_os = "linux"))]
        ple: Box::new(FatbinPle::new(ordinal)),
        #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
        ple: Box::new(Unavailable),
    }
}
