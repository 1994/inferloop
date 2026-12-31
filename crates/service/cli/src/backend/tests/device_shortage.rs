use super::super::cuda::{AutoProfileState, may_be_device_shortage, next_conservative_selection};
use super::super::defaults::resolve;
use super::super::{
    BackendChoice, CudaAttentionProfile, PoolCapture, Selection, SpeculativeTokens,
};
use infer_core::{Error, ErrorCode, Fault};
use infer_ir::DeviceTimingMode;
use infer_spi::media::MediaLimits;

fn sample_cuda_selection() -> Selection {
    Selection {
        kind: BackendChoice::Cuda,
        device: 0,
        num_gpu_blocks_override: None,
        block_size: None,
        max_num_batched_tokens: None,
        max_model_len: None,
        max_output_tokens: None,
        max_num_seqs: None,
        served_model_name: None,
        upload_staging_mib: None,
        num_speculative_tokens: None,
        draft_model: None,
        attention_profile: None,
        kv_cache_dtype: None,
        quantize_projections: super::super::QuantizeProjections::Off,
        gpu_memory_utilization: Some(0.9),
        autotune: true,
        device_timing: DeviceTimingMode::Off,
        device_timing_sample_every: None,
        media_limits: MediaLimits::default(),
        pool_capture: PoolCapture::AtLoad,
        tuned_pool_width: None,
    }
}

/// What the load reports for `selection` where MTP and BF16 attention are both supported.
fn automatic(selection: &Selection) -> AutoProfileState {
    let (depth, profile) = resolve(
        selection.num_speculative_tokens,
        selection.attention_profile,
        true,
    );
    AutoProfileState {
        mtp_active: selection.num_speculative_tokens.is_none()
            && selection.draft_model.is_none()
            && depth == SpeculativeTokens::Auto,
        bf16_attention: selection.attention_profile.is_none()
            && profile == CudaAttentionProfile::Bf16,
    }
}

/// Every configuration tried after `selection` while the device stays too small.
fn retries(
    mut selection: Selection,
) -> Vec<(Option<SpeculativeTokens>, Option<CudaAttentionProfile>)> {
    let mut tried = Vec::new();
    while let Some((next, _)) = next_conservative_selection(&selection, automatic(&selection)) {
        tried.push((next.num_speculative_tokens, next.attention_profile));
        assert!(tried.len() < 4, "the fallback does not end: {tried:?}");
        selection = next;
    }
    tried
}

#[test]
fn a_shortage_drops_mtp_then_bf16_attention() {
    let none = Some(SpeculativeTokens::Depth(0));
    let canonical = Some(CudaAttentionProfile::Canonical);
    assert_eq!(
        retries(sample_cuda_selection()),
        [(none, None), (none, canonical)]
    );
}

#[test]
fn a_shortage_keeps_what_the_caller_named() {
    let canonical = Some(CudaAttentionProfile::Canonical);
    let depth = Some(SpeculativeTokens::Depth(2));
    let explicit_depth = Selection {
        num_speculative_tokens: depth,
        ..sample_cuda_selection()
    };
    assert_eq!(retries(explicit_depth), [(depth, canonical)]);
    // An explicit depth 0 beside a draft package is rejected, so the retry must not add one.
    let draft = Selection {
        draft_model: Some("/models/draft".into()),
        ..sample_cuda_selection()
    };
    assert_eq!(retries(draft), [(None, canonical)]);
    let explicit_profile = Selection {
        attention_profile: Some(CudaAttentionProfile::Bf16),
        ..sample_cuda_selection()
    };
    assert_eq!(retries(explicit_profile), []);
}

#[test]
fn a_host_staging_fault_never_retries_as_a_device_shortage() {
    let staging = Error::from_fault(Fault::HostStagingExceeded {
        tensor: "model.language_model.embed_tokens.weight".to_owned(),
        bytes: 3,
        limit: 2,
    })
    .with_context("bind 851 backbone weights");
    assert_eq!(staging.code, ErrorCode::Capacity);
    assert!(!may_be_device_shortage(&staging));
}

#[test]
fn device_memory_faults_and_unclassified_capacity_retry_and_text_alone_does_not() {
    let out_of_memory = Error::from_fault(Fault::DeviceOutOfMemory {
        requested: Some(1 << 30),
        driver: "CUDA_ERROR_OUT_OF_MEMORY".to_owned(),
    });
    assert!(may_be_device_shortage(&out_of_memory));
    assert!(may_be_device_shortage(&Error::from_fault(
        Fault::DeviceMemoryShort {
            what: "the checkpoint payload".to_owned(),
            needed: 2,
            available: 1,
        }
    )));
    assert!(may_be_device_shortage(&Error::new(
        ErrorCode::Capacity,
        "KV pages"
    )));
    // Driver OOM is classified where it happens; its words alone no longer decide.
    assert!(!may_be_device_shortage(&Error::new(
        ErrorCode::Backend,
        "cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"
    )));
    assert!(!may_be_device_shortage(&Error::from_fault(
        Fault::TensorMissing {
            tensor: "lm_head.weight".to_owned(),
        }
    )));
}
