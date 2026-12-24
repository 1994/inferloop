use super::super::cuda::{AutoProfileState, may_be_device_shortage, next_conservative_selection};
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
        gpu_memory_utilization: 0.9,
        autotune: true,
        device_timing: DeviceTimingMode::Off,
        device_timing_sample_every: None,
        media_limits: MediaLimits::default(),
        pool_capture: PoolCapture::AtLoad,
        tuned_pool_width: None,
    }
}

#[test]
fn staged_retry_drops_mtp_before_downgrading_bf16_attention() -> infer_core::Result<()> {
    let selection = sample_cuda_selection();
    let step1 = next_conservative_selection(
        &selection,
        AutoProfileState {
            mtp_active: true,
            bf16_attention: true,
        },
    );
    let (without_mtp, _) =
        step1.ok_or_else(|| Error::invalid("expected first fallback to drop MTP"))?;
    assert_eq!(
        without_mtp.num_speculative_tokens,
        Some(SpeculativeTokens::Depth(0))
    );
    assert_eq!(
        without_mtp.attention_profile,
        Some(CudaAttentionProfile::Bf16)
    );

    // If a non-MTP or post-MTP Bf16 attempt still fails on capacity, only then fall back to canonical.
    let selection_no_auto_bf16 = Selection {
        num_speculative_tokens: Some(SpeculativeTokens::Depth(0)),
        ..selection
    };
    let step2 = next_conservative_selection(
        &selection_no_auto_bf16,
        AutoProfileState {
            mtp_active: false,
            bf16_attention: true,
        },
    );
    let (canonical, _) =
        step2.ok_or_else(|| Error::invalid("expected second fallback to canonical"))?;
    assert_eq!(
        canonical.num_speculative_tokens,
        Some(SpeculativeTokens::Depth(0))
    );
    assert_eq!(
        canonical.attention_profile,
        Some(CudaAttentionProfile::Canonical)
    );
    Ok(())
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
