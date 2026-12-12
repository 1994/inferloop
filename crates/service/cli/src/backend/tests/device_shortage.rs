use super::super::cuda::may_be_device_shortage;
use infer_core::{Error, ErrorCode, Fault};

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
