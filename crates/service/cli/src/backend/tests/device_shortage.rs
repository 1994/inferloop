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
fn unclassified_capacity_and_driver_oom_still_retry() {
    assert!(may_be_device_shortage(&Error::new(
        ErrorCode::Capacity,
        "KV pages"
    )));
    assert!(may_be_device_shortage(&Error::new(
        ErrorCode::Backend,
        "cuMemAlloc: CUDA_ERROR_OUT_OF_MEMORY"
    )));
    assert!(!may_be_device_shortage(&Error::invalid("bad config")));
}
