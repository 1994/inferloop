use infer_cuda_kernels::contract::target::Arch;
use infer_executor::{
    EncoderConcurrency, MAX_ENCODER_CONCURRENT_SEQS, derive_encoder_concurrency,
    roofline_concurrency_bound,
};

#[test]
fn mixed_precision_roofline_scales_with_compute_bandwidth_and_verification_rows() {
    assert_eq!(
        roofline_concurrency_bound(160, 20, 100, 10, 1).unwrap(),
        Some(80)
    );
    assert_eq!(
        roofline_concurrency_bound(160, 20, 200, 10, 1).unwrap(),
        Some(160)
    );
    assert_eq!(
        roofline_concurrency_bound(160, 20, 100, 20, 1).unwrap(),
        Some(40)
    );
    assert_eq!(
        roofline_concurrency_bound(160, 20, 100, 10, 3).unwrap(),
        Some(27)
    );
}
#[test]
fn incomplete_or_overflowing_roofline_facts_are_not_published() {
    assert_eq!(roofline_concurrency_bound(0, 0, 0, 0, 0).unwrap(), None);
    for data in [
        (0, 1, 1, 1, 1),
        (1, 1, 0, 1, 1),
        (1, 1, 1, 0, 1),
        (1, 1, 1, 1, 0),
    ] {
        assert!(roofline_concurrency_bound(data.0, data.1, data.2, data.3, data.4).is_err());
    }
    assert!(roofline_concurrency_bound(u128::MAX, 1, 2, 1, 1).is_err());
    assert_eq!(
        roofline_concurrency_bound(1, 1000, 1, 1000, 8).unwrap(),
        Some(1)
    );
}
#[test]
fn unknown_architectures_do_not_inherit_another_familys_tensor_rate() {
    assert!(Arch::from_sm(99, 9).tensor_rates().is_none());
    let ampere = Arch::Sm80.tensor_rates().unwrap();
    assert!(ampere.fp8.is_none() && ampere.fp4.is_none());
    let hopper = Arch::Sm90.tensor_rates().unwrap();
    assert!(hopper.fp4.is_none() && hopper.fp8.is_some());
    let b200 = Arch::Sm100.tensor_rates().unwrap();
    let b300 = Arch::Sm103.tensor_rates().unwrap();
    assert!(b200.fp4.unwrap() > b200.fp8.unwrap());
    assert!(b300.fp4.unwrap() > b200.fp4.unwrap());
    let blackwell = Arch::Sm120.tensor_rates().unwrap();
    assert!(blackwell.fp4.unwrap() > blackwell.fp8.unwrap());
}

#[test]
fn encoder_concurrency_scales_with_device_memory_sms_and_model_footprint() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let embedding_gemma_bytes_per_tok = 57_352;
    // Small 8 GiB GPU (6 GiB state budget, 46 SMs): bounded by memory, prevents OOM.
    let EncoderConcurrency {
        selected: selected_8g,
        memory_bound: mem_8g,
        compute_bound: sm_8g,
    } = derive_encoder_concurrency(6 * GIB, 46, embedding_gemma_bytes_per_tok).unwrap();
    assert_eq!(sm_8g, 128);
    assert!(mem_8g < sm_8g);
    assert_eq!(selected_8g, mem_8g);

    // Midrange 16 GiB GPU (14 GiB state budget, 58 SMs): bounded by SM tier (128).
    let EncoderConcurrency {
        selected: selected_16g,
        compute_bound: sm_16g,
        ..
    } = derive_encoder_concurrency(14 * GIB, 58, embedding_gemma_bytes_per_tok).unwrap();
    assert_eq!(sm_16g, 128);
    assert_eq!(selected_16g, 128);

    // High-end GPU (27 GiB+ state budget, 108..170 SMs): reaches protocol cap 256.
    let EncoderConcurrency {
        selected: selected_5090,
        ..
    } = derive_encoder_concurrency(27 * GIB, 170, embedding_gemma_bytes_per_tok).unwrap();
    assert_eq!(selected_5090, MAX_ENCODER_CONCURRENT_SEQS);

    // Larger hidden/layer encoder scales memory_bound down proportionally.
    let EncoderConcurrency {
        selected: selected_large,
        ..
    } = derive_encoder_concurrency(10 * GIB, 132, embedding_gemma_bytes_per_tok * 4).unwrap();
    assert!((1..64).contains(&selected_large));

    assert!(derive_encoder_concurrency(0, 108, embedding_gemma_bytes_per_tok).is_err());
    assert!(derive_encoder_concurrency(10 * GIB, 108, 0).is_err());
}
