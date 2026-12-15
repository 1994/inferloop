use crate::contract::catalog::{
    ATTENTION_PREFILL_FLASHINFER_BF16, SPARSE_ATTENTION_FLASHINFER_QSA,
};
use crate::contract::target::{
    Arch, COMPATIBILITY, CUDA_11_8, CUDA_12_0, CUDA_12_4, CUDA_12_8, CUDA_13_2, ImageKernel,
    cuda_compatibility_matrix,
};
use infer_core::Result;
use infer_ir::{DType, KernelTierStatus, VendorLibAvailability, format_cuda_driver};

#[test]
fn maps_known_and_unknown_compute_capabilities() {
    assert_eq!(Arch::from_sm(8, 9), Arch::Sm89);
    assert_eq!(Arch::from_sm(9, 0), Arch::Sm90);
    assert_eq!(Arch::from_sm(10, 1), Arch::Sm101);
    assert_eq!(Arch::from_sm(10, 3), Arch::Sm103);
    assert_eq!(Arch::from_sm(12, 0), Arch::Sm120);
    assert_eq!(Arch::from_sm(12, 1), Arch::Sm121);
    assert_eq!(Arch::from_sm(9, 1), Arch::Other { major: 9, minor: 1 });
}

#[test]
fn names_architectures_for_manifests() {
    assert_eq!(Arch::Sm89.name(), "sm_89");
    assert_eq!(Arch::Sm100.name(), "sm_100");
    assert_eq!(Arch::Sm101.name(), "sm_101");
    assert_eq!(Arch::Sm121.name(), "sm_121");
    assert_eq!(Arch::Other { major: 9, minor: 1 }.name(), "sm_91");
}

#[test]
fn parses_driver_names_and_rejects_anything_else() {
    assert_eq!(Arch::from_sm_name("sm_89"), Some(Arch::Sm89));
    assert_eq!(Arch::from_sm_name("sm_120"), Some(Arch::Sm120));
    assert_eq!(Arch::from_sm_name("sm_121"), Some(Arch::Sm121));
    assert_eq!(
        Arch::from_sm_name("sm_130"),
        Some(Arch::Other {
            major: 13,
            minor: 0
        })
    );
    assert_eq!(Arch::from_sm_name("sm_"), None);
    assert_eq!(Arch::from_sm_name("sm_90a"), None);
    assert_eq!(Arch::from_sm_name("gpu_89"), None);
}

#[test]
fn image_program_selection_uses_compute_capability_and_driver() -> Result<()> {
    assert_eq!(Arch::Sm70.image_kernel(13_040)?, None);
    for sm in [
        "sm_75", "sm_80", "sm_89", "sm_90", "sm_100", "sm_120", "sm_130",
    ] {
        let arch = Arch::from_sm_name(sm).ok_or_else(|| infer_core::Error::invalid(sm))?;
        assert_eq!(arch.image_kernel(13_040)?, Some(ImageKernel::Fatbin));
    }
    assert_eq!(Arch::Sm120.image_kernel(12_000)?, Some(ImageKernel::Fatbin));
    assert!(Arch::Sm80.image_kernel(11_070).is_err());
    assert_eq!(Arch::from_sm(6, 9).image_kernel(13_040)?, None);
    Ok(())
}

#[test]
fn native_fp4_is_a_capability_not_a_storage_policy() {
    for blackwell in [
        Arch::Sm100,
        Arch::Sm101,
        Arch::Sm103,
        Arch::Sm120,
        Arch::Sm121,
        Arch::from_sm(13, 0),
    ] {
        assert!(blackwell.supports_compute(DType::Fp4E2M1));
        assert!(blackwell.supports_compute(DType::Fp8E4M3));
        assert!(blackwell.require_native_nvfp4().is_ok());
    }
    for fp8_only in [Arch::Sm89, Arch::Sm90] {
        assert!(fp8_only.supports_compute(DType::Fp8E4M3));
        assert!(!fp8_only.supports_compute(DType::Fp4E2M1));
        assert!(fp8_only.require_native_nvfp4().is_err());
    }
    for bf16_only in [Arch::Sm75, Arch::Sm80, Arch::Sm86] {
        assert!(!bf16_only.supports_compute(DType::Fp4E2M1));
        assert!(!bf16_only.supports_compute(DType::Fp8E4M3));
        assert!(bf16_only.supports_compute(DType::Bf16));
        assert!(bf16_only.require_native_nvfp4().is_err());
    }
}

#[test]
fn specialized_facts_stay_unknown_until_sourced() {
    assert!(!Arch::Sm70.has_simt_artifacts());
    assert!(!Arch::Sm75.has_simt_artifacts());
    assert!(Arch::Sm80.has_simt_artifacts());
    assert!(Arch::Sm89.has_simt_artifacts());
    assert!(Arch::Sm90.has_simt_artifacts());
    assert!(Arch::Sm100.has_simt_artifacts());
    assert!(Arch::Sm120.has_simt_artifacts());
    assert!(Arch::Sm89.tensor_rates().is_none());
}

#[test]
fn hardware_support_table_reports_kernel_tiers_and_roofline_rates() {
    let a100 = Arch::Sm80.hardware_support();
    assert!(a100.kernels.fatbins_sm75 && a100.kernels.fatbins_sm80);
    assert!(
        !a100.kernels.pdl_and_clusters
            && a100.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16)
            && a100.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA)
            && !a100.kernels.native_fp8
    );
    let a100_rates = a100.tensor_rates.expect("Sm80 tensor rates");
    assert!(a100_rates.fp8.is_none() && a100_rates.fp4.is_none());

    let h200 = Arch::Sm90.hardware_support();
    assert!(
        h200.kernels.pdl_and_clusters
            && h200.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16)
            && h200.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA)
            && h200.kernels.native_fp8
    );
    assert!(!h200.kernels.native_nvfp4);
    let h200_rates = h200.tensor_rates.expect("Sm90 tensor rates");
    assert!(h200_rates.fp8.is_some() && h200_rates.fp4.is_none());

    let b200 = Arch::Sm100.hardware_support();
    let b300 = Arch::Sm103.hardware_support();
    assert!(
        b200.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16)
            && b200.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA)
            && b200.kernels.native_nvfp4
            && b200.kernels.pdl_and_clusters
    );
    assert!(
        b300.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16)
            && b300.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA)
            && b300.kernels.native_nvfp4
            && b300.kernels.pdl_and_clusters
    );
    let b200_rates = b200.tensor_rates.expect("Sm100 tensor rates");
    let b300_rates = b300.tensor_rates.expect("Sm103 tensor rates");
    assert!(b300_rates.fp4.expect("Sm103 fp4") > b200_rates.fp4.expect("Sm100 fp4"));
    assert_eq!(b200_rates.fp8, b300_rates.fp8);

    let rtx5090 = Arch::Sm120.hardware_support();
    assert!(
        rtx5090.arch.admits(&ATTENTION_PREFILL_FLASHINFER_BF16)
            && rtx5090.arch.admits(&SPARSE_ATTENTION_FLASHINFER_QSA)
            && rtx5090.kernels.simt_attention
    );
    assert!(rtx5090.kernels.native_nvfp4);
    assert!(h200.kernels.simt_attention && a100.kernels.simt_attention);

    let rtx5090_rates = rtx5090.tensor_rates.expect("Sm120 tensor rates");
    let future = Arch::from_sm(13, 0).hardware_support();
    assert!(
        future.kernels.fatbins_sm75
            && future.kernels.fatbins_sm80
            && future.kernels.pdl_and_clusters
            && future.kernels.native_fp8
            && future.kernels.native_nvfp4
            && future.kernels.fused_draft
            && future.kernels.narrow_dense
    );
    assert!(future.tensor_rates.is_none());
    let gb10_rates = Arch::Sm121.tensor_rates().expect("Sm121 tensor rates");
    assert_eq!(gb10_rates, rtx5090_rates);
}

#[test]
fn kernel_matrix_reports_flashinfer_and_roofline_tiers() {
    let h200_matrix = Arch::Sm90.kernel_matrix();
    assert_eq!(h200_matrix.architecture, "sm_90");
    assert_eq!(
        h200_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "flashinfer_prefill")
            .map(|t| t.status),
        Some(KernelTierStatus::Active)
    );
    assert_eq!(
        h200_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "roofline_concurrency")
            .map(|t| t.status),
        Some(KernelTierStatus::Active)
    );
    assert_eq!(
        h200_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "native_nvfp4")
            .map(|t| t.status),
        Some(KernelTierStatus::Unsupported)
    );

    let ada_matrix = Arch::Sm89.kernel_matrix();
    assert_eq!(ada_matrix.architecture, "sm_89");
    assert_eq!(
        ada_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "flashinfer_prefill")
            .map(|t| t.status),
        Some(KernelTierStatus::Active)
    );
    assert_eq!(
        ada_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "roofline_concurrency")
            .map(|t| t.status),
        Some(KernelTierStatus::Fallback)
    );
    let volta_matrix = Arch::Sm70.kernel_matrix();
    assert_eq!(
        volta_matrix
            .tiers
            .iter()
            .find(|t| t.tier == "flashinfer_prefill")
            .map(|t| t.status),
        Some(KernelTierStatus::Fallback)
    );
}

#[test]
fn centralized_capabilities_cover_all_ampere_plus_and_generations() {
    assert!(!Arch::Sm75.qualifies_fused_draft() && !Arch::Sm75.qualifies_narrow_dense());
    assert_eq!(Arch::from_sm(6, 1).tensor_core_generation(), None);
    assert_eq!(Arch::Sm70.tensor_core_generation(), Some(1));
    assert_eq!(Arch::Sm75.tensor_core_generation(), Some(2));
    for (arch, expected_gen) in [
        (Arch::Sm80, 3),
        (Arch::Sm86, 3),
        (Arch::Sm89, 4),
        (Arch::Sm90, 4),
        (Arch::Sm100, 5),
        (Arch::Sm101, 5),
        (Arch::Sm103, 5),
        (Arch::Sm120, 5),
        (Arch::Sm121, 5),
        (Arch::from_sm(13, 0), 5),
    ] {
        assert!(arch.qualifies_fused_draft(), "{arch:?} fused draft");
        assert!(arch.qualifies_narrow_dense(), "{arch:?} narrow dense");
        assert!(arch.supports_encoder_ops(), "{arch:?} encoder ops");
        assert_eq!(arch.tensor_core_generation(), Some(expected_gen));
    }
}

#[test]
fn encoder_ops_support_ampere_and_newer_architectures() {
    assert!(!Arch::Sm70.supports_encoder_ops());
    assert!(!Arch::Sm75.supports_encoder_ops());
    for arch in [
        Arch::Sm80,
        Arch::Sm86,
        Arch::Sm89,
        Arch::Sm90,
        Arch::Sm100,
        Arch::Sm101,
        Arch::Sm103,
        Arch::Sm120,
        Arch::Sm121,
        Arch::from_sm(13, 0),
    ] {
        assert!(
            arch.supports_encoder_ops(),
            "{arch:?} should support encoder ops"
        );
    }
}

#[test]
fn cartesian_compatibility_matrix_resolves_arch_driver_and_vendor_libs() {
    assert_eq!(format_cuda_driver(0), "driver unavailable");
    assert_eq!(format_cuda_driver(CUDA_12_4), "CUDA 12.4");
    assert_eq!(format_cuda_driver(13_050), "CUDA 13.5");

    // Ampere (sm_80) + CUDA 12.4: native FP8 falls back to BF16 wmma while Ampere fast paths stay active.
    let a100 = Arch::Sm80.resolve_compatibility(CUDA_12_4, VendorLibAvailability::all());
    assert_eq!(a100.len(), COMPATIBILITY.len());
    let fp8_blk = a100
        .iter()
        .find(|e| e.family == "fp8_block_gemm")
        .expect("fp8_block_gemm entry");
    assert_eq!(fp8_blk.status, KernelTierStatus::Fallback);
    assert!(fp8_blk.variant.contains("bf16 wmma"));
    assert!(
        fp8_blk
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("sm_89+"))
    );
    assert_eq!(
        a100.iter()
            .find(|e| e.family == "fused_draft")
            .expect("fused_draft")
            .status,
        KernelTierStatus::Active
    );

    // Hopper (sm_90) + CUDA 12.4 without cublasLt: fp8_block_gemm stays native fast, fp8_channel falls back cleanly.
    let h200_no_lt = Arch::Sm90.resolve_compatibility(
        CUDA_12_4,
        VendorLibAvailability {
            cublas: true,
            cublas_lt: false,
        },
    );
    assert_eq!(
        h200_no_lt
            .iter()
            .find(|e| e.family == "fp8_block_gemm")
            .expect("fp8_block_gemm")
            .status,
        KernelTierStatus::Active
    );
    let fp8_ch = h200_no_lt
        .iter()
        .find(|e| e.family == "fp8_channel_gemm")
        .expect("fp8_channel_gemm");
    assert_eq!(fp8_ch.status, KernelTierStatus::Fallback);
    assert!(
        fp8_ch
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("cublasLt"))
    );
    let nvfp4 = h200_no_lt
        .iter()
        .find(|e| e.family == "nvfp4_gemm")
        .expect("nvfp4_gemm");
    assert_eq!(nvfp4.status, KernelTierStatus::Fallback);
    assert!(
        nvfp4
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("sm_100+"))
    );

    // Hopper (sm_90) on CUDA 12.0 (older than 12.4): fp8_block_gemm falls back due to driver tier.
    let h200_old_drv = Arch::Sm90.resolve_compatibility(CUDA_12_0, VendorLibAvailability::all());
    let fp8_old = h200_old_drv
        .iter()
        .find(|e| e.family == "fp8_block_gemm")
        .expect("fp8_block_gemm");
    assert_eq!(fp8_old.status, KernelTierStatus::Fallback);
    assert!(
        fp8_old
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("CUDA 12.4"))
    );

    // Blackwell DC / Ultra / RTX / DGX Spark + CUDA 12.8+: all declared families active.
    for blackwell in [Arch::Sm100, Arch::Sm103, Arch::Sm120, Arch::Sm121] {
        let resolved = blackwell.resolve_compatibility(CUDA_12_8, VendorLibAvailability::all());
        assert!(
            resolved
                .iter()
                .all(|e| e.status == KernelTierStatus::Active),
            "{blackwell:?} + CUDA 12.8 should activate all families: {resolved:?}"
        );
    }

    // Old driver (CUDA 11.8) on RTX 5090 still downgrades native FP8/FP4 cleanly.
    let rtx5090_cu118 = Arch::Sm120.resolve_compatibility(CUDA_11_8, VendorLibAvailability::all());
    assert_eq!(
        rtx5090_cu118
            .iter()
            .find(|e| e.family == "nvfp4_gemm")
            .expect("nvfp4")
            .status,
        KernelTierStatus::Fallback
    );

    // Matrix builder emits 9 architectures x 4 driver tiers = 36 rows.
    let matrix = cuda_compatibility_matrix(VendorLibAvailability::all());
    assert_eq!(matrix.len(), 36);
    assert_eq!(matrix[0].architecture, "sm_75");
    assert_eq!(matrix.last().expect("last").architecture, "sm_121");
    assert_eq!(matrix.last().expect("last").driver_api, CUDA_13_2);
}
