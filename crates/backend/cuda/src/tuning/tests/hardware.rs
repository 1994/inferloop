use super::super::hardware::{
    FAMILY_FP8_BLOCK, FAMILY_FP8_CHANNEL, FAMILY_NVFP4, HardwareContext, PrecisionPreference,
};
use super::super::tiles::{
    QUANT_GEMM_TILE, WIDE_PROMPT_COLUMNS, WIDE_PROMPT_GEMM_TILE_ROWS, derived_tile_for_hardware,
    rank_tiles_for_hardware,
};
use crate::device::DeviceProfile;
use infer_core::Result;
use infer_cuda_kernels::contract::target::{
    Arch, CUDA_11_8, CUDA_12_4, CUDA_12_8, CUDA_13_2, VendorLibAvailability,
};
use infer_ir::KernelTierStatus;

const GIB: u64 = 1024 * 1024 * 1024;
const SPEEDUP_EPSILON: f32 = 1e-4;

fn test_profile(arch: &str, sms: u32, memory_gib: u64) -> DeviceProfile {
    DeviceProfile {
        name: format!("test-{arch}"),
        architecture: arch.to_owned(),
        multiprocessors: sms,
        total_memory_bytes: memory_gib * GIB,
        memory_clock_khz: 1_593_000,
        memory_bus_width_bits: 5120,
        l2_cache_bytes: 50 * 1024 * 1024,
    }
}

#[test]
fn hardware_context_drives_hopper_ampere_ada_preferences() -> Result<()> {
    // H200 (Hopper sm_90, CUDA 12.8, cublas + cublasLt): FP8 preferred & channel Lt active.
    let h200 = HardwareContext::from_parts(
        test_profile("sm_90", 132, 141),
        Arch::Sm90,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )?;
    assert_eq!(h200.preferred_precision(), PrecisionPreference::Fp8);
    assert!(h200.prefers_fp8_fast_path());
    assert!(h200.prefers_fp8_channel_lt());
    assert!(!h200.prefers_nvfp4_fast_path());
    assert!(h200.supports_pdl());
    assert!((h200.fp8_speedup_over_bf16() - 2.0).abs() < SPEEDUP_EPSILON);
    assert_eq!(
        h200.family_status(FAMILY_FP8_BLOCK),
        KernelTierStatus::Active
    );

    // H200 missing cublasLt: custom FP8 block MMA stays active; channel Lt degrades.
    let h200_no_lt = HardwareContext::from_parts(
        test_profile("sm_90", 132, 141),
        Arch::Sm90,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability {
            cublas: true,
            cublas_lt: false,
        },
    )?;
    assert!(h200_no_lt.prefers_fp8_fast_path());
    assert!(!h200_no_lt.prefers_fp8_channel_lt());
    assert_eq!(
        h200_no_lt.family_status(FAMILY_FP8_CHANNEL),
        KernelTierStatus::Fallback
    );

    // A100 (Ampere sm_80, CUDA 12.8): BF16 preferred; no native FP8/NVFP4 fast path.
    let a100 = HardwareContext::from_parts(
        test_profile("sm_80", 108, 80),
        Arch::Sm80,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )?;
    assert_eq!(a100.preferred_precision(), PrecisionPreference::Bf16);
    assert!(!a100.prefers_fp8_fast_path());
    assert!(!a100.prefers_fp8_channel_lt());
    assert!((a100.fp8_speedup_over_bf16() - 1.0).abs() < SPEEDUP_EPSILON);

    // Ada (sm_89, CUDA 12.4): native FP8 active even though whitepaper tensor_rates are split.
    let ada = HardwareContext::from_parts(
        test_profile("sm_89", 128, 24),
        Arch::Sm89,
        CUDA_12_4,
        Some("driver-550".into()),
        VendorLibAvailability::all(),
    )?;
    assert_eq!(ada.preferred_precision(), PrecisionPreference::Fp8);
    assert!(ada.prefers_fp8_fast_path());
    assert!((ada.fp8_speedup_over_bf16() - 2.0).abs() < SPEEDUP_EPSILON);
    Ok(())
}

#[test]
fn hardware_context_drives_blackwell_and_driver_floor_preferences() -> Result<()> {
    // B200 (Blackwell DC sm_100, CUDA 12.8): NVFP4 preferred + FP8/NVFP4 fast paths active.
    let b200 = HardwareContext::from_parts(
        test_profile("sm_100", 148, 192),
        Arch::Sm100,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )?;
    assert_eq!(b200.preferred_precision(), PrecisionPreference::Nvfp4);
    assert!(b200.prefers_fp8_fast_path());
    assert!(b200.prefers_nvfp4_fast_path());
    assert!((b200.nvfp4_speedup_over_bf16() - 4.0).abs() < SPEEDUP_EPSILON);
    assert_eq!(b200.family_status(FAMILY_NVFP4), KernelTierStatus::Active);

    // RTX 5090 (Blackwell RTX sm_120, CUDA 13.2): NVFP4 + FP8 active.
    let rtx5090 = HardwareContext::from_parts(
        test_profile("sm_120", 170, 32),
        Arch::Sm120,
        CUDA_13_2,
        Some("driver-590".into()),
        VendorLibAvailability::all(),
    )?;
    assert_eq!(rtx5090.preferred_precision(), PrecisionPreference::Nvfp4);
    assert!(rtx5090.prefers_fp8_fast_path());
    assert!(rtx5090.prefers_nvfp4_fast_path());

    // Hopper on legacy CUDA 11.8: FP8 block kernel falls back to WMMA because CUDA 12.4+ is needed.
    let h200_old_driver = HardwareContext::from_parts(
        test_profile("sm_90", 132, 141),
        Arch::Sm90,
        CUDA_11_8,
        None,
        VendorLibAvailability::all(),
    )?;
    assert!(!h200_old_driver.prefers_fp8_fast_path());
    assert!(!h200_old_driver.has_persistent_driver());
    Ok(())
}

#[test]
fn rank_tiles_prefers_wide_fp8_tiles_when_sms_are_saturated() -> Result<()> {
    let h200 = HardwareContext::from_parts(
        test_profile("sm_90", 132, 141),
        Arch::Sm90,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )?;
    let a100 = HardwareContext::from_parts(
        test_profile("sm_80", 108, 80),
        Arch::Sm80,
        CUDA_12_8,
        Some("driver-570".into()),
        VendorLibAvailability::all(),
    )?;

    // At M=384, N=8192 -> 128x128 yields 3*64=192 >= 132 SMs on H200, so native FP8 prefers 128x128.
    assert_eq!(
        derived_tile_for_hardware(384, 8192, &h200),
        [WIDE_PROMPT_GEMM_TILE_ROWS, WIDE_PROMPT_COLUMNS]
    );
    // Non-native-FP8 A100 stays on 128x64 for M=384, N=8192 (< WIDE_PROMPT_ROWS=512).
    assert_eq!(
        derived_tile_for_hardware(384, 8192, &a100),
        [WIDE_PROMPT_GEMM_TILE_ROWS, QUANT_GEMM_TILE[1]]
    );

    let mut h200_tiles = [
        [16, 64],
        [16, 128],
        [64, 64],
        [64, 128],
        [128, 64],
        [128, 128],
    ];
    rank_tiles_for_hardware(&mut h200_tiles, 384, 8192, &h200);
    assert_eq!(h200_tiles[0], [128, 128]);
    assert_eq!(h200_tiles[1], [64, 128]);
    assert_eq!(h200_tiles[2], [128, 64]);

    let mut a100_tiles = [
        [16, 64],
        [16, 128],
        [64, 64],
        [64, 128],
        [128, 64],
        [128, 128],
    ];
    rank_tiles_for_hardware(&mut a100_tiles, 384, 8192, &a100);
    assert_eq!(a100_tiles[0], [128, 64]);

    // Narrow output N=48 never prioritizes N=128 over N=64.
    let mut narrow_tiles = [[64, 64], [128, 64]];
    rank_tiles_for_hardware(&mut narrow_tiles, 512, 48, &h200);
    assert_eq!(narrow_tiles[0], [64, 64]);
    Ok(())
}
