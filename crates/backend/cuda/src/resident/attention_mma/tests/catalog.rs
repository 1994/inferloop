use crate::resident::attention_mma::Arithmetic;
use crate::resident::attention_mma::catalog::*;
use infer_core::Result;
#[test]
fn hardware_candidates_cover_sm80_plus_architectures() {
    for supported_arch in [
        "sm_80", "sm_86", "sm_89", "sm_100", "sm_103", "sm_120", "sm_130",
    ] {
        assert_eq!(Variant::candidates(supported_arch), &[Variant::FlashInfer]);
    }
    assert_eq!(
        Variant::candidates("sm_90"),
        &[
            Variant::FlashInferFa3,
            Variant::CutlassFmha,
            Variant::FlashInfer,
        ]
    );
    for unsupported in ["sm_70", "sm_75", "sm_", "invalid", ""] {
        assert_eq!(Variant::candidates(unsupported), []);
    }
    assert_eq!(Variant::FlashInfer.name(), "flashinfer");
    assert_eq!(Variant::FlashInferFa3.name(), "flashinfer-fa3");
    assert_eq!(Variant::CutlassFmha.name(), "cutlass-fmha");
    assert!(Variant::CutlassFmha.supports_geometry(64));
    assert!(Variant::CutlassFmha.supports_geometry(128));
    assert!(!Variant::CutlassFmha.supports_geometry(256));
    assert!(Variant::FlashInferFa3.supports_geometry(256));
}

#[test]
fn hopper_settles_on_fa3_without_a_timing_search() {
    assert_eq!(Variant::contenders("sm_90"), &[Variant::FlashInferFa3]);
    assert!(Variant::FlashInferFa3.settled());
    for searched in ["sm_80", "sm_89", "sm_100", "sm_120"] {
        assert_eq!(Variant::contenders(searched), Variant::candidates(searched));
    }
    assert!(!Variant::FlashInfer.settled());
    assert!(!Variant::CutlassFmha.settled());
}

#[test]
fn dynamic_width_supports_gqa_and_head_dims_64_128_256() {
    for lanes in [64, 128, 256, 512, 1024, 4096, 65536] {
        assert!(geometry(24, 4, 256, lanes, 0));
        assert!(geometry(16, 2, 256, lanes, 2048));
        assert!(geometry(16, 2, 128, lanes, 2048));
        assert!(geometry(8, 2, 64, lanes, 0));
    }
    for (heads, kv, dim, lanes, window) in [
        (24, 4, 256, 0, 0),
        (24, 4, 256, 63, 0),
        (24, 7, 256, 256, 0),
        (0, 4, 256, 256, 0),
        (24, 0, 256, 256, 0),
        (24, 4, 192, 256, 0),
        (24, 4, 256, 256, usize::MAX),
    ] {
        assert!(!geometry(heads, kv, dim, lanes, window));
    }
    assert!(!geometry(24, 4, 256, usize::MAX, 0));
}

#[test]
fn scratch_charge_scales_with_geometry_and_rejects_overflow() -> Result<()> {
    let fixed = workspace_bytes(0, 256)?;
    let one = workspace_bytes(32768, 256)?;
    let two = workspace_bytes(65536, 256)?;
    assert_eq!(one - fixed, 32768 * 4 * 256 * 2 * 2);
    assert_eq!(two - one, one - fixed);
    assert_eq!(
        workspace_bytes(131_072, 128)?,
        131_072 * 4 * 256 * 4 + 128 * 24 * 256 * 4 + 32
    );
    assert_eq!(
        workspace_bytes_for(Arithmetic::Bf16, 1024, 64, 16 * 128, 2 * 128)?,
        1024 * 2 * 128 * 4 + 64 * 16 * 128 * 4 + 32
    );
    assert!(workspace_bytes(usize::MAX, 256).is_err());
    assert!(workspace_bytes(32768, usize::MAX).is_err());
    Ok(())
}
