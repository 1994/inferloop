use super::super::ProjectionQuantization;
use super::super::projection_quantization::Reencoding;
use infer_models::WeightEncoding;

#[test]
fn only_large_floating_point_projections_change_encoding() {
    let fp8 = ProjectionQuantization::Fp8;
    let float = WeightEncoding::Float;
    assert_eq!(fp8.reencoding(float, &[8192, 2048]), Some(Reencoding::Fp8));
    assert_eq!(fp8.reencoding(float, &[2048, 512]), Some(Reencoding::Fp8));
    // Residual-stream mixes and routers drive gates.
    assert_eq!(fp8.reencoding(float, &[256, 8192]), None);
    assert_eq!(fp8.reencoding(float, &[8192, 256]), None);
    assert_eq!(fp8.reencoding(float, &[]), None);
    // The checkpoint's own quantization stays.
    assert_eq!(fp8.reencoding(WeightEncoding::Nvfp4, &[8192, 2048]), None);
}

#[test]
fn the_default_keeps_the_checkpoint() {
    let stored = ProjectionQuantization::default();
    assert_eq!(
        stored.reencoding(WeightEncoding::Float, &[8192, 2048]),
        None
    );
}

#[test]
fn nvfp4_needs_rows_of_whole_blocks() {
    let nvfp4 = ProjectionQuantization::Nvfp4;
    let float = WeightEncoding::Float;
    assert_eq!(
        nvfp4.reencoding(float, &[8192, 2048]),
        Some(Reencoding::Nvfp4)
    );
    assert_eq!(
        nvfp4.reencoding(float, &[2048, 1000]),
        Some(Reencoding::Fp8)
    );
    assert_eq!(nvfp4.reencoding(float, &[256, 8192]), None);
}
