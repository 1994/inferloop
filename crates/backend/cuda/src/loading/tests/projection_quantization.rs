use super::super::ProjectionQuantization;
use infer_models::WeightEncoding;

#[test]
fn only_large_floating_point_projections_change_encoding() {
    let fp8 = ProjectionQuantization::Fp8;
    let float = WeightEncoding::Float;
    assert!(fp8.reencodes(float, &[8192, 2048]));
    assert!(fp8.reencodes(float, &[2048, 512]));
    // Hyper-connection mixes and routers drive gates.
    assert!(!fp8.reencodes(float, &[256, 8192]));
    assert!(!fp8.reencodes(float, &[8192, 256]));
    assert!(!fp8.reencodes(float, &[]));
    // The checkpoint's own quantization stays.
    assert!(!fp8.reencodes(WeightEncoding::Nvfp4, &[8192, 2048]));
}

#[test]
fn the_default_keeps_the_checkpoint() {
    let stored = ProjectionQuantization::default();
    assert!(!stored.reencodes(WeightEncoding::Float, &[8192, 2048]));
}
