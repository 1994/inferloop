use super::{max_error, rms_error};

#[test]
fn rms_uses_every_element_in_large_tensors() {
    let actual = vec![1.0; 131_072];
    let reference = vec![0.0; actual.len()];
    assert!((rms_error(&actual, &reference) - 1.0).abs() < f32::EPSILON);
}

#[test]
fn invalid_comparisons_cannot_pass_the_gate() {
    assert!(max_error(&[1.0], &[]).1.is_infinite());
    assert!(max_error(&[f32::NAN], &[1.0]).1.is_infinite());
    assert!(max_error(&[1.0], &[f32::INFINITY]).1.is_infinite());
    assert!((max_error(&[1.0], &[0.0]).1 - 1.0).abs() < f32::EPSILON);
}
