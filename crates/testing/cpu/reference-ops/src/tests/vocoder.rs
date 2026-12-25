#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "Deterministic test fixture generators intentionally narrow small constants to f32/u32"
)]
use crate::{causal_conv1d_stream, causal_trans_conv1d_stream, snake_beta};

fn pseudo_vec(len: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.max(1);
    (0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 24) as f32).mul_add(2.0, -1.0)
        })
        .collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn causal_conv1d_streaming_matches_oneshot() {
    for &(in_ch, out_ch, kernel, dilation, groups) in &[
        (4, 6, 7, 1, 1),
        (4, 6, 7, 3, 1),
        (4, 4, 7, 1, 4),
        (4, 4, 1, 1, 1),
    ] {
        let frames = 6;
        let x = pseudo_vec(frames * in_ch, 11 + dilation as u32 + groups as u32);
        let w = pseudo_vec(out_ch * (in_ch / groups) * kernel, 23);
        let b = pseudo_vec(out_ch, 37);
        let hist_len = (kernel - 1) * dilation;
        let mut ref_hist = vec![0.0_f32; hist_len * in_ch];
        let oneshot = causal_conv1d_stream(
            &x,
            &w,
            Some(&b),
            &mut ref_hist,
            frames,
            in_ch,
            out_ch,
            kernel,
            dilation,
            groups,
        );
        for chunks in [&[1, 2, 3][..], &[3, 1, 2][..], &[2, 2, 2][..]] {
            let mut hist = vec![0.0_f32; hist_len * in_ch];
            let mut streamed = Vec::new();
            let mut pos = 0usize;
            for &len in chunks {
                let slice = &x[pos * in_ch..(pos + len) * in_ch];
                streamed.extend(causal_conv1d_stream(
                    slice,
                    &w,
                    Some(&b),
                    &mut hist,
                    len,
                    in_ch,
                    out_ch,
                    kernel,
                    dilation,
                    groups,
                ));
                pos += len;
            }
            assert!(max_abs_diff(&oneshot, &streamed) < 1e-5);
            assert!(max_abs_diff(&ref_hist, &hist) < 1e-5);
        }
    }
}

#[test]
fn causal_trans_conv1d_streaming_matches_oneshot() {
    for &(in_ch, out_ch, kernel, stride) in &[(4, 4, 2, 2), (4, 3, 6, 3), (4, 2, 8, 4)] {
        let frames = 6;
        let x = pseudo_vec(frames * in_ch, 53 + stride as u32);
        let w = pseudo_vec(in_ch * out_ch * kernel, 71);
        let b = pseudo_vec(out_ch, 89);
        let mut ref_prev = vec![0.0_f32; in_ch];
        let mut ref_has = false;
        let oneshot = causal_trans_conv1d_stream(
            &x,
            &w,
            Some(&b),
            &mut ref_prev,
            &mut ref_has,
            frames,
            in_ch,
            out_ch,
            kernel,
            stride,
        );
        let expected_frames = if kernel == 2 * stride {
            frames - 1
        } else {
            frames
        };
        assert_eq!(oneshot.len(), expected_frames * stride * out_ch);
        for chunks in [&[1, 2, 3][..], &[3, 1, 2][..], &[2, 2, 2][..]] {
            let mut prev = vec![0.0_f32; in_ch];
            let mut has_prev = false;
            let mut streamed = Vec::new();
            let mut pos = 0usize;
            for &len in chunks {
                let slice = &x[pos * in_ch..(pos + len) * in_ch];
                streamed.extend(causal_trans_conv1d_stream(
                    slice,
                    &w,
                    Some(&b),
                    &mut prev,
                    &mut has_prev,
                    len,
                    in_ch,
                    out_ch,
                    kernel,
                    stride,
                ));
                pos += len;
            }
            assert!(max_abs_diff(&oneshot, &streamed) < 1e-5);
        }
    }
}

#[test]
fn snake_beta_matches_analytic_formula() {
    let x = [0.0_f32, 0.5, -1.0, 2.0];
    let alpha = [0.0_f32, 0.5];
    let beta = [0.0_f32, -0.5];
    let eps = 1e-9_f32;
    let out = snake_beta(&x, &alpha, &beta, 2, 2, eps);
    for t in 0..2 {
        for c in 0..2 {
            let v = x[t * 2 + c];
            let expected = v + (v * alpha[c].exp()).sin().powi(2) / (beta[c].exp() + eps);
            assert!((out[t * 2 + c] - expected).abs() < 1e-6);
        }
    }
}
