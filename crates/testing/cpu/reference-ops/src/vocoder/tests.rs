#![expect(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    reason = "test vectors and expected scalars convert bounded indices and f64 intermediates"
)]
use crate::reference_operation as execute;
use infer_core::Result;
use infer_ir::TensorOp;
use infer_state::physical::PhysicalTensor;

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[test]
fn streaming_causal_conv1d_matches_whole_clip_batch_reference() -> Result<()> {
    for (in_ch, out_ch, kernel, dilation, groups) in [
        (3usize, 4usize, 7usize, 1usize, 1usize),
        (4, 4, 7, 3, 1),
        (4, 4, 7, 9, 1),
        (6, 6, 7, 1, 6),
        (6, 4, 7, 1, 2),
        (4, 3, 1, 1, 1),
    ] {
        let len = 25usize;
        let in_per_group = in_ch / groups;
        let out_per_group = out_ch / groups;
        let x: Vec<f32> = (0..len * in_ch)
            .map(|i| ((i % 19) as f32 - 9.0) * 0.07)
            .collect();
        let w: Vec<f32> = (0..out_ch * in_per_group * kernel)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
            .collect();
        let b: Vec<f32> = (0..out_ch)
            .map(|i| (i as f32).mul_add(0.03, -0.04))
            .collect();

        let mut expected = vec![0.0_f32; len * out_ch];
        for t in 0..len {
            for oc in 0..out_ch {
                let g = oc / out_per_group;
                let mut acc = f64::from(b[oc]);
                for ic_local in 0..in_per_group {
                    let ic = g * in_per_group + ic_local;
                    for j in 0..kernel {
                        let back = (kernel - 1 - j) * dilation;
                        let xv = t
                            .checked_sub(back)
                            .map_or(0.0_f32, |idx| x[idx * in_ch + ic]);
                        acc = f64::from(xv).mul_add(
                            f64::from(w[(oc * in_per_group + ic_local) * kernel + j]),
                            acc,
                        );
                    }
                }
                expected[t * out_ch + oc] = acc as f32;
            }
        }

        let tail_len = (kernel - 1) * dilation;
        let mut state = PhysicalTensor::Conv {
            history: vec![0.0_f32; tail_len * in_ch],
            channels: in_ch,
            kernel,
        };
        let op = TensorOp::CausalConv1d {
            in_channels: in_ch,
            out_channels: out_ch,
            kernel,
            dilation,
            groups,
        };
        let mut streamed = Vec::with_capacity(len * out_ch);
        for t in 0..len {
            let row = execute(
                &op,
                &[&x[t * in_ch..(t + 1) * in_ch], &w, &b],
                Some(&mut state),
                0,
                t,
            )?;
            streamed.extend_from_slice(&row[0]);
        }
        assert!(max_diff(&streamed, &expected) < 1e-6);
    }
    Ok(())
}

#[test]
fn streaming_causal_trans_conv1d_matches_whole_clip_batch_reference() -> Result<()> {
    for (in_ch, out_ch, kernel, stride) in
        [(4, 4, 2, 2), (6, 3, 16, 8), (4, 2, 10, 5), (4, 2, 6, 3)]
    {
        let len = 8usize;
        let x: Vec<f32> = (0..len * in_ch)
            .map(|i| ((i % 11) as f32 - 5.0) * 0.1)
            .collect();
        let w: Vec<f32> = (0..in_ch * out_ch * kernel)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.04)
            .collect();
        let b: Vec<f32> = (0..out_ch)
            .map(|i| (i as f32).mul_add(0.02, -0.01))
            .collect();

        let raw_len = (len - 1) * stride + kernel;
        let mut raw = vec![0.0_f64; raw_len * out_ch];
        for o_t in 0..raw_len {
            for oc in 0..out_ch {
                raw[o_t * out_ch + oc] = f64::from(b[oc]);
            }
        }
        for i_t in 0..len {
            for k in 0..kernel {
                let o_t = i_t * stride + k;
                for ic in 0..in_ch {
                    for oc in 0..out_ch {
                        raw[o_t * out_ch + oc] = f64::from(x[i_t * in_ch + ic]).mul_add(
                            f64::from(w[(ic * out_ch + oc) * kernel + k]),
                            raw[o_t * out_ch + oc],
                        );
                    }
                }
            }
        }
        let crop = kernel - stride;
        let expected: Vec<f32> = raw[crop * out_ch..(raw_len - crop) * out_ch]
            .iter()
            .map(|&v| v as f32)
            .collect();

        let hist_len = if kernel == 2 * stride { in_ch } else { 0 };
        let mut state = PhysicalTensor::Conv {
            history: vec![0.0_f32; hist_len],
            channels: in_ch,
            kernel,
        };
        let op = TensorOp::CausalTransConv1d {
            in_channels: in_ch,
            out_channels: out_ch,
            kernel,
            stride,
        };
        let mut streamed = Vec::new();
        for t in 0..len {
            let out = execute(
                &op,
                &[&x[t * in_ch..(t + 1) * in_ch], &w, &b],
                Some(&mut state),
                0,
                t,
            )?;
            streamed.extend_from_slice(&out[0]);
        }
        assert_eq!(streamed.len(), expected.len());
        assert!(max_diff(&streamed, &expected) < 1e-6);
    }
    Ok(())
}

#[test]
fn snake_beta_reference_matches_analytic_formula() -> Result<()> {
    let x = [0.0_f32, 0.5, -1.25];
    let a = [0.0_f32, 0.7, -0.3];
    let b = [0.0_f32, -0.4, 1.1];
    let out = execute(&TensorOp::SnakeBeta, &[&x, &a, &b], None, 0, 0)?;
    for i in 0..3 {
        let s = (f64::from(x[i]) * f64::from(a[i]).exp()).sin();
        let ref_val = (f64::from(x[i]) + (s * s) / (f64::from(b[i]).exp() + 1e-9)) as f32;
        assert!((out[0][i] - ref_val).abs() < 1e-7);
    }
    Ok(())
}
