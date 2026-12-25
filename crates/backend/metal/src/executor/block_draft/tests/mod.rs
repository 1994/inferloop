//! Kernel-level scalar reference parity tests for Metal block-draft kernels.
use crate::device::{Bindings, Bound, Dispatch, MetalDevice, Pipeline, RowTables};
use infer_core::{Error, Result};
use infer_kernel_api::abi::{
    DraftAddNormArgs, DraftBlockAttnArgs, DraftConvArgs, DraftRingStoreArgs, DraftSelectWalkArgs,
    DraftTopFinishArgs, DraftTopPartialArgs, RowInfo, RowSpan, StorageEncoding,
};
use metal::{Buffer, BufferRef, MTLCommandBufferStatus};
use objc::rc::autoreleasepool;

fn u32_of(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::invalid("test dimension exceeds u32"))
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
    f32::from_bits((bits + rounding) & 0xFFFF_0000)
}

const fn bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let rounding = 0x7FFF_u32 + ((bits >> 16) & 1);
    ((bits + rounding) >> 16) as u16
}

fn pack_bf16_words(values: &[f32]) -> Vec<u32> {
    values
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| u32::from(bf16_bits(p[0])) | (u32::from(bf16_bits(p[1])) << 16))
        .collect()
}

struct Launch<'a> {
    gpu: &'a MetalDevice,
    dummy: &'a Buffer,
    row_info: &'a Buffer,
    span: RowSpan,
}

impl Launch<'_> {
    fn run(
        &self,
        dispatch: &Dispatch,
        inputs: &[&Buffer],
        state: &Buffer,
        output: &Buffer,
    ) -> Result<()> {
        let refs: Vec<&BufferRef> = inputs.iter().map(|b| &***b).collect();
        let dummy_bound = Bound::whole(self.dummy);
        let command = self.gpu.queue.new_command_buffer().to_owned();
        let encoder = command.new_compute_command_encoder();
        let result = self.gpu.encode(
            encoder,
            dispatch,
            &Bindings {
                inputs: &refs,
                state: Bound::whole(state),
                output,
                dummy: self.dummy,
                tables: RowTables {
                    pages: dummy_bound,
                    rows: Bound::whole(self.row_info),
                    runs: dummy_bound,
                },
            },
            self.span,
        );
        encoder.end_encoding();
        result?;
        command.commit();
        command.wait_until_completed();
        assert_eq!(command.status(), MTLCommandBufferStatus::Completed);
        Ok(())
    }
}

fn wave(len: usize, scale: f32, cos: bool) -> Vec<f32> {
    (0..len)
        .map(|i| {
            #[expect(
                clippy::cast_precision_loss,
                reason = "Small synthetic test indices are exact in f32"
            )]
            let x = (i as f32) * scale;
            if cos { x.cos() } else { x.sin() }
        })
        .collect()
}

fn row_words(start: usize, count: usize) -> Result<Vec<u32>> {
    let mut words = Vec::with_capacity(count * RowInfo::WORDS);
    for pos in start..start + count {
        words.extend_from_slice(
            &RowInfo {
                position: u32_of(pos)?,
                token: 0,
                pages: 0,
                run: 0,
            }
            .words(),
        );
    }
    Ok(words)
}

fn assert_close(got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len());
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol,
            "mismatch at {i}: got {g}, want {w} (diff {})",
            (g - w).abs()
        );
    }
}

#[test]
fn draft_add_norm_matches_scalar_reference() -> Result<()> {
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(4)?;
        let (rows, width, eps) = (3usize, 16usize, 1e-6_f32);
        let residual = wave(rows * width, 0.13, false);
        let delta = wave(rows * width, 0.07, true);
        let weight: Vec<f32> = (0..width)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Small synthetic test indices are exact in f32"
                )]
                let x = i as f32;
                x.mul_add(0.05, 0.5)
            })
            .collect();
        let (res_buf, del_buf, w_buf) = (
            gpu.upload(&residual)?,
            gpu.upload(&delta)?,
            gpu.upload(&weight)?,
        );
        let (stream_buf, out_buf) = (gpu.zeros(rows * width)?, gpu.zeros(rows * width)?);
        let args = DraftAddNormArgs {
            width: u32_of(width)?,
            epsilon: eps,
        };
        let dispatch = Dispatch::grouped(Pipeline::DraftAddNorm, &args.words(), 1, 32)?;
        let launch = Launch {
            gpu: &gpu,
            dummy: &dummy,
            row_info: &dummy,
            span: RowSpan {
                rows: u32_of(rows)?,
                first_row: 0,
                runs: 1,
            },
        };
        launch.run(
            &dispatch,
            &[&res_buf, &del_buf, &w_buf],
            &stream_buf,
            &out_buf,
        )?;
        let (got_stream, got_out) = (
            MetalDevice::read_idle(&stream_buf, rows * width)?,
            MetalDevice::read_idle(&out_buf, rows * width)?,
        );
        let mut want_stream = vec![0.0_f32; rows * width];
        let mut want_out = vec![0.0_f32; rows * width];
        for r in 0..rows {
            let base = r * width;
            let mut sum_sq = 0.0_f32;
            for c in 0..width {
                let v = residual[base + c] + delta[base + c];
                want_stream[base + c] = v;
                sum_sq = v.mul_add(v, sum_sq);
            }
            let inv =
                1.0_f32 / (sum_sq / f32::from(u16::try_from(width).unwrap_or(1)) + eps).sqrt();
            for c in 0..width {
                want_out[base + c] = want_stream[base + c] * inv * weight[c];
            }
        }
        assert_close(&got_stream, &want_stream, 1e-5);
        assert_close(&got_out, &want_out, 1e-5);
        Ok(())
    })
}

#[test]
fn draft_grouped_conv_matches_scalar_reference() -> Result<()> {
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(4)?;
        let (rows, hidden, group_size, block) = (6usize, 8usize, 4usize, 3usize);
        let groups = hidden / group_size;
        let coeff_stride = 4 * groups;
        let input = wave(rows * hidden, 0.2, false);
        let coeffs: Vec<f32> = wave(rows * coeff_stride, 0.11, true)
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let base_k: Vec<f32> = (0..4 * hidden)
            .map(|i| {
                #[expect(
                    clippy::cast_precision_loss,
                    reason = "Small synthetic test indices are exact in f32"
                )]
                let x = i as f32;
                x.mul_add(0.02, 0.1)
            })
            .collect();
        let (in_buf, c_buf, b_buf, out_buf) = (
            gpu.upload(&input)?,
            gpu.upload(&coeffs)?,
            gpu.upload(&base_k)?,
            gpu.zeros(rows * hidden)?,
        );
        let launch = Launch {
            gpu: &gpu,
            dummy: &dummy,
            row_info: &dummy,
            span: RowSpan {
                rows: u32_of(rows)?,
                first_row: 0,
                runs: 1,
            },
        };
        for side in 0..2_usize {
            let args = DraftConvArgs {
                hidden: u32_of(hidden)?,
                group_size: u32_of(group_size)?,
                groups: u32_of(groups)?,
                block: u32_of(block)?,
                side: u32_of(side)?,
                coeff_stride: u32_of(coeff_stride)?,
            };
            let dispatch = Dispatch::new(Pipeline::DraftConv, &args.words(), hidden)?;
            launch.run(&dispatch, &[&in_buf, &c_buf, &b_buf], &dummy, &out_buf)?;
            let got = MetalDevice::read_idle(&out_buf, rows * hidden)?;
            let mut want = vec![0.0_f32; rows * hidden];
            for r in 0..rows {
                for col in 0..hidden {
                    let grp = col / group_size;
                    let cur = input[r * hidden + col];
                    let prev = if r % block == 0 {
                        0.0
                    } else {
                        input[(r - 1) * hidden + col]
                    };
                    let (s0, s1) = (side * 2, side * 2 + 1);
                    let w0 =
                        base_k[s0 * hidden + col] + coeffs[r * coeff_stride + s0 * groups + grp];
                    let w1 =
                        base_k[s1 * hidden + col] + coeffs[r * coeff_stride + s1 * groups + grp];
                    want[r * hidden + col] = w0.mul_add(cur, w1 * prev);
                }
            }
            assert_close(&got, &want, 1e-5);
        }
        Ok(())
    })
}

struct AttnGeom {
    kv_heads: usize,
    group: usize,
    dim: usize,
    window: usize,
    block: usize,
    base_pos: usize,
}

fn scalar_block_attn(
    g: &AttnGeom,
    causal: bool,
    queries: &[f32],
    keys: &[f32],
    vals: &[f32],
) -> Vec<f32> {
    let heads = g.kv_heads * g.group;
    let scale = 1.0_f32 / f32::from(u16::try_from(g.dim).unwrap_or(1)).sqrt();
    let mut want = vec![0.0_f32; g.block * heads * g.dim];
    for qr in 0..g.block {
        let q_pos = g.base_pos + qr;
        let min_k = (q_pos + 1).saturating_sub(g.window);
        let max_k = if causal {
            q_pos
        } else {
            g.base_pos + g.block - 1
        };
        for h in 0..g.kv_heads {
            for grp in 0..g.group {
                let qo = (qr * heads + h * g.group + grp) * g.dim;
                let mut scores = Vec::new();
                let mut max_s = f32::NEG_INFINITY;
                for kp in min_k..=max_k {
                    let kv_off = (kp * g.kv_heads + h) * g.dim;
                    let mut dot = 0.0_f32;
                    for c in 0..g.dim {
                        dot = (queries[qo + c] * scale).mul_add(bf16_round(keys[kv_off + c]), dot);
                    }
                    max_s = max_s.max(dot);
                    scores.push((kp, dot));
                }
                let exps: Vec<f32> = scores.iter().map(|&(_, s)| (s - max_s).exp()).collect();
                let sum: f32 = exps.iter().sum();
                for (idx, &(kp, _)) in scores.iter().enumerate() {
                    let w = exps[idx] / sum;
                    let kv_off = (kp * g.kv_heads + h) * g.dim;
                    for c in 0..g.dim {
                        want[qo + c] = w.mul_add(bf16_round(vals[kv_off + c]), want[qo + c]);
                    }
                }
            }
        }
    }
    want
}

#[test]
fn draft_ring_store_and_block_attention_match_scalar_reference() -> Result<()> {
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(4)?;
        let g = AttnGeom {
            kv_heads: 2,
            group: 2,
            dim: 64,
            window: 5,
            block: 3,
            base_pos: 6,
        };
        let heads = g.kv_heads * g.group;
        let ring_rows = g.window + g.block;
        let total_hist = g.base_pos + g.block;
        let keys_all: Vec<f32> = wave(total_hist * g.kv_heads * g.dim, 0.09, false)
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let vals_all: Vec<f32> = wave(total_hist * g.kv_heads * g.dim, 0.13, true)
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let queries: Vec<f32> = wave(g.block * heads * g.dim, 0.05, false)
            .into_iter()
            .map(|v| v * 0.5)
            .collect();
        let k_ring = gpu.allocate_bytes((g.kv_heads * ring_rows * g.dim * 2) as u64)?;
        let v_ring = gpu.allocate_bytes((g.kv_heads * ring_rows * g.dim * 2) as u64)?;
        let hist_rows = gpu.upload_indices(&row_words(0, g.base_pos)?)?;
        let blk_rows = gpu.upload_indices(&row_words(g.base_pos, g.block)?)?;
        let split = g.base_pos * g.kv_heads * g.dim;
        let store_args = DraftRingStoreArgs {
            heads: u32_of(g.kv_heads)?,
            head_dim: u32_of(g.dim)?,
            ring_rows: u32_of(ring_rows)?,
        };
        let store = Dispatch::new(
            Pipeline::DraftRingStore,
            &store_args.words(),
            g.kv_heads * g.dim,
        )?;
        let hist_launch = Launch {
            gpu: &gpu,
            dummy: &dummy,
            row_info: &hist_rows,
            span: RowSpan {
                rows: u32_of(g.base_pos)?,
                first_row: 0,
                runs: 1,
            },
        };
        let blk_launch = Launch {
            gpu: &gpu,
            dummy: &dummy,
            row_info: &blk_rows,
            span: RowSpan {
                rows: u32_of(g.block)?,
                first_row: 0,
                runs: 1,
            },
        };
        hist_launch.run(&store, &[&gpu.upload(&keys_all[..split])?], &dummy, &k_ring)?;
        hist_launch.run(&store, &[&gpu.upload(&vals_all[..split])?], &dummy, &v_ring)?;
        blk_launch.run(&store, &[&gpu.upload(&keys_all[split..])?], &dummy, &k_ring)?;
        blk_launch.run(&store, &[&gpu.upload(&vals_all[split..])?], &dummy, &v_ring)?;
        let q_buf = gpu.upload(&queries)?;
        let out_buf = gpu.zeros(g.block * heads * g.dim)?;
        for causal in [0_u32, 1_u32] {
            let attn_args = DraftBlockAttnArgs {
                kv_heads: u32_of(g.kv_heads)?,
                group: u32_of(g.group)?,
                head_dim: u32_of(g.dim)?,
                block: u32_of(g.block)?,
                ring_rows: u32_of(ring_rows)?,
                window: u32_of(g.window)?,
                causal,
                base: u32_of(g.base_pos)?,
            };
            let attn = Dispatch::grouped(Pipeline::DraftBlockAttn, &attn_args.words(), heads, 32)?;
            blk_launch.run(&attn, &[&q_buf, &k_ring, &v_ring], &dummy, &out_buf)?;
            let got = MetalDevice::read_idle(&out_buf, g.block * heads * g.dim)?;
            let want = scalar_block_attn(&g, causal != 0, &queries, &keys_all, &vals_all);
            assert_close(&got, &want, 1e-4);
        }
        Ok(())
    })
}

fn scalar_select_walk(
    logits: &[f32],
    selector: &[f32],
    pred: &[f32],
    succ: &[f32],
    dims: (usize, usize, usize, usize),
    anchor: u32,
) -> Vec<u32> {
    let (block, vocab, top_k, rank) = dims;
    let mut want = vec![anchor];
    let mut current = anchor as usize;
    for step in 1..block {
        let mut entries: Vec<(usize, f32)> =
            (0..vocab).map(|c| (c, logits[step * vocab + c])).collect();
        entries.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut best = f32::NEG_INFINITY;
        let mut chosen = 0_usize;
        for &(cid, u) in &entries[..top_k] {
            let mut pair = 0.0_f32;
            for r in 0..rank {
                let p = bf16_round(pred[current * rank + r]) * selector[step * rank + r];
                pair = p.mul_add(bf16_round(succ[cid * rank + r]), pair);
            }
            if pair + u > best {
                best = pair + u;
                chosen = cid;
            }
        }
        want.push(u32::try_from(chosen).unwrap_or(0));
        current = chosen;
    }
    want
}

#[test]
fn draft_top_and_select_walk_match_scalar_reference() -> Result<()> {
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(4)?;
        let (block, vocab, top_block, top_k, rank) = (3_usize, 10_usize, 4_usize, 3_usize, 4_usize);
        let blocks = vocab.div_ceil(top_block);
        let logits = vec![
            0.1, 2.0, 1.5, 2.0, -0.5, 0.2, 3.0, 0.0, 1.0, 0.3, // row 0
            0.0, 0.5, 4.0, 1.0, 2.5, 0.1, 0.9, 3.2, 0.4, 2.5, // row 1
            1.2, 0.1, 0.3, 5.0, 0.4, 2.1, 2.0, 0.0, 1.9, 1.8, // row 2
        ];
        let selector = wave(block * rank, 0.23, false);
        let pred = wave(vocab * rank, 0.17, true);
        let succ = wave(vocab * rank, 0.19, false);
        let logits_buf = gpu.upload(&logits)?;
        let part_vals = gpu.zeros(block * blocks * top_k)?;
        let part_ids = gpu.allocate_bytes((block * blocks * top_k * 4) as u64)?;
        let unary_buf = gpu.zeros(block * top_k)?;
        let cand_buf = gpu.allocate_bytes((block * top_k * 4) as u64)?;
        let sel_buf = gpu.upload(&selector)?;
        let pred_buf = gpu.upload_indices(&pack_bf16_words(&pred))?;
        let succ_buf = gpu.upload_indices(&pack_bf16_words(&succ))?;
        let tok_buf = gpu.allocate_bytes((block * 4) as u64)?;
        let launch = Launch {
            gpu: &gpu,
            dummy: &dummy,
            row_info: &dummy,
            span: RowSpan {
                rows: u32_of(block)?,
                first_row: 0,
                runs: 1,
            },
        };
        let p_args = DraftTopPartialArgs {
            vocab: u32_of(vocab)?,
            top_block: u32_of(top_block)?,
            top_k: u32_of(top_k)?,
            blocks: u32_of(blocks)?,
        };
        launch.run(
            &Dispatch::grouped(Pipeline::DraftTopPartial, &p_args.words(), blocks, 128)?,
            &[&logits_buf],
            &part_ids,
            &part_vals,
        )?;
        let f_args = DraftTopFinishArgs {
            merged: u32_of(blocks * top_k)?,
            top_k: u32_of(top_k)?,
        };
        launch.run(
            &Dispatch::grouped(Pipeline::DraftTopFinish, &f_args.words(), 1, 128)?,
            &[&part_vals, &part_ids],
            &cand_buf,
            &unary_buf,
        )?;
        let anchor = 1_u32;
        let bf16_enc = StorageEncoding::pack(&[StorageEncoding::Bf16])?;
        let w_args = DraftSelectWalkArgs {
            rank: u32_of(rank)?,
            top_k: u32_of(top_k)?,
            block: u32_of(block)?,
            anchor,
            pred_encoding: bf16_enc,
            succ_encoding: bf16_enc,
        };
        launch.run(
            &Dispatch::new(Pipeline::DraftSelectWalk, &w_args.words(), 1)?,
            &[&unary_buf, &cand_buf, &sel_buf, &pred_buf, &succ_buf],
            &dummy,
            &tok_buf,
        )?;
        let mut got_raw = vec![0.0_f32; block];
        MetalDevice::read_into_idle(&tok_buf, 0, &mut got_raw)?;
        let got: Vec<u32> = got_raw.into_iter().map(f32::to_bits).collect();
        let want = scalar_select_walk(
            &logits,
            &selector,
            &pred,
            &succ,
            (block, vocab, top_k, rank),
            anchor,
        );
        assert_eq!(got, want);
        Ok(())
    })
}
