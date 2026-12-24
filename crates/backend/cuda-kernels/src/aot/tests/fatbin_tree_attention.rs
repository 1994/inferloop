use super::nvfp4_reference;
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::attention::{
    DecodePlan, KvBuffers, KvCache, TreeDecodeBuffers, TreeDecodePlan, TreeKvCompactBuffers,
    TreeKvCompactPlan,
};
use crate::contract::recording::Recording;
use infer_core::Result;
use infer_ir::KvCacheEncoding;

const PAGE: usize = 32;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const DIM: usize = 32;
const SLOTS: usize = 2;
const NODES: usize = 5;
const PREFIX_0: usize = 6;
const NVFP4_GLOBAL: f32 = 0.25 / 6.0;
const TOL_BF16: f32 = 2e-3;
const TOL_NVFP4: f32 = 2e-2;

fn wave(index: usize, salt: usize) -> f32 {
    let bucket = u16::try_from((index * 40_503 + salt * 977) % 251).expect("bucket");
    (f32::from(bucket) - 125.0) / 125.0
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn scalar_attn(q: &[f32], keys: &[f32], values: &[f32], visible_positions: &[usize]) -> Vec<f32> {
    let scale = 1.0 / f32::from(u16::try_from(DIM).expect("dim fits")).sqrt();
    let scores: Vec<f32> = visible_positions
        .iter()
        .map(|&pos| {
            q.iter()
                .zip(&keys[pos * DIM..(pos + 1) * DIM])
                .map(|(&a, &b)| a * b)
                .sum::<f32>()
                * scale
        })
        .collect();
    let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
    let denom: f32 = weights.iter().sum();
    (0..DIM)
        .map(|col| {
            weights
                .iter()
                .zip(visible_positions)
                .map(|(&w, &pos)| w * values[pos * DIM + col])
                .sum::<f32>()
                / denom
        })
        .collect()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got.len(), want.len(), "{label} length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (g - w).abs() <= tol,
            "{label}[{i}]: got {g}, want {w} (tol {tol})"
        );
    }
}

enum KvPages {
    Bf16([Allocation<bf16>; 2]),
    NvFp4([Allocation<u8>; 2]),
}

impl KvPages {
    fn buffers(&self) -> KvBuffers<'_> {
        match self {
            Self::Bf16([k, v]) => KvBuffers::Bf16 {
                keys: k.bf16_buffer(),
                values: v.bf16_buffer(),
            },
            Self::NvFp4([k, v]) => KvBuffers::NvFp4 {
                keys: k.buffer().nvfp4_kv(),
                values: v.buffer().nvfp4_kv(),
            },
        }
    }
}

struct PreparedKv {
    pages: KvPages,
    kv_bytes: [Vec<u8>; 2],
    decoded_slot0: [Vec<f32>; 2],
    row_bytes: usize,
    scale: f32,
}

fn prepare_kv(
    device: &Device,
    encoding: KvCacheEncoding,
    capacity: usize,
    total_logical: usize,
    slot_page: usize,
) -> PreparedKv {
    let row_bytes = if encoding == KvCacheEncoding::NvFp4 {
        nvfp4_reference::row_bytes(DIM)
    } else {
        DIM * 2
    };
    let scale = if encoding == KvCacheEncoding::NvFp4 {
        NVFP4_GLOBAL
    } else {
        1.0
    };
    let mut kv_bytes = [0, 1].map(|_| vec![0_u8; KV_HEADS * capacity * row_bytes]);
    let mut decoded_slot0 = [0, 1].map(|_| vec![0.0_f32; KV_HEADS * total_logical * DIM]);
    for kv in 0..KV_HEADS {
        for pos in 0..total_logical {
            let phys = slot_page * PAGE + pos;
            for side in 0..2 {
                let raw: Vec<f32> = (0..DIM)
                    .map(|c| wave(kv * 1000 + pos * DIM + c, side + 1))
                    .collect();
                let (bytes, dec) = if encoding == KvCacheEncoding::NvFp4 {
                    let encoded = nvfp4_reference::encode_row(&raw, NVFP4_GLOBAL);
                    let decoded = nvfp4_reference::decode_row(&encoded, DIM, NVFP4_GLOBAL);
                    (encoded, decoded)
                } else {
                    let bf: Vec<bf16> = raw.iter().map(|&v| bf16::from_f32(v)).collect();
                    let b: Vec<u8> = bf.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect();
                    let d: Vec<f32> = bf.iter().map(|h| h.to_f32()).collect();
                    (b, d)
                };
                let dst = (kv * capacity + phys) * row_bytes;
                kv_bytes[side][dst..dst + row_bytes].copy_from_slice(&bytes);
                let dec_dst = (kv * total_logical + pos) * DIM;
                decoded_slot0[side][dec_dst..dec_dst + DIM].copy_from_slice(&dec);
            }
        }
    }
    let pages = if encoding == KvCacheEncoding::NvFp4 {
        KvPages::NvFp4(kv_bytes.clone().map(|b| device.upload(b).expect("kv")))
    } else {
        KvPages::Bf16(kv_bytes.clone().map(|b| {
            let halves: Vec<bf16> = b
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&p| bf16::from_bits(u16::from_le_bytes(p)))
                .collect();
            device.upload(halves).expect("kv")
        }))
    };
    PreparedKv {
        pages,
        kv_bytes,
        decoded_slot0,
        row_bytes,
        scale,
    }
}

fn check_decoded_slot0(
    got: &[f32],
    query: &[f32],
    decoded_slot0: &[Vec<f32>; 2],
    depths: &[i32],
    window: usize,
    masks: [u32; NODES],
    tol: f32,
) {
    let total_logical = PREFIX_0 + NODES;
    for node in 0..NODES {
        let q_pos = PREFIX_0 + usize::try_from(depths[node]).expect("depth");
        let start = if window > 0 && q_pos + 1 > window {
            q_pos + 1 - window
        } else {
            0
        };
        let mut vis: Vec<usize> = (start..PREFIX_0).collect();
        for j in 0..NODES {
            if ((masks[node] >> j) & 1) != 0 {
                vis.push(PREFIX_0 + j);
            }
        }
        for head in 0..HEADS {
            let kv = head / (HEADS / KV_HEADS);
            let off = (node * HEADS + head) * DIM;
            let want = scalar_attn(
                &query[off..off + DIM],
                &decoded_slot0[0][kv * total_logical * DIM..(kv + 1) * total_logical * DIM],
                &decoded_slot0[1][kv * total_logical * DIM..(kv + 1) * total_logical * DIM],
                &vis,
            );
            assert_close(&got[off..off + DIM], &want, tol, "tree_decode");
        }
    }
    assert!(
        got[NODES * HEADS * DIM..].iter().all(|&v| v == 0.0),
        "inactive slot must be zero"
    );
}

fn check_compacted_branch(
    device: &Device,
    pages: &KvPages,
    kv_bytes: &[Vec<u8>; 2],
    row_bytes: usize,
    capacity: usize,
) {
    let after_bytes = match pages {
        KvPages::NvFp4([k, v]) => [device.read(k).expect("k"), device.read(v).expect("v")],
        KvPages::Bf16([k, v]) => [k, v].map(|a| {
            device
                .read(a)
                .expect("bf")
                .into_iter()
                .flat_map(|h| h.to_bits().to_le_bytes())
                .collect()
        }),
    };
    for kv in 0..KV_HEADS {
        for (dst_t, &src_n) in [0_usize, 2, 4].iter().enumerate() {
            let src_off = (kv * capacity + PAGE + PREFIX_0 + src_n) * row_bytes;
            let dst_off = (kv * capacity + PAGE + PREFIX_0 + dst_t) * row_bytes;
            for side in 0..2 {
                assert_eq!(
                    &after_bytes[side][dst_off..dst_off + row_bytes],
                    &kv_bytes[side][src_off..src_off + row_bytes],
                    "compact mismatch side {side} kv {kv} t {dst_t}"
                );
            }
        }
    }
}

fn compact_and_check(
    device: &Device,
    cache: KvCache<'_>,
    prepared: &PreparedKv,
    d_table: &Allocation<i32>,
    d_prefix: &Allocation<i32>,
    d_path: &Allocation<i32>,
    d_len: &Allocation<i32>,
) {
    let attn = kernels(0).attention;
    run_graph(device, |rec| {
        attn.compact_tree_kv(
            rec,
            TreeKvCompactPlan {
                slots: SLOTS,
                nodes: NODES,
                kv_heads: KV_HEADS,
                dim: DIM,
                block: PAGE,
                table_cols: 1,
            },
            TreeKvCompactBuffers {
                cache,
                table: d_table.buffer(),
                prefix_lens: d_prefix.buffer(),
                accepted_path: d_path.buffer(),
                accepted_len: d_len.buffer(),
            },
        )
    })
    .expect("compact");
    check_compacted_branch(
        device,
        &prepared.pages,
        &prepared.kv_bytes,
        prepared.row_bytes,
        SLOTS * PAGE,
    );
}

fn run_case(device: &Device, encoding: KvCacheEncoding, bidirectional: bool, window: usize) {
    let attn = kernels(0).attention;
    let total_logical = PREFIX_0 + NODES;
    let table: Vec<i32> = vec![1, 0];
    let prefix_lens: Vec<i32> = vec![i32::try_from(PREFIX_0).expect("prefix"), -1];
    // Tree: 0 -> {1 -> 3, 2 -> 4}
    let depths: Vec<i32> = vec![0, 1, 1, 2, 2, 0, 1, 1, 2, 2];
    let tree_masks: [u32; NODES] = [0b00001, 0b00011, 0b00101, 0b01011, 0b10101];
    let bidir_mask: u32 = (1_u32 << NODES) - 1;
    let node_masks = if bidirectional {
        [bidir_mask; NODES]
    } else {
        tree_masks
    };
    let masks: Vec<i32> = (0..SLOTS)
        .flat_map(|_| node_masks.iter().map(|&m| m.cast_signed()))
        .collect();
    let accepted_path: Vec<i32> = vec![0, 2, 4, 0, 0, 0, 0, 0, 0, 0];
    let accepted_len: Vec<i32> = vec![3, 0];
    let prepared = prepare_kv(
        device,
        encoding,
        SLOTS * PAGE,
        total_logical,
        usize::try_from(table[0]).expect("page"),
    );
    let query: Vec<f32> = (0..SLOTS * NODES * HEADS * DIM)
        .map(|i| wave(i, 7))
        .collect();
    let d_q = device.upload(query.clone()).expect("q");
    let d_out = device.zeros::<f32>(query.len()).expect("out");
    let d_table = device.upload(table).expect("table");
    let d_prefix = device.upload(prefix_lens).expect("prefix");
    let d_depths = device.upload(depths.clone()).expect("depths");
    let d_masks = device.upload(masks).expect("masks");
    let d_path = device.upload(accepted_path).expect("path");
    let d_len = device.upload(accepted_len).expect("len");
    let cache = KvCache {
        buffers: prepared.pages.buffers(),
        groups: KV_HEADS,
        dim: DIM,
        scales: [prepared.scale; 2],
    };
    let plan = TreeDecodePlan {
        decode: DecodePlan {
            heads: HEADS,
            kv_heads: KV_HEADS,
            dim: DIM,
            window: i32::try_from(window).expect("window"),
            block: PAGE,
        },
        slots: SLOTS,
        nodes: NODES,
        table_cols: 1,
    };
    run_graph(device, |rec| {
        attn.decode_tree(
            rec,
            plan,
            TreeDecodeBuffers {
                output: d_out.buffer(),
                query: d_q.buffer(),
                cache,
                table: d_table.buffer(),
                prefix_lens: d_prefix.buffer(),
                depths: d_depths.buffer(),
                ancestor_masks: d_masks.buffer(),
            },
        )
    })
    .expect("tree decode");
    let tol = if encoding == KvCacheEncoding::NvFp4 {
        TOL_NVFP4
    } else {
        TOL_BF16
    };
    let got = device.read(&d_out).expect("read out");
    check_decoded_slot0(
        &got,
        &query,
        &prepared.decoded_slot0,
        &depths,
        window,
        node_masks,
        tol,
    );
    if !bidirectional {
        compact_and_check(
            device, cache, &prepared, &d_table, &d_prefix, &d_path, &d_len,
        );
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn fatbin_tree_attention_and_kv_compact_match_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    run_case(&device, KvCacheEncoding::Bf16, false, 0);
    run_case(&device, KvCacheEncoding::Bf16, false, 4);
    run_case(&device, KvCacheEncoding::Bf16, true, 0);
    run_case(&device, KvCacheEncoding::NvFp4, false, 0);
}
