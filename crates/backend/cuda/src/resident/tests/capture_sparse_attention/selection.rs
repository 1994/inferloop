//! Block selection over long contexts, scanned whole and split, against a scalar reference.
use crate::buffers::buffer;
use crate::constants::METADATA_FIELDS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::narrow_kv::{KvLayout, KvState, NarrowState};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    QSA_RAW_RING_SLOTS, SELECTION_LISTS, SparseAttentionBuffers, SparseAttentionPlan,
};

const HEADS: usize = 1;
const HEAD_DIM: usize = 64;
const IDX_HEADS: usize = 4;
/// Index head widths: one the quad scan serves, one it does not.
const IDX_DIMS: [usize; 2] = [32, 128];
const COMPRESS: usize = 4;
const PAGE: usize = 32;
const CAPACITY: usize = 32_768;
const BLOCKS: usize = CAPACITY / COMPRESS;
/// Most splits a selection uses.
const SPLITS: usize = 16;

/// Small integers, so every score is exact in F32 and many blocks tie.
fn integers(len: usize, seed: u32) -> impl Iterator<Item = i8> {
    let mut state = seed;
    (0..len).map(move |_| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        i8::try_from((state >> 24) % 5).unwrap_or(0) - 2
    })
}

/// The best `top` complete blocks of a row, best first and the earlier one on a tie; every block in
/// order when no choice is needed.
fn reference(query: &[i8], keys: &[i8], idx_dim: usize, (position, top): (i32, usize)) -> Vec<i32> {
    let complete = usize::try_from(position + 1).unwrap_or(0) / COMPRESS;
    let mut scored: Vec<(i32, i32)> = (0..complete)
        .map(|block| {
            let key = &keys[block * idx_dim..][..idx_dim];
            let score = query
                .chunks(idx_dim)
                .map(|head| {
                    let dot = head
                        .iter()
                        .zip(key)
                        .map(|(&q, &k)| i32::from(q) * i32::from(k));
                    dot.sum::<i32>().max(0)
                })
                .sum::<i32>();
            (-score, i32::try_from(block).unwrap_or(i32::MAX))
        })
        .collect();
    if complete > top {
        scored.sort_unstable();
        scored.truncate(top);
    }
    scored.into_iter().map(|(_, block)| block).collect()
}

/// The selections of one decode step whose rows stand at `positions`, on a selection buffer with
/// room for split partials or without.
fn select(
    device: &CudaDevice,
    (positions, top_blocks): (&[i32], usize),
    (queries, keys): (&[i8], &[i8]),
    (idx_dim, split): (usize, bool),
) -> Result<Vec<Vec<i32>>> {
    let runtime = device.runtime();
    let rows = positions.len();
    let plan = SparseAttentionPlan {
        rule: 0,
        rows,
        groups: 1,
        query_heads: HEADS,
        kv_heads: HEADS,
        head_dim: HEAD_DIM,
        window: 0,
        attn_scale: 1.0,
        kv_block: PAGE,
        idx_heads: IDX_HEADS,
        idx_dim,
        compress_ratio: COMPRESS,
        top_blocks,
        rotary_dim: idx_dim,
        rope_theta: 10_000.0,
        norm_eps: 1e-6,
        norm_offset: 1.0,
    };
    let state = NarrowState::Bf16(KvState::zeros(
        device,
        KvLayout {
            heads: HEADS,
            rows: CAPACITY,
            dim: HEAD_DIM,
        },
    )?);
    let lists = if split {
        1 + SELECTION_LISTS * SPLITS
    } else {
        1
    };
    let selected: Allocation<i32> = runtime.zeros(rows * top_blocks * lists)?;
    let counts: Allocation<i32> = runtime.zeros(rows)?;
    let out: Allocation<f32> = runtime.zeros(rows * HEADS * HEAD_DIM)?;
    let query: Allocation<f32> = runtime.zeros(rows * HEADS * HEAD_DIM)?;
    let q_idx = runtime.upload(queries.iter().map(|&q| f32::from(q)).collect::<Vec<_>>())?;
    let k_idx_raw: Allocation<f32> = runtime.zeros(rows * idx_dim)?;
    let k_norm: Allocation<f32> = runtime.zeros(idx_dim)?;
    let ring: Allocation<f32> = runtime.zeros(QSA_RAW_RING_SLOTS * idx_dim)?;
    // Pages in reverse order: a block's key lies where the table says, not where it stands.
    let pages = CAPACITY / PAGE;
    let page_blocks = PAGE / COMPRESS;
    let mut pool = vec![bf16::ZERO; BLOCKS * idx_dim];
    for (page, keys) in keys.chunks(page_blocks * idx_dim).enumerate() {
        let at = (pages - 1 - page) * page_blocks * idx_dim;
        for (slot, &key) in pool[at..].iter_mut().zip(keys) {
            *slot = bf16::from_f32(f32::from(key));
        }
    }
    let pool = runtime.upload(pool)?;
    let table = (0..pages)
        .rev()
        .map(|page| i32::try_from(page).unwrap_or(0));
    let table = runtime.upload(table.collect::<Vec<_>>())?;
    let mut metadata = vec![0_i32; rows * METADATA_FIELDS];
    for (record, &position) in metadata.chunks_mut(METADATA_FIELDS).zip(positions) {
        record[2] = position;
    }
    let metadata = runtime.upload(metadata)?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        kernels.stream_residual.sparse_attention(
            scope,
            plan,
            SparseAttentionBuffers {
                out: buffer(&out)?,
                query: buffer(&query)?,
                cache: state.cache([1.0; 2]),
                q_idx: buffer(&q_idx)?,
                k_idx_raw: buffer(&k_idx_raw)?,
                k_norm_weight: buffer(&k_norm)?,
                k_raw_ring: buffer(&ring)?,
                k_pool: buffer(&pool)?,
                selected_blocks: buffer(&selected)?,
                selected_counts: buffer(&counts)?,
                metadata: buffer(&metadata)?,
                table: buffer(&table)?,
                flashinfer_qsa: None,
            },
        )
    })?;
    device.tile().sync(graph.launch())?;
    let selected = runtime.read(&selected)?;
    let counts = runtime.read(&counts)?;
    counts
        .into_iter()
        .zip(selected.chunks(top_blocks))
        .map(|(count, blocks)| {
            let count = usize::try_from(count).map_err(|_| Error::invalid("negative count"))?;
            Ok(blocks[..count].to_vec())
        })
        .collect()
}

#[test]
#[ignore = "cuda-device: requires CUDA device"]
fn a_split_selection_matches_the_whole_scan_and_a_scalar_reference() -> Result<()> {
    let device = CudaDevice::new(0)?;
    // None completes a block, which would rewrite its key.
    let positions = [32_765, 29_041, 9_001, 2_602, 2_049, 1_101, 9, -1];
    for idx_dim in IDX_DIMS {
        let row = IDX_HEADS * idx_dim;
        let queries: Vec<i8> = integers(positions.len() * row, 7).collect();
        let keys: Vec<i8> = integers(BLOCKS * idx_dim, 11).collect();
        for top_blocks in [512, 300, 4] {
            let expected: Vec<Vec<i32>> = positions
                .iter()
                .zip(queries.chunks(row))
                .map(|(&position, query)| reference(query, &keys, idx_dim, (position, top_blocks)))
                .collect();
            for split in [false, true] {
                let selected = select(
                    &device,
                    (&positions, top_blocks),
                    (&queries, &keys),
                    (idx_dim, split),
                )?;
                for (row, (selected, expected)) in selected.iter().zip(&expected).enumerate() {
                    assert_eq!(
                        selected, expected,
                        "width {idx_dim} top {top_blocks} split {split} row {row}"
                    );
                }
            }
        }
    }
    Ok(())
}
