//! Two prompts packed in one graph must attend as each does alone.
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::buffers::buffer;
use crate::resident::narrow_kv::{KvLayout, KvState, NarrowState};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    AppendBuffers, PrefillAppendPlan, QSA_MAX_SPLITS, QSA_PAIR_RULE, QSA_RAW_RING_SLOTS,
    SparseAttentionBuffers, SparseAttentionPlan, SparseQsaScratch,
};
use std::iter::repeat_with;

const LANES: usize = 128;
const QUERY_HEADS: usize = 16;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 256;
const INDEX_HEADS: usize = 4;
const INDEX_DIM: usize = 32;
const COMPRESS_RATIO: usize = 4;
const TOP_BLOCKS: usize = 4;
const TOPK_TOKENS: usize = TOP_BLOCKS * COMPRESS_RATIO + COMPRESS_RATIO;
/// Pages of one sequence and of the cache both share.
const TABLE: usize = 4;
const PAGES: usize = 2 * TABLE;
const CAPACITY: usize = PAGES * KV_BLOCK_TOKENS;
const SCALES: [f32; 2] = [1.5 / 448.0, 1.25 / 448.0];
/// Bits of the last metadata field below the first row.
const FIRST_SHIFT: usize = 16;

/// Tokens of one sequence in a graph.
#[derive(Clone, Copy)]
struct Part {
    base: usize,
    rows: usize,
    first: usize,
    pages: [i32; TABLE],
}

const PARTS: [Part; 2] = [
    Part {
        base: 16,
        rows: 50,
        first: 0,
        pages: [3, 6, 1, 4],
    },
    Part {
        base: 0,
        rows: 60,
        first: 64,
        pages: [0, 5, 7, 2],
    },
];

fn synth(width: usize, seed: usize, skip: usize) -> Vec<f32> {
    (skip * width..(skip + LANES) * width)
        .map(|i| {
            let bucket = u16::try_from((i * 31 + seed * 97) % 199).unwrap_or(0);
            (f32::from(bucket) - 99.0) * 0.015
        })
        .collect()
}

struct Outcome {
    rows: Vec<f32>,
    rings: Vec<Vec<f32>>,
}

/// Attend `parts` over fresh state, their input rows `skip` rows into the common inputs.
fn attend(device: &CudaDevice, parts: &[Part], skip: usize) -> Result<Outcome> {
    let runtime = device.runtime();
    let field = |value: usize| i32::try_from(value).map_err(|_| Error::invalid("test metadata"));
    let mut records = Vec::new();
    for part in parts {
        let packed = part.first << FIRST_SHIFT;
        records.extend([field(part.base)?, field(part.rows)?, 0, field(packed)?]);
    }
    let input = |width, seed| runtime.upload(synth(width, seed, skip));
    let metadata = runtime.upload(records)?;
    let table = runtime.upload(parts.iter().flat_map(|part| part.pages).collect())?;
    let layout = KvLayout {
        heads: KV_HEADS,
        rows: CAPACITY,
        dim: HEAD_DIM,
    };
    let narrow = NarrowState::Fp8(KvState::zeros(device, layout)?);
    let rings: Vec<Allocation<f32>> = repeat_with(|| runtime.zeros(QSA_RAW_RING_SLOTS * INDEX_DIM))
        .take(parts.len())
        .collect::<Result<_>>()?;
    let pool: Allocation<bf16> = runtime.zeros(CAPACITY / COMPRESS_RATIO * INDEX_DIM)?;
    let norm = runtime.upload(synth(1, 6, 0)[..INDEX_DIM].to_vec())?;
    let (query, keys) = (
        input(QUERY_HEADS * HEAD_DIM, 1)?,
        input(KV_HEADS * HEAD_DIM, 2)?,
    );
    let values = input(KV_HEADS * HEAD_DIM, 3)?;
    let (index_query, index_keys) = (input(INDEX_HEADS * INDEX_DIM, 4)?, input(INDEX_DIM, 5)?);
    let selected = runtime.zeros::<i32>(LANES * TOP_BLOCKS)?;
    let counts = runtime.zeros::<i32>(LANES)?;
    let (q_bf16, indices, token_to_req) = (
        runtime.zeros::<bf16>(LANES * QUERY_HEADS * HEAD_DIM)?,
        runtime.zeros::<i32>(LANES * (TOPK_TOKENS + 1))?,
        runtime.zeros::<i32>(LANES)?,
    );
    let partial_lse = runtime.zeros::<f32>(QSA_MAX_SPLITS * LANES * QUERY_HEADS)?;
    let partial_out = runtime.zeros::<f32>(partial_lse.len() * HEAD_DIM)?;
    let output = runtime.zeros::<f32>(LANES * QUERY_HEADS * HEAD_DIM)?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        let cache = narrow.cache(SCALES);
        for part in 0..parts.len() {
            let append = AppendBuffers {
                cache,
                keys: buffer(&keys)?,
                values: buffer(&values)?,
                metadata: buffer(&metadata)?.slice(part * 4..(part + 1) * 4)?,
                table: buffer(&table)?.slice(part * TABLE..(part + 1) * TABLE)?,
            };
            let plan = PrefillAppendPlan {
                lanes: LANES,
                rows: CAPACITY,
                block: KV_BLOCK_TOKENS,
            };
            kernels.attention.append_prefill(scope, plan, append)?;
        }
        kernels.stream_residual.sparse_attention(
            scope,
            plan(parts.len()),
            SparseAttentionBuffers {
                out: buffer(&output)?,
                query: buffer(&query)?,
                cache,
                q_idx: buffer(&index_query)?,
                k_idx_raw: buffer(&index_keys)?,
                k_norm_weight: buffer(&norm)?,
                k_raw_ring: buffer(&rings[0])?,
                second_ring: rings.get(1).map(buffer).transpose()?,
                k_pool: buffer(&pool)?,
                selected_blocks: buffer(&selected)?,
                selected_counts: buffer(&counts)?,
                metadata: buffer(&metadata)?,
                table: buffer(&table)?,
                flashinfer_qsa: Some(SparseQsaScratch {
                    q_bf16: buffer(&q_bf16)?,
                    indices: buffer(&indices)?,
                    token_to_req: buffer(&token_to_req)?,
                    partial_out: buffer(&partial_out)?,
                    partial_lse: buffer(&partial_lse)?,
                    topk_tokens: TOPK_TOKENS,
                }),
            },
        )
    })?;
    device.tile().sync(graph.launch())?;
    Ok(Outcome {
        rows: runtime.read(&output)?,
        rings: rings
            .iter()
            .map(|ring| runtime.read(ring))
            .collect::<Result<_>>()?,
    })
}

fn plan(parts: usize) -> SparseAttentionPlan {
    SparseAttentionPlan {
        rule: if parts == 2 { QSA_PAIR_RULE } else { 1 },
        rows: LANES,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window: 0,
        attn_scale: 1.0 / 16.0,
        kv_block: KV_BLOCK_TOKENS,
        idx_heads: INDEX_HEADS,
        idx_dim: INDEX_DIM,
        compress_ratio: COMPRESS_RATIO,
        top_blocks: TOP_BLOCKS,
        rotary_dim: 16,
        rope_theta: 10_000.0,
        norm_eps: 1e-6,
        norm_offset: 1.0,
    }
}

#[test]
#[ignore = "cuda-device: requires CUDA device"]
fn packed_prompts_attend_as_each_does_alone() -> Result<()> {
    const WIDTH: usize = QUERY_HEADS * HEAD_DIM;
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let packed = attend(&device, &PARTS, 0)?;
    let mut covered = [false; LANES];
    for (part, ring) in PARTS.iter().zip(&packed.rings) {
        let alone = attend(&device, &[Part { first: 0, ..*part }], part.first)?;
        let rows = &packed.rows[part.first * WIDTH..(part.first + part.rows) * WIDTH];
        assert!(rows.iter().any(|&value| value != 0.0));
        assert_eq!(rows, &alone.rows[..part.rows * WIDTH]);
        assert_eq!(ring, &alone.rings[0]);
        covered[part.first..part.first + part.rows].fill(true);
    }
    for (row, output) in packed.rows.chunks_exact(WIDTH).enumerate() {
        assert!(covered[row] || output.iter().all(|&value| value == 0.0));
    }
    // An empty second part leaves the first as it is alone.
    let empty = Part {
        rows: 0,
        ..PARTS[1]
    };
    let single = attend(&device, &[PARTS[0], empty], 0)?;
    let end = PARTS[0].rows * WIDTH;
    assert_eq!(single.rows[..end], packed.rows[..end]);
    assert!(single.rows[end..].iter().all(|&value| value == 0.0));
    Ok(())
}
