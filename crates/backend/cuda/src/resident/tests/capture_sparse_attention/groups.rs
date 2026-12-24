//! One sparse launch over several sequences against one launch per sequence.
use super::{
    CAPACITY, COMPRESS_RATIO, FI_HEAD_DIM, FI_KV_HEADS, FI_Q_ROW_ELEMS, IDX_DIM, IDX_HEADS,
    PREFILL_LEN, QsaScratchAlloc, TOP_BLOCKS, VERIFY_ROWS, dim256_plan, synth,
};
use crate::constants::{KV_BLOCK_TOKENS, METADATA_FIELDS};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::buffers::buffer;
use crate::resident::narrow_kv::{KvLayout, KvState, NarrowState};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    AppendBuffers, Buffer, PrefillAppendPlan, QSA_RAW_RING_SLOTS, SparseAttentionBuffers,
    SparseAttentionPlan, Width,
};

const SEQUENCES: usize = 2;
const PAGES_PER_SEQUENCE: usize = CAPACITY / KV_BLOCK_TOKENS / SEQUENCES;
const RING: usize = QSA_RAW_RING_SLOTS * IDX_DIM;
/// First verified position of each sequence, and the lanes past them left inactive.
const STARTS: [usize; SEQUENCES] = [PREFILL_LEN - VERIFY_ROWS, PREFILL_LEN - VERIFY_ROWS - 3];
const INACTIVE: [usize; SEQUENCES] = [1, 2];

/// Prompt operands of both sequences, one after another.
struct Operands {
    query: Allocation<f32>,
    keys: Allocation<f32>,
    values: Allocation<f32>,
    q_idx: Allocation<f32>,
    k_idx: Allocation<f32>,
}

impl Operands {
    fn new(device: &CudaDevice) -> Result<Self> {
        let rows = SEQUENCES * PREFILL_LEN;
        let upload = |width, seed| device.runtime().upload(synth(rows * width, seed));
        Ok(Self {
            query: upload(FI_Q_ROW_ELEMS, 11)?,
            keys: upload(FI_KV_HEADS * FI_HEAD_DIM, 12)?,
            values: upload(FI_KV_HEADS * FI_HEAD_DIM, 13)?,
            q_idx: upload(IDX_HEADS * IDX_DIM, 14)?,
            k_idx: upload(IDX_DIM, 15)?,
        })
    }
}

/// Rows of `part` of `parts` equal parts of `all`.
fn part<T: Width>(all: Buffer<'_, T>, part: usize, parts: usize) -> Result<Buffer<'_, T>> {
    let len = all.len() / parts;
    all.slice(part * len..(part + 1) * len)
}

fn verify_metadata() -> Result<Vec<i32>> {
    let mut fields = Vec::with_capacity(SEQUENCES * VERIFY_ROWS * METADATA_FIELDS);
    for (start, inactive) in STARTS.into_iter().zip(INACTIVE) {
        for row in 0..VERIFY_ROWS {
            let position =
                i32::try_from(start + row).map_err(|_| Error::invalid("position overflow"))?;
            let state = if row + inactive < VERIFY_ROWS {
                position
            } else {
                -1
            };
            fields.extend([position, 0, state, 0]);
        }
    }
    Ok(fields)
}

/// The verified rows of both sequences of a prompt tensor `width` columns wide.
fn verify_rows(
    device: &CudaDevice,
    all: &Allocation<f32>,
    width: usize,
) -> Result<Allocation<f32>> {
    let host = device.runtime().read(all)?;
    let mut rows = Vec::with_capacity(SEQUENCES * VERIFY_ROWS * width);
    for (sequence, start) in STARTS.into_iter().enumerate() {
        let first = (sequence * PREFILL_LEN + start) * width;
        rows.extend_from_slice(&host[first..first + VERIFY_ROWS * width]);
    }
    device.runtime().upload(rows)
}

/// Outputs, raw key rings and key pool after both sequences prefill and then verify, in `launches`
/// verification launches.
fn run(
    device: &CudaDevice,
    inputs: &Operands,
    launches: usize,
    tensor_core: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<bf16>)> {
    let runtime = device.runtime();
    let kernels = device.kernels();
    let layout = KvLayout {
        heads: FI_KV_HEADS,
        rows: CAPACITY,
        dim: FI_HEAD_DIM,
    };
    let narrow = NarrowState::Bf16(KvState::zeros(device, layout)?);
    let table: Allocation<i32> = runtime.upload(vec![3_i32, 1, 0, 2])?;
    let rings: Allocation<f32> = runtime.zeros(SEQUENCES * RING)?;
    let pool: Allocation<bf16> = runtime.zeros(CAPACITY / COMPRESS_RATIO * IDX_DIM)?;
    let norm = runtime.upload(synth(IDX_DIM, 16))?;
    let selected: Allocation<i32> = runtime.zeros(PREFILL_LEN * TOP_BLOCKS)?;
    let counts: Allocation<i32> = runtime.zeros(PREFILL_LEN)?;
    let scratch = QsaScratchAlloc::new(device)?;
    let prompt_out: Allocation<f32> = runtime.zeros(PREFILL_LEN * FI_Q_ROW_ELEMS)?;
    let out: Allocation<f32> = runtime.zeros(SEQUENCES * VERIFY_ROWS * FI_Q_ROW_ELEMS)?;
    let prompt = i32::try_from(PREFILL_LEN).map_err(|_| Error::invalid("prompt"))?;
    let prompt_meta: Allocation<i32> = runtime.upload(vec![0, prompt, 0, 0])?;
    let verify_meta: Allocation<i32> = runtime.upload(verify_metadata()?)?;
    let query = verify_rows(device, &inputs.query, FI_Q_ROW_ELEMS)?;
    let q_idx = verify_rows(device, &inputs.q_idx, IDX_HEADS * IDX_DIM)?;
    let k_idx = verify_rows(device, &inputs.k_idx, IDX_DIM)?;
    let graph = device.tile().capture(|scope| {
        let cache = narrow.cache([1.0, 1.0]);
        let attend = |plan: SparseAttentionPlan,
                      (at, parts): (usize, usize),
                      (out, metadata): (Buffer<'_, f32>, Buffer<'_, i32>),
                      [query, q_idx, k_idx]: [&Allocation<f32>; 3]| {
            kernels.stream_residual.sparse_attention(
                scope,
                plan,
                SparseAttentionBuffers {
                    out,
                    query: part(buffer(query)?, at, parts)?,
                    cache,
                    q_idx: part(buffer(q_idx)?, at, parts)?,
                    k_idx_raw: part(buffer(k_idx)?, at, parts)?,
                    k_norm_weight: buffer(&norm)?,
                    k_raw_ring: part(buffer(&rings)?, at, parts)?,
                    k_pool: buffer(&pool)?,
                    selected_blocks: buffer(&selected)?,
                    selected_counts: buffer(&counts)?,
                    metadata,
                    table: part(buffer(&table)?, at, parts)?,
                    flashinfer_qsa: tensor_core.then(|| scratch.scratch()).transpose()?,
                },
            )
        };
        for sequence in 0..SEQUENCES {
            let at = (sequence, SEQUENCES);
            kernels.attention.append_prefill(
                scope,
                PrefillAppendPlan {
                    lanes: PREFILL_LEN,
                    rows: CAPACITY,
                    block: KV_BLOCK_TOKENS,
                },
                AppendBuffers {
                    cache,
                    keys: part(buffer(&inputs.keys)?, at.0, at.1)?,
                    values: part(buffer(&inputs.values)?, at.0, at.1)?,
                    metadata: buffer(&prompt_meta)?,
                    table: part(buffer(&table)?, at.0, at.1)?,
                },
            )?;
            attend(
                dim256_plan(1, PREFILL_LEN, TOP_BLOCKS),
                at,
                (buffer(&prompt_out)?, buffer(&prompt_meta)?),
                [&inputs.query, &inputs.q_idx, &inputs.k_idx],
            )?;
        }
        for launch in 0..launches {
            let groups = SEQUENCES / launches;
            let mut plan = dim256_plan(0, groups * VERIFY_ROWS, TOP_BLOCKS);
            plan.groups = groups;
            attend(
                plan,
                (launch, launches),
                (
                    part(buffer(&out)?, launch, launches)?,
                    part(buffer(&verify_meta)?, launch, launches)?,
                ),
                [&query, &q_idx, &k_idx],
            )?;
        }
        Ok(())
    })?;
    device.tile().sync(graph.launch())?;
    Ok((
        runtime.read(&out)?,
        runtime.read(&rings)?,
        runtime.read(&pool)?,
    ))
}

#[test]
#[ignore = "cuda-device: requires CUDA device"]
fn one_launch_over_sequences_matches_one_launch_each() -> Result<()> {
    const { assert!(PAGES_PER_SEQUENCE * KV_BLOCK_TOKENS >= PREFILL_LEN) };
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let inputs = Operands::new(&device)?;
    for tensor_core in [false, true] {
        let each = run(&device, &inputs, SEQUENCES, tensor_core)?;
        let one = run(&device, &inputs, 1, tensor_core)?;
        assert!(each.0.iter().all(|value| value.is_finite()));
        for sequence in 0..SEQUENCES {
            let row = sequence * VERIFY_ROWS * FI_Q_ROW_ELEMS;
            let attended = &each.0[row..row + FI_Q_ROW_ELEMS];
            assert!(attended.iter().any(|&value| value != 0.0));
        }
        assert_eq!(one.0, each.0, "outputs, tensor_core={tensor_core}");
        assert_eq!(one.1, each.1, "raw key rings, tensor_core={tensor_core}");
        assert_eq!(one.2, each.2, "key pool, tensor_core={tensor_core}");
    }
    Ok(())
}
