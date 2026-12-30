use crate::buffers::{buffer, kv_cache};
use crate::constants::{KV_BLOCK_TOKENS, METADATA_FIELDS};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::resident::narrow_kv::{KvLayout, KvState, NarrowState};
use crate::resident::shaped::{Shaped, StateTensor};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    FLASHINFER_HEADER_WORDS, SPARSE_ATTENTION_FLASHINFER_QSA,
};
use infer_cuda_kernels::contract::{
    AppendBuffers, Buffer, KvCache, PrefillAppendPlan, QSA_MAX_SPLITS, QSA_RAW_RING_SLOTS,
    SparseAttentionBuffers, SparseAttentionPlan, SparseQsaScratch,
};
use infer_ir::{SparseAttention, TensorOp};
use infer_reference_ops::{SparseIndexReference, reference_sparse_attention};
use infer_state::physical::{PagedRows, PhysicalTensor};

mod groups;
mod selection;

const QUERY_HEADS: usize = 8;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const Q_ROW_ELEMS: usize = QUERY_HEADS * HEAD_DIM;
const IDX_HEADS: usize = 4;
const IDX_DIM: usize = 32;
const COMPRESS_RATIO: usize = 4;
const BUDGET: usize = 16;
const TOP_BLOCKS: usize = BUDGET / COMPRESS_RATIO;
const ROTARY_DIM: usize = 16;
const ROPE_THETA: f32 = 10_000.0;
const NORM_EPS: f32 = 1e-6;
const NORM_OFFSET: f32 = 1.0;
const PREFILL_LEN: usize = 32;
const DECODE_STEPS: usize = 6;
const TOTAL_STEPS: usize = PREFILL_LEN + DECODE_STEPS;
const CAPACITY: usize = 128;
const MAX_ABS_ERR_F32: f32 = 1e-4;
const MAX_ABS_ERR_F16: f32 = 2e-3;
/// Half-ULP BF16 rounding bound (7 mantissa bits => ~0.78% max relative step).
const MAX_ABS_ERR_BF16: f32 = 2e-2;
/// Half-ULP E4M3 rounding bound at magnitude ~1.5 (3 mantissa bits => 6.25% max relative step).
const MAX_ABS_ERR_FP8: f32 = 0.10;
/// NVFP4 is compared with a reference that attends the same quantized rows, so only arithmetic
/// error remains.
const MAX_ABS_ERR_NVFP4: f32 = 1e-3;
/// Values one NVFP4 scale covers.
const NVFP4_BLOCK: usize = 16;
/// E2M1 magnitudes; a code's position decides ties, which go to the even one.
const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// Mantissa steps between two powers of two of a UE4M3 scale.
const UE4M3_STEPS: f32 = 8.0;

#[derive(Clone, Copy, Debug)]
enum KvMode {
    F32,
    F16,
    Bf16,
    Fp8,
    NvFp4,
}

fn synth(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let bucket =
                u16::try_from((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(97))) % 199)
                    .unwrap_or(0);
            (f32::from(bucket) - 99.0) * 0.015
        })
        .collect()
}

/// `row` as an NVFP4 cache with unit global scale returns it, computed from the format's
/// definition: each block's largest magnitude maps to 6 through a rounded E4M3 scale.
fn nvfp4_round_trip(row: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(row.len());
    for block in row.chunks(NVFP4_BLOCK) {
        let raw = block.iter().fold(0.0_f32, |max, v| max.max(v.abs())) / E2M1[7];
        let step = raw.log2().floor().exp2() / UE4M3_STEPS;
        let scale = (raw / step).round_ties_even() * step;
        out.extend(block.iter().map(|&value| {
            let target = value.abs() / scale;
            let mut best = (f32::INFINITY, 0.0);
            for (code, &magnitude) in E2M1.iter().enumerate() {
                let distance = (magnitude - target).abs();
                let even_tie = distance.total_cmp(&best.0).is_eq() && code % 2 == 0;
                if distance < best.0 || even_tie {
                    best = (distance, magnitude);
                }
            }
            (best.1 * scale).copysign(value)
        }));
    }
    out
}

fn sparse_op() -> TensorOp {
    TensorOp::Attention {
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: false,
        scale: None,
        sparse: Some(SparseAttention {
            query_heads: IDX_HEADS,
            kv_heads: 1,
            head_dim: IDX_DIM,
            compress_ratio: COMPRESS_RATIO,
            budget: BUDGET,
            rotary_dim: ROTARY_DIM,
            rope_theta: f64::from(ROPE_THETA),
            norm_epsilon: NORM_EPS,
            norm_offset: NORM_OFFSET,
        }),
    }
}

struct SequenceInputs {
    q: Vec<Vec<f32>>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    q_idx: Vec<Vec<f32>>,
    k_raw: Vec<Vec<f32>>,
    k_norm_weight: Vec<f32>,
}

impl SequenceInputs {
    fn build() -> Self {
        let mut q = Vec::with_capacity(TOTAL_STEPS);
        let mut k = Vec::with_capacity(TOTAL_STEPS);
        let mut v = Vec::with_capacity(TOTAL_STEPS);
        let mut q_idx = Vec::with_capacity(TOTAL_STEPS);
        let mut k_raw = Vec::with_capacity(TOTAL_STEPS);
        for t in 0..TOTAL_STEPS {
            q.push(synth(Q_ROW_ELEMS, 100 + t));
            k.push(synth(KV_HEADS * HEAD_DIM, 200 + t));
            v.push(synth(KV_HEADS * HEAD_DIM, 300 + t));
            let mut qi = synth(IDX_HEADS * IDX_DIM, 400 + t);
            let mut kr = synth(IDX_DIM, 500 + t);
            let block = t / COMPRESS_RATIO;
            if block == 1 || block == 5 {
                kr.fill(0.8);
            }
            if t >= BUDGET {
                qi.fill(0.5);
            }
            q_idx.push(qi);
            k_raw.push(kr);
        }
        Self {
            q,
            k,
            v,
            q_idx,
            k_raw,
            k_norm_weight: synth(IDX_DIM, 777),
        }
    }

    /// Scalar outputs of every step, attending cached rows as `stored` returns them.
    fn cpu_reference(&self, stored: fn(&[f32]) -> Vec<f32>) -> Result<Vec<Vec<f32>>> {
        let op = sparse_op();
        let mut kv_state = PhysicalTensor::Kv {
            keys: PagedRows::new(KV_HEADS * HEAD_DIM, KV_BLOCK_TOKENS, CAPACITY)?,
            values: PagedRows::new(KV_HEADS * HEAD_DIM, KV_BLOCK_TOKENS, CAPACITY)?,
        };
        let mut idx_state = SparseIndexReference::default();
        let mut outputs = Vec::with_capacity(TOTAL_STEPS);
        for t in 0..TOTAL_STEPS {
            let (keys, values) = (stored(&self.k[t]), stored(&self.v[t]));
            let inputs: [&[f32]; 6] = [
                &self.q[t],
                &keys,
                &values,
                &self.q_idx[t],
                &self.k_raw[t],
                &self.k_norm_weight,
            ];
            let mut out =
                reference_sparse_attention(&op, &inputs, &mut kv_state, &mut idx_state, t)?;
            outputs.push(out.remove(0));
        }
        Ok(outputs)
    }
}

fn concat_rows(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flat_map(|r| r.iter().copied()).collect()
}

fn plan_for(rule: usize, rows: usize) -> SparseAttentionPlan {
    SparseAttentionPlan {
        rule,
        rows,
        groups: 1,
        query_heads: QUERY_HEADS,
        kv_heads: KV_HEADS,
        head_dim: HEAD_DIM,
        window: 0,
        attn_scale: 1.0 / f32::from(u16::try_from(HEAD_DIM).unwrap_or(1)).sqrt(),
        kv_block: KV_BLOCK_TOKENS,
        idx_heads: IDX_HEADS,
        idx_dim: IDX_DIM,
        compress_ratio: COMPRESS_RATIO,
        top_blocks: TOP_BLOCKS,
        rotary_dim: ROTARY_DIM,
        rope_theta: ROPE_THETA,
        norm_eps: NORM_EPS,
        norm_offset: NORM_OFFSET,
    }
}

fn upload_f32(device: &CudaDevice, dst: &Allocation<f32>, data: &[f32]) -> Result<()> {
    let src = device.runtime().upload(data.to_vec())?;
    device.copy_d2d_at(dst, &src, 0, 0, data.len())
}

fn upload_i32(device: &CudaDevice, dst: &Allocation<i32>, data: &[i32]) -> Result<()> {
    let src = device.runtime().upload(data.to_vec())?;
    device.copy_d2d_at(dst, &src, 0, 0, data.len())
}

struct GpuFixture {
    table: Allocation<i32>,
    k_raw_ring: Allocation<f32>,
    k_pool: Allocation<bf16>,
    k_norm_weight: Allocation<f32>,
    selected_blocks: Allocation<i32>,
    selected_counts: Allocation<i32>,
    f32_keys: StateTensor,
    f32_values: StateTensor,
    narrow_kv: Option<NarrowState>,
    kv_scales: [f32; 2],
}

impl GpuFixture {
    fn new(device: &CudaDevice, k_norm_weight: &[f32], mode: KvMode) -> Result<Self> {
        let runtime = device.runtime();
        let blocks_per_page = KV_BLOCK_TOKENS / COMPRESS_RATIO;
        let total_pages = CAPACITY / KV_BLOCK_TOKENS;
        let layout = KvLayout {
            heads: KV_HEADS,
            rows: CAPACITY,
            dim: HEAD_DIM,
        };
        let (narrow_kv, kv_scales) = match mode {
            KvMode::F32 => (None, [1.0_f32, 1.0]),
            KvMode::F16 => (
                Some(NarrowState::F16(KvState::zeros(device, layout)?)),
                [1.0, 1.0],
            ),
            KvMode::Bf16 => (
                Some(NarrowState::Bf16(KvState::zeros(device, layout)?)),
                [1.0, 1.0],
            ),
            KvMode::Fp8 => (
                Some(NarrowState::Fp8(KvState::zeros(device, layout)?)),
                [1.5 / 448.0, 1.5 / 448.0],
            ),
            KvMode::NvFp4 => (
                Some(NarrowState::NvFp4(KvState::zeros(device, layout)?)),
                [1.0, 1.0],
            ),
        };
        Ok(Self {
            // Non-identity page permutation verifies paged addressing for both KV and k_pool.
            table: runtime.upload(vec![3_i32, 1, 0, 2])?,
            k_raw_ring: runtime.zeros(QSA_RAW_RING_SLOTS * IDX_DIM)?,
            k_pool: runtime.zeros(total_pages * blocks_per_page * IDX_DIM)?,
            k_norm_weight: runtime.upload(k_norm_weight.to_vec())?,
            selected_blocks: runtime.zeros(PREFILL_LEN * TOP_BLOCKS)?,
            selected_counts: runtime.zeros(PREFILL_LEN)?,
            f32_keys: StateTensor::F32(Shaped::zeros(device, vec![KV_HEADS, CAPACITY, HEAD_DIM])?),
            f32_values: StateTensor::F32(Shaped::zeros(
                device,
                vec![KV_HEADS, CAPACITY, HEAD_DIM],
            )?),
            narrow_kv,
            kv_scales,
        })
    }

    fn cache(&self) -> Result<KvCache<'_>> {
        self.narrow_kv.as_ref().map_or_else(
            || {
                kv_cache(
                    (&self.f32_keys, &self.f32_values),
                    KV_HEADS,
                    HEAD_DIM,
                    [1.0, 1.0],
                )
            },
            |narrow| Ok(narrow.cache(self.kv_scales)),
        )
    }
}

fn run_prefill(
    device: &CudaDevice,
    fixture: &GpuFixture,
    inputs: &SequenceInputs,
) -> Result<Vec<Vec<f32>>> {
    let runtime = device.runtime();
    let kernels = device.kernels();
    let q: Allocation<f32> = runtime.upload(concat_rows(&inputs.q[..PREFILL_LEN]))?;
    let k: Allocation<f32> = runtime.upload(concat_rows(&inputs.k[..PREFILL_LEN]))?;
    let v: Allocation<f32> = runtime.upload(concat_rows(&inputs.v[..PREFILL_LEN]))?;
    let qi: Allocation<f32> = runtime.upload(concat_rows(&inputs.q_idx[..PREFILL_LEN]))?;
    let kr: Allocation<f32> = runtime.upload(concat_rows(&inputs.k_raw[..PREFILL_LEN]))?;
    let out: Allocation<f32> = runtime.zeros(PREFILL_LEN * Q_ROW_ELEMS)?;
    let prefill_i32 = i32::try_from(PREFILL_LEN).map_err(|_| Error::invalid("prefill len"))?;
    let meta: Allocation<i32> = runtime.upload(vec![0_i32, prefill_i32, 0, 0])?;

    let graph = device.tile().capture(|scope| {
        let cache = fixture.cache()?;
        kernels.attention.append_prefill(
            scope,
            PrefillAppendPlan {
                lanes: PREFILL_LEN,
                rows: CAPACITY,
                block: KV_BLOCK_TOKENS,
            },
            AppendBuffers {
                cache,
                keys: buffer(&k)?,
                values: buffer(&v)?,
                metadata: buffer(&meta)?,
                table: buffer(&fixture.table)?,
            },
        )?;
        kernels.stream_residual.sparse_attention(
            scope,
            plan_for(1, PREFILL_LEN),
            SparseAttentionBuffers {
                out: buffer(&out)?,
                query: buffer(&q)?,
                cache,
                q_idx: buffer(&qi)?,
                k_idx_raw: buffer(&kr)?,
                k_norm_weight: buffer(&fixture.k_norm_weight)?,
                k_raw_ring: buffer(&fixture.k_raw_ring)?,
                k_pool: buffer(&fixture.k_pool)?,
                selected_blocks: buffer(&fixture.selected_blocks)?,
                selected_counts: buffer(&fixture.selected_counts)?,
                metadata: buffer(&meta)?,
                table: buffer(&fixture.table)?,
                flashinfer_qsa: None,
            },
        )
    })?;
    device.tile().sync(graph.launch())?;
    let host = runtime.read(&out)?;
    Ok(host
        .as_chunks::<Q_ROW_ELEMS>()
        .0
        .iter()
        .map(|row| row.to_vec())
        .collect())
}

fn run_decode(
    device: &CudaDevice,
    fixture: &GpuFixture,
    inputs: &SequenceInputs,
) -> Result<Vec<Vec<f32>>> {
    let runtime = device.runtime();
    let kernels = device.kernels();
    let dec_q: Allocation<f32> = runtime.zeros(Q_ROW_ELEMS)?;
    let dec_k: Allocation<f32> = runtime.zeros(KV_HEADS * HEAD_DIM)?;
    let dec_v: Allocation<f32> = runtime.zeros(KV_HEADS * HEAD_DIM)?;
    let dec_qi: Allocation<f32> = runtime.zeros(IDX_HEADS * IDX_DIM)?;
    let dec_kr: Allocation<f32> = runtime.zeros(IDX_DIM)?;
    let dec_out: Allocation<f32> = runtime.zeros(Q_ROW_ELEMS)?;
    let dec_meta: Allocation<i32> = runtime.zeros(METADATA_FIELDS)?;

    let graph = device.tile().capture(|scope| {
        let cache = fixture.cache()?;
        kernels.attention.append(
            scope,
            AppendBuffers {
                cache,
                keys: buffer(&dec_k)?,
                values: buffer(&dec_v)?,
                metadata: buffer(&dec_meta)?,
                table: buffer(&fixture.table)?,
            },
        )?;
        kernels.stream_residual.sparse_attention(
            scope,
            plan_for(0, 1),
            SparseAttentionBuffers {
                out: buffer(&dec_out)?,
                query: buffer(&dec_q)?,
                cache,
                q_idx: buffer(&dec_qi)?,
                k_idx_raw: buffer(&dec_kr)?,
                k_norm_weight: buffer(&fixture.k_norm_weight)?,
                k_raw_ring: buffer(&fixture.k_raw_ring)?,
                k_pool: buffer(&fixture.k_pool)?,
                selected_blocks: buffer(&fixture.selected_blocks)?,
                selected_counts: buffer(&fixture.selected_counts)?,
                metadata: buffer(&dec_meta)?,
                table: buffer(&fixture.table)?,
                flashinfer_qsa: None,
            },
        )
    })?;
    let mut outputs = Vec::with_capacity(DECODE_STEPS);
    for step in PREFILL_LEN..TOTAL_STEPS {
        let step_i32 = i32::try_from(step).map_err(|_| Error::invalid("step overflow"))?;
        upload_f32(device, &dec_q, &inputs.q[step])?;
        upload_f32(device, &dec_k, &inputs.k[step])?;
        upload_f32(device, &dec_v, &inputs.v[step])?;
        upload_f32(device, &dec_qi, &inputs.q_idx[step])?;
        upload_f32(device, &dec_kr, &inputs.k_raw[step])?;
        upload_i32(device, &dec_meta, &[0_i32, 0, step_i32, 0])?;
        device.tile().sync(graph.launch())?;
        outputs.push(runtime.read(&dec_out)?);
    }
    Ok(outputs)
}

#[test]
#[ignore = "cuda-device: requires CUDA device"]
fn cuda_sparse_attention_matches_scalar_reference_across_prefill_decode_and_paging() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let inputs = SequenceInputs::build();
    let exact = inputs.cpu_reference(<[f32]>::to_vec)?;
    let nvfp4 = inputs.cpu_reference(nvfp4_round_trip)?;
    for (mode, tol) in [
        (KvMode::F32, MAX_ABS_ERR_F32),
        (KvMode::F16, MAX_ABS_ERR_F16),
        (KvMode::Bf16, MAX_ABS_ERR_BF16),
        (KvMode::Fp8, MAX_ABS_ERR_FP8),
        (KvMode::NvFp4, MAX_ABS_ERR_NVFP4),
    ] {
        let expected = match mode {
            KvMode::NvFp4 => &nvfp4,
            KvMode::F32 | KvMode::F16 | KvMode::Bf16 | KvMode::Fp8 => &exact,
        };
        let fixture = GpuFixture::new(&device, &inputs.k_norm_weight, mode)?;
        let mut actual = run_prefill(&device, &fixture, &inputs)?;
        actual.extend(run_decode(&device, &fixture, &inputs)?);
        assert_eq!(actual.len(), expected.len());
        let mut worst = 0.0_f32;
        for (step, (got, want)) in actual.iter().zip(expected).enumerate() {
            for (idx, (&g, &w)) in got.iter().zip(want).enumerate() {
                assert!(g.is_finite(), "non-finite output at step {step}, idx {idx}");
                let err = (g - w).abs();
                worst = worst.max(err);
                assert!(
                    err <= tol,
                    "mode={mode:?} step={step} idx={idx}: got {g}, want {w} (err {err} > {tol})"
                );
            }
        }
        eprintln!("QSA GPU vs CPU scalar reference (mode={mode:?}): worst_abs_err={worst:.6}");
    }
    Ok(())
}

const FI_Q_HEADS: usize = 16;
const FI_KV_HEADS: usize = 2;
const FI_HEAD_DIM: usize = 256;
const FI_Q_ROW_ELEMS: usize = FI_Q_HEADS * FI_HEAD_DIM;
const FI_TOPK_TOKENS: usize = PREFILL_LEN + COMPRESS_RATIO;
/// Blocks of the whole prompt: a budget this large makes every prompt row plain causal attention.
const ALL_BLOCKS: usize = PREFILL_LEN / COMPRESS_RATIO;
/// Candidate rows of one verification step: the last positions of the prefilled prompt.
const VERIFY_ROWS: usize = 8;
const VERIFY_START: usize = PREFILL_LEN - VERIFY_ROWS;

/// Host inputs of one head-dim-256 QSA comparison.
struct Dim256Inputs<'a> {
    query: &'a [f32],
    keys: &'a [f32],
    values: &'a [f32],
    idx_query: &'a [f32],
    idx_keys: &'a [f32],
    k_norm_weight: &'a [f32],
    top_blocks: usize,
}

/// Tensor-Core QSA scratch sized for every row of the prompt.
struct QsaScratchAlloc {
    q_bf16: Allocation<bf16>,
    indices: Allocation<i32>,
    token_to_req: Allocation<i32>,
    causal_header: Allocation<i32>,
    partial_out: Allocation<f32>,
    partial_lse: Allocation<f32>,
}

impl QsaScratchAlloc {
    fn new(device: &CudaDevice) -> Result<Self> {
        let runtime = device.runtime();
        Ok(Self {
            q_bf16: runtime.zeros(PREFILL_LEN * FI_Q_ROW_ELEMS)?,
            indices: runtime.zeros(PREFILL_LEN * (FI_TOPK_TOKENS + 1))?,
            token_to_req: runtime.zeros(PREFILL_LEN)?,
            causal_header: runtime.zeros(FLASHINFER_HEADER_WORDS)?,
            partial_out: runtime.zeros(QSA_MAX_SPLITS * PREFILL_LEN * FI_Q_ROW_ELEMS)?,
            partial_lse: runtime.zeros(QSA_MAX_SPLITS * PREFILL_LEN * FI_Q_HEADS)?,
        })
    }

    fn scratch(&self) -> Result<SparseQsaScratch<'_>> {
        Ok(SparseQsaScratch {
            q_bf16: buffer(&self.q_bf16)?,
            indices: buffer(&self.indices)?,
            token_to_req: buffer(&self.token_to_req)?,
            causal_header: buffer(&self.causal_header)?,
            partial_out: buffer(&self.partial_out)?,
            partial_lse: buffer(&self.partial_lse)?,
            topk_tokens: FI_TOPK_TOKENS,
        })
    }
}

fn dim256_plan(rule: usize, rows: usize, top_blocks: usize) -> SparseAttentionPlan {
    let mut plan = plan_for(rule, rows);
    plan.top_blocks = top_blocks;
    plan.query_heads = FI_Q_HEADS;
    plan.kv_heads = FI_KV_HEADS;
    plan.head_dim = FI_HEAD_DIM;
    plan.attn_scale = 1.0 / f32::from(u16::try_from(FI_HEAD_DIM).unwrap_or(1)).sqrt();
    plan
}

/// Rotary position offset written into field 0 of each rule-0 record. Production rule-0
/// metadata carries the rotary position there, which attention must not read.
const ROPE_FIELD_OFFSET: i32 = 1000;
/// Verification rows past this one are inactive lanes (state position `-1`).
const ACTIVE_VERIFY_ROWS: usize = VERIFY_ROWS - 1;

/// Per-row (rule 0) metadata of the verification rows: each row's own
/// `[rotary, token, state position, flag]` record, the last row an inactive lane.
fn verify_metadata() -> Result<Vec<i32>> {
    let mut fields = Vec::with_capacity(VERIFY_ROWS * METADATA_FIELDS);
    for (row, position) in (VERIFY_START..PREFILL_LEN).enumerate() {
        let position = i32::try_from(position).map_err(|_| Error::invalid("position overflow"))?;
        let state = if row < ACTIVE_VERIFY_ROWS {
            position
        } else {
            -1
        };
        fields.extend([position + ROPE_FIELD_OFFSET, 7, state, 0]);
    }
    Ok(fields)
}

/// The verification rows of a prompt-wide row-major tensor `width` columns wide.
fn verify_rows(all: &Allocation<f32>, width: usize) -> Result<Buffer<'_, f32>> {
    buffer(all)?.slice(VERIFY_START * width..PREFILL_LEN * width)
}

/// Prefill a prompt through sparse attention, then attend a verification step of
/// [`VERIFY_ROWS`] per-row-positioned candidates over the same cache: returns both outputs,
/// through Tensor-Core QSA when `use_flashinfer` and the SIMT kernel otherwise.
fn run_dim256_qsa_case(
    device: &CudaDevice,
    (kv_mode, scales): (KvMode, [f32; 2]),
    use_flashinfer: bool,
    inputs: &Dim256Inputs<'_>,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let runtime = device.runtime();
    let kernels = device.kernels();
    let layout = KvLayout {
        heads: FI_KV_HEADS,
        rows: CAPACITY,
        dim: FI_HEAD_DIM,
    };
    let narrow = match kv_mode {
        KvMode::Fp8 => NarrowState::Fp8(KvState::zeros(device, layout)?),
        KvMode::NvFp4 => NarrowState::NvFp4(KvState::zeros(device, layout)?),
        _ => NarrowState::Bf16(KvState::zeros(device, layout)?),
    };
    let table: Allocation<i32> = runtime.upload(vec![3_i32, 1, 0, 2])?;
    let blocks_per_page = KV_BLOCK_TOKENS / COMPRESS_RATIO;
    let k_raw_ring: Allocation<f32> = runtime.zeros(QSA_RAW_RING_SLOTS * IDX_DIM)?;
    let k_pool: Allocation<bf16> =
        runtime.zeros((CAPACITY / KV_BLOCK_TOKENS) * blocks_per_page * IDX_DIM)?;
    let k_norm_buf = runtime.upload(inputs.k_norm_weight.to_vec())?;
    let selected_blocks: Allocation<i32> = runtime.zeros(PREFILL_LEN * inputs.top_blocks)?;
    let selected_counts: Allocation<i32> = runtime.zeros(PREFILL_LEN)?;
    let q = runtime.upload(inputs.query.to_vec())?;
    let k = runtime.upload(inputs.keys.to_vec())?;
    let v = runtime.upload(inputs.values.to_vec())?;
    let qi = runtime.upload(inputs.idx_query.to_vec())?;
    let kr = runtime.upload(inputs.idx_keys.to_vec())?;
    let out: Allocation<f32> = runtime.zeros(PREFILL_LEN * FI_Q_ROW_ELEMS)?;
    let verify_out: Allocation<f32> = runtime.zeros(VERIFY_ROWS * FI_Q_ROW_ELEMS)?;
    let meta: Allocation<i32> =
        runtime.upload(vec![0_i32, i32::try_from(PREFILL_LEN).unwrap_or(0), 0, 0])?;
    let verify_meta: Allocation<i32> = runtime.upload(verify_metadata()?)?;
    let scratch = QsaScratchAlloc::new(device)?;

    let graph = device.tile().capture(|scope| {
        let cache = narrow.cache(scales);
        kernels.attention.append_prefill(
            scope,
            PrefillAppendPlan {
                lanes: PREFILL_LEN,
                rows: CAPACITY,
                block: KV_BLOCK_TOKENS,
            },
            AppendBuffers {
                cache,
                keys: buffer(&k)?,
                values: buffer(&v)?,
                metadata: buffer(&meta)?,
                table: buffer(&table)?,
            },
        )?;
        let step = |plan, (out, query, q_idx, k_idx_raw), metadata| {
            kernels.stream_residual.sparse_attention(
                scope,
                plan,
                SparseAttentionBuffers {
                    out,
                    query,
                    cache,
                    q_idx,
                    k_idx_raw,
                    k_norm_weight: buffer(&k_norm_buf)?,
                    k_raw_ring: buffer(&k_raw_ring)?,
                    k_pool: buffer(&k_pool)?,
                    selected_blocks: buffer(&selected_blocks)?,
                    selected_counts: buffer(&selected_counts)?,
                    metadata,
                    table: buffer(&table)?,
                    flashinfer_qsa: use_flashinfer.then(|| scratch.scratch()).transpose()?,
                },
            )
        };
        step(
            dim256_plan(1, PREFILL_LEN, inputs.top_blocks),
            (buffer(&out)?, buffer(&q)?, buffer(&qi)?, buffer(&kr)?),
            buffer(&meta)?,
        )?;
        step(
            dim256_plan(0, VERIFY_ROWS, inputs.top_blocks),
            (
                buffer(&verify_out)?,
                verify_rows(&q, FI_Q_ROW_ELEMS)?,
                verify_rows(&qi, IDX_HEADS * IDX_DIM)?,
                verify_rows(&kr, IDX_DIM)?,
            ),
            buffer(&verify_meta)?,
        )
    })?;
    device.tile().sync(graph.launch())?;
    Ok((runtime.read(&out)?, runtime.read(&verify_out)?))
}

#[test]
#[ignore = "cuda-device: requires CUDA device"]
fn flashinfer_qsa_matches_simt_across_narrow_kv_at_head_dim_256() -> Result<()> {
    const FI_TOL: f32 = 2e-2;

    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    assert!(
        SPARSE_ATTENTION_FLASHINFER_QSA.runs_on(&device.cell_target()),
        "this device must run Tensor-Core QSA, or the comparison would run SIMT twice"
    );
    let query = synth(PREFILL_LEN * FI_Q_HEADS * FI_HEAD_DIM, 101);
    let keys = synth(PREFILL_LEN * FI_KV_HEADS * FI_HEAD_DIM, 202);
    let values = synth(PREFILL_LEN * FI_KV_HEADS * FI_HEAD_DIM, 303);
    let idx_query = synth(PREFILL_LEN * IDX_HEADS * IDX_DIM, 404);
    let idx_keys = synth(PREFILL_LEN * IDX_DIM, 505);
    let k_norm_weight = synth(IDX_DIM, 606);
    // The last case selects the whole prefix, which BF16 caches attend as causal attention.
    for (mode, top_blocks) in [
        ((KvMode::Fp8, [1.5_f32 / 448.0, 1.25 / 448.0]), TOP_BLOCKS),
        ((KvMode::NvFp4, [1.0, 1.0]), TOP_BLOCKS),
        ((KvMode::NvFp4, [0.5, 0.25]), ALL_BLOCKS),
        ((KvMode::Bf16, [1.0, 1.0]), TOP_BLOCKS),
        ((KvMode::Bf16, [1.0, 1.0]), ALL_BLOCKS),
    ] {
        let inputs = Dim256Inputs {
            query: &query,
            keys: &keys,
            values: &values,
            idx_query: &idx_query,
            idx_keys: &idx_keys,
            k_norm_weight: &k_norm_weight,
            top_blocks,
        };
        let simt = run_dim256_qsa_case(&device, mode, false, &inputs)?;
        let fi = run_dim256_qsa_case(&device, mode, true, &inputs)?;
        for (step, simt, fi) in [("prefill", &simt.0, &fi.0), ("verify", &simt.1, &fi.1)] {
            let mut worst = 0.0_f32;
            for (idx, (&a, &b)) in simt.iter().zip(fi).enumerate() {
                assert!(
                    a.is_finite() && b.is_finite(),
                    "{step}: non-finite at {idx}"
                );
                let diff = (a - b).abs();
                worst = worst.max(diff);
                assert!(
                    diff <= FI_TOL,
                    "{step} mode={:?} blocks={top_blocks} idx={idx}: simt={a}, flashinfer={b}, diff={diff} > {FI_TOL}",
                    mode.0
                );
            }
            assert!(
                simt.iter().any(|&a| a != 0.0),
                "{step}: SIMT wrote no output"
            );
            if step == "verify" {
                let inactive = &fi[ACTIVE_VERIFY_ROWS * FI_Q_ROW_ELEMS..];
                assert!(inactive.iter().all(|&a| a == 0.0), "inactive lane attended");
            }
            eprintln!(
                "FlashInfer QSA {step} {:?} blocks={top_blocks} max diff vs SIMT: {worst:.6}",
                mode.0
            );
        }
    }
    Ok(())
}
