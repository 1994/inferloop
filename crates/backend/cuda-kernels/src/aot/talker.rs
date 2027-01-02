//! Safe driver-only PTX launchers for the `talker-ops` CUDA fatbin (`SM_80+`).
//!
//! Every launcher validates extents and dispatches through [`LaunchSpec::enqueue_on_stream_id`]
//! with zero `unsafe` blocks.
#[cfg(fatbin_kernels)]
use super::fatbin::{LoadedFatbin, MIN_SM80, embedded};
use super::runtime::{Argument, Function, LaunchSpec};
use crate::contract::buffer::{Bf16, Buffer};
use infer_core::{Error, Result};
#[cfg(fatbin_kernels)]
use std::collections::BTreeMap;
use std::sync::Arc;
#[cfg(fatbin_kernels)]
use std::sync::{Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` SASS cubins + `SM_90` PTX) for speech-decoder ops.
#[cfg(fatbin_kernels)]
const FATBIN: &[u8] = embedded::TALKER_OPS;
/// Threads per block for elementwise and channel-parallel kernels.
const BLOCK_THREADS: u32 = 256;
/// Threads per block for warp-cooperative GQA and `MoE` kernels (4 warps).
const WARP_BLOCK_THREADS: u32 = 128;
/// Warps per cooperative block.
const WARPS_PER_BLOCK: usize = 4;
/// Widest sampled vocabulary: 16 logits for each of the block's threads.
const MAX_SAMPLE_VOCAB: usize = 4096;
/// Most experts the routing kernel ranks per row.
const MAX_ROUTE_EXPERTS: usize = 512;
/// Most experts routed per row: each lane of a warp writes one.
const MAX_ROUTE_ACTIVE: usize = 32;

/// Entry points expected inside `talker-ops.fatbin`.
#[cfg(fatbin_kernels)]
const ENTRIES: [&str; 18] = [
    "talker_silu_f32",
    "talker_qk_norm_rope_store_kv_bf16",
    "talker_gqa_attn_f32",
    "talker_moe_route_topk_f32",
    "talker_moe_expert_gate_up_swiglu_bf16",
    "talker_moe_expert_down_combine_bf16",
    "talker_sigmoid_scale_add_f32",
    "talker_embed_lookup_add_bf16",
    "talker_interleave_pair_f32",
    "talker_record_history_u32",
    "talker_copy_last_row_f32",
    "talker_sample_code_f32",
    "talker_gather_rows_f32",
    "talker_scatter_rows_f32",
    "talker_record_history_slots_u32",
    "talker_qk_norm_rope_store_kv_slots_bf16",
    "talker_gqa_attn_slots_f32",
    "talker_sample_code_slots_f32",
];

#[cfg(fatbin_kernels)]
struct Entries(BTreeMap<&'static str, Arc<Function>>);

#[cfg(fatbin_kernels)]
fn entries(ordinal: usize) -> Result<Arc<Entries>> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Arc<Entries>>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("talker kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(cached) = cached {
        return Ok(cached);
    }
    let module = LoadedFatbin::load(ordinal, "talker-ops", MIN_SM80, FATBIN)?
        .ok_or_else(|| Error::unsupported("CUDA talker kernels require sm_80+"))?;
    let mut map = BTreeMap::new();
    for name in ENTRIES {
        map.insert(name, module.function(name)?);
    }
    let loaded = Arc::new(Entries(map));
    let stored = cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone();
    Ok(stored)
}

#[cfg(fatbin_kernels)]
fn func(ordinal: usize, name: &'static str) -> Result<Arc<Function>> {
    entries(ordinal)?
        .0
        .get(name)
        .cloned()
        .ok_or_else(|| Error::invariant(format!("missing talker kernel {name}")))
}

#[cfg(not(fatbin_kernels))]
fn func(_ordinal: usize, _name: &'static str) -> Result<Arc<Function>> {
    Err(Error::unsupported(
        "CUDA talker kernels require a Linux or Windows fatbin build",
    ))
}

fn split_u64(value: u64) -> (u32, u32) {
    let lo = u32::try_from(value & u64::from(u32::MAX)).unwrap_or(0);
    let hi = u32::try_from((value >> u32::BITS) & u64::from(u32::MAX)).unwrap_or(0);
    (lo, hi)
}

fn to_u32(v: usize) -> Result<u32> {
    u32::try_from(v).map_err(|_| Error::invalid("talker extent exceeds u32"))
}

fn grid(work: usize, per_block: usize) -> Result<u32> {
    to_u32(work.div_ceil(per_block).max(1))
}

fn check_sample_vocab(vocab: usize) -> Result<()> {
    if vocab > MAX_SAMPLE_VOCAB {
        return Err(Error::unsupported(format!(
            "codec sampling supports at most {MAX_SAMPLE_VOCAB} logits per row, got {vocab}"
        )));
    }
    Ok(())
}

fn check_route_shape(experts: usize, active: usize) -> Result<()> {
    if experts > MAX_ROUTE_EXPERTS || active > MAX_ROUTE_ACTIVE {
        return Err(Error::unsupported(format!(
            "expert routing supports at most {MAX_ROUTE_ACTIVE} of {MAX_ROUTE_EXPERTS} experts, \
             got {active} of {experts}"
        )));
    }
    Ok(())
}

/// Geometry and rotary parameters for `talker_qk_norm_rope_store_kv_bf16`.
#[derive(Clone, Copy)]
pub struct QkRopeParams {
    /// Total token rows in this launch.
    pub rows: usize,
    /// KV cache slot offset for row 0.
    pub past_pos: usize,
    /// Query attention head count.
    pub q_heads: usize,
    /// Key/value attention head count.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Maximum KV cache slots per sequence.
    pub max_seq: usize,
    /// Interleaved 3D `RoPE` section count for height axis.
    pub section_h: usize,
    /// Interleaved 3D `RoPE` section count for width axis.
    pub section_w: usize,
    /// Whether 3D `RoPE` uses interleaved axis assignment.
    pub interleaved: bool,
    /// `RMSNorm` epsilon.
    pub eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f32,
}

/// Batched causal `GQA` parameters for `talker_gqa_attn_f32`.
#[derive(Clone, Copy)]
pub struct GqaAttnParams {
    /// Sequences executing concurrently.
    pub batch: usize,
    /// Token rows per sequence (1 during decode, prompt length during prefill).
    pub rows_per_seq: usize,
    /// KV cache positions already populated prior to this call.
    pub past_pos: usize,
    /// Query head count.
    pub q_heads: usize,
    /// Key/value head count.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Maximum KV cache slots per sequence.
    pub max_seq: usize,
    /// Attention score scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Deterministic sampling parameters for `talker_sample_code_f32`.
#[derive(Clone, Copy)]
pub struct SampleParams {
    /// Concurrent sequences.
    pub batch: usize,
    /// Vocabulary width per row.
    pub vocab: usize,
    /// Number of trailing special tokens masked out (except `eos_id`).
    pub suppress_tail: usize,
    /// Valid EOS token id inside the suppressed tail.
    pub eos_id: u32,
    /// Sampling temperature (`<= 0` selects greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`0` disables top-k).
    pub top_k: u32,
    /// Nucleus top-p cutoff (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Repetition penalty factor over `history`.
    pub rep_penalty: f32,
    /// Force greedy argmax regardless of temperature.
    pub greedy: bool,
    /// Base request id mixed into `SplitMix64` RNG (`+ batch_idx`).
    pub request_id_base: u64,
    /// Current frame index mixed into `SplitMix64`.
    pub frame_idx: u64,
    /// Codebook group index (`0` for main head, `1..G-1` for residual heads).
    pub group_idx: u64,
}

/// Geometry and rotary parameters for `talker_qk_norm_rope_store_kv_slots_bf16`.
#[derive(Clone, Copy)]
pub struct SlotQkRopeParams {
    /// Active decode batch size.
    pub batch: usize,
    /// Query attention head count.
    pub q_heads: usize,
    /// Key/value attention head count.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Maximum KV cache slots per sequence.
    pub max_seq: usize,
    /// `RMSNorm` epsilon.
    pub eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f32,
}

/// Parameters for `talker_gqa_attn_slots_f32`.
#[derive(Clone, Copy)]
pub struct SlotGqaAttnParams {
    /// Active decode batch size.
    pub batch: usize,
    /// Query head count.
    pub q_heads: usize,
    /// Key/value head count.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// Maximum KV cache slots per sequence.
    pub max_seq: usize,
    /// Attention score scale (`1 / sqrt(head_dim)`).
    pub scale: f32,
}

/// Parameters for `talker_sample_code_slots_f32`.
#[derive(Clone, Copy)]
pub struct SlotSampleParams {
    /// Active decode batch size.
    pub batch: usize,
    /// Stride between consecutive slots in `history` (`0` disables repetition penalty).
    pub history_stride: usize,
    /// Vocabulary width per row.
    pub vocab: usize,
    /// Number of trailing special tokens masked out (except `eos_id`).
    pub suppress_tail: usize,
    /// Valid EOS token id inside the suppressed tail.
    pub eos_id: u32,
    /// Sampling temperature (`<= 0` selects greedy argmax).
    pub temperature: f32,
    /// Top-k cutoff (`0` disables top-k).
    pub top_k: u32,
    /// Nucleus top-p cutoff (`>= 1.0` disables top-p).
    pub top_p: f32,
    /// Repetition penalty factor over `history`.
    pub rep_penalty: f32,
    /// Force greedy argmax regardless of temperature.
    pub greedy: bool,
    /// Codebook group index (`0` for main head, `1..G-1` for residual heads).
    pub group_idx: u64,
}

/// Safe driver-only launcher facade over `talker-ops.fatbin`.
#[derive(Clone, Copy)]
pub struct TalkerLaunchers {
    ordinal: usize,
}

impl TalkerLaunchers {
    /// Bind launchers to device `ordinal`.
    #[must_use]
    pub const fn new(ordinal: usize) -> Self {
        Self { ordinal }
    }

    /// In-place `SiLU` activation over `count` F32 values.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn silu(&self, stream: usize, x: Buffer<'_, f32>, count: usize) -> Result<()> {
        let f = func(self.ordinal, "talker_silu_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(count, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![Argument::buffer(x), Argument::U32(to_u32(count)?)],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Fused per-head Q/K `RMSNorm`, 1D or interleaved 3D `RoPE`, and KV cache append.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn qk_norm_rope_store_kv(
        &self,
        stream: usize,
        q: Buffer<'_, f32>,
        k: Buffer<'_, f32>,
        v: Buffer<'_, f32>,
        q_norm: Buffer<'_, Bf16>,
        k_norm: Buffer<'_, Bf16>,
        pos_3d: Buffer<'_, u32>,
        k_cache: Buffer<'_, f32>,
        v_cache: Buffer<'_, f32>,
        p: QkRopeParams,
    ) -> Result<()> {
        let kernel = func(self.ordinal, "talker_qk_norm_rope_store_kv_bf16")?;
        LaunchSpec::grid_1d(
            kernel,
            to_u32(p.rows * (p.q_heads + p.kv_heads))?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(q),
                Argument::buffer(k),
                Argument::buffer(v),
                Argument::buffer(q_norm),
                Argument::buffer(k_norm),
                Argument::buffer(pos_3d),
                Argument::buffer(k_cache),
                Argument::buffer(v_cache),
                Argument::U32(to_u32(p.rows)?),
                Argument::U32(to_u32(p.past_pos)?),
                Argument::U32(to_u32(p.q_heads)?),
                Argument::U32(to_u32(p.kv_heads)?),
                Argument::U32(to_u32(p.head_dim)?),
                Argument::U32(to_u32(p.max_seq)?),
                Argument::U32(to_u32(p.section_h)?),
                Argument::U32(to_u32(p.section_w)?),
                Argument::U32(u32::from(p.interleaved)),
                Argument::F32(p.eps),
                Argument::F32(p.rope_theta),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Batched causal `GQA` over `[batch, max_seq, kv_heads, head_dim]` caches.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn gqa_attn(
        &self,
        stream: usize,
        q: Buffer<'_, f32>,
        k_cache: Buffer<'_, f32>,
        v_cache: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        p: GqaAttnParams,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_gqa_attn_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(p.batch * p.rows_per_seq * p.q_heads, WARPS_PER_BLOCK)?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(q),
                Argument::buffer(k_cache),
                Argument::buffer(v_cache),
                Argument::buffer(out),
                Argument::U32(to_u32(p.batch)?),
                Argument::U32(to_u32(p.rows_per_seq)?),
                Argument::U32(to_u32(p.past_pos)?),
                Argument::U32(to_u32(p.q_heads)?),
                Argument::U32(to_u32(p.kv_heads)?),
                Argument::U32(to_u32(p.head_dim)?),
                Argument::U32(to_u32(p.max_seq)?),
                Argument::F32(p.scale),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Softmax + deterministic top-k `MoE` routing.
    ///
    /// # Errors
    /// Returns an error if the kernel cannot rank that many experts, or extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn moe_route_topk(
        &self,
        stream: usize,
        logits: Buffer<'_, f32>,
        top_ids: Buffer<'_, u32>,
        top_weights: Buffer<'_, f32>,
        rows: usize,
        experts: usize,
        active: usize,
        normalize: bool,
    ) -> Result<()> {
        check_route_shape(experts, active)?;
        let f = func(self.ordinal, "talker_moe_route_topk_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(rows, WARPS_PER_BLOCK)?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(logits),
                Argument::buffer(top_ids),
                Argument::buffer(top_weights),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(experts)?),
                Argument::U32(to_u32(active)?),
                Argument::U32(u32::from(normalize)),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Fused active-expert BF16 `gate`/`up` projection + `SwiGLU`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn moe_gate_up_swiglu(
        &self,
        stream: usize,
        x: Buffer<'_, f32>,
        top_ids: Buffer<'_, u32>,
        w_gate: Buffer<'_, Bf16>,
        w_up: Buffer<'_, Bf16>,
        act_out: Buffer<'_, f32>,
        rows: usize,
        active: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_moe_expert_gate_up_swiglu_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(rows * active * intermediate, WARPS_PER_BLOCK)?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(x),
                Argument::buffer(top_ids),
                Argument::buffer(w_gate),
                Argument::buffer(w_up),
                Argument::buffer(act_out),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(active)?),
                Argument::U32(to_u32(hidden)?),
                Argument::U32(to_u32(intermediate)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Fused active-expert BF16 `down` projection + weighted combine.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn moe_down_combine(
        &self,
        stream: usize,
        act: Buffer<'_, f32>,
        top_ids: Buffer<'_, u32>,
        top_weights: Buffer<'_, f32>,
        w_down: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        rows: usize,
        active: usize,
        hidden: usize,
        intermediate: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_moe_expert_down_combine_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(rows * hidden, WARPS_PER_BLOCK)?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(act),
                Argument::buffer(top_ids),
                Argument::buffer(top_weights),
                Argument::buffer(w_down),
                Argument::buffer(out),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(active)?),
                Argument::U32(to_u32(hidden)?),
                Argument::U32(to_u32(intermediate)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// `dst[r, h] += sigmoid(gate_logit[r]) * shared_out[r, h]`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn sigmoid_scale_add(
        &self,
        stream: usize,
        dst: Buffer<'_, f32>,
        shared_out: Buffer<'_, f32>,
        gate_logit: Buffer<'_, f32>,
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_sigmoid_scale_add_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(rows * hidden, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(dst),
                Argument::buffer(shared_out),
                Argument::buffer(gate_logit),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(hidden)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// BF16 embedding table lookup with optional accumulation into `out`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn embed_lookup_add(
        &self,
        stream: usize,
        ids: Buffer<'_, u32>,
        table: Buffer<'_, Bf16>,
        out: Buffer<'_, f32>,
        rows: usize,
        hidden: usize,
        add_mode: bool,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_embed_lookup_add_bf16")?;
        LaunchSpec::grid_1d(
            f,
            grid(rows * hidden, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(ids),
                Argument::buffer(table),
                Argument::buffer(out),
                Argument::U32(to_u32(rows)?),
                Argument::U32(to_u32(hidden)?),
                Argument::U32(u32::from(add_mode)),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Interleave `a[batch, hidden]` and `b[batch, hidden]` into `out[batch, 2, hidden]`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn interleave_pair(
        &self,
        stream: usize,
        a: Buffer<'_, f32>,
        b: Buffer<'_, f32>,
        out: Buffer<'_, f32>,
        batch: usize,
        hidden: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_interleave_pair_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch * 2 * hidden, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(a),
                Argument::buffer(b),
                Argument::buffer(out),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(hidden)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Record emitted codebook-0 ids into `history[batch, stride]` at column `pos`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn record_history(
        &self,
        stream: usize,
        code0: Buffer<'_, u32>,
        history: Buffer<'_, u32>,
        batch: usize,
        stride: usize,
        pos: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_record_history_u32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(code0),
                Argument::buffer(history),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(stride)?),
                Argument::U32(to_u32(pos)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Gather the final row of each sequence from `[batch, rows_per_seq, hidden]`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn copy_last_row(
        &self,
        stream: usize,
        src: Buffer<'_, f32>,
        dst: Buffer<'_, f32>,
        rows_per_seq: usize,
        batch: usize,
        hidden: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_copy_last_row_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch * hidden, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(src),
                Argument::buffer(dst),
                Argument::U32(to_u32(rows_per_seq)?),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(hidden)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Device-side deterministic sampling seeded by `(request_id_base + b, frame_idx, group_idx)`.
    ///
    /// # Errors
    /// Returns an error if the vocabulary is wider than the kernel ranks, or extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn sample_code(
        &self,
        stream: usize,
        logits: Buffer<'_, f32>,
        out_ids: Buffer<'_, u32>,
        history: Buffer<'_, u32>,
        history_stride: usize,
        history_len: usize,
        p: SampleParams,
    ) -> Result<()> {
        check_sample_vocab(p.vocab)?;
        let f = func(self.ordinal, "talker_sample_code_f32")?;
        let (req_lo, req_hi) = split_u64(p.request_id_base);
        let (frame_lo, frame_hi) = split_u64(p.frame_idx);
        let group_u32 =
            u32::try_from(p.group_idx).map_err(|_| Error::invalid("group_idx exceeds u32"))?;
        LaunchSpec::grid_1d(
            f,
            to_u32(p.batch.max(1))?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(logits),
                Argument::buffer(out_ids),
                Argument::buffer(history),
                Argument::U32(to_u32(history_stride)?),
                Argument::U32(to_u32(history_len)?),
                Argument::U32(to_u32(p.batch)?),
                Argument::U32(to_u32(p.vocab)?),
                Argument::U32(to_u32(p.suppress_tail)?),
                Argument::U32(p.eos_id),
                Argument::F32(p.temperature),
                Argument::U32(p.top_k),
                Argument::F32(p.top_p),
                Argument::F32(p.rep_penalty),
                Argument::U32(u32::from(p.greedy)),
                Argument::U32(req_lo),
                Argument::U32(req_hi),
                Argument::U32(frame_lo),
                Argument::U32(frame_hi),
                Argument::U32(group_u32),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Gather `slot_ids[b]` rows from persistent slot buffer `src` into compact `dst`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn gather_rows(
        &self,
        stream: usize,
        src: Buffer<'_, f32>,
        slot_ids: Buffer<'_, u32>,
        dst: Buffer<'_, f32>,
        batch: usize,
        width: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_gather_rows_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch * width, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(src),
                Argument::buffer(slot_ids),
                Argument::buffer(dst),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(width)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Scatter compact rows `src[b]` into persistent slot buffer `dst[slot_ids[b]]`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    pub fn scatter_rows(
        &self,
        stream: usize,
        src: Buffer<'_, f32>,
        slot_ids: Buffer<'_, u32>,
        dst: Buffer<'_, f32>,
        batch: usize,
        width: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_scatter_rows_f32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch * width, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(src),
                Argument::buffer(slot_ids),
                Argument::buffer(dst),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(width)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Record `code0[b]` at `history[slot_ids[b], slot_history_lens[b]]`.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn record_history_slots(
        &self,
        stream: usize,
        code0: Buffer<'_, u32>,
        slot_ids: Buffer<'_, u32>,
        slot_history_lens: Buffer<'_, u32>,
        history: Buffer<'_, u32>,
        batch: usize,
        stride: usize,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_record_history_slots_u32")?;
        LaunchSpec::grid_1d(
            f,
            grid(batch, BLOCK_THREADS as usize)?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(code0),
                Argument::buffer(slot_ids),
                Argument::buffer(slot_history_lens),
                Argument::buffer(history),
                Argument::U32(to_u32(batch)?),
                Argument::U32(to_u32(stride)?),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Single-launch decode Q/K `RMSNorm` + `RoPE` + KV store across arbitrary active slots.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn qk_norm_rope_store_kv_slots(
        &self,
        stream: usize,
        query: Buffer<'_, f32>,
        key: Buffer<'_, f32>,
        value: Buffer<'_, f32>,
        q_norm: Buffer<'_, Bf16>,
        k_norm: Buffer<'_, Bf16>,
        slot_ids: Buffer<'_, u32>,
        slot_past_pos: Buffer<'_, u32>,
        k_cache: Buffer<'_, f32>,
        v_cache: Buffer<'_, f32>,
        params: SlotQkRopeParams,
    ) -> Result<()> {
        let kernel = func(self.ordinal, "talker_qk_norm_rope_store_kv_slots_bf16")?;
        let groups = params
            .batch
            .checked_mul(params.q_heads + params.kv_heads)
            .ok_or_else(|| Error::invalid("slot qk_norm grid overflow"))?;
        LaunchSpec::grid_1d(
            kernel,
            to_u32(groups.max(1))?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(query),
                Argument::buffer(key),
                Argument::buffer(value),
                Argument::buffer(q_norm),
                Argument::buffer(k_norm),
                Argument::buffer(slot_ids),
                Argument::buffer(slot_past_pos),
                Argument::buffer(k_cache),
                Argument::buffer(v_cache),
                Argument::U32(to_u32(params.batch)?),
                Argument::U32(to_u32(params.q_heads)?),
                Argument::U32(to_u32(params.kv_heads)?),
                Argument::U32(to_u32(params.head_dim)?),
                Argument::U32(to_u32(params.max_seq)?),
                Argument::F32(params.eps),
                Argument::F32(params.rope_theta),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Slot-indexed decode causal `GQA` across arbitrary active slots.
    ///
    /// # Errors
    /// Returns an error if extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn gqa_attn_slots(
        &self,
        stream: usize,
        q: Buffer<'_, f32>,
        k_cache: Buffer<'_, f32>,
        v_cache: Buffer<'_, f32>,
        slot_ids: Buffer<'_, u32>,
        slot_past_pos: Buffer<'_, u32>,
        out: Buffer<'_, f32>,
        p: SlotGqaAttnParams,
    ) -> Result<()> {
        let f = func(self.ordinal, "talker_gqa_attn_slots_f32")?;
        let cells = p
            .batch
            .checked_mul(p.q_heads)
            .ok_or_else(|| Error::invalid("slot gqa grid overflow"))?;
        LaunchSpec::grid_1d(
            f,
            grid(cells, WARPS_PER_BLOCK)?,
            WARP_BLOCK_THREADS,
            vec![
                Argument::buffer(q),
                Argument::buffer(k_cache),
                Argument::buffer(v_cache),
                Argument::buffer(slot_ids),
                Argument::buffer(slot_past_pos),
                Argument::buffer(out),
                Argument::U32(to_u32(p.batch)?),
                Argument::U32(to_u32(p.q_heads)?),
                Argument::U32(to_u32(p.kv_heads)?),
                Argument::U32(to_u32(p.head_dim)?),
                Argument::U32(to_u32(p.max_seq)?),
                Argument::F32(p.scale),
            ],
        )
        .enqueue_on_stream_id(stream)
    }

    /// Slot-indexed deterministic device sampling reading metadata from device buffers.
    ///
    /// # Errors
    /// Returns an error if the vocabulary is wider than the kernel ranks, or extent conversion or kernel launch fails.
    #[expect(clippy::too_many_arguments, reason = "Explicit CUDA kernel operands")]
    pub fn sample_code_slots(
        &self,
        stream: usize,
        logits: Buffer<'_, f32>,
        out_ids: Buffer<'_, u32>,
        history: Buffer<'_, u32>,
        slot_ids: Buffer<'_, u32>,
        slot_history_lens: Buffer<'_, u32>,
        req_lo: Buffer<'_, u32>,
        req_hi: Buffer<'_, u32>,
        frame_lo: Buffer<'_, u32>,
        frame_hi: Buffer<'_, u32>,
        p: SlotSampleParams,
    ) -> Result<()> {
        check_sample_vocab(p.vocab)?;
        let f = func(self.ordinal, "talker_sample_code_slots_f32")?;
        let group_u32 =
            u32::try_from(p.group_idx).map_err(|_| Error::invalid("group_idx exceeds u32"))?;
        LaunchSpec::grid_1d(
            f,
            to_u32(p.batch.max(1))?,
            BLOCK_THREADS,
            vec![
                Argument::buffer(logits),
                Argument::buffer(out_ids),
                Argument::buffer(history),
                Argument::buffer(slot_ids),
                Argument::buffer(slot_history_lens),
                Argument::buffer(req_lo),
                Argument::buffer(req_hi),
                Argument::buffer(frame_lo),
                Argument::buffer(frame_hi),
                Argument::U32(to_u32(p.history_stride)?),
                Argument::U32(to_u32(p.batch)?),
                Argument::U32(to_u32(p.vocab)?),
                Argument::U32(to_u32(p.suppress_tail)?),
                Argument::U32(p.eos_id),
                Argument::F32(p.temperature),
                Argument::U32(p.top_k),
                Argument::F32(p.top_p),
                Argument::F32(p.rep_penalty),
                Argument::U32(u32::from(p.greedy)),
                Argument::U32(group_u32),
            ],
        )
        .enqueue_on_stream_id(stream)
    }
}
