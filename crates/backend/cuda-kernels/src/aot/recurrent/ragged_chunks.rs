//! The prompt segments of a ragged batch through the chunked recurrence of prompt graphs
//! (`recurrent-ops/chunk_ragged.cuh`).
use super::{
    CHUNK_PREPARE_THREADS, FatbinRecurrent, MAX_CHUNK, MMA_CHUNK_DIM, MMA_SCAN_THREADS,
    MMA_SCAN_V_TILE, RaggedDeltaAux, WARP_THREADS, Width, chunk_aligned, idx, recurrent_function,
    u32_of,
};
use crate::aot::core_module::record_3d;
use crate::aot::runtime::Argument;
use crate::contract::buffer::{Bf16, Buffer};
use crate::contract::kernels::RaggedChunkScratch;
use crate::contract::plan::{RaggedChunks, RaggedDeltaPlan, RecurrentShape};
use crate::contract::recording::Recording;
use infer_core::Result;

/// Buffers that describe a ragged batch.
const BATCH_BUFFERS: usize = 3;

/// The entries for one activation type.
pub(super) struct Symbols {
    /// Walks the rows of the segments that take no chunks.
    pub(super) serial: &'static str,
    gates: &'static str,
    normalize: &'static str,
    prepare: &'static str,
    transpose: &'static str,
}

pub(super) const F32_SYMBOLS: Symbols = Symbols {
    serial: "rec_delta_ragged",
    gates: "rec_gates",
    normalize: "rec_ragged_normalize",
    prepare: "rec_ragged_prepare",
    transpose: "rec_ragged_transpose",
};

pub(super) const BF16_SYMBOLS: Symbols = Symbols {
    serial: "rec_delta_ragged_bf16",
    gates: "rec_gates_bf16",
    normalize: "rec_ragged_normalize_bf16",
    prepare: "rec_ragged_prepare_bf16",
    transpose: "rec_ragged_transpose_bf16",
};

/// Operands of the recurrence per activation row: output, `[query, key, value]`, gate and decay.
type Rows<'a, T> = (Buffer<'a, T>, Buffer<'a, T>, Buffer<'a, T>, Buffer<'a, T>);

/// Cuts consecutive parts off one scratch buffer.
struct Parts<'a, T> {
    buffer: Buffer<'a, T>,
    next: usize,
}

impl<'a, T: Width> Parts<'a, T> {
    fn take(&mut self, elements: usize) -> Result<Buffer<'a, T>> {
        let first = self.next;
        self.next += elements;
        self.buffer.slice(first..self.next)
    }
}

/// The parts of the scratch, each head `lanes` rows long.
struct Scratch<'a> {
    queries: Buffer<'a, Bf16>,
    keys: Buffer<'a, Bf16>,
    u: Buffer<'a, Bf16>,
    w: Buffer<'a, Bf16>,
    p: Buffer<'a, Bf16>,
    output: Buffer<'a, f32>,
    cumulative: Buffer<'a, f32>,
    /// Per activation row, not per lane.
    betas: Buffer<'a, f32>,
    decays: Buffer<'a, f32>,
}

impl<'a> Scratch<'a> {
    fn cut(
        scratch: RaggedChunkScratch<'a>,
        plan: &RaggedDeltaPlan,
        lanes: usize,
        [halves, floats]: [usize; 2],
    ) -> Result<Self> {
        let mut half = Parts {
            buffer: scratch.halves.require("ragged chunk halves", halves)?,
            next: 0,
        };
        let mut float = Parts {
            buffer: scratch.floats.require("ragged chunk floats", floats)?,
            next: 0,
        };
        let keys = plan.key_heads * lanes * plan.dim;
        let values = plan.value_heads * lanes * plan.dim;
        let gates = plan.value_heads * plan.rows;
        Ok(Self {
            queries: half.take(keys)?,
            keys: half.take(keys)?,
            u: half.take(values)?,
            w: half.take(values)?,
            p: half.take(plan.value_heads * lanes * MAX_CHUNK)?,
            output: float.take(values)?,
            cumulative: float.take(plan.value_heads * lanes)?,
            betas: float.take(gates)?,
            decays: float.take(gates)?,
        })
    }
}

/// The stages over one batch, in the order they run.
struct Stages<'r, 'g, 'p> {
    recording: &'r Recording<'g>,
    ordinal: usize,
    plan: &'p RaggedDeltaPlan,
    chunks: RaggedChunks,
    /// Header, row metadata and segments.
    batch: [Argument; BATCH_BUFFERS],
    scratch: Scratch<'p>,
}

impl Stages<'_, '_, '_> {
    /// Each kernel takes its buffers, the batch, then its extents.
    fn launch(
        &self,
        symbol: &'static str,
        ((heads, blocks, depth), threads): ((usize, usize, usize), u32),
        mut arguments: Vec<Argument>,
        extents: &[usize],
    ) -> Result<()> {
        arguments.extend(self.batch);
        for &extent in extents {
            arguments.push(Argument::I32(idx(extent)?));
        }
        record_3d(
            self.recording,
            &recurrent_function(self.ordinal, symbol)?,
            (u32_of(heads)?, u32_of(blocks)?, u32_of(depth)?),
            threads,
            false,
            arguments,
        )
    }

    /// Unit queries and keys of the padded chunks.
    fn normalize(&self, symbol: &'static str, qkv: Argument) -> Result<()> {
        let RaggedChunks { segments, lanes } = self.chunks;
        let (kh, vh) = (self.plan.key_heads, self.plan.value_heads);
        self.launch(
            symbol,
            ((kh, lanes, 1), WARP_THREADS),
            vec![
                Argument::buffer(self.scratch.queries),
                Argument::buffer(self.scratch.keys),
                qkv,
            ],
            &[kh, vh, self.plan.dim, lanes, segments],
        )
    }

    /// Each chunk's update in factored form.
    fn prepare(&self, symbol: &'static str, qkv: Argument) -> Result<()> {
        let RaggedChunks { segments, lanes } = self.chunks;
        let (plan, scratch) = (self.plan, &self.scratch);
        let (kh, vh) = (plan.key_heads, plan.value_heads);
        self.launch(
            symbol,
            ((vh, lanes / MAX_CHUNK, 1), CHUNK_PREPARE_THREADS),
            vec![
                Argument::buffer(scratch.u),
                Argument::buffer(scratch.w),
                Argument::buffer(scratch.p),
                Argument::buffer(scratch.cumulative),
                qkv,
                Argument::buffer(scratch.queries),
                Argument::buffer(scratch.keys),
                Argument::buffer(scratch.betas),
                Argument::buffer(scratch.decays),
            ],
            &[kh, vh, plan.key_run, plan.dim, lanes, segments],
        )
    }

    /// Carries each segment's state through its chunks.
    fn scan(&self, state: Argument, state_is_bf16: bool) -> Result<()> {
        let RaggedChunks { segments, lanes } = self.chunks;
        let (plan, scratch) = (self.plan, &self.scratch);
        let (kh, vh) = (plan.key_heads, plan.value_heads);
        let is_bf16 = usize::from(state_is_bf16);
        self.launch(
            "rec_ragged_scan",
            (
                (vh, MMA_CHUNK_DIM / MMA_SCAN_V_TILE, segments),
                MMA_SCAN_THREADS,
            ),
            vec![
                state,
                Argument::buffer(scratch.output),
                Argument::buffer(scratch.u),
                Argument::buffer(scratch.w),
                Argument::buffer(scratch.queries),
                Argument::buffer(scratch.keys),
                Argument::buffer(scratch.p),
                Argument::buffer(scratch.cumulative),
            ],
            &[kh, vh, plan.key_run, plan.dim, lanes, segments, is_bf16],
        )
    }

    /// Puts the padded rows back where the batch has them.
    fn transpose(&self, symbol: &'static str, out: Argument) -> Result<()> {
        let RaggedChunks { segments, lanes } = self.chunks;
        let vh = self.plan.value_heads;
        self.launch(
            symbol,
            ((vh, lanes, 1), WARP_THREADS),
            vec![out, Argument::buffer(self.scratch.output)],
            &[vh, self.plan.dim, lanes, segments],
        )
    }
}

impl FatbinRecurrent {
    /// Record the segments that run as chunks; returns how many of them the batch may hold, which
    /// the kernel that walks rows then skips.
    pub(super) fn record_ragged_chunks<T: Width>(
        &self,
        recording: &Recording<'_>,
        plan: &RaggedDeltaPlan,
        (out, qkv, beta, alpha): Rows<'_, T>,
        (state, state_is_bf16): (Argument, bool),
        aux: &RaggedDeltaAux<'_>,
        symbols: &Symbols,
    ) -> Result<usize> {
        let (Some(chunks), Some(elements), Some(buffers)) =
            (plan.chunks(), plan.chunk_scratch(), aux.chunks)
        else {
            return Ok(0);
        };
        let scratch = Scratch::cut(buffers, plan, chunks.lanes, elements)?;
        chunk_aligned([
            scratch.queries.address(),
            scratch.keys.address(),
            qkv.address(),
            scratch.w.address(),
            scratch.p.address(),
            scratch.u.address(),
            scratch.output.address(),
        ])?;
        recording.retain(buffers.halves);
        recording.retain(buffers.floats);
        let shape = RecurrentShape {
            key_heads: plan.key_heads,
            value_heads: plan.value_heads,
            key_run: plan.key_run,
            dim: plan.dim,
            lanes: plan.rows,
        };
        let gates = (
            scratch.betas,
            scratch.decays,
            beta,
            alpha,
            aux.decay,
            aux.bias,
        );
        self.record_gates_generic(recording, shape, gates, symbols.gates)?;
        let stages = Stages {
            recording,
            ordinal: self.ordinal,
            plan,
            chunks,
            batch: [
                Argument::buffer(aux.header),
                Argument::buffer(aux.row_meta),
                Argument::buffer(aux.batch_info),
            ],
            scratch,
        };
        stages.normalize(symbols.normalize, Argument::buffer(qkv))?;
        stages.prepare(symbols.prepare, Argument::buffer(qkv))?;
        stages.scan(state, state_is_bf16)?;
        stages.transpose(symbols.transpose, Argument::buffer(out))?;
        Ok(chunks.segments)
    }
}
