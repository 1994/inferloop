//! One BF16 cache on the device, attended over several spans and checked against F64.
use super::super::mma_f32::reference::values;
use super::super::{Choice, Shape, mma};
use crate::buffers::{buffer, kv_cache};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Graph, bf16};
use crate::launch::attention_mma::{Arithmetic, Support, UsedHeader};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::DecodeBf16Buffers;
use std::collections::BTreeSet;

pub(super) use super::super::mma_f32::reference::{MAX_ERROR, MAX_RELATIVE_L2};
/// Spans every kernel is checked over.
pub(super) const SPANS: usize = 7;
const QUERY_PHASE: usize = 3;
const KEY_PHASE: usize = 17;
const VALUE_PHASE: usize = 29;
/// Spreads the scores over several nats, so a key read from the wrong place changes the output.
const QUERY_SCALE: f32 = 4.0;
/// Packed query rows of one tile.
const TILE_ROWS: usize = 128;
/// Pages the table rotates by, so no logical page is its own physical page.
const PAGE_SHIFT: usize = 3;
/// Both kernels may each be off by the reference tolerance, in opposite directions.
const PAIR_TOLERANCE: f64 = 2.0;

/// The query rows one launch attends: `rows` in use, the first at `start + offset`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub start: usize,
    pub rows: usize,
    pub offset: i32,
}

impl Span {
    /// Every row in use after `history` cached tokens.
    pub(super) const fn full(shape: Shape, history: usize) -> Self {
        Self {
            start: history,
            rows: shape.lanes,
            offset: 0,
        }
    }

    /// The timed histories, a partial chunk, a shifted one, one row, and one before the first token.
    pub(super) fn all(shape: Shape) -> [Self; SPANS] {
        let [empty, middle, long] =
            mma::histories(shape, capacity(shape)).map(|history| Self::full(shape, history));
        let partial = |start, rows, offset| Self {
            start,
            rows,
            offset,
        };
        [
            empty,
            middle,
            long,
            partial(shape.lanes / 2, shape.lanes / 2 - 1, 0),
            partial(shape.lanes, shape.lanes - 1, -1),
            partial(shape.lanes, 1, 0),
            partial(0, 1, -1),
        ]
    }

    /// Logical position of `row`, or `None` where the row holds no token.
    pub(super) fn position(self, row: usize) -> Option<usize> {
        if row >= self.rows {
            return None;
        }
        self.start
            .checked_add(row)?
            .checked_add_signed(isize::try_from(self.offset).ok()?)
    }

    /// Rows at the chunk's edges and at those of the first tile, whose rows `group` heads share.
    fn sampled(self, group: usize) -> BTreeSet<usize> {
        let tile = (TILE_ROWS / group).max(1);
        let edges = [0, tile - 1, tile, tile + 1, self.rows / 2, self.rows - 1];
        edges.into_iter().filter(|row| *row < self.rows).collect()
    }
}

pub(super) fn capacity(shape: Shape) -> usize {
    mma::capacity(shape)
}

pub(super) struct Fixture<'a> {
    device: &'a CudaDevice,
    shape: Shape,
    host: Host,
    query: Allocation<bf16>,
    keys: Allocation<bf16>,
    values: Allocation<bf16>,
    table: Allocation<i32>,
    support: Support,
}

/// The operands as the kernels read them, for the F64 reference.
pub(super) struct Host {
    pub shape: Shape,
    pub capacity: usize,
    pub query: Vec<bf16>,
    pub keys: Vec<bf16>,
    pub values: Vec<bf16>,
    pub table: Vec<i32>,
}

pub(super) struct Captured {
    graph: Graph,
    output: Allocation<bf16>,
    /// Read by the graph's launches, which hold no owner of their own for it.
    _metadata: Allocation<i32>,
}

impl Captured {
    pub(super) const fn graph(&self) -> &Graph {
        &self.graph
    }
}

impl Host {
    pub(super) fn new(shape: Shape, capacity: usize) -> Result<Self> {
        let round = |count, phase, scale: f32| -> Result<Vec<bf16>> {
            Ok(values(count, phase)?
                .into_iter()
                .map(|value| bf16::from_f32(value * scale))
                .collect())
        };
        let cached = shape.kv_heads * capacity * shape.dim;
        let pages = capacity / KV_BLOCK_TOKENS;
        Ok(Self {
            shape,
            capacity,
            query: round(
                shape.lanes * shape.heads * shape.dim,
                QUERY_PHASE,
                QUERY_SCALE,
            )?,
            keys: round(cached, KEY_PHASE, 1.0)?,
            values: round(cached, VALUE_PHASE, 1.0)?,
            table: (0..pages)
                .map(|page| i32::try_from((page + PAGE_SHIFT) % pages).map_err(device_error))
                .collect::<Result<_>>()?,
        })
    }

    /// Causal attention of query `row` and `head` over `span`, in F64.
    pub(super) fn attend(&self, span: Span, row: usize, head: usize) -> Result<Vec<f64>> {
        let dim = self.shape.dim;
        let mut output = vec![0.0; dim];
        let Some(position) = span.position(row) else {
            return Ok(output);
        };
        let first = match self.shape.window {
            0 => 0,
            window => (position + 1).saturating_sub(window),
        };
        let kv_head = head / (self.shape.heads / self.shape.kv_heads);
        let from = (row * self.shape.heads + head) * dim;
        let query = &self.query[from..from + dim];
        let scale = f64::from(u32::try_from(dim).map_err(device_error)?).sqrt();
        let entries = (first..=position)
            .map(|position| {
                let page = usize::try_from(self.table[position / KV_BLOCK_TOKENS])
                    .map_err(device_error)?;
                let physical = page * KV_BLOCK_TOKENS + position % KV_BLOCK_TOKENS;
                Ok((kv_head * self.capacity + physical) * dim)
            })
            .collect::<Result<Vec<_>>>()?;
        let scores = entries
            .iter()
            .map(|&entry| {
                query
                    .iter()
                    .zip(&self.keys[entry..entry + dim])
                    .map(|(q, k)| f64::from(q.to_f32()) * f64::from(k.to_f32()))
                    .sum::<f64>()
                    / scale
            })
            .collect::<Vec<_>>();
        let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for (&entry, &score) in entries.iter().zip(&scores) {
            let weight = (score - maximum).exp();
            total += weight;
            for (out, value) in output.iter_mut().zip(&self.values[entry..entry + dim]) {
                *out = weight.mul_add(f64::from(value.to_f32()), *out);
            }
        }
        for out in &mut output {
            *out /= total;
        }
        Ok(output)
    }
}

impl<'a> Fixture<'a> {
    pub(super) fn new(device: &'a CudaDevice, shape: Shape) -> Result<Self> {
        let capacity = capacity(shape);
        let host = Host::new(shape, capacity)?;
        let runtime = device.runtime();
        Ok(Self {
            query: runtime.upload(host.query.clone())?,
            keys: runtime.upload(host.keys.clone())?,
            values: runtime.upload(host.values.clone())?,
            table: runtime.upload(host.table.clone())?,
            support: Support::load(
                device,
                capacity,
                shape.lanes,
                shape.heads * shape.dim,
                shape.kv_heads * shape.dim,
                Arithmetic::Bf16,
            )?,
            device,
            shape,
            host,
        })
    }

    pub(super) fn capture(&self, choice: Choice, span: Span) -> Result<Captured> {
        let Choice::Mma { variant } = choice else {
            return Err(Error::invariant("BF16 KV fixture runs tensor-core kernels"));
        };
        let shape = self.shape;
        let to_i32 = |value: usize| i32::try_from(value).map_err(device_error);
        let metadata = self.device.runtime().upload(vec![
            to_i32(span.start)?,
            to_i32(span.rows)?,
            span.offset,
        ])?;
        let output = self
            .device
            .runtime()
            .zeros(shape.lanes * shape.heads * shape.dim)?;
        let graph = self.device.tile().capture(|scope| {
            self.support.record_bf16(
                scope,
                DecodeBf16Buffers {
                    output: buffer(&output)?,
                    query: buffer(&self.query)?,
                    cache: kv_cache(
                        (&self.keys, &self.values),
                        shape.kv_heads,
                        shape.dim,
                        [1.0, 1.0],
                    )?,
                    metadata: buffer(&metadata)?,
                    table: buffer(&self.table)?,
                },
                (
                    shape.heads,
                    shape.kv_heads,
                    shape.dim,
                    shape.lanes,
                    self.host.capacity,
                ),
                to_i32(shape.window)?,
                variant,
                UsedHeader::Emit,
            )
        })?;
        Ok(Captured {
            graph,
            output,
            _metadata: metadata,
        })
    }

    fn run(&self, choice: Choice, span: Span) -> Result<Vec<bf16>> {
        let captured = self.capture(choice, span)?;
        self.device.tile().sync(captured.graph.launch())?;
        self.device.runtime().read(&captured.output)
    }

    /// Largest deviation of `choice` from the reference at the tile and chunk edges of every span.
    /// # Errors
    /// Rejects a deviation past the tolerance, a value that is not finite, and a row without a
    /// token that is not zero.
    pub(super) fn verify(&self, choice: Choice) -> Result<f64> {
        let shape = self.shape;
        let group = shape.heads / shape.kv_heads;
        let heads = BTreeSet::from([0, group - 1, group % shape.heads, shape.heads - 1]);
        let mut largest = 0.0_f64;
        for span in Span::all(shape) {
            let output = self.run(choice, span)?;
            let row_width = shape.heads * shape.dim;
            for (row, produced) in output.chunks_exact(row_width).enumerate() {
                let idle = span.position(row).is_none();
                if produced
                    .iter()
                    .any(|value| !value.is_finite() || (idle && value.to_f32() != 0.0))
                {
                    return Err(Error::invalid(format!("{span:?} row {row} is corrupt")));
                }
            }
            for row in span.sampled(group) {
                for &head in &heads {
                    let from = (row * shape.heads + head) * shape.dim;
                    let expected = self.host.attend(span, row, head)?;
                    let produced = output[from..from + shape.dim]
                        .iter()
                        .map(|value| f64::from(value.to_f32()));
                    largest = largest.max(within(produced, &expected, 1.0).map_err(|error| {
                        Error::invalid(format!("{span:?} row {row} head {head}: {error}"))
                    })?);
                }
            }
        }
        Ok(largest)
    }

    /// Largest deviation between two kernels over every row and head of every span, which the
    /// sampled reference rows do not cover.
    /// # Errors
    /// Rejects a deviation past twice the reference tolerance.
    pub(super) fn agree(&self, first: Choice, second: Choice) -> Result<f64> {
        let mut largest = 0.0_f64;
        for span in Span::all(self.shape) {
            let expected = self.run(first, span)?;
            let produced = self.run(second, span)?;
            let heads = expected
                .chunks_exact(self.shape.dim)
                .zip(produced.chunks_exact(self.shape.dim));
            for (index, (expected, produced)) in heads.enumerate() {
                let expected: Vec<f64> = expected.iter().map(|v| f64::from(v.to_f32())).collect();
                let produced = produced.iter().map(|v| f64::from(v.to_f32()));
                let deviation = within(produced, &expected, PAIR_TOLERANCE).map_err(|error| {
                    Error::invalid(format!("{span:?} query {index} of two kernels: {error}"))
                })?;
                largest = largest.max(deviation / PAIR_TOLERANCE);
            }
        }
        Ok(largest)
    }
}

/// Largest elementwise deviation of `produced` from `expected`, relative above one.
/// # Errors
/// Rejects a deviation past `slack` times the elementwise or the whole-vector tolerance.
pub(super) fn within(
    produced: impl Iterator<Item = f64>,
    expected: &[f64],
    slack: f64,
) -> Result<f64> {
    let (mut largest, mut error2, mut norm2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (got, &want) in produced.zip(expected) {
        let delta = got - want;
        largest = largest.max(delta.abs() / want.abs().max(1.0));
        error2 = delta.mul_add(delta, error2);
        norm2 = want.mul_add(want, norm2);
    }
    let relative = error2.sqrt() / norm2.sqrt().max(f64::EPSILON);
    let passes = error2 == 0.0 || largest < slack * MAX_ERROR && relative < slack * MAX_RELATIVE_L2;
    if passes {
        Ok(largest)
    } else {
        Err(Error::invalid(format!(
            "deviates by {largest:.2e}, relative L2 {relative:.2e}"
        )))
    }
}
