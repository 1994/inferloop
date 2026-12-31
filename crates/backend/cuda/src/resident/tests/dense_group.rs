//! The shared-input projection kernel against an F64 reference of the same BF16 values and codes.
use crate::buffers::buffer;
use crate::device::{CudaDevice, device_error as error};
use crate::kernel_source::runtime::{Allocation, DType, bf16, f16};
use crate::loading::TiledTerms;
use crate::mlp::GroupedIntTermsMemory;

use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    CodePacking, DenseSegment, GroupedIntLayout, GroupedIntWeight, InputNorm,
    ResidualProjectionBuffers, RowsKernel, RowsPlan, SegmentInput, SegmentWeight, TermForm,
    WeightRef,
};
use infer_ir::{CodeOffset, GroupedIntFormat};

/// Storage of one test segment and its rows.
#[derive(Clone, Copy)]
enum Kind {
    Bf16(usize),
    /// Codes with F32 terms.
    Coded(GroupedIntFormat, usize),
    /// Codes with scaled terms.
    Scaled(GroupedIntFormat, usize),
}

/// Input columns and segments of every case: the six Inkling 2 attention projections of one
/// input in BF16 (8600 rows, past one wave of one-warp CTAs), the same mixed as its `Q8_0`
/// file stores them (the 24-row sink stays BF16), single launches that take one and two warps
/// per row, a lone coded tile over fewer spans than warps, ragged tiny segments over a short row,
/// a long row, and every packing, offset and term form in one launch.
const CASES: [(usize, &[Kind]); 11] = [
    (
        2304,
        &[
            Kind::Bf16(3072),
            Kind::Bf16(384),
            Kind::Bf16(24),
            Kind::Bf16(3072),
            Kind::Bf16(1024),
            Kind::Bf16(1024),
        ],
    ),
    (
        2304,
        &[
            Kind::Coded(GroupedIntFormat::Q8_0, 3072),
            Kind::Coded(GroupedIntFormat::Q8_0, 384),
            Kind::Bf16(24),
            Kind::Coded(GroupedIntFormat::Q8_0, 3072),
            Kind::Coded(GroupedIntFormat::Q8_0, 1024),
            Kind::Coded(GroupedIntFormat::Q8_0, 1024),
        ],
    ),
    (2304, &[Kind::Bf16(3072)]),
    (2304, &[Kind::Bf16(1024)]),
    (512, &[Kind::Coded(GroupedIntFormat::Q8_0, 16)]),
    (64, &[Kind::Bf16(5), Kind::Bf16(1), Kind::Bf16(37)]),
    (
        4608,
        &[Kind::Bf16(64), Kind::Coded(GroupedIntFormat::Q8_0, 32)],
    ),
    (2304, &EVERY_KIND),
    (256, &EVERY_KIND),
    (2304, &EVERY_SCALED),
    (256, &EVERY_SCALED),
];
/// One segment of every packing and offset the kernels are compiled for, and a BF16 one between.
const EVERY_KIND: [Kind; 8] = [
    Kind::Coded(GroupedIntFormat::Q4_0, 48),
    Kind::Coded(GroupedIntFormat::Q4K, 1024),
    Kind::Coded(GroupedIntFormat::Q5_0, 16),
    Kind::Bf16(24),
    Kind::Coded(GroupedIntFormat::Q5K, 384),
    Kind::Coded(GroupedIntFormat::Q6K, 2048),
    Kind::Coded(GroupedIntFormat::Q8_0, 80),
    Kind::Coded(GroupedIntFormat::Q4_1, 32),
];
/// Whether the backend's kernels read the storage of `kind`.
fn takes(device: &CudaDevice, kind: &Kind) -> bool {
    match *kind {
        Kind::Scaled(format, _) => {
            device.kernels().projection.term_form(format) == TermForm::Scaled
        }
        Kind::Bf16(_) | Kind::Coded(..) => true,
    }
}

/// One segment of every scaled kind, between BF16 and F32-term ones.
const EVERY_SCALED: [Kind; 5] = [
    Kind::Scaled(GroupedIntFormat::Q4K, 1024),
    Kind::Bf16(24),
    Kind::Scaled(GroupedIntFormat::Q5K, 384),
    Kind::Coded(GroupedIntFormat::Q8_0, 80),
    Kind::Scaled(GroupedIntFormat::Q6K, 2048),
];
/// Rows of the multi-row cases: full and partial tiles of each tensor-core launch.
const TILE_BATCHES: [usize; 7] = [5, 8, 16, 33, 64, 100, 256];
/// BF16 activations and tensor-core accumulation against F64 over the same rounded weights.
const TILE_TOLERANCE: f64 = 1e-4;
/// F32 accumulation against F64: relative to the largest output, floored at one.
const TOLERANCE: f64 = 1e-5;
/// Rows of one coded tile, values of one span and of one factor group.
const TILE_ROWS: usize = 16;
const SPAN: usize = 256;
/// Values a nibble byte column pairs, and the low half of them.
const NIBBLE_GROUP: usize = 64;
const NIBBLE_HALF: usize = 32;
const NIBBLE_BITS: usize = 4;

/// Uploaded codes and terms of a coded segment.
struct Coded {
    format: GroupedIntFormat,
    codes: Allocation<u8>,
    terms: GroupedIntTermsMemory,
}

impl Coded {
    fn weight(&self) -> Result<GroupedIntWeight<'_>> {
        Ok(GroupedIntWeight {
            format: self.format,
            codes: buffer(&self.codes)?,
            terms: self.terms.operand()?,
        })
    }
}

/// One uploaded segment and its reference values, row-major `[rows, columns]`.
struct Segment {
    rows: usize,
    values: Vec<f64>,
    bf16: Option<Allocation<bf16>>,
    coded: Option<Coded>,
    out: Allocation<f32>,
}

fn upload<T: DType>(device: &CudaDevice, values: Vec<T>) -> Result<Allocation<T>> {
    device.runtime().upload(values)
}

fn step(index: usize, seed: usize, modulus: usize) -> usize {
    (index * 37 + seed * 101) % modulus
}

/// A BF16 segment with values in [-1, 1).
fn bf16_segment(device: &CudaDevice, seed: usize, rows: usize, columns: usize) -> Result<Segment> {
    let weights: Vec<bf16> = (0..rows * columns)
        .map(|i| {
            let value = u16::try_from(step(i, seed, 255)).unwrap_or(0);
            bf16::from_f32(f32::from(value) / 128.0 - 1.0)
        })
        .collect();
    Ok(Segment {
        rows,
        values: weights.iter().map(|w| f64::from(w.to_f32())).collect(),
        bf16: Some(upload(device, weights)?),
        coded: None,
        out: upload(device, vec![f32::NAN; rows])?,
    })
}

/// The code of `value` in span `tile_span` for row `row` of its tile, read by the documented
/// layout of `CodePacking`; `nibbles` is the byte length of the whole matrix's nibble plane.
fn code_at(
    codes: &[u8],
    bits: usize,
    nibbles: usize,
    tile_span: usize,
    value: usize,
    row: usize,
) -> u8 {
    if bits > NIBBLE_BITS + 2 {
        return codes[(tile_span * SPAN + value) * TILE_ROWS + row];
    }
    let column = (tile_span * SPAN + value) / NIBBLE_GROUP * NIBBLE_HALF + value % NIBBLE_HALF;
    let byte = codes[column * TILE_ROWS + row];
    let high_half = value % NIBBLE_GROUP >= NIBBLE_HALF;
    let low = if high_half {
        byte >> NIBBLE_BITS
    } else {
        byte & 0x0f
    };
    let high_bits = bits.saturating_sub(NIBBLE_BITS);
    if high_bits == 0 {
        return low;
    }
    let words = NIBBLE_HALF * high_bits;
    let (slot, word) = (value / words, value % words);
    let bit = NIBBLE_BITS * high_bits * slot + high_bits * (row % NIBBLE_BITS);
    let offset = nibbles
        + tile_span * words * TILE_ROWS
        + (word * NIBBLE_BITS + row / NIBBLE_BITS) * size_of::<u32>()
        + bit / 8;
    let mask = (1u8 << high_bits) - 1;
    low | ((codes[offset] >> (bit % 8)) & mask) << NIBBLE_BITS
}

/// Terms of `form` and the factor and bias they hold for a span of a tile, a group and a row.
type Terms = (TiledTerms, Box<dyn Fn(usize, usize, usize) -> (f64, f64)>);

/// Deterministic terms, read back by the documented layout of each [`TermForm`].
fn coded_terms(
    format: GroupedIntFormat,
    form: TermForm,
    seed: usize,
    layout: &GroupedIntLayout,
) -> Terms {
    let groups = format.span_groups();
    let small = |i: usize, salt: usize| {
        f32::from(u8::try_from(step(i, seed + salt, 61)).unwrap_or(0) + 1) / 4096.0
    };
    if form == TermForm::Values {
        let terms = |salt| -> Vec<f32> { (0..layout.terms).map(|i| small(i, salt)).collect() };
        let factors = terms(7);
        let biases = format.has_biases().then(|| terms(19));
        let packed = TiledTerms::Values {
            factors: factors.clone(),
            biases: biases.clone(),
        };
        return (
            packed,
            Box::new(move |tile_span, group, row| {
                let term = (tile_span * groups + group) * TILE_ROWS + row;
                let bias = biases.as_ref().map_or(0.0, |biases| biases[term]);
                (f64::from(factors[term]), f64::from(bias))
            }),
        );
    }
    let biased = format.has_biases();
    let width = if biased { 2 } else { 1 };
    let (bases, stride) = (2 * TILE_ROWS * width, (2 + groups) * TILE_ROWS * width);
    let mut bytes = vec![0u8; layout.scaled];
    for (index, span) in bytes.chunks_exact_mut(stride).enumerate() {
        for (i, base) in span[..bases].as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let value = f16::from_f32(small(index * bases + i, 7) / 64.0);
            *base = value.to_bits().to_le_bytes();
        }
        for (i, multiplier) in span[bases..].iter_mut().enumerate() {
            let modulus = if biased { 64 } else { 256 };
            *multiplier = u8::try_from(step(index * stride + i, seed, modulus)).unwrap_or(0);
        }
    }
    let packed = TiledTerms::Scaled(bytes.clone());
    (
        packed,
        Box::new(move |tile_span, group, row| {
            let span = &bytes[tile_span * stride..][..stride];
            let term = |which: usize| {
                let at = (row * width + which) * 2;
                let base = f16::from_bits(u16::from_le_bytes([span[at], span[at + 1]]));
                let multiplier = span[bases + (group * TILE_ROWS + row) * width + which];
                let multiplier = if biased {
                    f64::from(multiplier)
                } else {
                    f64::from(multiplier.cast_signed())
                };
                f64::from(base.to_f32()) * multiplier
            };
            (term(0), if biased { term(1) } else { 0.0 })
        }),
    )
}

/// A coded segment written straight into the tile-major layout, with its values read back
/// through the layout's index formula.
fn coded_segment(
    device: &CudaDevice,
    (format, form): (GroupedIntFormat, TermForm),
    seed: usize,
    rows: usize,
    columns: usize,
) -> Result<Segment> {
    let spans = columns / SPAN;
    let group = format.group_values();
    let layout = GroupedIntLayout::new(format, rows, columns)?;
    let bits = CodePacking::of(format).code_bits();
    let codes: Vec<u8> = (0..layout.codes)
        .map(|i| u8::try_from(step(i, seed, 251)).unwrap_or(0))
        .collect();
    let (terms, stored) = coded_terms(format, form, seed, &layout);
    let mut values = Vec::with_capacity(rows * columns);
    for row in 0..rows {
        let (tile, lane_row) = (row / TILE_ROWS, row % TILE_ROWS);
        for column in 0..columns {
            let (span, value) = (column / SPAN, column % SPAN);
            let tile_span = tile * spans + span;
            let code = code_at(&codes, bits, rows * columns / 2, tile_span, value, lane_row);
            let (factor, subtracted) = stored(tile_span, value / group, lane_row);
            values.push(match format.offset() {
                CodeOffset::Zero(zero) => factor * (f64::from(code) - f64::from(zero)),
                CodeOffset::Bias => factor.mul_add(f64::from(code), -subtracted),
            });
        }
    }
    Ok(Segment {
        rows,
        values,
        bf16: None,
        coded: Some(Coded {
            format,
            codes: upload(device, codes)?,
            terms: terms.upload(device)?,
        }),
        out: upload(device, vec![f32::NAN; rows])?,
    })
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn grouped_int_batches_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (seed, kind) in EVERY_KIND.into_iter().chain(EVERY_SCALED).enumerate() {
        if matches!(kind, Kind::Bf16(_)) || !takes(&device, &kind) {
            continue;
        }
        for columns in [SPAN, 9 * SPAN] {
            let segment = kind_segment(&device, kind, seed, columns)?;
            for batch in TILE_BATCHES {
                check_batch(&device, &segment, batch, columns)?;
            }
        }
    }
    Ok(())
}

fn kind_segment(device: &CudaDevice, kind: Kind, seed: usize, columns: usize) -> Result<Segment> {
    match kind {
        Kind::Bf16(rows) => bf16_segment(device, seed, rows, columns),
        Kind::Coded(format, rows) => {
            coded_segment(device, (format, TermForm::Values), seed, rows, columns)
        }
        Kind::Scaled(format, rows) => {
            coded_segment(device, (format, TermForm::Scaled), seed, rows, columns)
        }
    }
}

/// `value` as a tile stages it in BF16.
#[expect(
    clippy::cast_possible_truncation,
    reason = "Decoded weights are F32 values held in F64"
)]
fn rounded(value: f64) -> f64 {
    f64::from(bf16::from_f32(value as f32).to_f32())
}

/// Project `batch` rows by `segment` against F64 over the BF16 weights the tiles decode to and
/// activations BF16 holds exactly.
fn check_batch(device: &CudaDevice, segment: &Segment, batch: usize, columns: usize) -> Result<()> {
    let coded = segment
        .coded
        .as_ref()
        .ok_or_else(|| error("coded segment"))?;
    let x: Vec<f32> = (0..batch * columns)
        .map(|i| f32::from(u8::try_from(step(i, batch, 129)).unwrap_or(0)) / 64.0 - 1.0)
        .collect();
    let xs = upload(device, x.clone())?;
    let out = upload(device, vec![f32::NAN; batch * segment.rows])?;
    let plan = RowsPlan {
        kernel: RowsKernel::GroupedInt,
        rows: batch,
        outputs: segment.rows,
        columns,
    };
    // The first use loads the modules, which synchronizes and so cannot happen while capturing.
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        let weight = WeightRef::GroupedInt(coded.weight()?);
        kernels
            .projection
            .rows(scope, &plan, buffer(&out)?, buffer(&xs)?, weight)
            .map_err(error)
    })?;
    device.runtime().sync(graph.launch())?;
    let actual = device.runtime().read(&out)?;
    let weights: Vec<f64> = segment.values.iter().copied().map(rounded).collect();
    let expected: Vec<f64> = x
        .chunks(columns)
        .flat_map(|row| {
            weights
                .chunks(columns)
                .map(move |w| w.iter().zip(row).map(|(w, x)| w * f64::from(*x)).sum())
        })
        .collect();
    let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
    for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
        if !a.is_finite() || (f64::from(*a) - e).abs() > TILE_TOLERANCE * scale {
            return Err(Error::invariant(format!(
                "{} {batch}x{}x{columns} value {i}: {a} vs {e}",
                coded.format.label(),
                segment.rows
            )));
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn shared_input_projections_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (columns, kinds) in CASES {
        if !kinds.iter().all(|kind| takes(&device, kind)) {
            continue;
        }
        check(&device, columns, kinds)?;
    }
    Ok(())
}

fn check(device: &CudaDevice, columns: usize, kinds: &[Kind]) -> Result<()> {
    let kernels = device.kernels();
    let x: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from(i % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let segments = kinds
        .iter()
        .enumerate()
        .map(|(seed, kind)| kind_segment(device, *kind, seed, columns))
        .collect::<Result<Vec<_>>>()?;
    let xs = upload(device, x.clone())?;
    let graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .map(|segment| {
                let weight = match (&segment.bf16, &segment.coded) {
                    (Some(weight), _) => SegmentWeight::Bf16(buffer(weight)?),
                    (None, Some(coded)) => SegmentWeight::Coded(coded.weight()?),
                    (None, None) => return Err(error("segment without a weight")),
                };
                Ok(DenseSegment {
                    weight,
                    out: buffer(&segment.out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if kernels
            .projection
            .dense_segments(scope, SegmentInput::raw(buffer(&xs)?), &launch)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("the device did not take the shared-input kernel"))
        }
    })?;
    device.runtime().sync(graph.launch())?;
    for (s, segment) in segments.iter().enumerate() {
        let actual = device.runtime().read(&segment.out)?;
        let expected: Vec<f64> = segment
            .values
            .chunks(columns)
            .map(|row| row.iter().zip(&x).map(|(w, x)| w * f64::from(*x)).sum())
            .collect();
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "segment {s} ({} rows) row {row} over {columns} columns: {a} vs {e}",
                    segment.rows
                )));
            }
        }
    }
    Ok(())
}

/// Weights of the block-closing projection: BF16 of one and of eight warps per row, and codes.
const BLOCK_CLOSING: [(usize, Kind); 6] = [
    (256, Kind::Bf16(37)),
    (2048, Kind::Bf16(2048)),
    (6144, Kind::Bf16(1024)),
    (2048, Kind::Coded(GroupedIntFormat::Q8_0, 512)),
    (2048, Kind::Scaled(GroupedIntFormat::Q4K, 2048)),
    (6144, Kind::Scaled(GroupedIntFormat::Q6K, 1024)),
];

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn block_closing_projections_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    if !device.kernels().projection.supports_residual_projection() {
        return Ok(());
    }
    for (seed, (columns, kind)) in BLOCK_CLOSING.into_iter().enumerate() {
        let segment = kind_segment(&device, kind, seed, columns)?;
        for gated in [false, true] {
            for shared in [false, true] {
                check_block_closing(&device, &segment, columns, gated, shared)?;
            }
        }
    }
    Ok(())
}

/// `residual + block + sigmoid(scale) * W * (silu(gate) * value)` in F64, with the output written
/// over the residual as a graph arena places it.
fn check_block_closing(
    device: &CudaDevice,
    segment: &Segment,
    columns: usize,
    gated: bool,
    shared: bool,
) -> Result<()> {
    let ramp = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|i| f32::from(u8::try_from(step(i, salt, 129)).unwrap_or(0)) / 64.0 - 1.0)
            .collect()
    };
    let sigmoid = |x: f32| 1.0 / (1.0 + (-f64::from(x)).exp());
    let (value, gate) = (ramp(columns, 3), ramp(columns, 5));
    let (residual, block, scale) = (ramp(segment.rows, 11), ramp(segment.rows, 13), 0.375f32);
    let input: Vec<f64> = value
        .iter()
        .zip(&gate)
        .map(|(v, g)| {
            f64::from(*v)
                * if gated {
                    f64::from(*g) * sigmoid(*g)
                } else {
                    1.0
                }
        })
        .collect();
    let expected: Vec<f64> = segment
        .values
        .chunks(columns)
        .zip(residual.iter().zip(&block))
        .map(|(weights, (residual, block))| {
            let sum: f64 = weights.iter().zip(&input).map(|(w, x)| w * x).sum();
            let sum = if shared {
                sigmoid(scale).mul_add(sum, f64::from(*block))
            } else {
                sum
            };
            f64::from(*residual) + sum
        })
        .collect();
    let (value, gate) = (upload(device, value)?, upload(device, gate)?);
    let (out, block) = (upload(device, residual)?, upload(device, block)?);
    let scale = upload(device, vec![scale])?;
    let kernels = device.kernels();
    let graph = device.tile().capture(|scope| {
        let weight = match (&segment.bf16, &segment.coded) {
            (Some(weight), _) => SegmentWeight::Bf16(buffer(weight)?),
            (None, Some(coded)) => SegmentWeight::Coded(coded.weight()?),
            (None, None) => return Err(error("segment without a weight")),
        };
        let run = ResidualProjectionBuffers {
            value: buffer(&value)?.into(),
            gate: gated.then(|| buffer(&gate)).transpose()?.map(Into::into),
            weight,
            shared: if shared {
                Some((buffer(&block)?.into(), buffer(&scale)?.into()))
            } else {
                None
            },
            residual: buffer(&out)?.into(),
            out: buffer(&out)?.into(),
        };
        if kernels
            .projection
            .residual_projection(scope, &run)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("the device did not take the block-closing kernel"))
        }
    })?;
    device.runtime().sync(graph.launch())?;
    let actual = device.runtime().read(&out)?;
    let peak = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
    for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
        if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * peak {
            return Err(Error::invariant(format!(
                "block-closing row {row} of {}x{columns}, gated {gated}, shared {shared}: \
                 {a} vs {e}",
                segment.rows
            )));
        }
    }
    Ok(())
}

/// Normalized inputs: a whole-row norm with scale offsets 1 and 0, before BF16 and coded runs.
const NORMALIZED: [(f32, usize, &[Kind]); 4] = [
    (1.0, 2304, &[Kind::Bf16(384), Kind::Bf16(24)]),
    (
        0.0,
        2304,
        &[Kind::Coded(GroupedIntFormat::Q8_0, 1024), Kind::Bf16(24)],
    ),
    (1.0, 2048, &EVERY_SCALED),
    (1.0, 256, &EVERY_KIND),
];
/// Norm epsilon of the normalized cases.
const EPSILON: f32 = 1e-6;

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn normalized_inputs_match_the_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for (offset, width, kinds) in NORMALIZED {
        if !kinds.iter().all(|kind| takes(&device, kind)) {
            continue;
        }
        check_normalized(&device, offset, width, kinds)?;
    }
    Ok(())
}

/// `row` scaled to unit RMS in F64.
fn unit(row: &[f32]) -> Vec<f64> {
    let count = f64::from(u32::try_from(row.len()).unwrap_or(u32::MAX));
    let mean = row.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / count;
    let inverse = 1.0 / (mean + f64::from(EPSILON)).sqrt();
    row.iter().map(|v| f64::from(*v) * inverse).collect()
}

fn check_normalized(
    device: &CudaDevice,
    offset: f32,
    columns: usize,
    kinds: &[Kind],
) -> Result<()> {
    let kernels = device.kernels();
    let first: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from((i + 7) % 31).unwrap_or(0)) / 6.0 - 2.5)
        .collect();
    let scale: Vec<f32> = (0..columns)
        .map(|i| f32::from(u8::try_from(i % 13).unwrap_or(0)) / 20.0)
        .collect();
    let input: Vec<f64> = unit(&first)
        .iter()
        .zip(&scale)
        .map(|(v, w)| v * f64::from(w + offset))
        .collect();
    let segments = kinds
        .iter()
        .enumerate()
        .map(|(seed, kind)| kind_segment(device, *kind, seed, columns))
        .collect::<Result<Vec<_>>>()?;
    let (xs, ws) = (upload(device, first)?, upload(device, scale)?);
    let graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .map(|segment| {
                let weight = match (&segment.bf16, &segment.coded) {
                    (Some(weight), _) => SegmentWeight::Bf16(buffer(weight)?),
                    (None, Some(coded)) => SegmentWeight::Coded(coded.weight()?),
                    (None, None) => return Err(error("segment without a weight")),
                };
                Ok(DenseSegment {
                    weight,
                    out: buffer(&segment.out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let norm = InputNorm {
            epsilon: EPSILON,
            scale: (buffer(&ws)?, offset),
        };
        let x = SegmentInput {
            first: buffer(&xs)?,
            norm: Some(norm),
        };
        if kernels
            .projection
            .dense_segments(scope, x, &launch)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("the device did not take the shared-input kernel"))
        }
    })?;
    device.runtime().sync(graph.launch())?;
    for (s, segment) in segments.iter().enumerate() {
        let actual = device.runtime().read(&segment.out)?;
        let expected: Vec<f64> = segment
            .values
            .chunks(columns)
            .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum())
            .collect();
        let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
        for (row, (a, e)) in actual.iter().zip(&expected).enumerate() {
            if !a.is_finite() || (f64::from(*a) - e).abs() > TOLERANCE * scale {
                return Err(Error::invariant(format!(
                    "normalized segment {s} ({} rows) row {row}: {a} vs {e}",
                    segment.rows
                )));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn multi_row_shared_input_projections_match_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let scratch = upload(&device, vec![0.0f32; 8 * 16 * 4096])?;
    let cases: [(usize, &[usize]); 4] = [
        (40, &[37, 5]),
        (256, &[37, 5]),
        (2048, &[256, 1, 512, 512]),
        (8192, &[256, 4]),
    ];
    for (columns, rows_list) in cases {
        for batch_rows in [2usize, 5, 8, 12, 16] {
            check_multi_row(&device, batch_rows, columns, rows_list, Some(&scratch))?;
            if columns == 8192 && batch_rows == 8 {
                check_multi_row(&device, batch_rows, columns, rows_list, None)?;
            }
        }
    }
    Ok(())
}

fn check_multi_row(
    device: &CudaDevice,
    batch_rows: usize,
    columns: usize,
    rows_list: &[usize],
    scratch: Option<&Allocation<f32>>,
) -> Result<()> {
    let kernels = device.kernels();
    let x: Vec<f32> = (0..batch_rows * columns)
        .map(|i| f32::from(u8::try_from((i * 13 + 7) % 31).unwrap_or(0)) / 15.0 - 1.0)
        .collect();
    let segments = rows_list
        .iter()
        .enumerate()
        .map(|(seed, &rows)| bf16_segment(device, seed + 3, rows, columns))
        .collect::<Result<Vec<_>>>()?;
    let multi_outs = rows_list
        .iter()
        .map(|&rows| upload(device, vec![f32::NAN; batch_rows * rows]))
        .collect::<Result<Vec<_>>>()?;
    let xs = upload(device, x.clone())?;
    let multi_graph = device.tile().capture(|scope| {
        let launch = segments
            .iter()
            .zip(&multi_outs)
            .map(|(segment, out)| {
                let w = segment
                    .bf16
                    .as_ref()
                    .ok_or_else(|| error("expected BF16"))?;
                Ok(DenseSegment {
                    weight: SegmentWeight::Bf16(buffer(w)?),
                    out: buffer(out)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let scratch_buf = scratch.map(buffer).transpose()?;
        if kernels
            .projection
            .dense_segments_rows(scope, batch_rows, buffer(&xs)?, &launch, scratch_buf)
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("device rejected dense_segments_rows"))
        }
    })?;
    device.runtime().sync(multi_graph.launch())?;

    let outputs = multi_outs
        .iter()
        .map(|out| device.runtime().read(out))
        .collect::<Result<Vec<_>>>()?;
    // A tensor-core launch rounds its activations to BF16, a GEMV launch keeps them in F32; one
    // launch does the same for all its outputs.
    let exact: Vec<f64> = x.iter().copied().map(f64::from).collect();
    let rounded: Vec<f64> = x
        .iter()
        .map(|&value| f64::from(bf16::from_f32(value).to_f32()))
        .collect();
    check_segments(&exact, columns, &segments, &outputs)
        .or_else(|_| check_segments(&rounded, columns, &segments, &outputs))
}

/// Check every output of every segment against the products of its weight with the rows of `x`.
fn check_segments(
    x: &[f64],
    columns: usize,
    segments: &[Segment],
    outputs: &[Vec<f32>],
) -> Result<()> {
    for (s, (segment, actual)) in segments.iter().zip(outputs).enumerate() {
        for (m, (row_x, slice)) in x
            .chunks(columns)
            .zip(actual.chunks(segment.rows))
            .enumerate()
        {
            let expected: Vec<f64> = segment
                .values
                .chunks(columns)
                .map(|w_row| w_row.iter().zip(row_x).map(|(&w, &xv)| w * xv).sum())
                .collect();
            let scale = expected.iter().fold(1.0f64, |peak, v| peak.max(v.abs()));
            for (r, (&a, &e)) in slice.iter().zip(&expected).enumerate() {
                if !a.is_finite() || (f64::from(a) - e).abs() > TOLERANCE * scale {
                    return Err(Error::invariant(format!(
                        "cols {columns} row {m} seg {s} out {r}: {a} != {e}"
                    )));
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fused_hc_up_gate_matches_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for &(rows, hidden, columns, streams) in &[
        (1usize, 2048usize, 256usize, 4usize),
        (1, 130, 64, 4),
        (8, 2048, 256, 4),
        (12, 130, 128, 4),
    ] {
        check_hc_up_gate(&device, rows, hidden, columns, streams)?;
    }
    Ok(())
}

fn check_hc_up_gate(
    device: &CudaDevice,
    rows: usize,
    hidden: usize,
    columns: usize,
    streams: usize,
) -> Result<()> {
    let kernels = device.kernels();
    let lo: Vec<f32> = (0..rows * columns)
        .map(|i| f32::from(u8::try_from((i * 19 + 5) % 29).unwrap_or(0)) / 14.0 - 1.0)
        .collect();
    let xn: Vec<f32> = (0..rows * streams * hidden)
        .map(|i| f32::from(u8::try_from((i * 23 + 3) % 31).unwrap_or(0)) / 15.0 - 1.0)
        .collect();
    let seg = bf16_segment(device, 11, streams * hidden, columns)?;
    let weight = seg.bf16.as_ref().ok_or_else(|| error("expected BF16"))?;
    let lo_dev = upload(device, lo.clone())?;
    let xn_dev = upload(device, xn.clone())?;
    let out_dev = upload(device, vec![f32::NAN; rows * hidden])?;
    let graph = device.tile().capture(|scope| {
        if kernels
            .projection
            .dense_hc_up_gate(
                scope,
                rows,
                buffer(&out_dev)?.into(),
                buffer(&lo_dev)?.into(),
                buffer(weight)?,
                buffer(&xn_dev)?.into(),
                streams,
            )
            .map_err(error)?
        {
            Ok(())
        } else {
            Err(error("device rejected dense_hc_up_gate"))
        }
    })?;
    device.runtime().sync(graph.launch())?;
    let actual = device.runtime().read(&out_dev)?;
    let mma_path = rows > 1;
    let inv_streams = 1.0 / f64::from(u32::try_from(streams).unwrap_or(1));
    for m in 0..rows {
        let lo_row = &lo[m * columns..(m + 1) * columns];
        for d in 0..hidden {
            let mut acc = 0.0f64;
            for s in 0..streams {
                let w_row = &seg.values[(s * hidden + d) * columns..(s * hidden + d + 1) * columns];
                let dot: f64 = w_row
                    .iter()
                    .zip(lo_row)
                    .map(|(&w, &lv)| {
                        let lr = if mma_path {
                            f64::from(bf16::from_f32(lv).to_f32())
                        } else {
                            f64::from(lv)
                        };
                        w * lr
                    })
                    .sum();
                let sig = 1.0 / (1.0 + (-dot).exp());
                acc = f64::mul_add(f64::from(xn[(m * streams + s) * hidden + d]), sig, acc);
            }
            let expected = acc * inv_streams;
            let got = actual[m * hidden + d];
            if !got.is_finite() || (f64::from(got) - expected).abs() > TOLERANCE {
                return Err(Error::invariant(format!(
                    "hc_up_gate rows={rows} m={m} d={d}: {got} != {expected}"
                )));
            }
        }
    }
    Ok(())
}
