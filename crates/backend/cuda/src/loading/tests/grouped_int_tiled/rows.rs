//! Grouped-int projections over one to sixteen activation rows, every format, against an independent
//! scalar dequantization of the stored GGML blocks.
use super::super::super::grouped_int_tiled::GroupedIntTiled;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::executor::CudaBackend;
use crate::mlp::{Matrix, ProjectionWeight};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    DenseSegment, RowsKernel, RowsPlan, SegmentWeight, TermForm, WeightRef,
};
use infer_format::{GroupedSpan, decode_span, span_bytes};
use infer_ir::{ExecutableEncoding, GROUPED_INT_SPAN, GroupedIntFormat};

/// An odd number of sixteen-output tiles, enough of them that sixteen rows fill the device in the
/// tile of 32 outputs, whose last block then holds one.
const OUTPUTS: usize = 720;
const COLUMNS: usize = 8 * GROUPED_INT_SPAN;
/// Row counts across the single-row GEMV, partial and full row blocks, a full block followed by
/// each partial one, and the partial and full sixteen-row tile.
const ROWS: [usize; 10] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 16];
/// Largest error allowed relative to the sum of absolute products of one output.
const TOLERANCE: f64 = 2e-6;
/// Most rows that keep F32 operands.
const F32_ROWS: usize = 4;
/// The GEMM rounds weights and activations to BF16.
const GEMM_TOLERANCE: f64 = 1e-2;

/// Deterministic blocks whose F16 fields stay finite: the top exponent bits are never all set.
fn blocks(format: GroupedIntFormat) -> Result<Vec<u8>> {
    let len = OUTPUTS * (COLUMNS / GROUPED_INT_SPAN) * span_bytes(format)?;
    let mut state = 0x2545_f491_u32;
    Ok((0..len)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8 & 0xbf
        })
        .collect())
}

/// Row-major values of the stored blocks, decoded on the host.
fn reference_weight(format: GroupedIntFormat, stored: &[u8]) -> Result<Vec<f64>> {
    let mut span = GroupedSpan::default();
    let mut values = Vec::with_capacity(OUTPUTS * COLUMNS);
    for block in stored.chunks_exact(span_bytes(format)?) {
        decode_span(format, block, &mut span)?;
        for (index, code) in span.codes.iter().enumerate() {
            let group = index / format.group_values();
            let value = format.value(*code, span.factors[group], span.biases[group]);
            values.push(f64::from(value));
        }
    }
    Ok(values)
}

fn activations(rows: usize) -> Vec<f32> {
    (0..rows * COLUMNS)
        .map(|i| {
            let step = u16::try_from((i * 37 + i / COLUMNS * 11) % 97).unwrap_or_default();
            (f32::from(step) - 48.0) / 29.0
        })
        .collect()
}

/// A packed weight on the device with its host values.
type Uploaded = (ProjectionWeight, Vec<f64>);

fn upload_weight(
    device: &CudaDevice,
    format: GroupedIntFormat,
    form: TermForm,
) -> Result<Uploaded> {
    let stored = blocks(format)?;
    let reference = reference_weight(format, &stored)?;
    let tiled = GroupedIntTiled::from_blocks(format, form, OUTPUTS, COLUMNS, &stored)?;
    let code_shape = tiled.code_shape();
    let (codes, terms) = tiled.into_parts();
    let weight = ProjectionWeight::GroupedInt {
        codes: Matrix::upload(device, codes, &code_shape)?,
        terms: terms.upload(device)?,
        format,
    };
    Ok((weight, reference))
}

fn project(device: &CudaDevice, weight: &ProjectionWeight, rows: usize) -> Result<Vec<f32>> {
    let runtime = device.runtime();
    let input = runtime.upload(activations(rows))?;
    let output = runtime.upload(vec![f32::NAN; rows * OUTPUTS])?;
    let kernels = device.kernels();
    let plan = RowsPlan {
        kernel: RowsKernel::GroupedInt,
        rows,
        outputs: OUTPUTS,
        columns: COLUMNS,
    };
    let graph = runtime.capture(|recording| {
        kernels.projection.rows(
            recording,
            &plan,
            output.buffer(),
            input.buffer(),
            weight.weight_ref()?,
        )
    })?;
    block_on(runtime.run(graph.launch()))?;
    runtime.read(&output)
}

/// Check every output of `rows` rows against `reference`.
fn check_rows(
    format: GroupedIntFormat,
    reference: &[f64],
    rows: usize,
    output: &[f32],
) -> Result<()> {
    let x = activations(rows);
    let tolerance = if rows > F32_ROWS {
        GEMM_TOLERANCE
    } else {
        TOLERANCE
    };
    for row in 0..rows {
        let inputs = &x[row * COLUMNS..][..COLUMNS];
        for column in 0..OUTPUTS {
            let weights = &reference[column * COLUMNS..][..COLUMNS];
            let (want, scale) =
                weights
                    .iter()
                    .zip(inputs)
                    .fold((0.0, 0.0), |(sum, magnitude), (value, x)| {
                        let product = value * f64::from(*x);
                        (sum + product, magnitude + product.abs())
                    });
            let got = f64::from(output[row * OUTPUTS + column]);
            if !got.is_finite() || (got - want).abs() > tolerance * f64::max(scale, 1.0) {
                return Err(Error::invariant(format!(
                    "{} rows={rows} row={row} output={column}: got {got}, expected {want}",
                    format.label()
                )));
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn every_format_projects_each_row_like_the_scalar_reference() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    // The formats this backend declares; the others never reach its projections.
    let declared = GroupedIntFormat::ALL.into_iter().filter(|format| {
        CudaBackend::FORMATS
            .encodings
            .contains(&ExecutableEncoding::GroupedInt(*format))
    });
    for format in declared {
        for form in [
            TermForm::Values,
            device.kernels().projection.term_form(format),
        ] {
            let (weight, reference) = upload_weight(&device, format, form)?;
            for rows in ROWS {
                let output = project(&device, &weight, rows)?;
                check_rows(format, &reference, rows, &output)?;
            }
        }
    }
    Ok(())
}

/// Row counts that take each of the shared launch's tiles.
const SHARED_ROWS: [usize; 5] = [2, 3, 4, 7, 16];

/// Weights of different formats over one input give the outputs of their own launches.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn weights_of_one_input_project_together_as_apart() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let kernels = device.kernels();
    let formats = [
        GroupedIntFormat::Q4K,
        GroupedIntFormat::Q6K,
        GroupedIntFormat::Q8_0,
    ];
    let weights = formats
        .into_iter()
        .map(|format| {
            let form = kernels.projection.term_form(format);
            Ok(upload_weight(&device, format, form)?.0)
        })
        .collect::<Result<Vec<_>>>()?;
    for rows in SHARED_ROWS {
        let input = runtime.upload(activations(rows))?;
        let outputs = weights
            .iter()
            .map(|_| runtime.upload(vec![f32::NAN; rows * OUTPUTS]))
            .collect::<Result<Vec<_>>>()?;
        let mut segments = Vec::with_capacity(weights.len());
        for (weight, output) in weights.iter().zip(&outputs) {
            let WeightRef::GroupedInt(weight) = weight.weight_ref()? else {
                return Err(Error::invariant("grouped-int weight"));
            };
            segments.push(DenseSegment {
                weight: SegmentWeight::Coded(weight),
                out: output.buffer(),
            });
        }
        let graph = runtime.capture(|recording| {
            let recorded = kernels.projection.dense_segments_rows(
                recording,
                rows,
                input.buffer(),
                &segments,
                None,
            )?;
            if recorded {
                Ok(())
            } else {
                Err(Error::unsupported("shared grouped-int launch"))
            }
        })?;
        block_on(runtime.run(graph.launch()))?;
        for (weight, output) in weights.iter().zip(&outputs) {
            assert_eq!(runtime.read(output)?, project(&device, weight, rows)?);
        }
    }
    Ok(())
}
