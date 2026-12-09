use super::*;
use crate::constants::{GEMV_OUTPUTS, GEMV_SIMDGROUPS, GREEDY_WORDS, MAX_SIMDGROUPS, SIMD_LANES};
use infer_format::{dequantize, dequantize_affine, span_bytes, stored_type};
use infer_ir::{AffineFormat, GROUPED_INT_SPAN};
use infer_kernel_api::abi::{
    EXPERT_BANK_SLOT, EmbeddingArgs, ExpertLinearArgs, GreedyTokenArgs, LinearArgs, MoeRouteArgs,
    RowInfo, StorageEncoding,
};
use infer_reference_ops::reference_operation;
use objc::rc::autoreleasepool;
#[test]
fn tiled_prefill_and_decode_cover_partial_rows_columns_and_k_tiles() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        for inner in [31, 32, 33, 63, 64, 65] {
            for (rows, columns) in [(1, 3), (3, 4), (4, 5), (5, 7), (7, 5)] {
                let x = values((rows + 2) * inner, 17)?;
                let w = values(columns * inner, 13)?;
                let input = gpu.upload(&x)?;
                let weight = gpu.upload(&w)?;
                let output = gpu.zeros(rows * columns)?;
                let command = gpu.queue.new_command_buffer();
                let args = LinearArgs {
                    inputs: u32::try_from(inner).map_err(|_| Error::invalid("test inner"))?,
                    outputs: u32::try_from(columns).map_err(|_| Error::invalid("test columns"))?,
                    encodings: 0,
                };
                let encoder = command.new_compute_command_encoder();
                gpu.encode(
                    encoder,
                    &Dispatch::new(Pipeline::Linear, &args.words(), columns)?.with_columns(columns),
                    &bindings(&[&input, &weight], &output, &dummy, &dummy),
                    RowSpan {
                        rows: u32::try_from(rows).map_err(|_| Error::invalid("test rows"))?,
                        first_row: 2,
                        runs: 1,
                    },
                )?;
                encoder.end_encoding();
                command.commit();
                command.wait_until_completed();
                assert_eq!(command.status(), metal::MTLCommandBufferStatus::Completed);
                let actual = MetalDevice::read_idle(&output, rows * columns)?;
                let expected: Vec<f32> = (0..rows)
                    .flat_map(|row| (0..columns).map(move |col| (row, col)))
                    .map(|(row, col)| {
                        (0..inner)
                            .map(|k| x[(row + 2) * inner + k] * w[col * inner + k])
                            .sum()
                    })
                    .collect();
                assert_eq!(actual, expected, "shape {rows}x{columns}x{inner}");
            }
        }
        Ok(())
    })
}
/// Bindings with no state and every row table at the shared dummy except the row infos.
fn bindings<'a>(
    inputs: &'a [&'a BufferRef],
    output: &'a BufferRef,
    dummy: &'a BufferRef,
    rows: &'a BufferRef,
) -> Bindings<'a> {
    Bindings {
        inputs,
        state: Bound::whole(dummy),
        output,
        dummy,
        tables: RowTables {
            pages: Bound::whole(dummy),
            rows: Bound::whole(rows),
            runs: Bound::whole(dummy),
        },
    }
}
fn values(count: usize, modulus: usize) -> Result<Vec<f32>> {
    (0..count)
        .map(|i| {
            Ok(
                f32::from(u16::try_from(i % modulus).map_err(|_| Error::invalid("test value"))?)
                    - 6.0,
            )
        })
        .collect()
}

/// Deterministic block bytes whose F16 header fields are small finite factors.
fn grouped_blocks(format: GroupedIntFormat, rows: usize, columns: usize) -> Result<Vec<u8>> {
    let span = span_bytes(format)?;
    let spans = rows * columns / GROUPED_INT_SPAN;
    let mut state = 0x9E37_79B9u32;
    let mut bytes: Vec<u8> = (0..spans * span)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            state.to_le_bytes()[3]
        })
        .collect();
    // Header offsets of the F16 factor fields in each stored block.
    let (block, fields): (usize, &[usize]) = match format {
        GroupedIntFormat::Q4_0
        | GroupedIntFormat::Q5_0
        | GroupedIntFormat::Q8_0
        | GroupedIntFormat::Iq4Nl => (span / 8, &[0]),
        GroupedIntFormat::Q4_1 | GroupedIntFormat::Q5_1 => (span / 8, &[0, 2]),
        GroupedIntFormat::Q4K | GroupedIntFormat::Q5K => (span, &[0, 2]),
        GroupedIntFormat::Q6K => (span, &[208]),
        GroupedIntFormat::Iq4Xs
        | GroupedIntFormat::Iq2Xxs
        | GroupedIntFormat::Iq2Xs
        | GroupedIntFormat::Iq2S
        | GroupedIntFormat::Iq3Xxs
        | GroupedIntFormat::Iq1S => (span, &[0]),
        GroupedIntFormat::Q2_0 => (span / 4, &[0]),
        // Every UE4M3 byte is a finite scale.
        GroupedIntFormat::Nvfp4 => (span, &[]),
        GroupedIntFormat::Mxfp4 => {
            // E8M0 exponents 120..=127 keep the scales in [2^-8, 0.5].
            for (index, block) in bytes.chunks_mut(span / 8).enumerate() {
                block[0] = 120 + u8::try_from(index % 8).map_err(|_| Error::invalid("exponent"))?;
            }
            (span, &[])
        }
    };
    for (index, chunk) in bytes.chunks_mut(block).enumerate() {
        for (field, at) in fields.iter().enumerate() {
            // 0x2400..0x27FF are F16 values in [0.0156, 0.031): finite and distinct per block.
            let half = 0x2400u16
                + u16::try_from((index * 7 + field * 3) % 1024)
                    .map_err(|_| Error::invalid("half"))?;
            chunk[*at..*at + 2].copy_from_slice(&half.to_le_bytes());
        }
    }
    Ok(bytes)
}

/// The grouped formats this backend declares.
fn metal_formats() -> impl Iterator<Item = GroupedIntFormat> {
    GroupedIntFormat::ALL.into_iter().filter(|format| {
        MetalBackend::FORMATS
            .encodings
            .contains(&ExecutableEncoding::GroupedInt(*format))
    })
}

/// One grouped projection dispatch over `rows` input rows starting at `first_row`.
fn grouped_projection(
    gpu: &MetalDevice,
    dispatch: &Dispatch,
    input: &Buffer,
    matrix: &Buffer,
    outputs: usize,
    rows: usize,
    first_row: usize,
) -> Result<Vec<f32>> {
    let dummy = gpu.zeros(1)?;
    let output = gpu.zeros(rows * outputs)?;
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    gpu.encode(
        encoder,
        dispatch,
        &bindings(&[input, matrix], &output, &dummy, &dummy),
        RowSpan {
            rows: u32::try_from(rows).map_err(|_| Error::invalid("rows"))?,
            first_row: u32::try_from(first_row).map_err(|_| Error::invalid("row"))?,
            runs: 1,
        },
    )?;
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    assert_eq!(command.status(), metal::MTLCommandBufferStatus::Completed);
    MetalDevice::read_idle(&output, rows * outputs)
}

/// Gathers `tokens` rows of a grouped table through the embedding kernel.
fn grouped_gather(
    gpu: &MetalDevice,
    encoding: StorageEncoding,
    matrix: &Buffer,
    width: usize,
    tokens: &[u32],
) -> Result<Vec<f32>> {
    let dummy = gpu.zeros(1)?;
    let infos: Vec<u32> = tokens
        .iter()
        .flat_map(|token| {
            RowInfo {
                position: 0,
                token: *token,
                pages: 0,
                run: 0,
            }
            .words()
        })
        .collect();
    let ids = gpu.upload_indices(&infos)?;
    let table = EmbeddingArgs {
        width: u32::try_from(width).map_err(|_| Error::invalid("width"))?,
        encodings: StorageEncoding::pack(&[encoding])?,
    };
    let gathered = gpu.zeros(tokens.len() * width)?;
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    gpu.encode(
        encoder,
        &Dispatch::new(Pipeline::Embedding, &table.words(), width)?,
        &bindings(&[matrix], &gathered, &dummy, &ids),
        RowSpan {
            rows: u32::try_from(tokens.len()).map_err(|_| Error::invalid("rows"))?,
            first_row: 0,
            runs: 1,
        },
    )?;
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    MetalDevice::read_idle(&gathered, tokens.len() * width)
}

#[test]
fn scaled_expert_banks_match_the_reference_decoder() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let (inputs, outputs, experts) = (512usize, 13usize, 3usize);
        let x = values(inputs, 11)?;
        let input = gpu.upload(&x)?;
        // Rank 0 routes to expert 2 and rank 1 to expert 0; the weights do not enter projections.
        let ids = [2usize, 0];
        let routes = gpu.upload(&[2.0, 0.0, 0.7, 0.3])?;
        let scales = [0.5f32, 2.0, -1.5];
        let scale_buffer = gpu.upload(&scales)?;
        let dummy = gpu.zeros(1)?;
        for format in metal_formats() {
            let blocks = grouped_blocks(format, experts * outputs, inputs)?;
            let mut weights = vec![0.0f32; experts * outputs * inputs];
            dequantize(stored_type(format), &blocks, &mut weights)?;
            let bank = gpu.allocate_bytes(blocks.len() as u64)?;
            MetalDevice::write_bytes_idle(&bank, 0, &blocks)?;
            let mut encodings = [StorageEncoding::F32; 4];
            encodings[EXPERT_BANK_SLOT] = StorageEncoding::Grouped(format);
            let args = ExpertLinearArgs {
                inputs: u32::try_from(inputs).map_err(|_| Error::invalid("inputs"))?,
                outputs: u32::try_from(outputs).map_err(|_| Error::invalid("outputs"))?,
                experts: u32::try_from(experts).map_err(|_| Error::invalid("experts"))?,
                active: 2,
                routed: 0,
                scaled: 1,
                encodings: StorageEncoding::pack(&encodings)?,
            };
            let per_group = usize::try_from(GEMV_SIMDGROUPS * GEMV_OUTPUTS)
                .map_err(|_| Error::invalid("group"))?;
            let groups = outputs.div_ceil(per_group) * ids.len();
            let dispatch = Dispatch::grouped(
                Pipeline::ExpertLinear(StorageEncoding::Grouped(format)),
                &args.words(),
                groups,
                GEMV_SIMDGROUPS * SIMD_LANES,
            )?;
            let output = gpu.zeros(ids.len() * outputs)?;
            let command = gpu.queue.new_command_buffer();
            let encoder = command.new_compute_command_encoder();
            gpu.encode(
                encoder,
                &dispatch,
                &bindings(
                    &[&input, &routes, &bank, &scale_buffer],
                    &output,
                    &dummy,
                    &dummy,
                ),
                RowSpan {
                    rows: 1,
                    first_row: 0,
                    runs: 1,
                },
            )?;
            encoder.end_encoding();
            command.commit();
            command.wait_until_completed();
            let actual = MetalDevice::read_idle(&output, ids.len() * outputs)?;
            for (rank, expert) in ids.iter().enumerate() {
                for column in 0..outputs {
                    let row = &weights[(expert * outputs + column) * inputs..][..inputs];
                    let terms = x
                        .iter()
                        .zip(row)
                        .map(|(a, b)| f64::from(*a) * f64::from(*b));
                    let expected = f64::from(scales[*expert]) * terms.clone().sum::<f64>();
                    let bound =
                        1e-5 * f64::from(scales[*expert].abs()) * terms.map(f64::abs).sum::<f64>();
                    let got = f64::from(actual[rank * outputs + column]);
                    assert!(
                        (got - expected).abs() <= bound.max(1e-6),
                        "{} expert {expert} column {column}: {got} vs {expected}",
                        format.label()
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn grouped_projections_and_embeddings_match_the_reference_decoder() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let (inputs, outputs, rows) = (512usize, 13usize, 5usize);
        let x = values(rows * inputs, 11)?;
        let input = gpu.upload(&x)?;
        for format in metal_formats() {
            let blocks = grouped_blocks(format, outputs, inputs)?;
            let mut weights = vec![0.0f32; outputs * inputs];
            dequantize(stored_type(format), &blocks, &mut weights)?;
            let matrix = gpu.allocate_bytes(blocks.len() as u64)?;
            MetalDevice::write_bytes_idle(&matrix, 0, &blocks)?;
            let args = LinearArgs {
                inputs: u32::try_from(inputs).map_err(|_| Error::invalid("inputs"))?,
                outputs: u32::try_from(outputs).map_err(|_| Error::invalid("outputs"))?,
                encodings: StorageEncoding::pack(&[
                    StorageEncoding::F32,
                    StorageEncoding::Grouped(format),
                ])?,
            };
            let per_group = usize::try_from(GEMV_SIMDGROUPS * GEMV_OUTPUTS)
                .map_err(|_| Error::invalid("group"))?;
            let dispatch = Dispatch::grouped(
                Pipeline::LinearBlocks(StorageEncoding::Grouped(format)),
                &args.words(),
                outputs.div_ceil(per_group),
                GEMV_SIMDGROUPS * SIMD_LANES,
            )?
            .with_columns(outputs);
            let batched = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, rows, 0)?;
            for row in 0..rows {
                let single = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, 1, row)?;
                let label = format.label();
                assert_eq!(
                    single,
                    batched[row * outputs..][..outputs],
                    "{label} row {row}: prefill and decode differ"
                );
                for (column, actual) in single.iter().enumerate() {
                    let terms = (0..inputs).map(|k| {
                        f64::from(x[row * inputs + k]) * f64::from(weights[column * inputs + k])
                    });
                    let expected: f64 = terms.clone().sum();
                    let scale: f64 = terms.map(f64::abs).sum();
                    let actual = f64::from(*actual);
                    assert!(
                        (actual - expected).abs() <= 1e-5 * scale.max(1.0),
                        "{label} row {row} column {column}: {actual} vs {expected}"
                    );
                }
            }
            let tokens = [3u32, 0, 12];
            let gathered = grouped_gather(
                &gpu,
                StorageEncoding::Grouped(format),
                &matrix,
                inputs,
                &tokens,
            )?;
            for (index, token) in tokens.iter().enumerate() {
                let token = *token as usize;
                assert_eq!(
                    gathered[index * inputs..][..inputs],
                    weights[token * inputs..][..inputs],
                    "{} embedding row {token}",
                    format.label()
                );
            }
        }
        Ok(())
    })
}

#[test]
fn matrix_projections_match_the_reference_across_tile_tails() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        // More outputs and rows than one 64 x 32 tile, so both tails are exercised.
        let (inputs, outputs, rows) = (512usize, 70usize, 37usize);
        let x = values(rows * inputs, 11)?;
        let input = gpu.upload(&x)?;
        let dense = values(outputs * inputs, 13)?;
        let mut cases: Vec<(StorageEncoding, Vec<u8>, Vec<f32>)> = vec![
            (
                StorageEncoding::F32,
                dense.iter().flat_map(|v| v.to_le_bytes()).collect(),
                dense.clone(),
            ),
            (
                StorageEncoding::Bf16,
                dense
                    .iter()
                    .flat_map(|v| {
                        u16::try_from(v.to_bits() >> 16)
                            .unwrap_or_default()
                            .to_le_bytes()
                    })
                    .collect(),
                dense
                    .iter()
                    .map(|v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
                    .collect(),
            ),
        ];
        for format in metal_formats() {
            let blocks = grouped_blocks(format, outputs, inputs)?;
            let mut weights = vec![0.0f32; outputs * inputs];
            dequantize(stored_type(format), &blocks, &mut weights)?;
            cases.push((StorageEncoding::Grouped(format), blocks, weights));
        }
        for (encoding, bytes, weights) in cases {
            let matrix = gpu.allocate_bytes(bytes.len() as u64)?;
            MetalDevice::write_bytes_idle(&matrix, 0, &bytes)?;
            let args = LinearArgs {
                inputs: u32::try_from(inputs).map_err(|_| Error::invalid("inputs"))?,
                outputs: u32::try_from(outputs).map_err(|_| Error::invalid("outputs"))?,
                encodings: StorageEncoding::pack(&[StorageEncoding::F32, encoding])?,
            };
            let dispatch = Dispatch::new(Pipeline::Linear, &args.words(), outputs)?
                .with_columns(outputs)
                .with_matrix(Pipeline::LinearMatrix(encoding))?;
            let actual = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, rows, 0)?;
            for row in 0..rows {
                for column in 0..outputs {
                    let terms = (0..inputs).map(|k| {
                        f64::from(x[row * inputs + k]) * f64::from(weights[column * inputs + k])
                    });
                    let expected: f64 = terms.clone().sum();
                    let scale: f64 = terms.map(f64::abs).sum();
                    let got = f64::from(actual[row * outputs + column]);
                    assert!(
                        (got - expected).abs() <= 1e-5 * scale.max(1.0),
                        "{encoding:?} row {row} column {column}: {got} vs {expected}"
                    );
                }
            }
        }
        Ok(())
    })
}

/// MLX-style affine weights: random codes, small random scales and biases (F32, little-endian).
fn affine_weights(
    format: AffineFormat,
    rows: usize,
    columns: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut state = 0x2545_F491u32;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state
    };
    let codes = (0..rows * columns * format.bits() as usize / 8)
        .map(|_| next().to_le_bytes()[3])
        .collect();
    let groups = rows * columns / format.group() as usize;
    let mut float = |offset: f32| -> Vec<u8> {
        (0..groups)
            .flat_map(|_| {
                let unit = f32::from(u16::try_from(next() >> 20).unwrap_or_default()) / 4096.0;
                unit.mul_add(0.02, offset).to_le_bytes()
            })
            .collect()
    };
    let scales = float(0.001);
    let biases = float(-0.01);
    (codes, scales, biases)
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect()
}

#[test]
fn affine_projections_and_embeddings_match_the_mlx_reference() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let (inputs, outputs, rows) = (512usize, 13usize, 37usize);
        let x = values(rows * inputs, 11)?;
        let input = gpu.upload(&x)?;
        for format in AffineFormat::ALL {
            let (codes, scales, biases) = affine_weights(format, outputs, inputs);
            let mut weights = vec![0.0f32; outputs * inputs];
            dequantize_affine(
                format,
                &codes,
                &floats_of(&scales),
                &floats_of(&biases),
                inputs,
                &mut weights,
            )?;
            let blocks = pack_affine(format, &codes, &scales, &biases)?;
            let matrix = gpu.allocate_bytes(blocks.len() as u64)?;
            MetalDevice::write_bytes_idle(&matrix, 0, &blocks)?;
            let encoding = StorageEncoding::Affine(format);
            let args = LinearArgs {
                inputs: u32::try_from(inputs).map_err(|_| Error::invalid("inputs"))?,
                outputs: u32::try_from(outputs).map_err(|_| Error::invalid("outputs"))?,
                encodings: StorageEncoding::pack(&[StorageEncoding::F32, encoding])?,
            };
            let per_group = usize::try_from(GEMV_SIMDGROUPS * GEMV_OUTPUTS)
                .map_err(|_| Error::invalid("group"))?;
            let dispatch = Dispatch::grouped(
                Pipeline::LinearBlocks(encoding),
                &args.words(),
                outputs.div_ceil(per_group),
                GEMV_SIMDGROUPS * SIMD_LANES,
            )?
            .with_columns(outputs)
            .with_matrix(Pipeline::LinearMatrix(encoding))?;
            let label = format.label();
            let check = |actual: &[f32], row: usize, first: usize| {
                for (column, got) in actual.iter().enumerate() {
                    let terms = (0..inputs).map(|k| {
                        f64::from(x[(first + row) * inputs + k])
                            * f64::from(weights[column * inputs + k])
                    });
                    let expected: f64 = terms.clone().sum();
                    let scale: f64 = terms.map(f64::abs).sum();
                    assert!(
                        (f64::from(*got) - expected).abs() <= 1e-5 * scale.max(1.0),
                        "{label} row {} column {column}: {got} vs {expected}",
                        first + row
                    );
                }
            };
            let few = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, 5, 0)?;
            for row in 0..5 {
                let single = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, 1, row)?;
                assert_eq!(
                    single,
                    few[row * outputs..][..outputs],
                    "{label} row {row}: decode differs"
                );
                check(&single, 0, row);
            }
            // 37 rows run on the matrix units.
            let many = grouped_projection(&gpu, &dispatch, &input, &matrix, outputs, rows, 0)?;
            for row in 0..rows {
                check(&many[row * outputs..][..outputs], row, 0);
            }
            let tokens = [3u32, 0, 12];
            let gathered = grouped_gather(&gpu, encoding, &matrix, inputs, &tokens)?;
            for (index, token) in tokens.iter().enumerate() {
                let token = *token as usize;
                assert_eq!(
                    gathered[index * inputs..][..inputs],
                    weights[token * inputs..][..inputs],
                    "{label} embedding row {token}"
                );
            }
        }
        Ok(())
    })
}

fn check_routing(
    gpu: &MetalDevice,
    (input, bias_buffer, dummy): (&Buffer, &Buffer, &Buffer),
    scores: &[f32],
    bias: &[f32],
    scoring: infer_ir::RouteScoring,
    (experts, active, normalize): (usize, usize, bool),
) -> Result<()> {
    let sigmoid = matches!(scoring, infer_ir::RouteScoring::Sigmoid { .. });
    let args = MoeRouteArgs {
        experts: u32::try_from(experts).map_err(|_| Error::invalid("experts"))?,
        active: u32::try_from(active).map_err(|_| Error::invalid("active"))?,
        normalize: u32::from(normalize),
        sigmoid: u32::from(sigmoid),
        scale: match scoring {
            infer_ir::RouteScoring::Sigmoid { scale } => scale,
            infer_ir::RouteScoring::Softmax => 1.0,
        },
        encodings: 0,
    };
    let output = gpu.zeros(2 * 2 * active)?;
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    gpu.encode(
        encoder,
        &Dispatch::grouped(Pipeline::MoeRoute, &args.words(), 1, SIMD_LANES)?,
        &bindings(&[input, bias_buffer], &output, dummy, dummy),
        RowSpan {
            rows: 2,
            first_row: 0,
            runs: 1,
        },
    )?;
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    let actual = MetalDevice::read_idle(&output, 2 * 2 * active)?;
    for (row, scores) in scores.chunks_exact(experts).enumerate() {
        let op = infer_ir::TensorOp::MoeRoute {
            experts,
            active,
            normalize,
            scoring,
        };
        let inputs: Vec<&[f32]> = if sigmoid {
            vec![scores, bias]
        } else {
            vec![scores]
        };
        let expected = reference_operation(&op, &inputs, None, 0, 0)?.remove(0);
        let got = &actual[row * 2 * active..][..2 * active];
        assert_eq!(
            got[..active],
            expected[..active],
            "{scoring:?} row {row} ids (active {active})"
        );
        for (g, e) in got[active..].iter().zip(&expected[active..]) {
            assert!(
                (g - e).abs() <= 1e-5,
                "{scoring:?} row {row} weight {g} vs {e}"
            );
        }
    }
    Ok(())
}

#[test]
fn moe_routing_matches_the_reference_including_ties() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        let experts = 8usize;
        // Row 0 ties experts 2, 5 and 6 for first place; row 1 ties the runners-up.
        let scores: Vec<f32> = vec![
            0.1, -0.4, 1.5, 0.2, 0.0, 1.5, 1.5, -1.0, //
            2.0, 0.7, -0.3, 0.7, 0.7, -2.0, 0.1, 0.3,
        ];
        let input = gpu.upload(&scores)?;
        // Sigmoid scoring chooses by sigmoid + bias; experts 2 and 5 still tie on row 0.
        let bias = [0.0f32, 0.3, 0.05, -0.2, 0.0, 0.05, -0.1, 0.4];
        let bias_buffer = gpu.upload(&bias)?;
        let scorings = [
            infer_ir::RouteScoring::Softmax,
            infer_ir::RouteScoring::Sigmoid { scale: 2.5 },
        ];
        for scoring in scorings {
            for (active, normalize) in [(3usize, true), (3, false), (1, true), (8, false)] {
                check_routing(
                    &gpu,
                    (&input, &bias_buffer, &dummy),
                    &scores,
                    &bias,
                    scoring,
                    (experts, active, normalize),
                )?;
            }
        }
        Ok(())
    })
}

#[test]
fn moe_routing_spreads_many_experts_across_lanes_with_ties() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        let dummy = gpu.zeros(1)?;
        // 128 experts over 32 lanes; scores repeat with period 17, so each value is shared by
        // experts on different lanes and the (value desc, id asc) order decides every round.
        let experts = 128usize;
        let level = |index: usize, period: usize| {
            f32::from(u8::try_from(index * 37 % period).unwrap_or(0)).mul_add(0.25, -2.0)
        };
        let scores: Vec<f32> = (0..2 * experts).map(|i| level(i, 17)).collect();
        let bias: Vec<f32> = (0..experts).map(|i| level(i, 5) * 0.125).collect();
        let input = gpu.upload(&scores)?;
        let bias_buffer = gpu.upload(&bias)?;
        for scoring in [
            infer_ir::RouteScoring::Softmax,
            infer_ir::RouteScoring::Sigmoid { scale: 8.0 },
        ] {
            for (active, normalize) in [(8usize, true), (8, false), (33, true)] {
                check_routing(
                    &gpu,
                    (&input, &bias_buffer, &dummy),
                    &scores,
                    &bias,
                    scoring,
                    (experts, active, normalize),
                )?;
            }
        }
        Ok(())
    })
}

/// The greedy readout of row 1 of `rows` (two rows of `vocab` values) into slot 3.
fn greedy_readout(gpu: &MetalDevice, rows: &[f32], vocab: usize) -> Result<(u32, bool)> {
    let input = gpu.upload(rows)?;
    let output = gpu.zeros(GREEDY_WORDS * 4)?;
    let dummy = gpu.zeros(1)?;
    let args = GreedyTokenArgs {
        vocab: u32::try_from(vocab).map_err(|_| Error::invalid("vocab"))?,
        slot: 3,
    };
    let command = gpu.queue.new_command_buffer();
    let encoder = command.new_compute_command_encoder();
    gpu.encode(
        encoder,
        &Dispatch::grouped(
            Pipeline::GreedyToken,
            &args.words(),
            1,
            MAX_SIMDGROUPS * SIMD_LANES,
        )?,
        &bindings(&[&input], &output, &dummy, &dummy),
        RowSpan {
            rows: 1,
            first_row: 1,
            runs: 1,
        },
    )?;
    encoder.end_encoding();
    command.commit();
    command.wait_until_completed();
    let words = MetalDevice::read_idle(&output, GREEDY_WORDS * 4)?;
    Ok((words[6].to_bits(), words[7].to_bits() == 1.0f32.to_bits()))
}

#[test]
fn greedy_readout_takes_the_first_total_order_maximum_and_flags_non_finite_rows() -> Result<()> {
    if Device::system_default().is_none() {
        return Ok(());
    }
    autoreleasepool(|| {
        let gpu = MetalDevice::open()?;
        // The independent reference: the first index whose value is greatest by `total_cmp`.
        let reference = |row: &[f32]| {
            row.iter().enumerate().fold(0, |best, (index, value)| {
                if value.total_cmp(&row[best]).is_gt() {
                    index
                } else {
                    best
                }
            })
        };
        for vocab in [1usize, 7, 1000, 201_024] {
            let level = |index: usize| {
                f32::from(u8::try_from(index * 7919 % 251).unwrap_or(0)).mul_add(-0.5, 3.0)
            };
            let mut cases: Vec<Vec<f32>> = vec![(0..vocab).map(level).collect()];
            // Every value equal except a tie for the maximum at two late positions.
            let mut ties = vec![-4.0f32; vocab];
            ties[vocab - 1] = 2.0;
            ties[vocab / 2] = 2.0;
            cases.push(ties);
            // +0 is above -0 in total order even though they compare equal.
            let mut zeros = vec![-1.0f32; vocab];
            zeros[0] = -0.0;
            zeros[vocab - 1] = 0.0;
            cases.push(zeros);
            for row in cases {
                let rows: Vec<f32> = vec![9.0f32; vocab]
                    .into_iter()
                    .chain(row.iter().copied())
                    .collect();
                let (token, finite) = greedy_readout(&gpu, &rows, vocab)?;
                assert!(finite, "vocab {vocab}");
                assert_eq!(token as usize, reference(&row), "vocab {vocab}");
            }
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut row: Vec<f32> = (0..vocab).map(level).collect();
                row[vocab / 3] = bad;
                let rows: Vec<f32> = vec![0.0f32; vocab].into_iter().chain(row).collect();
                assert!(
                    !greedy_readout(&gpu, &rows, vocab)?.1,
                    "{bad} in vocab {vocab}"
                );
            }
        }
        Ok(())
    })
}
