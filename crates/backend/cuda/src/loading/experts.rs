//! Bind expert banks once; kernels read only the selected matrices.
use super::phase::LoadProgress;
use super::staging::{WeightStager, drain_on_err, visit_source_bytes};
use super::weights::nvfp4_factor;
use crate::constants::{F32_BYTES, FP8_BLOCK_COLUMNS, GIB};
use crate::device::{ColdPath, CudaDevice};
use crate::kernel_source::runtime::{Allocation, bf16, f8e4m3fn};
use crate::mlp::{Matrix, ProjectionWeight};
use crate::resident::weights::experts::{ExpertBank, ExpertStorage};
use crate::stored_weights::floats;
use infer_core::{Error, Fault, Result, TensorId};
use infer_ir::{GroupedIntFormat, TensorOp, TensorStorage};
use infer_models::{DeviceWeight, QuantizedPackage, TensorDtype, WeightEncoding, WeightSource};
use std::collections::{BTreeMap, BTreeSet};
/// Bytes one expert part's read may stage.
const EXPERT_STAGING: u64 = GIB as u64;
/// Byte width of one BF16 element.
const BF16_BYTES: usize = size_of::<bf16>();

struct ExpertBankSpec {
    key_id: TensorId,
    experts: usize,
    input: usize,
    output: usize,
    parts: Vec<DeviceWeight>,
}

pub(super) fn load(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
) -> Result<(BTreeMap<TensorId, ExpertBank>, BTreeSet<TensorId>)> {
    let (specs, bank_ids) = collect_specs(package)?;
    if specs.is_empty() {
        return Ok((BTreeMap::new(), bank_ids));
    }
    let total_bytes = specs.iter().try_fold(0_u64, |acc, spec| {
        spec.parts
            .iter()
            .try_fold(acc, |sum, part| sum.checked_add(part.data().bytes))
            .ok_or_else(|| Error::invalid("expert bank byte total overflow"))
    })?;
    let mut progress = LoadProgress::start(
        "expert_weights",
        format!("uploading {} expert banks", specs.len()),
        specs.len(),
        total_bytes,
    );
    let banks = load_specs(device, package, stager, &specs, &mut progress)?;
    progress.finish();
    Ok((banks, bank_ids))
}

fn collect_specs(package: &QuantizedPackage) -> Result<(Vec<ExpertBankSpec>, BTreeSet<TensorId>)> {
    let specs_by_id: BTreeMap<_, _> = package
        .graph
        .tensors
        .iter()
        .map(|spec| (spec.id, spec.clone()))
        .collect();
    let mut specs = Vec::new();
    let mut bank_ids = BTreeSet::new();
    for node in &package.graph.nodes {
        let TensorOp::ExpertLinear {
            experts,
            input,
            output,
            ..
        } = node.op
        else {
            continue;
        };
        let mut parts = Vec::with_capacity(experts);
        for id in &node.inputs[2..] {
            let TensorStorage::Weight { slot } = &specs_by_id[id].storage else {
                return Err(Error::invalid("expert weight storage"));
            };
            parts.push(
                package
                    .weights
                    .get(slot)
                    .cloned()
                    .ok_or_else(|| Error::invalid("expert weight binding"))?,
            );
            bank_ids.insert(*id);
        }
        validate_bank_parts(&parts, experts, input, output)?;
        specs.push(ExpertBankSpec {
            key_id: node.inputs[2],
            experts,
            input,
            output,
            parts,
        });
    }
    Ok((specs, bank_ids))
}

fn validate_bank_parts(
    parts: &[DeviceWeight],
    experts: usize,
    input: usize,
    output: usize,
) -> Result<()> {
    if parts.len() != experts || experts == 0 {
        return Err(Error::invalid("expert bank count"));
    }
    let first = &parts[0];
    if parts.iter().any(|part| {
        part.encoding() != first.encoding()
            || part.token_input() != first.token_input()
            || part.nvfp4_input() != first.nvfp4_input()
            || part.shape() != [output, input]
    }) {
        return Err(Error::unsupported("mixed expert bank encodings"));
    }
    Ok(())
}

fn load_specs(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
    specs: &[ExpertBankSpec],
    progress: &mut LoadProgress,
) -> Result<BTreeMap<TensorId, ExpertBank>> {
    let mut banks = BTreeMap::new();
    for spec in specs {
        let first = &spec.parts[0];
        let quantized_inputs = first.token_input() || first.nvfp4_input();
        let rows = spec
            .experts
            .checked_mul(spec.output)
            .ok_or_else(|| Error::invalid("expert bank overflow"))?;
        admit(device, first.encoding(), rows, spec.input)?;
        let projection = match first.encoding() {
            WeightEncoding::Nvfp4Amax | WeightEncoding::Mxfp8 | WeightEncoding::GroupedInt(_) => {
                packed(device, package, stager, &spec.parts, progress)?
            }
            WeightEncoding::Float => load_float_bank(
                device,
                package,
                stager,
                &spec.parts,
                rows,
                spec.input,
                progress,
            )?,
            WeightEncoding::Fp8Channel | WeightEncoding::Fp8Block => fp8(
                device,
                package,
                stager,
                &spec.parts,
                rows,
                spec.input,
                spec.output,
                progress,
            )?,
            WeightEncoding::MlxAffine(_) => {
                return Err(Error::unsupported(
                    "MLX affine expert banks have no CUDA kernel",
                ));
            }
            WeightEncoding::Nvfp4 => {
                return Err(Error::unsupported(
                    "NVFP4 expert activation quantization requires an explicit numerical profile",
                ));
            }
        };
        let bank = ExpertBank {
            projection,
            experts: spec.experts,
            rows: spec.output,
            columns: spec.input,
            quantized_inputs,
        };
        bank.validate(spec.experts, spec.output, spec.input)?;
        banks.insert(spec.key_id, bank);
        progress.mark_item_done();
    }
    Ok(banks)
}

fn load_float_bank(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
    parts: &[DeviceWeight],
    rows: usize,
    input: usize,
    progress: &mut LoadProgress,
) -> Result<ExpertStorage> {
    let elements = rows
        .checked_mul(input)
        .ok_or_else(|| Error::invalid("expert bank overflow"))?;
    if parts
        .iter()
        .all(|part| part.data().dtype == TensorDtype::BF16)
    {
        let expected_bytes = elements
            .checked_mul(BF16_BYTES)
            .ok_or_else(|| Error::invalid("expert bank byte overflow"))?;
        let dst = device.runtime().zeros::<bf16>(elements)?;
        let mut byte_offset = 0usize;
        let upload = (|| -> Result<()> {
            for part in parts {
                visit_source_bytes(package, part.data(), EXPERT_STAGING, |bytes| {
                    stager.write_bf16_bytes(&dst, &mut byte_offset, bytes, &mut |n| {
                        progress.advance_bytes(n);
                    })
                })?;
            }
            if byte_offset != expected_bytes {
                return Err(Error::invariant("expert BF16 byte count mismatch"));
            }
            device.runtime().reap()
        })();
        drain_on_err(device, upload)?;
        return Ok(ExpertStorage::Projection(ProjectionWeight::Dense(
            Matrix::from_allocation(dst, &[rows, input])?,
        )));
    }
    let mut data = Vec::with_capacity(elements);
    for part in parts {
        data.extend(
            floats(package, part.data())?
                .into_iter()
                .map(bf16::from_f32),
        );
        progress.advance_bytes(part.data().bytes);
    }
    Ok(ExpertStorage::Projection(ProjectionWeight::Dense(
        Matrix::upload(device, data, &[rows, input])?,
    )))
}

/// Stream every part's payload sequentially into one contiguous device allocation.
fn upload_concatenated(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
    sources: impl Iterator<Item = Result<WeightSource>>,
    on_chunk: &mut impl FnMut(u64),
) -> Result<Allocation<u8>> {
    let collected: Vec<WeightSource> = sources.collect::<Result<_>>()?;
    let total_bytes = collected.iter().try_fold(0_u64, |acc, source| {
        acc.checked_add(source.bytes)
            .ok_or_else(|| Error::invalid("concatenated expert bank overflow"))
    })?;
    let total_len = usize::try_from(total_bytes)
        .map_err(|_| Error::invalid("concatenated expert bank exceeds address space"))?;
    let dst = device.runtime().zeros::<u8>(total_len)?;
    let mut byte_offset = 0usize;
    let upload = (|| -> Result<()> {
        for source in &collected {
            visit_source_bytes(package, source, EXPERT_STAGING, |bytes| {
                stager.write_bytes(&dst, &mut byte_offset, bytes, on_chunk)
            })?;
        }
        if byte_offset != total_len {
            return Err(Error::invariant("concatenated expert byte count mismatch"));
        }
        device.runtime().reap()
    })();
    drain_on_err(device, upload)?;
    Ok(dst)
}

/// A bank whose packed encoding the expert kernels read as stored.
fn packed(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
    parts: &[DeviceWeight],
    progress: &mut LoadProgress,
) -> Result<ExpertStorage> {
    let runtime = device.runtime();
    let scales = |part: &DeviceWeight| {
        part.scale()
            .cloned()
            .ok_or_else(|| Error::invalid("packed expert scale"))
    };
    let mut ignore_scale_bytes = |_: u64| {};
    match &parts[0] {
        DeviceWeight::Nvfp4Amax { .. } => {
            let factors = nvfp4_amax_factors(package, parts)?;
            let codes = upload_concatenated(
                device,
                package,
                stager,
                parts.iter().map(|p| Ok(p.data().clone())),
                &mut |n| progress.advance_bytes(n),
            )?;
            let scales = drain_on_err(
                device,
                upload_concatenated(
                    device,
                    package,
                    stager,
                    parts.iter().map(scales),
                    &mut ignore_scale_bytes,
                ),
            )?;
            let factors = drain_on_err(device, runtime.upload(factors))?;
            Ok(ExpertStorage::Nvfp4 {
                codes,
                scales,
                factors,
            })
        }
        DeviceWeight::Mxfp8 { .. } => {
            let weight = upload_concatenated(
                device,
                package,
                stager,
                parts.iter().map(|p| Ok(p.data().clone())),
                &mut |n| progress.advance_bytes(n),
            )?;
            let scales = drain_on_err(
                device,
                upload_concatenated(
                    device,
                    package,
                    stager,
                    parts.iter().map(scales),
                    &mut ignore_scale_bytes,
                ),
            )?;
            Ok(ExpertStorage::Mxfp8 { weight, scales })
        }
        DeviceWeight::GroupedInt {
            output_scale: Some(_),
            ..
        } => Err(Error::unsupported(
            "CUDA expert banks with per-expert output scales",
        )),
        DeviceWeight::GroupedInt { format, .. } => match format {
            GroupedIntFormat::Q8_0
            | GroupedIntFormat::Q4K
            | GroupedIntFormat::Q5K
            | GroupedIntFormat::Q6K
            | GroupedIntFormat::Iq4Nl
            | GroupedIntFormat::Iq4Xs => Ok(ExpertStorage::GroupedInt {
                blocks: upload_concatenated(
                    device,
                    package,
                    stager,
                    parts.iter().map(|p| Ok(p.data().clone())),
                    &mut |n| progress.advance_bytes(n),
                )?,
                format: *format,
            }),
            other => Err(Error::unsupported(format!(
                "{} expert banks",
                other.label()
            ))),
        },
        other => Err(Error::unsupported(format!(
            "{:?} expert banks",
            other.encoding()
        ))),
    }
}

fn nvfp4_amax_factors(package: &mut QuantizedPackage, parts: &[DeviceWeight]) -> Result<Vec<f32>> {
    let mut factors = Vec::with_capacity(parts.len());
    for part in parts {
        if !matches!(part, DeviceWeight::Nvfp4Amax { .. }) {
            return Err(Error::invalid("mixed expert bank encodings"));
        }
        factors.push(nvfp4_factor(package, part)?);
    }
    Ok(factors)
}

fn admit(device: &CudaDevice, encoding: WeightEncoding, rows: usize, columns: usize) -> Result<()> {
    let elements = rows
        .checked_mul(columns)
        .ok_or_else(|| Error::invalid("expert bank size overflow"))?;
    let bytes = match encoding {
        WeightEncoding::Float => elements.checked_mul(2),
        WeightEncoding::GroupedInt(format) => {
            let span_len = infer_format::span_bytes(format)?;
            elements
                .div_ceil(infer_ir::GROUPED_INT_SPAN)
                .checked_mul(span_len)
        }
        WeightEncoding::Fp8Channel => rows
            .checked_mul(F32_BYTES)
            .and_then(|s| elements.checked_add(s)),
        WeightEncoding::Fp8Block => rows
            .checked_mul(columns / FP8_BLOCK_COLUMNS)
            .and_then(|n| n.checked_mul(F32_BYTES))
            .and_then(|s| elements.checked_add(s)),
        _ => Some(elements),
    }
    .ok_or_else(|| Error::invalid("expert storage size overflow"))?;
    let available = device
        .memory_info(ColdPath::loading())?
        .0
        .saturating_sub(device.profile()?.device_headroom_bytes());
    if bytes as u64 > available {
        return Err(Error::from_fault(Fault::DeviceMemoryShort {
            what: "the expert bank".to_owned(),
            needed: bytes as u64,
            available,
        }));
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal bank loader receiving device, package, stager, geometry, and progress"
)]
fn fp8(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    stager: &mut WeightStager<'_>,
    parts: &[DeviceWeight],
    rows: usize,
    input: usize,
    output: usize,
    progress: &mut LoadProgress,
) -> Result<ExpertStorage> {
    let encoding = parts[0].encoding();
    let elements = rows
        .checked_mul(input)
        .ok_or_else(|| Error::invalid("expert bank overflow"))?;
    let scale_cols = if encoding == WeightEncoding::Fp8Block {
        input / FP8_BLOCK_COLUMNS
    } else {
        1
    };
    let scale_elems = rows
        .checked_mul(scale_cols)
        .ok_or_else(|| Error::invalid("expert FP8 scale overflow"))?;
    let data = device.runtime().zeros::<f8e4m3fn>(elements)?;
    let mut byte_offset = 0usize;
    let mut scaling = Vec::with_capacity(scale_elems);
    let upload = (|| -> Result<()> {
        for part in parts {
            visit_source_bytes(package, part.data(), 2 * GIB as u64, |bytes| {
                stager.write_bytes(&data, &mut byte_offset, bytes, &mut |n| {
                    progress.advance_bytes(n);
                })
            })?;
            append_fp8_part_scales(package, part, encoding, input, output, &mut scaling)?;
        }
        if byte_offset != elements {
            return Err(Error::invariant("expert FP8 byte count mismatch"));
        }
        device.runtime().reap()
    })();
    drain_on_err(device, upload)?;
    let data = Matrix::from_allocation(data, &[rows, input])?;
    if encoding == WeightEncoding::Fp8Channel {
        let uploaded_scales = drain_on_err(device, device.runtime().upload(scaling))?;
        Ok(ExpertStorage::Projection(ProjectionWeight::Fp8(
            data,
            uploaded_scales,
        )))
    } else {
        let uploaded_scales = drain_on_err(
            device,
            Matrix::upload(device, scaling, &[rows, input / FP8_BLOCK_COLUMNS]),
        )?;
        Ok(ExpertStorage::Projection(ProjectionWeight::Fp8Block(
            data,
            uploaded_scales,
            None,
        )))
    }
}

fn append_fp8_part_scales(
    package: &mut QuantizedPackage,
    part: &DeviceWeight,
    encoding: WeightEncoding,
    input: usize,
    output: usize,
    scaling: &mut Vec<f32>,
) -> Result<()> {
    let scales = floats(
        package,
        part.scale()
            .ok_or_else(|| Error::invalid("expert FP8 scale"))?,
    )?;
    if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return Err(Error::invalid(
            "expert FP8 scales must be finite and positive",
        ));
    }
    if encoding == WeightEncoding::Fp8Block {
        let [block_rows, block_columns] = part
            .block()
            .ok_or_else(|| Error::invalid("expert block scale"))?;
        if block_columns != FP8_BLOCK_COLUMNS
            || block_rows == 0
            || !input.is_multiple_of(block_columns)
        {
            return Err(Error::unsupported(
                "expert FP8 block columns must divide input width in blocks of 128",
            ));
        }
        let blocks = input / block_columns;
        for row in 0..output {
            let start = (row / block_rows) * blocks;
            scaling.extend_from_slice(
                scales
                    .get(start..start + blocks)
                    .ok_or_else(|| Error::invalid("expert FP8 scale bounds"))?,
            );
        }
    } else {
        if scales.len() != output {
            return Err(Error::invalid("expert FP8 channel scales"));
        }
        scaling.extend(scales);
    }
    Ok(())
}
