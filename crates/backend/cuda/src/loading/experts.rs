//! Bind expert banks once; kernels read only the selected matrices.
use super::floats;
use crate::constants::GIB;
/// Bytes one expert part's read may stage.
const EXPERT_STAGING: u64 = GIB as u64;
use crate::mlp::Matrix;
use crate::{
    constants::{F32_BYTES, FP8_BLOCK_COLUMNS},
    device::CudaDevice,
    mlp::ProjectionWeight,
    resident::moe::{ExpertBank, ExpertStorage},
};
use infer_core::{Error, ErrorCode, Result, TensorId};
use infer_cuda_kernels::runtime::bf16;
use infer_cuda_kernels::runtime::f8e4m3fn;
use infer_ir::{GroupedIntFormat, TensorOp, TensorStorage};
use infer_models::{DeviceWeight, QuantizedPackage, WeightEncoding, WeightSource};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn load(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
) -> Result<(BTreeMap<TensorId, ExpertBank>, BTreeSet<TensorId>)> {
    let specs: BTreeMap<_, _> = package
        .graph
        .tensors
        .iter()
        .map(|spec| (spec.id, spec.clone()))
        .collect();
    let nodes = package.graph.nodes.clone();
    let mut banks = BTreeMap::new();
    let mut bank_ids = BTreeSet::new();
    for node in nodes {
        let TensorOp::ExpertLinear {
            experts,
            input,
            output,
            ..
        } = node.op
        else {
            continue;
        };
        let mut parts = Vec::new();
        for id in &node.inputs[2..] {
            let TensorStorage::Weight { slot } = &specs[id].storage else {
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
        if parts.len() != experts || experts == 0 {
            return Err(Error::invalid("expert bank count"));
        }
        let first = &parts[0];
        if parts.iter().any(|part| {
            part.encoding() != first.encoding()
                || part.token_input() != first.token_input()
                || part.shape() != [output, input]
        }) {
            return Err(Error::unsupported("mixed expert bank encodings"));
        }
        let quantized_inputs = first.token_input();
        let rows = experts
            .checked_mul(output)
            .ok_or_else(|| Error::invalid("expert bank overflow"))?;
        admit(device, first.encoding(), rows, input)?;
        let projection = match first.encoding() {
            WeightEncoding::Nvfp4Amax | WeightEncoding::Mxfp8 | WeightEncoding::GroupedInt(_) => {
                packed(device, package, &parts)?
            }
            WeightEncoding::Float => {
                let mut data = Vec::new();
                for part in &parts {
                    data.extend(
                        floats(package, part.data())?
                            .into_iter()
                            .map(bf16::from_f32),
                    );
                }
                ExpertStorage::Projection(ProjectionWeight::Dense(Matrix::upload(
                    device,
                    data,
                    &[rows, input],
                )?))
            }
            WeightEncoding::Fp8Channel | WeightEncoding::Fp8Block => {
                ExpertStorage::Projection(fp8(device, package, &parts, rows, input, output)?)
            }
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
            experts,
            rows: output,
            columns: input,
            quantized_inputs,
        };
        bank.validate(experts, output, input)?;
        banks.insert(node.inputs[2], bank);
    }
    Ok((banks, bank_ids))
}

/// Stored bytes of every part's payload, expert after expert.
fn concatenated(
    package: &mut QuantizedPackage,
    sources: impl Iterator<Item = Result<WeightSource>>,
) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    for source in sources {
        bytes.extend(package.read(&source?, EXPERT_STAGING)?);
    }
    Ok(bytes)
}

/// A bank whose packed encoding the expert kernels read as stored.
fn packed(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    parts: &[DeviceWeight],
) -> Result<ExpertStorage> {
    let runtime = device.runtime();
    let scales = |part: &DeviceWeight| {
        part.scale()
            .cloned()
            .ok_or_else(|| Error::invalid("packed expert scale"))
    };
    match &parts[0] {
        DeviceWeight::Nvfp4Amax { .. } => {
            let mut factors = Vec::with_capacity(parts.len());
            for part in parts {
                let DeviceWeight::Nvfp4Amax {
                    amax, denominator, ..
                } = part
                else {
                    return Err(Error::invalid("mixed expert bank encodings"));
                };
                let amax_values = floats(package, amax)?;
                let Some(&amax_val) = amax_values.first() else {
                    return Err(Error::invalid("NVFP4 expert factor"));
                };
                let factor = match denominator {
                    Some(den) => {
                        let den_values = floats(package, den)?;
                        let Some(&den_val) = den_values.first() else {
                            return Err(Error::invalid("NVFP4 expert denominator"));
                        };
                        amax_val / den_val
                    }
                    None => amax_val,
                };
                factors.push(factor);
            }
            Ok(ExpertStorage::Nvfp4 {
                codes: runtime.upload(concatenated(
                    package,
                    parts.iter().map(|p| Ok(p.data().clone())),
                )?)?,
                scales: runtime.upload(concatenated(package, parts.iter().map(scales))?)?,
                factors: runtime.upload(factors)?,
            })
        }
        DeviceWeight::Mxfp8 { .. } => Ok(ExpertStorage::Mxfp8 {
            weight: runtime.upload(concatenated(
                package,
                parts.iter().map(|p| Ok(p.data().clone())),
            )?)?,
            scales: runtime.upload(concatenated(package, parts.iter().map(scales))?)?,
        }),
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
                blocks: runtime.upload(concatenated(
                    package,
                    parts.iter().map(|p| Ok(p.data().clone())),
                )?)?,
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
        .memory_info()?
        .0
        .saturating_sub(device.profile()?.device_headroom_bytes());
    if bytes as u64 > available {
        return Err(Error::new(
            ErrorCode::Capacity,
            format!("expert bank needs {bytes} bytes, available {available} after device headroom"),
        ));
    }
    Ok(())
}

fn fp8(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    parts: &[DeviceWeight],
    rows: usize,
    input: usize,
    output: usize,
) -> Result<ProjectionWeight> {
    let encoding = parts[0].encoding();
    let mut data = Vec::new();
    let mut scaling = Vec::new();
    for part in parts {
        data.extend(
            package
                .read_view(part.data(), 2 * GIB as u64)?
                .iter()
                .copied()
                .map(f8e4m3fn),
        );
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
    }
    let data = Matrix::upload(device, data, &[rows, input])?;
    if encoding == WeightEncoding::Fp8Channel {
        Ok(ProjectionWeight::Fp8(
            data,
            device.runtime().upload(scaling)?,
        ))
    } else {
        Ok(ProjectionWeight::Fp8Block(
            data,
            Matrix::upload(device, scaling, &[rows, input / FP8_BLOCK_COLUMNS])?,
        ))
    }
}
