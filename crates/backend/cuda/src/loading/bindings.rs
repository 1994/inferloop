use super::experts;
use super::head_padding::{HeadPadding, rotary_frequencies};
use super::kv_scales;
use super::{Draft, LoadOptions, floats, phase};
use crate::constants::FUSED_VERIFY_LANES;
use crate::constants::GIB;
use crate::constants::MAX_PREFILL_LANES;
use crate::device::DeviceProfile;
use crate::mlp::ProjectionWeight;
use crate::resident::capture_ple::MAX_PLE_STAGING_ROWS;
use crate::resident::exact_lm_head::ExactLmHeadIndex;
use crate::resident::narrow_kv::NarrowElement;
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::tuning::select_tiling;
use crate::tuning::{TilingSource, TuningReport, resolve_table, shipped_table, table_path};
use crate::{
    device::CudaDevice,
    resident::{FusionWeights, ProgramWeights, PromptScratchRegistry},
};
use infer_core::{Error, OpId, Result, TensorId};
use infer_cuda_kernels::runtime::bf16;
use infer_ir::{DataflowGraph, KvCacheEncoding, TensorOp, TensorStorage};
use infer_model_input::mrope::axes as mrope_axes;
use infer_models::{QuantizedPackage, TensorDtype, WeightSource};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Read budget for one BF16 embedding tensor.
const MAX_EMBEDDING_READ_BYTES: u64 = 4 * GIB as u64;

pub(super) fn load(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    options: &LoadOptions,
    padding: &HeadPadding,
) -> Result<(ProgramWeights, Option<Draft>, TuningReport)> {
    let path = table_path();
    let mut tuning = TuningReport::default();
    let table = match resolve_table(path.as_deref()) {
        Ok(table) => table,
        Err(error) => {
            tuning.fallback.push(format!("tuning cache: {error}"));
            tracing::warn!(target: "infer::tuning", %error, "invalid tuning cache; using conservative fallback");
            None
        }
    };
    let shipped = shipped_table()?;
    let tuning_source = TilingSource {
        local: table.as_deref(),
        shipped: Some(shipped),
        path,
        autotune: options.autotune,
    };
    let mut weights = empty_weights(device, options);
    let weights_phase = phase::Phase::start(
        "weights",
        format!("binding {} checkpoint weights", package.weights.len()),
    );
    bind_tensors(
        device,
        profile,
        package,
        &tuning_source,
        &mut tuning,
        &mut weights,
        padding,
    )
    .map_err(|e| weights_phase.fail(&e))?;
    weights_phase.finish();
    weights.exact_lm_head = ExactLmHeadIndex::try_build(device, &package.graph, &weights)?;
    add_rope(
        device,
        &package.graph,
        &mut weights,
        &package.imported.model.position,
        &padding.rotary,
    )?;
    match options.kv_cache {
        Some(KvCacheEncoding::Fp8E4m3) => {
            let kv_phase = phase::Phase::start("kv_scales", "uploading KV scales");
            weights.kv_scales = kv_scales::load(package).map_err(|e| kv_phase.fail(&e))?;
            kv_phase.finish();
        }
        Some(KvCacheEncoding::F16) => {
            // Half precision needs no calibration: every attention state reads unit scales.
            weights.kv_scales = unit_kv_scales(&package.graph);
            weights.kv_element = NarrowElement::F16;
        }
        Some(KvCacheEncoding::F32) | None => {}
    }
    let draft = if options.mtp_depth > 0 {
        let draft_phase = phase::Phase::start("draft", "binding the MTP draft head");
        let draft = draft(
            device,
            profile,
            package,
            &weights,
            &tuning_source,
            &mut tuning,
        )
        .map_err(|e| draft_phase.fail(&e))?;
        draft_phase.finish();
        Some(draft)
    } else {
        None
    };
    Ok((weights, draft, tuning))
}

/// Weights with their graph-independent fields set; graph tensors are bound by [`bind_tensors`].
pub(super) fn empty_weights(device: &CudaDevice, options: &LoadOptions) -> ProgramWeights {
    ProgramWeights {
        kernels: device.kernels(),
        autotune: options.autotune,
        resident_tuning: Arc::new(ResidentTuningSession::default()),
        batch_width: options.verification_width.max(
            if options.prefill_width == FUSED_VERIFY_LANES {
                FUSED_VERIFY_LANES
            } else {
                0
            },
        ),
        prefill_width: options.prefill_width,
        narrow_prefill_width: 0,
        kv_scales: BTreeMap::new(),
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        fusion: None,
        attention_profile: options.attention_profile,
        recurrent_profile: options.recurrent_profile,
        fp8_inputs: BTreeSet::new(),
        chunked_recurrent: options.chunked_recurrent,
        input_scales: BTreeMap::new(),
        projections: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        mrope: false,
        prompt_scratch: PromptScratchRegistry::default(),
    }
}

/// Bind every graph weight: projections choose a tile, embeddings and constants get uploaded.
fn allocate_ple_staging(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &mut ProgramWeights,
) -> Result<()> {
    if let Some(width) = graph.nodes.iter().find_map(|node| match node.op {
        TensorOp::PleEmbed { width } => Some(width),
        _ => None,
    }) {
        let elements = MAX_PLE_STAGING_ROWS
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("PLE staging buffer overflow"))?;
        weights.ple_staging = Some(device.runtime().zeros(elements)?);
    }
    Ok(())
}

fn graph_input_set(
    graph: &DataflowGraph,
    predicate: impl Fn(&TensorOp) -> bool,
    slot: usize,
) -> BTreeSet<TensorId> {
    graph
        .nodes
        .iter()
        .filter(|n| predicate(&n.op))
        .map(|n| n.inputs[slot])
        .collect()
}

fn grouped_norm_offsets(graph: &DataflowGraph) -> BTreeMap<TensorId, f32> {
    graph
        .nodes
        .iter()
        .filter_map(|n| match n.op {
            TensorOp::GroupedRmsNorm { offset, .. } if offset != 0.0 => {
                n.inputs.get(1).map(|&id| (id, offset))
            }
            _ => None,
        })
        .collect()
}

fn bind_tensors(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    tuning_source: &TilingSource<'_>,
    tuning: &mut TuningReport,
    weights: &mut ProgramWeights,
    padding: &HeadPadding,
) -> Result<()> {
    let (banks, bank_ids) = experts::load(device, package)?;
    weights.expert_banks = banks;
    allocate_ple_staging(device, &package.graph, weights)?;
    let projections = graph_input_set(&package.graph, |op| *op == TensorOp::Linear, 1);
    let embeddings = graph_input_set(&package.graph, |op| *op == TensorOp::Embedding, 0);
    let grouped_norm_offsets = grouped_norm_offsets(&package.graph);
    let total = package
        .graph
        .tensors
        .iter()
        .filter(|tensor| matches!(tensor.storage, TensorStorage::Weight { .. }))
        .count();
    let mut done = 0;
    for tensor in package.graph.tensors.clone() {
        let TensorStorage::Weight { slot } = tensor.storage else {
            continue;
        };
        if bank_ids.contains(&tensor.id) {
            continue;
        }
        let source = package
            .weights
            .get(&slot)
            .ok_or_else(|| Error::invalid("missing graph weight"))?
            .clone();
        let pad = padding.weights.get(&tensor.id);
        if projections.contains(&tensor.id) {
            let projection = match pad {
                Some(pad) => {
                    ProjectionWeight::load_padded(device, package, &source, pad, &tensor.shape)?
                }
                None => ProjectionWeight::load(device, package, &source)?,
            };
            bind_activation(package, &source, weights, tensor.id)?;
            let tiling = select_tiling(device, &projection, profile, tuning_source, tuning)?;
            weights.tiling.insert(tensor.id, tiling);
            // A tied output projection shares its storage with the input embedding, so the very
            // same weight must also be reachable by the embedding lookup.
            if embeddings.contains(&tensor.id) {
                if let Some(shared) = projection.dense() {
                    weights
                        .embeddings
                        .insert(tensor.id, shared.allocation().clone());
                } else {
                    let values = package
                        .decoded(&source.data().name)?
                        .ok_or_else(|| Error::unsupported("tied grouped-int embedding"))?;
                    let values = values.into_iter().map(bf16::from_f32).collect();
                    weights
                        .embeddings
                        .insert(tensor.id, device.runtime().upload(values)?);
                }
            }
            weights.projections.insert(tensor.id, projection);
        } else if embeddings.contains(&tensor.id) {
            let values = embedding_rows(package, source.data())?;
            weights
                .embeddings
                .insert(tensor.id, device.runtime().upload(values)?);
        } else {
            let mut values = floats(package, source.data())?;
            if let Some(pad) = pad {
                values = pad.gain(&values)?;
            }
            if let Some(&offset) = grouped_norm_offsets.get(&tensor.id) {
                for value in &mut values {
                    *value += offset;
                }
            }
            weights
                .constants
                .insert(tensor.id, device.runtime().upload(values)?);
        }
        done += 1;
        tracing::debug!(
            target: "infer::load",
            done,
            total,
            bytes = source.data().bytes,
            item = source.data().name.as_str(),
            "weight bound"
        );
    }
    Ok(())
}

/// Lower the single attention block of the MTP head into a standalone draft graph.
fn draft(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    target: &ProgramWeights,
    source: &TilingSource<'_>,
    report: &mut TuningReport,
) -> Result<Draft> {
    // The draft head's prefix, depth and fusion slots come from the model provider.
    if matches!(
        package.imported.model.feed_forward,
        infer_ir::FeedForward::Moe { .. }
    ) {
        return Err(Error::unsupported(
            "MoE MTP draft binding is not yet implemented",
        ));
    }
    let plan = package
        .imported
        .speculation
        .clone()
        .ok_or_else(|| Error::unsupported("MTP draft head is not declared"))?;
    if plan.layers != 1 {
        return Err(Error::unsupported("MTP requires exactly one MTP layer"));
    }
    let (block, graph) = package.provider.draft_graph(&package.imported.model)?;
    let mut weights = draft_weights(device, profile, package, target, &graph, source, report)?;
    add_rope(
        device,
        &graph,
        &mut weights,
        &block.position,
        &BTreeMap::new(),
    )?;
    Ok(Draft { graph, weights })
}

/// Load one draft projection. BF16 draft projections are re-encoded as FP8 channels with
/// per-token activations, which halves the bytes each proposal step streams; the target still
/// verifies every token.
fn draft_projection(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    source: &infer_models::DeviceWeight,
    weights: &mut ProgramWeights,
    id: TensorId,
) -> Result<ProjectionWeight> {
    let projection = if source.encoding() == infer_models::WeightEncoding::Float {
        weights.fp8_inputs.insert(id);
        let values = floats(package, source.data())?;
        ProjectionWeight::quantize_fp8(device, &values, &source.shape())?
    } else {
        ProjectionWeight::load(device, package, source)?
    };
    bind_activation(package, source, weights, id)?;
    Ok(projection)
}

/// Draft KV in FP8 with unit scales, as vLLM caches the uncalibrated MTP layer: decode attention
/// then reads a quarter of the F32 bytes. The draft only proposes, so greedy target outputs keep
/// the target's numerics.
fn draft_kv_scales(graph: &DataflowGraph) -> BTreeMap<TensorId, [f32; 2]> {
    unit_kv_scales(graph)
}

/// Unit scales for every attention state of `graph`.
fn unit_kv_scales(graph: &DataflowGraph) -> BTreeMap<TensorId, [f32; 2]> {
    graph
        .nodes
        .iter()
        .filter(|node| matches!(node.op, TensorOp::Attention { .. }))
        .filter_map(|node| node.states.first().map(|&state| (state, [1.0, 1.0])))
        .collect()
}

/// Bind draft weights, sharing the target embedding and vocabulary projection by slot.
fn linear_weights(graph: &DataflowGraph) -> BTreeSet<TensorId> {
    graph
        .nodes
        .iter()
        .filter(|n| n.op == TensorOp::Linear)
        .map(|n| n.inputs[1])
        .collect()
}

fn draft_weights(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    target: &ProgramWeights,
    graph: &DataflowGraph,
    tiling_source: &TilingSource<'_>,
    report: &mut TuningReport,
) -> Result<ProgramWeights> {
    let plan = package
        .imported
        .speculation
        .clone()
        .ok_or_else(|| Error::unsupported("MTP draft head is not declared"))?;
    let linear_inputs = linear_weights(graph);
    let mut weights = ProgramWeights {
        kernels: Arc::clone(&target.kernels),
        autotune: target.autotune,
        resident_tuning: Arc::clone(&target.resident_tuning),
        // The draft captures the widest prompt graph so priming runs one pass per chunk instead
        // of one single-token pass per prompt token; a 32-lane graph turned a 511-token prompt
        // into sixteen replays. It has no verify batch: the target verifies, the draft only
        // proposes.
        batch_width: 0,
        prefill_width: MAX_PREFILL_LANES,
        narrow_prefill_width: 0,
        kv_scales: draft_kv_scales(graph),
        kv_element: NarrowElement::default(),
        tiling: BTreeMap::new(),
        fusion: Some(draft_fusion(
            device,
            profile,
            package,
            tiling_source,
            &plan,
            report,
        )?),
        // The proposal program keeps its existing BF16 behavior; the target profile only
        // changes target prefill eligibility.
        attention_profile: target.attention_profile,
        // The draft keeps F32 states: the profile measures the target's storage alone.
        recurrent_profile: crate::RecurrentProfile::F32,
        fp8_inputs: BTreeSet::new(),
        // The draft proposes for the same sequence, so it follows the target's recurrence policy.
        chunked_recurrent: target.chunked_recurrent,
        input_scales: BTreeMap::new(),
        projections: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        mrope: false,
        prompt_scratch: PromptScratchRegistry::default(),
    };
    for tensor in &graph.tensors {
        let TensorStorage::Weight { slot } = &tensor.storage else {
            continue;
        };
        if slot == "embed_tokens.weight" {
            let id = weight_id(&package.graph, slot)?;
            let embedding = target
                .embeddings
                .get(&id)
                .cloned()
                .ok_or_else(|| Error::invalid("missing MTP target embedding"))?;
            weights.embeddings.insert(tensor.id, embedding);
            // A tied head reads the embedding as its output projection too.
            if linear_inputs.contains(&tensor.id) {
                share_projection(target, id, tensor.id, &mut weights)?;
            }
            continue;
        }
        if slot == "lm_head.weight" {
            let id = weight_id(&package.graph, slot)?;
            share_projection(target, id, tensor.id, &mut weights)?;
            continue;
        }
        let source = package
            .mtp
            .get(&format!("{}{slot}", plan.prefix))
            .cloned()
            .ok_or_else(|| Error::invalid("missing MTP binding"))?;
        if source.shape() != tensor.shape {
            return Err(Error::invalid("MTP weight shapes"));
        }
        if linear_inputs.contains(&tensor.id) {
            let projection = draft_projection(device, package, &source, &mut weights, tensor.id)?;
            weights.tiling.insert(
                tensor.id,
                select_tiling(device, &projection, profile, tiling_source, report)?,
            );
            weights.projections.insert(tensor.id, projection);
        } else {
            let values = floats(package, source.data())?;
            weights
                .constants
                .insert(tensor.id, device.runtime().upload(values)?);
        }
    }
    Ok(weights)
}

/// Bind draft tensor `draft` to the target's projection `target_id`, with its tiling and input
/// quantization, so the draft reads the very same device weight.
fn share_projection(
    target: &ProgramWeights,
    target_id: TensorId,
    draft: TensorId,
    weights: &mut ProgramWeights,
) -> Result<()> {
    let projection = target
        .projections
        .get(&target_id)
        .cloned()
        .ok_or_else(|| Error::invalid("missing MTP target projection"))?;
    let tiling = target
        .tiling
        .get(&target_id)
        .copied()
        .ok_or_else(|| Error::invalid("missing MTP target tiling"))?;
    weights.projections.insert(draft, projection);
    if target.fp8_inputs.contains(&target_id) {
        weights.fp8_inputs.insert(draft);
    }
    if let Some(scale) = target.input_scales.get(&target_id) {
        weights.input_scales.insert(draft, *scale);
    }
    weights.tiling.insert(draft, tiling);
    Ok(())
}

/// Load the MTP fusion projection and its two input normalization vectors.
fn draft_fusion(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    tiling_source: &TilingSource<'_>,
    plan: &infer_spi::DraftHead,
    report: &mut TuningReport,
) -> Result<FusionWeights> {
    let fusion = plan
        .fusion
        .as_ref()
        .ok_or_else(|| Error::unsupported("MTP fusion projection is not declared"))?;
    let fc = package
        .mtp
        .get(&format!("{}{}", plan.prefix, fusion.projection))
        .cloned()
        .ok_or_else(|| Error::invalid("missing MTP fusion weight"))?;
    let embedding_norm = package
        .mtp
        .get(&format!("{}{}", plan.prefix, fusion.norms[0]))
        .cloned()
        .ok_or_else(|| Error::invalid("missing MTP fusion weight"))?;
    let hidden_norm = package
        .mtp
        .get(&format!("{}{}", plan.prefix, fusion.norms[1]))
        .cloned()
        .ok_or_else(|| Error::invalid("missing MTP fusion weight"))?;
    let hidden = package.imported.model.hidden_size;
    if fc.shape() != [hidden, hidden * 2]
        || embedding_norm.shape() != [hidden]
        || hidden_norm.shape() != [hidden]
    {
        return Err(Error::invalid("MTP fusion weight shapes"));
    }
    let fc = ProjectionWeight::load(device, package, &fc)?;
    // The fusion projection is tuned exactly like the target's own projections.
    let tiling = select_tiling(device, &fc, profile, tiling_source, report)?;
    let mut norms = floats(package, embedding_norm.data())?;
    norms.extend_from_slice(&floats(package, hidden_norm.data())?);
    Ok(FusionWeights {
        projection: fc,
        tiling,
        norms: device.runtime().upload(norms)?,
        epsilon: package.imported.model.norm_epsilon,
        offset: package.imported.model.norm_weight_offset,
    })
}

fn weight_id(graph: &DataflowGraph, slot: &str) -> Result<TensorId> {
    graph
        .tensors
        .iter()
        .find_map(|spec| match &spec.storage {
            TensorStorage::Weight { slot: name } if name == slot => Some(spec.id),
            _ => None,
        })
        .ok_or_else(|| Error::invalid("missing MTP target weight"))
}

fn add_rope(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &mut ProgramWeights,
    position: &infer_ir::PositionSpec,
    padded: &BTreeMap<OpId, usize>,
) -> Result<()> {
    weights.mrope = !position.multimodal_sections().is_empty();
    for node in &graph.nodes {
        if let TensorOp::Rope {
            rotary_dim, theta, ..
        } = node.op
        {
            let rotary = position
                .rotary()
                .ok_or_else(|| Error::invalid("RoPE node in a model without rotary positions"))?;
            let half = rotary_dim / 2;
            let real = padded.get(&node.id).copied().unwrap_or(rotary_dim);
            let frequencies = rotary_frequencies(half, real, theta);
            let axes = mrope_axes(rotary, half)?;
            weights
                .rope_axes
                .insert(node.id, device.runtime().upload(axes)?);
            weights
                .rope_frequencies
                .insert(node.id, device.runtime().upload(frequencies)?);
        }
    }
    Ok(())
}

/// Bind checkpoint activation encoding separately from weight storage and runtime buffers.
fn bind_activation(
    package: &mut QuantizedPackage,
    source: &infer_models::DeviceWeight,
    weights: &mut ProgramWeights,
    id: TensorId,
) -> Result<()> {
    if source.token_input() {
        weights.fp8_inputs.insert(id);
    }
    if source.encoding() == infer_models::WeightEncoding::Nvfp4
        && let Some(scale) = source.input_global_scale()
    {
        let values = floats(package, scale)?;
        let [value] = values.as_slice() else {
            return Err(Error::invalid("input global scale must be scalar"));
        };
        if !value.is_finite() || *value <= 0.0 {
            return Err(Error::invalid("invalid activation scale"));
        }
        weights.input_scales.insert(id, *value);
    }
    Ok(())
}

/// An embedding table as BF16 rows: BF16 as stored, other floats converted, and a quantized GGUF
/// table decoded, keeping the leading rows its view binds.
fn embedding_rows(package: &mut QuantizedPackage, data: &WeightSource) -> Result<Vec<bf16>> {
    if data.dtype == TensorDtype::BF16 {
        let bytes = package.read(data, MAX_EMBEDDING_READ_BYTES)?;
        return Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
            .collect());
    }
    if data.dtype.is_host_float() {
        return Ok(floats(package, data)?
            .into_iter()
            .map(bf16::from_f32)
            .collect());
    }
    if data
        .view
        .as_ref()
        .is_some_and(|view| view.element_offset != 0)
    {
        return Err(Error::unsupported(
            "quantized embedding view past the first row",
        ));
    }
    let elements = data
        .shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| Error::invalid("embedding shape overflow"))?;
    let mut values = package
        .decoded(&data.name)?
        .ok_or_else(|| Error::unsupported("CUDA embedding of a quantized safetensors table"))?;
    if values.len() < elements {
        return Err(Error::invalid("decoded embedding shorter than its view"));
    }
    values.truncate(elements);
    Ok(values.into_iter().map(bf16::from_f32).collect())
}
