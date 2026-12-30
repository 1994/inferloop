use super::experts;
use super::head_padding::{HeadPadding, Pad, rotary_frequencies};
use super::kv_scales;
use super::phase::{self, LoadProgress};
use super::ple::effective_vram_budget;
use super::projection_quantization::Reencoding;
use super::staging::{WeightStager, drain_on_err, visit_source_bytes};
use super::weights::nvfp4_blocks::UNCALIBRATED_INPUT_SCALE;
use super::{Draft, LoadOptions, ProjectionQuantization};
use crate::constants::E2M1_MAX;
use crate::constants::FUSED_VERIFY_LANES;
use crate::constants::GIB;
use crate::constants::MAX_PREFILL_LANES;
use crate::device::ColdPath;
use crate::device::DeviceProfile;
use crate::device::vendor_fp8;
use crate::kernel_source::runtime::{Allocation, bf16};
use crate::mlp::ProjectionWeight;
use crate::resident::capture::ple::ple_staging_rows;
use crate::resident::narrow_kv::NarrowElement;
use crate::resident::weights::exact_lm_head::ExactLmHeadIndex;
use crate::stored_weights::{STAGING, floats};
use crate::tuning::resident_gemm::ResidentTuningSession;
use crate::tuning::select_tiling;
use crate::tuning::{TilingSource, TuningReport, TuningStore, resolve_table, shipped_table};
use crate::{
    device::CudaDevice,
    resident::{
        ActivationDtype, BlockFp8Bf16, FusionWeights, ProgramWeights, PromptBoundary,
        PromptScratchRegistry,
    },
};
use infer_core::{Error, Fault, OpId, Result, TensorId, enter_step};
use infer_ir::{DataflowGraph, KvCacheEncoding, TensorOp, TensorSpec, TensorStorage};
use infer_models::{DeviceWeight, QuantizedPackage, TensorDtype, WeightSource};
use infer_spi::media::mrope::axes as mrope_axes;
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
    let free_before = device.allocatable_memory_bytes(ColdPath::loading())?;
    let path = options.tuning_table.clone();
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
    bind_tensors(
        package,
        &mut BindingTargets {
            device,
            profile,
            tuning_source: &tuning_source,
            tuning: &mut tuning,
            weights: &mut weights,
            padding,
            projections: options.projections,
        },
    )?;
    weights.exact_lm_head =
        ExactLmHeadIndex::try_build(device, &package.graph, &weights, options.memory_budget)?;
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
            weights.kv_scales = fp8_scales(package)?;
            kv_phase.finish();
        }
        Some(encoding @ (KvCacheEncoding::F16 | KvCacheEncoding::Bf16)) => {
            // Half precision needs no calibration: every attention state reads unit scales.
            weights.kv_scales = unit_kv_scales(&package.graph);
            weights.kv_element = if encoding == KvCacheEncoding::Bf16 {
                NarrowElement::Bf16
            } else {
                NarrowElement::F16
            };
        }
        Some(KvCacheEncoding::NvFp4) => {
            let kv_phase = phase::Phase::start("kv_scales", "deriving NVFP4 KV global scales");
            weights.kv_scales = nvfp4_global_scales(package)?;
            weights.kv_element = NarrowElement::NvFp4;
            kv_phase.finish();
        }
        Some(KvCacheEncoding::F32) | None => {}
    }
    weights.activation_dtype = ActivationDtype::resolve(
        &package.graph,
        &weights,
        weights.attention_profile,
        block_fp8_bf16_support(device, &weights),
        options.activation_dtype,
    );
    let draft = if options.mtp_depth > 0 {
        let draft_phase = phase::Phase::start("draft", "binding the MTP draft head");
        let free = device.allocatable_memory_bytes(ColdPath::loading())?;
        let left = effective_vram_budget(
            options.memory_budget,
            free_before.saturating_sub(free),
            0,
            free,
        );
        let draft = draft(
            device,
            profile,
            package,
            (&weights, left),
            &tuning_source,
            &mut tuning,
        )?;
        draft_phase.finish();
        Some(draft)
    } else {
        None
    };
    Ok((weights, draft, tuning))
}

fn block_fp8_bf16_support(device: &CudaDevice, weights: &ProgramWeights) -> BlockFp8Bf16 {
    let has_fp8_block = weights
        .projections
        .values()
        .any(|weight| matches!(weight, ProjectionWeight::Fp8Block(..)));
    if has_fp8_block && vendor_fp8::probe_block_fp8_bf16(device) {
        BlockFp8Bf16::Supported
    } else {
        BlockFp8Bf16::Unsupported
    }
}

/// Weights with their graph-independent fields set; graph tensors are bound by [`bind_tensors`].
pub(super) fn empty_weights(device: &CudaDevice, options: &LoadOptions) -> ProgramWeights {
    ProgramWeights {
        kernels: device.kernels(),
        autotune: options.autotune,
        resident_tuning: Arc::new(ResidentTuningSession::with_store(TuningStore::at(
            options.tuning_table.clone(),
        ))),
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
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        fp8_inputs: BTreeSet::new(),
        chunked_recurrent: options.chunked_recurrent,
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        projections: BTreeMap::new(),
        #[cfg(test)]
        test_formats: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        mrope: false,
        device_timing: options.device_timing.mode,
        graph_profile: options.diagnostics.graph_profile.clone(),
        graph_scope: options.diagnostics.graph_scope,
    }
}

/// Allocate the shared PLE staging rows once the prompt width is resolved: a prompt chunk of
/// `weights.prefill_width` rows stages every row in one upload.
/// # Errors
/// Rejects overflowing sizes and reports allocation failures.
pub(super) fn allocate_ple_staging(
    device: &CudaDevice,
    graph: &DataflowGraph,
    weights: &mut ProgramWeights,
) -> Result<()> {
    let mut widths = graph.nodes.iter().filter_map(|node| match node.op {
        TensorOp::PleEmbed { width } => Some(width),
        _ => None,
    });
    if let Some(width) = widths.next() {
        // One staging buffer serves every embedding node, so they must agree on its rows.
        if widths.any(|other| other != width) {
            return Err(Error::invalid(
                "PLE embedding nodes disagree on their width",
            ));
        }
        let elements = ple_staging_rows(weights.prefill_width)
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

struct BindingTargets<'a> {
    device: &'a CudaDevice,
    profile: &'a DeviceProfile,
    tuning_source: &'a TilingSource<'a>,
    tuning: &'a mut TuningReport,
    weights: &'a mut ProgramWeights,
    padding: &'a HeadPadding,
    projections: ProjectionQuantization,
}

fn non_bank_weight_totals(
    package: &QuantizedPackage,
    bank_ids: &BTreeSet<TensorId>,
) -> Result<(usize, u64)> {
    let mut total = 0usize;
    let mut total_bytes = 0u64;
    for tensor in &package.graph.tensors {
        let TensorStorage::Weight { slot } = &tensor.storage else {
            continue;
        };
        if bank_ids.contains(&tensor.id) {
            continue;
        }
        let source = package
            .weights
            .get(slot)
            .ok_or_else(|| Error::invalid("missing graph weight"))?;
        total += 1;
        total_bytes = total_bytes
            .checked_add(source.data().bytes)
            .ok_or_else(|| Error::invalid("backbone weight byte total overflow"))?;
    }
    Ok((total, total_bytes))
}

/// Bind every graph weight: projections choose a tile, embeddings and constants get uploaded.
fn bind_tensors(package: &mut QuantizedPackage, targets: &mut BindingTargets<'_>) -> Result<()> {
    let mut stager = WeightStager::new(targets.device)?;
    let (banks, bank_ids) = experts::load(targets.device, package, &mut stager)?;
    targets.weights.expert_banks = banks;
    let (total, total_bytes) = non_bank_weight_totals(package, &bank_ids)?;
    let mut progress = LoadProgress::start(
        "weights",
        format!("binding {total} backbone weights"),
        total,
        total_bytes,
    );
    bind_non_bank_tensors(package, targets, &bank_ids, &mut stager, &mut progress)?;
    stager.finish()?;
    progress.finish();
    Ok(())
}

/// How the graph consumes each weight, which decides how it is bound.
struct WeightRoles {
    projections: BTreeSet<TensorId>,
    embeddings: BTreeSet<TensorId>,
    grouped_norm_offsets: BTreeMap<TensorId, f32>,
}

fn bind_non_bank_tensors(
    package: &mut QuantizedPackage,
    targets: &mut BindingTargets<'_>,
    bank_ids: &BTreeSet<TensorId>,
    stager: &mut WeightStager<'_>,
    progress: &mut LoadProgress,
) -> Result<()> {
    let roles = WeightRoles {
        projections: graph_input_set(&package.graph, |op| *op == TensorOp::Linear, 1),
        embeddings: graph_input_set(&package.graph, |op| *op == TensorOp::Embedding, 0),
        grouped_norm_offsets: grouped_norm_offsets(&package.graph),
    };
    let total = package
        .graph
        .tensors
        .iter()
        .filter(|tensor| {
            matches!(tensor.storage, TensorStorage::Weight { .. }) && !bank_ids.contains(&tensor.id)
        })
        .count();
    let mut done = 0;
    for tensor in package.graph.tensors.clone() {
        let TensorStorage::Weight { slot } = &tensor.storage else {
            continue;
        };
        if bank_ids.contains(&tensor.id) {
            continue;
        }
        let source = package
            .weights
            .get(slot)
            .ok_or_else(|| {
                Error::from_fault(Fault::TensorMissing {
                    tensor: slot.clone(),
                })
            })?
            .clone();
        let _weight = enter_step(format_args!("bind weight {}", source.data().name));
        bind_weight(package, targets, stager, progress, &roles, &tensor, &source)?;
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

/// Bind one graph weight as a projection, an embedding table or a constant.
fn bind_weight(
    package: &mut QuantizedPackage,
    targets: &mut BindingTargets<'_>,
    stager: &mut WeightStager<'_>,
    progress: &mut LoadProgress,
    roles: &WeightRoles,
    tensor: &TensorSpec,
    source: &DeviceWeight,
) -> Result<()> {
    let pad = targets.padding.weights.get(&tensor.id);
    if roles.projections.contains(&tensor.id) {
        bind_projection_tensor(
            package,
            targets,
            stager,
            progress,
            tensor.id,
            &tensor.shape,
            source,
            pad,
            roles.embeddings.contains(&tensor.id),
        )
    } else if roles.embeddings.contains(&tensor.id) {
        let uploaded =
            upload_embedding(targets.device, package, source.data(), stager, &mut |n| {
                progress.advance_bytes(n);
            })?;
        targets.weights.embeddings.insert(tensor.id, uploaded);
        progress.mark_item_done();
        Ok(())
    } else {
        let mut values = floats(package, source.data())?;
        if let Some(pad) = pad {
            values = pad.gain(&values)?;
        }
        if let Some(&offset) = roles.grouped_norm_offsets.get(&tensor.id) {
            for value in &mut values {
                *value += offset;
            }
        }
        targets
            .weights
            .constants
            .insert(tensor.id, targets.device.runtime().upload(values)?);
        progress.advance_item(1, source.data().bytes);
        Ok(())
    }
}

/// Weight of the projection the logits come from, through the operations that only reshape its
/// scores.
fn output_head(graph: &DataflowGraph) -> Option<TensorId> {
    let mut scores = graph.logits?;
    for node in graph.nodes.iter().rev() {
        if !node.outputs.contains(&scores) {
            continue;
        }
        if node.op == TensorOp::Linear {
            return node.inputs.get(1).copied();
        }
        scores = *node.inputs.first()?;
    }
    None
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal projection binder passing graph tensor metadata, stager, and progress"
)]
fn bind_projection_tensor(
    package: &mut QuantizedPackage,
    targets: &mut BindingTargets<'_>,
    stager: &mut WeightStager<'_>,
    progress: &mut LoadProgress,
    tensor_id: TensorId,
    shape: &[usize],
    source: &DeviceWeight,
    pad: Option<&Pad>,
    is_tied_embedding: bool,
) -> Result<()> {
    // The embedding lookup reads a tied head's own rows, so that table keeps its encoding.
    let reencoding = if pad.is_none() && !is_tied_embedding && source.data().bytes <= STAGING {
        let head = output_head(&package.graph) == Some(tensor_id);
        let quantization = if head {
            targets.projections.for_head()
        } else {
            targets.projections
        };
        quantization.reencoding(source.encoding(), &source.shape())
    } else {
        None
    };
    let projection = match (pad, reencoding) {
        (None, Some(encoding)) => {
            let values = floats(package, source.data())?;
            let encoded = match encoding {
                Reencoding::Fp8 => {
                    targets.weights.fp8_inputs.insert(tensor_id);
                    ProjectionWeight::quantize_fp8(targets.device, &values, shape)?
                }
                Reencoding::Nvfp4 => {
                    targets
                        .weights
                        .input_scales
                        .insert(tensor_id, UNCALIBRATED_INPUT_SCALE);
                    targets.weights.reencoded_fp4.insert(tensor_id);
                    ProjectionWeight::quantize_nvfp4(targets.device, &values, shape)?
                }
            };
            progress.advance_bytes(source.data().bytes);
            encoded
        }
        (Some(pad), _) => {
            let loaded =
                ProjectionWeight::load_padded(targets.device, package, source, pad, shape)?;
            progress.advance_bytes(source.data().bytes);
            loaded
        }
        (None, None) => {
            ProjectionWeight::load_staged(targets.device, package, source, stager, &mut |n| {
                progress.advance_bytes(n);
            })?
        }
    };
    let finalize = (|| -> Result<()> {
        bind_activation(package, source, targets.weights, tensor_id)?;
        let tiling = select_tiling(
            targets.device,
            &projection,
            targets.profile,
            targets.tuning_source,
            targets.tuning,
        )?;
        targets.weights.tiling.insert(tensor_id, tiling);
        // A tied output projection shares its storage with the input embedding, so the very same weight
        // must also be reachable by the embedding lookup.
        if is_tied_embedding {
            if let Some(shared) = projection.dense() {
                targets
                    .weights
                    .embeddings
                    .insert(tensor_id, shared.allocation().clone());
            } else {
                let values = package
                    .decoded(&source.data().name)?
                    .ok_or_else(|| Error::unsupported("tied grouped-int embedding"))?;
                let values = values.into_iter().map(bf16::from_f32).collect();
                targets
                    .weights
                    .embeddings
                    .insert(tensor_id, targets.device.runtime().upload(values)?);
            }
        }
        Ok(())
    })();
    drain_on_err(targets.device, finalize)?;
    targets.weights.projections.insert(tensor_id, projection);
    progress.mark_item_done();
    Ok(())
}

fn upload_embedding(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    data: &WeightSource,
    stager: &mut WeightStager<'_>,
    on_chunk: &mut impl FnMut(u64),
) -> Result<Allocation<bf16>> {
    if data.dtype == TensorDtype::BF16 {
        return visit_source_bytes(package, data, MAX_EMBEDDING_READ_BYTES, |bytes| {
            stager.upload_bf16(bytes, on_chunk)
        });
    }
    let values = embedding_rows(package, data)?;
    on_chunk(data.bytes);
    device.runtime().upload(values)
}

/// Lower the single attention block of the MTP head into a standalone draft graph.
fn draft(
    device: &CudaDevice,
    profile: &DeviceProfile,
    package: &mut QuantizedPackage,
    (target, left): (&ProgramWeights, u64),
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
    let mut weights = draft_weights(
        device,
        profile,
        package,
        (target, left),
        &graph,
        source,
        report,
    )?;
    add_rope(
        device,
        &graph,
        &mut weights,
        &block.position,
        &BTreeMap::new(),
    )?;
    let state_recipe =
        super::budget::compile_state_recipe(&package.imported.model, &graph, &weights)?;
    Ok(Draft {
        graph,
        weights,
        prompt_scratch: PromptScratchRegistry::default(),
        state_recipe,
    })
}

/// Share (`1/32`) of the memory left after the target's weights that a draft's own copy of the
/// vocabulary head may take.
const DRAFT_HEAD_MEMORY_DIVISOR: u64 = 32;

/// Load one draft projection. BF16 draft projections are re-encoded as FP8 channels with
/// per-token activations, which halves the bytes each proposal step streams; the target still
/// verifies every token.
fn draft_projection(
    device: &CudaDevice,
    package: &mut QuantizedPackage,
    source: &DeviceWeight,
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

/// FP8 KV scales: the calibrated ones a checkpoint declares, else one, as vLLM stores FP8 KV of
/// an uncalibrated checkpoint.
fn fp8_scales(package: &mut QuantizedPackage) -> Result<BTreeMap<TensorId, [f32; 2]>> {
    if package.declared_kv_cache()? == Some(KvCacheEncoding::Fp8E4m3) {
        kv_scales::load(package)
    } else {
        Ok(unit_kv_scales(&package.graph))
    }
}

/// Per-tensor global scales of NVFP4 KV: a calibrated FP8 scale maps the tensor's range onto
/// E4M3's maximum, so dividing it by E2M1's maximum lets the block scales span the same range;
/// an uncalibrated checkpoint multiplies by one.
fn nvfp4_global_scales(package: &mut QuantizedPackage) -> Result<BTreeMap<TensorId, [f32; 2]>> {
    let calibrated = package.declared_kv_cache()? == Some(KvCacheEncoding::Fp8E4m3);
    let mut scales = fp8_scales(package)?;
    if calibrated {
        for scale in scales.values_mut().flatten() {
            *scale /= E2M1_MAX;
        }
    }
    Ok(scales)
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
    (target, left): (&ProgramWeights, u64),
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
        prompt_boundary: PromptBoundary::SplitsReplay,
        activation_dtype: ActivationDtype::F32,
        fp8_inputs: BTreeSet::new(),
        // The draft proposes for the same sequence, so it follows the target's recurrence policy.
        chunked_recurrent: target.chunked_recurrent,
        input_scales: BTreeMap::new(),
        reencoded_fp4: BTreeSet::new(),
        projections: BTreeMap::new(),
        #[cfg(test)]
        test_formats: BTreeMap::new(),
        expert_banks: BTreeMap::new(),
        constants: BTreeMap::new(),
        embeddings: BTreeMap::new(),
        ple_staging: None,
        exact_lm_head: None,
        rope_frequencies: BTreeMap::new(),
        rope_axes: BTreeMap::new(),
        mrope: false,
        device_timing: target.device_timing,
        graph_profile: target.graph_profile.clone(),
        graph_scope: target.graph_scope,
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
            if !linear_inputs.contains(&tensor.id) {
                continue;
            }
        }
        let source = if matches!(slot.as_str(), "embed_tokens.weight" | "lm_head.weight") {
            let id = weight_id(&package.graph, slot)?;
            let Some(source) = copied_head(package, (target, id), slot, left)? else {
                share_projection(target, id, tensor.id, &mut weights)?;
                continue;
            };
            source
        } else {
            package
                .mtp
                .get(&format!("{}{slot}", plan.prefix))
                .cloned()
                .ok_or_else(|| Error::invalid("missing MTP binding"))?
        };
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

/// The target's vocabulary head `slot` when the draft binds an FP8 copy of it instead of the
/// target's own weight.
///
/// Every proposal step reads the whole head, which takes most of the step on a small model, and
/// FP8 halves those bytes. The copy costs one byte per element, so only a head that is small
/// beside the `left` bytes that the load may still use is copied, and only when the target reads
/// it in floating point itself.
fn copied_head(
    package: &QuantizedPackage,
    (target, id): (&ProgramWeights, TensorId),
    slot: &str,
    left: u64,
) -> Result<Option<DeviceWeight>> {
    if target
        .projections
        .get(&id)
        .is_none_or(|head| head.dense().is_none())
    {
        return Ok(None);
    }
    let Some(source) = package.weights.get(slot) else {
        return Ok(None);
    };
    if source.encoding() != infer_models::WeightEncoding::Float || source.data().bytes > STAGING {
        return Ok(None);
    }
    let copy = source
        .shape()
        .iter()
        .try_fold(1_usize, |bytes, &extent| bytes.checked_mul(extent))
        .ok_or_else(|| Error::invalid("MTP head shape"))? as u64;
    Ok((copy <= left / DRAFT_HEAD_MEMORY_DIVISOR).then(|| source.clone()))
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
    if target.reencoded_fp4.contains(&target_id) {
        weights.reencoded_fp4.insert(draft);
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
    source: &DeviceWeight,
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
