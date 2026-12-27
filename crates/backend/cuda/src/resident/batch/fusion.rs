//! Records the fused prompt embedding of a batch graph into its workspace.
use crate::buffers::buffer;
use crate::constants::AUX_KERNEL_TILE;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
#[cfg(test)]
use crate::resident::fusion_batch::{CAPTURES, DISABLED};
use crate::resident::fusion_batch::{
    DEPTH, TILE, Workspace, batched, legacy_rows_path, uses_wide_path,
};
use crate::resident::weights::FusionWeights;
use crate::resident::{
    ActivationArena,
    batch::BatchBuilder,
    capture::{Capture, CaptureMode},
};
use crate::{device::cublaslt::Support, mlp::ProjectionWeight};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    Buffer, EmbeddingBatchPlan, FusionNormBuffers, FusionNormPlan, FusionShape, LinearRowsPlan,
    Recording,
};
use infer_ir::{TensorNode, TensorOp};
/// Returns false before recording when this embedding is outside the validated capability.
/// Gather every lane's embedding row in one launch.
fn gather(
    builder: &BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    gathered: Buffer<'_, f32>,
    metadata_batch: Buffer<'_, i32>,
    dimension: usize,
) -> Result<()> {
    let weight = builder
        .weights
        .embeddings
        .get(&node.inputs[0])
        .ok_or_else(|| error("fusion batch embedding"))?;
    builder
        .weights
        .kernels
        .projection
        .embedding_batch(
            scope,
            &EmbeddingBatchPlan {
                dimension,
                fields: METADATA_FIELDS,
                tile: AUX_KERNEL_TILE,
            },
            gathered,
            buffer(weight)?,
            None,
            metadata_batch,
        )
        .map_err(error)
}

pub(in crate::resident) fn record(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &mut ActivationArena,
    metadata: &[Allocation<i32>],
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
) -> Result<bool> {
    #[cfg(test)]
    if DISABLED.get() {
        return Ok(false);
    }
    let Some(&[output_id]) = node.outputs.as_array() else {
        return Ok(false);
    };
    if node.op != TensorOp::Embedding {
        return Ok(false);
    }
    let Some(fusion) = &builder.weights.fusion else {
        return Ok(false);
    };
    let rows = arena.lanes();
    let shape = [workspace.hidden, workspace.columns];
    if uses_wide_path(rows, shape) {
        return record_wide(builder, scope, node, arena, metadata_batch, workspace);
    }
    if !legacy_rows_path(rows, shape, fusion.tiling) {
        return Ok(false);
    }
    let slot = arena.slot(output_id).map_err(error)?;
    if arena.get(output_id).map_err(error)?.len() != rows * workspace.hidden {
        return Ok(false);
    }
    if metadata.len() < rows || builder.lane_fusion.len() < rows {
        return Err(error("fusion batch lanes"));
    }
    let Some(weight) = fusion.projection.dense() else {
        return Err(error("fusion batch dense capability"));
    };
    let gathered = workspace.gathered_rows(0..rows)?;
    gather(
        builder,
        scope,
        node,
        gathered,
        buffer(metadata_batch)?,
        workspace.hidden,
    )?;
    let input = workspace.input_rows(0..rows)?;
    for (lane, meta) in metadata.iter().enumerate().take(rows) {
        let embedding = workspace.gathered_rows(lane..lane + 1)?;
        Capture {
            device: builder.device,
            scope,
            arena: &mut *arena,
            weights: builder.weights,
            nvfp4: builder.nvfp4,
            attention: builder.attention,
            states: builder.states,
            fp8_states: builder.fp8_states,
            metadata: buffer(meta)?,
            table: buffer(&builder.tables[0])?,
            external: buffer(&builder.lane_external[lane])?,
            capacity: builder.capacity,
            fusion: &mut builder.lane_fusion[lane],
            mode: CaptureMode::Row(lane),
        }
        .fusion_norm(workspace.hidden, embedding)?;
        let normalized = builder.lane_fusion[lane]
            .as_ref()
            .ok_or_else(|| error("fusion row owner"))?
            .normalized
            .operand();
        workspace.copy_row(scope, lane, normalized)?;
    }
    let output = arena.buffer(slot).map_err(error)?;
    builder
        .weights
        .kernels
        .projection
        .linear_rows(
            scope,
            &LinearRowsPlan {
                rows,
                row_tile: TILE[0],
                output_tile: TILE[1],
                depth: DEPTH,
                columns: workspace.columns,
            },
            output,
            input,
            buffer(weight)?,
        )
        .map_err(error)?;
    #[cfg(test)]
    CAPTURES.update(|n| n + 1);
    Ok(true)
}

/// The enabled vendor support of `builder`: prompt graphs carry the program's, pooled graphs the
/// pool's.
fn vendor<'a>(builder: &'a mut BatchBuilder<'_>) -> Option<&'a mut Support> {
    let support = match &mut builder.delegated {
        Some(delegated) => &mut **delegated,
        None => builder.pool_vendor.as_deref_mut()?,
    };
    support.is_enabled().then_some(support)
}

/// Let the vendor GEMM see the fused projection of a `rows`-row pooled graph before capture.
/// # Errors
/// Reports allocation, driver and library failures.
pub(in crate::resident) fn warm(builder: &mut BatchBuilder<'_>, rows: usize) -> Result<()> {
    if !batched(builder.weights, rows, builder.device.profile()?) {
        return Ok(());
    }
    let weights = builder.weights;
    let Some(weight) = weights
        .fusion
        .as_ref()
        .and_then(|fusion| fusion.projection.dense())
    else {
        return Ok(());
    };
    let [hidden, columns] = weight.shape();
    if let Some(vendor) = vendor(builder) {
        vendor.warm(rows, weight, hidden, columns)?;
    }
    Ok(())
}

/// Gather every embedding row, normalize every embedding and external hidden
/// row in one launch, then project the `[lanes, 2 * hidden]` input with one vendor GEMM.
fn record_wide(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
) -> Result<bool> {
    let lanes = arena.lanes();
    let hidden = workspace.hidden;
    let columns = workspace.columns;
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    if arena.get(node.outputs[0]).map_err(error)?.len() != lanes * hidden {
        return Ok(false);
    }
    let Some(external) = builder.lane_external_owner else {
        return Ok(false);
    };
    if external.len() < lanes * hidden {
        return Err(error("fusion batch external rows"));
    }
    if vendor(builder).is_none() {
        return Ok(false);
    }
    // The owner holds the widest prompt's rows; a narrower rung's grid reads its leading lanes.
    let Some(FusionWeights {
        projection: ProjectionWeight::Dense(weight),
        norms,
        epsilon,
        offset,
        ..
    }) = &builder.weights.fusion
    else {
        return Err(error("fusion batch dense capability"));
    };
    let gathered = workspace.gathered_rows(0..lanes)?;
    gather(
        builder,
        scope,
        node,
        gathered,
        buffer(metadata_batch)?,
        hidden,
    )?;
    // Each lane's `columns` input row is its normalized embedding then its normalized hidden row.
    let rows = workspace.input_rows(0..lanes)?;
    let external = buffer(external)?.slice(0..lanes * hidden).map_err(error)?;
    builder
        .weights
        .kernels
        .norm
        .fusion(
            scope,
            &FusionNormPlan {
                shape: FusionShape::Lanes { lanes },
                dimension: hidden,
                epsilon: *epsilon,
                offset: *offset,
            },
            FusionNormBuffers {
                out: rows,
                embedding: gathered,
                hidden: external,
                norms: buffer(norms)?,
            },
        )
        .map_err(error)?;
    let output = arena.buffer(slot).map_err(error)?;
    let kernels = &builder.weights.kernels;
    let Some(vendor) = vendor(builder) else {
        return Ok(false);
    };
    // Every graph fills these rows itself, so none may reuse a narrowing another one recorded.
    vendor.clear_narrow_cache();
    let recorded = vendor.record_dense(
        (kernels, scope),
        rows,
        weight,
        output,
        (lanes, hidden, columns),
    )?;
    vendor.clear_narrow_cache();
    #[cfg(test)]
    CAPTURES.update(|n| n + 1);
    if recorded {
        Ok(true)
    } else {
        Err(error("fusion batch vendor projection"))
    }
}
