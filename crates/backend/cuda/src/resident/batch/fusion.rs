//! Records the fused prompt embedding of a batch graph into its workspace.
use crate::buffers::buffer;
use crate::constants::AUX_KERNEL_TILE;
use crate::constants::METADATA_FIELDS;
use crate::device::device_error as error;
use crate::kernel_source::runtime::Allocation;
#[cfg(test)]
use crate::resident::fusion_batch::CAPTURES;
use crate::resident::fusion_batch::{DEPTH, TILE, Workspace, batched};
use crate::resident::weights::FusionWeights;
use crate::resident::{
    ActivationArena,
    batch::{BatchBuilder, LaneMode, LaneState},
};
use crate::{device::cublaslt::Support, mlp::ProjectionWeight};
use infer_core::Result;
use infer_cuda_kernels::contract::{
    Buffer, EmbeddingBatchPlan, FusionNormBuffers, FusionNormPlan, FusionShape, LinearRowsPlan,
    Recording, RowsKernel, RowsPlan,
};
use infer_ir::TensorNode;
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

/// Record the lowered draft-fusion embedding launch using either the wide vendor path or legacy
/// per-lane norm + `linear_rows` path.
#[expect(
    clippy::too_many_arguments,
    reason = "Forwards capture builder, recording, node, arena, metadata, workspace, and lowered path"
)]
pub(in crate::resident) fn record_planned(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &mut ActivationArena,
    metadata: &[Allocation<i32>],
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
    wide: bool,
) -> Result<()> {
    if wide {
        return record_wide(builder, scope, node, arena, metadata_batch, workspace);
    }
    let Some(&[output_id]) = node.outputs.as_array() else {
        return Err(error("fusion batch output binding"));
    };
    let fusion = builder
        .weights
        .fusion
        .as_ref()
        .ok_or_else(|| error("missing fusion batch weights"))?;
    let rows = arena.lanes();
    let slot = arena.slot(output_id).map_err(error)?;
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
        builder
            .lane_capture(scope, arena, meta, LaneMode::Row(lane), LaneState::Program)?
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
    Ok(())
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
/// row in one launch, then project the `[lanes, 2 * hidden]` input with one GEMM.
fn record_wide(
    builder: &mut BatchBuilder<'_>,
    scope: &Recording<'_>,
    node: &TensorNode,
    arena: &ActivationArena,
    metadata_batch: &Allocation<i32>,
    workspace: &Workspace,
) -> Result<()> {
    let lanes = arena.lanes();
    let hidden = workspace.hidden;
    let columns = workspace.columns;
    let slot = arena.slot(node.outputs[0]).map_err(error)?;
    let external = builder
        .lane_external_owner
        .ok_or_else(|| error("fusion batch external rows"))?;
    if external.len() < lanes * hidden {
        return Err(error("fusion batch external rows"));
    }
    // The owner holds the widest prompt's rows; a narrower rung's grid reads its leading lanes.
    let Some(FusionWeights {
        projection,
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
    let ProjectionWeight::Dense(weight) = projection else {
        return kernels
            .projection
            .rows(
                scope,
                &RowsPlan {
                    kernel: RowsKernel::GroupedInt,
                    rows: lanes,
                    outputs: hidden,
                    columns,
                },
                output,
                rows,
                projection.weight_ref()?,
            )
            .map_err(error);
    };
    let vendor = vendor(builder).ok_or_else(|| error("fusion batch vendor support"))?;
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
        Ok(())
    } else {
        Err(error("fusion batch vendor projection"))
    }
}
