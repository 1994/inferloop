//! Standalone Engram / per-layer n-gram embedding (PLE) lowering recipe.
//!
//! Works with both single-stream decoders (`streams = 1`, using scalar [`TensorOp::Norm`]) and
//! multi-stream topologies such as [`infer_ir::Topology::HyperConnection`] (`streams > 1`, using
//! [`TensorOp::GroupedRmsNorm`]).
use crate::decoder::Builder;
use infer_core::{Error, Result, TensorId};
use infer_ir::{ModelIr, PleNgram, StateKind, TensorOp, TensorStorage};

/// Emit the per-token n-gram embedding gather node ([`TensorOp::PleEmbed`]).
///
/// # Errors
/// Returns an error if tensor or node ID allocation fails.
pub fn embed(b: &mut Builder, ple: &PleNgram) -> Result<TensorId> {
    let width = ple.width();
    b.one(TensorOp::PleEmbed { width }, vec![], width)
}

/// Emit gated key/value projection and dilated depthwise convolution for `ple` before `ple.layer`.
///
/// # Errors
/// Returns an error on dimension overflow or graph allocation failure.
pub fn inject(
    b: &mut Builder,
    model: &ModelIr,
    streams: usize,
    ple: &PleNgram,
    emb: TensorId,
    residual: TensorId,
) -> Result<TensorId> {
    let hidden = model.hidden_size;
    let total_dim = streams
        .checked_mul(hidden)
        .ok_or_else(|| Error::invalid("PLE residual width overflow"))?;
    let width = ple.width();
    let layer = ple.layer;
    let prefix = format!("layers.{layer}");

    let key = b.linear(emb, format!("{prefix}.ple.key.weight"), width, total_dim)?;
    let value = b.linear(emb, format!("{prefix}.ple.value.weight"), width, hidden)?;
    let key = norm_streams(
        b,
        model,
        streams,
        key,
        format!("{prefix}.ple.norm_key.weight"),
    )?;
    let query = norm_streams(
        b,
        model,
        streams,
        residual,
        format!("{prefix}.ple.norm_query.weight"),
    )?;
    let gated = b.one(
        TensorOp::PleGate { streams, hidden },
        vec![key, query, value],
        total_dim,
    )?;
    let normalized = norm_streams(
        b,
        model,
        streams,
        gated,
        format!("{prefix}.ple.norm_conv.weight"),
    )?;
    let conv_weight = b.weight(
        format!("{prefix}.ple.conv1d.weight"),
        vec![total_dim, ple.conv_kernel],
    )?;
    let history = ple.conv_history();
    // `StateKind::Conv` allocates `channels * (shape[1] - 1)` elements of history.
    let conv_state = b.tensor(
        vec![total_dim, history + 1],
        TensorStorage::State {
            layer,
            kind: StateKind::Conv,
        },
    )?;
    let conv_out = b.node(
        TensorOp::DilatedConv {
            channels: total_dim,
            kernel: ple.conv_kernel,
            dilation: ple.ngram_size,
        },
        vec![normalized, conv_weight],
        &[total_dim],
        vec![conv_state],
    )?[0];
    let delta = b.one(TensorOp::Add, vec![gated, conv_out], total_dim)?;
    b.one(TensorOp::Add, vec![residual, delta], total_dim)
}

fn norm_streams(
    b: &mut Builder,
    model: &ModelIr,
    streams: usize,
    x: TensorId,
    slot: String,
) -> Result<TensorId> {
    let hidden = model.hidden_size;
    if streams == 1 {
        return b.norm(x, slot, hidden, hidden, model);
    }
    let total_dim = streams
        .checked_mul(hidden)
        .ok_or_else(|| Error::invalid("PLE norm width overflow"))?;
    let weight = b.weight(slot, vec![total_dim])?;
    b.one(
        TensorOp::GroupedRmsNorm {
            streams,
            head_dim: hidden,
            epsilon: model.norm_epsilon,
            offset: model.norm_weight_offset,
        },
        vec![x, weight],
        total_dim,
    )
}
