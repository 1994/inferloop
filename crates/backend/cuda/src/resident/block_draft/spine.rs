//! `spine-draft` block-causal adjacent injection and factorized transition-refinement graph
//! recording.
use super::weights::{DraftWeights, SpineGeometry, SpineWeights};
use super::{ProposeBuffers, Recorder, buffer, error, record_gemm, try_record_dense_group, zeros};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::Buffer;
use infer_cuda_kernels::contract::draft::{
    DraftCandBase, DraftCausalWalk, DraftFactorScores, DraftGatedMsg, DraftGatherExactPred,
    DraftL2ScaleNorm, DraftPreparePred, DraftRmsResidual,
};

/// Offset inside a causal block pointing to the first predicted draft position (`step = 1`).
const FIRST_PRED_OFFSET: usize = 1;
/// In-block injection uses a 1:1 target-to-predecessor gate broadcast ratio.
const BLOCK_GATE_REPEAT: usize = 1;

/// Device scratch buffers specific to `spine-draft` adjacent causal injection and factorized
/// last-write transition refinement.
pub(super) struct SpineProposeBuffers {
    pub(super) final_pre: Allocation<f32>,
    pub(super) pre_rms: Allocation<f32>,
    pub(super) pred_feat: Allocation<f32>,
    pub(super) pred_norm: Allocation<f32>,
    pub(super) pred_step: Allocation<f32>,
    pub(super) recv_gate: Allocation<f32>,
    pub(super) exact_pred: Allocation<f32>,
    pub(super) pred_gate: Allocation<f32>,
    pub(super) msg: Allocation<f32>,
    pub(super) gated: Allocation<f32>,
    /// Shared scratch: prefix `[0..step_rows * hidden]` holds per-layer `write_out` during
    /// injection; the full `[exact_rows, hidden]` holds normalized candidate `lm_head` rows during
    /// factorized transition refinement.
    pub(super) head_cand_norm: Allocation<f32>,
    pub(super) raw_sq: Allocation<f32>,
    pub(super) raw_rms: Allocation<f32>,
    pub(super) base_scores: Allocation<f32>,
    pub(super) xw: Allocation<f32>,
    pub(super) tg: Allocation<f32>,
    pub(super) mg: Allocation<f32>,
    pub(super) scores: Allocation<f32>,
}

impl SpineProposeBuffers {
    pub(super) fn new(
        device: &CudaDevice,
        ds: SpineGeometry,
        (slots, block, top_k, hidden): (usize, usize, usize, usize),
    ) -> Result<Self> {
        let rows = slots * block;
        let steps = block.saturating_sub(FIRST_PRED_OFFSET);
        let step_rows = slots * steps;
        let exact_rows = step_rows * top_k;
        let f = |shape: &[usize]| zeros::<f32>(device, shape);
        Ok(Self {
            final_pre: f(&[rows, hidden])?,
            pre_rms: f(&[rows, hidden])?,
            pred_feat: f(&[rows, ds.transfer_dim])?,
            pred_norm: f(&[rows, ds.transfer_dim])?,
            pred_step: f(&[step_rows, ds.transfer_dim])?,
            recv_gate: f(&[rows, ds.message_dim])?,
            exact_pred: f(&[exact_rows, ds.transfer_dim])?,
            pred_gate: f(&[exact_rows, ds.message_dim])?,
            msg: f(&[exact_rows, ds.message_dim])?,
            gated: f(&[exact_rows, ds.message_dim])?,
            head_cand_norm: f(&[exact_rows, hidden])?,
            raw_sq: f(&[step_rows])?,
            raw_rms: f(&[step_rows])?,
            base_scores: f(&[step_rows, top_k])?,
            xw: f(&[rows, ds.message_dim])?,
            tg: f(&[exact_rows, ds.message_dim])?,
            mg: f(&[exact_rows, ds.message_dim])?,
            scores: f(&[exact_rows, top_k])?,
        })
    }

    #[cfg(test)]
    pub(super) fn iter_bytes(&self) -> impl Iterator<Item = &Allocation<f32>> {
        [
            &self.final_pre,
            &self.pre_rms,
            &self.pred_feat,
            &self.pred_norm,
            &self.pred_step,
            &self.recv_gate,
            &self.exact_pred,
            &self.pred_gate,
            &self.msg,
            &self.gated,
            &self.head_cand_norm,
            &self.raw_sq,
            &self.raw_rms,
            &self.base_scores,
            &self.xw,
            &self.tg,
            &self.mg,
            &self.scores,
        ]
        .into_iter()
    }
}

fn transfer_scale(transfer_dim: usize) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "spine-draft transfer_dim is bounded by hidden_size and small enough for exact f32"
    )]
    let dim_f = transfer_dim as f32;
    dim_f.sqrt()
}

fn project_gate_and_msg(
    r: &Recorder<'_>,
    ds: &SpineWeights,
    input: Buffer<'_, f32>,
    (pred_gate, msg): (Buffer<'_, f32>, Buffer<'_, f32>),
    (rows, transfer_dim): (usize, usize),
    scratch: Option<Buffer<'_, f32>>,
) -> Result<()> {
    if !try_record_dense_group(
        r,
        input,
        &[(&ds.predecessor_gate, pred_gate), (&ds.message, msg)],
        rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.predecessor_gate,
            input,
            pred_gate,
            (rows, transfer_dim),
        )?;
        record_gemm(r, &ds.message, input, msg, (rows, transfer_dim))?;
    }
    Ok(())
}

fn project_injection_features(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (ds, ds_geom): (&SpineWeights, SpineGeometry),
    ds_bufs: &SpineProposeBuffers,
    (layer_idx, anchors, transfer_elems): (usize, Buffer<'_, i32>, usize),
) -> Result<()> {
    let g = weights.geometry;
    let scale_num = transfer_scale(ds_geom.transfer_dim);
    let pre_rms = buffer(&ds_bufs.pre_rms)?;
    let pred_feat = buffer(&ds_bufs.pred_feat)?;
    let pred_norm = buffer(&ds_bufs.pred_norm)?;
    let pred_step = buffer(&ds_bufs.pred_step)?;
    let recv_gate = buffer(&ds_bufs.recv_gate)?;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;

    if !try_record_dense_group(
        r,
        pre_rms,
        &[(&ds.readouts[layer_idx], pred_feat)],
        w.rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.readouts[layer_idx],
            pre_rms,
            pred_feat,
            (w.rows, g.hidden),
        )?;
    }
    r.draft
        .l2_scale_norm(
            r.recording,
            DraftL2ScaleNorm {
                out: pred_norm,
                input: pred_feat,
                rows: w.rows,
                dim: ds_geom.transfer_dim,
                scale_num,
                eps: ds_geom.transfer_eps,
            },
        )
        .map_err(error)?;
    r.draft
        .prepare_pred(
            r.recording,
            DraftPreparePred {
                out: pred_step.slice(0..transfer_elems).map_err(error)?,
                features: pred_norm,
                codebook: buffer(&ds.codebook)?,
                anchors,
                slots: w.slots,
                block: g.block,
                transfer_dim: ds_geom.transfer_dim,
                scale_num,
            },
        )
        .map_err(error)?;
    if !try_record_dense_group(
        r,
        pred_norm,
        &[(&ds.receiver_gate, recv_gate)],
        w.rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.receiver_gate,
            pred_norm,
            recv_gate,
            (w.rows, ds_geom.transfer_dim),
        )?;
    }
    Ok(())
}

/// Record one `AdjacentCausalInjection` update for `layer_idx`: expects `ds_bufs.final_pre` and
/// `ds_bufs.pre_rms` already populated by `prepare_read`, leaves updated `recv_gate` in
/// `ds_bufs.recv_gate`, and writes injected hidden states to `next`.
pub(super) fn record_injection(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (ds, ds_geom): (&SpineWeights, SpineGeometry),
    ds_bufs: &SpineProposeBuffers,
    (layer_idx, anchors, next): (usize, Buffer<'_, i32>, Buffer<'_, f32>),
) -> Result<()> {
    let g = weights.geometry;
    let steps = g.block - FIRST_PRED_OFFSET;
    let step_rows = w.slots * steps;
    let transfer_elems = step_rows * ds_geom.transfer_dim;
    let message_elems = step_rows * ds_geom.message_dim;
    let hidden_elems = step_rows * g.hidden;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;

    project_injection_features(
        r,
        weights,
        w,
        (ds, ds_geom),
        ds_bufs,
        (layer_idx, anchors, transfer_elems),
    )?;

    let pred_step = buffer(&ds_bufs.pred_step)?;
    let pred_gate = buffer(&ds_bufs.pred_gate)?
        .slice(0..message_elems)
        .map_err(error)?;
    let msg = buffer(&ds_bufs.msg)?
        .slice(0..message_elems)
        .map_err(error)?;
    let gated = buffer(&ds_bufs.gated)?
        .slice(0..message_elems)
        .map_err(error)?;
    let write_out = buffer(&ds_bufs.head_cand_norm)?
        .slice(0..hidden_elems)
        .map_err(error)?;

    project_gate_and_msg(
        r,
        ds,
        pred_step.slice(0..transfer_elems).map_err(error)?,
        (pred_gate, msg),
        (step_rows, ds_geom.transfer_dim),
        scratch,
    )?;
    r.draft
        .gated_msg(
            r.recording,
            DraftGatedMsg {
                out: gated,
                recv_gate: buffer(&ds_bufs.recv_gate)?,
                pred_gate,
                msg,
                bias: buffer(&ds.gate_bias)?,
                slots: w.slots,
                steps,
                recv_block: g.block,
                recv_offset: FIRST_PRED_OFFSET,
                recv_repeat: BLOCK_GATE_REPEAT,
                msg_dim: ds_geom.message_dim,
            },
        )
        .map_err(error)?;
    if !try_record_dense_group(
        r,
        gated,
        &[(&ds.writes[layer_idx], write_out)],
        step_rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.writes[layer_idx],
            gated,
            write_out,
            (step_rows, ds_geom.message_dim),
        )?;
    }
    r.draft
        .rms_residual(
            r.recording,
            DraftRmsResidual {
                out: next,
                pre: buffer(&ds_bufs.final_pre)?,
                write_out,
                slots: w.slots,
                block: g.block,
                hidden: g.hidden,
            },
        )
        .map_err(error)
}

fn record_factor_projections(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (ds, ds_geom): (&SpineWeights, SpineGeometry),
    ds_bufs: &SpineProposeBuffers,
    anchors: Buffer<'_, i32>,
) -> Result<()> {
    let g = weights.geometry;
    let steps = g.block - FIRST_PRED_OFFSET;
    let exact_rows = w.slots * steps * g.top_k;
    let scale_num = transfer_scale(ds_geom.transfer_dim);
    let candidates = buffer(&w.candidates)?;
    let exact_pred = buffer(&ds_bufs.exact_pred)?;
    let pred_gate = buffer(&ds_bufs.pred_gate)?;
    let msg = buffer(&ds_bufs.msg)?;
    let gated = buffer(&ds_bufs.gated)?;
    let head_cand_norm = buffer(&ds_bufs.head_cand_norm)?;
    let xw = buffer(&ds_bufs.xw)?;
    let tg = buffer(&ds_bufs.tg)?;
    let mg = buffer(&ds_bufs.mg)?;
    let scratch = w.mma_scratch.as_ref().map(buffer).transpose()?;

    if !try_record_dense_group(
        r,
        buffer(&ds_bufs.final_pre)?,
        &[(&ds.last_write_t, xw)],
        w.rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.last_write_t,
            buffer(&ds_bufs.final_pre)?,
            xw,
            (w.rows, g.hidden),
        )?;
    }
    if !try_record_dense_group(
        r,
        head_cand_norm,
        &[(&ds.last_write_t, tg)],
        exact_rows,
        scratch,
    )? {
        record_gemm(
            r,
            &ds.last_write_t,
            head_cand_norm,
            tg,
            (exact_rows, g.hidden),
        )?;
    }
    r.draft
        .gather_exact_pred(
            r.recording,
            DraftGatherExactPred {
                out: exact_pred,
                codebook: buffer(&ds.codebook)?,
                anchors,
                candidates,
                slots: w.slots,
                block: g.block,
                top_k: g.top_k,
                transfer_dim: ds_geom.transfer_dim,
                scale_num,
            },
        )
        .map_err(error)?;
    project_gate_and_msg(
        r,
        ds,
        exact_pred,
        (pred_gate, msg),
        (exact_rows, ds_geom.transfer_dim),
        scratch,
    )?;
    r.draft
        .gated_msg(
            r.recording,
            DraftGatedMsg {
                out: gated,
                recv_gate: buffer(&ds_bufs.recv_gate)?,
                pred_gate,
                msg,
                bias: buffer(&ds.gate_bias)?,
                slots: w.slots,
                steps,
                recv_block: g.block,
                recv_offset: FIRST_PRED_OFFSET,
                recv_repeat: g.top_k,
                msg_dim: ds_geom.message_dim,
            },
        )
        .map_err(error)?;
    if !try_record_dense_group(r, gated, &[(&ds.last_write_gram, mg)], exact_rows, scratch)? {
        record_gemm(
            r,
            &ds.last_write_gram,
            gated,
            mg,
            (exact_rows, ds_geom.message_dim),
        )?;
    }
    Ok(())
}

/// Run factorized last-write candidate refinement and greedy causal token walk after top-K
/// selection, reading each candidate row from `lm_head` once instead of `top_k` times.
pub(super) fn record_candidates(
    r: &Recorder<'_>,
    weights: &DraftWeights,
    w: &ProposeBuffers,
    (ds, ds_geom): (&SpineWeights, SpineGeometry),
    ds_bufs: &SpineProposeBuffers,
    anchors: Buffer<'_, i32>,
) -> Result<()> {
    let g = weights.geometry;
    let candidates = buffer(&w.candidates)?;
    let scores = buffer(&ds_bufs.scores)?;
    let lm_head = weights
        .head
        .dense()
        .ok_or_else(|| Error::unsupported("spine-draft requires a dense BF16 target lm_head"))?;

    r.draft
        .cand_base(
            r.recording,
            DraftCandBase {
                head_cand_norm: buffer(&ds_bufs.head_cand_norm)?,
                base_scores: buffer(&ds_bufs.base_scores)?,
                raw_sq: buffer(&ds_bufs.raw_sq)?,
                raw_rms: buffer(&ds_bufs.raw_rms)?,
                pre_final: buffer(&ds_bufs.final_pre)?,
                norm_w: buffer(&weights.norm)?,
                lm_head: buffer(lm_head.allocation())?,
                candidates,
                slots: w.slots,
                block: g.block,
                top_k: g.top_k,
                hidden: g.hidden,
            },
        )
        .map_err(error)?;
    record_factor_projections(r, weights, w, (ds, ds_geom), ds_bufs, anchors)?;
    r.draft
        .factor_scores(
            r.recording,
            DraftFactorScores {
                scores,
                base_scores: buffer(&ds_bufs.base_scores)?,
                raw_sq: buffer(&ds_bufs.raw_sq)?,
                raw_rms: buffer(&ds_bufs.raw_rms)?,
                xw: buffer(&ds_bufs.xw)?,
                tg: buffer(&ds_bufs.tg)?,
                mg: buffer(&ds_bufs.mg)?,
                gated: buffer(&ds_bufs.gated)?,
                slots: w.slots,
                block: g.block,
                top_k: g.top_k,
                hidden: g.hidden,
                msg_dim: ds_geom.message_dim,
                rms_eps: g.epsilon,
            },
        )
        .map_err(error)?;
    r.draft
        .causal_walk(
            r.recording,
            DraftCausalWalk {
                tokens: buffer(&w.tokens)?,
                anchors,
                candidates,
                scores,
                slots: w.slots,
                block: g.block,
                top_k: g.top_k,
            },
        )
        .map_err(error)
}
