//! Hardware-scoped load-time autotuning across all packed bidirectional encoder kernel families.
//!
//! Every encoder operator family (bidirectional `FlashAttention`, fused `RMSNorm` and
//! post-norm-residual kernels, text and vision QKV + `RoPE`, and 1D elementwise/pooling kernels)
//! shares one paired cold/warm L2 CUDA Graph measurement protocol and persists verified winners
//! in `~/.cache/infer-cuda/tuning.json` keyed by device profile, driver build, and PTX digest.
mod capture;
mod evidence;

use self::capture::{Fixture, build_key, measure, verify_output};
pub use self::evidence::{
    AttentionChoice, BlockChoice, Choice, Entry, FAMILY, Key, NormChoice, QkvChoice, SCHEMA, Shape,
    Trial, VisionRopeChoice,
};
use super::TuningReport;
use super::search;
use crate::device::CudaDevice;
use crate::resident::encoder::EncoderWeights;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    EncoderAttentionTile, EncoderBlockThreads, EncoderNormVariant, EncoderQkvVariant,
    EncoderVisionRopeWarps,
};
use std::collections::{BTreeMap, BTreeSet};

/// Resolved hardware-optimal kernel choices applied directly to `EncoderWeights` at load time.
#[derive(Clone, Debug, Default)]
pub struct EncoderKernelPlan {
    pub attention: BTreeMap<(usize, usize, usize, usize), EncoderAttentionTile>,
    pub rmsnorm: BTreeMap<usize, EncoderNormVariant>,
    pub post_norm_residual: BTreeMap<usize, EncoderNormVariant>,
    pub post_norm_res_rmsnorm: BTreeMap<usize, EncoderNormVariant>,
    pub qkv_norm_rope: BTreeMap<(usize, usize, usize), EncoderQkvVariant>,
    pub gelu_tanh_mul: BTreeMap<usize, EncoderBlockThreads>,
    pub ple_gate_mul: BTreeMap<(usize, usize), EncoderBlockThreads>,
    pub embed_scale: EncoderBlockThreads,
    pub pool: EncoderBlockThreads,
    pub vision_qkv_warps: EncoderVisionRopeWarps,
    pub vision_add_pos: EncoderBlockThreads,
    pub scatter_rows: EncoderBlockThreads,
}

impl EncoderKernelPlan {
    fn record(&mut self, shape: Shape, choice: Choice) {
        match (shape, choice) {
            (
                Shape::Attention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    window,
                },
                Choice::Attention(tile),
            ) => {
                self.attention.insert(
                    (q_heads, kv_heads, head_dim, window),
                    EncoderAttentionTile::from(tile),
                );
            }
            (Shape::RmsNorm { dim }, Choice::Norm(v)) => {
                self.rmsnorm.insert(dim, EncoderNormVariant::from(v));
            }
            (Shape::PostNormResidual { dim }, Choice::Norm(v)) => {
                self.post_norm_residual
                    .insert(dim, EncoderNormVariant::from(v));
            }
            (Shape::PostNormResRmsNorm { dim }, Choice::Norm(v)) => {
                self.post_norm_res_rmsnorm
                    .insert(dim, EncoderNormVariant::from(v));
            }
            (
                Shape::QkvNormRope {
                    q_heads,
                    kv_heads,
                    head_dim,
                },
                Choice::Qkv(v),
            ) => {
                self.qkv_norm_rope
                    .insert((q_heads, kv_heads, head_dim), EncoderQkvVariant::from(v));
            }
            (Shape::VisionQkvRope2d { .. }, Choice::VisionRope(w)) => {
                self.vision_qkv_warps = EncoderVisionRopeWarps::from(w);
            }
            (Shape::GeluTanhMul { inter }, Choice::Block(b)) => {
                self.gelu_tanh_mul
                    .insert(inter, EncoderBlockThreads::from(b));
            }
            (Shape::PleGateMul { num_layers, hidden }, Choice::Block(b)) => {
                self.ple_gate_mul
                    .insert((num_layers, hidden), EncoderBlockThreads::from(b));
            }
            (Shape::EmbedScale { .. }, Choice::Block(b)) => {
                self.embed_scale = EncoderBlockThreads::from(b);
            }
            (Shape::Pool { .. }, Choice::Block(b)) => {
                self.pool = EncoderBlockThreads::from(b);
            }
            (Shape::VisionAddPos { .. }, Choice::Block(b)) => {
                self.vision_add_pos = EncoderBlockThreads::from(b);
            }
            (Shape::ScatterRows { .. }, Choice::Block(b)) => {
                self.scatter_rows = EncoderBlockThreads::from(b);
            }
            _ => {}
        }
    }
}

/// Resolve and apply hardware-optimal kernel choices for every operator family in `encoder`.
///
/// Cached entries in `~/.cache/infer-cuda/tuning.json` are reused in sub-millisecond time when
/// the GPU profile, driver build, and PTX digest match. Missing shapes are measured and confirmed
/// when `autotune` is enabled in a release build; otherwise their conservative baseline is kept.
pub(crate) fn prepare(
    device: &CudaDevice,
    encoder: &mut EncoderWeights,
    autotune: bool,
) -> TuningReport {
    let shapes: BTreeSet<Shape> = encoder.tuning_shapes();
    let mut plan = EncoderKernelPlan::default();
    let mut report = TuningReport::default();
    let mut measured_count = 0usize;
    let mut cached_hits = 0usize;

    for shape in shapes {
        if !shape.valid() {
            continue;
        }
        match resolve_shape(device, shape, autotune) {
            Ok(Resolved {
                choice,
                from_table,
                stored,
            }) => {
                plan.record(shape, choice);
                if from_table {
                    cached_hits += 1;
                } else if stored {
                    measured_count += 1;
                    report.cached = true;
                }
            }
            Err(error) => {
                tracing::warn!(
                    target: "infer::tuning",
                    ?shape,
                    %error,
                    "encoder kernel tuning fell back to baseline"
                );
                plan.record(shape, shape.baseline());
                report.fallback.push(format!("{shape:?}: {error}"));
            }
        }
    }

    encoder.apply_kernel_plan(&plan);
    tracing::info!(
        target: "infer::tuning",
        total_shapes = plan.attention.len()
            + plan.rmsnorm.len()
            + plan.post_norm_residual.len()
            + plan.post_norm_res_rmsnorm.len()
            + plan.qkv_norm_rope.len()
            + plan.gelu_tanh_mul.len()
            + plan.ple_gate_mul.len(),
        cached_hits,
        measured_count,
        fallbacks = report.fallback.len(),
        autotune,
        "encoder hardware kernel plan resolved"
    );
    report
}

struct Resolved {
    choice: Choice,
    from_table: bool,
    stored: bool,
}

fn resolve_shape(device: &CudaDevice, shape: Shape, autotune: bool) -> Result<Resolved> {
    let key = build_key(device, shape)?;
    let path = super::table_path();
    let table = if key.driver_build.is_some() {
        super::resolve_table(path.as_deref())?
    } else {
        None
    };
    if let Some(entry) = table
        .as_ref()
        .and_then(|table| search::lookup(table, FAMILY, &key, Entry::valid))
    {
        let conf = &entry.evidence.confirmation;
        tracing::debug!(
            target: "infer::tuning",
            ?shape,
            selected = ?entry.evidence.selected,
            from_table = true,
            cold_speedup = conf.cold.speedup,
            warm_speedup = conf.warm.speedup,
            "encoder kernel choice loaded"
        );
        return Ok(Resolved {
            choice: entry.evidence.selected,
            from_table: true,
            stored: false,
        });
    }
    if !autotune {
        return Ok(Resolved {
            choice: shape.baseline(),
            from_table: false,
            stored: false,
        });
    }
    let Some(entry) = tune_shape(device, key.clone())? else {
        return Ok(Resolved {
            choice: shape.baseline(),
            from_table: false,
            stored: false,
        });
    };
    let stored = if key.driver_build.is_some() {
        search::store(path.as_deref(), FAMILY, &entry);
        true
    } else {
        false
    };
    let conf = &entry.evidence.confirmation;
    tracing::debug!(
        target: "infer::tuning",
        ?shape,
        selected = ?entry.evidence.selected,
        from_table = false,
        cold_speedup = conf.cold.speedup,
        warm_speedup = conf.warm.speedup,
        "encoder kernel choice measured"
    );
    Ok(Resolved {
        choice: entry.evidence.selected,
        from_table: false,
        stored,
    })
}

fn tune_shape(device: &CudaDevice, key: Key) -> Result<Option<Entry>> {
    if cfg!(debug_assertions) {
        return Ok(None);
    }
    let shape = key.shape;
    let protocol = shape.protocol();
    let fixture = Fixture::new(device, shape)?;
    fixture.reset_in_place(device)?;
    let baseline = fixture.capture(device, protocol.baseline)?;
    let expected = fixture.read(device, &baseline)?;
    verify_output(shape, &expected, &expected)?;

    let mut worst_error: Option<f64> = shape.uses_tolerance().then_some(0.0);
    let Some(mut evidence) = search::run(
        &protocol,
        || true,
        |choice, order| {
            let candidate = fixture.capture(device, choice)?;
            fixture.reset_in_place(device)?;
            let before = fixture.read(device, &candidate)?;
            if let Some(err) = verify_output(shape, &before, &expected)? {
                worst_error = Some(worst_error.map_or(err, |prev| prev.max(err)));
            }
            let trial = measure(device, &baseline, &candidate, choice, order)?;
            fixture.reset_in_place(device)?;
            let after = fixture.read(device, &candidate)?;
            if let Some(err) = verify_output(shape, &after, &expected)? {
                worst_error = Some(worst_error.map_or(err, |prev| prev.max(err)));
            }
            Ok(trial)
        },
        |choice, error| {
            tracing::warn!(
                target: "infer::tuning",
                ?shape,
                ?choice,
                %error,
                "encoder kernel candidate rejected"
            );
            Ok(())
        },
    )?
    else {
        return Ok(None);
    };
    evidence.max_error = worst_error;
    let entry = Entry { key, evidence };
    if !entry.valid() {
        return Err(Error::invariant("incomplete encoder tuning evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
mod tests;
