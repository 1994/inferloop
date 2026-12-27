//! Hardware-scoped load-time autotuning across all packed bidirectional encoder kernel families.
//!
//! Every encoder operator family (bidirectional `FlashAttention`, fused `RMSNorm` and
//! post-norm-residual kernels, text and vision QKV + `RoPE`, and 1D elementwise/pooling kernels)
//! shares one paired cold/warm L2 CUDA Graph measurement protocol and persists verified winners
//! in the load's machine-local tuning table, keyed by device profile, driver build, and PTX digest.
mod capture;
mod evidence;

use self::capture::{Fixture, build_key, measure, verify_output};
pub use self::evidence::{
    AttentionChoice, BlockChoice, Choice, Entry, FAMILY, Key, NormChoice, QkvChoice, SCHEMA, Shape,
    Trial, VisionRopeChoice, cutlass_accepts,
};
use super::TuningReport;
use super::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
use super::search::{self, Record};
use super::store::TuningStore;
use crate::device::CudaDevice;
use crate::launch::attention_mma::catalog::shared_catalog;
use crate::launch::capability::artifact_digest;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{
    CUTLASS_FMHA_ARTIFACT, ENCODER_ATTENTION_CUTLASS, ENCODER_ATTENTION_NATIVE,
};
use infer_cuda_kernels::contract::{
    ENCODER_ATTN_BR, EncoderAttentionChoice, EncoderBlockThreads, EncoderNormVariant,
    EncoderQkvVariant, EncoderVisionRopeWarps,
};
use infer_ir::kernel_catalog::{
    AttentionGeometry, CellFamily, CellScenario, KernelCell, NumericProfile, Phase,
};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::Path;

/// Resolved hardware-optimal kernel choices an encoder applies at load time.
#[derive(Clone, Debug, Default)]
pub struct EncoderKernelPlan {
    pub attention: BTreeMap<(usize, usize, usize, usize), EncoderAttentionChoice>,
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
                    ..
                },
                Choice::Attention(attention),
            ) => {
                self.attention.insert(
                    (q_heads, kv_heads, head_dim, window),
                    EncoderAttentionChoice::from(attention),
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

/// Resolve hardware-optimal kernel choices for every operator shape an encoder runs.
///
/// Cached entries in `table` (the load's machine-local tuning table) are reused in sub-millisecond time when
/// the GPU profile, driver build, and PTX digest match. Missing shapes are measured and confirmed
/// when `autotune` is enabled in a release build; otherwise their conservative baseline is kept.
const fn encoder_attention_scenario(
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: usize,
) -> CellScenario {
    CellScenario::new(
        CellFamily::ENCODER_ATTENTION,
        Phase::Encoder,
        NumericProfile::BF16,
    )
    .with_attention(AttentionGeometry {
        query_heads: q_heads,
        kv_heads,
        head_dim,
        lanes: Some(ENCODER_ATTN_BR),
        page_tokens: None,
        window: NonZeroUsize::new(window),
    })
}

pub(crate) fn prepare(
    device: &CudaDevice,
    shapes: BTreeSet<Shape>,
    autotune: bool,
    table: Option<&Path>,
) -> (EncoderKernelPlan, TuningReport) {
    let target = device.cell_target();
    let shapes: BTreeSet<Shape> = shapes
        .into_iter()
        .map(|shape| {
            let cutlass_eligible = match shape {
                Shape::Attention {
                    q_heads,
                    kv_heads,
                    head_dim,
                    window,
                    ..
                } => {
                    let scenario = encoder_attention_scenario(q_heads, kv_heads, head_dim, window);
                    shared_catalog().is_some_and(|catalog| {
                        catalog
                            .eligible(&scenario, &target)
                            .iter()
                            .any(|cell| cell.id() == ENCODER_ATTENTION_CUTLASS.id())
                    })
                }
                _ => false,
            };
            shape.admit_cutlass(cutlass_eligible)
        })
        .collect();
    let mut plan = EncoderKernelPlan::default();
    let mut report = TuningReport::default();
    if !preloaded(device, &mut report) {
        return (plan, report);
    }
    let mut measured_count = 0usize;
    let mut cached_hits = 0usize;

    for shape in shapes {
        if !shape.valid() {
            continue;
        }
        match resolve_shape(device, shape, autotune, table) {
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
    (plan, report)
}

/// Load every encoder module, CUTLASS included, before a cached record can select it: the launch
/// path never loads, and graph capture forbids the load's synchronization. A failure is recorded
/// in `report`.
fn preloaded(device: &CudaDevice, report: &mut TuningReport) -> bool {
    match device.kernels().encoder.preload() {
        Ok(()) => true,
        Err(error) => {
            tracing::warn!(target: "infer::tuning", %error, "encoder kernels failed to preload");
            report.fallback.push(format!("encoder preload: {error}"));
            false
        }
    }
}

struct Resolved {
    choice: Choice,
    from_table: bool,
    stored: bool,
}

fn memo() -> &'static FamilyMemo<Key, Choice> {
    static MEMO: FamilyMemo<Key, Choice> = FamilyMemo::new("encoder tuning memo poisoned");
    &MEMO
}

struct EncoderFamily<'a> {
    device: &'a CudaDevice,
    shape: Shape,
}

impl TunableFamily for EncoderFamily<'_> {
    type Key = Key;
    type Choice = Choice;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn catalog_scenario(&self, key: &Self::Key) -> Option<CellScenario> {
        match key.shape {
            Shape::Attention {
                q_heads,
                kv_heads,
                head_dim,
                window,
                ..
            } => Some(encoder_attention_scenario(
                q_heads, kv_heads, head_dim, window,
            )),
            _ => None,
        }
    }

    fn choice_cell(&self, choice: Self::Choice) -> Option<&'static KernelCell> {
        match choice {
            Choice::Attention(AttentionChoice::Wide | AttentionChoice::Compact) => {
                Some(&ENCODER_ATTENTION_NATIVE)
            }
            Choice::Attention(AttentionChoice::CutlassWide | AttentionChoice::CutlassCompact) => {
                Some(&ENCODER_ATTENTION_CUTLASS)
            }
            _ => None,
        }
    }

    fn artifact_digest(&self, key: &Self::Key, choice: Self::Choice) -> Option<String> {
        match choice {
            Choice::Attention(AttentionChoice::CutlassWide | AttentionChoice::CutlassCompact) => {
                artifact_digest(CUTLASS_FMHA_ARTIFACT).map(str::to_owned)
            }
            Choice::Attention(AttentionChoice::Wide | AttentionChoice::Compact) => {
                Some(key.kernels.clone())
            }
            _ => None,
        }
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.is_persistable()
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        self.shape.baseline()
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune_shape(self.device, key)
    }
}

fn resolve_shape(
    device: &CudaDevice,
    shape: Shape,
    autotune: bool,
    table: Option<&Path>,
) -> Result<Resolved> {
    let hw = HardwareContext::for_device(device)?;
    let key = build_key(device, shape)?;
    let mut family = EncoderFamily { device, shape };
    let outcome = TuningEngine::new(&hw, TuningStore::at(table.map(Path::to_path_buf)), autotune)
        .resolve(&mut family, key, Some(memo()))?;
    Ok(Resolved {
        choice: outcome.choice,
        from_table: matches!(
            outcome.source,
            ResolutionSource::ProcessMemo | ResolutionSource::TableCache
        ),
        stored: outcome.persisted,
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
    verify_output(protocol.baseline, &expected, &expected)?;

    let mut worst_error: Option<f64> = shape.uses_tolerance().then_some(0.0);
    let Some(mut evidence) = search::run(
        &protocol,
        || true,
        |choice, order| {
            let candidate = fixture.capture(device, choice)?;
            fixture.reset_in_place(device)?;
            let before = fixture.read(device, &candidate)?;
            let before_error = verify_output(choice, &before, &expected)?;
            let trial = measure(device, &baseline, &candidate, choice, order)?;
            fixture.reset_in_place(device)?;
            let after = fixture.read(device, &candidate)?;
            let after_error = verify_output(choice, &after, &expected)?;
            // Only an accepted trial's deviation enters the evidence.
            for err in [before_error, after_error].into_iter().flatten() {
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
