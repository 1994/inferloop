//! Capture-vs-[`LoweredGraph`] parity verification harness (`#[cfg(test)]` only).
//!
//! When enabled on a test thread via [`verify_captures`], every capture loop (`Flat`, `Slots`,
//! `SlotVerify`, `VerifyPair`, `Prompt`, `Ragged`, `SelfDraft`) records its actual per-node
//! decisions into a [`CaptureTracker`] and compares them node-for-node against
//! [`LoweredGraph::lower`] at the end of the capture.
use super::facts::{ModelFacts, PreparedFacts};
use super::fused::fused_launch_of;
use super::{
    AttentionPlan, FusedLaunch, LoweredGraph, LoweringMode, MlpDownKind, MlpGateUpKind, NodePlan,
    NormFusionKind, PrefillAttentionKind, ProjectionPlan, RecurrentPlan,
};
use crate::resident::ActivationArena;
use crate::resident::attention_decode;
use crate::resident::attention_lowering::{
    Lowering as AttentionLowering, Mode as AttentionMode, Prepared as AttentionPrepared,
    lower as lower_attention,
};
use crate::resident::capture::FusedRunKind;
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use crate::resident::norm_lowering::Fusion;
use crate::resident::nvfp4_gemm::mlp_plan::{MlpPlan, linear_input};
use crate::resident::recurrent_lowering::Recurrence;
use crate::resident::weights::ProgramWeights;
use crate::resident::weights::activation::ActivationDtype;
use infer_ir::{DataflowGraph, TensorNode, TensorOp};
use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::mem::DropGuard;

/// Summary of one parity comparison between [`LoweredGraph`] and an actual capture loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CaptureParityEntry {
    pub mode: &'static str,
    pub node_count: usize,
    pub mismatch: Option<String>,
}

/// Aggregated parity outcomes across every capture observed within [`verify_captures`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParitySummary {
    pub entries: Vec<CaptureParityEntry>,
    pub per_mode_graphs: BTreeMap<&'static str, usize>,
    pub per_mode_nodes: BTreeMap<&'static str, usize>,
}

impl ParitySummary {
    /// Total captured graphs verified.
    #[must_use]
    pub fn total_graphs(&self) -> usize {
        self.entries.len()
    }

    /// Total graph nodes verified across all captured graphs.
    #[must_use]
    pub fn total_nodes(&self) -> usize {
        self.entries.iter().map(|entry| entry.node_count).sum()
    }

    /// All mismatches observed, if any.
    #[must_use]
    pub fn mismatches(&self) -> Vec<&str> {
        self.entries
            .iter()
            .filter_map(|entry| entry.mismatch.as_deref())
            .collect()
    }
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static SUMMARY: RefCell<ParitySummary> = RefCell::new(ParitySummary::default());
}

/// Whether the current test thread is collecting capture parity checks.
#[must_use]
pub(in crate::resident) fn is_active() -> bool {
    ACTIVE.get()
}

/// Run `body` while recording and checking 100% node-for-node parity between [`LoweredGraph`]
/// and every capture path executed on this thread.
pub fn verify_captures<T>(body: impl FnOnce() -> T) -> (T, ParitySummary) {
    let prev_active = ACTIVE.replace(true);
    let prev_summary = SUMMARY.replace(ParitySummary::default());
    let _guard = DropGuard::new((prev_active, prev_summary), |(active, summary)| {
        ACTIVE.set(active);
        SUMMARY.replace(summary);
    });
    let output = body();
    let summary = SUMMARY.replace(ParitySummary::default());
    (output, summary)
}

/// Per-capture observer that records actual node decisions and validates them against
/// [`LoweredGraph::lower`] once capture completes.
pub(in crate::resident) struct CaptureTracker {
    mode_name: &'static str,
    expected: Option<LoweredGraph>,
    actual: Vec<NodePlan>,
    setup_error: Option<String>,
}

impl CaptureTracker {
    /// Start observing a capture of `graph` in `mode` when parity checking is active.
    pub(in crate::resident) fn start(
        mode_name: &'static str,
        graph: &DataflowGraph,
        model: &ModelFacts,
        prepared: &PreparedFacts,
        mode: &LoweringMode,
    ) -> Self {
        match LoweredGraph::lower(graph, model, prepared, mode) {
            Ok(expected) => Self {
                mode_name,
                expected: Some(expected),
                actual: vec![NodePlan::Omitted; graph.nodes.len()],
                setup_error: None,
            },
            Err(error) => Self {
                mode_name,
                expected: None,
                actual: Vec::new(),
                setup_error: Some(format!("{mode_name}: LoweredGraph::lower failed: {error}")),
            },
        }
    }

    /// Pre-populate nodes absorbed by `mlp` with their owning node index.
    pub(in crate::resident) fn mark_mlp_absorbed(&mut self, mlp: &MlpPlan) {
        if self.expected.is_none() {
            return;
        }
        let mut down_owner = BTreeMap::new();
        for (&first, &(.., down)) in mlp.fused.iter().chain(mlp.native_swiglu.iter()) {
            down_owner.insert(down, first);
        }
        for (&down, &(silu, multiply, ..)) in &mlp.swiglu {
            let owner = down_owner.get(&down).copied().unwrap_or(down);
            self.set(silu, NodePlan::Covered { by: owner });
            self.set(multiply, NodePlan::Covered { by: owner });
        }
        for (&first, &(gate, up, _)) in mlp.fused.iter().chain(mlp.native_swiglu.iter()) {
            let second = if first == gate { up } else { gate };
            self.set(second, NodePlan::Covered { by: first });
        }
    }

    /// Record the actual [`NodePlan`] executed at `index`.
    pub(in crate::resident) fn set(&mut self, index: usize, plan: NodePlan) {
        if let Some(slot) = self.actual.get_mut(index) {
            *slot = plan;
        }
    }

    /// Record a fused launch at `start` covering through `last` inclusive.
    pub(in crate::resident) fn set_fused(
        &mut self,
        start: usize,
        last: usize,
        launch: FusedLaunch,
    ) {
        self.set(start, NodePlan::Fused(launch));
        for member in start + 1..=last {
            self.set(member, NodePlan::Covered { by: start });
        }
    }

    /// Record a [`FusedRunKind`] firing at `start` covering `covered` nodes.
    pub(in crate::resident) fn set_fused_run(
        &mut self,
        start: usize,
        kind: FusedRunKind,
        covered: usize,
    ) {
        if covered > 0 {
            self.set_fused(start, start + covered - 1, fused_launch_of(kind, covered));
        }
    }

    /// Finish observing and commit the comparison outcome into the thread-local [`ParitySummary`].
    pub(in crate::resident) fn finish(self, graph: &DataflowGraph) {
        let mismatch = if let Some(error) = self.setup_error {
            Some(error)
        } else if let Some(expected) = &self.expected {
            first_divergence(self.mode_name, graph, expected.nodes(), &self.actual)
        } else {
            None
        };
        let node_count = self.actual.len();
        SUMMARY.with(|cell| {
            let mut summary = cell.borrow_mut();
            *summary.per_mode_graphs.entry(self.mode_name).or_default() += 1;
            *summary.per_mode_nodes.entry(self.mode_name).or_default() += node_count;
            summary.entries.push(CaptureParityEntry {
                mode: self.mode_name,
                node_count,
                mismatch,
            });
        });
    }
}

/// Convert `norm_lowering::Fusion` to [`NormFusionKind`] for parity tracking.
#[must_use]
pub(in crate::resident) const fn norm_fusion_kind(fusion: Fusion) -> NormFusionKind {
    match fusion {
        Fusion::Fp4(_) => NormFusionKind::Fp4,
        Fusion::Maximum => NormFusionKind::Maximum,
        Fusion::Fp8Block => NormFusionKind::Fp8Block,
    }
}

/// Classify the [`FusedLaunch`] recorded when `MlpPlan::record` returned `Ok(true)`.
#[must_use]
pub(in crate::resident) fn classify_mlp_launch(
    mlp: &MlpPlan,
    index: usize,
    node: &TensorNode,
    arena: &ActivationArena,
) -> FusedLaunch {
    let bf16 = node
        .inputs
        .first()
        .is_some_and(|id| arena.tensor_dtype(*id) == Some(ActivationDtype::Bf16));
    if bf16 {
        return FusedLaunch::MlpDown {
            kind: MlpDownKind::SwigluFp8Bf16,
        };
    }
    if mlp.fused.contains_key(&index) {
        return FusedLaunch::MlpGateUp {
            kind: MlpGateUpKind::LegacySwiglu,
        };
    }
    if mlp.native_swiglu.contains_key(&index) {
        let kind = if mlp.library.contains_key(&index) {
            MlpGateUpKind::LibraryNvfp4
        } else {
            MlpGateUpKind::NativeNvfp4
        };
        return FusedLaunch::MlpGateUp { kind };
    }
    if mlp.fused_downs.contains(&index) {
        return FusedLaunch::MlpDown {
            kind: MlpDownKind::FusedPrequantized,
        };
    }
    if mlp.library_downs.contains(&index) {
        return FusedLaunch::MlpDown {
            kind: MlpDownKind::LibraryPrequantized,
        };
    }
    if mlp.native_swiglu_downs.contains(&index) {
        return FusedLaunch::MlpDown {
            kind: MlpDownKind::NativePrequantized,
        };
    }
    FusedLaunch::MlpDown {
        kind: MlpDownKind::Swiglu,
    }
}

fn first_divergence(
    mode: &str,
    graph: &DataflowGraph,
    expected: &[NodePlan],
    actual: &[NodePlan],
) -> Option<String> {
    if expected.len() != actual.len() {
        return Some(format!(
            "{mode}: node count differs: lowered={}, actual={}",
            expected.len(),
            actual.len()
        ));
    }
    for (index, (exp, act)) in expected.iter().zip(actual).enumerate() {
        if exp != act {
            let op = graph.nodes.get(index).map(|n| &n.op);
            return Some(format!(
                "{mode}: node[{index}] ({op:?}) diverged: lowered={exp:?}, actual={act:?}"
            ));
        }
    }
    None
}

/// Classify a standalone node recorded by `Capture::record` in `Flat` mode.
#[must_use]
pub(in crate::resident) fn classify_flat_actual(
    node: &TensorNode,
    arena: &ActivationArena,
    weights: &ProgramWeights,
    attention: &attention_decode::Workspace,
) -> NodePlan {
    if let Some(input_id) = linear_input(node) {
        let bf16_input = !weights.constants.contains_key(&input_id)
            && arena.tensor_dtype(input_id) == Some(ActivationDtype::Bf16);
        return NodePlan::Projection(ProjectionPlan::Single { bf16_input });
    }
    if let Some(attn) = AttentionNode::of(node) {
        let plan = match attn.kind {
            AttentionKind::Biased(_) => AttentionPlan::Biased,
            AttentionKind::Sparse(_) => AttentionPlan::Sparse {
                shared_index: false,
            },
            AttentionKind::Dense(dense) => {
                let prepared = attention.prepared(dense.query_heads, dense.head_dim);
                match lower_attention(AttentionMode::Decode, dense.window, prepared) {
                    AttentionLowering::Split => AttentionPlan::Split,
                    _ => AttentionPlan::Decode,
                }
            }
        };
        return NodePlan::Attention(plan);
    }
    match node.op {
        TensorOp::ShortConv { .. } => NodePlan::Recurrent(RecurrentPlan::ShortConv),
        TensorOp::DilatedConv { .. } => NodePlan::Recurrent(RecurrentPlan::DilatedConv),
        _ => match Recurrence::of(&node.op).ok().flatten() {
            Some(Recurrence::Conv { .. }) => NodePlan::Recurrent(RecurrentPlan::ConvStep),
            Some(Recurrence::Delta(_)) => NodePlan::Recurrent(RecurrentPlan::DeltaStep),
            None => NodePlan::Batched,
        },
    }
}

/// Classify a prefill attention node recorded by `Capture::record_prefill_attention`.
#[must_use]
pub(in crate::resident) fn classify_prefill_attention_actual(
    node: &TensorNode,
    arena: &ActivationArena,
    prepared: &PreparedFacts,
) -> AttentionPlan {
    let Some(attn) = AttentionNode::of(node) else {
        return AttentionPlan::Prefill(PrefillAttentionKind::Prefill);
    };
    match attn.kind {
        AttentionKind::Biased(_) => AttentionPlan::Biased,
        AttentionKind::Sparse(_) => AttentionPlan::Sparse {
            shared_index: false,
        },
        AttentionKind::Dense(_) => {
            let entry = prepared
                .prefill_attention
                .get(&(node.outputs[0], arena.lanes()))
                .copied()
                .unwrap_or_default();
            if arena.tensor_dtype(node.outputs[0]) == Some(ActivationDtype::Bf16) {
                return AttentionPlan::Prefill(if entry.fits_bf16_mma {
                    PrefillAttentionKind::Bf16Mma
                } else {
                    PrefillAttentionKind::Bf16Prefill
                });
            }
            let mode = AttentionMode::Prefill {
                selected: entry.selected,
                quantized: entry.quantized,
                fits: entry.fits_f32,
            };
            let kind = match lower_attention(mode, None, AttentionPrepared::default()) {
                AttentionLowering::Mma => PrefillAttentionKind::Mma,
                AttentionLowering::Simt => PrefillAttentionKind::Simt,
                AttentionLowering::Tiled(tile) => PrefillAttentionKind::Tiled(tile),
                _ => PrefillAttentionKind::Prefill,
            };
            AttentionPlan::Prefill(kind)
        }
    }
}

/// Assert helper for tests verifying a [`ParitySummary`].
pub fn assert_zero_mismatches(summary: &ParitySummary) {
    let mismatches = summary.mismatches();
    assert!(
        mismatches.is_empty(),
        "LoweredGraph parity mismatches ({} of {} graphs):\n{}",
        mismatches.len(),
        summary.total_graphs(),
        mismatches.join("\n")
    );
}
