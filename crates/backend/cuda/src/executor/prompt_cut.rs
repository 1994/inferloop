//! Prompt chunks that run past the position of their prefix snapshot.
//!
//! Recurrent state cannot be taken back to an earlier position, so its snapshot is the state as
//! a graph replay left it there. A prompt graph that stores the state at a boundary inside its
//! chunk ([`PassedBoundary`]) replays the chunk whole. Otherwise the executor replays it in two
//! parts within one step: up to the boundary, then the rest. Ending the step at the boundary
//! instead would put a pooled decode step between the parts, which costs almost a full batch's
//! time while the prompt's own slot is still empty.
use super::drafter::DraftRingSnapshot;
use super::prefix_state::States;
use infer_ir::{ExecutionInput, ExecutionTask, OutputReadout, TaskOutput};
use std::borrow::Cow;

/// What a prompt chunk replayed past `covered` left of the sequence as it was there. The states
/// view the prompt scratch, so the snapshot copies them before another prompt replays.
pub(super) struct PassedBoundary {
    pub covered: usize,
    pub states: States,
    pub draft: PassedDraft,
}

/// What the sequence's draft held at a passed boundary.
pub(super) enum PassedDraft {
    /// A block draft's context ring, copied out there.
    Ring(DraftRingSnapshot),
    /// The target hidden row a draft head continues from. Its KV rows before the boundary stay.
    Head(Vec<f32>),
}

/// One step's tasks with every chunk split at a boundary inside it, except where `passes` says
/// that the prompt graph stores the state there.
pub(super) struct CutTasks<'a> {
    pub tasks: Cow<'a, [ExecutionTask]>,
    /// Whether each task's output belongs to the step; the part before a boundary has none.
    /// Empty when nothing was split.
    ends: Vec<bool>,
}

impl<'a> CutTasks<'a> {
    pub(super) fn new(tasks: &'a [ExecutionTask], passes: impl Fn(&ExecutionTask) -> bool) -> Self {
        let cut = |task: &ExecutionTask| cut(task).filter(|_| !passes(task));
        if !tasks.iter().any(|task| cut(task).is_some()) {
            return Self {
                tasks: Cow::Borrowed(tasks),
                ends: Vec::new(),
            };
        }
        let mut parts = Vec::with_capacity(tasks.len() + 1);
        let mut ends = Vec::with_capacity(tasks.len() + 1);
        for task in tasks {
            let Some([before, after]) = cut(task) else {
                parts.push(task.clone());
                ends.push(true);
                continue;
            };
            parts.push(ExecutionTask {
                tokens: before,
                ..task.clone()
            });
            ends.push(false);
            // The boundary stays named, so the part past it takes no snapshot that would retire
            // the one other requests wait for.
            parts.push(ExecutionTask {
                tokens: after,
                ..task.clone()
            });
            ends.push(true);
        }
        Self {
            tasks: Cow::Owned(parts),
            ends,
        }
    }

    /// The outputs of the step's own tasks, in their order.
    pub(super) fn outputs(&self, outputs: Vec<TaskOutput>) -> Vec<TaskOutput> {
        if self.ends.is_empty() {
            return outputs;
        }
        outputs
            .into_iter()
            .zip(&self.ends)
            .filter_map(|(output, &ends)| ends.then_some(output))
            .collect()
    }
}

/// The parts of a chunk that runs past its boundary. A full readout is never snapshotted.
fn cut(task: &ExecutionTask) -> Option<[ExecutionInput; 2]> {
    if task.tokens.readout() == OutputReadout::Full {
        return None;
    }
    task.tokens.cut_prompt(task.publish_prefix?)
}
