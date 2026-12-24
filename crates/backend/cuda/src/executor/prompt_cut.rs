//! Prompt chunks that run past the position of their prefix snapshot.
//!
//! Recurrent state cannot be taken back to an earlier position, so its snapshot is the state at
//! the end of a graph replay. The engine still hands over the whole chunk, and the executor
//! replays it in two parts within one step: up to the boundary, then the rest. Ending the step
//! at the boundary instead would put a pooled decode step between the parts, which costs almost
//! a full batch's time while the prompt's own slot is still empty.
use infer_ir::{ExecutionTask, OutputReadout, TaskOutput};
use std::borrow::Cow;

/// One step's tasks with every chunk split at a boundary inside it.
pub(super) struct CutTasks<'a> {
    pub tasks: Cow<'a, [ExecutionTask]>,
    /// Whether each task's output belongs to the step; the part before a boundary has none.
    /// Empty when nothing was split.
    ends: Vec<bool>,
}

impl<'a> CutTasks<'a> {
    pub(super) fn new(tasks: &'a [ExecutionTask]) -> Self {
        if !tasks.iter().any(runs_past_boundary) {
            return Self {
                tasks: Cow::Borrowed(tasks),
                ends: Vec::new(),
            };
        }
        let mut parts = Vec::with_capacity(tasks.len() + 1);
        let mut ends = Vec::with_capacity(tasks.len() + 1);
        for task in tasks {
            let cut = task
                .publish_prefix
                .and_then(|boundary| task.tokens.cut_prompt(boundary));
            let Some([before, after]) = cut else {
                parts.push(task.clone());
                ends.push(true);
                continue;
            };
            parts.push(ExecutionTask {
                tokens: before,
                ..task.clone()
            });
            ends.push(false);
            parts.push(ExecutionTask {
                tokens: after,
                publish_prefix: None,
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

fn runs_past_boundary(task: &ExecutionTask) -> bool {
    task.tokens.readout() != OutputReadout::Full
        && task
            .publish_prefix
            .is_some_and(|boundary| boundary < task.tokens.len())
}
