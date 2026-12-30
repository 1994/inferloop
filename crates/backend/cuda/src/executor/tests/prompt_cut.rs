//! Splitting prompt chunks at their snapshot boundary within one step.
use infer_core::{RequestId, Result, StateId};
use infer_executor::CutTasks;
use infer_ir::{
    ExecutionInput, ExecutionTask, ModelOutput, OutputReadout, TaskOutput, TokenBuffer,
};
use std::ops::Range;

fn prefill(
    state: u64,
    range: Range<usize>,
    publish_prefix: Option<usize>,
) -> Result<ExecutionTask> {
    let prompt: TokenBuffer = (0..200).collect();
    Ok(ExecutionTask {
        next_prefix: None,
        generated_tokens: 0,
        plain_greedy: true,
        publish_prefix,
        request: RequestId::ONE,
        state: StateId::new(state)?,
        tokens: ExecutionInput::Prefill {
            span: prompt.span(range)?,
            readout: OutputReadout::Logits,
        },
        sampling: None,
        media: None,
        stage: infer_core::StageId::ONE,
    })
}

fn output(token: u32) -> TaskOutput {
    TaskOutput {
        request: RequestId::ONE,
        output: ModelOutput {
            next_token: Some(token),
            logits: Vec::new(),
            hidden: Vec::new(),
            tokens: Vec::new(),
            audio_pcm24k: Vec::new(),
        },
    }
}

#[test]
fn only_a_chunk_past_its_boundary_is_split() -> Result<()> {
    let tasks = [
        prefill(1, 0..96, Some(96))?,
        prefill(2, 0..100, Some(96))?,
        prefill(3, 0..100, None)?,
    ];
    let cut = CutTasks::new(&tasks, |_| false);
    let parts: Vec<_> = cut
        .tasks
        .iter()
        .map(|task| {
            (
                task.state.get(),
                task.tokens.computed_frontier()..task.tokens.len(),
                task.publish_prefix,
                task.tokens.readout(),
            )
        })
        .collect();
    assert_eq!(
        parts,
        [
            (1, 0..96, Some(96), OutputReadout::Logits),
            (2, 0..96, Some(96), OutputReadout::None),
            (2, 96..100, Some(96), OutputReadout::Logits),
            (3, 0..100, None, OutputReadout::Logits),
        ]
    );
    let kept: Vec<_> = cut
        .outputs((0..4).map(output).collect())
        .into_iter()
        .map(|task| task.output.next_token)
        .collect();
    assert_eq!(kept, [Some(0), Some(2), Some(3)]);
    Ok(())
}

#[test]
fn a_full_readout_is_never_split() -> Result<()> {
    let mut whole = prefill(1, 0..100, Some(96))?;
    if let ExecutionInput::Prefill { readout, .. } = &mut whole.tokens {
        *readout = OutputReadout::Full;
    }
    let tasks = [whole, prefill(2, 0..100, Some(96))?];
    let ends: Vec<_> = CutTasks::new(&tasks, |_| false)
        .tasks
        .iter()
        .map(|task| (task.state.get(), task.tokens.len()))
        .collect();
    assert_eq!(ends, [(1, 100), (2, 96), (2, 100)]);
    Ok(())
}

#[test]
fn a_step_without_an_inner_boundary_borrows_its_tasks() -> Result<()> {
    let tasks = [prefill(1, 0..96, Some(96))?, prefill(2, 0..100, None)?];
    let cut = CutTasks::new(&tasks, |_| false);
    assert_eq!(cut.tasks.as_ptr(), tasks.as_ptr());
    assert_eq!(cut.outputs(vec![output(4), output(5)]).len(), 2);
    Ok(())
}

#[test]
fn a_chunk_that_stores_its_boundary_stays_whole() -> Result<()> {
    let tasks = [prefill(1, 0..100, Some(96))?, prefill(2, 0..100, Some(96))?];
    let cut = CutTasks::new(&tasks, |task| task.state.get() == 1);
    let parts: Vec<_> = cut
        .tasks
        .iter()
        .map(|task| (task.state.get(), task.tokens.len()))
        .collect();
    assert_eq!(parts, [(1, 100), (2, 96), (2, 100)]);
    let kept: Vec<_> = cut
        .outputs((0..3).map(output).collect())
        .into_iter()
        .map(|task| task.output.next_token)
        .collect();
    assert_eq!(kept, [Some(0), Some(2)]);
    Ok(())
}
