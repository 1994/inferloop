//! Completed-step readout assembly and per-sequence output recycling.
use super::arena::StateArena;
use super::io::IdleBufferIo;
use super::probes::ProbeRing;
use super::record::SequenceRecord;
use super::sequence::SequenceState;
use infer_core::{Error, RequestId, Result, StateId, StepId};
use infer_gpu_api::Device;
use infer_ir::{ExecutionTask, ModelOutput, OutputReadout, TaskOutput};

/// Words one plain-greedy readout writes: the token's bits and an all-finite flag.
pub const GREEDY_WORDS: usize = 2;
/// Task metadata a single in-flight ticket can hold.
pub const MAX_TICKET_TASKS: usize = 64;
/// Reusable task-output vectors kept in the completion pool.
pub const COMPLETION_POOL_SIZE: usize = 4;

/// The flag a greedy readout writes when every logit was finite.
const ALL_FINITE: f32 = 1.0;

/// Per-task metadata needed after a step's command buffer completes.
#[derive(Clone, Copy)]
pub struct ReadoutTask {
    pub request: RequestId,
    pub state: StateId,
    pub readout: OutputReadout,
    /// First newly committed token in this step's output rows.
    pub start: usize,
    /// The step left this task's plain-greedy token in its slot of the greedy buffer.
    pub greedy: bool,
}

/// Whether `task` takes its plain-greedy token from the device instead of reading logits back.
#[must_use]
pub fn greedy_readout_for_record(task: &ExecutionTask, record: &SequenceRecord) -> bool {
    task.plain_greedy
        && task.tokens.readout() == OutputReadout::Logits
        && record.readout == OutputReadout::Logits
}

/// Whether `task` takes its plain-greedy token from the device instead of reading logits back.
#[must_use]
pub fn greedy_readout<B: infer_gpu_api::DeviceBuffer>(
    task: &ExecutionTask,
    sequence: &SequenceState<B>,
) -> bool {
    greedy_readout_for_record(task, &sequence.record)
}

/// Reusable per-step output vectors and per-sequence readback spares.
pub struct OutputPool {
    pool: Vec<Vec<TaskOutput>>,
    pool_size: usize,
    task_capacity: usize,
}

impl OutputPool {
    #[must_use]
    pub fn new(pool_size: usize, task_capacity: usize) -> Self {
        Self {
            pool: Vec::with_capacity(pool_size),
            pool_size,
            task_capacity,
        }
    }

    /// Recycle one output's hidden rows into the sequence's spare pool.
    pub fn recycle_output<D: Device>(
        &self,
        arena: &mut StateArena<D>,
        state: StateId,
        mut output: ModelOutput,
    ) {
        if let Some(sequence) = arena.sequence_mut(state) {
            output.hidden.append(&mut sequence.hidden_spares);
            if sequence.readback.is_none() {
                sequence.readback = Some(output);
            }
        }
    }

    /// Keep a completed batch's vector capacity for the next step.
    pub fn recycle_batch(&mut self, mut outputs: Vec<TaskOutput>) {
        outputs.clear();
        if self.pool.len() < self.pool_size {
            self.pool.push(outputs);
        }
    }

    /// Assemble completed outputs, reusing the sequence readback rows and the batch vector.
    /// # Errors
    /// Rejects missing sequences, read failures or probe capture errors.
    pub fn read_outputs<D: IdleBufferIo>(
        &mut self,
        device: &D,
        arena: &mut StateArena<D>,
        step: StepId,
        tasks: &[ReadoutTask],
        greedy: Option<&D::Buffer>,
        mut probes: Option<&mut ProbeRing>,
    ) -> Result<Vec<TaskOutput>> {
        let hidden_width = arena.config().embedding_width;
        let has_lm_head = arena.config().has_lm_head;
        let vocabulary = arena.config().vocab_size;
        let mut outputs = self
            .pool
            .pop()
            .unwrap_or_else(|| Vec::with_capacity(self.task_capacity));
        for (slot, task) in tasks.iter().enumerate() {
            let sequence = arena
                .sequence_mut(task.state)
                .ok_or_else(|| Error::invariant("readback sequence missing"))?;
            let mut output = sequence.readback.take().unwrap_or_else(|| ModelOutput {
                next_token: None,
                logits: Vec::with_capacity(if has_lm_head { vocabulary } else { 0 }),
                hidden: match task.readout {
                    OutputReadout::Full => {
                        Vec::from_fn(sequence.record.capacity, |_| vec![0.0; hidden_width])
                    }
                    OutputReadout::Pooled(_) => vec![vec![0.0; hidden_width]],
                    OutputReadout::Logits | OutputReadout::None => Vec::new(),
                },
                tokens: Vec::new(),
                audio_pcm24k: Vec::new(),
            });
            let rows = match task.readout {
                OutputReadout::Full => sequence.record.tokens.len(),
                OutputReadout::Pooled(_) => 1,
                OutputReadout::Logits | OutputReadout::None => 0,
            };
            while output.hidden.len() > rows {
                if let Some(row) = output.hidden.pop() {
                    sequence.hidden_spares.push(row);
                }
            }
            while output.hidden.len() < rows {
                let mut row = sequence
                    .hidden_spares
                    .pop()
                    .unwrap_or_else(|| vec![0.0; hidden_width]);
                row.resize(hidden_width, 0.0);
                output.hidden.push(row);
            }
            for (index, row) in output.hidden.iter_mut().enumerate() {
                device.read_f32_idle(&sequence.hidden, index * hidden_width, row)?;
            }
            let logits_len = if !has_lm_head
                || matches!(task.readout, OutputReadout::None | OutputReadout::Pooled(_))
            {
                0
            } else {
                vocabulary
            };
            let greedy = task.greedy.then_some((greedy, slot));
            read_decision(device, greedy, &sequence.logits, logits_len, &mut output)?;
            if let Some(ring) = probes.as_deref_mut() {
                ring.capture(device, step, task, sequence, task.start)?;
            }
            outputs.push(TaskOutput {
                request: task.request,
                output,
            });
        }
        Ok(outputs)
    }
}

fn read_decision<D: IdleBufferIo>(
    device: &D,
    greedy: Option<(Option<&D::Buffer>, usize)>,
    logits: &D::Buffer,
    width: usize,
    output: &mut ModelOutput,
) -> Result<()> {
    output.next_token = None;
    if let Some((Some(buffer), slot)) = greedy {
        let mut words = [0.0f32; GREEDY_WORDS];
        device.read_f32_idle(buffer, slot * GREEDY_WORDS, &mut words)?;
        if words[1].to_bits() == ALL_FINITE.to_bits() {
            output.next_token = Some(words[0].to_bits());
            output.logits.clear();
            return Ok(());
        }
    }
    output.logits.resize(width, 0.0);
    if width > 0 {
        device.read_f32_idle(logits, 0, &mut output.logits)?;
    }
    Ok(())
}
