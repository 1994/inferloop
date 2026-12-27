//! Quiesced CUDA execution-state checkpoint capture, validation, and restore.
use super::prefix_state::{
    HostProgramSnapshot, HostSink, ProgramSnapshot, SerializedProgramSnapshot,
};
use super::{CudaExecutor, Sequence};
use crate::constants::MTP_KV_OFFSET;
use crate::device::ColdPath;
use crate::device::asynchronous::block_on;
use infer_core::{Error, ErrorCode, Result, SessionId, StateId};
use infer_executor::{SavedRecord, SequenceRecord, check_checkpoint_size, check_saved_record};
use infer_ir::OutputReadout;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Schema version of serialized CUDA execution checkpoints.
const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

/// Serialized MTP draft snapshot for one sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SerializedDraftSnapshot {
    pub program: Option<SerializedProgramSnapshot>,
    /// IEEE-754 bit patterns of `Speculation::last_hidden`.
    pub hidden_bits: Vec<u32>,
}

/// Serialized state of one live CUDA sequence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct SavedCudaSequence {
    pub capacity: usize,
    pub readout: OutputReadout,
    pub allow_speculation: bool,
    pub session: Option<SessionId>,
    pub history: Vec<u32>,
    /// IEEE-754 bit patterns of each retained hidden vector.
    pub hidden_bits: Vec<Vec<u32>>,
    pub rotary_base: usize,
    pub media_prompt_len: usize,
    pub target: Option<SerializedProgramSnapshot>,
    pub draft: Option<SerializedDraftSnapshot>,
}

/// Serialized snapshot of every live sequence in a quiesced [`CudaExecutor`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(super) struct CudaCheckpoint {
    pub schema: u32,
    pub identity: String,
    pub sequences: BTreeMap<StateId, SavedCudaSequence>,
}

struct StagedDraft {
    program: Option<HostProgramSnapshot>,
    hidden: Vec<f32>,
}

pub(super) struct StagedSequence {
    id: StateId,
    saved: SavedCudaSequence,
    hidden: Vec<Vec<f32>>,
    target: Option<HostProgramSnapshot>,
    draft: Option<StagedDraft>,
}

fn encode_f32_slice(values: &[f32]) -> Result<Vec<u32>> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            ErrorCode::Backend,
            "non-finite hidden state in CUDA checkpoint",
        ));
    }
    Ok(values.iter().copied().map(f32::to_bits).collect())
}

fn decode_f32_slice(bits: &[u32]) -> Result<Vec<f32>> {
    let values: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::invalid("non-finite hidden state in CUDA checkpoint"));
    }
    Ok(values)
}

/// Active device-side state that independently blocks checkpointing a live CUDA sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SequenceExportKind {
    Plain,
    Poisoned,
    LiveMedia,
    DraftRing,
}

/// Live sequence preconditions validated before copying device state into a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ExportPreconditions<'a> {
    pub record: &'a SequenceRecord,
    pub vocab_size: usize,
    pub media_prompt_len: usize,
    pub kind: SequenceExportKind,
}

/// Validate that a live CUDA sequence can be exported into a restorable checkpoint.
///
/// Multimodal sequences are rejected at save time whether media embeddings are still attached
/// (`LiveMedia`), media prefill has already completed (`media_prompt_len != 0`), or the history
/// carries process-local media-tagged prefix keys from `MediaPlan::identity` (including 1D media
/// prefix reuse where `media_prompt_len == 0`).
pub(super) fn validate_export_preconditions(pre: ExportPreconditions<'_>) -> Result<()> {
    match pre.kind {
        SequenceExportKind::Poisoned => {
            return Err(Error::invariant("cannot checkpoint poisoned CUDA sequence"));
        }
        SequenceExportKind::LiveMedia => {
            return Err(Error::unsupported(
                "multimodal sequence checkpoint is not supported",
            ));
        }
        SequenceExportKind::DraftRing | SequenceExportKind::Plain => {}
    }
    if pre.media_prompt_len != 0 {
        return Err(Error::unsupported(
            "multimodal sequence checkpoint is not supported",
        ));
    }
    pre.record.check_checkpointable(pre.vocab_size)?;
    if pre.kind == SequenceExportKind::DraftRing {
        return Err(Error::unsupported(
            "pooled draft ring checkpoint is not supported",
        ));
    }
    Ok(())
}

fn validate_and_stage_sequence(
    id: StateId,
    saved: &SavedCudaSequence,
    vocab_size: usize,
) -> Result<StagedSequence> {
    check_saved_record(
        SavedRecord {
            capacity: saved.capacity,
            tokens: &saved.history,
            media_prompt_len: saved.media_prompt_len,
        },
        vocab_size,
    )?;
    let hidden = saved
        .hidden_bits
        .iter()
        .map(|row| decode_f32_slice(row))
        .collect::<Result<Vec<_>>>()?;
    let target = match (saved.history.is_empty(), saved.target.as_ref()) {
        (true, None) => None,
        (false, Some(program)) => {
            if program.position != saved.history.len() {
                return Err(Error::invalid(
                    "CUDA checkpoint target position does not match history",
                ));
            }
            Some(HostProgramSnapshot::from_serialized(program)?)
        }
        _ => {
            return Err(Error::invalid(
                "CUDA checkpoint target presence does not match history",
            ));
        }
    };
    let draft = match saved.draft.as_ref() {
        None => None,
        Some(draft) => {
            let draft_covered = saved.history.len().saturating_sub(MTP_KV_OFFSET);
            let program = match (draft_covered == 0, draft.program.as_ref()) {
                (true, None) => None,
                (false, Some(program)) => {
                    if program.position != draft_covered {
                        return Err(Error::invalid(
                            "CUDA checkpoint draft position does not match history",
                        ));
                    }
                    Some(HostProgramSnapshot::from_serialized(program)?)
                }
                _ => {
                    return Err(Error::invalid(
                        "CUDA checkpoint draft presence does not match history",
                    ));
                }
            };
            Some(StagedDraft {
                program,
                hidden: decode_f32_slice(&draft.hidden_bits)?,
            })
        }
    };
    Ok(StagedSequence {
        id,
        saved: saved.clone(),
        hidden,
        target,
        draft,
    })
}

pub(super) fn validate_and_stage_checkpoint(
    checkpoint: &CudaCheckpoint,
    expected_identity: &str,
    maximum_states: usize,
    vocab_size: usize,
) -> Result<Vec<StagedSequence>> {
    if checkpoint.schema != CHECKPOINT_SCHEMA_VERSION {
        return Err(Error::invalid("unsupported CUDA checkpoint schema"));
    }
    if checkpoint.identity != expected_identity {
        return Err(Error::invalid("CUDA checkpoint model identity mismatch"));
    }
    if checkpoint.sequences.len() > maximum_states {
        return Err(Error::new(
            ErrorCode::Capacity,
            "CUDA checkpoint exceeds maximum state count",
        ));
    }
    checkpoint
        .sequences
        .iter()
        .map(|(&id, saved)| validate_and_stage_sequence(id, saved, vocab_size))
        .collect()
}

impl CudaExecutor {
    fn export_draft_snapshot(
        &self,
        sequence: &Sequence,
        covered: usize,
    ) -> Result<Option<SerializedDraftSnapshot>> {
        let Some(spec) = sequence.speculation.as_ref() else {
            return Ok(None);
        };
        let draft_covered = covered.saturating_sub(MTP_KV_OFFSET);
        let program = if draft_covered == 0 {
            None
        } else {
            let device = self.loaded.device();
            let snap = match (
                sequence
                    .slot
                    .as_ref()
                    .map(|lease| lease.slot)
                    .or(sequence.home),
                self.drafter.pool(),
                self.loaded.draft_graph(),
            ) {
                (Some(slot), Some(pool), Some(draft_graph)) => {
                    let (states, fp8) = pool.export(slot, draft_covered, None, device)?;
                    ProgramSnapshot::from_parts(states, fp8, draft_graph, draft_covered)?
                }
                (_, _, Some(draft_graph)) => block_on(ProgramSnapshot::capture_async(
                    device,
                    &spec.program,
                    draft_graph,
                    draft_covered,
                ))?,
                _ => {
                    return Err(Error::invariant(
                        "draft graph missing during checkpoint export",
                    ));
                }
            };
            let host = snap
                .to_host(&mut HostSink::Readable(device.tile()), None)?
                .ok_or_else(|| Error::invariant("draft checkpoint host export unavailable"))?;
            Some(host.to_serialized()?)
        };
        let slot = sequence
            .slot
            .as_ref()
            .map(|lease| lease.slot)
            .or(sequence.home);
        let hidden = match (slot, self.drafter.pool()) {
            (Some(slot), Some(pool)) if pool.has_device_hidden(slot) => {
                block_on(pool.read_slot_hidden_async(self.loaded.device(), slot))?
            }
            _ => spec.last_hidden.clone(),
        };
        Ok(Some(SerializedDraftSnapshot {
            program,
            hidden_bits: encode_f32_slice(&hidden)?,
        }))
    }

    fn export_sequence(&self, sequence: &Sequence) -> Result<SavedCudaSequence> {
        let kind = if sequence.poisoned {
            SequenceExportKind::Poisoned
        } else if sequence.media.is_some() {
            SequenceExportKind::LiveMedia
        } else if sequence.draft.is_some() {
            SequenceExportKind::DraftRing
        } else {
            SequenceExportKind::Plain
        };
        validate_export_preconditions(ExportPreconditions {
            record: &sequence.record,
            vocab_size: self.model().vocab_size,
            media_prompt_len: sequence.media_prompt_len,
            kind,
        })?;
        let hidden_bits = sequence
            .hidden
            .iter()
            .map(|row| encode_f32_slice(row))
            .collect::<Result<Vec<_>>>()?;
        let device = self.loaded.device();
        let covered = sequence.record.tokens.len();
        let target = if covered == 0 {
            None
        } else {
            let snap = if let Some(slot) = sequence
                .slot
                .as_ref()
                .map(|lease| lease.slot)
                .or(sequence.home)
            {
                let pool = self
                    .slots
                    .as_ref()
                    .ok_or_else(|| Error::invariant("slot pool missing during checkpoint"))?;
                let (states, fp8) = pool.export(slot, covered, None, device)?;
                ProgramSnapshot::from_parts(states, fp8, self.loaded.graph(), covered)?
            } else {
                block_on(ProgramSnapshot::capture_async(
                    device,
                    &sequence.program,
                    self.loaded.graph(),
                    covered,
                ))?
            };
            let host = snap
                .to_host(&mut HostSink::Readable(device.tile()), None)?
                .ok_or_else(|| Error::invariant("checkpoint host export unavailable"))?;
            Some(host.to_serialized()?)
        };
        let draft = self.export_draft_snapshot(sequence, covered)?;
        Ok(SavedCudaSequence {
            capacity: sequence.record.capacity,
            readout: sequence.record.readout,
            allow_speculation: sequence.speculation.is_some(),
            session: sequence.record.session,
            history: sequence.record.tokens.clone(),
            hidden_bits,
            rotary_base: sequence.rotary_base,
            media_prompt_len: sequence.media_prompt_len,
            target,
            draft,
        })
    }

    /// Capture every live sequence's state into a self-contained JSON checkpoint, first folding
    /// deferred replay records into the slot states.
    /// # Errors
    /// Rejects non-idle/fatal executors, poisoned/multimodal/pooled-draft/encoder states, non-finite
    /// values, or device copy failures.
    pub(super) fn capture_execution_state(&mut self) -> Result<Option<Vec<u8>>> {
        self.idle()?;
        if self.loaded.is_encoder() {
            if !self.encoder_states.is_empty() {
                return Err(Error::unsupported(
                    "encoder state checkpoint is not supported",
                ));
            }
            let empty = CudaCheckpoint {
                schema: CHECKPOINT_SCHEMA_VERSION,
                identity: self.identity.clone(),
                sequences: BTreeMap::new(),
            };
            return Ok(Some(
                serde_json::to_vec(&empty).map_err(|e| Error::invalid(e.to_string()))?,
            ));
        }
        // Replay rings defer delta-state commits; fold them so each slot's state is whole.
        if let Some(pool) = self.slots.as_mut() {
            pool.settle_all(self.loaded.device())?;
        }
        let mut sequences = BTreeMap::new();
        for (&id, sequence) in &self.states {
            sequences.insert(id, self.export_sequence(sequence)?);
        }
        let checkpoint = CudaCheckpoint {
            schema: CHECKPOINT_SCHEMA_VERSION,
            identity: self.identity.clone(),
            sequences,
        };
        Ok(Some(
            serde_json::to_vec(&checkpoint).map_err(|e| Error::invalid(e.to_string()))?,
        ))
    }

    fn apply_staged_sequence(&mut self, staged: StagedSequence) -> Result<()> {
        let StagedSequence {
            id,
            saved,
            hidden,
            target,
            draft,
        } = staged;
        self.reserve(id, saved.capacity, saved.readout, saved.allow_speculation)?;
        self.set_session(id, saved.session);
        self.prepare_execution()?;
        let device = self.loaded.device().clone();
        let target_snap = target
            .as_ref()
            .map(|host| host.to_device(&device))
            .transpose()?;
        let draft_snap = draft
            .as_ref()
            .and_then(|d| d.program.as_ref())
            .map(|host| host.to_device(&device))
            .transpose()?;
        let sequence = self
            .states
            .get_mut(&id)
            .ok_or_else(|| Error::invariant("restored CUDA sequence missing"))?;
        let covered = saved.history.len();
        let draft_covered = covered.saturating_sub(MTP_KV_OFFSET);
        if let Some(snap) = &target_snap {
            if let Some(slot) = sequence.home {
                let pool = self
                    .slots
                    .as_mut()
                    .ok_or_else(|| Error::invariant("slot pool missing during restore"))?;
                // Admission leased one page; the restored rows need all of theirs.
                let draft_rows = if draft_snap.is_some() {
                    draft_covered
                } else {
                    0
                };
                if !pool.grow(slot, covered, &device)?
                    || !self.drafter.grow_pages(slot, draft_rows, &device)?
                {
                    return Err(Error::new(
                        ErrorCode::Capacity,
                        "slot pages for a restored checkpoint are exhausted",
                    ));
                }
                snap.bind_slot(
                    &device,
                    pool,
                    (slot, &mut sequence.program),
                    (&saved.history, covered),
                )?;
                if let Some(lease) = &mut sequence.slot {
                    lease.position = covered;
                }
            } else {
                snap.restore(&device, &mut sequence.program, covered)?;
            }
        }
        if let (Some(spec), Some(staged_draft)) = (&mut sequence.speculation, draft) {
            if let Some(snap) = &draft_snap {
                if let (Some(slot), Some(pool)) = (sequence.home, self.drafter.pool_mut()) {
                    snap.bind_slot(
                        &device,
                        pool,
                        (slot, &mut spec.program),
                        (&saved.history[..draft_covered], draft_covered),
                    )?;
                } else {
                    snap.restore(&device, &mut spec.program, draft_covered)?;
                }
            }
            spec.last_hidden = staged_draft.hidden;
            spec.timeline.reset();
            spec.adaptive.reset();
        }
        sequence.record.tokens = saved.history;
        sequence.hidden = hidden;
        sequence.rotary_base = saved.rotary_base;
        sequence.media_prompt_len = saved.media_prompt_len;
        Ok(())
    }

    /// Validate a serialized checkpoint against this backend, then replace live sequences.
    ///
    /// Validation and budget checking run fully before any live sequence is released so corrupt,
    /// foreign, or oversized payloads leave existing state untouched.
    /// # Errors
    /// Rejects non-idle/fatal executors, invalid/oversized/foreign payloads, over-budget state
    /// sets, or device copy failures.
    pub(super) fn restore_execution_state(&mut self, data: Option<&[u8]>) -> Result<()> {
        self.idle()?;
        let data = data.ok_or_else(|| Error::invalid("CUDA checkpoint required"))?;
        check_checkpoint_size(data.len(), self.budget)?;
        let saved: CudaCheckpoint =
            serde_json::from_slice(data).map_err(|e| Error::invalid(e.to_string()))?;
        let staged = validate_and_stage_checkpoint(
            &saved,
            &self.identity,
            self.maximum_states,
            self.model().vocab_size,
        )?;
        if self.loaded.is_encoder() {
            if !staged.is_empty() {
                return Err(Error::unsupported(
                    "encoder state checkpoint is not supported",
                ));
            }
            return Ok(());
        }
        let mut required = 0_u64;
        for entry in &staged {
            let private_verification = self.private_verification_for(
                entry.saved.capacity,
                entry.saved.readout,
                entry.saved.allow_speculation,
            );
            let quote = self.reservation_budget(
                entry.saved.capacity,
                entry.saved.readout,
                private_verification,
            )?;
            required = required
                .checked_add(quote)
                .ok_or_else(|| Error::invalid("CUDA checkpoint budget overflow"))?;
        }
        if required > self.budget {
            return Err(Error::new(
                ErrorCode::Capacity,
                "CUDA checkpoint state exceeds budget",
            ));
        }
        let existing: Vec<StateId> = self.states.keys().copied().collect();
        for id in existing {
            self.release(id)?;
        }
        for entry in staged {
            if let Err(error) = self.apply_staged_sequence(entry) {
                // A failed restore leaves no sequence behind, not even those already applied.
                let applied: Vec<StateId> = self.states.keys().copied().collect();
                for id in applied {
                    if let Err(release) = self.release(id) {
                        tracing::warn!(target: "infer::executor", %release,
                            "a sequence of a failed restore was not released");
                    }
                }
                let _ = self.loaded.device().drain(ColdPath::checkpoint());
                if error.code == ErrorCode::Backend {
                    self.fatal = Some(error.clone());
                }
                return Err(error);
            }
        }
        Ok(())
    }
}
