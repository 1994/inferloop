//! Option-A multi-stage pipeline lane state, link-credit accounting, and stage selection.
use infer_core::{Error, FinishReason, ProgramId, Result, StageId, StateId};
use infer_ir::{ExecutionProgram, ExecutionRole, Pipeline};
use std::collections::BTreeMap;

/// Runtime state of one stage lane owned by a multi-stage request.
#[derive(Debug, Clone)]
pub struct StageLaneState {
    pub stage: StageId,
    pub program: ProgramId,
    pub state: StateId,
    pub role: ExecutionRole,
    pub consumed_rows: usize,
    pub produced_rows: usize,
    pub finished: bool,
    pub flush_pending: bool,
    pub playback_deadline_us: Option<u64>,
}

/// Credit-bounded device ring state connecting a producer tap to a consumer stage.
#[derive(Debug, Clone)]
pub struct LinkCreditState {
    pub from_stage: StageId,
    pub to_stage: StageId,
    pub capacity_rows: usize,
    pub buffered_rows: usize,
    pub producer_eof: bool,
}

/// Selected runnable lane for a single `RequestQueue` entry.
#[derive(Debug, Clone, Copy)]
pub struct SelectedLane {
    pub program: ProgramId,
    pub state: StateId,
    pub role: ExecutionRole,
    pub remaining_rows: usize,
    pub link_capacity_rows: Option<usize>,
    pub playback_deadline_us: Option<u64>,
}

/// Per-request state across every stage and link in a multi-stage [`Pipeline`].
#[derive(Debug, Clone)]
pub struct PipelineRequestState {
    pub lanes: Vec<StageLaneState>,
    pub links: Vec<LinkCreditState>,
    pub active_stage: Option<StageId>,
    pub audio_frames: usize,
    pub terminal_reason: Option<FinishReason>,
}

impl PipelineRequestState {
    /// Initialize per-stage lanes and empty link-credit rings for a newly admitted request.
    ///
    /// # Errors
    /// Returns an invariant error if any pipeline stage lacks a matching lane reservation.
    pub(crate) fn new(
        pipeline: &Pipeline,
        lane_ids: &[(StageId, StateId)],
        programs: &BTreeMap<StageId, ExecutionProgram>,
    ) -> Result<Self> {
        let mut lanes = Vec::with_capacity(pipeline.stages().len());
        for stage in pipeline.stages() {
            let state = lane_ids
                .iter()
                .find(|(id, _)| *id == stage.id())
                .map(|(_, st)| *st)
                .ok_or_else(|| Error::invariant("missing reserved pipeline lane state"))?;
            let program = programs
                .get(&stage.id())
                .map(|p| p.id)
                .ok_or_else(|| Error::invariant("missing compiled pipeline stage program"))?;
            let role = if stage.id() == StageId::ONE {
                ExecutionRole::Prefill
            } else {
                ExecutionRole::Forward
            };
            lanes.push(StageLaneState {
                stage: stage.id(),
                program,
                state,
                role,
                consumed_rows: 0,
                produced_rows: 0,
                finished: false,
                flush_pending: false,
                playback_deadline_us: None,
            });
        }
        let links = pipeline
            .links()
            .iter()
            .map(|link| LinkCreditState {
                from_stage: link.from.0,
                to_stage: link.to,
                capacity_rows: link.capacity_rows,
                buffered_rows: 0,
                producer_eof: false,
            })
            .collect();
        Ok(Self {
            lanes,
            links,
            active_stage: None,
            audio_frames: 0,
            terminal_reason: None,
        })
    }

    /// Look up a mutable lane by its stage identity.
    pub(crate) fn lane_mut(&mut self, stage: StageId) -> Option<&mut StageLaneState> {
        self.lanes.iter_mut().find(|lane| lane.stage == stage)
    }

    /// Free credit capacity across all outgoing links of `stage`, or `None` for terminal stages.
    pub(crate) fn outgoing_free_rows(&self, stage: StageId) -> Option<usize> {
        self.links
            .iter()
            .filter(|link| link.from_stage == stage)
            .map(|link| link.capacity_rows.saturating_sub(link.buffered_rows))
            .min()
    }

    /// Whether every incoming link of `stage` has reached end-of-stream and drained its rows.
    pub(crate) fn incoming_drained(&self, stage: StageId) -> bool {
        let mut saw_incoming = false;
        let all_done = self
            .links
            .iter()
            .filter(|link| link.to_stage == stage)
            .all(|link| {
                saw_incoming = true;
                link.producer_eof && link.buffered_rows == 0
            });
        saw_incoming && all_done
    }

    /// Whether every incoming link of `stage` has reached end-of-stream.
    pub(crate) fn incoming_eof(&self, stage: StageId) -> bool {
        let mut saw_incoming = false;
        let all_eof = self
            .links
            .iter()
            .filter(|link| link.to_stage == stage)
            .all(|link| {
                saw_incoming = true;
                link.producer_eof
            });
        saw_incoming && all_eof
    }

    /// Select the next runnable stage lane, preferring downstream stages with buffered input.
    ///
    /// When no downstream stage can execute yet and an upstream stage is blocked on a full
    /// outgoing ring, returns that upstream lane with `link_capacity_rows = Some(0)` so the
    /// scheduler records `DeferReason::LinkCapacity`.
    pub(crate) fn select_runnable(
        &self,
        stage_one_role: ExecutionRole,
        stage_one_remaining: usize,
    ) -> Option<SelectedLane> {
        let mut best_consumer: Option<SelectedLane> = None;
        let mut blocked_producer: Option<SelectedLane> = None;
        for lane in self.lanes.iter().rev() {
            if lane.finished {
                continue;
            }
            let free = self.outgoing_free_rows(lane.stage);
            let candidate = if lane.stage == StageId::ONE {
                Some(SelectedLane {
                    program: lane.program,
                    state: lane.state,
                    role: stage_one_role,
                    remaining_rows: stage_one_remaining,
                    link_capacity_rows: free,
                    playback_deadline_us: lane.playback_deadline_us,
                })
            } else {
                self.downstream_candidate(lane, free)
            };
            let Some(sel) = candidate else {
                continue;
            };
            if sel.link_capacity_rows == Some(0) {
                blocked_producer.get_or_insert(sel);
                continue;
            }
            if lane.stage == StageId::ONE {
                return best_consumer.or(Some(sel));
            }
            let replace = best_consumer.as_ref().is_none_or(|cur| {
                deadline_rank(sel.playback_deadline_us) < deadline_rank(cur.playback_deadline_us)
            });
            if replace {
                best_consumer = Some(sel);
            }
        }
        best_consumer.or(blocked_producer)
    }

    fn downstream_candidate(
        &self,
        lane: &StageLaneState,
        free: Option<usize>,
    ) -> Option<SelectedLane> {
        let mut saw_in = false;
        let mut min_buffered = usize::MAX;
        let mut all_eof = true;
        for link in self.links.iter().filter(|l| l.to_stage == lane.stage) {
            saw_in = true;
            if link.buffered_rows == 0 && !link.producer_eof {
                return None;
            }
            min_buffered = min_buffered.min(link.buffered_rows);
            all_eof &= link.producer_eof;
        }
        if !saw_in {
            return None;
        }
        let remaining_rows = if min_buffered > 0 {
            min_buffered
        } else if lane.flush_pending && all_eof {
            1
        } else {
            return None;
        };
        Some(SelectedLane {
            program: lane.program,
            state: lane.state,
            role: lane.role,
            remaining_rows,
            link_capacity_rows: free,
            playback_deadline_us: lane.playback_deadline_us,
        })
    }

    /// Record rows produced by `stage` across every outgoing link, optionally marking EOF.
    pub(crate) fn record_produced(&mut self, stage: StageId, rows: usize, eof: bool) {
        if let Some(lane) = self.lane_mut(stage) {
            lane.produced_rows = lane.produced_rows.saturating_add(rows);
            if eof {
                lane.finished = true;
            }
        }
        for link in &mut self.links {
            if link.from_stage == stage {
                link.buffered_rows = link
                    .buffered_rows
                    .saturating_add(rows)
                    .min(link.capacity_rows);
                if eof {
                    link.producer_eof = true;
                }
            }
        }
        if eof {
            let downstream_ids: Vec<StageId> = self
                .links
                .iter()
                .filter(|link| link.from_stage == stage)
                .map(|link| link.to_stage)
                .collect();
            for to_id in downstream_ids {
                if self.incoming_drained(to_id)
                    && let Some(lane) = self.lane_mut(to_id)
                {
                    lane.flush_pending = true;
                }
            }
        }
    }

    /// Record rows consumed by `stage` from every incoming link and return whether it finished.
    pub(crate) fn record_consumed(&mut self, stage: StageId, rows: usize) -> bool {
        let mut drained = false;
        for link in &mut self.links {
            if link.to_stage == stage {
                let take = rows.min(link.buffered_rows);
                link.buffered_rows -= take;
                drained |= link.producer_eof && link.buffered_rows == 0;
            }
        }
        let all_drained = self.incoming_drained(stage);
        if let Some(lane) = self.lane_mut(stage) {
            lane.consumed_rows = lane.consumed_rows.saturating_add(rows);
            if all_drained && (!lane.flush_pending || rows > 0 || !drained) {
                lane.flush_pending = false;
                lane.finished = true;
                return true;
            }
        }
        false
    }

    /// Whether the final stage in the pipeline has finished.
    pub(crate) fn terminal_finished(&self) -> bool {
        self.lanes.last().is_some_and(|lane| lane.finished)
    }

    /// All physical/logical lane state IDs owned by this request.
    pub(crate) fn state_ids(&self) -> Vec<(StageId, StateId)> {
        self.lanes.iter().map(|l| (l.stage, l.state)).collect()
    }
}

const fn deadline_rank(deadline: Option<u64>) -> (u8, u64) {
    match deadline {
        Some(us) => (0, us),
        None => (1, u64::MAX),
    }
}
