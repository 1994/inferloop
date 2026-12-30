//! Request-owned state and its immutable scheduling projection.
use crate::CompletedRequest;
use crate::RequestStatus;
use crate::pipeline::multistage::PipelineRequestState;
use crate::pipeline::scheduling::prefix_flight::PrefixAnchor;
use infer_core::credits::CreditLease;
use infer_core::{CancelSource, ErrorCode, FinishReason, RequestStage, StateId};
use infer_ir::{AdmissionDecision, CanonicalRequest, ModelOutput, WorkloadPlan};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RequestRecord {
    #[serde(default)]
    pub constraint: Option<infer_spi::ConstraintHandle>,
    pub request: Arc<CanonicalRequest>,
    pub tenant: Arc<str>,
    #[serde(skip)]
    pub host_lease: Option<CreditLease>,
    #[serde(skip)]
    pub byte_lease: Option<CreditLease>,
    /// Prepared media is device-bound request state; it is never serialized into a checkpoint.
    #[serde(skip)]
    pub media: Option<Arc<infer_ir::MediaPlan>>,
    pub plan: WorkloadPlan,
    pub state: Option<StateId>,
    pub status: RequestStatus,
    pub progress_epoch: u64,
    pub unit: usize,
    pub prefill_done: usize,
    pub prefill_target: usize,
    pub preemptions: u64,
    pub cached_tokens: usize,
    #[serde(default)]
    pub prefix_attempted: bool,
    /// Monotonic `Engine::prefix_publish_epoch` observed on the last prefix lookup for this
    /// request; a newer publication lets an unstarted request retry prefix reuse once.
    #[serde(skip)]
    pub prefix_retry_epoch: u64,
    /// Opening-page fingerprint for dynamic in-flight prefix coalescing across concurrent requests.
    #[serde(skip)]
    pub prefix_anchor: Option<PrefixAnchor>,
    /// Dynamic shared-prefix publish boundary installed when a concurrent follower coalesces
    /// behind this leader; cleared once the chunk reaching it completes.
    #[serde(skip)]
    pub coalesce_stop: Option<usize>,
    /// Prompt token position the currently running prefill chunk will reach when it finishes.
    #[serde(skip)]
    pub inflight_prefill_end: Option<usize>,
    /// Whether the currently running prefill chunk requested backend prefix publication.
    #[serde(skip)]
    pub inflight_publish_prefix: bool,
    /// Cumulative microseconds this request waited deferred behind a shared-prefix leader.
    #[serde(skip)]
    pub coalesce_wait_us: u64,
    /// The request's prefix boundary rounded down to a page: the prompt chunk that reaches it
    /// stops there so the backend can keep the covered prefix.
    #[serde(default)]
    pub prefix_stop: Option<usize>,
    /// How the backend keeps a snapshot at `prefix_stop`.
    #[serde(default)]
    pub prefix_cut: PrefixCut,
    pub context: TokenContext,
    pub generated: infer_ir::TokenBuffer,
    pub outputs: Vec<ModelOutput>,
    pub completed: Option<CompletedRequest>,
    pub pending_finish: Option<FinishReason>,
    pub accepted_us: u64,
    pub first_token_us: Option<u64>,
    pub last_token_us: Option<u64>,
    pub max_tpot_us: Option<u64>,
    #[serde(default)]
    pub last_service_us: u64,
    #[serde(default)]
    pub admission: AdmissionDecision,
    /// How the request ended, for its one terminal log line. Diagnostic only: it never changes
    /// execution, so a checkpoint does not carry it.
    #[serde(skip)]
    pub termination: Termination,
    /// The backend has not acknowledged this request's reservation, so it holds no state for it
    /// yet. Checkpoints are taken with no reservation pending, so a restored record never has it.
    #[serde(skip)]
    pub reservation_pending: bool,
    /// Per-stage lanes and link-credit rings when executing a multi-stage pipeline request;
    /// `None` for single-stage requests.
    #[serde(skip)]
    pub(crate) pipeline_lanes: Option<Box<PipelineRequestState>>,
}

/// Where a prompt chunk stands relative to the prefix snapshot the backend keeps at a boundary.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum PrefixCut {
    /// The snapshot is the state at the end of a chunk, so a chunk ends at the boundary.
    #[default]
    ChunkEnd,
    /// The backend keeps the rows before the boundary from a chunk that runs through it.
    InsideChunk,
}

impl PrefixCut {
    /// The cut a backend supports, from `BackendDescription::snapshots_inside_chunk`.
    #[must_use]
    pub const fn from_backend(inside: bool) -> Self {
        if inside {
            Self::InsideChunk
        } else {
            Self::ChunkEnd
        }
    }
}

/// Diagnostic facts about a request's ending that `FinishReason` does not hold.
///
/// Each is written once, where the ending is decided, and read once by the terminal log line and
/// the finish event; none of them takes part in scheduling or recovery.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Termination {
    /// Who cancelled the request, when it was cancelled.
    pub cancel: Option<CancelSource>,
    /// The error code behind a `FinishReason::Failed`.
    pub error: Option<ErrorCode>,
    /// Where the request was when its ending was decided.
    pub stage: Option<RequestStage>,
    /// When the request was first dispatched to the backend.
    pub first_dispatch_us: Option<u64>,
}

impl RequestRecord {
    /// The prompt's prefix-cache key: a media prompt's identity, whose media positions carry
    /// content keys, or the prompt tokens themselves.
    #[must_use]
    pub fn prefix_key(&self) -> &infer_ir::TokenBuffer {
        self.media
            .as_ref()
            .map_or(&self.context.prompt, |media| media.identity())
    }
    /// The longest cached prefix this request may resume from: one token of its context stays to
    /// run. For media that is a prompt token, since the positions of all that follows come from
    /// the media plan, which only prompt steps carry.
    #[must_use]
    pub fn reusable_prefix_limit(&self) -> usize {
        let prompt = self.context.prompt.len();
        if self.media.is_some() {
            prompt.saturating_sub(1)
        } else {
            self.context.len().saturating_sub(1).min(prompt)
        }
    }
    /// Where the next prompt chunk must stop: the prefix stop while it is still ahead, then the
    /// end of the prompt, then the end of the context.
    #[must_use]
    pub fn prefill_end(&self) -> usize {
        self.pending_prefix_stop().unwrap_or_else(|| {
            if self.prefill_done < self.context.prompt.len() {
                self.context.prompt.len()
            } else {
                self.context.len()
            }
        })
    }
    /// The earliest pending prefix publish boundary while prefill has not reached it.
    #[must_use]
    pub fn pending_prefix_stop(&self) -> Option<usize> {
        let coalesce = self.coalesce_stop.filter(|stop| self.prefill_done < *stop);
        let explicit = self
            .prefix_stop
            .filter(|stop| self.prefix_cut == PrefixCut::ChunkEnd && self.prefill_done < *stop);
        match (coalesce, explicit) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    }
    /// The prefix publish boundary a prompt chunk of `count` tokens reaches: its end when that is
    /// a pending boundary, else a prefix stop the chunk runs through when the backend snapshots
    /// inside a chunk.
    #[must_use]
    pub fn chunk_prefix_publish(&self, count: usize) -> Option<usize> {
        let end = self.prefill_done.checked_add(count)?;
        if self.coalesce_stop == Some(end) || self.prefix_stop == Some(end) {
            return Some(end);
        }
        self.prefix_stop.filter(|stop| {
            self.prefix_cut == PrefixCut::InsideChunk
                && (self.prefill_done + 1..=end).contains(stop)
        })
    }
    /// The nearest prefix publish boundary a prompt chunk of `count` tokens does not reach yet.
    #[must_use]
    pub fn next_prefix_publish(&self, count: usize) -> Option<usize> {
        let end = self.prefill_done.checked_add(count)?;
        [self.coalesce_stop, self.prefix_stop]
            .into_iter()
            .flatten()
            .filter(|stop| *stop > end)
            .min()
    }
}

/// Prompt storage is shared; generated payload has one mutable owner in `RequestRecord`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenContext {
    pub prompt: infer_ir::TokenBuffer,
    tail_len: usize,
}
impl TokenContext {
    #[must_use]
    pub const fn new(prompt: infer_ir::TokenBuffer) -> Self {
        Self {
            prompt,
            tail_len: 0,
        }
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.prompt.len() + self.tail_len
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// # Errors
    /// Rejects corrupted context length rather than wrapping its position.
    pub fn append(&mut self) -> infer_core::Result<()> {
        self.tail_len = self
            .tail_len
            .checked_add(1)
            .filter(|tail| self.prompt.len().checked_add(*tail).is_some())
            .ok_or_else(|| infer_core::Error::invariant("token context position overflow"))?;
        Ok(())
    }
    #[must_use]
    pub const fn generated_len(&self) -> usize {
        self.tail_len
    }
}
