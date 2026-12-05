//! Handle responsibilities.
use super::{
    Command, RuntimeHandle, ServedModel, SubmitItem, async_mpsc, mpsc, oneshot, preparation_bytes,
};
use crate::cpu::CpuContext;
use crate::cpu::CpuInspection;
use crate::cpu::CpuPool;
use crate::ingress::Abandon;
use infer_core::{Error, ErrorCode, RequestId, RequestStage, Result};
use infer_ir::{CanonicalRequest, PleVision};
use infer_observe::{ObservationQuery, trace::TraceContext};
use infer_runtime::{EngineOutput, RuntimeInspection};
use std::future::Future;
use std::sync::atomic::Ordering as AtomicOrdering;
use std::{time::Duration, time::Instant};
use tokio::time::timeout;

/// Capacity of the output channel carrying each accepted request's engine events.
const OUTPUT_CHANNEL_CAPACITY: usize = 16;
/// Staging budget reserved for a metrics observation response, in bytes.
const METRICS_RESPONSE_BUDGET_BYTES: usize = 64 << 10;
/// Staging budget reserved for a diagnostics observation response, in bytes.
const DIAGNOSTICS_RESPONSE_BUDGET_BYTES: usize = 2 << 20;
/// Staging bytes reserved per requested semantic event.
const EVENT_RESPONSE_BYTES: usize = 1024;
/// Fixed staging bytes reserved for an event query in addition to its per-event budget.
const EVENTS_RESPONSE_BASE_BYTES: usize = 256 << 10;
/// Staging bytes reserved per requested device timeline; a node-level step holds one segment
/// per dataflow node, so this covers a few thousand.
const DEVICE_TIMELINE_RESPONSE_BYTES: usize = 512 << 10;
/// Seconds to wait for the actor to acknowledge shutdown.
const SHUTDOWN_ACK_TIMEOUT_SECS: u64 = 5;

impl RuntimeHandle {
    #[must_use]
    pub fn vocabulary(&self) -> usize {
        self.preparer.vocabulary()
    }
    /// Immutable served-model identity and concurrency envelope captured at actor startup.
    #[must_use]
    pub fn served(&self) -> &ServedModel {
        &self.served
    }
    /// Vision geometry attached to a multimodal encoder model, when present.
    #[must_use]
    pub fn encoder_vision(&self) -> Option<&PleVision> {
        self.preparer.encoder_vision()
    }
    /// Allocate a process-local request identity shared by all clones of this handle.
    /// Explicit submissions advance the same counter; allocated identities are never reused.
    /// # Errors
    /// Returns capacity if the request identity space is exhausted.
    pub fn allocate_request_id(&self) -> Result<RequestId> {
        use std::sync::atomic::Ordering;
        let mut previous = self.request_ids.load(Ordering::Relaxed);
        loop {
            let next = previous
                .checked_add(1)
                .ok_or_else(|| Error::new(ErrorCode::Capacity, "request identities exhausted"))?;
            match self.request_ids.compare_exchange_weak(
                previous,
                next,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => return RequestId::new(next),
                Err(current) => previous = current,
            }
        }
    }
    #[must_use]
    pub fn cpu_pool(&self) -> CpuPool {
        self.cpu.clone()
    }
    #[must_use]
    pub fn delivery_pool(&self) -> CpuPool {
        self.delivery.clone()
    }
    #[must_use]
    pub fn cpu_inspection(&self) -> CpuInspection {
        self.cpu.inspect()
    }
    pub(super) async fn reply<T>(&self, response: oneshot::Receiver<T>) -> Result<T> {
        Self::reply_with_budget(
            response,
            Duration::from_millis(self.config.command_timeout_ms),
        )
        .await
    }

    async fn reply_with_budget<T>(response: oneshot::Receiver<T>, budget: Duration) -> Result<T> {
        timeout(budget, response)
            .await
            .map_err(|_| {
                Error::new(
                    ErrorCode::Backend,
                    "runtime command acknowledgement timed out",
                )
            })?
            .map_err(|_| Error::new(ErrorCode::Backend, "engine actor stopped"))
    }
    pub(super) fn send(&self, command: Command) -> Result<()> {
        let sender = if matches!(command, Command::Submit { .. } | Command::SubmitBatch(_)) {
            &self.commands
        } else {
            &self.control
        };
        sender.try_send(command).map_err(|e| match e {
            mpsc::TrySendError::Full(_) => {
                Error::new(ErrorCode::Capacity, "frontdoor command queue full")
            }
            mpsc::TrySendError::Disconnected(_) => {
                Error::new(ErrorCode::Backend, "engine actor stopped")
            }
        })?;
        self.wake.unpark();
        Ok(())
    }
    /// # Errors
    /// Returns an invalid-input, capacity, or conflict error if the runtime rejects admission or its command channel is closed.
    pub async fn submit(
        &self,
        request: CanonicalRequest,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        self.submit_with_trace(request, None).await
    }
    /// # Errors
    /// Returns admission, capacity, conflict, or actor lifecycle errors.
    pub async fn submit_with_trace(
        &self,
        request: CanonicalRequest,
        trace: Option<TraceContext>,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        let bytes = preparation_bytes(&request)?;
        let id = request.id;
        self.submit_preparing_until(id, bytes, trace, request.qos.deadline_us, move |_| {
            Ok(request)
        })
        .await
    }
    /// Prepare and submit a batch of requests together so the engine actor drains and packs them
    /// into one scheduling round instead of waking per item.
    /// # Errors
    /// Returns preparation, ingress capacity, admission, or actor lifecycle errors.
    pub async fn submit_batch_with_trace(
        &self,
        requests: Vec<CanonicalRequest>,
        trace: Option<TraceContext>,
    ) -> Result<Vec<async_mpsc::Receiver<Result<EngineOutput>>>> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let first_id = requests[0].id;
        let mut total_bytes = 0usize;
        for request in &requests {
            let bytes = preparation_bytes(request)?;
            total_bytes = total_bytes
                .checked_add(bytes)
                .ok_or_else(|| Error::invalid("batch preparation byte size overflow"))?;
        }
        // One HTTP batch submission owns one ingress job and one shared abandonment token.
        let mut abandon =
            self.reserve_preparation(first_id, total_bytes, RequestStage::Preparing)?;
        let pending = abandon.pending().clone();
        let preparer = self.preparer.clone();
        let batch_result = self
            .cpu
            .run_until(total_bytes, None, move |_| {
                requests
                    .into_iter()
                    .map(|request| preparer.prepare(request))
                    .collect::<Result<Vec<_>>>()
            })
            .await;
        let ready_batch = match batch_result {
            Ok(batch) => batch,
            Err(error) => {
                abandon.settle(&Err::<(), _>(error.clone()));
                return Err(error);
            }
        };
        let mut receivers = Vec::with_capacity(ready_batch.len());
        let mut responses = Vec::with_capacity(ready_batch.len());
        let mut items = Vec::with_capacity(ready_batch.len());
        abandon.enter(RequestStage::Admission);
        for request in ready_batch {
            let (output, receiver) = async_mpsc::channel(OUTPUT_CHANNEL_CAPACITY);
            let (reply, response) = oneshot::channel();
            items.push(SubmitItem {
                request: Box::new(request),
                pending: pending.clone(),
                trace: trace.clone(),
                output,
                reply,
            });
            receivers.push(receiver);
            responses.push(response);
        }
        if let Err(error) = self.commands.try_send(Command::SubmitBatch(items)) {
            let err = match error {
                mpsc::TrySendError::Full(_) => {
                    Error::new(ErrorCode::Capacity, "frontdoor command queue full")
                }
                mpsc::TrySendError::Disconnected(_) => {
                    Error::new(ErrorCode::Backend, "engine actor stopped")
                }
            };
            abandon.settle(&Err::<(), _>(err.clone()));
            return Err(err);
        }
        self.wake.unpark();
        let budget = Duration::from_millis(
            self.config
                .command_timeout_ms
                .max(self.config.device_control_timeout_ms),
        );
        for response in responses {
            let result = Self::reply_with_budget(response, budget)
                .await
                .and_then(|r| r);
            if let Err(err) = result {
                abandon.settle(&Err::<(), _>(err.clone()));
                return Err(err);
            }
        }
        abandon.settle(&Ok(()));
        Ok(receivers)
    }
    /// Perform text/workload preparation under the same request identity and bounded ingress credit.
    /// # Errors
    /// Returns duplicate, capacity, cancellation, preparation or engine admission errors.
    pub async fn submit_preparing(
        &self,
        id: RequestId,
        bytes: usize,
        trace: Option<TraceContext>,
        work: impl FnOnce(&CpuContext) -> Result<CanonicalRequest> + Send + 'static,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        self.submit_preparing_until(id, bytes, trace, None, work)
            .await
    }
    /// # Errors
    /// Returns identity, queue capacity, deadline, preparation or admission errors.
    pub async fn submit_preparing_until(
        &self,
        id: RequestId,
        bytes: usize,
        trace: Option<TraceContext>,
        deadline_us: Option<u64>,
        work: impl FnOnce(&CpuContext) -> Result<CanonicalRequest> + Send + 'static,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        self.submit_constrained_preparing(id, bytes, trace, deadline_us, move |context| {
            Ok((work(context)?, None))
        })
        .await
    }
    /// Prepare a request and optional matcher on the bounded CPU pool.
    /// # Errors
    /// Returns preparation, constraint capability, or admission errors.
    pub async fn submit_constrained_preparing(
        &self,
        id: RequestId,
        bytes: usize,
        trace: Option<TraceContext>,
        deadline_us: Option<u64>,
        work: impl FnOnce(
            &CpuContext,
        ) -> Result<(CanonicalRequest, Option<infer_spi::ConstraintHandle>)>
        + Send
        + 'static,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        let mut abandon = self.reserve_preparation(id, bytes, RequestStage::Preparing)?;
        let result = self
            .finish_preparation(id, bytes, trace, deadline_us, &mut abandon, work)
            .await;
        abandon.settle(&result);
        result
    }

    /// Resolve asynchronous sources before occupying a CPU worker.
    pub(crate) async fn submit_with_source<T: Send + 'static>(
        &self,
        id: RequestId,
        bytes: usize,
        trace: Option<TraceContext>,
        source: impl Future<Output = Result<(T, usize)>> + Send,
        work: impl FnOnce(
            &CpuContext,
            T,
        ) -> Result<(CanonicalRequest, Option<infer_spi::ConstraintHandle>)>
        + Send
        + 'static,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        let mut abandon = self.reserve_preparation(id, bytes, RequestStage::Media)?;
        let result = async {
            let pending = abandon.pending().clone();
            let (resolved, additional) = tokio::select! {
                result = source => result?,
                () = pending.cancelled() => return Err(Error::new(ErrorCode::Capacity, "request preparation cancelled")),
            };
            pending.check()?;
            let bytes = bytes
                .checked_add(additional)
                .ok_or_else(|| Error::invalid("media source staging size overflow"))?;
            pending.add_bytes(additional)?;
            abandon.enter(RequestStage::Preparing);
            self.finish_preparation(id, bytes, trace, None, &mut abandon, move |context| {
                work(context, resolved)
            })
            .await
        }
        .await;
        abandon.settle(&result);
        result
    }

    fn reserve_preparation(
        &self,
        id: RequestId,
        bytes: usize,
        stage: RequestStage,
    ) -> Result<Abandon> {
        let pending = self.ingress.reserve(id, bytes)?;
        self.request_ids
            .fetch_max(id.get(), AtomicOrdering::Relaxed);
        Ok(Abandon::new(pending, stage))
    }

    async fn finish_preparation(
        &self,
        id: RequestId,
        bytes: usize,
        trace: Option<TraceContext>,
        deadline_us: Option<u64>,
        abandon: &mut Abandon,
        work: impl FnOnce(
            &CpuContext,
        ) -> Result<(CanonicalRequest, Option<infer_spi::ConstraintHandle>)>
        + Send
        + 'static,
    ) -> Result<async_mpsc::Receiver<Result<EngineOutput>>> {
        let now_us = self.clock_origin_us.saturating_add(
            u64::try_from(self.clock_started.elapsed().as_micros()).unwrap_or(u64::MAX),
        );
        let deadline = deadline_us.map(|deadline| {
            Instant::now() + Duration::from_micros(deadline.saturating_sub(now_us))
        });
        let pending = abandon.pending().clone();
        let preparing = pending.clone();
        let preparer = self.preparer.clone();
        let request = self
            .cpu
            .run_until(bytes, deadline, move |context| {
                preparing.check()?;
                let (request, constraint) = work(context)?;
                if request.id != id {
                    return Err(Error::invalid("CPU preparation changed request identity"));
                }
                preparing.check()?;
                preparer.prepare(request)?.with_constraint(constraint)
            })
            .await?;
        pending.check()?;
        let (output, receiver) = async_mpsc::channel(OUTPUT_CHANNEL_CAPACITY);
        let (reply, response) = oneshot::channel();
        self.send(Command::Submit {
            request: Box::new(request),
            pending,
            trace,
            output,
            reply,
        })?;
        // From here the engine reports the request's ending, whatever happens to this future.
        abandon.enter(RequestStage::Admission);
        // Admission may wait behind resource capture on the device owner. It uses
        // that existing resource budget; inspection/cancellation keep the control budget.
        let budget = Duration::from_millis(
            self.config
                .command_timeout_ms
                .max(self.config.device_control_timeout_ms),
        );
        let budget = deadline.map_or(budget, |deadline| {
            budget.min(deadline.saturating_duration_since(Instant::now()))
        });
        Self::reply_with_budget(response, budget).await??;
        Ok(receiver)
    }
    /// # Errors
    /// Returns a not-found or conflict error if the request is unknown or the runtime channel is closed.
    pub async fn cancel(&self, request: RequestId) -> Result<()> {
        let (reply, response) = oneshot::channel();
        let preparing = self.ingress.cancel(request);
        self.send(Command::Cancel {
            request,
            preparing,
            reply,
        })?;
        self.reply(response).await?
    }
    /// # Errors
    /// Returns a conflict error if the runtime channel is closed or inspection cannot be delivered.
    pub async fn inspect(&self) -> Result<RuntimeInspection> {
        let (reply, response) = oneshot::channel();
        self.send(Command::Inspect { reply })?;
        self.reply(response).await
    }
    /// # Errors
    /// Returns a capacity, query-validation, or stopped-actor error.
    pub async fn observe(&self, query: ObservationQuery) -> Result<serde_json::Value> {
        let bytes = match query {
            ObservationQuery::Metrics => METRICS_RESPONSE_BUDGET_BYTES,
            ObservationQuery::Diagnostics => DIAGNOSTICS_RESPONSE_BUDGET_BYTES,
            ObservationQuery::Events { limit, .. } => limit
                .checked_mul(EVENT_RESPONSE_BYTES)
                .and_then(|bytes| bytes.checked_add(EVENTS_RESPONSE_BASE_BYTES))
                .ok_or_else(|| Error::invalid("observation response budget overflow"))?,
            ObservationQuery::DeviceTimelines { limit, .. } => limit
                .checked_mul(DEVICE_TIMELINE_RESPONSE_BYTES)
                .ok_or_else(|| Error::invalid("observation response budget overflow"))?,
            _ => self.observation_bytes,
        };
        let credit = self.observation.reserve(bytes)?;
        let (reply, response) = oneshot::channel();
        self.send(Command::Observe {
            query,
            credit,
            reply,
        })?;
        let (snapshot, credit) = self.reply(response).await??;
        self.observation
            .run_reserved(credit, None, move |_| snapshot.render())
            .await
    }
    /// # Errors
    /// Returns a conflict error if the runtime channel is closed or shutdown cannot be acknowledged.
    pub async fn shutdown(&self) -> Result<()> {
        let (reply, response) = oneshot::channel();
        self.send(Command::Stop { reply })?;
        timeout(Duration::from_secs(SHUTDOWN_ACK_TIMEOUT_SECS),response)
            .await.map_err(|_|Error::new(ErrorCode::Backend,"shutdown acknowledgement timed out; in-flight resources remain owned by the actor"))?
            .map_err(|_| Error::new(ErrorCode::Backend, "engine actor stopped"))?
    }
}
