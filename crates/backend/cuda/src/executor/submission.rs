//! One owned coroutine spans prefill, draft, verification and final device fencing.
use super::CudaExecutor;
use super::profiling::{self, PhaseScope, StepDeviceLinkage, StepProfile};
use crate::device::CudaDevice;
use crate::device::active_timer::TimerBinding;
use crate::device::device_timer::DeviceTimer;
use crate::diagnostics::duration_us;
use infer_core::{Result, StepId};
use infer_executor::CompletionTicket;
use infer_ir::{DeviceTimingSample, ExecutionTask, TaskOutput};
use std::{
    future::{Future, poll_fn},
    pin::{Pin, pin},
    sync::Arc,
    task::{Context, Poll, Waker},
    time::Instant,
};

pub struct CudaTicket(pub(super) CompletionTicket);
pub(super) struct Completed {
    pub executor: Box<CudaExecutor>,
    pub tasks: Vec<ExecutionTask>,
    pub result: Result<Vec<TaskOutput>>,
    pub fenced: bool,
    pub device_us: Option<u64>,
    pub device_timing: Option<DeviceTimingSample>,
}
pub(super) struct Submission {
    future: Pin<Box<dyn Future<Output = Completed> + Send>>,
    device: CudaDevice,
    recorder: Option<profiling::StepRecorder>,
    timer: TimerBinding,
}

/// Run one change on the step timer; timing is diagnostic, so a failure only skips it.
fn timed<T>(
    timer: &TimerBinding,
    change: impl FnOnce(&mut DeviceTimer, &CudaDevice) -> Result<T>,
) -> Option<T> {
    match timer.timer.lock() {
        Ok(mut guard) => change(&mut guard, &timer.device)
            .inspect_err(|error| {
                tracing::warn!(target: "infer::profile", %error, "device step timing skipped");
            })
            .ok(),
        Err(error) => {
            tracing::error!(target: "infer::profile", %error, "device timer poisoned");
            None
        }
    }
}
/// Fence the completed execution stream while queueing follow-up draft work and recording
/// non-overlapping `step_fence_us` and `follow_us` spans when `track` is enabled.
async fn fence_and_follow(
    executor: &mut CudaExecutor,
    tasks: &[ExecutionTask],
    step_timer: &TimerBinding,
    result_ok: bool,
    track: bool,
) -> (Result<()>, Result<()>, u64, u64) {
    // Detached restores and draft catch-up are part of the same completion.
    let device = executor.loaded.device().clone();
    let mark_started = track.then(Instant::now);
    let mut fence = pin!(device.fence());
    // The first poll marks the end of the step on the device. Work queued after it runs
    // while the host takes the results and schedules the next step.
    let marked = poll_fn(|context| Poll::Ready(fence.as_mut().poll(context))).await;
    let mut step_fence_us = mark_started.map_or(0, |started| duration_us(started.elapsed()));
    let ended = result_ok && !matches!(marked, Poll::Ready(Err(_)));
    let follow_started = track.then(Instant::now);
    let followed = executor.follow(tasks, ended);
    if ended && followed.is_ok() {
        timed(step_timer, DeviceTimer::mark_tail);
    }
    let follow_us = follow_started.map_or(0, |started| duration_us(started.elapsed()));
    let wait_started = track.then(Instant::now);
    let fence = match marked {
        Poll::Ready(fence) => fence,
        Poll::Pending => fence.await,
    };
    // Failed follow-up work may have queued some of its passes after the first fence.
    let fence = if fence.is_ok() && followed.is_err() {
        device.fence().await
    } else {
        fence
    };
    if let Some(started) = wait_started {
        step_fence_us = step_fence_us.saturating_add(duration_us(started.elapsed()));
    }
    (fence, followed, step_fence_us, follow_us)
}

impl Submission {
    pub(super) fn new(
        mut executor: Box<CudaExecutor>,
        step_id: StepId,
        tasks: Vec<ExecutionTask>,
    ) -> Self {
        let device = executor.loaded.device().clone();
        let profile = StepProfile::start(&executor, step_id, &tasks);
        let recorder = profile.as_ref().map(|_| PhaseScope::recorder());
        let report_recorder = recorder.clone();
        let sampling = executor
            .timer
            .lock()
            .map_or_default(|guard| guard.sampling_flag());
        let timer = TimerBinding {
            device: device.clone(),
            timer: Arc::clone(&executor.timer),
            sampling,
        };
        let step_timer = timer.clone();
        let future = Box::pin(async move {
            let clocked = executor
                .clock
                .as_ref()
                .is_some_and(|clock| clock.start(executor.loaded.device()));
            let rows = tasks.len();
            let timer_mark = timed(&step_timer, |timer, device| timer.begin_step(device, rows));
            let result = executor.execute(&tasks).await;
            timed(&step_timer, DeviceTimer::end_step);
            let clocked = clocked
                && executor
                    .clock
                    .as_ref()
                    .is_some_and(|clock| clock.stop(executor.loaded.device()));
            let (fence, followed, step_fence_us, follow_us) = fence_and_follow(
                &mut executor,
                &tasks,
                &step_timer,
                result.is_ok(),
                report_recorder.is_some(),
            )
            .await;
            let fenced = fence.is_ok();
            let device_us = (clocked && fenced && result.is_ok())
                .then(|| executor.clock.as_ref()?.elapsed_us())
                .flatten();
            // Events are only readable once the fence has passed; an unfenced or failed step
            // reports no timeline, and the timer still resets for the next one.
            let step_ok = fenced && result.is_ok() && followed.is_ok();
            let device_timing = timed(&step_timer, |timer, _| timer.finish_step(step_ok)).flatten();
            let result = result.and_then(|outputs| fence.and(followed).map(|()| outputs));
            if let Some(profile) = profile {
                let mut recording = PhaseScope::take_recording(report_recorder);
                recording.spans.step_fence_us = step_fence_us;
                recording.spans.follow_us = follow_us;
                profile.finish(
                    &executor,
                    result.as_deref().ok(),
                    &recording,
                    StepDeviceLinkage {
                        timer_mark,
                        step_device_us: device_us,
                        device_timing: device_timing.as_ref(),
                    },
                );
            }
            Completed {
                executor,
                tasks,
                result,
                fenced,
                device_us,
                device_timing,
            }
        });
        Self {
            future,
            device,
            recorder,
            timer,
        }
    }
    pub(super) fn poll(&mut self, waker: &Waker) -> Result<Option<Completed>> {
        self.device.tile().bind_to_thread()?;
        let _phases = PhaseScope::bind(self.recorder.clone(), Some(self.timer.clone()));
        match self.future.as_mut().poll(&mut Context::from_waker(waker)) {
            Poll::Ready(completed) => Ok(Some(completed)),
            Poll::Pending => Ok(None),
        }
    }
}
