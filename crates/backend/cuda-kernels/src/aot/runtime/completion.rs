//! Waits for queued stream work that suspend the polling task instead of blocking its thread.
use super::super::driver;
use super::Device;
use infer_core::{Error, Result};
use std::any::Any;
use std::future::Future;
use std::mem::{ManuallyDrop, replace, take};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

/// What a wait keeps alive until the stream has passed the work that uses it.
pub(super) type Retained = Vec<Box<dyn Any + Send>>;

/// The task a driver callback wakes: the last one that polled the wait.
#[derive(Default)]
struct Signal(Mutex<Option<Waker>>);

impl Signal {
    fn register(&self, waker: &Waker) -> Result<()> {
        let mut slot = self
            .0
            .lock()
            .map_err(|_| Error::invariant("completion waker poisoned"))?;
        match slot.as_mut() {
            Some(current) => current.clone_from(waker),
            None => *slot = Some(waker.clone()),
        }
        drop(slot);
        Ok(())
    }

    fn wake(&self) {
        let waker = self.0.lock().ok().and_then(|mut slot| slot.take());
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Work already queued on a stream, tracked by an event recorded after it.
///
/// Dropping an unfinished wait blocks until the stream has passed the event, so nothing it
/// retains is released while the device may still use it.
struct Queued {
    event: driver::Event,
    signal: Arc<Signal>,
    retained: ManuallyDrop<Retained>,
    /// The device has passed the event, so the retained memory may be released.
    passed: bool,
}

impl Queued {
    /// Track what the stream holds now. The callback only wakes; [`Self::poll`] decides
    /// completion from the event.
    fn track(device: &Device, retained: Retained, waker: &Waker) -> Result<Self> {
        let recorded = device
            .driver
            .sync_event()
            .and_then(|event| event.record(&device.driver).map(|()| event));
        let event = match recorded {
            Ok(event) => event,
            Err(error) => return Err(settle(device, retained, error)),
        };
        let mut queued = Self {
            event,
            signal: Arc::new(Signal::default()),
            retained: ManuallyDrop::new(retained),
            passed: false,
        };
        // A stream that is already idle needs no callback.
        if queued.query()? {
            return Ok(queued);
        }
        queued.signal.register(waker)?;
        let signal = Arc::clone(&queued.signal);
        if device
            .driver
            .after_completion(Box::new(move || signal.wake()))
            .is_err()
        {
            // Without a callback nothing would wake the task, so wait here instead.
            queued.event.synchronize()?;
            queued.passed = true;
        }
        Ok(queued)
    }

    fn query(&mut self) -> Result<bool> {
        self.passed = self.passed || self.event.query()?;
        Ok(self.passed)
    }

    fn poll(&mut self, waker: &Waker) -> Result<bool> {
        if self.passed {
            return Ok(true);
        }
        // Register before querying: a callback that ran before this waker was stored implies the
        // event has passed, which the query then sees.
        self.signal.register(waker)?;
        self.query()
    }
}

impl Drop for Queued {
    fn drop(&mut self) {
        // Memory a failed device may still be using leaks rather than being freed under it.
        if self.passed || self.event.synchronize().is_ok() {
            drop(take(&mut *self.retained));
        }
    }
}

/// Wait for the stream before dropping `retained` after a failure left its work untracked, or
/// leak it when even that fails.
fn settle(device: &Device, retained: Retained, error: Error) -> Error {
    let retained = ManuallyDrop::new(retained);
    if device.driver.synchronize().is_ok() {
        drop(ManuallyDrop::into_inner(retained));
    }
    error
}

enum State<F> {
    Idle(Device, F),
    Queued(Queued),
    Done,
}

/// Work enqueued on the first poll that resolves once the device has finished it.
///
/// `F` enqueues without waiting and pushes everything the device uses into the list it is given.
pub(super) struct Submitted<F>(State<F>);

impl<F: FnOnce(&Device, &mut Retained) -> Result<()>> Submitted<F> {
    pub(super) const fn new(device: Device, enqueue: F) -> Self {
        Self(State::Idle(device, enqueue))
    }
}

// The closure is moved out, never pinned in place.
impl<F> Unpin for Submitted<F> {}

impl<F: FnOnce(&Device, &mut Retained) -> Result<()>> Future for Submitted<F> {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Result<()>> {
        let mut queued = match replace(&mut self.0, State::Done) {
            State::Idle(device, enqueue) => {
                let mut retained = Retained::new();
                if let Err(error) = enqueue(&device, &mut retained) {
                    // What was enqueued before the refusal still runs.
                    return Poll::Ready(Err(settle(&device, retained, error)));
                }
                match Queued::track(&device, retained, context.waker()) {
                    Ok(queued) => queued,
                    Err(error) => return Poll::Ready(Err(error)),
                }
            }
            State::Queued(queued) => queued,
            State::Done => {
                return Poll::Ready(Err(Error::invariant("device work polled after completion")));
            }
        };
        match queued.poll(context.waker()) {
            Ok(true) => Poll::Ready(Ok(())),
            Ok(false) => {
                self.0 = State::Queued(queued);
                Poll::Pending
            }
            Err(error) => Poll::Ready(Err(error)),
        }
    }
}
