//! Waits for queued stream work that return to the polling task instead of blocking its thread.
//!
//! A pending wait asks to be polled again at once. Its owner can serve other work between polls,
//! and sees the device finish as soon as a blocking wait would. A driver callback would let the
//! owner sleep, but it wakes later and is itself a stream operation that the next launch waits for.
use super::super::driver;
use super::Device;
use infer_core::{Error, Result};
use std::any::Any;
use std::future::Future;
use std::mem::{ManuallyDrop, replace, take};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

/// What a wait keeps alive until the stream has passed the work that uses it.
pub(super) type Retained = Vec<Box<dyn Any + Send>>;

/// Work already queued on a stream, tracked by an event recorded after it.
///
/// Dropping an unfinished wait blocks until the stream has passed the event, so nothing it
/// retains is released while the device may still use it.
struct Queued {
    event: driver::Event,
    retained: ManuallyDrop<Retained>,
    /// The device has passed the event, so the retained memory may be released.
    passed: bool,
}

impl Queued {
    /// Track what the stream holds now.
    fn track(device: &Device, retained: Retained) -> Result<Self> {
        let recorded = device
            .driver
            .sync_event()
            .and_then(|event| event.record(&device.driver).map(|()| event));
        match recorded {
            Ok(event) => Ok(Self {
                event,
                retained: ManuallyDrop::new(retained),
                passed: false,
            }),
            Err(error) => Err(settle(device, retained, error)),
        }
    }

    fn query(&mut self) -> Result<bool> {
        self.passed = self.passed || self.event.query()?;
        Ok(self.passed)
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

/// Replay `graph` on `device`'s stream, whose event then covers it.
pub(super) fn enqueue_graph(
    device: &Device,
    graph: Arc<driver::Graph>,
    retained: &mut Retained,
) -> Result<()> {
    if !graph.runs_on(&device.driver) {
        return Err(Error::invalid("graph replay on another stream"));
    }
    device.replay(&graph)?;
    retained.push(Box::new(graph));
    Ok(())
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
                match Queued::track(&device, retained) {
                    Ok(queued) => queued,
                    Err(error) => return Poll::Ready(Err(error)),
                }
            }
            State::Queued(queued) => queued,
            State::Done => {
                return Poll::Ready(Err(Error::invariant("device work polled after completion")));
            }
        };
        match queued.query() {
            Ok(true) => Poll::Ready(Ok(())),
            Ok(false) => {
                self.0 = State::Queued(queued);
                context.waker().wake_by_ref();
                Poll::Pending
            }
            Err(error) => Poll::Ready(Err(error)),
        }
    }
}
