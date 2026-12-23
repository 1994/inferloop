//! A device-to-host copy into pinned memory, run after the work already on the stream.
#![expect(
    unsafe_code,
    reason = "D2H copies between ranges checked here, into pinned memory locked until the stream has passed them"
)]
use super::completion::{Retained, Submitted};
use super::{Allocation, DType, Device, DeviceCopy, Graph, PinnedHostBuffer, driver};
use infer_core::{Error, Result};
use std::any::Any;
use std::future::Future;
use std::mem::size_of;
use std::ops::Range;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

/// Pinned host memory a readback writes; the host reads it only after the readback completes.
pub type Pinned<T> = Arc<Mutex<PinnedHostBuffer<T>>>;

/// Copy `range` of `source` into `destination` from element `at`, after the work before it on
/// the stream it runs on.
pub struct Readback<T: DType + DeviceCopy> {
    source: Allocation<T>,
    range: Range<usize>,
    destination: Pinned<T>,
    at: usize,
}

impl<T: DType + DeviceCopy> Readback<T> {
    /// # Errors
    /// Rejects a range outside `source`.
    pub fn new(
        source: Allocation<T>,
        range: Range<usize>,
        destination: Pinned<T>,
        at: usize,
    ) -> Result<Self> {
        if range.start > range.end || range.end > source.len() {
            return Err(Error::invalid("pinned readback range out of bounds"));
        }
        Ok(Self {
            source,
            range,
            destination,
            at,
        })
    }
}

/// One readback with its element type erased, so copies of several types run in one batch.
trait Copyback: Send {
    /// Validate `self`, enqueue the copy on `device` without waiting, and return handles that
    /// keep both source and destination allocations live until the copy completes.
    fn enqueue(&self, device: &Device) -> Result<Box<dyn Any + Send>>;
}

impl<T: DType + DeviceCopy> Copyback for Readback<T> {
    fn enqueue(&self, device: &Device) -> Result<Box<dyn Any + Send>> {
        let len = self.range.len();
        let bytes = len
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::invalid("pinned copy size overflow"))?;
        let source = self.source.slice(self.range.clone())?;
        {
            let mut destination = self
                .destination
                .lock()
                .map_err(|_| Error::invariant("pinned readback destination poisoned"))?;
            if self
                .at
                .checked_add(len)
                .is_none_or(|end| end > destination.len())
            {
                return Err(Error::invalid("pinned copy size mismatch"));
            }
            if len > 0 {
                // SAFETY: `new` bounds the source range by the allocation and the check above
                // bounds the destination range by the pinned buffer. `source` and `destination`
                // are retained inside `Flight` until the completion event passes or `Drop`
                // waits for it.
                unsafe {
                    device.driver.enqueue_read(
                        destination.as_mut_ptr().wrapping_add(self.at).cast(),
                        source.address(),
                        bytes,
                    )
                }?;
            }
        }
        Ok(Box::new((source, Arc::clone(&self.destination))))
    }
}

/// Pinned readbacks submitted together, in order.
pub struct Copies(Vec<Box<dyn Copyback>>);

impl Copies {
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Vec::with_capacity(capacity))
    }

    /// Append `copy`, which runs after every copy pushed before it.
    pub fn push<T: DType + DeviceCopy>(&mut self, copy: Readback<T>) {
        self.0.push(Box::new(copy));
    }

    fn enqueue_all(&self, device: &Device, retained: &mut Retained) -> Result<()> {
        retained.reserve(self.0.len());
        for copy in &self.0 {
            retained.push(copy.enqueue(device)?);
        }
        Ok(())
    }
}

type Enqueue = Box<dyn FnOnce(&Device, &mut Retained) -> Result<()> + Send>;

/// Work submitted by [`Device::read_back`] or a replay variant.
///
/// The first poll launches any captured graphs and enqueues all D2H copies together. Later polls
/// only query completion, so every destination slice is readable once `Ready` returns and the
/// polling thread is free until then.
pub struct Flight(Submitted<Enqueue>);

impl Flight {
    fn new(device: Device, graphs: Vec<Arc<driver::Graph>>, copies: Vec<Copies>) -> Self {
        Self(Submitted::new(
            device,
            Box::new(move |device, retained| {
                for graph in graphs {
                    graph.launch()?;
                    retained.push(Box::new(graph));
                }
                for batch in copies {
                    batch.enqueue_all(device, retained)?;
                }
                Ok(())
            }),
        ))
    }
}

impl Future for Flight {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Result<()>> {
        Pin::new(&mut self.0).poll(context)
    }
}

impl Device {
    /// Copy `copies` back once the work already on this stream is done.
    #[must_use]
    pub fn read_back(&self, copies: Copies) -> Flight {
        Flight::new(self.clone(), Vec::new(), vec![copies])
    }

    /// Replay `graph`, then copy `copies` back, in one submission.
    #[must_use]
    pub fn replay_and_read_back(&self, graph: &Graph, copies: Copies) -> Flight {
        Flight::new(self.clone(), vec![Arc::clone(&graph.0)], vec![copies])
    }

    /// Replay `graph`, then an optional tail graph, then copy `copies` back, in one submission.
    #[must_use]
    pub fn replay_and_read_back_with_tail(
        &self,
        graph: &Graph,
        tail: Option<&Graph>,
        copies: Copies,
    ) -> Flight {
        let mut graphs = vec![Arc::clone(&graph.0)];
        if let Some(tail) = tail {
            graphs.push(Arc::clone(&tail.0));
        }
        Flight::new(self.clone(), graphs, vec![copies])
    }

    /// Replay `graph`, optional `middle` (such as a BF16→F32 hidden widen tail), and then
    /// `selector`, then copy `copies` and `tokens` back, in one submission.
    #[must_use]
    pub fn replay_pair_with_tail_and_read_back(
        &self,
        (graph, middle, selector): (&Graph, Option<&Graph>, &Graph),
        copies: Copies,
        tokens: Copies,
    ) -> Flight {
        const PAIR_GRAPH_COUNT: usize = 2;
        let mut graphs = Vec::with_capacity(PAIR_GRAPH_COUNT + usize::from(middle.is_some()));
        graphs.push(Arc::clone(&graph.0));
        if let Some(middle) = middle {
            graphs.push(Arc::clone(&middle.0));
        }
        graphs.push(Arc::clone(&selector.0));
        Flight::new(self.clone(), graphs, vec![copies, tokens])
    }

    /// Replay `graph` and then `selector`, then copy `copies` and `tokens` back, in one
    /// submission: a step's hidden rows and the tokens chosen from them.
    #[must_use]
    pub fn replay_pair_and_read_back(
        &self,
        (graph, selector): (&Graph, &Graph),
        copies: Copies,
        tokens: Copies,
    ) -> Flight {
        self.replay_pair_with_tail_and_read_back((graph, None, selector), copies, tokens)
    }
}
