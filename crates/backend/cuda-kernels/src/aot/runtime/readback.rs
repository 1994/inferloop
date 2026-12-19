//! A device-to-host copy into pinned memory, run after the work already on the stream.
#![expect(
    unsafe_code,
    reason = "D2H copies between ranges checked here, into pinned memory locked until the stream has passed them"
)]
use super::{Allocation, DType, Device, DeviceCopy, Graph, PinnedHostBuffer, driver};
use infer_core::{Error, Result};
use std::any::Any;
use std::future::Future;
use std::mem::{replace, size_of};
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
                // are retained inside `Flight` until the completion event finishes or `Drop`
                // synchronizes the stream.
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

    fn enqueue_all(&self, device: &Device, retained: &mut Vec<Box<dyn Any + Send>>) -> Result<()> {
        retained.reserve(self.0.len());
        for copy in &self.0 {
            retained.push(copy.enqueue(device)?);
        }
        Ok(())
    }
}

enum State {
    Pending {
        device: Device,
        graphs: Vec<Arc<driver::Graph>>,
        copies: Vec<Copies>,
    },
    Done,
}

/// Work submitted by [`Device::read_back`] or a replay variant.
///
/// The first poll launches any captured graphs, enqueues all async D2H copies together, and
/// performs one stream synchronization so every destination slice is readable once `Ready`
/// returns.
pub struct Flight {
    state: State,
}

impl Flight {
    fn launch_and_sync(
        device: &Device,
        graphs: &[Arc<driver::Graph>],
        copies: Vec<Copies>,
    ) -> Result<()> {
        let mut retained = Vec::new();
        let queue_result = (|| {
            for graph in graphs {
                graph.launch()?;
            }
            for batch in copies {
                batch.enqueue_all(device, &mut retained)?;
            }
            Ok(())
        })();
        let sync_result = device.driver.synchronize();
        drop(retained);
        queue_result?;
        sync_result
    }
}

impl Future for Flight {
    type Output = Result<()>;

    fn poll(mut self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Result<()>> {
        match replace(&mut self.state, State::Done) {
            State::Pending {
                device,
                graphs,
                copies,
            } => Poll::Ready(Self::launch_and_sync(&device, &graphs, copies)),
            State::Done => Poll::Ready(Err(Error::invariant("readback polled after completion"))),
        }
    }
}

impl Device {
    /// Copy `copies` back once the work already on this stream is done.
    #[must_use]
    pub fn read_back(&self, copies: Copies) -> Flight {
        Flight {
            state: State::Pending {
                device: self.clone(),
                graphs: Vec::new(),
                copies: vec![copies],
            },
        }
    }

    /// Replay `graph`, then copy `copies` back, in one submission.
    #[must_use]
    pub fn replay_and_read_back(&self, graph: &Graph, copies: Copies) -> Flight {
        Flight {
            state: State::Pending {
                device: self.clone(),
                graphs: vec![Arc::clone(&graph.0)],
                copies: vec![copies],
            },
        }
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
        Flight {
            state: State::Pending {
                device: self.clone(),
                graphs,
                copies: vec![copies],
            },
        }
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
        Flight {
            state: State::Pending {
                device: self.clone(),
                graphs,
                copies: vec![copies, tokens],
            },
        }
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
