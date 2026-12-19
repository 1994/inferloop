//! Split submission and completion. The future retains all DMA and graph owners.
use super::{ReadbackSource, Readbacks, Rows, device_error};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, Flight as Completion, Graph};
use crate::kernel_source::runtime::{DType, DeviceCopy};
use infer_core::{Error, ErrorCode, Result};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll, Waker};

pub(super) struct Flight<T: DType + DeviceCopy> {
    completion: Completion,
    ready: bool,
    error: Option<Error>,
    token_owner: Option<Arc<()>>,
    sources: Vec<Option<ReadbackSource<T>>>,
}

impl<T: DType + DeviceCopy> Readbacks<T> {
    pub(crate) async fn read_async(
        &mut self,
        device: &CudaDevice,
        source: Allocation<T>,
    ) -> Result<Vec<T>> {
        let mut rows = self
            .read_sources_async(device, &[Some(ReadbackSource::whole(source))])
            .await?;
        rows.pop()
            .ok_or_else(|| Error::invariant("tensor readback row"))
    }

    /// Copy `sources` to the host without replaying a graph, after the work already on the
    /// stream; one row per source, empty for an absent one.
    /// # Errors
    /// Rejects a busy or poisoned owner and fails as the copies do.
    pub(crate) async fn read_sources_async(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource<T>>],
    ) -> Result<Rows<T>> {
        if self.poisoned || self.flight.is_some() {
            return Err(Error::invalid("busy or poisoned tensor readback"));
        }
        self.prepare(device, sources)?;
        let copies = self.copies(sources)?;
        self.start(device.tile().read_back(copies), sources)?;
        poll_fn(|context| match self.poll_with(context) {
            Ok(Some(rows)) => Poll::Ready(Ok(rows)),
            Ok(None) => Poll::Pending,
            Err(error) => Poll::Ready(Err(error)),
        })
        .await
    }

    /// Enqueue replay and D2H without waiting. This owner cannot be reused until poll succeeds.
    pub(crate) fn submit(
        &mut self,
        device: &CudaDevice,
        graph: &Graph,
        tail: Option<&Graph>,
        sources: &[Option<ReadbackSource<T>>],
    ) -> Result<()> {
        self.validate_submit(device, graph)?;
        self.prepare(device, sources)?;
        let copies = self.copies(sources)?;
        self.start(
            device
                .tile()
                .replay_and_read_back_with_tail(graph, tail, copies),
            sources,
        )
    }

    fn validate_submit(&self, device: &CudaDevice, graph: &Graph) -> Result<()> {
        if self.poisoned || self.flight.is_some() || !graph.runs_on(device.tile()) {
            return Err(Error::invalid(
                "busy/poisoned readback or mismatched CUDA graph stream",
            ));
        }
        Ok(())
    }

    fn start(
        &mut self,
        completion: Completion,
        sources: &[Option<ReadbackSource<T>>],
    ) -> Result<()> {
        self.poisoned = true;
        self.flight = Some(Flight {
            completion,
            ready: false,
            error: None,
            token_owner: None,
            sources: sources.to_vec(),
        });
        // First poll actually enqueues the operation. Keep the future on failure too:
        // its submission owns leases even when enqueue only partially succeeded.
        self.progress()?;
        Ok(())
    }

    fn progress(&mut self) -> Result<bool> {
        self.progress_with(&mut Context::from_waker(Waker::noop()))
    }
    fn progress_with(&mut self, context: &mut Context<'_>) -> Result<bool> {
        let flight = self
            .flight
            .as_mut()
            .ok_or_else(|| Error::invalid("no CUDA readback flight"))?;
        if let Some(error) = &flight.error {
            return Err(error.clone());
        }
        if !flight.ready {
            match Pin::new(&mut flight.completion).poll(context) {
                Poll::Pending => return Ok(false),
                Poll::Ready(result) => {
                    if let Err(error) = result {
                        flight.error = Some(error.clone());
                        return Err(error);
                    }
                    flight.ready = true;
                }
            }
        }
        Ok(true)
    }

    pub(crate) fn poll(&mut self) -> Result<Option<Rows<T>>> {
        self.poll_with(&mut Context::from_waker(Waker::noop()))
    }
    fn poll_with(&mut self, context: &mut Context<'_>) -> Result<Option<Rows<T>>> {
        if self
            .flight
            .as_ref()
            .is_some_and(|flight| flight.token_owner.is_some())
        {
            return Err(Error::invalid("paired readback requires its token owner"));
        }
        if !self.progress_with(context)? {
            return Ok(None);
        }
        let flight = self
            .flight
            .as_ref()
            .ok_or_else(|| Error::invariant("readback flight"))?;
        let rows = self.results(&flight.sources)?;
        self.flight = None;
        self.poisoned = false;
        Ok(Some(rows))
    }
}

impl Readbacks<f32> {
    pub(crate) fn submit_with_tokens_and_middle<U: DType + DeviceCopy>(
        &mut self,
        device: &CudaDevice,
        graph: &Graph,
        middle: Option<&Graph>,
        sources: &[Option<ReadbackSource>],
        tail: (&Graph, &mut Readbacks<U>, Allocation<U>),
    ) -> Result<()> {
        let (selector, tokens, tensor) = tail;
        self.validate_submit(device, graph)?;
        if let Some(middle) = middle {
            self.validate_submit(device, middle)?;
        }
        tokens.validate_submit(device, selector)?;
        let token_sources = [Some(ReadbackSource::all(&tensor))];
        let bytes = self
            .staging_bytes(device, sources)?
            .checked_add(tokens.staging_bytes(device, &token_sources)?)
            .ok_or_else(|| Error::invalid("pinned size overflow"))?;
        if bytes > super::MAX_READBACK_STAGING_BYTES {
            return Err(Error::new(
                ErrorCode::Capacity,
                "pinned readbacks exceed 64 MiB",
            ));
        }
        self.prepare(device, sources)?;
        tokens.prepare(device, &token_sources)?;
        let copies = self.copies(sources)?;
        let token_copies = tokens.copies(&token_sources)?;
        tokens.poisoned = true;
        self.start(
            device.tile().replay_pair_with_tail_and_read_back(
                (graph, middle, selector),
                copies,
                token_copies,
            ),
            sources,
        )?;
        self.flight
            .as_mut()
            .ok_or_else(|| Error::invariant("paired flight"))?
            .token_owner = Some(Arc::clone(&tokens.owner));
        Ok(())
    }

    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn poll_with_tokens<U: DType + DeviceCopy>(
        &mut self,
        tokens: &mut Readbacks<U>,
    ) -> Result<Option<(Rows<f32>, Rows<U>)>> {
        self.poll_tokens_with(tokens, &mut Context::from_waker(Waker::noop()))
    }
    fn poll_tokens_with<U: DType + DeviceCopy>(
        &mut self,
        tokens: &mut Readbacks<U>,
        context: &mut Context<'_>,
    ) -> Result<Option<(Rows<f32>, Rows<U>)>> {
        if !self
            .flight
            .as_ref()
            .and_then(|flight| flight.token_owner.as_ref())
            .is_some_and(|owner| Arc::ptr_eq(owner, &tokens.owner))
        {
            return Err(Error::invalid("foreign token readback owner"));
        }
        if !self.progress_with(context)? {
            return Ok(None);
        }
        let integers = tokens
            .buffers
            .iter()
            .map(|buffer| {
                let buffer = buffer
                    .as_ref()
                    .ok_or_else(|| Error::invariant("token pinned buffer"))?;
                Ok(buffer
                    .lock()
                    .map_err(|poisoned| device_error(poisoned.to_string()))?
                    .as_slice()
                    .to_vec())
            })
            .collect::<Result<_>>()?;
        self.flight
            .as_mut()
            .ok_or_else(|| Error::invariant("paired flight"))?
            .token_owner = None;
        let rows = self
            .poll()?
            .ok_or_else(|| Error::invariant("completed readback"))?;
        tokens.poisoned = false;
        Ok(Some((rows, integers)))
    }
}

impl<T: DType + DeviceCopy> Readbacks<T> {
    pub(crate) async fn run_async(
        &mut self,
        device: &CudaDevice,
        graph: &Graph,
        tail: Option<&Graph>,
        sources: &[Option<ReadbackSource<T>>],
    ) -> Result<Rows<T>> {
        self.submit(device, graph, tail, sources)?;
        poll_fn(|context| match self.poll_with(context) {
            Ok(Some(rows)) => Poll::Ready(Ok(rows)),
            Ok(None) => Poll::Pending,
            Err(error) => Poll::Ready(Err(error)),
        })
        .await
    }
}
impl Readbacks<f32> {
    pub(crate) async fn run_with_tokens_async<U: DType + DeviceCopy>(
        &mut self,
        device: &CudaDevice,
        graph: &Graph,
        middle: Option<&Graph>,
        sources: &[Option<ReadbackSource>],
        tail: (&Graph, &mut Readbacks<U>, Allocation<U>),
    ) -> Result<(Rows<f32>, Rows<U>)> {
        let (selector, tokens, tensor) = tail;
        self.submit_with_tokens_and_middle(
            device,
            graph,
            middle,
            sources,
            (selector, tokens, tensor),
        )?;
        poll_fn(|context| match self.poll_tokens_with(tokens, context) {
            Ok(Some(rows)) => Poll::Ready(Ok(rows)),
            Ok(None) => Poll::Pending,
            Err(error) => Poll::Ready(Err(error)),
        })
        .await
    }
}
