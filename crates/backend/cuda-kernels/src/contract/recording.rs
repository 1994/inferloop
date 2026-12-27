//! Where a kernel launch is recorded.
//!
//! The resident graph captures launches once and replays them, so a family method records and never
//! waits. The forms differ only in how an implementation reaches the capture: cuTile records
//! through an abstract [`CaptureScope`], while a driver launch goes to a stream in capture mode.
use crate::contract::buffer::Owner;
use crate::contract::buffer::{Buffer, FloatBuffer};
use infer_core::{Error, Result};
use std::any::TypeId;
use std::cell::RefCell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Arc;

/// Synchronous capture scope hook supplied by an external runtime (such as `infer-cuda-cutile`)
/// without creating a dependency on `cutile`.
pub trait CaptureScope {
    /// Enqueue a synchronous [`Foreign`] thunk onto this capture scope, retaining `keep` for the
    /// lifetime of the captured graph.
    ///
    /// # Errors
    /// Returns the capture scope failure.
    fn record_foreign(
        &self,
        enqueue: &mut (dyn FnMut(*mut c_void) -> Result<()> + Send),
        keep: Vec<Owner>,
    ) -> Result<()>;

    /// Raw scope handle together with the private type token created by its owner.
    fn scope_raw(&self) -> (NonNull<c_void>, TypeId);
}

/// Destination of one kernel launch.
pub enum Recording<'a> {
    /// An external capture scope (e.g., a cuTile graph being captured).
    Scope {
        /// Type-erased capture scope.
        scope: &'a dyn CaptureScope,
        /// Filled with what the finished graph must keep alive; `None` when the caller owns it.
        owners: Option<&'a RefCell<Vec<Owner>>>,
    },
    /// A driver stream; capture mode records the launch, otherwise it is enqueued.
    Stream {
        /// Stream handle owned by the caller.
        handle: *mut c_void,
        /// Filled with what a captured graph must keep alive; `None` when the caller owns it.
        owners: Option<&'a RefCell<Vec<Owner>>>,
        /// Optional capture-trace hook invoked for [`Foreign`] calls that supply [`ForeignTrace`].
        foreign_hook: Option<fn(*mut c_void, ForeignTrace)>,
        /// Ties the handle to the caller's borrow of its stream.
        stream: PhantomData<&'a ()>,
    },
}

impl<'a> Recording<'a> {
    /// A capture whose caller keeps every buffer alive.
    #[must_use]
    pub const fn scope(scope: &'a dyn CaptureScope) -> Self {
        Self::Scope {
            scope,
            owners: None,
        }
    }

    /// A capture whose graph keeps every buffer alive.
    #[must_use]
    pub const fn retaining(scope: &'a dyn CaptureScope, owners: &'a RefCell<Vec<Owner>>) -> Self {
        Self::Scope {
            scope,
            owners: Some(owners),
        }
    }

    /// Raw scope handle and owner token, when this recording targets an external capture scope.
    #[must_use]
    pub fn scope_raw(&self) -> Option<(NonNull<c_void>, TypeId)> {
        match self {
            Self::Scope { scope, .. } => Some(scope.scope_raw()),
            Self::Stream { .. } => None,
        }
    }
}

/// Address-free summary of a [`Foreign`] call for capture-sequence digests.
///
/// Vendor library calls (such as cuBLAS or cuBLASLt) bypass the driver kernel-launch hook;
/// returning a [`ForeignTrace`] lets capture comparisons record their operation name and scalar
/// parameters without exposing device addresses.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ForeignTrace {
    /// Operation label (for example `"cublas::gemm_bf16"`).
    pub name: &'static str,
    /// Deterministic scalar parameters (extents, dtypes, flags, bit patterns); never addresses.
    pub scalars: Vec<u64>,
}

/// A library call that enqueues its device work on the stream it is handed, as cuBLAS does.
///
/// The implementation owns its FFI. It must enqueue only on `stream` and only over memory that
/// outlives every replay, which a retaining capture or the contract of
/// [`Buffer::new`](crate::contract::buffer::Buffer::new) guarantees.
pub trait Foreign: Send {
    /// Enqueue the call on `stream`, a stream in capture mode while a graph is recorded.
    /// # Errors
    /// Returns the library's refusal to enqueue.
    fn enqueue(self, stream: *mut c_void) -> Result<()>;

    /// Address-free trace summary for capture comparisons when this call records device work
    /// outside the driver's own kernel and copy hooks.
    fn trace(&self) -> Option<ForeignTrace> {
        None
    }
}

impl Recording<'_> {
    /// Keep this operand's memory alive for as long as the graph lives. Capture time only.
    pub fn retain<T>(&self, buffer: Buffer<'_, T>) {
        if let (Some(owners), Some(owner)) = (self.owners(), buffer.owner()) {
            owners.borrow_mut().push(Arc::clone(owner));
        }
    }

    /// [`Self::retain`] of a buffer in either float element type.
    pub fn retain_float(&self, buffer: FloatBuffer<'_>) {
        match buffer {
            FloatBuffer::F32(buffer) => self.retain(buffer),
            FloatBuffer::Bf16(buffer) => self.retain(buffer),
        }
    }

    /// Where a capturing graph collects what it must keep alive, when it does.
    const fn owners(&self) -> Option<&RefCell<Vec<Owner>>> {
        match self {
            Self::Stream { owners, .. } | Self::Scope { owners, .. } => *owners,
        }
    }

    /// Record `call` in order with the kernels around it; in a capture its work becomes nodes of
    /// the graph, which holds `keep` for as long as it lives. On a plain stream the caller holds
    /// what the call uses.
    /// # Errors
    /// Returns what `call` returns, or a capture failure.
    pub fn foreign(&self, call: impl Foreign, keep: Vec<Owner>) -> Result<()> {
        match self {
            Self::Stream {
                handle,
                owners,
                foreign_hook,
                ..
            } => {
                let trace = foreign_hook.and_then(|_| call.trace());
                let enqueued = call.enqueue(*handle);
                if let Some(owners) = owners {
                    owners.borrow_mut().extend(keep);
                }
                if enqueued.is_ok()
                    && let (Some(hook), Some(trace)) = (*foreign_hook, trace)
                {
                    hook(*handle, trace);
                }
                enqueued
            }
            Self::Scope { scope, .. } => {
                let mut pending = Some(call);
                let mut enqueue = |stream: *mut c_void| {
                    pending
                        .take()
                        .ok_or_else(|| Error::invariant("foreign call invoked more than once"))?
                        .enqueue(stream)
                };
                scope.record_foreign(&mut enqueue, keep)
            }
        }
    }

    /// Driver stream to launch on, when this recording is one.
    #[must_use]
    pub const fn stream(&self) -> Option<*mut c_void> {
        match self {
            Self::Stream { handle, .. } => Some(*handle),
            Self::Scope { .. } => None,
        }
    }
}
