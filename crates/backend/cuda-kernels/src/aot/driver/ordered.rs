//! Memory allocated and freed in stream order, and a second stream for bulk host copies.
//!
//! Neither an allocation nor a free here waits for the device. Bulk copies run on their own
//! stream, so kernels keep running beside them; events order the two streams.
use super::{
    Buffer, CUDA_ERROR_NOT_SUPPORTED, CUDA_ERROR_OUT_OF_MEMORY, CuDevice, CuDeviceptr, CuEvent,
    CuResult, CuStream, Device, Driver, EVENT_DISABLE_TIMING, Library, Pinned, RECORD_DEFAULT,
    Session, symbol,
};
use infer_core::{Error, Result};
use std::ffi::c_void;
use std::mem;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError, RwLockReadGuard, TryLockError};

type CuMemoryPool = *mut c_void;
type PoolCreate = unsafe extern "C" fn(*mut CuMemoryPool, *const CuMemPoolProps) -> CuResult;
type PoolDestroy = unsafe extern "C" fn(CuMemoryPool) -> CuResult;
type PoolTrim = unsafe extern "C" fn(CuMemoryPool, usize) -> CuResult;
type PoolAttribute = unsafe extern "C" fn(CuMemoryPool, i32, *mut c_void) -> CuResult;
type PoolAlloc = unsafe extern "C" fn(*mut CuDeviceptr, usize, CuMemoryPool, CuStream) -> CuResult;
type FreeAsync = unsafe extern "C" fn(CuDeviceptr, CuStream) -> CuResult;
type StreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, u32) -> CuResult;

/// Maximum unused memory the stream-ordered pool retains after a synchronization. Keeping a
/// bounded cache avoids driver round-trips on hot snapshot/copy churn while letting CUDA return
/// large evicted snapshots and temporary gather buffers instead of pinning the high-water mark.
const POOL_RELEASE_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024;

/// `CU_MEM_ALLOCATION_TYPE_PINNED`: memory that stays resident on its device.
const ALLOCATION_PINNED: i32 = 1;
/// `CU_MEM_LOCATION_TYPE_DEVICE`.
const LOCATION_DEVICE: i32 = 1;
/// `CU_MEMPOOL_ATTR_RELEASE_THRESHOLD`.
const POOL_RELEASE_THRESHOLD: i32 = 4;
/// `CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT`.
const POOL_RESERVED: i32 = 5;
/// `CU_MEMPOOL_ATTR_USED_MEM_CURRENT`.
const POOL_USED: i32 = 7;
/// Bytes of `CUmemPoolProps_v1`.
const POOL_PROPS_BYTES: usize = 88;
/// Trailing reserved bytes of `CUmemPoolProps_v1`, `gpuDirectRDMACapable` included.
const POOL_PROPS_RESERVED: usize = 54;

/// `CUmemPoolProps_v1`.
#[repr(C)]
struct CuMemPoolProps {
    allocation: i32,
    handles: i32,
    location: i32,
    device: i32,
    security: *mut c_void,
    max_bytes: usize,
    usage: u16,
    reserved: [u8; POOL_PROPS_RESERVED],
}

const _: () = assert!(size_of::<CuMemPoolProps>() == POOL_PROPS_BYTES);

/// Driver entry points only this module calls.
pub(super) struct Calls {
    pool_create: PoolCreate,
    pool_destroy: PoolDestroy,
    pool_trim: PoolTrim,
    pool_set: PoolAttribute,
    pool_get: PoolAttribute,
    pool_alloc: PoolAlloc,
    free_async: FreeAsync,
    wait_event: StreamWaitEvent,
}

impl Calls {
    pub(super) fn load(library: &Library) -> Result<Self> {
        Ok(Self {
            pool_create: symbol(library, b"cuMemPoolCreate\0")?,
            pool_destroy: symbol(library, b"cuMemPoolDestroy\0")?,
            pool_trim: symbol(library, b"cuMemPoolTrimTo\0")?,
            pool_set: symbol(library, b"cuMemPoolSetAttribute\0")?,
            pool_get: symbol(library, b"cuMemPoolGetAttribute\0")?,
            pool_alloc: symbol(library, b"cuMemAllocFromPoolAsync\0")?,
            free_async: symbol(library, b"cuMemFreeAsync\0")?,
            wait_event: symbol(library, b"cuStreamWaitEvent\0")?,
        })
    }
}

/// The session's bulk-copy stream, its stream-ordered memory pool and the event ordering them.
///
/// Null handles mean the part was never created, which only a session that failed to open has.
pub(super) struct Ordered {
    stream: CuStream,
    pool: CuMemoryPool,
    /// Re-recorded for every ordering edge. A wait takes the record made before it, so the lock
    /// only has to cover one record and its wait.
    edge: Mutex<CuEvent>,
    /// Pool blocks dropped while the main stream captured, when nothing may be queued on it.
    deferred: Mutex<Vec<CuDeviceptr>>,
}

impl Ordered {
    pub(super) const fn absent() -> Self {
        Self {
            stream: ptr::null_mut(),
            pool: ptr::null_mut(),
            edge: Mutex::new(ptr::null_mut()),
            deferred: Mutex::new(Vec::new()),
        }
    }

    /// Create the stream, pool and event of `device`, whose context is current. A failure leaves
    /// what was created in `self` for [`Self::destroy`].
    pub(super) fn create(&mut self, driver: &Driver, device: CuDevice) -> Result<()> {
        // SAFETY: `stream` is writable and the context is current.
        driver.check(unsafe { (driver.stream_create)(&raw mut self.stream, 0) })?;
        let mut event = ptr::null_mut();
        // SAFETY: `event` is writable and the context is current.
        driver.check(unsafe { (driver.event_create)(&raw mut event, EVENT_DISABLE_TIMING) })?;
        *self.edge.get_mut().unwrap_or_else(PoisonError::into_inner) = event;
        let props = CuMemPoolProps {
            allocation: ALLOCATION_PINNED,
            handles: 0,
            location: LOCATION_DEVICE,
            device,
            security: ptr::null_mut(),
            max_bytes: 0,
            usage: 0,
            reserved: [0; POOL_PROPS_RESERVED],
        };
        let calls = &driver.ordered;
        // SAFETY: the props match the driver's layout and `pool` is writable.
        let created = unsafe { (calls.pool_create)(&raw mut self.pool, &raw const props) };
        if created == CUDA_ERROR_NOT_SUPPORTED {
            return Err(Error::unsupported(
                "this CUDA device has no stream-ordered memory pools; on Windows the GPU must use \
                 the WDDM or MCDM driver model, not TCC (see `nvidia-smi`)",
            ));
        }
        driver.check(created)?;
        // Keep hot blocks cached in the pool while returning excess memory past the threshold.
        let mut keep = POOL_RELEASE_THRESHOLD_BYTES;
        // SAFETY: the attribute is a 64-bit value and `keep` outlives the call.
        driver.check(unsafe {
            (calls.pool_set)(
                self.pool,
                POOL_RELEASE_THRESHOLD,
                (&raw mut keep).cast::<c_void>(),
            )
        })
    }

    /// Destroy whatever was created, once its context is current and its copies are done.
    pub(super) fn destroy(&mut self, driver: &Driver) {
        if !self.stream.is_null() {
            // SAFETY: the stream was created here and its context is current.
            let _ = unsafe { (driver.stream_sync)(self.stream) };
            // SAFETY: as above; it is destroyed once.
            let _ = unsafe { (driver.stream_destroy)(self.stream) };
        }
        let event = *self.edge.get_mut().unwrap_or_else(PoisonError::into_inner);
        if !event.is_null() {
            // SAFETY: the event was created here and is destroyed once.
            let _ = unsafe { (driver.event_destroy)(event) };
        }
        if !self.pool.is_null() {
            // SAFETY: every buffer of the pool held the session, so none is left; destroyed once.
            let _ = unsafe { (driver.ordered.pool_destroy)(self.pool) };
        }
    }
}

// SAFETY: the handles are only passed back to the driver, which synchronizes its own state.
unsafe impl Send for Ordered {}
// SAFETY: as for `Send`; the shared event is used under its lock.
unsafe impl Sync for Ordered {}

/// Which stream an ordering edge starts from.
#[derive(Clone, Copy)]
enum After {
    Main,
    Bulk,
}

impl Session {
    /// Make later work on the other stream wait for everything `after` has queued so far.
    fn order(&self, after: After) -> Result<()> {
        self.bind()?;
        let (first, second) = match after {
            After::Main => (self.stream, self.ordered.stream),
            After::Bulk => (self.ordered.stream, self.stream),
        };
        let edge = self
            .ordered
            .edge
            .lock()
            .map_err(|_| Error::invariant("stream ordering event poisoned"))?;
        // SAFETY: the event and both streams belong to this session, whose context is current.
        let recorded = unsafe { (self.driver.event_record)(*edge, first, RECORD_DEFAULT) };
        self.driver.check(recorded)?;
        // SAFETY: as above.
        let waiting = unsafe { (self.driver.ordered.wait_event)(second, *edge, 0) };
        self.driver.check(waiting)
    }

    /// Make later main-stream work wait for the bulk copy just queued. If that cannot be
    /// ordered, wait for the copy here, so a buffer freed after an error is no longer in use.
    fn order_after_copy(&self) -> Result<()> {
        self.order(After::Bulk).inspect_err(|_| {
            let _ = self.synchronize_bulk();
        })
    }

    /// Wait for the bulk stream on the host.
    pub(super) fn synchronize_bulk(&self) -> Result<()> {
        self.bind()?;
        // SAFETY: the stream belongs to this session and its context is current.
        let status = unsafe { (self.driver.stream_sync)(self.ordered.stream) };
        self.driver.check(status)
    }

    /// Refuse to touch the streams while one captures; the guard keeps a capture from starting.
    fn outside_capture(&self) -> Result<RwLockReadGuard<'_, ()>> {
        match self.capture_gate.try_read() {
            Ok(idle) => Ok(idle),
            Err(TryLockError::WouldBlock) => Err(Error::invalid(
                "stream-ordered memory on a capturing CUDA stream",
            )),
            Err(TryLockError::Poisoned(_)) => Err(Error::invariant("CUDA capture gate poisoned")),
        }
    }

    /// Return the pool's unused memory to the driver, waiting for both streams first: the pool
    /// can only give a block back once its queued free has run. `false` while a stream captures,
    /// which waiting would break.
    pub(super) fn release_unused(&self) -> Result<bool> {
        let Ok(idle) = self.outside_capture() else {
            return Ok(false);
        };
        self.trim(&idle)?;
        Ok(true)
    }

    /// [`Self::release_unused`] under the guard that keeps a capture from starting.
    fn trim(&self, _idle: &RwLockReadGuard<'_, ()>) -> Result<()> {
        self.synchronize()?;
        self.synchronize_bulk()?;
        // SAFETY: the pool belongs to this session.
        let status = unsafe { (self.driver.ordered.pool_trim)(self.ordered.pool, 0) };
        self.driver.check(status)
    }

    /// Free the blocks dropped during the capture that just ended.
    pub(super) fn free_deferred(&self) {
        let Ok(_idle) = self.outside_capture() else {
            return;
        };
        let Ok(blocks) = self
            .ordered
            .deferred
            .lock()
            .map(|mut list| mem::take(&mut *list))
        else {
            return;
        };
        for pointer in blocks {
            let _ = self.queue_free(pointer);
        }
    }

    /// Only for a pointer [`Buffer::free_in_order`] took out of its buffer.
    fn queue_free(&self, pointer: CuDeviceptr) -> Result<()> {
        // The bulk stream may still read the block, so the free goes behind both streams there.
        // On the main stream it would make kernels wait for the copy.
        self.order(After::Main)?;
        // SAFETY: the block belonged to an ordered buffer of this session's pool, whose pointer
        // was cleared when it was taken, so it is freed once.
        let status = unsafe { (self.driver.ordered.free_async)(pointer, self.ordered.stream) };
        self.driver.check(status)
    }

    fn pool_bytes(&self, attribute: i32) -> Result<u64> {
        let mut bytes = 0_u64;
        // SAFETY: both attributes read here are 64-bit values and `bytes` is writable.
        self.driver.check(unsafe {
            (self.driver.ordered.pool_get)(
                self.ordered.pool,
                attribute,
                (&raw mut bytes).cast::<c_void>(),
            )
        })?;
        Ok(bytes)
    }
}

impl Buffer {
    /// Queue the free of this pool block behind everything both streams have queued so far; only
    /// the buffer's drop calls this. A block dropped during a capture is freed when the capture
    /// ends, and one the driver refuses to free stays with the pool until the session ends.
    pub(super) fn free_in_order(&mut self) {
        let pointer = mem::take(&mut self.pointer);
        if !self.ordered || pointer == 0 {
            return;
        }
        let session = &self.session;
        // The lock is held while the gate is tried, so a capture that ends in between finds the
        // block in the list.
        let Ok(mut deferred) = session.ordered.deferred.lock() else {
            return;
        };
        let Ok(_idle) = session.outside_capture() else {
            deferred.push(pointer);
            return;
        };
        drop(deferred);
        let _ = session.queue_free(pointer);
    }
}

impl Device {
    /// Make later work on this stream wait for the bulk copies queued so far, so that
    /// [`Self::alloc_ordered`] can hand out memory freed behind them instead of taking more.
    /// # Errors
    /// Fails while the stream captures or when the driver refuses the ordering.
    pub fn follow_bulk_copies(&self) -> Result<()> {
        let _idle = self.session.outside_capture()?;
        self.session.order(After::Bulk)
    }

    /// Allocate `bytes` in stream order: neither this nor dropping the buffer waits for the
    /// device. Work queued on this stream from here on may use it.
    /// # Errors
    /// Fails when the device has no room for the allocation, or while its stream captures.
    pub fn alloc_ordered(&self, bytes: usize) -> Result<Buffer> {
        let idle = self.session.outside_capture()?;
        self.session.bind()?;
        let mut pointer: CuDeviceptr = 0;
        let mut allocate = || {
            // SAFETY: `pointer` is writable; the pool and stream belong to this session.
            unsafe {
                (self.session.driver.ordered.pool_alloc)(
                    &raw mut pointer,
                    bytes,
                    self.session.ordered.pool,
                    self.session.stream,
                )
            }
        };
        let mut status = allocate();
        if status == CUDA_ERROR_OUT_OF_MEMORY {
            self.session.trim(&idle)?;
            // The pool's unused blocks were too small or still waiting for their queued free.
            status = allocate();
        }
        self.session.driver.check(status)?;
        Ok(Buffer {
            session: Arc::clone(&self.session),
            pointer,
            bytes,
            ordered: true,
        })
    }

    /// Return the pool's unused memory to the driver, waiting for both streams. Does nothing
    /// while the stream captures.
    /// # Errors
    /// Returns device failures.
    pub fn release_unused(&self) -> Result<()> {
        self.session.release_unused().map(|_| ())
    }

    /// Bytes the stream-ordered pool holds but no buffer uses.
    /// # Errors
    /// Fails when the driver cannot report them.
    pub fn unused_ordered_bytes(&self) -> Result<u64> {
        let reserved = self.session.pool_bytes(POOL_RESERVED)?;
        Ok(reserved.saturating_sub(self.session.pool_bytes(POOL_USED)?))
    }

    /// Wait for every bulk copy queued so far.
    /// # Errors
    /// Returns device failures.
    pub(crate) fn synchronize_bulk(&self) -> Result<()> {
        self.session.synchronize_bulk()
    }

    /// Queue a copy of `bytes` bytes at `start` in `source` to `offset` in `host`, after all work
    /// queued so far. Both may be dropped at once: `host` waits for its copies and `source` is
    /// freed behind this one. Later writes to a stream-ordered `source` that is kept instead are
    /// not ordered behind the copy, so that kernels need not wait for it.
    /// # Errors
    /// Rejects a range outside either allocation or another session's memory, and returns the
    /// driver's refusal.
    pub(crate) fn bulk_read(
        &self,
        (host, offset): (&Pinned, usize),
        (source, start): (&Buffer, usize),
        bytes: usize,
    ) -> Result<()> {
        let destination = self.host_range(host, offset, bytes)?;
        let source_address = self.device_range(source, start, bytes)?;
        let _idle = self.session.outside_capture()?;
        self.session.order(After::Main)?;
        // SAFETY: both ranges were checked. `Pinned::drop` waits for this stream, and a buffer's
        // free is queued behind it: on this stream when ordered, else through the edge below.
        let status = unsafe {
            (self.session.driver.memcpy_dtoh)(
                destination,
                source_address,
                bytes,
                self.session.ordered.stream,
            )
        };
        if !source.ordered {
            // Dropping an ordinary buffer waits for the main stream only.
            self.session.order_after_copy()?;
        }
        self.session.driver.check(status)
    }

    /// Queue a copy of `bytes` bytes at `offset` in `host` to `start` in `destination`, after all
    /// work queued so far; work queued on this stream afterwards sees them. Both may be dropped
    /// at once, as for [`Self::bulk_read`].
    /// # Errors
    /// As [`Self::bulk_read`].
    pub(crate) fn bulk_write(
        &self,
        (destination, start): (&Buffer, usize),
        (host, offset): (&Pinned, usize),
        bytes: usize,
    ) -> Result<()> {
        let source = self.host_range(host, offset, bytes)?;
        let destination_address = self.device_range(destination, start, bytes)?;
        let _idle = self.session.outside_capture()?;
        self.session.order(After::Main)?;
        // SAFETY: as in `bulk_read`; the edge below orders every later use of the destination.
        let status = unsafe {
            (self.session.driver.memcpy_htod)(
                destination_address,
                source,
                bytes,
                self.session.ordered.stream,
            )
        };
        self.session.order_after_copy()?;
        self.session.driver.check(status)
    }

    fn host_range(&self, host: &Pinned, offset: usize, bytes: usize) -> Result<*mut c_void> {
        if !Arc::ptr_eq(&host.session, &self.session)
            || offset.checked_add(bytes).is_none_or(|end| end > host.bytes)
        {
            return Err(Error::invalid("bulk copy outside the host block"));
        }
        // SAFETY: the offset lies inside the allocation, as checked above.
        Ok(unsafe { host.pointer.cast::<u8>().add(offset) }.cast())
    }

    fn device_range(&self, buffer: &Buffer, start: usize, bytes: usize) -> Result<CuDeviceptr> {
        if !Arc::ptr_eq(&buffer.session, &self.session)
            || start
                .checked_add(bytes)
                .is_none_or(|end| end > buffer.bytes)
        {
            return Err(Error::invalid("bulk copy outside the device buffer"));
        }
        Ok(buffer.pointer + start as u64)
    }
}
