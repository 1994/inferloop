//! Memory allocated and freed in stream order, and a second stream for bulk host copies.
//!
//! Neither an allocation nor a free here waits for the device. Bulk copies run on their own
//! stream, so kernels keep running beside them; events order the two streams.
use super::{
    Buffer, CuDevice, CuDeviceptr, CuEvent, CuResult, CuStream, Device, Driver,
    EVENT_DISABLE_TIMING, Library, Pinned, RECORD_DEFAULT, Session, symbol,
};
use infer_core::{Error, Result};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

type CuMemoryPool = *mut c_void;
type PoolCreate = unsafe extern "C" fn(*mut CuMemoryPool, *const CuMemPoolProps) -> CuResult;
type PoolDestroy = unsafe extern "C" fn(CuMemoryPool) -> CuResult;
type PoolTrim = unsafe extern "C" fn(CuMemoryPool, usize) -> CuResult;
type PoolAttribute = unsafe extern "C" fn(CuMemoryPool, i32, *mut c_void) -> CuResult;
type PoolAlloc = unsafe extern "C" fn(*mut CuDeviceptr, usize, CuMemoryPool, CuStream) -> CuResult;
type FreeAsync = unsafe extern "C" fn(CuDeviceptr, CuStream) -> CuResult;
type StreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, u32) -> CuResult;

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
}

impl Ordered {
    pub(super) const fn absent() -> Self {
        Self {
            stream: ptr::null_mut(),
            pool: ptr::null_mut(),
            edge: Mutex::new(ptr::null_mut()),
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
        driver.check(unsafe { (calls.pool_create)(&raw mut self.pool, &raw const props) })?;
        // Freed blocks stay with the pool until an allocation elsewhere needs them; returning
        // them on every synchronization would make the next allocation ask the system again.
        let mut keep = u64::MAX;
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

    /// Wait for the bulk stream on the host.
    pub(super) fn synchronize_bulk(&self) -> Result<()> {
        self.bind()?;
        // SAFETY: the stream belongs to this session and its context is current.
        let status = unsafe { (self.driver.stream_sync)(self.ordered.stream) };
        self.driver.check(status)
    }

    /// Return the pool's unused memory to the driver, waiting for both streams first: a block
    /// counts as unused only once its queued free has been seen to finish.
    pub(super) fn release_unused(&self) -> Result<()> {
        self.synchronize()?;
        self.synchronize_bulk()?;
        // SAFETY: the pool belongs to this session.
        let status = unsafe { (self.driver.ordered.pool_trim)(self.ordered.pool, 0) };
        self.driver.check(status)
    }

    /// Free pool memory after everything both streams have queued so far, without waiting.
    /// # Safety
    /// `pointer` must come from this session's pool and be freed only once.
    pub(super) unsafe fn free_ordered(&self, pointer: CuDeviceptr) -> Result<()> {
        // The bulk stream may still read the block, so the free goes behind both streams there.
        // On the main stream it would make kernels wait for the copy.
        self.order(After::Main)?;
        // SAFETY: the caller guarantees the pointer; the stream belongs to this session.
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

impl Device {
    /// Allocate `bytes` in stream order: neither this nor dropping the buffer waits for the
    /// device. Work queued on this stream from here on may use it.
    /// # Errors
    /// Fails when the device has no room for the allocation.
    pub fn alloc_ordered(&self, bytes: usize) -> Result<Buffer> {
        self.pool_alloc(bytes, self.session.stream)
    }

    fn pool_alloc(&self, bytes: usize, stream: CuStream) -> Result<Buffer> {
        self.session.bind()?;
        let mut pointer: CuDeviceptr = 0;
        // SAFETY: `pointer` is writable; the pool and stream belong to this session.
        let status = unsafe {
            (self.session.driver.ordered.pool_alloc)(
                &raw mut pointer,
                bytes,
                self.session.ordered.pool,
                stream,
            )
        };
        self.session.driver.check(status)?;
        Ok(Buffer {
            session: Arc::clone(&self.session),
            pointer,
            bytes,
            ordered: true,
        })
    }

    /// Bytes the stream-ordered pool holds but no buffer uses.
    /// # Errors
    /// Fails when the driver cannot report them.
    pub fn unused_ordered_bytes(&self) -> Result<u64> {
        let reserved = self.session.pool_bytes(POOL_RESERVED)?;
        Ok(reserved.saturating_sub(self.session.pool_bytes(POOL_USED)?))
    }

    /// Order bulk copies queued from here on after everything on this stream.
    /// # Errors
    /// Returns the driver's refusal.
    pub(crate) fn bulk_after_main(&self) -> Result<()> {
        self.session.order(After::Main)
    }

    /// Order work queued on this stream from here on after every bulk copy.
    /// # Errors
    /// Returns the driver's refusal.
    pub(crate) fn main_after_bulk(&self) -> Result<()> {
        self.session.order(After::Bulk)
    }

    /// Memory only bulk copies may use until [`Self::main_after_bulk`].
    /// # Errors
    /// Fails when the device has no room for the allocation.
    pub(crate) fn alloc_bulk(&self, bytes: usize) -> Result<Buffer> {
        self.pool_alloc(bytes, self.session.ordered.stream)
    }

    /// Queue a copy of `bytes` bytes from device memory at `source` to `offset` in `host`.
    /// # Safety
    /// `source` must start `bytes` live bytes of this context's device memory that stay live
    /// until the bulk stream has passed the copy, and `host` must stay allocated as long.
    pub(crate) unsafe fn bulk_read(
        &self,
        (host, offset): (&Pinned, usize),
        source: u64,
        bytes: usize,
    ) -> Result<()> {
        let destination = host.range(offset, bytes)?;
        self.session.bind()?;
        // SAFETY: the host range was checked; the caller guarantees the device range.
        self.session.driver.check(unsafe {
            (self.session.driver.memcpy_dtoh)(
                destination,
                source,
                bytes,
                self.session.ordered.stream,
            )
        })
    }

    /// Queue a copy of `bytes` bytes from `offset` in `host` to device memory at `destination`.
    /// # Safety
    /// As [`Self::bulk_read`], with `destination` writable.
    pub(crate) unsafe fn bulk_write(
        &self,
        destination: u64,
        (host, offset): (&Pinned, usize),
        bytes: usize,
    ) -> Result<()> {
        let source = host.range(offset, bytes)?;
        self.session.bind()?;
        // SAFETY: the host range was checked; the caller guarantees the device range.
        self.session.driver.check(unsafe {
            (self.session.driver.memcpy_htod)(
                destination,
                source,
                bytes,
                self.session.ordered.stream,
            )
        })
    }
}

impl Pinned {
    /// Address of `bytes` bytes at `offset`.
    fn range(&self, offset: usize, bytes: usize) -> Result<*mut c_void> {
        if offset.checked_add(bytes).is_none_or(|end| end > self.bytes) {
            return Err(Error::invalid("bulk copy exceeds the host block"));
        }
        // SAFETY: the offset lies inside the allocation, as checked above.
        Ok(unsafe { self.pointer.cast::<u8>().add(offset) }.cast())
    }
}
