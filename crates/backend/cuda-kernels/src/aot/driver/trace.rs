//! Opt-in thread-local CUDA graph capture recorder for deterministic sequence comparisons.
//!
//! Recording is inactive unless a caller explicitly enters [`record`]. When inactive, every
//! driver launch, copy, and foreign hook executes a single thread-local boolean check with zero
//! allocations and zero effect on graph replay.

use crate::contract::recording::ForeignTrace;
use sha2::{Digest, Sha256};
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::fmt::{self, Display, Formatter};

/// Domain separator for per-graph capture digests.
const GRAPH_DIGEST_DOMAIN: &[u8] = b"inferloop.cuda.capture_digest.v1\0";
/// Domain separator for multi-graph capture-trace digests.
const TRACE_DIGEST_DOMAIN: &[u8] = b"inferloop.cuda.capture_trace.v1\0";
/// Synthetic operation name for driver device-to-device memory copies.
const MEMCPY_KERNEL_NAME: &str = "<memcpy_dtod>";
/// Byte count of a SHA-256 digest.
const DIGEST_BYTES: usize = 32;
/// Hex characters per digest byte.
const HEX_PER_BYTE: usize = 2;
/// High-nibble shift when hex-encoding a byte.
const HIGH_NIBBLE_SHIFT: u32 = 4;
/// Low-nibble mask when hex-encoding a byte.
const LOW_NIBBLE_MASK: u8 = 0x0f;
/// Lowercase hexadecimal alphabet.
const HEX_ALPHABET: &[u8; 16] = b"0123456789abcdef";

const TAG_ADDRESS: u8 = 1;
const TAG_U32: u8 = 2;
const TAG_I32: u8 = 3;
const TAG_U64: u8 = 4;
const TAG_F32_BITS: u8 = 5;
const TAG_STRUCT_BYTES: u8 = 6;
const TAG_OPAQUE: u8 = 7;

/// One deterministic, address-free operation argument recorded during CUDA graph capture.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RecordedArg {
    /// Device pointer parameter; records only null vs non-null, never the address value.
    Address {
        /// True when the pointer was non-null.
        non_null: bool,
    },
    /// Unsigned 32-bit scalar argument.
    U32(u32),
    /// Signed 32-bit scalar argument.
    I32(i32),
    /// Unsigned 64-bit scalar argument (for example copy byte length or vendor GEMM extent).
    U64(u64),
    /// Raw IEEE-754 bit pattern of an `f32` scalar argument.
    F32Bits(u32),
    /// By-value struct argument whose contents may embed device pointers; records only byte size.
    StructBytes(usize),
    /// Untyped raw argument slot from a direct driver launch without typed metadata.
    Opaque,
}

impl RecordedArg {
    fn hash_into(self, hasher: &mut Sha256) {
        match self {
            Self::Address { non_null } => {
                hasher.update([TAG_ADDRESS, u8::from(non_null)]);
            }
            Self::U32(value) => {
                hasher.update([TAG_U32]);
                hasher.update(value.to_le_bytes());
            }
            Self::I32(value) => {
                hasher.update([TAG_I32]);
                hasher.update(value.to_le_bytes());
            }
            Self::U64(value) => {
                hasher.update([TAG_U64]);
                hasher.update(value.to_le_bytes());
            }
            Self::F32Bits(bits) => {
                hasher.update([TAG_F32_BITS]);
                hasher.update(bits.to_le_bytes());
            }
            Self::StructBytes(bytes) => {
                hasher.update([TAG_STRUCT_BYTES]);
                hasher.update(usize_to_u64(bytes).to_le_bytes());
            }
            Self::Opaque => {
                hasher.update([TAG_OPAQUE]);
            }
        }
    }
}

/// One operation recorded into a captured CUDA graph, stripped of device pointer addresses.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RecordedLaunch {
    /// Resolved kernel symbol name, `<memcpy_dtod>`, or vendor foreign operation name.
    pub kernel: String,
    /// Grid dimensions `(x, y, z)`; `(0, 0, 0)` for non-kernel operations.
    pub grid: (u32, u32, u32),
    /// Thread-block dimensions `(x, y, z)`; `(0, 0, 0)` for non-kernel operations.
    pub block: (u32, u32, u32),
    /// Dynamic shared memory in bytes.
    pub shared_mem_bytes: u32,
    /// Whether programmatic dependent launch (`cuLaunchKernelEx`) was requested.
    pub dependent: bool,
    /// Address-free arguments in parameter order.
    pub args: Vec<RecordedArg>,
}

impl RecordedLaunch {
    fn hash_into(&self, hasher: &mut Sha256) {
        hasher.update(usize_to_u64(self.kernel.len()).to_le_bytes());
        hasher.update(self.kernel.as_bytes());
        for dim in [
            self.grid.0,
            self.grid.1,
            self.grid.2,
            self.block.0,
            self.block.1,
            self.block.2,
            self.shared_mem_bytes,
        ] {
            hasher.update(dim.to_le_bytes());
        }
        hasher.update([u8::from(self.dependent)]);
        hasher.update(usize_to_u64(self.args.len()).to_le_bytes());
        for arg in &self.args {
            arg.hash_into(hasher);
        }
    }
}

/// Ordered operations captured into one CUDA graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedGraph {
    index: usize,
    launches: Vec<RecordedLaunch>,
}

impl CapturedGraph {
    /// Zero-based capture index within the enclosing [`CaptureTrace`].
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// Operations recorded into this graph, in capture order.
    #[must_use]
    pub fn launches(&self) -> &[RecordedLaunch] {
        &self.launches
    }

    /// Deterministic SHA-256 digest of this graph's recorded launch sequence.
    #[must_use]
    pub fn digest(&self) -> [u8; DIGEST_BYTES] {
        let mut hasher = Sha256::new();
        hasher.update(GRAPH_DIGEST_DOMAIN);
        hasher.update(usize_to_u64(self.launches.len()).to_le_bytes());
        for launch in &self.launches {
            launch.hash_into(&mut hasher);
        }
        hasher.finalize().into()
    }

    /// Lowercase hexadecimal encoding of [`Self::digest`].
    #[must_use]
    pub fn digest_hex(&self) -> String {
        encode_hex(&self.digest())
    }
}

/// First divergence between two [`CaptureTrace`] recordings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureDiff {
    /// Different number of captured graphs.
    GraphCount { expected: usize, actual: usize },
    /// Graph `graph` recorded a different number of launches.
    LaunchCount {
        graph: usize,
        expected: usize,
        actual: usize,
    },
    /// Launch `launch` inside `graph` differed in kernel, geometry, or scalar arguments.
    LaunchMismatch {
        graph: usize,
        launch: usize,
        expected: Box<RecordedLaunch>,
        actual: Box<RecordedLaunch>,
    },
}

impl Display for CaptureDiff {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::GraphCount { expected, actual } => {
                write!(
                    f,
                    "captured graph count differs: expected {expected}, actual {actual}"
                )
            }
            Self::LaunchCount {
                graph,
                expected,
                actual,
            } => write!(
                f,
                "graph #{graph} launch count differs: expected {expected}, actual {actual}"
            ),
            Self::LaunchMismatch {
                graph,
                launch,
                expected,
                actual,
            } => write!(
                f,
                "graph #{graph} launch #{launch} differs:\n  expected: {expected:?}\n  actual:   {actual:?}"
            ),
        }
    }
}

/// Sequence of CUDA graphs captured inside one [`record`] scope.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CaptureTrace {
    graphs: Vec<CapturedGraph>,
}

impl CaptureTrace {
    /// Captured graphs in completion order.
    #[must_use]
    pub fn graphs(&self) -> &[CapturedGraph] {
        &self.graphs
    }

    /// Number of captured graphs in this trace.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.graphs.len()
    }

    /// True when no graphs were captured.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    /// Total operations recorded across all captured graphs.
    #[must_use]
    pub fn total_launches(&self) -> usize {
        self.graphs.iter().map(|graph| graph.launches.len()).sum()
    }

    /// Per-graph SHA-256 digests in capture order.
    #[must_use]
    pub fn digests(&self) -> Vec<[u8; DIGEST_BYTES]> {
        self.graphs.iter().map(CapturedGraph::digest).collect()
    }

    /// Per-graph lowercase hexadecimal digests in capture order.
    #[must_use]
    pub fn digests_hex(&self) -> Vec<String> {
        self.graphs.iter().map(CapturedGraph::digest_hex).collect()
    }

    /// Combined SHA-256 digest over all per-graph digests in order.
    #[must_use]
    pub fn combined_digest(&self) -> [u8; DIGEST_BYTES] {
        let mut hasher = Sha256::new();
        hasher.update(TRACE_DIGEST_DOMAIN);
        hasher.update(usize_to_u64(self.graphs.len()).to_le_bytes());
        for graph in &self.graphs {
            hasher.update(graph.digest());
        }
        hasher.finalize().into()
    }

    /// Lowercase hexadecimal encoding of [`Self::combined_digest`].
    #[must_use]
    pub fn combined_digest_hex(&self) -> String {
        encode_hex(&self.combined_digest())
    }

    /// Return the first structural or scalar difference against `other`, or `None` when identical.
    #[must_use]
    pub fn diff(&self, other: &Self) -> Option<CaptureDiff> {
        if self.graphs.len() != other.graphs.len() {
            return Some(CaptureDiff::GraphCount {
                expected: self.graphs.len(),
                actual: other.graphs.len(),
            });
        }
        for (graph_idx, (expected_graph, actual_graph)) in
            self.graphs.iter().zip(&other.graphs).enumerate()
        {
            for (launch_idx, (expected, actual)) in expected_graph
                .launches
                .iter()
                .zip(&actual_graph.launches)
                .enumerate()
            {
                if expected != actual {
                    return Some(CaptureDiff::LaunchMismatch {
                        graph: graph_idx,
                        launch: launch_idx,
                        expected: Box::new(expected.clone()),
                        actual: Box::new(actual.clone()),
                    });
                }
            }
            if expected_graph.launches.len() != actual_graph.launches.len() {
                return Some(CaptureDiff::LaunchCount {
                    graph: graph_idx,
                    expected: expected_graph.launches.len(),
                    actual: actual_graph.launches.len(),
                });
            }
        }
        None
    }

    /// Human-readable one-line-per-graph digest summary.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut lines = Vec::with_capacity(self.graphs.len() + 1);
        lines.push(format!(
            "graphs={} total_launches={} combined={}",
            self.graphs.len(),
            self.total_launches(),
            self.combined_digest_hex()
        ));
        for graph in &self.graphs {
            lines.push(format!(
                "  graph#{}: launches={} digest={}",
                graph.index,
                graph.launches.len(),
                graph.digest_hex()
            ));
        }
        lines.join("\n")
    }
}

struct ActiveGraph {
    stream: usize,
    launches: Vec<RecordedLaunch>,
}

#[derive(Default)]
struct RecorderState {
    completed: Vec<CapturedGraph>,
    in_flight: Vec<ActiveGraph>,
    typed_depth: usize,
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
    static RECORDER: RefCell<Option<RecorderState>> = const { RefCell::new(None) };
}

struct RecordGuard {
    previous_active: bool,
    previous_state: Option<RecorderState>,
}

impl Drop for RecordGuard {
    fn drop(&mut self) {
        ACTIVE.set(self.previous_active);
        RECORDER.with(|slot| {
            *slot.borrow_mut() = self.previous_state.take();
        });
    }
}

/// Record every CUDA graph captured on the current thread while `run` executes.
///
/// Restores prior thread-local recording state even if `run` unwinds.
pub fn record<T>(run: impl FnOnce() -> T) -> (T, CaptureTrace) {
    let previous_active = ACTIVE.replace(true);
    let previous_state = RECORDER.with(|slot| slot.borrow_mut().replace(RecorderState::default()));
    let guard = RecordGuard {
        previous_active,
        previous_state,
    };
    let output = run();
    let graphs = RECORDER.with(|slot| {
        slot.borrow_mut()
            .take()
            .map_or_else(Vec::new, |state| state.completed)
    });
    drop(guard);
    (output, CaptureTrace { graphs })
}

struct SuspendGuard {
    previous_active: bool,
}

impl Drop for SuspendGuard {
    fn drop(&mut self) {
        ACTIVE.set(self.previous_active);
    }
}

/// Temporarily suspend capture recording on the current thread while `run` executes.
///
/// Used around one-time warmup or algorithm-selection probe captures so probe graphs do not
/// perturb model capture digests.
#[inline]
pub fn suspend<T>(run: impl FnOnce() -> T) -> T {
    if !ACTIVE.get() {
        return run();
    }
    suspend_slow(run)
}

#[cold]
fn suspend_slow<T>(run: impl FnOnce() -> T) -> T {
    let previous_active = ACTIVE.replace(false);
    let _guard = SuspendGuard { previous_active };
    run()
}

/// Fast check for whether the current thread has an active capture recorder.
#[inline]
pub(crate) fn is_active() -> bool {
    ACTIVE.get()
}

/// True when the current thread is actively recording captures and `stream` is in capture mode.
#[inline]
pub(crate) fn is_capturing_stream(stream: usize) -> bool {
    if !ACTIVE.get() {
        return false;
    }
    is_capturing_stream_slow(stream)
}

#[cold]
fn is_capturing_stream_slow(stream: usize) -> bool {
    RECORDER.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_some_and(|state| state.in_flight.iter().any(|graph| graph.stream == stream))
    })
}

/// RAII frame for one in-flight `Device::capture`; drops uncommitted frames on error or unwind.
pub(crate) struct GraphGuard {
    stream: usize,
    committed: bool,
}

impl GraphGuard {
    /// Commit the captured graph into the active [`CaptureTrace`].
    pub(crate) fn commit(mut self) {
        self.committed = true;
        commit_graph_slow(self.stream);
    }
}

impl Drop for GraphGuard {
    fn drop(&mut self) {
        if !self.committed {
            abort_graph_slow(self.stream);
        }
    }
}

/// Begin tracing one graph capture on `stream`, returning `None` when tracing is inactive.
#[inline]
pub(crate) fn begin_graph(stream: usize) -> Option<GraphGuard> {
    if !ACTIVE.get() {
        return None;
    }
    Some(begin_graph_slow(stream))
}

#[cold]
fn begin_graph_slow(stream: usize) -> GraphGuard {
    RECORDER.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.in_flight.push(ActiveGraph {
                stream,
                launches: Vec::new(),
            });
        }
    });
    GraphGuard {
        stream,
        committed: false,
    }
}

#[cold]
fn commit_graph_slow(stream: usize) {
    RECORDER.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut()
            && let Some(pos) = state
                .in_flight
                .iter()
                .rposition(|graph| graph.stream == stream)
        {
            let active = state.in_flight.remove(pos);
            let index = state.completed.len();
            state.completed.push(CapturedGraph {
                index,
                launches: active.launches,
            });
        }
    });
}

#[cold]
fn abort_graph_slow(stream: usize) {
    RECORDER.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut()
            && let Some(pos) = state
                .in_flight
                .iter()
                .rposition(|graph| graph.stream == stream)
        {
            let _discarded = state.in_flight.remove(pos);
        }
    });
}

/// Suppresses raw driver launch recording while a typed `KernelLaunch` is executing.
pub(crate) struct TypedLaunchGuard;

impl Drop for TypedLaunchGuard {
    fn drop(&mut self) {
        RECORDER.with(|slot| {
            if let Some(state) = slot.borrow_mut().as_mut() {
                state.typed_depth = state.typed_depth.saturating_sub(1);
            }
        });
    }
}

#[cold]
pub(crate) fn enter_typed_launch() -> TypedLaunchGuard {
    RECORDER.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut() {
            state.typed_depth = state.typed_depth.saturating_add(1);
        }
    });
    TypedLaunchGuard
}

#[cold]
pub(crate) fn record_typed_launch(
    stream: usize,
    kernel: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    dependent: bool,
    args: Vec<RecordedArg>,
) {
    push_launch(
        stream,
        RecordedLaunch {
            kernel: kernel.to_owned(),
            grid,
            block,
            shared_mem_bytes,
            dependent,
            args,
        },
    );
}

#[cold]
pub(crate) fn record_raw_launch(
    stream: usize,
    kernel: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared_mem_bytes: u32,
    dependent: bool,
    arg_count: usize,
) {
    let skip = RECORDER.with(|slot| {
        slot.borrow()
            .as_ref()
            .is_none_or(|state| state.typed_depth > 0)
    });
    if skip {
        return;
    }
    push_launch(
        stream,
        RecordedLaunch {
            kernel: kernel.to_owned(),
            grid,
            block,
            shared_mem_bytes,
            dependent,
            args: vec![RecordedArg::Opaque; arg_count],
        },
    );
}

#[cold]
pub(crate) fn record_memcpy(stream: usize, bytes: usize) {
    push_launch(
        stream,
        RecordedLaunch {
            kernel: MEMCPY_KERNEL_NAME.to_owned(),
            grid: (0, 0, 0),
            block: (0, 0, 0),
            shared_mem_bytes: 0,
            dependent: false,
            args: vec![RecordedArg::U64(usize_to_u64(bytes))],
        },
    );
}

#[cold]
pub(crate) fn record_foreign(stream: *mut c_void, foreign: ForeignTrace) {
    if !ACTIVE.get() {
        return;
    }
    let args = foreign.scalars.into_iter().map(RecordedArg::U64).collect();
    push_launch(
        stream as usize,
        RecordedLaunch {
            kernel: foreign.name.to_owned(),
            grid: (0, 0, 0),
            block: (0, 0, 0),
            shared_mem_bytes: 0,
            dependent: false,
            args,
        },
    );
}

fn push_launch(stream: usize, launch: RecordedLaunch) {
    RECORDER.with(|slot| {
        if let Some(state) = slot.borrow_mut().as_mut()
            && let Some(active) = state
                .in_flight
                .iter_mut()
                .rev()
                .find(|graph| graph.stream == stream)
        {
            active.launches.push(launch);
        }
    });
}

fn usize_to_u64(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn encode_hex(bytes: &[u8; DIGEST_BYTES]) -> String {
    let mut out = String::with_capacity(DIGEST_BYTES * HEX_PER_BYTE);
    for &byte in bytes {
        out.push(char::from(
            HEX_ALPHABET[usize::from(byte >> HIGH_NIBBLE_SHIFT)],
        ));
        out.push(char::from(
            HEX_ALPHABET[usize::from(byte & LOW_NIBBLE_MASK)],
        ));
    }
    out
}
