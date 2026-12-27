//! Measured cuBLASLt algorithms for BF16 products over weights larger than the L2 cache.
//!
//! `cublasGemmEx` runs the algorithm the library's cost model estimates to be fastest. For a
//! product whose weight does not fit the cache that estimate can be far off: what matters is how
//! close an algorithm streams the weight to the memory bandwidth, and the library's own later
//! candidates may be nearly twice as fast. The candidates are therefore timed once, before any
//! graph captures the shape, and only a clear win replaces the library's choice.
use super::{
    ALIGNMENT, Context, GEMM_OPERANDS, GEMM_RANK, Prepared, Result, SUCCESS, Shape, context, error,
    heuristic_candidates, launch, same_context, typed_descriptors,
};
use crate::device::CudaDevice;
use crate::device::paired_timing::{PairedTimes, measure_streaming};
use crate::kernel_source::runtime::Graph;
use infer_cuda_kernels::contract::{Foreign, ForeignTrace, Owner};
use infer_cuda_kernels::runtime::capture_trace;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

const TYPE_BF16: i32 = 14;
/// A candidate replaces the library's choice only when it is at least this much faster, so timing
/// noise never changes which algorithm a model runs.
const MIN_SPEEDUP: f32 = 1.08;

/// `[m, n, k]` and the output's cuBLAS data type.
type Key = ([usize; GEMM_RANK], i32);

/// One algorithm, launched without workspace.
pub struct Algorithm {
    context: Arc<Context>,
    prepared: Prepared,
}

impl Algorithm {
    /// Enqueue the product over `[input, weight, output]` on the stream it was chosen on.
    ///
    /// # Errors
    /// Reports the library's status.
    pub fn launch(&self, pointers: [u64; GEMM_OPERANDS]) -> Result<()> {
        launch(&self.context, &self.prepared, pointers, None, (0, 0))
    }
}

/// The algorithm each measured shape settled on, for one device and stream.
pub struct Choices {
    context: Option<Arc<Context>>,
    settled: Mutex<HashMap<Key, Option<Arc<Algorithm>>>>,
}

impl Choices {
    pub fn new(device: &CudaDevice) -> Self {
        Self {
            context: context(device),
            settled: Mutex::new(HashMap::new()),
        }
    }

    /// The algorithm that beat the library's choice for this product, if it was measured and its
    /// operands have the alignment the algorithm was selected for.
    pub fn get(&self, key: Key, pointers: [u64; GEMM_OPERANDS]) -> Option<Arc<Algorithm>> {
        if !aligned(pointers) {
            return None;
        }
        self.settled.lock().ok()?.get(&key)?.clone()
    }

    /// Whether [`Self::settle`] would measure this product.
    pub fn unsettled(&self, key: Key, pointers: [u64; GEMM_OPERANDS]) -> bool {
        self.context.is_some()
            && aligned(pointers)
            && self
                .settled
                .lock()
                .is_ok_and(|settled| !settled.contains_key(&key))
    }

    /// Time the library's candidates against `default`, a graph of its own choice, once per
    /// shape. `keep` owns the operands. Must run before a graph captures the shape. A candidate
    /// the device cannot run is passed over.
    ///
    /// # Errors
    /// Reports operand and descriptor failures.
    pub fn settle(
        &self,
        device: &CudaDevice,
        key: Key,
        (pointers, keep): ([u64; GEMM_OPERANDS], &[Owner]),
        default: &Graph,
    ) -> Result<()> {
        let Some(context) = &self.context else {
            return Ok(());
        };
        if !self.unsettled(key, pointers) {
            return Ok(());
        }
        for pointer in pointers {
            same_context(context, pointer)?;
        }
        let ([m, n, k], output) = key;
        let descriptors = Arc::new(typed_descriptors(
            context,
            Shape { m, n, k },
            (TYPE_BF16, output),
        )?);
        let mut best: Option<(PairedTimes, Arc<Algorithm>)> = None;
        for candidate in heuristic_candidates(context, &descriptors)? {
            if candidate.state != SUCCESS || candidate.workspace > 0 {
                continue;
            }
            let algorithm = Arc::new(Algorithm {
                context: Arc::clone(context),
                prepared: Prepared {
                    descriptors: Arc::clone(&descriptors),
                    algo: candidate.algo,
                    workspace: 0,
                },
            });
            let Ok(times) = time(device, (key, &algorithm, pointers, keep), default) else {
                continue;
            };
            if times.speedup >= MIN_SPEEDUP
                && best
                    .as_ref()
                    .is_none_or(|(fastest, _)| times.speedup > fastest.speedup)
            {
                best = Some((times, algorithm));
            }
        }
        if let Some((times, _)) = &best {
            tracing::debug!(
                target: "infer::tuning",
                rows = m,
                outputs = n,
                columns = k,
                default_ms = times.baseline_median_ms,
                chosen_ms = times.candidate_median_ms,
                "BF16 product algorithm replaced"
            );
        }
        if let Ok(mut settled) = self.settled.lock() {
            // The first result stays: captured graphs use its descriptors.
            settled
                .entry(key)
                .or_insert_with(|| best.map(|(_, algorithm)| algorithm));
        }
        Ok(())
    }
}

/// Paired times of `default` and `algorithm`. The first launch runs outside a capture, where the
/// library may still load what the algorithm needs.
fn time(
    device: &CudaDevice,
    (key, algorithm, pointers, keep): (Key, &Arc<Algorithm>, [u64; GEMM_OPERANDS], &[Owner]),
    default: &Graph,
) -> Result<PairedTimes> {
    algorithm.launch(pointers)?;
    let call = Launch(key, Arc::clone(algorithm), pointers);
    let graph = capture_trace::suspend(|| {
        device
            .tile()
            .capture(|scope| scope.foreign(call, keep.to_vec()))
    })?;
    measure_streaming(device, default, &graph)
}

/// One recorded launch of an algorithm.
struct Launch(Key, Arc<Algorithm>, [u64; GEMM_OPERANDS]);

impl Foreign for Launch {
    fn enqueue(self, stream: *mut c_void) -> Result<()> {
        if stream != self.1.context.stream.cast() {
            return Err(error("BF16 product stream mismatch"));
        }
        self.1.launch(self.2)
    }

    fn trace(&self) -> Option<ForeignTrace> {
        let ([m, n, k], out_dtype) = self.0;
        Some(ForeignTrace {
            name: "cublaslt::gemm_dense_bf16",
            scalars: vec![
                u64::try_from(m).unwrap_or(u64::MAX),
                u64::try_from(n).unwrap_or(u64::MAX),
                u64::try_from(k).unwrap_or(u64::MAX),
                u64::from(out_dtype.cast_unsigned()),
            ],
        })
    }
}

fn aligned(pointers: [u64; GEMM_OPERANDS]) -> bool {
    pointers
        .into_iter()
        .all(|pointer| pointer.is_multiple_of(u64::from(ALIGNMENT)))
}
