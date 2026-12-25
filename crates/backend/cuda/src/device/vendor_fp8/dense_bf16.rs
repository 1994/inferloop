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
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TYPE_BF16: i32 = 14;
/// Timed launches per algorithm; the fastest one counts, which discards scheduling noise.
const SAMPLES: usize = 3;
/// A candidate replaces the library's choice only when it takes at most this many percent of its
/// time, so timing noise never changes which algorithm a model runs.
const MAX_PERCENT_OF_DEFAULT: u128 = 92;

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

    /// Time the library's candidates against `default`, its own choice, once per shape. Must run
    /// before a graph captures the shape.
    ///
    /// # Errors
    /// Reports descriptor, launch and synchronization failures.
    pub fn settle(
        &self,
        device: &CudaDevice,
        key: Key,
        pointers: [u64; GEMM_OPERANDS],
        default: impl Fn() -> Result<()>,
    ) -> Result<()> {
        let Some(context) = &self.context else {
            return Ok(());
        };
        let known = |settled: &HashMap<Key, _>| settled.contains_key(&key);
        if !aligned(pointers) || self.settled.lock().map_or(true, |settled| known(&settled)) {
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
        let baseline = time(device, default)?;
        let mut best: Option<(Duration, Algorithm)> = None;
        for candidate in heuristic_candidates(context, &descriptors)? {
            if candidate.state != SUCCESS || candidate.workspace > 0 {
                continue;
            }
            let algorithm = Algorithm {
                context: Arc::clone(context),
                prepared: Prepared {
                    descriptors: Arc::clone(&descriptors),
                    algo: candidate.algo,
                    workspace: 0,
                },
            };
            let elapsed = time(device, || algorithm.launch(pointers))?;
            if best.as_ref().is_none_or(|(fastest, _)| elapsed < *fastest) {
                best = Some((elapsed, algorithm));
            }
        }
        let best = best.filter(|(elapsed, _)| {
            elapsed.as_nanos() * 100 <= baseline.as_nanos() * MAX_PERCENT_OF_DEFAULT
        });
        tracing::info!(
            target: "infer::tuning",
            rows = m,
            outputs = n,
            columns = k,
            default_us = baseline.as_secs_f64() * 1e6,
            chosen_us = best.as_ref().map(|(elapsed, _)| elapsed.as_secs_f64() * 1e6),
            "BF16 product algorithm measured"
        );
        if let Ok(mut settled) = self.settled.lock() {
            settled.insert(key, best.map(|(_, algorithm)| Arc::new(algorithm)));
        }
        Ok(())
    }
}

fn aligned(pointers: [u64; GEMM_OPERANDS]) -> bool {
    pointers
        .into_iter()
        .all(|pointer| pointer.is_multiple_of(u64::from(ALIGNMENT)))
}

/// Shortest of [`SAMPLES`] launches on an otherwise idle device, after one that loads the kernel.
fn time(device: &CudaDevice, launch: impl Fn() -> Result<()>) -> Result<Duration> {
    let drain = || device.drain().map_err(|report| error(report.to_string()));
    launch()?;
    drain()?;
    let mut fastest = Duration::MAX;
    for _ in 0..SAMPLES {
        let started = Instant::now();
        launch()?;
        drain()?;
        fastest = fastest.min(started.elapsed());
    }
    Ok(fastest)
}
