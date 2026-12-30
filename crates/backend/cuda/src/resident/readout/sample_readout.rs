//! Device sampling decisions for verify, draft and decode lanes: draws and verification read
//! only a token and a status per lane instead of the lane's logits.
use crate::buffers::buffer;
use crate::device::{CudaDevice, PinnedUpload, ReadbackSource, Readbacks};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::extent::{bytes_of, elements};
use crate::resident::readout::activations::BatchOutput;
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::SamplePlan;
use infer_executor::{
    SAMPLE_DRAFT_WORDS, decode_sample_decisions, pack_draft_rows_into, pack_sample_rows_into,
};
use infer_kernel_api::abi::{SAMPLE_RESULT_WORDS, SampleRow};
use infer_sampling::DraftTable;
use infer_speculation::LaneDecision;

/// The `(token, status)` words the kernel writes per lane.
const RESULT_WORDS: usize = SAMPLE_RESULT_WORDS as usize;
#[cfg(test)]
use std::cell::Cell;
#[cfg(test)]
use std::mem::DropGuard;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

/// One `sample_rows` launch over a slot graph's logits, with its parameters and results.
pub struct SampleReadout {
    // The graph is destroyed before every buffer it references.
    graph: Graph,
    params: Allocation<u32>,
    upload: Vec<u32>,
    staging: PinnedUpload<u32>,
    /// The distributions verified candidates were drawn from, read for rows with a support.
    drafts: Allocation<u32>,
    draft_upload: Vec<u32>,
    draft_staging: PinnedUpload<u32>,
    results: Allocation<u32>,
    readbacks: Readbacks<u32>,
    rows: usize,
    vocabulary: usize,
}

impl SampleReadout {
    /// Parameter, draft and result words of `rows` lanes.
    fn extents(rows: usize) -> Result<(usize, usize, usize)> {
        Ok((
            elements(&[rows, SampleRow::WORDS])?,
            elements(&[rows, SAMPLE_DRAFT_WORDS])?,
            elements(&[rows, RESULT_WORDS])?,
        ))
    }

    /// Bytes [`Self::new`] retains for `rows` lanes: the buffers and their pinned host copies.
    /// # Errors
    /// Rejects a size past the byte range.
    pub fn required_bytes(rows: usize) -> Result<u64> {
        let (params, drafts, results) = Self::extents(rows)?;
        bytes_of::<u32>([params, drafts, results, params, drafts, results])
    }

    /// Capture sampling over `rows` contiguous logits rows, or `None` when the kernel source
    /// does not provide device sampling.
    /// # Errors
    /// Rejects an empty or ragged logits layout and fails as allocation or capture does.
    pub(in crate::resident) fn new(
        device: &CudaDevice,
        logits: &Allocation<f32>,
        rows: usize,
    ) -> Result<Option<Self>> {
        #[cfg(test)]
        if !DEVICE_SAMPLING.get() {
            return Ok(None);
        }
        if rows == 0 || logits.is_empty() || !logits.len().is_multiple_of(rows) {
            return Err(Error::invalid("sample readout logits layout"));
        }
        let vocabulary = logits.len() / rows;
        let runtime = device.runtime();
        let (param_words, draft_words, result_words) = Self::extents(rows)?;
        let params = runtime.zeros(param_words)?;
        let drafts = runtime.zeros(draft_words)?;
        let results = runtime.zeros(result_words)?;
        let plan = SamplePlan {
            rows,
            vocabulary,
            offset: 0,
        };
        let kernels = device.kernels();
        let captured = device.tile().capture(|scope| {
            kernels.sampling.sample_rows(
                scope,
                &plan,
                (buffer(&params)?, buffer(&drafts)?),
                buffer(logits)?,
                buffer(&results)?,
            )
        });
        let graph = match captured {
            Err(error) if error.code == ErrorCode::Unsupported => return Ok(None),
            captured => captured?,
        };
        tracing::debug!(target: "infer::capture", device_sample_readout = true, rows,
            vocabulary, "GPU sample readout captured");
        Ok(Some(Self {
            graph,
            params,
            upload: Vec::with_capacity(param_words),
            staging: PinnedUpload::single(device, param_words)?,
            drafts,
            draft_upload: Vec::with_capacity(draft_words),
            draft_staging: PinnedUpload::single(device, draft_words)?,
            results,
            readbacks: Readbacks::allocated(device, result_words)?,
            rows,
            vocabulary,
        }))
    }

    /// Enqueue the upload of `rows`' parameters and of the draft distributions they verify against,
    /// ordered before the next replay on the stream.
    /// Lanes past `rows` and lanes `active` rejects are skipped.
    /// # Errors
    /// Rejects more rows than the launch covers and fails as the upload does.
    pub(in crate::resident) fn upload(
        &mut self,
        device: &CudaDevice,
        (rows, drafts): (&[SampleRow], Option<&DraftTable>),
        active: impl Fn(usize) -> bool,
    ) -> Result<()> {
        if let Some(drafts) = drafts {
            pack_draft_rows_into(rows, drafts, &mut self.draft_upload)?;
            if !self.draft_upload.is_empty() {
                self.draft_staging
                    .copy(device, &self.drafts, &self.draft_upload)?;
            }
        }
        pack_sample_rows_into(rows, self.rows, active, &mut self.upload)?;
        self.staging.copy(device, &self.params, &self.upload)
    }

    /// The graph to replay after the slot graph, its result owner and the results tensor.
    pub(in crate::resident) fn tail(&mut self) -> (&Graph, &mut Readbacks<u32>, Allocation<u32>) {
        #[cfg(test)]
        SAMPLED_ROUNDS.fetch_add(1, Ordering::AcqRel);
        (&self.graph, &mut self.readbacks, self.results.clone())
    }

    /// Each lane's decision from the result words, as many as `rows`; a skipped lane, or one
    /// `active` rejects, leaves the decision to the host.
    /// # Errors
    /// Rejects a short result buffer, an unknown status and a token outside the vocabulary.
    pub(in crate::resident) fn decisions(
        &self,
        rows: &[SampleRow],
        words: &[u32],
        active: impl Fn(usize) -> bool,
    ) -> Result<Vec<LaneDecision>> {
        let (decisions, fallbacks) = decode_sample_decisions(rows, words, self.vocabulary, active)?;
        #[cfg(test)]
        if fallbacks > 0 {
            FALLBACK_LANES.fetch_add(fallbacks, Ordering::AcqRel);
        }
        #[cfg(not(test))]
        let _ = fallbacks;
        Ok(decisions)
    }
}

/// Pair the hidden row of each `(hidden, logits)` source pair in `read` with the logits the host
/// needs: pair `i` reads logits row `fallback[i]` of `logits`, through the same source slots as
/// the replay, so the staging that replay prepared serves the copy. Other pairs get no logits.
/// # Errors
/// Rejects a short readback and fails as the copy does.
pub(in crate::resident) async fn host_rows(
    device: &CudaDevice,
    readbacks: &mut Readbacks,
    read: Vec<Vec<f32>>,
    (logits, vocabulary): (&Allocation<f32>, usize),
    fallback: &[Option<usize>],
) -> Result<BatchOutput> {
    let mut host = if fallback.iter().any(Option::is_some) {
        let mut sources = Vec::with_capacity(2 * fallback.len());
        for row in fallback {
            sources.push(None);
            sources
                .push(row.map(|row| ReadbackSource::slice(logits, row * vocabulary, vocabulary)));
        }
        readbacks.read_sources_async(device, &sources).await?
    } else {
        Vec::new()
    }
    .into_iter();
    let mut read = read.into_iter();
    fallback
        .iter()
        .map(|_| {
            let hidden = read
                .next()
                .ok_or_else(|| Error::invariant("sampled hidden readback"))?;
            read.next();
            host.next();
            Ok((hidden, host.next().unwrap_or_default()))
        })
        .collect()
}

#[cfg(test)]
thread_local! { static DEVICE_SAMPLING: Cell<bool> = const { Cell::new(true) }; }

/// Run `run` with readouts captured on this thread sampling on the device or leaving every lane
/// to the host, restoring the previous choice afterwards.
#[cfg(test)]
pub fn with_device_sampling<T>(enabled: bool, run: impl FnOnce() -> T) -> T {
    let _restore = DropGuard::new(DEVICE_SAMPLING.replace(enabled), |prev| {
        DEVICE_SAMPLING.set(prev);
    });
    run()
}

/// Rounds of any slot graph decided by device sampling in this process.
#[cfg(test)]
static SAMPLED_ROUNDS: AtomicUsize = AtomicUsize::new(0);

/// How many rounds of any slot graph device sampling has decided in this process.
#[cfg(test)]
pub fn sampled_rounds() -> usize {
    SAMPLED_ROUNDS.load(Ordering::Acquire)
}

/// Lanes the kernel left to the host in this process.
#[cfg(test)]
static FALLBACK_LANES: AtomicUsize = AtomicUsize::new(0);

/// Decode rounds, target or draft, device sampling has drawn in this process.
#[cfg(test)]
static DECODE_ROUNDS: AtomicUsize = AtomicUsize::new(0);

/// Count a decode round drawn on the device.
#[cfg(test)]
pub fn count_decode_round() {
    DECODE_ROUNDS.fetch_add(1, Ordering::AcqRel);
}

/// How many decode rounds, target or draft, device sampling has drawn in this process.
#[cfg(test)]
pub fn decode_rounds() -> usize {
    DECODE_ROUNDS.load(Ordering::Acquire)
}

/// How many lanes the kernel has left to the host in this process.
#[cfg(test)]
pub fn fallback_lanes() -> usize {
    FALLBACK_LANES.load(Ordering::Acquire)
}
