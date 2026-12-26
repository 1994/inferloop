//! Automatic VRAM-first / host-mmap-fallback residency and staging for Engram/PLE tables.
//!
//! When the device has enough free VRAM after loading backbone weights to keep the raw PLE table
//! alongside KV cache, activation arena, and graph headroom, the table is streamed into VRAM in
//! bounded chunks and each step uploads only `u32` row indices before replaying a captured gather
//! kernel. When VRAM is tight (for example a 32 GiB GPU hosting a 26 GiB backbone and a 20 GiB
//! PLE table), the table stays in host `mmap`: each step copies the rows it needs, still in their
//! stored encoding, into a small device window that the same kernel gathers from. Only an encoding
//! without a device gather kernel is decoded on the host and staged as F32 rows.
use super::phase::LoadProgress;
use super::staging::drain_on_err;
use crate::constants::{MAX_POOL_SLOTS, MAX_VERIFICATION_WIDTH, MIB, PREFILL_LANES};
use crate::device::{ColdPath, CudaDevice, DeviceProfile, PinnedUpload};
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::capture::ple::PLE_VERIFY_STAGING_ROWS;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{PleGatherFormat, PleGatherPlan};
use infer_ir::{MAX_PLE_NGRAM, PleNgram};
use infer_models::{PleDeviceFormat, PleHostTable};
use std::iter::successors;
use warm::TableWarmer;

mod warm;

/// Sentinel row index instructing the device gather kernel to zero-fill an inactive lane.
pub(super) const PLE_INACTIVE_ROW: u32 = u32::MAX;
/// Bounded pinned chunk size (16 MiB) used when streaming a raw PLE table into VRAM.
const PLE_UPLOAD_CHUNK_BYTES: usize = 16 * MIB;
/// Fraction (`1 / 5 = 20%`) of the effective VRAM budget kept free for KV pages and serving
/// concurrency before promoting an optional PLE table into VRAM.
const PLE_KV_RESERVE_DIVISOR: u64 = 5;
/// GGML block width required by device `Q8_0` and `IQ4_NL` gather kernels.
const GGML_BLOCK_ELEMS: usize = 32;

/// VRAM budget context available when deciding PLE residency after backbone loading.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct PleBudget {
    /// Total device-memory budget admitted by the caller (`None` uses all allocatable VRAM).
    pub memory_budget: Option<u64>,
    /// VRAM already consumed by backbone, draft, and vision weights during this load.
    pub backbone_used_bytes: u64,
    /// Shared prompt scratch charged against `memory_budget` after weight loading finishes.
    pub shared_scratch_bytes: u64,
    /// Additional fixed request-state reserve (such as block-draft KV rings) charged before admission.
    pub extra_state_reserve_bytes: u64,
}

/// Resolved residency for a model's Engram/PLE embedding table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleResidency {
    /// Raw table lives in GPU VRAM; steps upload only `u32` row indices and run device gather.
    Device,
    /// Table stays host `mmap`-backed; steps upload the rows they need.
    HostMmap,
}

impl PleResidency {
    /// Stable structured log label for the chosen residency mode.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Device => "device_vram",
            Self::HostMmap => "host_mmap",
        }
    }
}

/// Reserve kept free for runtime arenas, checkpoints, graphs, and KV pages before placing PLE in
/// VRAM. Derived strictly from the queried device profile and the caller's VRAM budget.
#[must_use]
pub fn ple_vram_reserve_bytes(profile: &DeviceProfile, memory_budget: Option<u64>) -> u64 {
    let budget_basis = memory_budget
        .unwrap_or(profile.total_memory_bytes)
        .min(profile.total_memory_bytes);
    let kv_reserve = budget_basis / PLE_KV_RESERVE_DIVISOR;
    profile
        .device_headroom_bytes()
        .saturating_add(profile.graph_headroom_bytes())
        .saturating_add(profile.arena_budget_bytes())
        .saturating_add(profile.checkpoint_budget_bytes())
        .saturating_add(kv_reserve)
}

/// Effective VRAM still available for optional weights plus serving state after accounting
/// for the caller's memory budget, already-loaded weights, and shared prompt scratch.
#[must_use]
pub const fn effective_vram_budget(
    memory_budget: Option<u64>,
    backbone_used_bytes: u64,
    shared_scratch_bytes: u64,
    allocatable_vram_bytes: u64,
) -> u64 {
    let capped = match memory_budget {
        Some(limit) => {
            let remaining = limit.saturating_sub(backbone_used_bytes);
            if remaining < allocatable_vram_bytes {
                remaining
            } else {
                allocatable_vram_bytes
            }
        }
        None => allocatable_vram_bytes,
    };
    capped.saturating_sub(shared_scratch_bytes)
}

/// Pure residency decision: choose GPU VRAM whenever the format has a device gather kernel and
/// `ple_bytes + reserve_bytes` fits inside `allocatable_vram_bytes`; otherwise use host `mmap`.
#[must_use]
pub const fn choose_ple_residency(
    allocatable_vram_bytes: u64,
    ple_bytes: u64,
    reserve_bytes: u64,
    device_format_supported: bool,
) -> PleResidency {
    if !device_format_supported || ple_bytes == 0 {
        return PleResidency::HostMmap;
    }
    match ple_bytes.checked_add(reserve_bytes) {
        Some(required) if required <= allocatable_vram_bytes => PleResidency::Device,
        _ => PleResidency::HostMmap,
    }
}

/// Map a host table's raw encoding to the matching GPU gather kernel format, if supported.
#[must_use]
pub fn device_gather_format(table: &PleHostTable) -> Option<PleGatherFormat> {
    let head_dim = table.head_dim();
    match table.raw_format()? {
        PleDeviceFormat::F8E4m3 => Some(PleGatherFormat::F8E4m3),
        PleDeviceFormat::Bf16 => Some(PleGatherFormat::Bf16),
        PleDeviceFormat::F16 => Some(PleGatherFormat::F16),
        PleDeviceFormat::F32 => Some(PleGatherFormat::F32),
        PleDeviceFormat::Q8_0 if head_dim.is_multiple_of(GGML_BLOCK_ELEMS) => {
            Some(PleGatherFormat::Q8_0)
        }
        PleDeviceFormat::Iq4Nl if head_dim.is_multiple_of(GGML_BLOCK_ELEMS) => {
            Some(PleGatherFormat::Iq4Nl)
        }
        PleDeviceFormat::Q8_0 | PleDeviceFormat::Iq4Nl => None,
    }
}

/// One captured device-gather graph covering up to `max_rows` token rows (`max_rows * n_heads`
/// embedding rows).
struct GatherBucket {
    max_rows: usize,
    graph: Graph,
}

/// Where the gather kernel's rows come from.
enum RowSource {
    /// The whole table is in VRAM and the kernel indexes it directly.
    Resident,
    /// The table is on the host; each gather first uploads its rows.
    Window(RowWindow),
}

/// Device memory holding just the host-table rows one gather reads, in their stored encoding.
struct RowWindow {
    table: PleHostTable,
    device: Allocation<u8>,
    upload: PinnedUpload<u8>,
    scratch: Vec<u8>,
}

impl RowWindow {
    /// Upload the table rows `indices` names and point each index at its row in the window.
    fn load(&mut self, device: &CudaDevice, indices: &mut [u32]) -> Result<()> {
        self.scratch.clear();
        let active = |index: &u32| *index != PLE_INACTIVE_ROW;
        let rows = indices
            .iter()
            .copied()
            .filter(active)
            .map(|index| index as usize);
        self.table.append_raw_rows(rows, &mut self.scratch)?;
        let active = indices.iter_mut().filter(|index| active(index));
        for (slot, index) in (0u32..).zip(active) {
            *index = slot;
        }
        self.upload.copy_at(device, &self.device, 0, &self.scratch)
    }
}

/// Captured device gathers over a VRAM-resident PLE table or a window of host rows.
struct DevicePle {
    /// The resident table or the window; the captured graphs read it.
    _rows: Allocation<u8>,
    source: RowSource,
    indices_dev: Allocation<u32>,
    indices_upload: PinnedUpload<u32>,
    indices_scratch: Vec<u32>,
    buckets: Vec<GatherBucket>,
}

/// Host-decoded rows, for an encoding without a device gather kernel or when the window does not fit.
struct HostPle {
    table: PleHostTable,
    upload: PinnedUpload<f32>,
    scratch: Vec<f32>,
}

enum PleStorage {
    Device(Box<DevicePle>),
    Host(HostPle),
}

/// Engram/PLE lookup and staging engine. The device gathers and decodes rows from a resident table
/// or from a window of host-mmap rows; the host decodes when no device gather is available.
pub struct PleUploader {
    ple: PleNgram,
    storage: PleStorage,
    /// Reads a host table into the page cache while the server starts taking requests.
    _warmer: Option<TableWarmer>,
}

impl PleUploader {
    /// Construct a PLE uploader, automatically placing the raw table in VRAM when the caller's
    /// remaining VRAM budget covers it plus serving headroom and leaving it on host `mmap`
    /// otherwise. Failing to set up either device gather is logged and falls back to the next
    /// path.
    /// # Errors
    /// Rejects invalid staging extents or a failed pinned-memory allocation for host decoding.
    pub fn new(
        device: &CudaDevice,
        profile: &DeviceProfile,
        ple: PleNgram,
        table: PleHostTable,
        staging: &Allocation<f32>,
        budget: PleBudget,
    ) -> Result<Self> {
        let ple_bytes = u64::try_from(table.raw_byte_len()).unwrap_or(u64::MAX);
        let allocatable_vram = device
            .allocatable_memory_bytes(ColdPath::loading())
            .unwrap_or(0);
        let effective_vram = effective_vram_budget(
            budget.memory_budget,
            budget.backbone_used_bytes,
            budget.shared_scratch_bytes,
            allocatable_vram,
        );
        let reserve_bytes = ple_vram_reserve_bytes(profile, budget.memory_budget)
            .saturating_add(budget.extra_state_reserve_bytes);
        let rows = staging_rows(staging, ple.width())?;
        let format = device_gather_format(&table);
        let decision =
            choose_ple_residency(effective_vram, ple_bytes, reserve_bytes, format.is_some());
        if decision == PleResidency::Device
            && let Some(gather_format) = format
        {
            match DevicePle::resident(device, &ple, &table, gather_format, (staging, rows)) {
                Ok(dev) => {
                    tracing::info!(
                        target: "infer::load",
                        ple_residency = PleResidency::Device.label(),
                        ple_bytes,
                        effective_vram_bytes = effective_vram,
                        allocatable_vram_bytes = allocatable_vram,
                        reserve_bytes,
                        "PLE table loaded into GPU VRAM"
                    );
                    return Ok(Self {
                        ple,
                        storage: PleStorage::Device(Box::new(dev)),
                        _warmer: None,
                    });
                }
                Err(error) => {
                    tracing::warn!(
                        target: "infer::load",
                        %error,
                        ple_bytes,
                        effective_vram_bytes = effective_vram,
                        allocatable_vram_bytes = allocatable_vram,
                        "GPU PLE upload failed; falling back to host mmap"
                    );
                }
            }
        }
        let window = format.and_then(|format| {
            DevicePle::window(device, &ple, &table, format, (staging, rows))
                .inspect_err(|error| {
                    tracing::warn!(
                        target: "infer::load",
                        %error,
                        "PLE row window unavailable; decoding rows on the host"
                    );
                })
                .ok()
        });
        let device_decode = window.is_some();
        let mapped = table.clone();
        let storage = match window {
            Some(window) => PleStorage::Device(Box::new(window)),
            None => PleStorage::Host(HostPle::new(device, &ple, table, rows)?),
        };
        let warmer = TableWarmer::start(&mapped)
            .inspect_err(|error| {
                tracing::warn!(target: "infer::load", %error, "PLE table is not warmed");
            })
            .ok()
            .flatten();
        tracing::info!(
            target: "infer::load",
            ple_residency = PleResidency::HostMmap.label(),
            ple_bytes,
            effective_vram_bytes = effective_vram,
            allocatable_vram_bytes = allocatable_vram,
            reserve_bytes,
            device_decode,
            warming = warmer.is_some(),
            "PLE table kept on host mmap"
        );
        Ok(Self {
            ple,
            storage,
            _warmer: warmer,
        })
    }

    /// Active residency mode chosen at load time.
    #[cfg(test)]
    #[must_use]
    pub fn residency(&self) -> PleResidency {
        match &self.storage {
            PleStorage::Device(dev) if matches!(dev.source, RowSource::Resident) => {
                PleResidency::Device
            }
            PleStorage::Device(_) | PleStorage::Host(_) => PleResidency::HostMmap,
        }
    }

    /// Stage Engram/PLE embedding rows for one contiguous prompt/decode token chunk.
    /// # Errors
    /// Rejects overflowing extents, out-of-range lookups, or failed transfers/launches.
    pub fn upload_chunk(
        &mut self,
        device: &CudaDevice,
        staging: &Allocation<f32>,
        history: &[u32],
        prior: &[u32],
        chunk: &[u32],
    ) -> Result<()> {
        if chunk.is_empty() {
            return Ok(());
        }
        match &mut self.storage {
            PleStorage::Device(dev) => dev.gather_chunk(device, &self.ple, history, prior, chunk),
            PleStorage::Host(host) => {
                host.upload_chunk(device, &self.ple, staging, history, prior, chunk)
            }
        }
    }

    /// Stage Engram/PLE embedding rows for active pooled decode slots.
    /// # Errors
    /// Rejects out-of-bounds slot indices, out-of-range lookups, or failed transfers/launches.
    pub fn upload_slots(
        &mut self,
        device: &CudaDevice,
        staging: &Allocation<f32>,
        pool_width: usize,
        entries: &[(usize, &[u32], u32)],
    ) -> Result<()> {
        if pool_width == 0 {
            return Ok(());
        }
        match &mut self.storage {
            PleStorage::Device(dev) => dev.gather_slots(device, &self.ple, pool_width, entries),
            PleStorage::Host(host) => {
                host.upload_slots(device, &self.ple, staging, pool_width, entries)
            }
        }
    }

    /// Stage Engram/PLE embedding rows for every active speculative verification lane
    /// `(slot, offset)` at flat row `slot * verify_width + offset`.
    /// # Errors
    /// Rejects oversized chains, out-of-range lookups, or failed transfers/launches.
    pub fn upload_verify_lanes(
        &mut self,
        device: &CudaDevice,
        staging: &Allocation<f32>,
        verify_width: usize,
        entries: &[(usize, &[u32], &[u32])],
    ) -> Result<()> {
        let busy_slots = entries
            .iter()
            .map(|&(slot, ..)| slot + 1)
            .max()
            .unwrap_or(0);
        if busy_slots == 0 {
            return Ok(());
        }
        match &mut self.storage {
            PleStorage::Device(dev) => {
                dev.gather_verify_lanes(device, &self.ple, busy_slots, verify_width, entries)
            }
            PleStorage::Host(host) => host.upload_verify_lanes(
                device,
                &self.ple,
                staging,
                busy_slots,
                verify_width,
                entries,
            ),
        }
    }
}

/// Rows the shared staging buffer holds for embeddings `width` columns wide.
fn staging_rows(staging: &Allocation<f32>, width: usize) -> Result<usize> {
    match staging.len().checked_div(width) {
        Some(rows) if rows > 0 && staging.len().is_multiple_of(width) => Ok(rows),
        _ => Err(Error::invalid(
            "PLE staging does not hold whole embedding rows",
        )),
    }
}

impl DevicePle {
    /// Gather from a window that each step fills with the host rows it reads.
    fn window(
        device: &CudaDevice,
        ple: &PleNgram,
        table: &PleHostTable,
        format: PleGatherFormat,
        (staging, rows): (&Allocation<f32>, usize),
    ) -> Result<Self> {
        let head_rows = rows
            .checked_mul(ple.n_heads())
            .ok_or_else(|| Error::invalid("PLE window row count overflow"))?;
        let bytes = table
            .raw_byte_len()
            .checked_div(table.rows())
            .and_then(|row_bytes| row_bytes.checked_mul(head_rows))
            .ok_or_else(|| Error::invalid("PLE window size overflow"))?;
        let window: Allocation<u8> = device.runtime().zeros(bytes)?;
        let source = RowSource::Window(RowWindow {
            table: table.clone(),
            device: window.clone(),
            // A long prompt gathers several chunks per step; the next one fills while the
            // device still reads the last.
            upload: PinnedUpload::double(device, bytes)?,
            scratch: Vec::with_capacity(bytes),
        });
        Self::captured(
            device,
            ple,
            (window, source, head_rows),
            (table, format),
            (staging, rows),
        )
    }

    /// Upload the whole table into VRAM and gather from it.
    fn resident(
        device: &CudaDevice,
        ple: &PleNgram,
        table: &PleHostTable,
        format: PleGatherFormat,
        staging: (&Allocation<f32>, usize),
    ) -> Result<Self> {
        let raw_bytes = table.raw_byte_len();
        let mut progress = LoadProgress::start(
            "ple",
            "uploading PLE embedding table into GPU VRAM",
            1,
            u64::try_from(raw_bytes).unwrap_or(u64::MAX),
        );
        let built = Self::build_inner(
            device,
            ple,
            table,
            format,
            staging,
            raw_bytes,
            &mut progress,
        )?;
        progress.mark_item_done();
        progress.finish();
        Ok(built)
    }

    fn build_inner(
        device: &CudaDevice,
        ple: &PleNgram,
        table: &PleHostTable,
        format: PleGatherFormat,
        (staging, rows): (&Allocation<f32>, usize),
        raw_bytes: usize,
        progress: &mut LoadProgress,
    ) -> Result<Self> {
        let dev_table: Allocation<u8> = device.runtime().zeros(raw_bytes)?;
        let chunk_cap = raw_bytes.clamp(1, PLE_UPLOAD_CHUNK_BYTES);
        let mut chunk_upload: PinnedUpload<u8> = PinnedUpload::double(device, chunk_cap)?;
        let mut offset = 0usize;
        let upload = table.for_each_raw_chunk(chunk_cap, |chunk| {
            chunk_upload.copy_at(device, &dev_table, offset, chunk)?;
            offset += chunk.len();
            progress.advance_bytes(u64::try_from(chunk.len()).unwrap_or(u64::MAX));
            Ok(())
        });
        // Drain chunk uploads before dropping the temporary double-buffered pinned ring, even on error.
        drain_on_err(device, upload)?;
        device.drain(ColdPath::loading())?;
        if offset != raw_bytes {
            return Err(Error::invariant("PLE chunked upload byte count mismatch"));
        }

        let source = (dev_table, RowSource::Resident, table.rows());
        Self::captured(device, ple, source, (table, format), (staging, rows))
    }

    fn captured(
        device: &CudaDevice,
        ple: &PleNgram,
        (source_rows, source, total_rows): (Allocation<u8>, RowSource, usize),
        (table, format): (&PleHostTable, PleGatherFormat),
        (staging, rows): (&Allocation<f32>, usize),
    ) -> Result<Self> {
        let n_heads = ple.n_heads();
        let max_indices = rows
            .checked_mul(n_heads)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| Error::invalid("PLE index buffer size overflow"))?;
        let indices_dev: Allocation<u32> = device.runtime().zeros(max_indices)?;
        let indices_upload: PinnedUpload<u32> = PinnedUpload::double(device, max_indices)?;
        let buckets = capture_gather_buckets(
            device,
            (staging, rows),
            &indices_dev,
            (&source_rows, total_rows),
            format,
            n_heads,
            table,
        )?;
        Ok(Self {
            _rows: source_rows,
            source,
            indices_dev,
            indices_upload,
            indices_scratch: Vec::with_capacity(max_indices),
            buckets,
        })
    }

    fn dispatch(&mut self, device: &CudaDevice, rows: usize) -> Result<()> {
        let bucket = self
            .buckets
            .iter()
            .find(|bucket| rows <= bucket.max_rows)
            .ok_or_else(|| Error::invalid("PLE row count exceeds staging capacity"))?;
        if let RowSource::Window(window) = &mut self.source {
            window.load(device, &mut self.indices_scratch[1..])?;
        }
        self.indices_upload
            .copy(device, &self.indices_dev, &self.indices_scratch)?;
        device.runtime().submit(&bucket.graph)
    }

    fn gather_chunk(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        history: &[u32],
        prior: &[u32],
        chunk: &[u32],
    ) -> Result<()> {
        let n_heads = ple.n_heads();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let active = chunk
            .len()
            .checked_mul(n_heads)
            .ok_or_else(|| Error::invalid("PLE chunk index count overflow"))?;
        self.reset_indices(active)?;
        let mut prev_buf = [0u32; MAX_PLE_NGRAM];
        for (i, &tok) in chunk.iter().enumerate() {
            let prev_len = gather_prev(history, prior, chunk, i, n_prev, &mut prev_buf);
            let start = 1 + i * n_heads;
            ple.row_indices(
                tok,
                &prev_buf[..prev_len],
                &mut self.indices_scratch[start..start + n_heads],
            );
        }
        self.dispatch(device, chunk.len())
    }

    fn gather_slots(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        pool_width: usize,
        entries: &[(usize, &[u32], u32)],
    ) -> Result<()> {
        let n_heads = ple.n_heads();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let active = pool_width
            .checked_mul(n_heads)
            .ok_or_else(|| Error::invalid("PLE slot index count overflow"))?;
        self.reset_indices(active)?;
        for &(slot, history, token) in entries {
            if slot >= pool_width {
                return Err(Error::invalid("PLE slot index out of bounds"));
            }
            let prev_start = history.len().saturating_sub(n_prev);
            let start = 1 + slot * n_heads;
            ple.row_indices(
                token,
                &history[prev_start..],
                &mut self.indices_scratch[start..start + n_heads],
            );
        }
        self.dispatch(device, pool_width)
    }

    fn gather_verify_lanes(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        busy_slots: usize,
        verify_width: usize,
        entries: &[(usize, &[u32], &[u32])],
    ) -> Result<()> {
        let n_heads = ple.n_heads();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let total_lanes = busy_slots
            .checked_mul(verify_width)
            .ok_or_else(|| Error::invalid("PLE verify lane count overflow"))?;
        let active = total_lanes
            .checked_mul(n_heads)
            .ok_or_else(|| Error::invalid("PLE verify index count overflow"))?;
        self.reset_indices(active)?;
        let mut prev_buf = [0u32; MAX_PLE_NGRAM];
        for &(slot, history, chain) in entries {
            if chain.len() > verify_width {
                return Err(Error::invalid("PLE verify chain exceeds verify width"));
            }
            for (offset, &token) in chain.iter().enumerate() {
                let lane = slot * verify_width + offset;
                let prev_len = gather_prev(history, &[], chain, offset, n_prev, &mut prev_buf);
                let start = 1 + lane * n_heads;
                ple.row_indices(
                    token,
                    &prev_buf[..prev_len],
                    &mut self.indices_scratch[start..start + n_heads],
                );
            }
        }
        self.dispatch(device, total_lanes)
    }

    fn reset_indices(&mut self, active: usize) -> Result<()> {
        let active_u32 =
            u32::try_from(active).map_err(|_| Error::invalid("PLE active count exceeds u32"))?;
        self.indices_scratch.clear();
        self.indices_scratch.resize(active + 1, PLE_INACTIVE_ROW);
        self.indices_scratch[0] = active_u32;
        Ok(())
    }
}

fn capture_gather_buckets(
    device: &CudaDevice,
    (staging, rows): (&Allocation<f32>, usize),
    indices_dev: &Allocation<u32>,
    (source_rows, total_rows): (&Allocation<u8>, usize),
    format: PleGatherFormat,
    n_heads: usize,
    table: &PleHostTable,
) -> Result<Vec<GatherBucket>> {
    let kernels = device.kernels();
    // Decode, verification and prompt chunks each pick the narrowest bucket that covers them:
    // the fixed decode/verify rungs, then doubling prompt rungs up to the staging capacity.
    let mut bucket_rows = vec![
        1,
        MAX_VERIFICATION_WIDTH,
        PREFILL_LANES,
        MAX_POOL_SLOTS,
        PLE_VERIFY_STAGING_ROWS,
    ];
    bucket_rows
        .extend(successors(Some(PREFILL_LANES), |n| n.checked_mul(2)).take_while(|&n| n < rows));
    bucket_rows.push(rows);
    bucket_rows.retain(|&n| n <= rows);
    bucket_rows.sort_unstable();
    bucket_rows.dedup();
    let mut buckets = Vec::with_capacity(bucket_rows.len());
    for max_rows in bucket_rows {
        let max_count = max_rows
            .checked_mul(n_heads)
            .ok_or_else(|| Error::invalid("PLE gather bucket count overflow"))?;
        let plan = PleGatherPlan {
            format,
            max_count,
            head_dim: table.head_dim(),
            total_rows,
            scale: table.scale(),
        };
        let graph = device.runtime().capture(|recording| {
            kernels.ple.ple_gather(
                recording,
                staging.buffer(),
                indices_dev.buffer(),
                source_rows.buffer(),
                plan,
            )
        })?;
        buckets.push(GatherBucket { max_rows, graph });
    }
    Ok(buckets)
}

impl HostPle {
    fn new(device: &CudaDevice, ple: &PleNgram, table: PleHostTable, rows: usize) -> Result<Self> {
        let elements = rows
            .checked_mul(ple.width())
            .ok_or_else(|| Error::invalid("PLE pinned upload overflow"))?;
        Ok(Self {
            table,
            upload: PinnedUpload::single(device, elements)?,
            scratch: Vec::new(),
        })
    }

    fn upload_chunk(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        staging: &Allocation<f32>,
        history: &[u32],
        prior: &[u32],
        chunk: &[u32],
    ) -> Result<()> {
        let width = ple.width();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let total = chunk
            .len()
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("PLE chunk size overflow"))?;
        self.scratch.resize(total, 0.0);
        let mut prev_buf = [0u32; MAX_PLE_NGRAM];
        for (i, &tok) in chunk.iter().enumerate() {
            let prev_len = gather_prev(history, prior, chunk, i, n_prev, &mut prev_buf);
            self.table.lookup_token(
                ple,
                tok,
                &prev_buf[..prev_len],
                &mut self.scratch[i * width..(i + 1) * width],
            )?;
        }
        self.upload.copy(device, staging, &self.scratch[..total])
    }

    fn upload_slots(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        staging: &Allocation<f32>,
        pool_width: usize,
        entries: &[(usize, &[u32], u32)],
    ) -> Result<()> {
        let width = ple.width();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let total = pool_width
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("PLE slot staging overflow"))?;
        self.scratch.clear();
        self.scratch.resize(total, 0.0);
        for &(slot, history, token) in entries {
            if slot >= pool_width {
                return Err(Error::invalid("PLE slot index out of bounds"));
            }
            let start = history.len().saturating_sub(n_prev);
            self.table.lookup_token(
                ple,
                token,
                &history[start..],
                &mut self.scratch[slot * width..(slot + 1) * width],
            )?;
        }
        self.upload.copy(device, staging, &self.scratch[..total])
    }

    fn upload_verify_lanes(
        &mut self,
        device: &CudaDevice,
        ple: &PleNgram,
        staging: &Allocation<f32>,
        busy_slots: usize,
        verify_width: usize,
        entries: &[(usize, &[u32], &[u32])],
    ) -> Result<()> {
        let width = ple.width();
        let n_prev = ple.ngram_size.saturating_sub(1);
        let total_lanes = busy_slots
            .checked_mul(verify_width)
            .ok_or_else(|| Error::invalid("PLE verify lane count overflow"))?;
        let total = total_lanes
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("PLE verify staging overflow"))?;
        self.scratch.clear();
        self.scratch.resize(total, 0.0);
        let mut prev_buf = [0u32; MAX_PLE_NGRAM];
        for &(slot, history, chain) in entries {
            if chain.len() > verify_width {
                return Err(Error::invalid("PLE verify chain exceeds verify width"));
            }
            for (offset, &token) in chain.iter().enumerate() {
                let lane = slot * verify_width + offset;
                let prev_len = gather_prev(history, &[], chain, offset, n_prev, &mut prev_buf);
                self.table.lookup_token(
                    ple,
                    token,
                    &prev_buf[..prev_len],
                    &mut self.scratch[lane * width..(lane + 1) * width],
                )?;
            }
        }
        self.upload.copy(device, staging, &self.scratch[..total])
    }
}

/// Collect up to `n_prev` oldest-first predecessor tokens for position `index` inside `chunk`,
/// reading backwards through `chunk[..index]`, `prior`, and `history`.
pub(super) fn gather_prev(
    history: &[u32],
    prior: &[u32],
    chunk: &[u32],
    index: usize,
    n_prev: usize,
    out: &mut [u32],
) -> usize {
    let total_prev = history.len() + prior.len() + index;
    let take = n_prev.min(total_prev).min(out.len());
    let start = total_prev - take;
    for (slot, abs_idx) in (start..total_prev).enumerate() {
        out[slot] = if abs_idx < history.len() {
            history[abs_idx]
        } else if abs_idx < history.len() + prior.len() {
            prior[abs_idx - history.len()]
        } else {
            chunk[abs_idx - history.len() - prior.len()]
        };
    }
    take
}
