//! Host packing contract for unified ragged batches (prefill, decode, and verify segments).
//!
//! Packs heterogeneous segments into contiguous ragged row arrays and `FlashInfer` paged KV
//! descriptors, reusing caller-owned buffers across steps with zero steady-state allocations.
use infer_core::{Error, Result};
use std::iter::repeat_n;

/// Supported ragged token-count buckets for CUDA Graph capture and replay.
pub const RAGGED_BUCKETS: &[usize] = &[16, 32, 64, 128, 256, 512, 1024];
/// Words in [`PackedRaggedBuffers::header`]: `[total_ctas, num_segments, max_kv_len, total_tokens]`.
pub const RAGGED_HEADER_WORDS: usize = 4;
/// Words per row in [`PackedRaggedBuffers::row_meta`]: `[token_id, slot_id, state_position, role]`.
pub const RAGGED_META_STRIDE: usize = 4;
/// Words per segment in [`PackedRaggedBuffers::batch_info`]: `[q_start, q_len, kv_len, slot_id]`.
pub const RAGGED_BATCH_INFO_STRIDE: usize = 4;
/// Index offset of the slot ID field inside each [`RAGGED_META_STRIDE`] row metadata entry.
pub const RAGGED_META_SLOT_OFFSET: usize = 1;
/// Index offset of the state position field inside each [`RAGGED_META_STRIDE`] row metadata entry.
pub const RAGGED_META_POSITION_OFFSET: usize = 2;
/// Index offset of the role field inside each [`RAGGED_META_STRIDE`] row metadata entry.
pub const RAGGED_META_ROLE_OFFSET: usize = 3;
/// Header word index for the total scheduled `FlashInfer` CTA count.
pub const RAGGED_HEADER_TOTAL_CTAS: usize = 0;
/// Header word index for the active segment count.
pub const RAGGED_HEADER_NUM_SEGMENTS: usize = 1;
/// Header word index for the maximum KV sequence length across active segments.
pub const RAGGED_HEADER_MAX_KV_LEN: usize = 2;
/// Header word index for the total active query token count.
pub const RAGGED_HEADER_TOTAL_TOKENS: usize = 3;
/// Sentinel stored in unused readout index slots.
pub const INACTIVE_READOUT_ROW: i32 = -1;
/// Sentinel stored in inactive row metadata slot fields.
pub const INACTIVE_SLOT_ID: i32 = -1;
/// Sentinel stored in inactive row metadata position fields.
pub const INACTIVE_STATE_POSITION: i32 = -1;
/// Sentinel stored in inactive row metadata token fields.
pub const INACTIVE_TOKEN_ID: i32 = 0;
/// Sentinel stored in inactive row metadata role fields.
pub const INACTIVE_ROLE_CODE: i32 = -1;

/// Execution role of one segment inside a ragged batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SegmentRole {
    /// Prompt prefill chunk.
    Prefill,
    /// Single-token steady-state decode.
    Decode,
    /// Speculative draft verification tokens.
    Verify,
}

impl SegmentRole {
    /// Stable integer code stored in row metadata.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::Prefill => 0,
            Self::Decode => 1,
            Self::Verify => 2,
        }
    }
}

/// Caller description of one active segment to pack into a ragged batch.
#[derive(Clone, Copy, Debug)]
pub struct SegmentInput<'a> {
    /// Slot identifier owning this segment's KV page table row.
    pub slot_id: u32,
    /// Workload role of this segment.
    pub role: SegmentRole,
    /// Token IDs to process in sequence order.
    pub tokens: &'a [u32],
    /// Logical KV cache position for each token in `tokens`.
    pub rotary_positions: &'a [u32],
    /// Number of trailing rows of this segment to emit into `readout_rows`.
    pub readout_count: usize,
    /// Total KV cache length visible to this segment (including its own tokens).
    pub kv_len: usize,
    /// Physical page IDs backing logical pages `[0, kv_len.div_ceil(page_tokens))`.
    pub pages: &'a [u32],
}

/// Validated placement of one packed segment inside the ragged row buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedSegment {
    /// Slot identifier owning this segment's KV page table row.
    pub slot_id: u32,
    /// Workload role of this segment.
    pub role: SegmentRole,
    /// First packed query row index for this segment.
    pub q_start: usize,
    /// Number of query tokens in this segment.
    pub q_len: usize,
    /// Total KV cache length visible to this segment.
    pub kv_len: usize,
    /// First index in [`PackedRaggedBuffers::readout_rows`] emitted for this segment.
    pub readout_start: usize,
    /// Number of readout rows emitted for this segment.
    pub readout_count: usize,
}

/// Capacity and attention tiling constraints for packing a ragged batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaggedGeometry {
    /// Maximum packed query rows allowed (typically the selected bucket size).
    pub max_rows: usize,
    /// Maximum readout rows written to [`PackedRaggedBuffers::readout_rows`].
    pub max_readouts: usize,
    /// Tokens per physical KV cache page.
    pub page_tokens: usize,
    /// Exclusive upper bound on valid token IDs.
    pub vocabulary: u32,
    /// Query heads per KV head (`num_qo_heads / num_kv_heads`).
    pub group_size: usize,
    /// `FlashInfer` query tile size in packed `q * group_size` rows.
    pub cta_tile_q: usize,
}

/// Reusable host-side ragged batch buffers packed by [`pack_into`].
#[derive(Clone, Debug, Default)]
pub struct PackedRaggedBuffers {
    /// Packed segment descriptors in input order.
    pub segments: Vec<PackedSegment>,
    /// Flat per-row metadata (`max_rows * RAGGED_META_STRIDE`).
    pub row_meta: Vec<i32>,
    /// Flat per-segment metadata (`num_segments * RAGGED_BATCH_INFO_STRIDE`).
    pub batch_info: Vec<i32>,
    /// Indices of rows to read out (`max_readouts`), unused entries filled with [`INACTIVE_READOUT_ROW`].
    pub readout_rows: Vec<i32>,
    /// CSR query row offsets (`num_segments + 1`).
    pub q_indptr: Vec<i32>,
    /// CSR KV page offsets (`num_segments + 1`).
    pub kv_indptr: Vec<i32>,
    /// Flattened physical page indices for all active segments.
    pub kv_indices: Vec<i32>,
    /// Valid token counts in each segment's final KV page (`num_segments`).
    pub kv_last_page_len: Vec<i32>,
    /// Total KV length per segment (`num_segments`).
    pub kv_len_arr: Vec<i32>,
    /// Segment index executed by each scheduled `FlashInfer` CTA.
    pub request_indices: Vec<i32>,
    /// Query tile index executed by each scheduled `FlashInfer` CTA.
    pub qo_tile_indices: Vec<i32>,
    /// KV split tile index executed by each scheduled `FlashInfer` CTA (always `0` without split-KV).
    pub kv_tile_indices: Vec<i32>,
    /// Launch header: `[total_ctas, num_segments, max_kv_len, total_tokens]`.
    pub header: [i32; RAGGED_HEADER_WORDS],
}

impl PackedRaggedBuffers {
    /// Clear all slices while preserving allocated capacities.
    pub fn clear(&mut self) {
        self.segments.clear();
        self.row_meta.clear();
        self.batch_info.clear();
        self.readout_rows.clear();
        self.q_indptr.clear();
        self.kv_indptr.clear();
        self.kv_indices.clear();
        self.kv_last_page_len.clear();
        self.kv_len_arr.clear();
        self.request_indices.clear();
        self.qo_tile_indices.clear();
        self.kv_tile_indices.clear();
        self.header = [0; RAGGED_HEADER_WORDS];
    }
}

/// Select the smallest bucket in [`RAGGED_BUCKETS`] that fits `total_tokens`.
#[must_use]
pub fn select_bucket(total_tokens: usize) -> Option<usize> {
    if total_tokens == 0 {
        return None;
    }
    RAGGED_BUCKETS
        .iter()
        .copied()
        .find(|&bucket| bucket >= total_tokens)
}

fn to_i32(value: usize, label: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid(format!("ragged {label} overflows i32")))
}

fn u32_to_i32(value: u32, label: &str) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid(format!("ragged {label} overflows i32")))
}

fn validate_geometry(geometry: RaggedGeometry) -> Result<()> {
    if geometry.max_rows == 0
        || geometry.page_tokens == 0
        || geometry.vocabulary == 0
        || geometry.group_size == 0
        || geometry.cta_tile_q == 0
    {
        return Err(Error::invalid(
            "ragged geometry dimensions must be non-zero",
        ));
    }
    let _ = to_i32(geometry.max_rows, "max_rows")?;
    let _ = to_i32(geometry.max_readouts, "max_readouts")?;
    Ok(())
}

fn validate_inputs(
    inputs: &[SegmentInput<'_>],
    geometry: RaggedGeometry,
) -> Result<(usize, usize)> {
    if inputs.is_empty() {
        return Err(Error::invalid(
            "ragged batch must contain at least one segment",
        ));
    }
    let mut total_tokens = 0usize;
    let mut total_readouts = 0usize;
    for (idx, seg) in inputs.iter().enumerate() {
        if inputs[..idx].iter().any(|prev| prev.slot_id == seg.slot_id) {
            return Err(Error::invalid("ragged batch contains duplicate slot_id"));
        }
        let q_len = seg.tokens.len();
        if q_len == 0 {
            return Err(Error::invalid("ragged segment tokens must not be empty"));
        }
        if seg.rotary_positions.len() != q_len {
            return Err(Error::invalid(
                "ragged segment rotary_positions length must match tokens",
            ));
        }
        if seg.readout_count > q_len {
            return Err(Error::invalid(
                "ragged segment readout_count exceeds token count",
            ));
        }
        if seg.kv_len < q_len {
            return Err(Error::invalid(
                "ragged segment kv_len is smaller than q_len",
            ));
        }
        let required_pages = seg.kv_len.div_ceil(geometry.page_tokens);
        if seg.pages.len() < required_pages {
            return Err(Error::invalid(
                "ragged segment pages buffer is shorter than required",
            ));
        }
        if seg.tokens.iter().any(|&tok| tok >= geometry.vocabulary) {
            return Err(Error::invalid("ragged segment token id exceeds vocabulary"));
        }
        let _ = u32_to_i32(seg.slot_id, "slot_id")?;
        let _ = to_i32(seg.kv_len, "kv_len")?;
        for &tok in seg.tokens {
            let _ = u32_to_i32(tok, "token_id")?;
        }
        for &pos in seg.rotary_positions {
            let _ = u32_to_i32(pos, "state_position")?;
        }
        for &page in &seg.pages[..required_pages] {
            let _ = u32_to_i32(page, "page_id")?;
        }
        total_tokens = total_tokens
            .checked_add(q_len)
            .ok_or_else(|| Error::invalid("ragged total token count overflow"))?;
        total_readouts = total_readouts
            .checked_add(seg.readout_count)
            .ok_or_else(|| Error::invalid("ragged total readout count overflow"))?;
    }
    if total_tokens > geometry.max_rows {
        return Err(Error::invalid(
            "ragged total tokens exceed geometry max_rows",
        ));
    }
    if total_readouts > geometry.max_readouts {
        return Err(Error::invalid(
            "ragged total readouts exceed geometry max_readouts",
        ));
    }
    Ok((total_tokens, total_readouts))
}

fn fill_inactive_tail(
    out: &mut PackedRaggedBuffers,
    total_tokens: usize,
    geometry: RaggedGeometry,
) {
    for _ in total_tokens..geometry.max_rows {
        out.row_meta.push(INACTIVE_TOKEN_ID);
        out.row_meta.push(INACTIVE_SLOT_ID);
        out.row_meta.push(INACTIVE_STATE_POSITION);
        out.row_meta.push(INACTIVE_ROLE_CODE);
    }
    let remaining_readouts = geometry.max_readouts.saturating_sub(out.readout_rows.len());
    out.readout_rows
        .extend(repeat_n(INACTIVE_READOUT_ROW, remaining_readouts));
}

fn pack_segment(
    seg_idx: usize,
    seg: &SegmentInput<'_>,
    geometry: RaggedGeometry,
    (q_cursor, page_cursor): (&mut usize, &mut usize),
    out: &mut PackedRaggedBuffers,
) -> Result<()> {
    let q_len = seg.tokens.len();
    let slot_i32 = u32_to_i32(seg.slot_id, "slot_id")?;
    let role_code = seg.role.code();
    let q_start = *q_cursor;
    let readout_start = out.readout_rows.len();
    let first_readout = q_start + q_len - seg.readout_count;

    for (&tok, &pos) in seg.tokens.iter().zip(seg.rotary_positions.iter()) {
        out.row_meta.push(u32_to_i32(tok, "token_id")?);
        out.row_meta.push(slot_i32);
        out.row_meta.push(u32_to_i32(pos, "state_position")?);
        out.row_meta.push(role_code);
    }
    for row in first_readout..(q_start + q_len) {
        out.readout_rows.push(to_i32(row, "readout_row")?);
    }

    let required_pages = seg.kv_len.div_ceil(geometry.page_tokens);
    for &page in &seg.pages[..required_pages] {
        out.kv_indices.push(u32_to_i32(page, "page_id")?);
    }
    let last_page_len = ((seg.kv_len - 1) % geometry.page_tokens) + 1;
    out.kv_last_page_len
        .push(to_i32(last_page_len, "last_page_len")?);
    out.kv_len_arr.push(to_i32(seg.kv_len, "kv_len")?);

    out.batch_info.push(to_i32(q_start, "q_start")?);
    out.batch_info.push(to_i32(q_len, "q_len")?);
    out.batch_info.push(to_i32(seg.kv_len, "kv_len")?);
    out.batch_info.push(slot_i32);

    let qo_tiles = (q_len * geometry.group_size).div_ceil(geometry.cta_tile_q);
    let seg_i32 = to_i32(seg_idx, "segment_idx")?;
    for tile in 0..qo_tiles {
        out.request_indices.push(seg_i32);
        out.qo_tile_indices.push(to_i32(tile, "qo_tile_index")?);
        out.kv_tile_indices.push(0);
    }

    *q_cursor += q_len;
    *page_cursor += required_pages;
    out.q_indptr.push(to_i32(*q_cursor, "q_indptr")?);
    out.kv_indptr.push(to_i32(*page_cursor, "kv_indptr")?);
    out.segments.push(PackedSegment {
        slot_id: seg.slot_id,
        role: seg.role,
        q_start,
        q_len,
        kv_len: seg.kv_len,
        readout_start,
        readout_count: seg.readout_count,
    });
    Ok(())
}

/// Validate and pack `inputs` into `out`, reusing `out`'s existing heap capacities.
///
/// On error, `out` is left unchanged.
///
/// # Errors
/// Returns an invalid-input error if `geometry` is zeroed, `inputs` is empty, slot IDs collide,
/// lengths/capacities disagree, tokens exceed `vocabulary`, or any packed field overflows `i32`.
pub fn pack_into(
    inputs: &[SegmentInput<'_>],
    geometry: RaggedGeometry,
    out: &mut PackedRaggedBuffers,
) -> Result<usize> {
    validate_geometry(geometry)?;
    let (total_tokens, _total_readouts) = validate_inputs(inputs, geometry)?;
    let total_pages: usize = inputs
        .iter()
        .map(|seg| seg.kv_len.div_ceil(geometry.page_tokens))
        .sum();
    let total_ctas: usize = inputs.iter().try_fold(0usize, |acc, seg| {
        let qo_rows = seg
            .tokens
            .len()
            .checked_mul(geometry.group_size)
            .ok_or_else(|| Error::invalid("ragged qo_rows overflow"))?;
        let tiles = qo_rows.div_ceil(geometry.cta_tile_q);
        acc.checked_add(tiles)
            .ok_or_else(|| Error::invalid("ragged CTA count overflow"))
    })?;
    let total_ctas_i32 = to_i32(total_ctas, "total_ctas")?;
    let num_segments_i32 = to_i32(inputs.len(), "num_segments")?;
    let total_tokens_i32 = to_i32(total_tokens, "total_tokens")?;
    let max_kv_len = inputs.iter().map(|seg| seg.kv_len).max().unwrap_or(0);
    let max_kv_len_i32 = to_i32(max_kv_len, "max_kv_len")?;
    let _ = to_i32(total_pages, "total_pages")?;

    // Validation succeeded; mutate `out` now while retaining allocated capacities.
    out.clear();
    out.segments.reserve(inputs.len());
    out.row_meta.reserve(geometry.max_rows * RAGGED_META_STRIDE);
    out.batch_info
        .reserve(inputs.len() * RAGGED_BATCH_INFO_STRIDE);
    out.readout_rows.reserve(geometry.max_readouts);
    out.q_indptr.reserve(inputs.len() + 1);
    out.kv_indptr.reserve(inputs.len() + 1);
    out.kv_indices.reserve(total_pages);
    out.kv_last_page_len.reserve(inputs.len());
    out.kv_len_arr.reserve(inputs.len());
    out.request_indices.reserve(total_ctas);
    out.qo_tile_indices.reserve(total_ctas);
    out.kv_tile_indices.reserve(total_ctas);

    out.q_indptr.push(0);
    out.kv_indptr.push(0);
    let mut q_cursor = 0usize;
    let mut page_cursor = 0usize;

    for (seg_idx, seg) in inputs.iter().enumerate() {
        pack_segment(
            seg_idx,
            seg,
            geometry,
            (&mut q_cursor, &mut page_cursor),
            out,
        )?;
    }

    fill_inactive_tail(out, total_tokens, geometry);
    out.header = [
        total_ctas_i32,
        num_segments_i32,
        max_kv_len_i32,
        total_tokens_i32,
    ];
    Ok(total_tokens)
}
