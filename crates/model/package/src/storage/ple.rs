//! Per-layer n-gram embedding table (Engram / PLE), supporting both host-mmap lookups and
//! streaming raw chunks for automatic VRAM-resident device gather when GPU memory permits.
//!
//! A PLE embedding table can hold ~160M rows (~11.5–41 GB) while each token reads only
//! `n_heads` rows (~16 × 128 values = 8 KiB). Keeping the table memory-mapped on the host avoids
//! consuming GPU VRAM on tight-VRAM GPUs, while exposing the raw backing lets CUDA upload the
//! table directly into VRAM when the device budget covers it alongside backbone weights and KV.
use crate::storage::gguf::GgufPackage;
use crate::storage::safetensors::{TensorDtype, convert_float_bytes, map_weights};
use infer_core::{Error, Result};
use infer_format::{GgufType, dequantize};
use infer_ir::PleNgram;
#[cfg(unix)]
use memmap2::Advice;
use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::hint::black_box;
use std::mem::size_of_val;
use std::path::PathBuf;
#[cfg(unix)]
use std::ptr;
use std::sync::Arc;

/// Byte budget for reading the single-float optional PLE scale tensor.
const PLE_SCALE_BUDGET_BYTES: u64 = 16;
/// Maximum number of PLE hash heads supported in a single stack lookup buffer.
const MAX_PLE_HEADS: usize = 64;
/// Rows gathered together. Their lines have to stay in the inner caches until they are copied.
const ROW_BLOCK: usize = 256;
/// Bytes one memory access brings in.
const CACHE_LINE_BYTES: usize = 64;
/// Exponent mask for OCP FP8 E4M3FN (`bits 6..=3`).
const FP8_E4M3_EXP_MASK: u8 = 0x0f;
/// Mantissa mask for OCP FP8 E4M3FN (`bits 2..=0`).
const FP8_E4M3_MANT_MASK: u8 = 0x07;
/// Bit shift of the sign bit in an FP8 byte.
const FP8_SIGN_SHIFT: u32 = 7;
/// Bit shift of the exponent field in an FP8 E4M3FN byte.
const FP8_EXP_SHIFT: u32 = 3;
/// Maximum biased FP8 E4M3FN exponent (with mantissa 7 denoting NaN).
const FP8_E4M3_MAX_EXP: u8 = 15;
/// F32 bias (`127`) minus FP8 E4M3FN bias (`7`).
const FP8_TO_F32_EXP_BIAS: u32 = 120;
/// Bit position of the F32 sign bit.
const F32_SIGN_SHIFT: u32 = 31;
/// Bit position of the F32 exponent field.
const F32_EXP_SHIFT: u32 = 23;
/// Shift aligning a 3-bit FP8 E4M3FN mantissa into F32's 23-bit mantissa.
const FP8_MANT_TO_F32_SHIFT: u32 = 20;
/// Scale factor for FP8 E4M3FN subnormals (`2^-9 = 1 / 512`).
const FP8_E4M3_SUBNORMAL_UNIT: f32 = 1.0 / 512.0;

/// Raw element/block encoding of a PLE table when it has a matching GPU gather kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleDeviceFormat {
    /// OCP FP8 E4M3FN (`1` byte per element, scaled by `PleHostTable::scale`).
    F8E4m3,
    /// IEEE BF16 (`2` bytes per element).
    Bf16,
    /// IEEE F16 (`2` bytes per element).
    F16,
    /// IEEE F32 (`4` bytes per element).
    F32,
    /// GGML `Q8_0` (`34` bytes per 32 elements).
    Q8_0,
    /// GGML `IQ4_NL` (`18` bytes per 32 elements).
    Iq4Nl,
}

/// Descriptor for one contiguous row shard of a multi-shard Safetensors PLE table.
#[derive(Debug, Clone)]
pub struct PleShardSlice {
    pub path: PathBuf,
    pub offset: usize,
    pub byte_len: usize,
    pub rows: usize,
}

/// Where a run of table bytes lies on disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleFileRange {
    pub path: PathBuf,
    pub offset: usize,
    pub byte_len: usize,
}

/// Mapped slice of one Safetensors PLE shard; multiple shards in the same file share one `Mmap`.
struct MappedPleShard {
    mmap: Arc<Mmap>,
    offset: usize,
    byte_len: usize,
    start_row: usize,
    rows: usize,
    row_bytes: usize,
}

/// Backing storage for a PLE table.
enum TableBacking {
    /// Read-only memory-mapped slice of a GGUF shard file.
    Mapped {
        mmap: Mmap,
        offset: usize,
        byte_len: usize,
        dtype: GgufType,
        row_bytes: usize,
    },
    /// Multi-shard read-only memory-mapped Safetensors slices (e.g. 128 FP8 shards across 5 files).
    MappedShards {
        shards: Vec<MappedPleShard>,
        dtype: TensorDtype,
    },
    /// In-memory F32 rows for synthetic tests and fixtures.
    OwnedF32(Vec<f32>),
}

/// Thread-safe handle to a `per_layer_token_embd` / `ngram_embedding` PLE table.
#[derive(Clone)]
pub struct PleHostTable {
    inner: Arc<PleHostTableInner>,
}

struct PleHostTableInner {
    rows: usize,
    head_dim: usize,
    scale: f32,
    backing: TableBacking,
    /// The file ranges behind the backing, in row order; empty for an in-memory table.
    files: Vec<PleFileRange>,
}

impl fmt::Debug for PleHostTable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PleHostTable")
            .field("rows", &self.inner.rows)
            .field("head_dim", &self.inner.head_dim)
            .field("scale", &self.inner.scale)
            .finish_non_exhaustive()
    }
}

/// Decode one OCP FP8 E4M3FN byte to F32.
#[inline]
pub(super) fn fp8_e4m3_to_f32(byte: u8) -> f32 {
    let sign = u32::from(byte >> FP8_SIGN_SHIFT);
    let exp = (byte >> FP8_EXP_SHIFT) & FP8_E4M3_EXP_MASK;
    let mant = byte & FP8_E4M3_MANT_MASK;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << F32_SIGN_SHIFT);
        }
        let value = f32::from(mant) * FP8_E4M3_SUBNORMAL_UNIT;
        return if sign != 0 { -value } else { value };
    }
    if exp == FP8_E4M3_MAX_EXP && mant == FP8_E4M3_MANT_MASK {
        return f32::NAN;
    }
    let f32_exp = u32::from(exp) + FP8_TO_F32_EXP_BIAS;
    let f32_mant = u32::from(mant) << FP8_MANT_TO_F32_SHIFT;
    f32::from_bits((sign << F32_SIGN_SHIFT) | (f32_exp << F32_EXP_SHIFT) | f32_mant)
}

/// Read one byte of every cache line of `rows`, with nothing between the reads that would keep
/// the processor from overlapping them.
fn touch(rows: &[&[u8]]) {
    let mut seen = 0u8;
    for row in rows {
        for line in row.chunks(CACHE_LINE_BYTES) {
            // A row need not start at a line, so its chunks' first bytes miss the last line.
            seen ^= line[0];
        }
        seen ^= row.last().copied().unwrap_or_default();
    }
    black_box(seen);
}

fn map_ple_file(file: &File) -> Result<Mmap> {
    let mmap = map_weights(file)?;
    #[cfg(unix)]
    if mmap.advise(Advice::Random).is_err() {
        // Best-effort OS hint: random hash lookups still work without MADV_RANDOM.
    }
    Ok(mmap)
}

#[cfg(target_os = "linux")]
fn populate(mmap: &Mmap, offset: usize, len: usize) -> bool {
    mmap.advise_range(Advice::PopulateRead, offset, len).is_ok()
}

#[cfg(not(target_os = "linux"))]
const fn populate(_: &Mmap, _: usize, _: usize) -> bool {
    false
}

/// Temporarily switches `MADV_SEQUENTIAL` while streaming raw PLE tables, restoring `MADV_RANDOM`
/// on drop so host-mmap lookups still avoid unnecessary readahead.
#[cfg(unix)]
struct SequentialAdvice<'a> {
    maps: Vec<&'a Mmap>,
}

#[cfg(unix)]
impl<'a> SequentialAdvice<'a> {
    fn new(maps: Vec<&'a Mmap>) -> Self {
        for map in &maps {
            if map.advise(Advice::Sequential).is_err() {
                // Best-effort OS hint for sequential streaming.
            }
        }
        Self { maps }
    }
}

#[cfg(unix)]
impl Drop for SequentialAdvice<'_> {
    fn drop(&mut self) {
        for map in &self.maps {
            if map.advise(Advice::Random).is_err() {
                // Best-effort OS hint restoration.
            }
        }
    }
}

fn decode_safetensors_row(dtype: TensorDtype, raw: &[u8], dst: &mut [f32]) -> Result<()> {
    match dtype {
        TensorDtype::F8E4m3 => {
            if raw.len() != dst.len() {
                return Err(Error::invalid("PLE FP8 row byte length mismatch"));
            }
            for (&byte, out) in raw.iter().zip(dst.iter_mut()) {
                *out = fp8_e4m3_to_f32(byte);
            }
            Ok(())
        }
        TensorDtype::BF16 | TensorDtype::F16 | TensorDtype::F32 => {
            let bytes = convert_float_bytes(raw, dtype)?;
            if bytes.len() != size_of_val(dst) {
                return Err(Error::invalid("PLE float row length mismatch"));
            }
            for (chunk, out) in bytes
                .as_chunks::<{ size_of::<f32>() }>()
                .0
                .iter()
                .zip(dst.iter_mut())
            {
                *out = f32::from_le_bytes(*chunk);
            }
            Ok(())
        }
        other => Err(Error::unsupported(format!(
            "unsupported Safetensors PLE dtype {other:?}"
        ))),
    }
}

impl PleHostTable {
    /// Open a memory-mapped PLE table from `package` at canonical slot `slot`, validating that it
    /// covers all hash head ranges declared by `ple`.
    /// # Errors
    /// Rejects a missing or malformed table, an unsupported dtype, an out-of-range row count, or
    /// an I/O error mapping the shard file.
    pub fn from_gguf(
        package: &GgufPackage,
        slot: &str,
        scale_slot: Option<&str>,
        ple: &PleNgram,
    ) -> Result<Self> {
        let info = package
            .slots()
            .get(slot)
            .ok_or_else(|| Error::invalid(format!("missing PLE table slot {slot}")))?;
        let [rows, head_dim] = info.shape.as_slice() else {
            return Err(Error::invalid(format!(
                "PLE table {slot} must be 2-D, got {:?}",
                info.shape
            )));
        };
        if *head_dim != ple.head_dim {
            return Err(Error::invalid(format!(
                "PLE table {slot} head_dim {head_dim} != expected {}",
                ple.head_dim
            )));
        }
        let min_rows = ple.min_table_rows();
        if *rows < min_rows {
            return Err(Error::invalid(format!(
                "PLE table {slot} has {rows} rows, fewer than required {min_rows}"
            )));
        }
        let row_bytes_u64 = info.dtype.byte_len(*head_dim as u64)?;
        let row_bytes = usize::try_from(row_bytes_u64)
            .map_err(|_| Error::invalid("PLE row byte size exceeds usize"))?;
        let (path, offset_u64, byte_len_u64) = package.slot_location(slot)?;
        let offset = usize::try_from(offset_u64)
            .map_err(|_| Error::invalid("PLE table offset exceeds usize"))?;
        let byte_len = usize::try_from(byte_len_u64)
            .map_err(|_| Error::invalid("PLE table length exceeds usize"))?;
        let expected_bytes = rows
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::invalid("PLE table byte length overflow"))?;
        if byte_len != expected_bytes {
            return Err(Error::invalid(format!(
                "PLE table {slot} byte_len {byte_len} != rows * row_bytes {expected_bytes}"
            )));
        }
        let file =
            File::open(path).map_err(|e| Error::invalid(format!("{}: {e}", path.display())))?;
        let mmap = map_ple_file(&file)?;
        if offset
            .checked_add(byte_len)
            .is_none_or(|end| end > mmap.len())
        {
            return Err(Error::invalid("PLE table extends past mapped file end"));
        }
        let scale = match scale_slot.filter(|name| package.slots().contains_key(*name)) {
            Some(scale_name) => {
                let values = package.dense(scale_name, PLE_SCALE_BUDGET_BYTES)?;
                match values.as_slice() {
                    &[scale] if scale.is_finite() => scale,
                    _ => return Err(Error::invalid("invalid PLE table scale tensor")),
                }
            }
            None => 1.0,
        };
        Ok(Self {
            inner: Arc::new(PleHostTableInner {
                rows: *rows,
                head_dim: *head_dim,
                scale,
                backing: TableBacking::Mapped {
                    mmap,
                    offset,
                    byte_len,
                    dtype: info.dtype,
                    row_bytes,
                },
                files: vec![PleFileRange {
                    path: path.to_path_buf(),
                    offset,
                    byte_len,
                }],
            }),
        })
    }

    /// Open a memory-mapped multi-shard Safetensors PLE table, deduplicating file mappings across
    /// shards stored in the same file.
    /// # Errors
    /// Rejects empty or malformed shard lists, unsupported dtypes, invalid scales, insufficient
    /// row counts for `ple`, or I/O errors mapping any shard file.
    pub fn from_safetensors_shards(
        slices: &[PleShardSlice],
        head_dim: usize,
        dtype: TensorDtype,
        scale: f32,
        ple: &PleNgram,
    ) -> Result<Self> {
        if slices.is_empty() || head_dim != ple.head_dim || !scale.is_finite() {
            return Err(Error::invalid("invalid Safetensors PLE table metadata"));
        }
        if !matches!(
            dtype,
            TensorDtype::F8E4m3 | TensorDtype::BF16 | TensorDtype::F16 | TensorDtype::F32
        ) {
            return Err(Error::unsupported(format!(
                "unsupported Safetensors PLE dtype {dtype:?}"
            )));
        }
        let elem_bytes = usize::try_from(dtype.bytes())
            .map_err(|_| Error::invalid("PLE element width exceeds usize"))?;
        let row_bytes = head_dim
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::invalid("PLE row byte size overflow"))?;
        let mut open_maps: BTreeMap<PathBuf, Arc<Mmap>> = BTreeMap::new();
        let mut shards = Vec::with_capacity(slices.len());
        let mut total_rows = 0usize;
        for slice in slices {
            let expected_bytes = slice
                .rows
                .checked_mul(row_bytes)
                .ok_or_else(|| Error::invalid("PLE shard byte size overflow"))?;
            if slice.rows == 0 || slice.byte_len != expected_bytes {
                return Err(Error::invalid("PLE shard shape/byte length mismatch"));
            }
            let mmap = if let Some(existing) = open_maps.get(&slice.path) {
                Arc::clone(existing)
            } else {
                let file = File::open(&slice.path)
                    .map_err(|e| Error::invalid(format!("{}: {e}", slice.path.display())))?;
                let mapped = Arc::new(map_ple_file(&file)?);
                open_maps.insert(slice.path.clone(), Arc::clone(&mapped));
                mapped
            };
            if slice
                .offset
                .checked_add(slice.byte_len)
                .is_none_or(|end| end > mmap.len())
            {
                return Err(Error::invalid("PLE shard extends past mapped file end"));
            }
            shards.push(MappedPleShard {
                mmap,
                offset: slice.offset,
                byte_len: slice.byte_len,
                start_row: total_rows,
                rows: slice.rows,
                row_bytes,
            });
            total_rows = total_rows
                .checked_add(slice.rows)
                .ok_or_else(|| Error::invalid("PLE row count overflow"))?;
        }
        let min_rows = ple.min_table_rows();
        if total_rows < min_rows {
            return Err(Error::invalid(format!(
                "PLE table has {total_rows} rows, fewer than required {min_rows}"
            )));
        }
        Ok(Self {
            inner: Arc::new(PleHostTableInner {
                rows: total_rows,
                head_dim,
                scale,
                backing: TableBacking::MappedShards { shards, dtype },
                files: slices
                    .iter()
                    .map(|slice| PleFileRange {
                        path: slice.path.clone(),
                        offset: slice.offset,
                        byte_len: slice.byte_len,
                    })
                    .collect(),
            }),
        })
    }

    /// Construct an in-memory F32 PLE table for synthetic tests.
    /// # Errors
    /// Rejects a mismatched element count.
    pub fn from_f32(rows: usize, head_dim: usize, data: Vec<f32>) -> Result<Self> {
        let expected = rows
            .checked_mul(head_dim)
            .ok_or_else(|| Error::invalid("PLE table shape overflow"))?;
        if data.len() != expected {
            return Err(Error::invalid("PLE F32 table length mismatch"));
        }
        Ok(Self {
            inner: Arc::new(PleHostTableInner {
                rows,
                head_dim,
                scale: 1.0,
                backing: TableBacking::OwnedF32(data),
                files: Vec::new(),
            }),
        })
    }

    /// Number of rows stored in the table.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.inner.rows
    }

    /// Embedding width of each row (`ple.head_dim`).
    #[must_use]
    pub fn head_dim(&self) -> usize {
        self.inner.head_dim
    }

    /// Scalar multiplier applied to every decoded element.
    #[must_use]
    pub fn scale(&self) -> f32 {
        self.inner.scale
    }

    /// Device gather format for the raw backing, or `None` when only host decoding is supported.
    #[must_use]
    pub fn raw_format(&self) -> Option<PleDeviceFormat> {
        match &self.inner.backing {
            TableBacking::Mapped { dtype, .. } => match dtype {
                GgufType::F32 => Some(PleDeviceFormat::F32),
                GgufType::F16 => Some(PleDeviceFormat::F16),
                GgufType::Bf16 => Some(PleDeviceFormat::Bf16),
                GgufType::Q8_0 => Some(PleDeviceFormat::Q8_0),
                GgufType::Iq4Nl => Some(PleDeviceFormat::Iq4Nl),
                _ => None,
            },
            TableBacking::MappedShards { dtype, .. } => match dtype {
                TensorDtype::F8E4m3 => Some(PleDeviceFormat::F8E4m3),
                TensorDtype::BF16 => Some(PleDeviceFormat::Bf16),
                TensorDtype::F16 => Some(PleDeviceFormat::F16),
                TensorDtype::F32 => Some(PleDeviceFormat::F32),
                _ => None,
            },
            TableBacking::OwnedF32(_) => Some(PleDeviceFormat::F32),
        }
    }

    /// Total raw byte size of the table as stored on disk / in VRAM.
    #[must_use]
    pub fn raw_byte_len(&self) -> usize {
        match &self.inner.backing {
            TableBacking::Mapped { byte_len, .. } => *byte_len,
            TableBacking::MappedShards { shards, .. } => {
                shards.iter().map(|shard| shard.byte_len).sum()
            }
            TableBacking::OwnedF32(data) => data.len() * size_of::<f32>(),
        }
    }

    /// The file ranges the table is mapped from, in row order; empty for an in-memory table.
    #[must_use]
    pub fn file_ranges(&self) -> &[PleFileRange] {
        &self.inner.files
    }

    /// Map the pages of `len` bytes at `start` of file range `range`, reading any the host does not
    /// hold, and return whether it did.
    ///
    /// Lookups touch random pages, and the first touch of a page faults even when the page cache
    /// holds it. Those faults cost far more than the row copies themselves. A host that cannot map
    /// ahead leaves lookups correct but slow.
    #[must_use]
    pub fn map_ahead(&self, range: usize, start: usize, len: usize) -> bool {
        let (mmap, offset, byte_len) = match &self.inner.backing {
            TableBacking::Mapped {
                mmap,
                offset,
                byte_len,
                ..
            } if range == 0 => (mmap, *offset, *byte_len),
            TableBacking::MappedShards { shards, .. } => match shards.get(range) {
                Some(shard) => (&*shard.mmap, shard.offset, shard.byte_len),
                None => return false,
            },
            TableBacking::Mapped { .. } | TableBacking::OwnedF32(_) => return false,
        };
        if start.checked_add(len).is_none_or(|end| end > byte_len) {
            return false;
        }
        populate(mmap, offset + start, len)
    }

    /// Stream the raw table bytes in bounded chunks of at most `chunk_bytes` without copying the
    /// whole table into host RAM.
    /// # Errors
    /// Rejects a zero chunk size or propagates any error returned by `visit`.
    pub fn for_each_raw_chunk(
        &self,
        chunk_bytes: usize,
        mut visit: impl FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        if chunk_bytes == 0 {
            return Err(Error::invalid("PLE chunk size must be positive"));
        }
        match &self.inner.backing {
            TableBacking::Mapped {
                mmap,
                offset,
                byte_len,
                ..
            } => {
                #[cfg(unix)]
                let _advice = SequentialAdvice::new(vec![mmap]);
                let bytes = &mmap[*offset..*offset + *byte_len];
                for chunk in bytes.chunks(chunk_bytes) {
                    visit(chunk)?;
                }
            }
            TableBacking::MappedShards { shards, .. } => {
                #[cfg(unix)]
                let _advice = {
                    let mut unique = Vec::new();
                    for shard in shards {
                        let ptr = Arc::as_ptr(&shard.mmap);
                        if !unique
                            .iter()
                            .any(|existing: &&Mmap| ptr::eq(*existing, ptr))
                        {
                            unique.push(shard.mmap.as_ref());
                        }
                    }
                    SequentialAdvice::new(unique)
                };
                for shard in shards {
                    let bytes = &shard.mmap[shard.offset..shard.offset + shard.byte_len];
                    for chunk in bytes.chunks(chunk_bytes) {
                        visit(chunk)?;
                    }
                }
            }
            TableBacking::OwnedF32(data) => {
                let elems = (chunk_bytes / size_of::<f32>()).max(1);
                let mut scratch = Vec::with_capacity(elems * size_of::<f32>());
                for chunk in data.chunks(elems) {
                    scratch.clear();
                    for &v in chunk {
                        scratch.extend_from_slice(&v.to_le_bytes());
                    }
                    visit(&scratch)?;
                }
            }
        }
        Ok(())
    }

    /// Gather and decode `ple.n_heads()` rows for `(token, prev_oldest_first)` into `out`
    /// (length `ple.width()`), scaling by the optional per-tensor scale.
    /// # Errors
    /// Rejects an output slice of the wrong length or an out-of-bounds row index.
    pub fn lookup_token(
        &self,
        ple: &PleNgram,
        token: u32,
        prev_oldest_first: &[u32],
        out: &mut [f32],
    ) -> Result<()> {
        let n_heads = ple.n_heads();
        let head_dim = self.inner.head_dim;
        if out.len() != n_heads * head_dim {
            return Err(Error::invalid("PLE lookup output slice length mismatch"));
        }
        let mut indices = [0u32; MAX_PLE_HEADS];
        if n_heads > indices.len() {
            return Err(Error::invalid("PLE head count exceeds lookup scratch"));
        }
        ple.row_indices(token, prev_oldest_first, &mut indices[..n_heads]);
        for (head, &row) in indices[..n_heads].iter().enumerate() {
            let dst = &mut out[head * head_dim..(head + 1) * head_dim];
            self.decode_row(row as usize, dst)?;
        }
        Ok(())
    }

    /// Append `rows` to `out` in order, in the table's stored encoding, as
    /// [`Self::for_each_raw_chunk`] streams it.
    ///
    /// The rows lie far apart, so each costs a memory access that no cache holds. They are read in
    /// blocks: the first pass only touches the lines, which lets the processor wait for many of
    /// them at once, and the second copies from its cache.
    /// # Errors
    /// Rejects an out-of-bounds row index.
    pub fn append_raw_rows(
        &self,
        rows: impl IntoIterator<Item = usize>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let mut rows = rows.into_iter();
        if let TableBacking::OwnedF32(data) = &self.inner.backing {
            let head_dim = self.inner.head_dim;
            for row in rows {
                self.check_row(row)?;
                for value in &data[row * head_dim..(row + 1) * head_dim] {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            return Ok(());
        }
        loop {
            let mut block: [&[u8]; ROW_BLOCK] = [&[]; ROW_BLOCK];
            let mut filled = 0;
            for (slot, row) in block.iter_mut().zip(rows.by_ref()) {
                *slot = self.mapped_row(row)?;
                filled += 1;
            }
            let block = &block[..filled];
            touch(block);
            for row in block {
                out.extend_from_slice(row);
            }
            if filled < ROW_BLOCK {
                return Ok(());
            }
        }
    }

    fn check_row(&self, row: usize) -> Result<()> {
        if row >= self.inner.rows {
            return Err(Error::invalid(format!(
                "PLE row index {row} out of range ({})",
                self.inner.rows
            )));
        }
        Ok(())
    }

    /// The stored bytes of row `row` of a file-backed table.
    fn mapped_row(&self, row: usize) -> Result<&[u8]> {
        self.check_row(row)?;
        let (mmap, base, byte_len, row_bytes, local) = match &self.inner.backing {
            TableBacking::Mapped {
                mmap,
                offset,
                byte_len,
                row_bytes,
                ..
            } => (&**mmap, *offset, *byte_len, *row_bytes, row),
            TableBacking::MappedShards { shards, .. } => {
                let idx = shards.partition_point(|shard| shard.start_row + shard.rows <= row);
                let shard = shards
                    .get(idx)
                    .ok_or_else(|| Error::invalid("PLE shard lookup out of range"))?;
                (
                    &**shard.mmap,
                    shard.offset,
                    shard.byte_len,
                    shard.row_bytes,
                    row - shard.start_row,
                )
            }
            TableBacking::OwnedF32(_) => {
                return Err(Error::invariant("in-memory PLE table has no mapped rows"));
            }
        };
        let start = local
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::invalid("PLE row offset overflow"))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| Error::invalid("PLE row end overflow"))?;
        if end > byte_len {
            return Err(Error::invalid("PLE row outside mapped table"));
        }
        mmap.get(base + start..base + end)
            .ok_or_else(|| Error::invalid("PLE row outside mapped file"))
    }

    /// Decode a single table row into `dst` (length `head_dim`).
    /// # Errors
    /// Rejects an out-of-bounds row index or a dequantization failure.
    pub fn decode_row(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        self.check_row(row)?;
        let head_dim = self.inner.head_dim;
        match &self.inner.backing {
            TableBacking::Mapped { dtype, .. } => dequantize(*dtype, self.mapped_row(row)?, dst)?,
            TableBacking::MappedShards { dtype, .. } => {
                decode_safetensors_row(*dtype, self.mapped_row(row)?, dst)?;
            }
            TableBacking::OwnedF32(data) => {
                dst.copy_from_slice(&data[row * head_dim..(row + 1) * head_dim]);
            }
        }
        if (self.inner.scale - 1.0).abs() > f32::EPSILON {
            for value in dst.iter_mut() {
                *value *= self.inner.scale;
            }
        }
        Ok(())
    }
}
