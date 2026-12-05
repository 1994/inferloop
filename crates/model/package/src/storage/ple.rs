//! Host-resident per-layer n-gram embedding table (Engram / PLE).
//!
//! Qwen4's `per_layer_token_embd.weight` holds ~160M rows (~11.5–41 GB) but each token reads only
//! `n_heads` rows (~16 × 128 values = 8 KB). Keeping the table memory-mapped on the host avoids
//! consuming GPU VRAM while decoding only the active rows per step into a tiny staging buffer.
use crate::storage::gguf::GgufPackage;
use crate::storage::safetensors::map_weights;
use infer_core::{Error, Result};
use infer_format::{GgufType, dequantize};
use infer_ir::PleNgram;
use memmap2::Mmap;
use std::fmt;
use std::fs::File;
use std::sync::Arc;

/// Byte budget for reading the single-float optional PLE scale tensor.
const PLE_SCALE_BUDGET_BYTES: u64 = 16;
/// Maximum number of PLE hash heads supported in a single stack lookup buffer.
const MAX_PLE_HEADS: usize = 64;

/// Backing storage for a host-resident PLE table.
enum TableBacking {
    /// Read-only memory-mapped slice of a GGUF shard file.
    Mapped {
        mmap: Mmap,
        offset: usize,
        byte_len: usize,
        dtype: GgufType,
        row_bytes: usize,
    },
    /// In-memory F32 rows for synthetic tests and fixtures.
    OwnedF32(Vec<f32>),
}

/// Thread-safe handle to a host-resident `per_layer_token_embd.weight` table.
#[derive(Clone)]
pub struct PleHostTable {
    inner: Arc<PleHostTableInner>,
}

struct PleHostTableInner {
    rows: usize,
    head_dim: usize,
    scale: f32,
    backing: TableBacking,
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
        let mmap = map_weights(&file)?;
        if offset
            .checked_add(byte_len)
            .is_none_or(|end| end > mmap.len())
        {
            return Err(Error::invalid("PLE table extends past mapped file end"));
        }
        let scale = match scale_slot.filter(|name| package.slots().contains_key(*name)) {
            Some(scale_name) => {
                let values = package.dense(scale_name, PLE_SCALE_BUDGET_BYTES)?;
                if values.len() != 1 || !values[0].is_finite() {
                    return Err(Error::invalid("invalid PLE table scale tensor"));
                }
                values[0]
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

    /// Decode a single table row into `dst` (length `head_dim`).
    /// # Errors
    /// Rejects an out-of-bounds row index or a dequantization failure.
    pub fn decode_row(&self, row: usize, dst: &mut [f32]) -> Result<()> {
        if row >= self.inner.rows {
            return Err(Error::invalid(format!(
                "PLE row index {row} out of range ({})",
                self.inner.rows
            )));
        }
        let head_dim = self.inner.head_dim;
        match &self.inner.backing {
            TableBacking::Mapped {
                mmap,
                offset,
                byte_len,
                dtype,
                row_bytes,
            } => {
                let start = row
                    .checked_mul(*row_bytes)
                    .ok_or_else(|| Error::invalid("PLE row offset overflow"))?;
                let end = start
                    .checked_add(*row_bytes)
                    .ok_or_else(|| Error::invalid("PLE row end overflow"))?;
                if end > *byte_len {
                    return Err(Error::invalid("PLE row outside mapped table"));
                }
                let slice = &mmap[*offset + start..*offset + end];
                dequantize(*dtype, slice, dst)?;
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
