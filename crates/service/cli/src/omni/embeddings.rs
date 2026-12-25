//! Zero-VRAM mmap row lookup for safetensors embedding tables (`BF16`, `F16`, `F32`).
use half::{bf16, f16};
use infer_core::{Error, Result};
use infer_models::{SafetensorsFile, TensorDtype};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::read;
use std::path::Path;

const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_FILE: &str = "model.safetensors";
const F32_BYTES: usize = 4;
const F16_BYTES: usize = 2;
const RANK_2D: usize = 2;

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: BTreeMap<String, String>,
}

/// Memory-mapped 2D floating-point embedding matrix supporting single-file and sharded packages.
pub struct EmbedTable {
    file: SafetensorsFile,
    tensor_name: String,
    dtype: TensorDtype,
    rows: usize,
    width: usize,
}

impl EmbedTable {
    /// Open the shard containing the first matching candidate tensor name inside `dir`.
    ///
    /// # Errors
    /// Returns an error if the directory/index cannot be read, no candidate tensor exists, or
    /// the tensor is not a 2D `BF16`, `F16`, or `F32` matrix.
    pub(crate) fn open_first(dir: &Path, candidates: &[&str]) -> Result<Self> {
        let index_path = dir.join(INDEX_FILE);
        let (shard_path, tensor_name) = if index_path.is_file() {
            let bytes = read(&index_path)
                .map_err(|e| Error::invalid(format!("read {}: {e}", index_path.display())))?;
            let index: SafetensorsIndex = serde_json::from_slice(&bytes)
                .map_err(|e| Error::invalid(format!("parse {}: {e}", index_path.display())))?;
            let found = candidates.iter().find_map(|name| {
                index
                    .weight_map
                    .get(*name)
                    .map(|shard| (dir.join(shard), (*name).to_owned()))
            });
            found.ok_or_else(|| {
                Error::invalid(format!(
                    "embedding tensor not found in {} (tried {candidates:?})",
                    index_path.display()
                ))
            })?
        } else {
            let single = dir.join(SINGLE_FILE);
            let probe = SafetensorsFile::open(&single)?;
            let name = candidates
                .iter()
                .find(|name| probe.tensors.contains_key(**name))
                .map(|name| (*name).to_owned())
                .ok_or_else(|| {
                    Error::invalid(format!(
                        "embedding tensor not found in {} (tried {candidates:?})",
                        single.display()
                    ))
                })?;
            return Self::from_file(probe, name);
        };
        let file = SafetensorsFile::open(&shard_path)?;
        Self::from_file(file, tensor_name)
    }

    fn from_file(file: SafetensorsFile, tensor_name: String) -> Result<Self> {
        let header = file
            .tensors
            .get(&tensor_name)
            .ok_or_else(|| Error::invalid(format!("missing embedding tensor {tensor_name}")))?;
        if header.shape.len() != RANK_2D {
            return Err(Error::invalid(format!(
                "embedding tensor {tensor_name} must be 2D, got {:?}",
                header.shape
            )));
        }
        let dtype = header.dtype;
        let rows = header.shape[0];
        let width = header.shape[1];
        if !matches!(
            dtype,
            TensorDtype::BF16 | TensorDtype::F16 | TensorDtype::F32
        ) {
            return Err(Error::unsupported(format!(
                "unsupported embedding dtype {dtype:?} for {tensor_name}"
            )));
        }
        Ok(Self {
            file,
            tensor_name,
            dtype,
            rows,
            width,
        })
    }

    /// Embedding vector width (columns).
    #[must_use]
    pub(crate) const fn width(&self) -> usize {
        self.width
    }

    /// Decode row `token_id` into caller-provided `out` (`out.len() == self.width()`).
    ///
    /// # Errors
    /// Returns an error if `token_id` is out of bounds or `out` has the wrong length.
    pub(crate) fn lookup_into(&self, token_id: u32, out: &mut [f32]) -> Result<()> {
        let row = usize::try_from(token_id)
            .map_err(|_| Error::invalid("embedding token id exceeds usize"))?;
        if row >= self.rows || out.len() != self.width {
            return Err(Error::invalid(format!(
                "embedding lookup out of bounds: token={token_id} rows={} out_len={} width={}",
                self.rows,
                out.len(),
                self.width
            )));
        }
        let bytes = self.file.bytes(&self.tensor_name, u64::MAX)?;
        let elem_bytes = match self.dtype {
            TensorDtype::F32 => F32_BYTES,
            TensorDtype::BF16 | TensorDtype::F16 => F16_BYTES,
            _ => return Err(Error::unsupported("unsupported embedding dtype")),
        };
        let row_bytes = self
            .width
            .checked_mul(elem_bytes)
            .ok_or_else(|| Error::invalid("embedding row byte overflow"))?;
        let start = row
            .checked_mul(row_bytes)
            .ok_or_else(|| Error::invalid("embedding row offset overflow"))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| Error::invalid("embedding row end overflow"))?;
        let slice = bytes
            .get(start..end)
            .ok_or_else(|| Error::invalid("embedding row slice out of bounds"))?;
        match self.dtype {
            TensorDtype::F32 => {
                for (dst, chunk) in out.iter_mut().zip(slice.as_chunks::<F32_BYTES>().0) {
                    *dst = f32::from_le_bytes(*chunk);
                }
            }
            TensorDtype::BF16 => {
                for (dst, chunk) in out.iter_mut().zip(slice.as_chunks::<F16_BYTES>().0) {
                    *dst = bf16::from_le_bytes(*chunk).to_f32();
                }
            }
            TensorDtype::F16 => {
                for (dst, chunk) in out.iter_mut().zip(slice.as_chunks::<F16_BYTES>().0) {
                    *dst = f16::from_le_bytes(*chunk).to_f32();
                }
            }
            _ => return Err(Error::unsupported("unsupported embedding dtype")),
        }
        Ok(())
    }

    /// Allocate and decode one embedding row.
    ///
    /// # Errors
    /// Returns an error if [`Self::lookup_into`] fails.
    pub(crate) fn lookup_row(&self, token_id: u32) -> Result<Vec<f32>> {
        let mut row = vec![0.0_f32; self.width];
        self.lookup_into(token_id, &mut row)?;
        Ok(row)
    }
}
