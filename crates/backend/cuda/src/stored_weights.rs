//! Host-side reads of a package's stored weights, before any device owns them.
use crate::constants::F32_BYTES;
use infer_core::Result;
use infer_models::{QuantizedPackage, WeightSource, convert_float_bytes};

/// Host-copy limit for one weight that must be materialized on the host (gathered or GGUF views,
/// float conversion). Contiguous tensors streamed from the file mapping are not bounded by it.
pub const STAGING: u64 = 2 * 1024 * 1024 * 1024;
/// Read floating weights under a 2 GiB encoded staging limit.
/// # Errors
/// Rejects invalid storage, unsupported floating formats or failed reads.
pub fn floats(package: &mut QuantizedPackage, source: &WeightSource) -> Result<Vec<f32>> {
    let gathered = source
        .view
        .as_ref()
        .filter(|view| view.gathered())
        .map(|_| package.read(source, STAGING))
        .transpose()?;
    let bytes = if let Some(bytes) = &gathered {
        bytes.as_slice()
    } else {
        package.read_view(source, STAGING)?
    };
    let converted = convert_float_bytes(bytes, source.dtype)?;
    Ok(converted
        .as_chunks::<{ F32_BYTES }>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect())
}
