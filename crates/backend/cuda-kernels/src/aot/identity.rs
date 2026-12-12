//! Identities of candidate kernels, which tuning results are keyed by.
//!
//! Under `--features fatbin` on Linux, AOT kernels are fixed precompiled artifacts, so each
//! query returns deterministic `"fatbin:..."` fingerprint strings keyable by `infer-cuda` tuning
//! caches. Without `fatbin`, each reports unsupported.
use super::runtime::{DType, Device};
use crate::contract::{Fp4ScalePlan, GEMM_RANK, GreedyPlan, RECURRENT_RANK};
#[cfg(not(all(feature = "fatbin", target_os = "linux")))]
use infer_core::Error;
use infer_core::Result;
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use std::any::type_name;

pub use crate::contract::{AttentionShape, DenseSearch, Fp4Search, SwigluSearch};

#[cfg(not(all(feature = "fatbin", target_os = "linux")))]
fn unsupported<T>(identity: &str) -> Result<T> {
    Err(Error::unsupported(format!(
        "{identity} identifies JIT candidates, which AOT kernels do not have"
    )))
}

/// The prompt recurrence and its transpose at each block split.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn recurrent_wy(
    _device: &Device,
    shape: [usize; RECURRENT_RANK],
    key_run: usize,
    splits: &[usize],
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(splits
            .iter()
            .map(|split| format!("fatbin:recurrent_wy:{shape:?}:{key_run}:{split}"))
            .collect())
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, key_run, splits);
        unsupported("recurrent_wy")
    }
}

/// The FP8 quantizer, every candidate tile of its product, and the vendor path's scale.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn fp8_candidates(
    _device: &Device,
    shape: [usize; GEMM_RANK],
    row_tiles: &[usize],
    column_tiles: &[usize],
    aux_tile: usize,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        let mut out = Vec::with_capacity(row_tiles.len() * column_tiles.len() + 1);
        out.push(format!("fatbin:fp8_quant:{shape:?}:{aux_tile}"));
        for &m in row_tiles {
            for &n in column_tiles {
                out.push(format!("fatbin:fp8_gemm:{shape:?}:{m}x{n}:{aux_tile}"));
            }
        }
        Ok(out)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, row_tiles, column_tiles, aux_tile);
        unsupported("fp8_candidates")
    }
}

/// The FP4 quantizer and every candidate tile and main loop of its product.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn fp4_candidates(
    _device: &Device,
    shape: [usize; GEMM_RANK],
    search: Fp4Search<'_>,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        let mut out = Vec::with_capacity(search.tile_m.len() * search.tile_n.len() + 1);
        out.push(format!(
            "fatbin:fp4_quant:{shape:?}:{}:{:?}:{:?}",
            search.group, search.codes_tile, search.scales_tile
        ));
        for &m in search.tile_m {
            for &n in search.tile_n {
                out.push(format!("fatbin:fp4_gemm:{shape:?}:{m}x{n}"));
            }
        }
        Ok(out)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, search);
        unsupported("fp4_candidates")
    }
}

/// Every prompt-tile candidate of a dense projection.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn dense_prompt_candidates(
    _device: &Device,
    shape: [usize; GEMM_RANK],
    tiles: &[[usize; 2]],
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(tiles
            .iter()
            .map(|tile| format!("fatbin:dense_prompt:{shape:?}:{tile:?}"))
            .collect())
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, tiles);
        unsupported("dense_prompt_candidates")
    }
}

/// The pooled dense candidates of a projection.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn dense_candidates(
    _device: &Device,
    shape: [usize; GEMM_RANK],
    search: DenseSearch<'_>,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(vec![format!(
            "fatbin:dense:{shape:?}:{}x{}:{}:{:?}:{}:{:?}",
            search.tile_rows,
            search.tile_columns,
            search.shared_rows,
            search.native_tile,
            search.wide_rows,
            search.wide,
        )])
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, search);
        unsupported("dense_candidates")
    }
}

/// The row-grouped quantizer and every candidate tile of the fused `SwiGLU` product.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn swiglu_candidates(
    _device: &Device,
    shape: [usize; GEMM_RANK],
    search: SwigluSearch<'_>,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        let mut out = Vec::with_capacity(search.tiles.len() + 1);
        out.push(format!(
            "fatbin:swiglu_quant:{shape:?}:{}:{:?}:{:?}",
            search.group, search.codes_tile, search.scales_tile
        ));
        for tile in search.tiles {
            out.push(format!("fatbin:swiglu_gemm:{shape:?}:{tile:?}"));
        }
        Ok(out)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, search);
        unsupported("swiglu_candidates")
    }
}

/// The gated norm at each candidate occupancy; `None` is the compiler's default.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn gated_norm_candidates(
    _device: &Device,
    shape: [usize; 2],
    epsilon: f32,
    occupancies: &[Option<i32>],
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(occupancies
            .iter()
            .map(|occ| format!("fatbin:gated_norm:{shape:?}:{}:{occ:?}", epsilon.to_bits()))
            .collect())
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, epsilon, occupancies);
        unsupported("gated_norm_candidates")
    }
}

/// The native prepared recurrence: normalize, gates, precomputed delta and transpose.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn exact_recurrence(
    _device: &Device,
    shape: [usize; RECURRENT_RANK],
    key_run: usize,
    value_columns: usize,
    metadata_fields: usize,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(vec![format!(
            "fatbin:exact_recurrence:{shape:?}:{key_run}:{value_columns}:{metadata_fields}"
        )])
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, key_run, value_columns, metadata_fields);
        unsupported("exact_recurrence")
    }
}

/// The prompt append and compute of KV element `E`; a query tile selects the tiled compute.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn attention_candidates<E: DType>(
    _device: &Device,
    shape: &AttentionShape,
    query_tile: Option<usize>,
) -> Result<Vec<String>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(vec![format!(
            "fatbin:attention:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{query_tile:?}",
            type_name::<E>(),
            shape.heads,
            shape.kv_heads,
            shape.dim,
            shape.lanes,
            shape.capacity,
            shape.block,
            shape.window,
            shape.scales[0].to_bits(),
            shape.scales[1].to_bits(),
            shape.metadata_fields,
        )])
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (shape, query_tile);
        unsupported("attention_candidates")
    }
}

/// Both greedy reductions at their exact geometry.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn greedy_reductions(_device: &Device, plan: &GreedyPlan) -> Result<String> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(format!(
            "fatbin:greedy:{}:{}:{}:{}",
            plan.rows, plan.vocabulary, plan.tile, plan.blocks
        ))
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = plan;
        unsupported("greedy_reductions")
    }
}

/// The FP4 scale swizzle a vendor FP4 GEMM consumes, into an `out_len`-byte destination.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn fp4_scale_swizzle(_device: &Device, plan: &Fp4ScalePlan, out_len: usize) -> Result<String> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        Ok(format!(
            "fatbin:fp4_scale_swizzle:{}:{}:{}:{out_len}",
            plan.rows, plan.outputs, plan.columns
        ))
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (plan, out_len);
        unsupported("fp4_scale_swizzle")
    }
}
