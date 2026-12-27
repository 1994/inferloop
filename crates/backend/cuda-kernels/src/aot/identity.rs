//! Identities of candidate kernels, which tuning results are keyed by.
//!
//! Under `--features fatbin` on Linux, AOT kernels are fixed precompiled artifacts, so each
//! query returns a deterministic `"fatbin:<digest>:..."` string keyable by `infer-cuda` tuning
//! caches. The digest covers the fatbins the family's kernels load from, so a record measured
//! against other kernel binaries never matches, while a change to an unrelated fatbin keeps it.
//! Without `fatbin`, each reports unsupported.
use super::runtime::{DType, Device};
use crate::contract::{GEMM_RANK, GreedyPlan, RECURRENT_RANK};
use infer_core::{Error, Result};

pub use crate::contract::{AttentionShape, DenseSearch, Fp4Search, SwigluSearch};

cfg_select! {
    all(feature = "fatbin", target_os = "linux") => {
        use sha2::{Digest, Sha256};
        use std::any::type_name;

        include!(concat!(env!("OUT_DIR"), "/fatbin_digests.rs"));

        /// The fatbins whose kernels each family's tuning measures. A set may name more than its
        /// kernels use, which only re-measures more often; it must not name fewer.
        const CORE: &[&str] = &["core-norm-rope", "core-elementwise", "core-sampling"];
        const RECURRENT: &[&str] = &["recurrent-conv", "recurrent-delta", "recurrent-chunk"];
        const PROJECTION: &[&str] = &[
            "projection-dense",
            "projection-fp8",
            "projection-fp4",
            "dense-gemv",
        ];
        const ATTENTION: &[&str] = &[
            "attention-kv",
            "attention-split",
            "attention-stacked",
            "simt-attention",
            "shared-attention",
            "vector-attention",
            "vector-attention-combined",
            "flashinfer-prefill",
        ];

        /// Bytes of the digest an identity carries.
        const IDENTITY_DIGEST_BYTES: usize = 16;

        /// `fatbin:` and a digest of `artifacts`' bytes, as the build script recorded them, so a
        /// record measured against other kernel binaries never matches.
        /// # Errors
        /// Rejects an artifact this build does not declare.
        fn binaries(artifacts: &[&str]) -> Result<String> {
            let mut hash = Sha256::new();
            for &name in artifacts {
                let (_, digest) = FATBIN_DIGESTS
                    .iter()
                    .find(|(artifact, _)| *artifact == name)
                    .ok_or_else(|| {
                        Error::invariant(format!("fatbin {name} is not part of this build"))
                    })?;
                hash.update(name);
                hash.update(digest);
            }
            let mut digest = [0_u8; IDENTITY_DIGEST_BYTES];
            digest.copy_from_slice(&hash.finalize()[..IDENTITY_DIGEST_BYTES]);
            Ok(format!("fatbin:{:032x}", u128::from_be_bytes(digest)))
        }
    }
    _ => {
        fn unsupported<T>(identity: &str) -> Result<T> {
            Err(Error::unsupported(format!(
                "{identity} identifies JIT candidates, which AOT kernels do not have"
            )))
        }
    }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(RECURRENT)?;
            Ok(splits
                .iter()
                .map(|split| format!("{binaries}:recurrent_wy:{shape:?}:{key_run}:{split}"))
                .collect())
        }
        _ => {
            let _ = (shape, key_run, splits);
            unsupported("recurrent_wy")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(PROJECTION)?;
            let mut out = Vec::with_capacity(row_tiles.len() * column_tiles.len() + 1);
            out.push(format!("{binaries}:fp8_quant:{shape:?}:{aux_tile}"));
            for &m in row_tiles {
                for &n in column_tiles {
                    out.push(format!("{binaries}:fp8_gemm:{shape:?}:{m}x{n}:{aux_tile}"));
                }
            }
            Ok(out)
        }
        _ => {
            let _ = (shape, row_tiles, column_tiles, aux_tile);
            unsupported("fp8_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(PROJECTION)?;
            let mut out = Vec::with_capacity(search.tile_m.len() * search.tile_n.len() + 1);
            out.push(format!(
                "{binaries}:fp4_quant:{shape:?}:{}:{:?}:{:?}",
                search.group, search.codes_tile, search.scales_tile
            ));
            for &m in search.tile_m {
                for &n in search.tile_n {
                    out.push(format!("{binaries}:fp4_gemm:{shape:?}:{m}x{n}"));
                }
            }
            Ok(out)
        }
        _ => {
            let _ = (shape, search);
            unsupported("fp4_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(PROJECTION)?;
            Ok(tiles
                .iter()
                .map(|tile| format!("{binaries}:dense_prompt:{shape:?}:{tile:?}"))
                .collect())
        }
        _ => {
            let _ = (shape, tiles);
            unsupported("dense_prompt_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(PROJECTION)?;
            Ok(vec![format!(
                "{binaries}:dense:{shape:?}:{}x{}:{}:{:?}:{}:{:?}",
                search.tile_rows,
                search.tile_columns,
                search.shared_rows,
                search.native_tile,
                search.wide_rows,
                search.wide,
            )])
        }
        _ => {
            let _ = (shape, search);
            unsupported("dense_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(PROJECTION)?;
            let mut out = Vec::with_capacity(search.tiles.len() + 1);
            out.push(format!(
                "{binaries}:swiglu_quant:{shape:?}:{}:{:?}:{:?}",
                search.group, search.codes_tile, search.scales_tile
            ));
            for tile in search.tiles {
                out.push(format!("{binaries}:swiglu_gemm:{shape:?}:{tile:?}"));
            }
            Ok(out)
        }
        _ => {
            let _ = (shape, search);
            unsupported("swiglu_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(CORE)?;
            Ok(occupancies
                .iter()
                .map(|occ| {
                    format!(
                        "{binaries}:gated_norm:{shape:?}:{}:{occ:?}",
                        epsilon.to_bits()
                    )
                })
                .collect())
        }
        _ => {
            let _ = (shape, epsilon, occupancies);
            unsupported("gated_norm_candidates")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(RECURRENT)?;
            Ok(vec![format!(
                "{binaries}:exact_recurrence:{shape:?}:{key_run}:{value_columns}:{metadata_fields}"
            )])
        }
        _ => {
            let _ = (shape, key_run, value_columns, metadata_fields);
            unsupported("exact_recurrence")
        }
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
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(ATTENTION)?;
            Ok(vec![format!(
                "{binaries}:attention:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{}:{query_tile:?}",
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
        _ => {
            let _ = (shape, query_tile);
            unsupported("attention_candidates")
        }
    }
}

/// Both greedy reductions at their exact geometry.
/// # Errors
/// Fails when `fatbin` is unavailable on this build.
pub fn greedy_reductions(_device: &Device, plan: &GreedyPlan) -> Result<String> {
    cfg_select! {
        all(feature = "fatbin", target_os = "linux") => {
            let binaries = binaries(CORE)?;
            Ok(format!(
                "{binaries}:greedy:{}:{}:{}:{}",
                plan.rows, plan.vocabulary, plan.tile, plan.blocks
            ))
        }
        _ => {
            let _ = plan;
            unsupported("greedy_reductions")
        }
    }
}
