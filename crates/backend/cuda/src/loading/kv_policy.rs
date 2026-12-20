//! The KV storage a load selects when the operator names none.
//!
//! An NVFP4 checkpoint served natively stores its attention KV as NVFP4 when every reader of
//! that KV has an NVFP4 kernel and the checkpoint calibrated its KV range; otherwise the package
//! default applies. An explicit `--kv-cache-dtype nvfp4` that these readers cannot serve fails
//! with the reason instead of falling back.
use crate::Arch;
use infer_core::{Error, Result};
use infer_ir::{DType, DataflowGraph, KvCacheEncoding, StateKind, TensorOp, TensorStorage};
use infer_models::QuantizedPackage;
use std::collections::BTreeSet;

/// Head dimensions whose packed NVFP4 rows keep the eight-value loads of the decode kernels
/// word aligned: a 64-value row is 36 bytes.
const NVFP4_HEAD_ALIGN: usize = 64;
/// Widest head the NVFP4 attention kernels read.
const NVFP4_MAX_HEAD_DIM: usize = 256;

/// The encoding to store: `explicit` when the operator chose one, else NVFP4 when
/// nothing rules NVFP4 out for this package and target, else the package default.
///
/// # Errors
/// Rejects an explicit NVFP4 request the graph or checkpoint cannot serve, and a declared KV
/// dtype no cache stores.
pub fn resolve(
    package: &QuantizedPackage,
    target: Arch,
    explicit: Option<KvCacheEncoding>,
) -> Result<KvCacheEncoding> {
    match explicit {
        Some(KvCacheEncoding::NvFp4) => graph_ineligible(&package.graph)
            .map_or(Ok(KvCacheEncoding::NvFp4), |reason| {
                Err(Error::unsupported(format!("NVFP4 KV cache: {reason}")))
            }),
        Some(encoding) => Ok(encoding),
        None if nvfp4_ineligible(package, target)?.is_none() => Ok(KvCacheEncoding::NvFp4),
        None => package.default_kv_cache(),
    }
}

/// Why NVFP4 KV is not the automatic choice for `package` on `target`, or `None` when it is.
///
/// # Errors
/// Rejects a declared KV dtype no cache stores.
pub fn nvfp4_ineligible(package: &QuantizedPackage, target: Arch) -> Result<Option<&'static str>> {
    let native_fp4 = package
        .imported
        .precision
        .resolve(|dtype| target.supports_compute(dtype))
        .storage
        == DType::Fp4E2M1;
    if !native_fp4 {
        return Ok(Some("the checkpoint is not NVFP4 served natively"));
    }
    // The checkpoint's static FP8 scales bound each tensor's range, which sets the global scale
    // the block scales multiply.
    if package.declared_kv_cache()? != Some(KvCacheEncoding::Fp8E4m3) {
        return Ok(Some("the checkpoint declares no calibrated FP8 KV scales"));
    }
    if package.draft_reads_target_kv() {
        return Ok(Some("the attached draft reads the target KV"));
    }
    Ok(graph_ineligible(&package.graph))
}

/// Why some reader of an attention KV state in `graph` has no NVFP4 kernel, or `None`.
#[must_use]
pub fn graph_ineligible(graph: &DataflowGraph) -> Option<&'static str> {
    let kv: BTreeSet<_> = graph
        .tensors
        .iter()
        .filter(|spec| {
            matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::AttentionKv,
                    ..
                }
            )
        })
        .map(|spec| spec.id)
        .collect();
    if kv.is_empty() {
        return Some("the model has no attention KV");
    }
    for node in &graph.nodes {
        if !node.states.iter().any(|state| kv.contains(state)) {
            continue;
        }
        match node.op {
            TensorOp::Attention {
                sparse: None,
                bias: None,
                sinks: false,
                bidirectional: false,
                head_dim,
                ..
            } => {
                if head_dim == 0
                    || !head_dim.is_power_of_two()
                    || head_dim < NVFP4_HEAD_ALIGN
                    || head_dim > NVFP4_MAX_HEAD_DIM
                {
                    return Some("an attention head width has no NVFP4 kernel");
                }
            }
            TensorOp::Attention { bias: Some(_), .. } | TensorOp::Attention { sinks: true, .. } => {
                return Some("biased or sink attention reads KV without an NVFP4 kernel");
            }
            TensorOp::Attention {
                bidirectional: true,
                ..
            } => {
                return Some("bidirectional attention reads KV without an NVFP4 kernel");
            }
            TensorOp::Attention {
                sparse: Some(_), ..
            } => {
                return Some("sparse attention reads KV without an NVFP4 kernel");
            }
            _ => return Some("a non-attention operator reads the KV cache"),
        }
    }
    None
}
