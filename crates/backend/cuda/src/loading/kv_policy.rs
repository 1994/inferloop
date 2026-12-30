//! The KV storage a load selects when the operator names none.
//!
//! It follows the weights: a checkpoint with NVFP4 weights stores NVFP4 KV and one with FP8
//! weights stores FP8 KV. The kernel catalog says which of these the graph's attention can read
//! on the device, so a new kernel or architecture changes the default by declaring itself. When
//! none fits, the package's own default applies: what it declares, else BF16. Nothing is
//! measured; `--kv-cache-dtype` overrides the choice.
use crate::Arch;
use crate::resident::dense_attention::{AttentionKind, AttentionNode};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::catalog::{KV_PAGE_TOKENS, catalog};
use infer_ir::kernel_catalog::{AttentionGeometry, CellFamily, CellTarget, KernelCatalog, Phase};
use infer_ir::{DType, DataflowGraph, KvCacheEncoding, StateKind, TensorStorage};
use infer_models::{DeviceWeight, QuantizedPackage, WeightEncoding};
use std::collections::BTreeSet;
use std::num::NonZeroUsize;

/// Phases every cached attention runs in; verification reads the cache like decode.
const CACHED_PHASES: [Phase; 2] = [Phase::Prefill, Phase::Decode];

/// The encoding to store: `explicit` when the operator chose one, else the one that follows the
/// package's weights on `target`.
///
/// # Errors
/// Rejects an explicit NVFP4 choice some reader in the graph cannot serve, a declared KV dtype
/// no cache stores, and malformed catalog declarations.
pub fn resolve(
    package: &QuantizedPackage,
    target: Arch,
    explicit: Option<KvCacheEncoding>,
) -> Result<KvCacheEncoding> {
    let readers = KvReaders {
        graph: &package.graph,
        catalog: &catalog()?,
        target: &CellTarget::cuda_architecture(target.capability()),
    };
    match explicit {
        Some(KvCacheEncoding::NvFp4) => readers
            .unserved(KvCacheEncoding::NvFp4)
            .map_or(Ok(KvCacheEncoding::NvFp4), |reason| {
                Err(Error::unsupported(format!("NVFP4 KV cache: {reason}")))
            }),
        Some(encoding) => Ok(encoding),
        // Prompts attend NVFP4 pages staged as FP8, so both need FP8 tensor cores to be fast.
        None if !target.supports_compute(DType::Fp8E4M3) => package.default_kv_cache(),
        None => Ok(automatic(
            package.weights.values().map(DeviceWeight::encoding),
            &readers,
            package.default_kv_cache()?,
        )),
    }
}

/// The KV encodings that follow `weights`, most compact first: those no wider than the weights.
fn following(weights: impl Iterator<Item = WeightEncoding>) -> &'static [KvCacheEncoding] {
    let mut fp8 = false;
    for encoding in weights {
        match encoding {
            WeightEncoding::Nvfp4 | WeightEncoding::Nvfp4Amax => {
                return &[KvCacheEncoding::NvFp4, KvCacheEncoding::Fp8E4m3];
            }
            WeightEncoding::Fp8Channel | WeightEncoding::Fp8Block | WeightEncoding::Mxfp8 => {
                fp8 = true;
            }
            WeightEncoding::Float
            | WeightEncoding::GroupedInt(_)
            | WeightEncoding::MlxAffine(_) => {}
        }
    }
    if fp8 {
        &[KvCacheEncoding::Fp8E4m3]
    } else {
        &[]
    }
}

/// The first encoding that follows `weights` and every reader serves, else `fallback`.
pub(super) fn automatic(
    weights: impl Iterator<Item = WeightEncoding>,
    readers: &KvReaders<'_>,
    fallback: KvCacheEncoding,
) -> KvCacheEncoding {
    for &encoding in following(weights) {
        match readers.unserved(encoding) {
            None => return encoding,
            Some(reason) => tracing::info!(
                kv_cache = encoding.label(),
                reason,
                "KV storage that follows the weights has no kernel; trying a wider one"
            ),
        }
    }
    fallback
}

/// The attention nodes of a graph that read cached KV, and the kernels that could serve them.
pub(super) struct KvReaders<'a> {
    pub graph: &'a DataflowGraph,
    pub catalog: &'a KernelCatalog,
    pub target: &'a CellTarget,
}

impl KvReaders<'_> {
    /// Why some reader has no `encoding` kernel, or `None` when each has one.
    pub fn unserved(&self, encoding: KvCacheEncoding) -> Option<&'static str> {
        // The catalog lists the precompiled kernels; the opt-in build's own store no NVFP4.
        if cfg!(feature = "cuda-tile") && encoding == KvCacheEncoding::NvFp4 {
            return Some("the cuTile kernels cannot append it");
        }
        let kv: BTreeSet<_> = self
            .graph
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
        for node in &self.graph.nodes {
            if !node.states.iter().any(|state| kv.contains(state)) {
                continue;
            }
            let Some(attention) = AttentionNode::of(node) else {
                return Some("a non-attention operator reads the KV cache");
            };
            if let Some(reason) = self.unserved_attention(&attention, encoding) {
                return Some(reason);
            }
        }
        None
    }

    fn unserved_attention(
        &self,
        attention: &AttentionNode,
        encoding: KvCacheEncoding,
    ) -> Option<&'static str> {
        if attention.has_bias_or_sinks() {
            return Some("biased or sink attention declares no kernel for it");
        }
        if attention.bidirectional {
            return Some("bidirectional attention declares no kernel for it");
        }
        let kind = attention.kind;
        let (family, reason) = match kind {
            AttentionKind::Dense(_) => (
                CellFamily::ATTENTION,
                "no dense attention kernel reads it at this head geometry",
            ),
            AttentionKind::Sparse(_) => (
                CellFamily::SPARSE_ATTENTION,
                "no sparse attention kernel reads it at this head geometry",
            ),
            AttentionKind::Biased(_) => {
                return Some("biased or sink attention declares no kernel for it");
            }
        };
        let shape = AttentionGeometry {
            query_heads: kind.query_heads(),
            kv_heads: kind.kv_heads(),
            head_dim: kind.head_dim(),
            lanes: None,
            page_tokens: Some(KV_PAGE_TOKENS),
            window: kind.window().and_then(NonZeroUsize::new),
        };
        CACHED_PHASES
            .iter()
            .any(|&phase| {
                !self
                    .catalog
                    .reads_kv((family, phase), encoding, &shape, self.target)
            })
            .then_some(reason)
    }
}
