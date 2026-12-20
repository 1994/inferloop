use super::{StateExtent, StateMemory, StateRecipe, StateRegion, StateRegionKind, StateReset};
use crate::{DataflowGraph, Head, ModelIr, StateKind, StorageUnit, TensorSpec, TensorStorage};
use infer_core::{Error, Result};

/// Region slots reserved beyond per-tensor regions when pre-allocating the region list;
/// a capacity hint only.
const AUXILIARY_REGION_RESERVE: usize = 9;
/// Bytes per token id or page id in the auxiliary token and page-table state regions.
const ID_ELEMENT_BYTES: usize = size_of::<u32>();

/// Stored element width of BF16 pooled sparse-indexer keys, in bytes.
const SPARSE_INDEX_ELEMENT_BYTES: usize = 2;

/// Which non-tensor state regions a recipe describes.
///
/// A backend that owns its readout, token, page-table and host-mirror storage outside the
/// recipe sets `auxiliary` to `false`, so the recipe describes only the graph tensors it
/// physically owns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StateRecipeOptions {
    /// Whether hidden/logits/tokens/page-table/probes and host mirrored regions are described.
    pub auxiliary: bool,
    /// Stored width of auxiliary hidden, logits and probe regions.
    pub element_bytes: usize,
    /// Whether device probe rows are described (requires `auxiliary`).
    pub probes: bool,
    /// Stored width of one host block lease entry.
    pub lease_bytes: usize,
    /// Raw-key rows a sparse-index state keeps outside its paged key pool.
    pub sparse_ring_rows: Option<usize>,
}

impl StateRecipe {
    /// Compile the backend's actual storage width, which can differ from graph compute precision.
    ///
    /// `element_bytes` is the stored width of every state region except attention KV pages,
    /// which store `kv_element_bytes` per element (a half-precision KV pool next to F32
    /// recurrent state).
    /// # Errors
    /// Rejects malformed state shapes, zero capacities and overflowing physical dimensions.
    pub fn compile(
        model: &ModelIr,
        graph: &DataflowGraph,
        block_size: usize,
        element_bytes: usize,
        kv_element_bytes: usize,
        probes: bool,
        lease_bytes: usize,
    ) -> Result<Self> {
        if block_size == 0 || element_bytes == 0 || kv_element_bytes == 0 || model.max_sequence == 0
        {
            return Err(Error::invalid("invalid physical state recipe dimensions"));
        }
        let options = StateRecipeOptions {
            auxiliary: true,
            element_bytes,
            probes,
            lease_bytes,
            sparse_ring_rows: None,
        };
        Self::compile_with(
            model,
            graph,
            block_size,
            |_| element_bytes,
            |_| StorageUnit::scalar(kv_element_bytes),
            options,
        )
    }

    /// Compile with per-tensor stored widths and an explicit choice of auxiliary regions.
    ///
    /// `state_width` sizes every state tensor except attention KV pages, which store `kv_width`
    /// units, so a block-scaled KV encoding is priced exactly; a sparse-index raw ring (when
    /// requested) is sized as a state tensor.
    /// # Errors
    /// Rejects malformed state shapes, zero widths, zero capacities and overflowing physical
    /// dimensions.
    pub fn compile_with(
        model: &ModelIr,
        graph: &DataflowGraph,
        block_size: usize,
        state_width: impl Fn(&TensorSpec) -> usize,
        kv_width: impl Fn(&TensorSpec) -> StorageUnit,
        options: StateRecipeOptions,
    ) -> Result<Self> {
        if block_size == 0 || model.max_sequence == 0 {
            return Err(Error::invalid("invalid physical state recipe dimensions"));
        }
        let mut regions = Vec::with_capacity(graph.tensors.len() + AUXILIARY_REGION_RESERVE);
        Self::compile_tensor_regions(
            graph,
            block_size,
            state_width,
            kv_width,
            options.sparse_ring_rows,
            &mut regions,
        )?;
        if options.auxiliary {
            if options.element_bytes == 0 {
                return Err(Error::invalid("invalid physical state recipe dimensions"));
            }
            Self::compile_auxiliary(
                model,
                options.element_bytes,
                options.lease_bytes,
                &mut regions,
            );
            if options.probes {
                let width = model
                    .hidden_size
                    .checked_mul(model.mixers.len())
                    .ok_or_else(|| Error::invalid("probe state shape overflow"))?;
                regions.push(StateRegion {
                    kind: StateRegionKind::Probes,
                    memory: StateMemory::DevicePrivate,
                    extent: StateExtent::Tokens(width),
                    element_bytes: options.element_bytes,
                    reset: StateReset::Zero,
                });
            }
        }
        let recipe = Self {
            block_size,
            max_tokens: model.max_sequence,
            regions,
        };
        recipe.layout(model.max_sequence, crate::OutputReadout::Full)?;
        Ok(recipe)
    }

    /// Compile only the graph state tensor regions, without model-wide auxiliary state.
    ///
    /// `max_tokens` bounds [`Self::layout`] queries; callers that only read the fixed KV block
    /// bytes may pass the model context. The returned recipe owns every state tensor at its
    /// stored width and, when requested, the sparse-index raw-key ring.
    /// # Errors
    /// Rejects malformed state shapes, zero widths, zero block sizes or overflowing dimensions.
    pub fn compile_tensors(
        graph: &DataflowGraph,
        block_size: usize,
        max_tokens: usize,
        state_width: impl Fn(&TensorSpec) -> usize,
        kv_width: impl Fn(&TensorSpec) -> StorageUnit,
        sparse_ring_rows: Option<usize>,
    ) -> Result<Self> {
        if block_size == 0 || max_tokens == 0 {
            return Err(Error::invalid("invalid physical state recipe dimensions"));
        }
        let mut regions = Vec::with_capacity(graph.tensors.len());
        Self::compile_tensor_regions(
            graph,
            block_size,
            state_width,
            kv_width,
            sparse_ring_rows,
            &mut regions,
        )?;
        let recipe = Self {
            block_size,
            max_tokens,
            regions,
        };
        recipe.layout(max_tokens, crate::OutputReadout::Full)?;
        Ok(recipe)
    }

    fn compile_tensor_regions(
        graph: &DataflowGraph,
        block_size: usize,
        state_width: impl Fn(&TensorSpec) -> usize,
        kv_width: impl Fn(&TensorSpec) -> StorageUnit,
        sparse_ring_rows: Option<usize>,
        regions: &mut Vec<StateRegion>,
    ) -> Result<()> {
        if block_size == 0 {
            return Err(Error::invalid("invalid physical state recipe dimensions"));
        }
        for spec in &graph.tensors {
            let TensorStorage::State { kind, .. } = spec.storage else {
                continue;
            };
            let (memory, elements, reset) = match kind {
                StateKind::AttentionKv => {
                    let width = spec
                        .shape
                        .get(1)
                        .copied()
                        .filter(|_| spec.shape.len() == 2)
                        .ok_or_else(|| Error::invalid("KV state must have two dimensions"))?;
                    (
                        StateMemory::KvBlock,
                        block_size.checked_mul(width).and_then(|n| n.checked_mul(2)),
                        StateReset::ReleaseLease,
                    )
                }
                StateKind::SparseIndex => {
                    let compress = spec.shape.first().copied().filter(|&n| n > 1);
                    let dim = spec
                        .shape
                        .get(1)
                        .copied()
                        .filter(|&n| n > 0 && spec.shape.len() == 2);
                    let blocks = compress
                        .filter(|&c| block_size.is_multiple_of(c))
                        .map(|c| block_size / c);
                    (
                        StateMemory::KvBlock,
                        blocks.zip(dim).and_then(|(b, d)| b.checked_mul(d)),
                        StateReset::ReleaseLease,
                    )
                }
                StateKind::Conv => {
                    let channels = spec.shape.first().copied();
                    let history = spec.shape.get(1).copied().and_then(|n| n.checked_sub(1));
                    (
                        StateMemory::DevicePrivate,
                        channels
                            .zip(history)
                            .filter(|_| spec.shape.len() == 2)
                            .and_then(|(c, h)| c.checked_mul(h)),
                        StateReset::Zero,
                    )
                }
                StateKind::LinearAttention
                | StateKind::Recurrent
                | StateKind::Ssm
                | StateKind::Speculation
                | StateKind::Multimodal => (
                    StateMemory::DevicePrivate,
                    Some(spec.elements()?),
                    StateReset::Zero,
                ),
            };
            let elements =
                elements.ok_or_else(|| Error::invalid("physical state shape overflow"))?;
            // A region counts storage units: elements, or KV blocks of a block-scaled encoding.
            let (extent, width) = match kind {
                StateKind::AttentionKv => {
                    let unit = kv_width(spec);
                    let units = unit.units(elements).ok_or_else(|| {
                        Error::invalid("KV row splits a block of its storage encoding")
                    })?;
                    (units, unit.bytes())
                }
                StateKind::SparseIndex => (elements, SPARSE_INDEX_ELEMENT_BYTES),
                _ => (elements, state_width(spec)),
            };
            if width == 0 {
                return Err(Error::invalid("zero physical state width"));
            }
            regions.push(StateRegion {
                kind: StateRegionKind::Tensor {
                    tensor: spec.id,
                    kind,
                },
                memory,
                extent: StateExtent::Fixed(extent.max(1)),
                element_bytes: width,
                reset,
            });
            if kind == StateKind::SparseIndex
                && let Some(rows) = sparse_ring_rows
            {
                regions.push(Self::compile_sparse_ring(spec, rows, &state_width)?);
            }
        }
        Ok(())
    }

    fn compile_sparse_ring(
        spec: &TensorSpec,
        rows: usize,
        state_width: &impl Fn(&TensorSpec) -> usize,
    ) -> Result<StateRegion> {
        if rows == 0 {
            return Err(Error::invalid("sparse raw ring rows"));
        }
        let width = spec
            .shape
            .get(1)
            .copied()
            .filter(|&n| n > 0 && spec.shape.len() == 2)
            .ok_or_else(|| Error::invalid("sparse-index shape"))?;
        let ring = rows
            .checked_mul(width)
            .ok_or_else(|| Error::invalid("sparse raw ring overflow"))?;
        let bytes = state_width(spec);
        if bytes == 0 {
            return Err(Error::invalid("zero physical state width"));
        }
        // The raw ring shares the tensor identity with its paged pool but is a second physical
        // device region, so cache offsets key by both region kind and memory.
        Ok(StateRegion {
            kind: StateRegionKind::Tensor {
                tensor: spec.id,
                kind: StateKind::SparseIndex,
            },
            memory: StateMemory::DevicePrivate,
            extent: StateExtent::Fixed(ring.max(1)),
            element_bytes: bytes,
            reset: StateReset::Zero,
        })
    }
    fn compile_auxiliary(
        model: &ModelIr,
        element_bytes: usize,
        lease_bytes: usize,
        regions: &mut Vec<StateRegion>,
    ) {
        let hidden_width = model.embedding_width();
        let logits_width = if model.heads.contains(&Head::LanguageModel) {
            model.vocab_size
        } else {
            0
        };
        for (kind, extent, bytes, reset) in [
            (
                StateRegionKind::Hidden,
                StateExtent::Hidden(hidden_width),
                element_bytes,
                StateReset::Zero,
            ),
            (
                StateRegionKind::Logits,
                StateExtent::Fixed(logits_width),
                element_bytes,
                StateReset::Zero,
            ),
            (
                StateRegionKind::Tokens,
                StateExtent::Tokens(1),
                ID_ELEMENT_BYTES,
                StateReset::Zero,
            ),
            (
                StateRegionKind::PageTable,
                StateExtent::Pages,
                ID_ELEMENT_BYTES,
                StateReset::InvalidPage,
            ),
        ] {
            regions.push(StateRegion {
                kind,
                memory: StateMemory::DevicePrivate,
                extent,
                element_bytes: bytes,
                reset,
            });
        }
        Self::compile_mirrors(
            hidden_width,
            logits_width,
            element_bytes,
            lease_bytes,
            regions,
        );
    }
    fn compile_mirrors(
        hidden_width: usize,
        logits_width: usize,
        element_bytes: usize,
        lease_bytes: usize,
        regions: &mut Vec<StateRegion>,
    ) {
        for (kind, extent, bytes, reset) in [
            (
                StateRegionKind::Tokens,
                StateExtent::Tokens(1),
                ID_ELEMENT_BYTES,
                StateReset::ClearCursor,
            ),
            (
                StateRegionKind::PageTable,
                StateExtent::Pages,
                ID_ELEMENT_BYTES,
                StateReset::InvalidPage,
            ),
        ] {
            regions.push(StateRegion {
                kind,
                memory: StateMemory::HostMirror,
                extent,
                element_bytes: bytes,
                reset,
            });
        }
        for (kind, extent, bytes) in [
            (
                StateRegionKind::Hidden,
                StateExtent::FullTokens(hidden_width),
                element_bytes,
            ),
            (
                StateRegionKind::Logits,
                StateExtent::Fixed(logits_width),
                element_bytes,
            ),
            (
                StateRegionKind::ReadbackRows,
                StateExtent::FullTokens(size_of::<Vec<f32>>() * 2),
                1,
            ),
            (
                StateRegionKind::BlockLeases,
                StateExtent::Pages,
                lease_bytes,
            ),
        ] {
            regions.push(StateRegion {
                kind,
                memory: StateMemory::HostMirror,
                extent,
                element_bytes: bytes,
                reset: StateReset::ClearCursor,
            });
        }
    }
}
