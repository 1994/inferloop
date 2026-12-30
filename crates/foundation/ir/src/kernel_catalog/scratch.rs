//! Device scratch a cell allocates beyond the activation arena, declared next to the cell so
//! admission prices what allocation creates from one formula.

use super::cell::{CellId, KernelCell};
use super::evaluate::ProjectionGeometry;
use infer_core::{Error, Result};
use std::collections::BTreeMap;

/// Members of a staging pair: Q and O per row, K and V per cached token.
const PAIR: u64 = 2;

/// How much scratch a cell needs for one attention geometry, and how nodes share it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScratchFormula {
    /// No scratch beyond the activation arena.
    #[default]
    None,
    /// One staging buffer shared by every node of a program that runs the cell, sized by the
    /// widest node: a Q/O pair of `lanes * query_heads * head_dim` elements, a K/V pair of
    /// `kv_heads * head_dim` elements per cached token, and a fixed header.
    Staging {
        element_bytes: u64,
        header_bytes: u64,
    },
    /// Like [`Self::Staging`], plus a per-row, per-query-head log-sum-exp vector of
    /// `lanes * query_heads * lse_element_bytes` bytes in fixed scratch.
    StagingWithLse {
        element_bytes: u64,
        lse_element_bytes: u64,
        header_bytes: u64,
    },
    /// Split partials shared by the nodes of one `(query_heads, head_dim)`: the larger of
    /// `query_head_rows` rows per query head and `kv_head_rows` rows per KV head, each row
    /// `head_dim` values plus `scalars` reduction values.
    Partials {
        query_head_rows: u64,
        kv_head_rows: u64,
        scalars: u64,
        element_bytes: u64,
    },
    /// Split-K projection partials shared across projections of the same output width:
    /// `splits * rows * outputs * element_bytes` bytes.
    ProjectionSplitPartials { splits: u64, element_bytes: u64 },
    /// Block-selection index table shared across sparse attention nodes:
    /// `rows * (top_blocks + 1) * index_bytes` bytes.
    SparseSelection { index_bytes: u64 },
    /// Sparse attention staging, expanded token indices, launch header, and split partials:
    /// `rows * query_heads * head_dim * query_element_bytes`
    /// `+ rows * (topk_tokens + 1 + row_meta_words) * index_bytes`
    /// `+ header_bytes`
    /// `+ partial_rows * query_heads * (head_dim + partial_scalars) * partial_element_bytes`.
    SparseAttention {
        query_element_bytes: u64,
        index_bytes: u64,
        row_meta_words: u64,
        header_bytes: u64,
        partial_scalars: u64,
        partial_element_bytes: u64,
    },
}

/// Sparse-attention dimensions a sparse scratch formula reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparseScratchShape {
    pub rows: usize,
    pub query_heads: usize,
    pub head_dim: usize,
    /// Selected KV blocks per query row.
    pub top_blocks: usize,
    /// Expanded KV tokens per query row (selected blocks plus local window).
    pub topk_tokens: usize,
    /// Split partial rows covering every launch up to `rows`: of the KV for the attention itself,
    /// of block and score lists for the selection.
    pub partial_rows: usize,
}

impl SparseScratchShape {
    fn max(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            query_heads: self.query_heads.max(other.query_heads),
            head_dim: self.head_dim.max(other.head_dim),
            top_blocks: self.top_blocks.max(other.top_blocks),
            topk_tokens: self.topk_tokens.max(other.topk_tokens),
            partial_rows: self.partial_rows.max(other.partial_rows),
        }
    }
}

/// The attention dimensions a scratch formula reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScratchShape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Query rows one launch covers.
    pub lanes: usize,
}

/// Scratch bytes as a fixed part plus a part per cached token of a sequence.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScratchQuote {
    pub fixed_bytes: u64,
    pub per_token_bytes: u64,
}

impl ScratchQuote {
    /// The bytes at `capacity` cached tokens.
    ///
    /// # Errors
    /// Fails when the total overflows.
    pub fn at(self, capacity: u64) -> Result<u64> {
        self.per_token_bytes
            .checked_mul(capacity)
            .and_then(|bytes| bytes.checked_add(self.fixed_bytes))
            .ok_or_else(overflow)
    }

    fn checked_add(self, other: Self) -> Result<Self> {
        Ok(Self {
            fixed_bytes: self
                .fixed_bytes
                .checked_add(other.fixed_bytes)
                .ok_or_else(overflow)?,
            per_token_bytes: self
                .per_token_bytes
                .checked_add(other.per_token_bytes)
                .ok_or_else(overflow)?,
        })
    }
}

impl ScratchFormula {
    /// The scratch one node at `shape` needs on its own, before any sharing.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn quote(self, shape: ScratchShape) -> Result<ScratchQuote> {
        match self {
            Self::None
            | Self::ProjectionSplitPartials { .. }
            | Self::SparseSelection { .. }
            | Self::SparseAttention { .. } => Ok(ScratchQuote::default()),
            Self::Staging {
                element_bytes,
                header_bytes,
            } => staging(element_bytes, header_bytes, 0, Widths::of(shape)?),
            Self::StagingWithLse {
                element_bytes,
                lse_element_bytes,
                header_bytes,
            } => staging(
                element_bytes,
                header_bytes,
                lse_element_bytes,
                Widths::of(shape)?,
            ),
            Self::Partials {
                query_head_rows,
                kv_head_rows,
                scalars,
                element_bytes,
            } => {
                let rows = scaled(query_head_rows, shape.query_heads)?
                    .max(scaled(kv_head_rows, shape.kv_heads)?);
                let values = u64::try_from(shape.head_dim)
                    .ok()
                    .and_then(|dim| dim.checked_add(scalars))
                    .ok_or_else(overflow)?;
                Ok(ScratchQuote {
                    fixed_bytes: rows
                        .checked_mul(values)
                        .and_then(|count| count.checked_mul(element_bytes))
                        .ok_or_else(overflow)?,
                    per_token_bytes: 0,
                })
            }
        }
    }

    /// The scratch one projection node at `shape` needs on its own, before any sharing.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn quote_projection(self, shape: ProjectionGeometry) -> Result<u64> {
        match self {
            Self::ProjectionSplitPartials {
                splits,
                element_bytes,
            } => scaled(splits, shape.rows)?
                .checked_mul(u64::try_from(shape.outputs).map_err(|_| overflow())?)
                .and_then(|elements| elements.checked_mul(element_bytes))
                .ok_or_else(overflow),
            Self::None
            | Self::Staging { .. }
            | Self::StagingWithLse { .. }
            | Self::Partials { .. }
            | Self::SparseSelection { .. }
            | Self::SparseAttention { .. } => Ok(0),
        }
    }

    /// Bytes of `rows` partial rows of width `head_dim` priced from a [`Self::Partials`] formula.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn quote_partial_rows(self, rows: usize, head_dim: usize) -> Result<u64> {
        match self {
            Self::Partials {
                scalars,
                element_bytes,
                ..
            } => {
                let values = u64::try_from(head_dim)
                    .ok()
                    .and_then(|dim| dim.checked_add(scalars))
                    .ok_or_else(overflow)?;
                scaled(values, rows)?
                    .checked_mul(element_bytes)
                    .ok_or_else(overflow)
            }
            Self::None
            | Self::Staging { .. }
            | Self::StagingWithLse { .. }
            | Self::ProjectionSplitPartials { .. }
            | Self::SparseSelection { .. }
            | Self::SparseAttention { .. } => Ok(0),
        }
    }

    /// Byte size of one numerator plane, one scalar reduction plane, and the number of scalar
    /// planes declared by a [`Self::Partials`] formula over `rows` rows of width `head_dim`.
    ///
    /// Returns `Ok(None)` when this formula is not [`Self::Partials`].
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn quote_partial_planes(
        self,
        rows: usize,
        head_dim: usize,
    ) -> Result<Option<(u64, u64, u64)>> {
        let Self::Partials {
            scalars,
            element_bytes,
            ..
        } = self
        else {
            return Ok(None);
        };
        let scalar_plane = scaled(element_bytes, rows)?;
        let numerator_plane = scaled(scalar_plane, head_dim)?;
        Ok(Some((numerator_plane, scalar_plane, scalars)))
    }

    /// The scratch one sparse attention node at `shape` needs on its own, before any sharing.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn quote_sparse(self, shape: SparseScratchShape) -> Result<u64> {
        match self {
            Self::SparseSelection { index_bytes } => {
                let list = u64::try_from(shape.top_blocks)
                    .ok()
                    .and_then(|blocks| blocks.checked_mul(index_bytes))
                    .ok_or_else(overflow)?;
                let per_row = list.checked_add(index_bytes).ok_or_else(overflow)?;
                scaled(per_row, shape.rows)?
                    .checked_add(scaled(list, shape.partial_rows)?)
                    .ok_or_else(overflow)
            }
            Self::SparseAttention {
                query_element_bytes,
                index_bytes,
                row_meta_words,
                header_bytes,
                partial_scalars,
                partial_element_bytes,
            } => {
                let query_row = scaled(query_element_bytes, shape.head_dim)?;
                let queries = scaled(scaled(query_row, shape.query_heads)?, shape.rows)?;
                let idx_words = u64::try_from(shape.topk_tokens)
                    .ok()
                    .and_then(|tokens| tokens.checked_add(1))
                    .and_then(|words| words.checked_add(row_meta_words))
                    .ok_or_else(overflow)?;
                let indices = scaled(idx_words, shape.rows)?
                    .checked_mul(index_bytes)
                    .ok_or_else(overflow)?;
                let partial_width = u64::try_from(shape.head_dim)
                    .ok()
                    .and_then(|dim| dim.checked_add(partial_scalars))
                    .ok_or_else(overflow)?;
                let partials = scaled(partial_width, shape.query_heads)?
                    .checked_mul(u64::try_from(shape.partial_rows).map_err(|_| overflow())?)
                    .and_then(|elems| elems.checked_mul(partial_element_bytes))
                    .ok_or_else(overflow)?;
                queries
                    .checked_add(indices)
                    .and_then(|bytes| bytes.checked_add(header_bytes))
                    .and_then(|bytes| bytes.checked_add(partials))
                    .ok_or_else(overflow)
            }
            Self::None
            | Self::Staging { .. }
            | Self::StagingWithLse { .. }
            | Self::Partials { .. }
            | Self::ProjectionSplitPartials { .. } => Ok(0),
        }
    }
}

/// The scratch one program allocates for the cells its nodes run.
///
/// Add every `(cell, shape)` the program dispatches; [`Self::quote`] applies each formula's
/// sharing, so a staging buffer is charged once at the widest node and partials once per
/// distinct `(query_heads, head_dim)`, at the largest node of that geometry. The plan does not
/// depend on the order nodes are added in.
#[derive(Debug, Default)]
pub struct ScratchPlan {
    staging: BTreeMap<CellId, (u64, u64, u64, Widths)>,
    partials: BTreeMap<(CellId, usize, usize), u64>,
    shared_partials: BTreeMap<(usize, usize, usize), u64>,
    projection_partials: BTreeMap<(CellId, usize), u64>,
    sparse: BTreeMap<CellId, (ScratchFormula, SparseScratchShape)>,
}

impl ScratchPlan {
    /// Records that the program runs `cell` at `shape`.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn add(&mut self, cell: &KernelCell, shape: ScratchShape) -> Result<()> {
        match cell.scratch() {
            ScratchFormula::None
            | ScratchFormula::ProjectionSplitPartials { .. }
            | ScratchFormula::SparseSelection { .. }
            | ScratchFormula::SparseAttention { .. } => {}
            ScratchFormula::Staging {
                element_bytes,
                header_bytes,
            } => {
                let widths = Widths::of(shape)?;
                self.staging
                    .entry(cell.id())
                    .and_modify(|(_, _, _, widest)| *widest = widest.max(widths))
                    .or_insert((element_bytes, header_bytes, 0, widths));
            }
            ScratchFormula::StagingWithLse {
                element_bytes,
                lse_element_bytes,
                header_bytes,
            } => {
                let widths = Widths::of(shape)?;
                self.staging
                    .entry(cell.id())
                    .and_modify(|(_, _, _, widest)| *widest = widest.max(widths))
                    .or_insert((element_bytes, header_bytes, lse_element_bytes, widths));
            }
            formula @ ScratchFormula::Partials { .. } => {
                let bytes = formula.quote(shape)?.fixed_bytes;
                self.partials
                    .entry((cell.id(), shape.query_heads, shape.head_dim))
                    .and_modify(|largest| *largest = (*largest).max(bytes))
                    .or_insert(bytes);
            }
        }
        Ok(())
    }

    /// Records dynamic-split partials for `cell` sharing one physical buffer per
    /// `(query_heads, kv_heads, head_dim)` geometry across cells (such as lane-batched and
    /// stacked decode), keeping the largest row count needed for that geometry.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn add_shared_partial_rows(
        &mut self,
        cell: &KernelCell,
        geometry: (usize, usize, usize),
        rows: usize,
    ) -> Result<()> {
        let formula = cell.scratch();
        if matches!(formula, ScratchFormula::Partials { .. }) {
            let bytes = formula.quote_partial_rows(rows, geometry.2)?;
            self.shared_partials
                .entry(geometry)
                .and_modify(|largest| *largest = (*largest).max(bytes))
                .or_insert(bytes);
        }
        Ok(())
    }

    /// Records that the program runs projection `cell` at `shape`, sharing split-K partials across
    /// projections of the same output width.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn add_projection(&mut self, cell: &KernelCell, shape: ProjectionGeometry) -> Result<()> {
        if let formula @ ScratchFormula::ProjectionSplitPartials { .. } = cell.scratch() {
            let bytes = formula.quote_projection(shape)?;
            self.projection_partials
                .entry((cell.id(), shape.outputs))
                .and_modify(|largest| *largest = (*largest).max(bytes))
                .or_insert(bytes);
        }
        Ok(())
    }

    /// Records that the program runs sparse attention `cell` at `shape`, sharing one buffer per
    /// sparse cell sized to the peak dimensions across every sparse node.
    ///
    /// # Errors
    /// Fails when a size overflows.
    pub fn add_sparse(&mut self, cell: &KernelCell, shape: SparseScratchShape) -> Result<()> {
        let formula = cell.scratch();
        if matches!(
            formula,
            ScratchFormula::SparseSelection { .. } | ScratchFormula::SparseAttention { .. }
        ) {
            formula.quote_sparse(shape)?;
            self.sparse
                .entry(cell.id())
                .and_modify(|(_, widest)| *widest = widest.max(shape))
                .or_insert((formula, shape));
        }
        Ok(())
    }

    /// The scratch the recorded dispatches allocate.
    ///
    /// # Errors
    /// Fails when a total overflows.
    pub fn quote(&self) -> Result<ScratchQuote> {
        let mut fixed = self
            .partials
            .values()
            .chain(self.shared_partials.values())
            .chain(self.projection_partials.values())
            .try_fold(0_u64, |sum, &bytes| sum.checked_add(bytes))
            .ok_or_else(overflow)?;
        for &(formula, shape) in self.sparse.values() {
            fixed = fixed
                .checked_add(formula.quote_sparse(shape)?)
                .ok_or_else(overflow)?;
        }
        self.staging.values().try_fold(
            ScratchQuote {
                fixed_bytes: fixed,
                per_token_bytes: 0,
            },
            |quote, &(element_bytes, header_bytes, lse_element_bytes, widths)| {
                quote.checked_add(staging(
                    element_bytes,
                    header_bytes,
                    lse_element_bytes,
                    widths,
                )?)
            },
        )
    }
}

/// Elements of a node's query rows, one cached token's keys, and query-head LSE rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Widths {
    rows: u64,
    token: u64,
    lse_rows: u64,
}

impl Widths {
    fn of(shape: ScratchShape) -> Result<Self> {
        let dim = u64::try_from(shape.head_dim).map_err(|_| overflow())?;
        Ok(Self {
            rows: scaled(scaled(dim, shape.query_heads)?, shape.lanes)?,
            token: scaled(dim, shape.kv_heads)?,
            lse_rows: scaled(
                u64::try_from(shape.query_heads).map_err(|_| overflow())?,
                shape.lanes,
            )?,
        })
    }

    fn max(self, other: Self) -> Self {
        Self {
            rows: self.rows.max(other.rows),
            token: self.token.max(other.token),
            lse_rows: self.lse_rows.max(other.lse_rows),
        }
    }
}

fn staging(
    element_bytes: u64,
    header_bytes: u64,
    lse_element_bytes: u64,
    widths: Widths,
) -> Result<ScratchQuote> {
    let pair_bytes = PAIR.checked_mul(element_bytes).ok_or_else(overflow)?;
    let lse_bytes = widths
        .lse_rows
        .checked_mul(lse_element_bytes)
        .ok_or_else(overflow)?;
    Ok(ScratchQuote {
        fixed_bytes: widths
            .rows
            .checked_mul(pair_bytes)
            .and_then(|bytes| bytes.checked_add(header_bytes))
            .and_then(|bytes| bytes.checked_add(lse_bytes))
            .ok_or_else(overflow)?,
        per_token_bytes: widths.token.checked_mul(pair_bytes).ok_or_else(overflow)?,
    })
}

fn scaled(factor: u64, count: usize) -> Result<u64> {
    u64::try_from(count)
        .ok()
        .and_then(|count| count.checked_mul(factor))
        .ok_or_else(overflow)
}

fn overflow() -> Error {
    Error::invalid("kernel scratch size overflows")
}
