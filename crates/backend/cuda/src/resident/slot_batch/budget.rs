//! Admission quote of a slot pool: its slots' state, and the storage of every graph width.
use super::{SlotPool, SlotStates, narrow_widths, pool_widths};
use crate::constants::KV_BLOCK_TOKENS;
use crate::device::DeviceProfile;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::planning::state_recipe::recurrent_state_bytes;
use crate::resident::readout::sample_readout::SampleReadout;
use crate::resident::readout::token_readout::TokenReadout;
use crate::resident::states::{paged_bytes, sparse_pool_bytes};
use crate::resident::{
    ActivationArena, ProgramWeights, attention_decode, fusion_batch, nvfp4_gemm,
};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, StateRecipe};

/// Conservative control words per pooled lane, covering metadata and token readout.
const POOLED_CONTROL_WORDS: usize = 16;

/// A pooled graph's storage by item, so capacity work can name its largest one.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct PoolStorage {
    /// Recurrent state of every slot.
    pub recurrent: u64,
    /// Attention KV at the funded token count.
    pub kv: u64,
    /// Activation arena of the widest graph.
    pub arena: u64,
    /// Snapshots verification rolls back to.
    pub rollback: u64,
    /// Attention split workspaces.
    pub attention: u64,
    /// Arenas and buffers of the narrower captured widths.
    pub narrow: u64,
    /// Parameters, projection and quantization workspaces, controls and readout.
    pub other: u64,
}

impl PoolStorage {
    /// # Errors
    /// Rejects arithmetic overflow.
    pub fn total(&self) -> Result<u64> {
        total(
            [
                self.recurrent,
                self.kv,
                self.arena,
                self.rollback,
                self.attention,
                self.narrow,
                self.other,
            ]
            .map(Ok),
        )
    }
}

impl SlotPool {
    /// Storage of a pool of `width` slots of `capacity` positions over `kv_tokens` shared ones,
    /// whose graphs run `verify` rows per slot, and `tree` rows per slot when the target drafts for
    /// itself. `recipe` holds one sequence's fixed states.
    /// # Errors
    /// Rejects invalid graphs and arithmetic overflow.
    pub(crate) fn required_bytes(
        recipe: &StateRecipe,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, kv_tokens): (usize, usize, usize),
        (verify, tree): (usize, Option<usize>),
        hidden: usize,
        profile: &DeviceProfile,
    ) -> Result<PoolStorage> {
        let lanes = elements(&[width, verify])?;
        let narrow = narrow_widths(graph, width, verify);
        let table = elements(&[width, capacity.div_ceil(KV_BLOCK_TOKENS)])?;
        let widths = pool_widths((lanes, verify), &narrow, tree.map(|rows| (width, rows)));
        let widest = lanes.max(elements(&[width, tree.unwrap_or(0)])?);
        let other = total([
            nvfp4_gemm::required_bytes(graph, weights, &widths, lanes),
            Ok(
                attention_decode::cell_scratch(graph, weights, &profile.architecture, 0)?
                    .fixed_bytes,
            ),
            Self::lane_input_bytes(weights, hidden, widest),
            bytes_of::<i32>([table]),
            Self::graph_bytes(graph, weights, (width, verify), profile),
        ])?;
        Ok(PoolStorage {
            recurrent: recurrent_state_bytes(recipe, 0)?
                .checked_mul(width as u64)
                .ok_or_else(|| Error::invalid("pooled state byte overflow"))?,
            kv: Self::kv_bytes(graph, weights, (width, capacity, kv_tokens))?,
            arena: Self::arena_bytes(graph, weights, lanes)?,
            rollback: Self::rollback_bytes(graph, weights, width, verify)?,
            attention: Self::attention_bytes(graph, weights, (width, verify, capacity), profile)?,
            // Narrow graphs alias pool state and share its quantization buffers.
            narrow: total(narrow.into_iter().map(|slots| {
                total([
                    Self::arena_bytes(graph, weights, elements(&[slots, verify])?),
                    Self::narrow_rollback_bytes(graph, weights, slots, verify),
                    Self::graph_bytes(graph, weights, (slots, verify), profile),
                ])
            }))?,
            other,
        })
    }

    /// Pages shared by the slots, and what each slot keeps for its whole capacity: every
    /// position of a pool without scaled KV, and F32 KV in any pool.
    fn kv_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (width, capacity, kv_tokens): (usize, usize, usize),
    ) -> Result<u64> {
        let whole = elements(&[width, capacity])?;
        total([
            paged_bytes(graph, weights, kv_tokens),
            SlotStates::plain_kv_bytes(graph, weights, whole),
            if weights.kv_scales.is_empty() {
                // Each slot rounds its own capacity up to whole pages.
                sparse_pool_bytes(
                    graph,
                    elements(&[width, capacity.next_multiple_of(KV_BLOCK_TOKENS)])?,
                )
            } else {
                Ok(0)
            },
        ])
    }

    fn arena_bytes(graph: &DataflowGraph, weights: &ProgramWeights, lanes: usize) -> Result<u64> {
        let dtype = weights.activation_dtype;
        bytes_of::<u8>([
            ActivationArena::required_bytes_for(graph, lanes, dtype)?,
            ActivationArena::required_bridge_bytes(graph, weights, dtype, lanes)?,
        ])
    }

    /// What each captured width owns beside its arena and rollback: parameters, library GEMM
    /// storage, draft fusion rows, readouts, and scalar and per-lane control words.
    fn graph_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (slots, verify): (usize, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let lanes = elements(&[slots, verify])?;
        total([
            Self::parameter_bytes(graph, verify),
            Ok(Self::vendor_bytes(graph, weights, slots, verify)),
            Ok(fusion_batch::required_bytes(weights, lanes, profile)),
            TokenReadout::required_bytes(graph, weights, lanes),
            SampleReadout::required_bytes(lanes),
            bytes_of::<i32>([elements(&[1 + lanes, POOLED_CONTROL_WORDS])?]),
        ])
    }
}
