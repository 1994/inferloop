//! Admission quotes for resident sequence programs, slot homes, prompt workers, and readback
//! staging, owned beside [`DeviceProgram`]'s allocations.
use super::DeviceProgram;
use crate::constants::{F32_BYTES, KV_BLOCK_TOKENS};
use crate::device::DeviceProfile;
use crate::resident::arena::ActivationArena;
use crate::resident::batch_projection;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::geometry::ProgramGeometry;
use crate::resident::lane_inputs::{self, MediaFeatureStore};
use crate::resident::nvfp4_gemm;
use crate::resident::planning::state_recipe::recurrent_state_bytes;
use crate::resident::prompt_scratch;
use crate::resident::states::paged_bytes;
use crate::resident::weights::ProgramWeights;
use crate::resident::{cell_scratch, sparse_scratch_bytes};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, OutputReadout, StateRecipe};

/// Full-history readback stages a device copy and returns a second host copy.
const FULL_READBACK_COPIES: usize = 2;

/// Geometry of a slot-resident program: no private verification or prompt captures.
const SLOT_HOME_GEOMETRY: ProgramGeometry = ProgramGeometry {
    verification: 0,
    prompts: [0, 0],
};

fn overflow() -> Error {
    Error::invalid("CUDA state budget overflow")
}

impl DeviceProgram {
    /// Per-token bytes of one program's identity block table (`metadata::identity_table`).
    #[must_use]
    pub(crate) const fn identity_table_per_token_bytes() -> u64 {
        F32_BYTES as u64
    }

    /// Pinned readback staging bytes for one program's active readout lanes: one decode lane, the
    /// private verification batch when present, and the final prompt lane when prompt graphs exist.
    ///
    /// # Errors
    /// Rejects arithmetic overflow.
    pub(crate) fn readout_bytes(
        (hidden, vocabulary): (usize, usize),
        geometry: ProgramGeometry,
    ) -> Result<u64> {
        let per_lane = hidden.checked_add(vocabulary).ok_or_else(overflow)?;
        let verify = if geometry.verification > 1 {
            geometry.verification
        } else {
            0
        };
        let lanes = 1usize
            .checked_add(verify)
            .and_then(|n| n.checked_add(usize::from(geometry.prompt_lanes() > 0)))
            .ok_or_else(overflow)?;
        bytes_of::<f32>([elements(&[per_lane, lanes])?])
    }

    /// Per-token bytes for full-history hidden readback (device staging plus returned host copy).
    ///
    /// # Errors
    /// Rejects arithmetic overflow.
    pub(crate) fn full_readback_per_token_bytes(
        hidden: usize,
        readout: OutputReadout,
    ) -> Result<u64> {
        if readout != OutputReadout::Full {
            return Ok(0);
        }
        bytes_of::<f32>([elements(&[hidden, FULL_READBACK_COPIES])?])
    }

    /// Fixed and per-token storage bytes of one resident program at `geometry`, excluding KV pages
    /// (priced from `StateRecipe::kv_block_bytes`) and the identity block table.
    ///
    /// # Errors
    /// Rejects invalid graphs or arithmetic overflow.
    pub(crate) fn storage_bytes(
        recipe: &StateRecipe,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (hidden, vocabulary): (usize, usize),
        readout: OutputReadout,
        geometry: ProgramGeometry,
        profile: &DeviceProfile,
    ) -> Result<(u64, u64)> {
        let max_prompt = geometry.prompts.into_iter().max().unwrap_or(0);
        let scratch = cell_scratch(graph, weights, &profile.architecture, max_prompt)?;
        // Activations live in a reuse arena sized by the peak live set, not by the sum of every
        // tensor in the graph; charge what the arena will actually allocate. Prompt arenas and the
        // rest of the prompt scratch are shared by every sequence (`resident::prompt_scratch`).
        let other_lanes = geometry.arena_lanes() - geometry.prompt_lanes();
        let widths = geometry.widths();
        let widest = widths.iter().copied().max().unwrap_or_default();
        let fixed = total([
            Ok(scratch.fixed_bytes),
            Ok(sparse_scratch_bytes(graph, max_prompt, profile)? as u64),
            Ok(
                ActivationArena::required_bytes_for(graph, other_lanes, weights.activation_dtype)?
                    as u64,
            ),
            Ok(ActivationArena::required_bridge_bytes(
                graph,
                weights,
                weights.activation_dtype,
                other_lanes,
            )? as u64),
            recurrent_state_bytes(recipe, geometry.verification),
            nvfp4_gemm::required_bytes(graph, weights, &widths, widest),
            batch_projection::required_bytes(graph, geometry.verification),
            lane_inputs::required_bytes(weights, hidden, geometry, profile),
            MediaFeatureStore::required_bytes(graph, hidden, geometry),
            Self::readout_bytes((hidden, vocabulary), geometry),
        ])?;
        let per_token = total([
            Ok(scratch.per_token_bytes),
            Self::full_readback_per_token_bytes(hidden, readout),
        ])?;
        Ok((fixed, per_token))
    }

    /// Device bytes of one target slot-resident program ([`Self::new_on_slot`]): 1-lane arena and
    /// bridge, external row, metadata table, readback staging, and prime state.
    ///
    /// # Errors
    /// Rejects invalid graphs or arithmetic overflow.
    pub(crate) fn target_slot_home_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (capacity, hidden, vocabulary): (usize, usize, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        total([
            Ok(ActivationArena::required_bytes_for(graph, 1, weights.activation_dtype)? as u64),
            Ok(
                ActivationArena::required_bridge_bytes(graph, weights, weights.activation_dtype, 1)?
                    as u64,
            ),
            lane_inputs::required_bytes(weights, hidden, SLOT_HOME_GEOMETRY, profile),
            bytes_of::<i32>([capacity]),
            Self::readout_bytes((hidden, vocabulary), SLOT_HOME_GEOMETRY),
            bytes_of::<f32>([hidden]),
        ])
    }

    /// Device bytes of `width` target slot-resident programs.
    ///
    /// # Errors
    /// Rejects invalid graphs or arithmetic overflow.
    pub(crate) fn target_slot_homes_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        dimensions: (usize, usize, usize),
        width: usize,
        profile: &DeviceProfile,
    ) -> Result<u64> {
        Self::target_slot_home_bytes(graph, weights, dimensions, profile)?
            .checked_mul(width as u64)
            .ok_or_else(overflow)
    }

    /// Device bytes of `width` draft slot-resident programs. Draft slot homes capture a single-lane
    /// forward graph and own their workspaces while aliasing the pool's recurrent and KV state.
    ///
    /// # Errors
    /// Rejects invalid graphs or arithmetic overflow.
    pub(crate) fn draft_slot_homes_bytes(
        recipe: &StateRecipe,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        dimensions: (usize, usize),
        width: usize,
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let (fixed, _) = Self::storage_bytes(
            recipe,
            graph,
            weights,
            dimensions,
            OutputReadout::Logits,
            SLOT_HOME_GEOMETRY,
            profile,
        )?;
        let home_fixed = fixed.saturating_sub(recurrent_state_bytes(recipe, 0)?);
        home_fixed.checked_mul(width as u64).ok_or_else(overflow)
    }

    /// Device bytes of a prompt worker ([`Self::new_worker`]) over its pool's `kv_tokens` shared
    /// paged positions, including its shared prompt scratch.
    ///
    /// # Errors
    /// Rejects invalid graphs or arithmetic overflow.
    pub(crate) fn worker_storage_bytes(
        recipe: &StateRecipe,
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        (capacity, hidden, vocabulary): (usize, usize, usize),
        (prompt_width, kv_tokens): (usize, usize),
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let geometry = ProgramGeometry::worker(weights, prompt_width);
        let (fixed, per_token) = Self::storage_bytes(
            recipe,
            graph,
            weights,
            (hidden, vocabulary),
            OutputReadout::Logits,
            geometry,
            profile,
        )?;
        let block = u64::try_from(KV_BLOCK_TOKENS).map_err(|_| Error::invalid("KV block size"))?;
        let capacity_u64 = capacity as u64;
        let pages = capacity_u64.div_ceil(block);
        let at_capacity = total([
            Ok(fixed),
            per_token.checked_mul(capacity_u64).ok_or_else(overflow),
            recipe
                .kv_block_bytes()?
                .checked_mul(pages)
                .ok_or_else(overflow),
        ])?;
        // The worker reads and writes its pool's shared paged storage instead of owning any.
        let shared = paged_bytes(graph, weights, capacity)?;
        // Its attention staging spans only the positions those pages hold.
        let unreached = if shared > 0 {
            capacity.saturating_sub(kv_tokens)
        } else {
            0
        };
        let unreached_bytes = per_token
            .checked_mul(unreached as u64)
            .ok_or_else(overflow)?;
        let bytes = at_capacity
            .saturating_sub(shared)
            .saturating_sub(unreached_bytes);
        total([
            Ok(bytes),
            prompt_scratch::required_bytes(graph, weights, None, geometry, profile),
        ])
    }
}
