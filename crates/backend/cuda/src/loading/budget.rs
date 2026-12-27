//! Admission accounting for allocated tensor storage, plus driver graph headroom.
use super::LoadedModel;
use crate::constants::{GIB, KV_BLOCK_TOKENS, MIB};
use crate::device::DeviceProfile;
use crate::resident::planning::capacity::for_model;
pub(super) use crate::resident::planning::state_recipe::{
    compile_state_recipe, empty_state_recipe, recurrent_state_bytes,
};
use crate::resident::prompt_scratch;
use crate::resident::slot_batch::{PoolStorage, SlotPool, narrow_widths};
use crate::resident::{DeviceProgram, ProgramGeometry, ProgramWeights};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, OutputReadout, StateRecipe};
use std::array::from_fn;
use std::sync::OnceLock;

/// Driver instantiation overhead for captured CUDA graphs.
///
/// CUDA graph instantiation memory lives in the driver rather than a device buffer allocator, so
/// admission consolidates all per-graph and per-node overhead estimates in this type.
#[derive(Clone, Copy, Debug)]
pub(super) struct GraphHeadroom {
    base: u64,
    extra: u64,
}

impl GraphHeadroom {
    /// Fixed CUDA driver instantiation overhead reserved per captured pooled graph.
    const FIXED_BYTES: u64 = 2 * MIB as u64;
    /// One KiB in bytes.
    const KIB_BYTES: u64 = 1024;
    /// Per-IR-node CUDA graph instantiation overhead reserved for pooled target graphs: captured
    /// prompt graphs take about 12 KiB, and narrow decode graphs record some nodes once per lane.
    const BYTES_PER_NODE: u64 = 20 * Self::KIB_BYTES;
    /// Measured instantiation storage per IR node of one stepped prompt graph.
    const BYTES_PER_STEPPED_NODE: u64 = 12 * Self::KIB_BYTES;
    /// Per-slot draft home graph + driver instantiation slack when an MTP head is bound.
    const DRAFT_HOME_BYTES: u64 = 8 * MIB as u64;
    /// Upper cap on extra pooled CUDA graph headroom beyond base
    /// `DeviceProfile::graph_headroom_bytes`.
    pub(super) const OVERHEAD_CAP: u64 = 2 * GIB as u64;
    /// Fixed graphs per pooled component beyond narrow rungs (decode/verify pool + prompt worker).
    const BASE_POOLED_GRAPHS: u64 = 2;
    /// One decode graph per private sequence program.
    const BASE_PRIVATE_GRAPHS: u64 = 1;
    /// Each captured prompt width builds two CUDA graphs (`prefill` and `prefill_last`), except
    /// the stepped ones.
    const PROMPT_GRAPHS_PER_WIDTH: u64 = 2;

    fn new(profile: &DeviceProfile) -> Self {
        Self {
            base: profile.graph_headroom_bytes(),
            extra: 0,
        }
    }

    fn per_graph(nodes: usize) -> Result<u64> {
        add(Self::FIXED_BYTES, mul(nodes as u64, Self::BYTES_PER_NODE)?)
    }

    /// Driver storage of `steps` prompt graphs between the widest and half its rows, as measured
    /// on captured prompt graphs; the other graphs' estimates carry the slack.
    fn stepped_bytes(nodes: usize, steps: usize) -> Result<u64> {
        mul(
            mul(nodes as u64, Self::BYTES_PER_STEPPED_NODE)?,
            steps as u64,
        )
    }

    fn add_graphs(&mut self, count: u64, nodes: usize) -> Result<()> {
        self.extra = add(self.extra, mul(count, Self::per_graph(nodes)?)?)?;
        Ok(())
    }

    fn add_fixed_graphs(&mut self, count: u64) -> Result<()> {
        self.extra = add(self.extra, mul(count, Self::FIXED_BYTES)?)?;
        Ok(())
    }

    fn add_draft_homes(&mut self, width: usize) -> Result<()> {
        self.extra = add(self.extra, mul(width as u64, Self::DRAFT_HOME_BYTES)?)?;
        Ok(())
    }

    fn add_program(&mut self, nodes: usize, geometry: ProgramGeometry) -> Result<()> {
        let steps = geometry.stepped_graphs();
        let widths = geometry.prompt_widths().len() - steps;
        let count = Self::BASE_PRIVATE_GRAPHS
            .saturating_add(u64::from(geometry.verification > 1))
            .saturating_add((widths as u64).saturating_mul(Self::PROMPT_GRAPHS_PER_WIDTH));
        self.add_graphs(count, nodes)?;
        self.extra = add(self.extra, Self::stepped_bytes(nodes, steps)?)?;
        Ok(())
    }

    fn total(self) -> Result<u64> {
        add(self.base, self.extra.min(Self::OVERHEAD_CAP))
    }

    /// Estimate pooled CUDA graph driver storage alongside tensor quotes so initial pool planning
    /// lands inside the serving envelope even with wide (`64`-slot) pools and MTP draft homes.
    pub(super) fn pooled(
        profile: &DeviceProfile,
        graph_nodes: usize,
        width: usize,
        narrow_count: usize,
        has_draft: bool,
    ) -> Result<u64> {
        let mut headroom = Self::new(profile);
        let graphs = Self::BASE_POOLED_GRAPHS.saturating_add(narrow_count as u64);
        headroom.add_graphs(graphs, graph_nodes)?;
        if has_draft {
            headroom.add_fixed_graphs(graphs)?;
            headroom.add_draft_homes(width)?;
        }
        headroom.total()
    }

    /// Pooled CUDA graph driver headroom plus stepped prompt graphs for the prompt worker.
    pub(super) fn pooled_with_steps(
        profile: &DeviceProfile,
        graph_nodes: usize,
        width: usize,
        narrow_count: usize,
        has_draft: bool,
        steps: usize,
    ) -> Result<u64> {
        let base = Self::pooled(profile, graph_nodes, width, narrow_count, has_draft)?;
        add(base, Self::stepped_bytes(graph_nodes, steps)?)
    }

    /// Estimate private sequence CUDA graph driver storage alongside tensor quotes so admission
    /// prices the captured decode, optional verification, and prompt graphs within the same cap as
    /// [`Self::pooled`].
    pub(super) fn private(
        profile: &DeviceProfile,
        target_nodes: usize,
        draft_nodes: Option<usize>,
        target: ProgramGeometry,
        draft: Option<ProgramGeometry>,
    ) -> Result<u64> {
        let mut headroom = Self::new(profile);
        headroom.add_program(target_nodes, target)?;
        if let (Some(nodes), Some(geometry)) = (draft_nodes, draft) {
            headroom.add_program(nodes, geometry)?;
        }
        headroom.total()
    }
}

/// Exact storage price for one immutable program geometry.
#[derive(Clone, Copy, Default)]
pub(super) struct SequencePrice {
    pub(super) fixed: u64,
    pub(super) per_token: u64,
    /// KV bytes of one page, in the unit the page ledger and the pool quote use. KV is priced by
    /// whole pages, as the block tables address it.
    pub(super) per_page: u64,
}

impl SequencePrice {
    pub(super) fn at(self, capacity: u64) -> Result<u64> {
        let block = u64::try_from(KV_BLOCK_TOKENS).map_err(|_| Error::invalid("KV block size"))?;
        let pages = capacity.div_ceil(block);
        add(
            add(self.fixed, mul(self.per_token, capacity)?)?,
            mul(self.per_page, pages)?,
        )
    }

    pub(super) fn combine(self, other: Self) -> Result<Self> {
        Ok(Self {
            fixed: add(self.fixed, other.fixed)?,
            per_token: add(self.per_token, other.per_token)?,
            per_page: add(self.per_page, other.per_page)?,
        })
    }
}

/// Four bounded, successful prices: private/shared verification × full/other readout.
pub(super) struct SequencePrices([[OnceLock<SequencePrice>; 2]; 2]);

impl Default for SequencePrices {
    fn default() -> Self {
        Self(from_fn(|_| from_fn(|_| OnceLock::new())))
    }
}

/// Immutable component quote captured before a pooled serving plan allocates device storage.
#[derive(Clone, Copy, Debug, serde::Serialize)]
pub struct PooledServingQuote {
    pub width: usize,
    pub capacity: usize,
    pub kv_tokens: usize,
    pub prompt_width: usize,
    pub target_pool: PoolStorage,
    pub target_pool_bytes: u64,
    pub draft_pool_bytes: u64,
    pub target_worker_bytes: u64,
    pub draft_worker_bytes: u64,
    pub target_homes_bytes: u64,
    pub draft_homes_bytes: u64,
    pub graph_headroom_bytes: u64,
    pub total_bytes: u64,
}

impl LoadedModel {
    pub(super) fn validate_capacity(&self, capacity: usize) -> Result<usize> {
        for_model(capacity, self.model.max_sequence)
    }

    /// Upper bound for known tensor storage plus 256 MiB of graph/allocator headroom.
    /// This is admission accounting, not a measurement of CUDA driver allocations.
    ///
    /// `private_verification` prices the rollback snapshots and batch workspaces of a
    /// sequence-owned verification graph. A sequence that will speculate through the shared
    /// slot pool omits it unless prefill needs the private batch as its fallback graph.
    /// # Errors
    /// Rejects invalid capacity or arithmetic overflow before any device allocation.
    pub fn sequence_budget(
        &self,
        capacity: usize,
        readout: OutputReadout,
        private_verification: bool,
    ) -> Result<u64> {
        let capacity = self.validate_capacity(capacity)? as u64;
        // Graph geometry is immutable after load; only KV and full-history storage grow
        // with capacity. Keep one exact affine price per readout/verification geometry.
        let cached = &self.sequence_prices.0[usize::from(private_verification)]
            [usize::from(readout == OutputReadout::Full)];
        let price = if let Some(price) = cached.get() {
            *price
        } else {
            let price = self.sequence_price(readout, private_verification)?;
            // Concurrent first quotes can calculate the same immutable price.
            let _ = cached.set(price);
            price
        };
        price.at(capacity)
    }

    fn sequence_price(
        &self,
        readout: OutputReadout,
        private_verification: bool,
    ) -> Result<SequencePrice> {
        let hidden = self.model.hidden_size;
        let vocabulary = self.model.vocab_size;
        let profile = self.device().profile()?;
        let target_geometry = ProgramGeometry::new(&self.weights, private_verification);
        let draft_geometry = self
            .draft
            .as_ref()
            .map(|draft| ProgramGeometry::new(&draft.weights, true));
        let mut price = SequencePrice {
            fixed: GraphHeadroom::private(
                profile,
                self.graph.nodes.len(),
                self.draft.as_ref().map(|draft| draft.graph.nodes.len()),
                target_geometry,
                draft_geometry,
            )?,
            per_token: DeviceProgram::identity_table_per_token_bytes(),
            per_page: 0,
        };
        price = price.combine(program_price(
            &self.state_recipe,
            &self.graph,
            &self.weights,
            (hidden, vocabulary),
            readout,
            target_geometry,
            profile,
        )?)?;
        if let (Some(draft), Some(geometry)) = (&self.draft, draft_geometry) {
            // Draft priming retains a prefill arena, always captures private verification, and
            // allocates its own identity block table.
            price.per_token = add(
                price.per_token,
                DeviceProgram::identity_table_per_token_bytes(),
            )?;
            price = price.combine(program_price(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (hidden, vocabulary),
                readout,
                geometry,
                profile,
            )?)?;
        }
        Ok(price)
    }

    /// Device bytes of the prompt scratch the target and draft programs share across all of
    /// their sequences. Charged once against the state budget, never per sequence.
    /// # Errors
    /// Rejects arithmetic overflow.
    pub fn shared_scratch_bytes(&self) -> Result<u64> {
        if self.is_encoder() {
            return Ok(0);
        }
        let profile = self.device().profile()?;
        shared_scratch_bytes(&self.graph, &self.weights, self.draft.as_ref(), profile)
    }

    /// KV bytes one block of `KV_BLOCK_TOKENS` positions occupies across every attention
    /// state of the target graph, fp8-packed where the checkpoint carries scales. This is
    /// the physical page price the slot pool's block accounting reports to the engine; the
    /// recurrent state does not grow with tokens and is priced by admission, not per block.
    /// # Errors
    /// Rejects a malformed KV shape or arithmetic overflow.
    pub fn kv_block_bytes(&self) -> Result<u64> {
        if self.is_encoder() {
            return Ok(0);
        }
        self.state_recipe.kv_block_bytes()
    }

    /// The target's compiled physical state recipe.
    #[must_use]
    pub(crate) const fn state_recipe(&self) -> &StateRecipe {
        &self.state_recipe
    }
}

/// Device bytes of shared prompt scratch across the target and any attached MTP draft program.
pub(super) fn shared_scratch_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    draft: Option<&super::Draft>,
    profile: &DeviceProfile,
) -> Result<u64> {
    let mut bytes = prompt_scratch::required_bytes(
        graph,
        weights,
        None,
        ProgramGeometry::new(weights, true),
        profile,
    )?;
    if let Some(draft) = draft {
        bytes = add(
            bytes,
            prompt_scratch::required_bytes(
                &draft.graph,
                &draft.weights,
                None,
                ProgramGeometry::new(&draft.weights, true),
                profile,
            )?,
        )?;
    }
    Ok(bytes)
}

/// Joint quote for the pooled target, draft, prompt worker and resident slot homes.
/// The shared scratch is charged at the worker's geometry, rather than the private
/// sequence's maximum prompt width. No graph is captured while evaluating a plan.
impl LoadedModel {
    pub(crate) fn pooled_serving_quote(
        &self,
        width: usize,
        capacity: usize,
        kv_tokens: usize,
        prompt_width: usize,
    ) -> Result<PooledServingQuote> {
        let capacity = self.validate_capacity(capacity)?;
        let profile = self.device.profile()?;
        let hidden = self.model.hidden_size;
        let vocabulary = self.model.vocab_size;
        let verify = self.speculation_width().max(1);
        let ragged = self
            .ragged_pool_prompt_width(prompt_width)
            .map(|rows| (vocabulary, rows));
        let target_pool = SlotPool::required_bytes(
            &self.state_recipe,
            &self.graph,
            &self.weights,
            (width, capacity, kv_tokens),
            (
                verify,
                self.self_draft
                    .as_ref()
                    .map(|draft| draft.weights().tree_budget),
            ),
            (hidden, ragged),
            profile,
        )?;
        let target_pool_bytes = target_pool.total()?;
        let target_homes_bytes = DeviceProgram::target_slot_homes_bytes(
            &self.graph,
            &self.weights,
            (capacity, hidden, vocabulary),
            width,
            profile,
        )?;
        let target_worker_bytes = DeviceProgram::worker_storage_bytes(
            &self.state_recipe,
            &self.graph,
            &self.weights,
            (capacity, hidden, vocabulary),
            (prompt_width, kv_tokens),
            profile,
        )?;
        let (draft_pool_bytes, draft_homes_bytes, draft_worker_bytes) = self.draft_quote_bytes(
            (width, capacity, kv_tokens),
            (hidden, vocabulary, prompt_width),
            verify,
            profile,
        )?;
        let narrow_count = narrow_widths(&self.graph, width, verify).len();
        let steps = ProgramGeometry::worker(&self.weights, prompt_width).stepped_graphs();
        let graph_headroom_bytes = GraphHeadroom::pooled_with_steps(
            profile,
            self.graph.nodes.len(),
            width,
            narrow_count,
            self.draft.is_some(),
            steps,
        )?;
        // Captures and allocator metadata are not tensor storage.
        let total_bytes = [
            target_homes_bytes,
            target_worker_bytes,
            draft_pool_bytes,
            draft_homes_bytes,
            draft_worker_bytes,
            graph_headroom_bytes,
        ]
        .into_iter()
        .try_fold(target_pool_bytes, add)?;
        Ok(PooledServingQuote {
            width,
            capacity,
            kv_tokens,
            prompt_width,
            target_pool,
            target_pool_bytes,
            draft_pool_bytes,
            target_worker_bytes,
            draft_worker_bytes,
            target_homes_bytes,
            draft_homes_bytes,
            graph_headroom_bytes,
            total_bytes,
        })
    }

    fn draft_quote_bytes(
        &self,
        (width, capacity, kv_tokens): (usize, usize, usize),
        (hidden, vocabulary, prompt_width): (usize, usize, usize),
        verify: usize,
        profile: &DeviceProfile,
    ) -> Result<(u64, u64, u64)> {
        let (pool_bytes, homes_bytes, worker_bytes) = if let Some(draft) = &self.draft {
            // The draft pages its KV from a ledger as large as the target's.
            let pool = SlotPool::required_bytes(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (width, capacity, kv_tokens),
                (1, None),
                (hidden, None),
                profile,
            )?
            .total()?;
            let homes = DeviceProgram::draft_slot_homes_bytes(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (hidden, vocabulary),
                width,
                profile,
            )?;
            let worker = DeviceProgram::worker_storage_bytes(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (capacity, hidden, vocabulary),
                (prompt_width, kv_tokens),
                profile,
            )?;
            (pool, homes, worker)
        } else {
            (0, 0, 0)
        };
        let draft_bytes = self.draft_pool_bytes(width, verify, profile)?;
        Ok((add(pool_bytes, draft_bytes)?, homes_bytes, worker_bytes))
    }

    /// Prompt width for quoting the pool's unified ragged batch program, or `None` when
    /// model-level features (speculation, PLE, sparse attention) exclude ragged capture.
    const fn ragged_pool_prompt_width(&self, prompt_width: usize) -> Option<usize> {
        if self.draft.is_some()
            || self.block_draft.is_some()
            || self.self_draft.is_some()
            || self.has_ple()
            || self.sparse_attention_budget().is_some()
        {
            None
        } else {
            Some(prompt_width)
        }
    }

    /// Draft proposal/ingestion pairs at the exact target graph widths.
    fn draft_pool_bytes(
        &self,
        width: usize,
        verify: usize,
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let Some(draft) = &self.draft_quote else {
            return Ok(0);
        };
        let multiprocessors = usize::try_from(profile.multiprocessors)
            .map_err(|_| Error::invalid("draft multiprocessor count"))?;
        narrow_widths(&self.graph, width, verify)
            .into_iter()
            .chain([width])
            .try_fold(0, |bytes, slots| {
                add(bytes, draft.pooled_bytes(slots, multiprocessors)?)
            })
    }

    /// Fund physical KV pages from the remaining whole-serving budget. Logical slot
    /// capacity stays unchanged; admission leases pages for each request's actual capacity.
    pub(crate) fn funded_pooled_serving(
        &self,
        width: usize,
        capacity: usize,
        maximum_kv_tokens: usize,
        request_tokens: usize,
        prompt_width: usize,
        envelope: u64,
    ) -> Result<Option<PooledServingQuote>> {
        let padded = self.validate_capacity(capacity)?;
        let arena_limit = self.device.profile()?.arena_budget_bytes();
        funded_pooled_serving_with(
            (width, capacity, padded),
            (maximum_kv_tokens, request_tokens, prompt_width),
            (envelope, arena_limit),
            |kv_tokens| self.pooled_serving_quote(width, capacity, kv_tokens, prompt_width),
        )
    }

    /// Physical scratch a new private program still needs, beyond its affine state quote.
    /// This matters when a narrower pooled worker has not allocated the private prompt width.
    pub(crate) fn pending_prompt_scratch_bytes(&self, private: bool) -> Result<u64> {
        if self.is_encoder() {
            return Ok(0);
        }
        let profile = self.device.profile()?;
        let mut bytes = prompt_scratch::required_bytes(
            &self.graph,
            &self.weights,
            Some(&self.prompt_scratch),
            ProgramGeometry::new(&self.weights, private),
            profile,
        )?;
        if let Some(draft) = &self.draft {
            bytes = add(
                bytes,
                prompt_scratch::required_bytes(
                    &draft.graph,
                    &draft.weights,
                    Some(&draft.prompt_scratch),
                    ProgramGeometry::new(&draft.weights, true),
                    profile,
                )?,
            )?;
        }
        Ok(bytes)
    }

    pub(crate) const fn pooled_prompt_width(&self) -> usize {
        self.weights.prefill_width
    }
}

/// Every slot holds one prompt chunk of `prompt_width` rows: a pool wider than its pages can
/// feed adds only recurrent state, which crowds out the KV the narrower pool would page. A known
/// request demand funds its page-rounded length per slot instead when longer, never half a
/// bucket. Nothing funds a whole context: a sequence leases pages as it reaches them and waits
/// when none are free, and one longer than the pool's pages never joins it
/// ([`SlotPool::admits`]).
pub(super) fn minimum_kv_tokens(
    width: usize,
    capacity: usize,
    (request_tokens, prompt_width): (usize, usize),
) -> Result<usize> {
    if request_tokens > capacity {
        return Err(Error::invalid("request KV exceeds pooled capacity"));
    }
    request_tokens
        .max(prompt_width.min(capacity))
        .div_ceil(KV_BLOCK_TOKENS)
        .max(1)
        .checked_mul(KV_BLOCK_TOKENS)
        .and_then(|tokens| tokens.checked_mul(width))
        .ok_or_else(|| Error::invalid("pooled request KV overflow"))
}

/// Check that a zero-KV pooled serving quote fits within both the VRAM envelope and the device
/// activation arena budget.
pub(super) const fn base_pool_fits(
    quote: &PooledServingQuote,
    envelope: u64,
    arena_limit: u64,
) -> bool {
    quote.total_bytes < envelope && quote.target_pool.arena <= arena_limit
}

/// Allocate whole physical pages after fixed programs, honoring real request demand.
pub(super) fn funded_kv_tokens(
    minimum: usize,
    maximum: usize,
    block_bytes: u64,
    fixed: u64,
    envelope: u64,
) -> Option<usize> {
    if block_bytes == 0 || fixed >= envelope {
        return None;
    }
    let pages = (envelope - fixed) / block_bytes;
    let tokens = usize::try_from(pages)
        .unwrap_or(usize::MAX)
        .min(maximum / KV_BLOCK_TOKENS)
        * KV_BLOCK_TOKENS;
    (tokens >= minimum).then_some(tokens)
}

/// Fund KV pages over piecewise-affine pooled serving quotes.
///
/// The quote changes per-page slope only at `padded` (where prompt-worker attention staging stops
/// growing) and at [`SlotPool::ragged_kv_knees`] (where ragged page-count tables and NVFP4 KV
/// staging begin growing with physical pool pages). Evaluating each affine piece in ascending
/// order prices every page at its exact rate without overshooting `envelope`.
pub(super) fn funded_pooled_serving_with(
    (width, capacity, padded): (usize, usize, usize),
    (maximum_kv_tokens, request_tokens, prompt_width): (usize, usize, usize),
    (envelope, arena_limit): (u64, u64),
    quote_at: impl Fn(usize) -> Result<PooledServingQuote>,
) -> Result<Option<PooledServingQuote>> {
    let maximum_kv_tokens = maximum_kv_tokens / KV_BLOCK_TOKENS * KV_BLOCK_TOKENS;
    let minimum = minimum_kv_tokens(width, capacity, (request_tokens, prompt_width))?;
    if maximum_kv_tokens < minimum {
        return Ok(None);
    }
    let knee = padded.min(maximum_kv_tokens) / KV_BLOCK_TOKENS * KV_BLOCK_TOKENS;
    let [ragged_min_knee, ragged_default_knee] =
        SlotPool::ragged_kv_knees(width, maximum_kv_tokens);
    let mut ends = [
        ragged_min_knee,
        ragged_default_knee,
        knee,
        maximum_kv_tokens,
    ];
    ends.sort_unstable();
    let mut funded = 0;
    let base_quote = quote_at(0)?;
    let mut funded_bytes = base_quote.total_bytes;
    if !base_pool_fits(&base_quote, envelope, arena_limit) {
        return Ok(None);
    }
    for end in ends {
        if end <= funded {
            continue;
        }
        let end_bytes = quote_at(end)?.total_bytes;
        if end_bytes <= envelope {
            (funded, funded_bytes) = (end, end_bytes);
            continue;
        }
        let piece_pages = ((end - funded) / KV_BLOCK_TOKENS) as u64;
        let block_bytes = end_bytes.saturating_sub(funded_bytes).div_ceil(piece_pages);
        if let Some(tokens) = funded_kv_tokens(0, end - funded, block_bytes, funded_bytes, envelope)
        {
            funded += tokens;
        }
        break;
    }
    if funded < minimum {
        return Ok(None);
    }
    let quote = quote_at(funded)?;
    debug_assert!(quote.total_bytes <= envelope);
    Ok(Some(quote))
}

/// Per-program admission: activation arenas, KV pages, projection workspaces and readout staging.
pub(super) fn program_price(
    recipe: &StateRecipe,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    dimensions: (usize, usize),
    readout: OutputReadout,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<SequencePrice> {
    let (fixed, per_token) = DeviceProgram::storage_bytes(
        recipe, graph, weights, dimensions, readout, geometry, profile,
    )?;
    Ok(SequencePrice {
        fixed,
        per_token,
        per_page: recipe.kv_block_bytes()?,
    })
}

fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("CUDA state budget overflow"))
}

fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| Error::invalid("CUDA state budget overflow"))
}
