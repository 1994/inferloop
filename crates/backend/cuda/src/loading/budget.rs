//! Admission accounting for allocated tensor storage, plus driver graph headroom.
use super::LoadedModel;
use crate::constants::F32_BYTES;
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MIB;
use crate::resident::arena::ActivationArena;
use crate::resident::lane_inputs::{self, MediaFeatureStore};
use crate::resident::planning::capacity::for_model;
pub(super) use crate::resident::planning::state_recipe::{
    compile_state_recipe, empty_state_recipe, recurrent_state_bytes,
};
use crate::resident::prompt_scratch;
use crate::resident::slot_batch::PoolStorage;
use crate::resident::slot_batch::SlotPool;
use crate::resident::slot_batch::narrow_widths;
use crate::resident::states::paged_bytes;
use crate::resident::{batch_projection, nvfp4_gemm};
use crate::resident::{cell_scratch, sparse_scratch_bytes};
use crate::{
    device::DeviceProfile,
    resident::{ProgramGeometry, ProgramWeights},
};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, OutputReadout, StateRecipe};
use std::array::from_fn;
use std::sync::OnceLock;

/// Envelope reserved per priced byte of multi-sequence prompt graphs. On the measured 27B pool
/// 29 MB of tensors took about 250 MB once capture, allocator and projection workspace overhead
/// counted. Without room for them `build_burst` drops the graphs and keeps the pool.
const BURST_QUOTE_MARGIN: u64 = 10;
/// Bytes per F32 element in u64 budget arithmetic.
pub(super) const F32: u64 = F32_BYTES as u64;
/// Full-history readback stages a device copy and returns a second host copy.
pub(super) const READBACK_COPIES: u64 = 2;
/// Private/shared verification crossed with full/other readout.
const PRICE_GEOMETRIES: usize = 4;

/// Fixed CUDA driver instantiation overhead reserved per captured pooled graph.
const GRAPH_FIXED_BYTES: u64 = 2 * MIB as u64;
const KIB_BYTES: u64 = 1024;
/// Per-IR-node CUDA graph instantiation overhead reserved for pooled target graphs: captured
/// prompt graphs take about 12 KiB, and narrow decode graphs record some nodes once per lane.
const BYTES_PER_GRAPH_NODE: u64 = 20 * KIB_BYTES;
/// Measured instantiation storage per IR node of one stepped prompt graph.
const BYTES_PER_STEPPED_NODE: u64 = 12 * KIB_BYTES;
/// Per-slot draft home graph + driver instantiation slack when an MTP head is bound.
const DRAFT_HOME_GRAPH_BYTES: u64 = 8 * MIB as u64;
/// Upper cap on extra pooled CUDA graph headroom beyond base `DeviceProfile::graph_headroom_bytes`.
pub(super) const POOLED_GRAPH_OVERHEAD_CAP: u64 = 2 * 1024 * MIB as u64;
/// Fixed graphs per pooled component beyond narrow rungs (decode/verify pool + prompt worker).
const BASE_POOLED_GRAPHS: u64 = 2;
/// One decode graph per private sequence program.
const BASE_PRIVATE_GRAPHS: u64 = 1;
/// Each captured prompt width builds two CUDA graphs (`prefill` and `prefill_last`), except the
/// stepped ones.
const PROMPT_GRAPHS_PER_WIDTH: u64 = 2;
/// Identity block tables allocated per private sequence when a draft program is bound.
const IDENTITY_TABLES_WITH_DRAFT: u64 = 2;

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
pub(super) struct SequencePrices([OnceLock<SequencePrice>; PRICE_GEOMETRIES]);

impl Default for SequencePrices {
    fn default() -> Self {
        Self(from_fn(|_| OnceLock::new()))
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
        let index =
            usize::from(private_verification) * 2 + usize::from(readout == OutputReadout::Full);
        let cached = &self.sequence_prices.0[index];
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
            fixed: private_graph_headroom_bytes(
                profile,
                self.graph.nodes.len(),
                self.draft.as_ref().map(|draft| draft.graph.nodes.len()),
                target_geometry,
                draft_geometry,
            )?,
            per_token: if self.draft.is_some() {
                mul(F32, IDENTITY_TABLES_WITH_DRAFT)?
            } else {
                F32
            },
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
            // Draft priming retains a prefill arena and always captures private verification.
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
            hidden,
            profile,
        )?;
        let target_pool_bytes = target_pool.total()?;
        let target_homes_bytes = mul(
            self.target_home_bytes(hidden, vocabulary, capacity, profile)?,
            width as u64,
        )?;
        let target_worker_bytes = worker_storage_bytes(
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
        let target_worker_bytes = add(
            target_worker_bytes,
            self.burst_quote_bytes(width, verify, prompt_width)?,
        )?;
        let narrow_count = narrow_widths(&self.graph, width, verify).len();
        let graph_headroom_bytes = pooled_graph_headroom_bytes(
            profile,
            self.graph.nodes.len(),
            width,
            narrow_count,
            self.draft.is_some(),
        )?;
        let steps = ProgramGeometry::worker(&self.weights, prompt_width).stepped_graphs();
        let graph_headroom_bytes = add(
            graph_headroom_bytes,
            stepped_graph_bytes(self.graph.nodes.len(), steps)?,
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
                hidden,
                profile,
            )?
            .total()?;
            let geometry = ProgramGeometry {
                verification: 0,
                prompts: [0, 0],
            };
            let home = program_price(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (hidden, vocabulary),
                OutputReadout::Logits,
                geometry,
                profile,
            )?;
            // Slot homes alias the pool's recurrent and KV state, but own their workspaces.
            let home_fixed = home
                .fixed
                .saturating_sub(recurrent_state_bytes(&draft.state_recipe, 0)?);
            let homes = mul(home_fixed, width as u64)?;
            let worker = worker_storage_bytes(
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

    /// A target home is a state handle: arena, external row, metadata table, readback staging, and prime state.
    fn target_home_bytes(
        &self,
        hidden: usize,
        vocabulary: usize,
        capacity: usize,
        profile: &DeviceProfile,
    ) -> Result<u64> {
        let state = add(
            add(
                ActivationArena::required_bytes_for(&self.graph, 1, self.weights.activation_dtype)?
                    as u64,
                ActivationArena::required_bridge_bytes(
                    &self.graph,
                    &self.weights,
                    self.weights.activation_dtype,
                    1,
                )? as u64,
            )?,
            lane_inputs::required_bytes(
                &self.weights,
                hidden,
                ProgramGeometry {
                    verification: 0,
                    prompts: [0, 0],
                },
                profile,
            )?,
        )?;
        let table = mul(capacity as u64, F32)?;
        let readout = mul(add(hidden as u64, vocabulary as u64)?, F32)?;
        let prime_previous = mul(hidden as u64, F32)?;
        add(add(state, table)?, add(readout, prime_previous)?)
    }

    /// Multi-sequence prompt graphs cover plain text pools; see `build_burst`.
    fn burst_quote_bytes(&self, width: usize, verify: usize, prompt_width: usize) -> Result<u64> {
        if self.draft.is_some()
            || self.draft_quote.is_some()
            || verify >= 2
            || self.weights.fusion.is_some()
            || self.weights.attention_profile.is_bf16()
        {
            return Ok(0);
        }
        mul(
            self.prompt_burst_bytes(width, prompt_width)?,
            BURST_QUOTE_MARGIN,
        )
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
        // Each quote validates and pads `capacity` itself; the padded storage capacity only
        // places the knee where the prompt workers' staging stops growing.
        let padded = self.validate_capacity(capacity)?;
        let maximum_kv_tokens = maximum_kv_tokens / KV_BLOCK_TOKENS * KV_BLOCK_TOKENS;
        let minimum = minimum_kv_tokens(width, capacity, (request_tokens, prompt_width))?;
        if maximum_kv_tokens < minimum {
            return Ok(None);
        }
        // The quote is affine in KV pages on each side of one context: below it a page also
        // widens the prompt workers' attention staging, which stops at the slot capacity.
        // Fund each affine piece in turn, so a page is never priced at the other piece's rate.
        let knee = padded.min(maximum_kv_tokens) / KV_BLOCK_TOKENS * KV_BLOCK_TOKENS;
        let arena_limit = self.device.profile()?.arena_budget_bytes();
        let mut funded = 0;
        let base_quote = self.pooled_serving_quote(width, capacity, 0, prompt_width)?;
        let mut funded_bytes = base_quote.total_bytes;
        if !base_pool_fits(&base_quote, envelope, arena_limit) {
            return Ok(None);
        }
        for end in [knee, maximum_kv_tokens] {
            if end <= funded {
                continue;
            }
            let end_bytes = self
                .pooled_serving_quote(width, capacity, end, prompt_width)?
                .total_bytes;
            if end_bytes <= envelope {
                (funded, funded_bytes) = (end, end_bytes);
                continue;
            }
            let block_bytes =
                end_bytes.saturating_sub(funded_bytes) / ((end - funded) / KV_BLOCK_TOKENS) as u64;
            if let Some(tokens) =
                funded_kv_tokens(0, end - funded, block_bytes, funded_bytes, envelope)
            {
                funded += tokens;
            }
            break;
        }
        if funded < minimum {
            return Ok(None);
        }
        let quote = self.pooled_serving_quote(width, capacity, funded, prompt_width)?;
        debug_assert!(quote.total_bytes <= envelope);
        Ok(Some(quote))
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

/// Driver storage of `steps` prompt graphs between the widest and half its rows, as measured on
/// captured prompt graphs; the other graphs' estimates carry the slack.
fn stepped_graph_bytes(graph_nodes: usize, steps: usize) -> Result<u64> {
    mul(
        mul(graph_nodes as u64, BYTES_PER_STEPPED_NODE)?,
        steps as u64,
    )
}

/// Estimate pooled CUDA graph driver storage alongside tensor quotes so initial pool planning
/// lands inside the serving envelope even with wide (`64`-slot) pools and MTP draft homes.
pub(super) fn pooled_graph_headroom_bytes(
    profile: &DeviceProfile,
    graph_nodes: usize,
    width: usize,
    narrow_count: usize,
    has_draft: bool,
) -> Result<u64> {
    let base = profile.graph_headroom_bytes();
    let target_graphs = BASE_POOLED_GRAPHS.saturating_add(narrow_count as u64);
    let per_target_graph = add(
        GRAPH_FIXED_BYTES,
        mul(graph_nodes as u64, BYTES_PER_GRAPH_NODE)?,
    )?;
    let mut extra = mul(target_graphs, per_target_graph)?;
    if has_draft {
        let draft_pool_graphs = BASE_POOLED_GRAPHS.saturating_add(narrow_count as u64);
        extra = add(extra, mul(draft_pool_graphs, GRAPH_FIXED_BYTES)?)?;
        extra = add(extra, mul(width as u64, DRAFT_HOME_GRAPH_BYTES)?)?;
    }
    add(base, extra.min(POOLED_GRAPH_OVERHEAD_CAP))
}

/// Estimate private sequence CUDA graph driver storage alongside tensor quotes so admission
/// prices the captured decode, optional verification, and prompt graphs within the same cap as
/// [`pooled_graph_headroom_bytes`].
pub(super) fn private_graph_headroom_bytes(
    profile: &DeviceProfile,
    target_nodes: usize,
    draft_nodes: Option<usize>,
    target: ProgramGeometry,
    draft: Option<ProgramGeometry>,
) -> Result<u64> {
    let program_graphs = |nodes: usize, geometry: ProgramGeometry| -> Result<u64> {
        let steps = geometry.stepped_graphs();
        let widths = geometry.prompt_widths().len() - steps;
        let count = BASE_PRIVATE_GRAPHS
            .saturating_add(u64::from(geometry.verification > 1))
            .saturating_add((widths as u64).saturating_mul(PROMPT_GRAPHS_PER_WIDTH));
        let per_graph = add(GRAPH_FIXED_BYTES, mul(nodes as u64, BYTES_PER_GRAPH_NODE)?)?;
        add(mul(count, per_graph)?, stepped_graph_bytes(nodes, steps)?)
    };
    let mut extra = program_graphs(target_nodes, target)?;
    if let (Some(nodes), Some(geometry)) = (draft_nodes, draft) {
        extra = add(extra, program_graphs(nodes, geometry)?)?;
    }
    add(
        profile.graph_headroom_bytes(),
        extra.min(POOLED_GRAPH_OVERHEAD_CAP),
    )
}

/// Check that a zero-KV pooled serving quote fits within both the VRAM envelope and the device activation arena budget.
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

/// A prompt worker over its pool's `kv_tokens` shared paged positions.
pub(super) fn worker_storage_bytes(
    recipe: &StateRecipe,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (capacity, hidden, vocabulary): (usize, usize, usize),
    (prompt_width, kv_tokens): (usize, usize),
    profile: &DeviceProfile,
) -> Result<u64> {
    let geometry = ProgramGeometry::worker(weights, prompt_width);
    let price = program_price(
        recipe,
        graph,
        weights,
        (hidden, vocabulary),
        OutputReadout::Logits,
        geometry,
        profile,
    )?;
    // The worker reads and writes its pool's shared paged storage instead of owning any.
    let shared = paged_bytes(graph, weights, capacity)?;
    // Its attention staging spans only the positions those pages hold.
    let unreached = if shared > 0 {
        capacity.saturating_sub(kv_tokens)
    } else {
        0
    };
    let bytes = price
        .at(capacity as u64)?
        .saturating_sub(shared)
        .saturating_sub(mul(price.per_token, unreached as u64)?);
    add(
        bytes,
        prompt_scratch::required_bytes(graph, weights, None, geometry, profile)?,
    )
}

/// Per-program admission: activation arenas, KV pages, projection workspaces and readout staging.
pub(super) fn program_price(
    recipe: &StateRecipe,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (hidden, vocabulary): (usize, usize),
    readout: OutputReadout,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<SequencePrice> {
    let verify = geometry.verification as u64;
    let prompt = geometry.prompt_lanes() as u64;
    let lanes = geometry.arena_lanes();
    let mut bytes = 0;
    let mut per_token = 0;
    let max_prompt = geometry.prompts.into_iter().max().unwrap_or(0);
    let scratch = cell_scratch(graph, weights, &profile.architecture, max_prompt)?;
    bytes = add(bytes, scratch.fixed_bytes)?;
    bytes = add(
        bytes,
        sparse_scratch_bytes(graph, max_prompt, profile)? as u64,
    )?;
    per_token = add(per_token, scratch.per_token_bytes)?;
    // Activations live in a reuse arena sized by the peak live set, not by the sum of every
    // tensor in the graph; charge what the arena will actually allocate. Prompt arenas and the
    // rest of the prompt scratch are shared by every sequence (`resident::prompt_scratch`).
    let other_lanes = lanes - geometry.prompt_lanes();
    let other_arenas = add(
        ActivationArena::required_bytes_for(graph, other_lanes, weights.activation_dtype)? as u64,
        ActivationArena::required_bridge_bytes(
            graph,
            weights,
            weights.activation_dtype,
            other_lanes,
        )? as u64,
    )?;
    bytes = add(bytes, other_arenas)?;
    // Recurrent, conv, delta and sparse raw-ring state come from the compiled recipe;
    // verification copies each recurrent state except the sparse raw ring.
    bytes = add(bytes, recurrent_state_bytes(recipe, geometry.verification)?)?;
    let widths = geometry.widths();
    let widest = widths.iter().copied().max().unwrap_or_default();
    bytes = add(
        bytes,
        nvfp4_gemm::required_bytes(graph, weights, &widths, widest)?,
    )?;
    bytes = add(
        bytes,
        batch_projection::required_bytes(graph, geometry.verification)?,
    )?;
    bytes = add(
        bytes,
        lane_inputs::required_bytes(weights, hidden, geometry, profile)?,
    )?;
    bytes = add(
        bytes,
        MediaFeatureStore::required_bytes(graph, hidden, geometry)?,
    )?;
    // Pinned readback is allocated on demand and capped per batch (device/readback.rs), so
    // charge what a step actually stages: one decode lane, the verification batch when it is
    // private, and the last prompt lane (prompt modes read only the last logits row).
    let readout_elements = add(hidden as u64, vocabulary as u64)?;
    let readout_lanes = 1 + if verify > 1 { verify } else { 0 } + u64::from(prompt > 0);
    bytes = add(bytes, mul(mul(readout_elements, readout_lanes)?, F32)?)?;
    if readout == OutputReadout::Full {
        // Full-history CPU readback and its returned copy are included in admission.
        per_token = add(per_token, mul(hidden as u64, READBACK_COPIES * F32)?)?;
    }
    Ok(SequencePrice {
        fixed: bytes,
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
