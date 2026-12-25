//! Admission accounting for allocated tensor storage, plus driver graph headroom.
use super::LoadedModel;
use crate::AttentionProfile;
use crate::constants::F32_BYTES;
use crate::constants::KV_BLOCK_TOKENS;
use crate::constants::MIB;
use crate::constants::MTP_FUSION_ROWS;
use crate::constants::NVFP4_GROUP_SIZE;
use crate::constants::PREFILL_LANES;
use crate::constants::PREFILL_SPLIT_K;
use crate::kernel_source::runtime::bf16;
use crate::mlp::ProjectionWeight;
use crate::resident::ActivationDtype;
use crate::resident::arena::ActivationArena;
use crate::resident::attention_mma::node_eligible;
use crate::resident::fusion_batch;
use crate::resident::fusion_batch::required_bytes;
use crate::resident::nvfp4_gemm::scale_tile_bytes;
use crate::resident::planning::capacity::for_model;
use crate::resident::readout::greedy::TILE_SEARCH;
use crate::resident::readout::prompt_logits;
use crate::resident::recurrent_prefill::{
    boundary_bytes, ordered_width, required_bytes as recurrent_prefill_required_bytes,
};
use crate::resident::slot_batch::SlotPool;
use crate::resident::slot_batch::narrow_widths;
use crate::resident::sparse_scratch_bytes;
use crate::resident::spec_profile;
use crate::{
    device::DeviceProfile,
    resident::{ProgramGeometry, ProgramWeights},
};
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::QSA_RAW_RING_SLOTS;
use infer_cuda_kernels::contract::VERIFY_LANES;
use infer_cuda_kernels::contract::catalog::{
    ATTENTION_DECODE_SPLIT_KV, ATTENTION_PREFILL_FLASHINFER_BF16, ATTENTION_PREFILL_FLASHINFER_F16,
    ATTENTION_VERIFY_GROUPED, grouped_verify_geometry,
};
use infer_ir::kernel_catalog::{KernelCell, ScratchPlan, ScratchQuote, ScratchShape};
use infer_ir::{DataflowGraph, OutputReadout, StateKind, TensorOp, TensorStorage};
use infer_ir::{
    ModelIr, StateExtent, StateMemory, StateRecipe, StateRecipeOptions, StateRegionKind,
    StorageUnit, TensorSpec,
};
use infer_kernel_api::abi::{SAMPLE_RESULT_WORDS, SampleRow};
use std::array::from_fn;
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// Stored width of a non-KV state tensor in the CUDA program.
const fn state_width(weights: &ProgramWeights, spec: &TensorSpec) -> usize {
    spec_profile(spec, weights).element_bytes()
}

/// Storage unit of an attention KV tensor in the CUDA program.
fn kv_width(weights: &ProgramWeights, spec: &TensorSpec) -> StorageUnit {
    if weights.kv_scales.contains_key(&spec.id) {
        weights.kv_element.encoding().storage_unit()
    } else {
        StorageUnit::scalar(size_of::<f32>())
    }
}

/// Compile the target recipe: graph tensors, paged KV, and the sparse-index raw ring.
///
/// CUDA owns readout, token, page-table and host-mirror storage outside the recipe, so the
/// auxiliary regions stay absent and the recipe describes only physical per-sequence state.
pub(super) fn compile_state_recipe(
    model: &ModelIr,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<StateRecipe> {
    StateRecipe::compile_with(
        model,
        graph,
        KV_BLOCK_TOKENS,
        |spec| state_width(weights, spec),
        |spec| kv_width(weights, spec),
        StateRecipeOptions {
            auxiliary: false,
            element_bytes: 0,
            probes: false,
            lease_bytes: 0,
            sparse_ring_rows: Some(QSA_RAW_RING_SLOTS),
        },
    )
}

/// Compile a state-tensor recipe for graphs quoted without a loaded model.
pub(super) fn tensor_state_recipe(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
) -> Result<StateRecipe> {
    StateRecipe::compile_tensors(
        graph,
        KV_BLOCK_TOKENS,
        1,
        |spec| state_width(weights, spec),
        |spec| kv_width(weights, spec),
        Some(QSA_RAW_RING_SLOTS),
    )
}

/// A recipe for a backend path that has no per-sequence resident state.
pub(super) fn empty_state_recipe(model: &ModelIr) -> Result<StateRecipe> {
    StateRecipe::compile_tensors(
        &DataflowGraph::default(),
        KV_BLOCK_TOKENS,
        model.max_sequence.max(1),
        |_| size_of::<f32>(),
        |_| StorageUnit::scalar(size_of::<f32>()),
        None,
    )
}

/// Bytes per F32 element in u64 budget arithmetic.
/// Envelope reserved per priced byte of multi-sequence prompt graphs. On the measured 27B pool
/// 29 MB of tensors took about 250 MB once capture, allocator and projection workspace overhead
/// counted. Without room for them `build_burst` drops the graphs and keeps the pool.
const BURST_QUOTE_MARGIN: u64 = 10;
pub(super) const F32: u64 = F32_BYTES as u64;
/// Full-history readback stages a device copy and returns a second host copy.
pub(super) const READBACK_COPIES: u64 = 2;
/// Private/shared verification crossed with full/other readout.
const PRICE_GEOMETRIES: usize = 4;

/// Conservative control words per pooled lane, covering metadata and token readout.
const POOLED_CONTROL_WORDS: usize = 16;
/// Keys, indices and invalid-value flags per greedy vocabulary tile.
const GREEDY_PARTIAL_ARRAYS: u64 = 3;
/// Token/validity pairs in both the greedy reducer and the readout owner.
const GREEDY_TOKEN_WORDS: u64 = 4;
/// Fixed CUDA driver instantiation overhead reserved per captured pooled graph.
const GRAPH_FIXED_BYTES: u64 = 2 * MIB as u64;
const KIB_BYTES: u64 = 1024;
/// Per-IR-node CUDA graph instantiation overhead reserved for pooled target graphs: captured
/// prompt graphs take about 12 KiB, and narrow decode graphs record some nodes once per lane.
const BYTES_PER_GRAPH_NODE: u64 = 16 * KIB_BYTES;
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
    let mut bytes =
        prompt_scratch_bytes(graph, weights, ProgramGeometry::new(weights, true), profile)?;
    if let Some(draft) = draft {
        bytes = add(
            bytes,
            prompt_scratch_bytes(
                &draft.graph,
                &draft.weights,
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
        let target_pool = pool_storage(
            &self.state_recipe,
            &self.graph,
            &self.weights,
            (width, capacity, kv_tokens),
            verify,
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
            let pool = pool_storage(
                &draft.state_recipe,
                &draft.graph,
                &draft.weights,
                (width, capacity, kv_tokens),
                1,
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
            external_bytes(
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
        let mut bytes = missing_prompt_scratch_bytes(
            &self.graph,
            &self.weights,
            ProgramGeometry::new(&self.weights, private),
            profile,
        )?;
        if let Some(draft) = &self.draft {
            bytes = add(
                bytes,
                missing_prompt_scratch_bytes(
                    &draft.graph,
                    &draft.weights,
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

pub(super) fn missing_prompt_scratch_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<u64> {
    let mut bytes = 0;
    let widths = geometry.prompt_widths();
    let widest = widths.first().copied().unwrap_or(0);
    for width in widths {
        if !weights.prompt_scratch.is_allocated(width)? {
            bytes = add(
                bytes,
                width_scratch_bytes(graph, weights, (width, widest), profile)?,
            )?;
        }
    }
    Ok(bytes)
}

/// Bytes of a sequence's fixed non-paged states: convolution, gated-delta, and sparse-index
/// raw-key rings, with `verify` extra verification copies of every non-sparse state.
pub(super) fn recurrent_state_bytes(recipe: &StateRecipe, verify: usize) -> Result<u64> {
    let verify = u64::try_from(verify).map_err(|_| Error::invalid("state verify overflow"))?;
    recipe
        .regions
        .iter()
        .filter_map(|region| match region.kind {
            StateRegionKind::Tensor { kind, .. } if region.memory == StateMemory::DevicePrivate => {
                Some((kind, region))
            }
            _ => None,
        })
        .try_fold(0_u64, |bytes, (kind, region)| {
            let StateExtent::Fixed(elements) = region.extent else {
                return Err(Error::invalid("recurrent state region is not fixed"));
            };
            let elements = u64::try_from(elements)
                .map_err(|_| Error::invalid("recurrent state size overflow"))?;
            let width = u64::try_from(region.element_bytes)
                .map_err(|_| Error::invalid("recurrent state size overflow"))?;
            // Verification snapshots copy every recurrent state except the sparse raw ring.
            let copies = if kind == StateKind::SparseIndex {
                1
            } else {
                verify
                    .checked_add(1)
                    .ok_or_else(|| Error::invalid("recurrent state size overflow"))?
            };
            let state_bytes = elements
                .checked_mul(width)
                .and_then(|n| n.checked_mul(copies))
                .ok_or_else(|| Error::invalid("recurrent state size overflow"))?;
            bytes
                .checked_add(state_bytes)
                .ok_or_else(|| Error::invalid("recurrent state size overflow"))
        })
}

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
        [
            self.kv,
            self.arena,
            self.rollback,
            self.attention,
            self.narrow,
            self.other,
        ]
        .into_iter()
        .try_fold(self.recurrent, add)
    }
}

pub(super) fn pool_storage(
    recipe: &StateRecipe,
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (width, capacity, kv_tokens): (usize, usize, usize),
    verify: usize,
    hidden: usize,
    profile: &DeviceProfile,
) -> Result<PoolStorage> {
    let lanes = width * verify;
    let recurrent = mul(recurrent_state_bytes(recipe, 0)?, width as u64)?;
    let mut kv = 0;
    let paged = !weights.kv_scales.is_empty();
    let sparse_tokens = if paged { kv_tokens } else { width * capacity };
    for spec in &graph.tensors {
        match spec.storage {
            TensorStorage::State {
                kind: StateKind::AttentionKv,
                ..
            } => {
                let columns = *spec
                    .shape
                    .get(1)
                    .ok_or_else(|| Error::invalid("pooled KV shape"))?
                    as u64;
                let bytes = if weights.kv_scales.contains_key(&spec.id) {
                    narrow_kv_bytes(weights, mul(columns, 2 * kv_tokens as u64)?)?
                } else {
                    mul(columns, mul((width * capacity) as u64, 2 * F32)?)?
                };
                kv = add(kv, bytes)?;
            }
            TensorStorage::State {
                kind: StateKind::SparseIndex,
                ..
            } => {
                let compress = *spec
                    .shape
                    .first()
                    .ok_or_else(|| Error::invalid("pooled sparse-index shape"))?;
                let idx_dim = *spec
                    .shape
                    .get(1)
                    .ok_or_else(|| Error::invalid("pooled sparse-index shape"))?
                    as u64;
                if compress == 0 || !KV_BLOCK_TOKENS.is_multiple_of(compress) {
                    return Err(Error::invalid("pooled sparse-index compress ratio"));
                }
                let blocks = sparse_tokens
                    .div_ceil(KV_BLOCK_TOKENS)
                    .checked_mul(KV_BLOCK_TOKENS / compress)
                    .ok_or_else(|| Error::invalid("pooled sparse-index block overflow"))?
                    as u64;
                kv = add(kv, mul(mul(blocks, idx_dim)?, size_of::<bf16>() as u64)?)?;
            }
            _ => {}
        }
    }
    let arena = add(
        ActivationArena::required_bytes_for(graph, lanes, weights.activation_dtype)? as u64,
        ActivationArena::required_bridge_bytes(graph, weights, weights.activation_dtype, lanes)?
            as u64,
    )?;
    let rollback = SlotPool::rollback_bytes(graph, weights, width, verify)?;
    let attention = SlotPool::attention_bytes(graph, weights, (width, verify, capacity), profile)?;
    let vendor = SlotPool::vendor_bytes(graph, weights, width, verify);
    let mut bytes = add(SlotPool::parameter_bytes(graph, verify)?, vendor)?;
    // These widths prepare packed projection inputs; pooled verification writes directly
    // into arena rows and needs none of the private graph's pack/unpack buffers.
    bytes = add(
        bytes,
        projection_workspace(
            graph,
            weights,
            ProgramGeometry {
                verification: 0,
                prompts: [lanes, 0],
            },
        )?,
    )?;
    bytes = add(
        bytes,
        attention_scratch(graph, weights, &profile.architecture, 0)?.fixed_bytes,
    )?;
    bytes = add(bytes, required_bytes(weights, lanes, profile))?;
    bytes = add(bytes, pool_external_bytes(weights, hidden, lanes)?)?;
    // A block table per slot, plus scalar and per-lane control words.
    let controls = width * capacity.div_ceil(KV_BLOCK_TOKENS) + (1 + lanes) * POOLED_CONTROL_WORDS;
    bytes = add(bytes, mul(controls as u64, F32)?)?;
    bytes = add(bytes, token_readout_bytes(graph, lanes)?)?;
    bytes = add(bytes, sample_readout_bytes(lanes)?)?;
    // Narrow graphs alias pool state but retain independent arenas, commit staging,
    // parameters, quantization buffers and control tensors at every captured width.
    let mut narrow = 0;
    for slots in narrow_widths(graph, width, verify) {
        narrow = add(
            narrow,
            narrow_graph_bytes(graph, weights, slots, verify, profile)?,
        )?;
    }
    Ok(PoolStorage {
        recurrent,
        kv,
        arena,
        rollback,
        attention,
        narrow,
        other: bytes,
    })
}

/// F32 rows of the pool's external hidden staging: one per lane (more for an MTP fusion) plus one.
fn pool_external_bytes(weights: &ProgramWeights, hidden: usize, lanes: usize) -> Result<u64> {
    let external_rows = 1 + lanes as u64
        * if weights.fusion.is_some() {
            MTP_FUSION_ROWS
        } else {
            1
        };
    mul(mul(hidden as u64, external_rows)?, F32)
}

fn narrow_graph_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    slots: usize,
    verify: usize,
    profile: &DeviceProfile,
) -> Result<u64> {
    let lanes = slots
        .checked_mul(verify)
        .ok_or_else(|| Error::invalid("narrow graph lanes"))?;
    let mut bytes = add(
        ActivationArena::required_bytes_for(graph, lanes, weights.activation_dtype)? as u64,
        ActivationArena::required_bridge_bytes(graph, weights, weights.activation_dtype, lanes)?
            as u64,
    )?;
    bytes = add(
        bytes,
        SlotPool::narrow_rollback_bytes(graph, weights, slots, verify)?,
    )?;
    bytes = add(bytes, SlotPool::parameter_bytes(graph, verify)?)?;
    bytes = add(bytes, SlotPool::vendor_bytes(graph, weights, slots, verify))?;
    bytes = add(
        bytes,
        projection_workspace(
            graph,
            weights,
            ProgramGeometry {
                verification: 0,
                prompts: [lanes, 0],
            },
        )?,
    )?;
    bytes = add(bytes, required_bytes(weights, lanes, profile))?;
    bytes = add(bytes, token_readout_bytes(graph, lanes)?)?;
    bytes = add(bytes, sample_readout_bytes(lanes)?)?;
    add(
        bytes,
        mul((1 + lanes) as u64, POOLED_CONTROL_WORDS as u64 * F32)?,
    )
}

/// Device sampling's parameter block and `(token, status)` results per sampled lane, each with
/// its pinned host copy.
fn sample_readout_bytes(lanes: usize) -> Result<u64> {
    let words = add(SampleRow::WORDS as u64, u64::from(SAMPLE_RESULT_WORDS))?;
    mul(mul(mul(lanes as u64, words)?, F32)?, READBACK_COPIES)
}

/// Greedy reduction retains three partial arrays plus its own and the readout's token pairs.
fn token_readout_bytes(graph: &DataflowGraph, lanes: usize) -> Result<u64> {
    let vocabulary = graph
        .logits
        .and_then(|id| graph.tensors.iter().find(|tensor| tensor.id == id))
        .map(TensorSpec::elements)
        .transpose()?
        .unwrap_or(0);
    let smallest = TILE_SEARCH
        .iter()
        .copied()
        .min()
        .ok_or_else(|| Error::invariant("empty greedy tile catalog"))?;
    let partials = mul(vocabulary.div_ceil(smallest) as u64, GREEDY_PARTIAL_ARRAYS)?;
    mul(mul(lanes as u64, add(partials, GREEDY_TOKEN_WORDS)?)?, F32)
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
    // The worker reads and writes its pool's shared paged caches instead of owning KV or
    // sparse-index key pools.
    let shared_kv = !weights.kv_scales.is_empty();
    let shared = graph.tensors.iter().try_fold(0, |sum, spec| {
        if weights.kv_scales.contains_key(&spec.id) {
            let columns = *spec
                .shape
                .get(1)
                .ok_or_else(|| Error::invalid("shared worker KV shape"))?
                as u64;
            return add(
                sum,
                narrow_kv_bytes(weights, mul(columns, 2 * capacity as u64)?)?,
            );
        }
        if shared_kv
            && matches!(
                spec.storage,
                TensorStorage::State {
                    kind: StateKind::SparseIndex,
                    ..
                }
            )
        {
            let compress = *spec
                .shape
                .first()
                .ok_or_else(|| Error::invalid("shared worker sparse shape"))?;
            let idx_dim = *spec
                .shape
                .get(1)
                .ok_or_else(|| Error::invalid("shared worker sparse shape"))?
                as u64;
            let blocks = capacity
                .div_ceil(KV_BLOCK_TOKENS)
                .checked_mul(KV_BLOCK_TOKENS / compress.max(1))
                .ok_or_else(|| Error::invalid("shared worker sparse overflow"))?
                as u64;
            return add(sum, mul(mul(blocks, idx_dim)?, size_of::<bf16>() as u64)?);
        }
        Ok(sum)
    })?;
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
        prompt_scratch_bytes(graph, weights, geometry, profile)?,
    )
}

/// Exact device bytes of `elements` values of the program's narrow (scaled) KV states.
fn narrow_kv_bytes(weights: &ProgramWeights, elements: u64) -> Result<u64> {
    usize::try_from(elements)
        .ok()
        .and_then(|elements| {
            weights
                .kv_element
                .encoding()
                .storage_unit()
                .bytes_of(elements)
        })
        .and_then(|bytes| u64::try_from(bytes).ok())
        .ok_or_else(|| Error::invalid("narrow KV size splits a storage block or overflows"))
}

/// One KV block's bytes over the graph's attention and sparse-index states: `columns` per
/// position (keys and values) plus `(KV_BLOCK_TOKENS / compress_ratio) * idx_dim` BF16 pooled
/// index keys per sparse layer.
pub fn kv_block_bytes(graph: &DataflowGraph, weights: &ProgramWeights) -> Result<u64> {
    tensor_state_recipe(graph, weights)?.kv_block_bytes()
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
    let scratch = attention_scratch(graph, weights, &profile.architecture, max_prompt)?;
    bytes = add(bytes, scratch.fixed_bytes)?;
    bytes = add(
        bytes,
        sparse_scratch_bytes(graph, max_prompt, profile)? as u64,
    )?;
    per_token = add(per_token, scratch.per_token_bytes)?;
    // Activations live in a reuse arena sized by the peak live set, not by the sum of every
    // tensor in the graph; charge what the arena will actually allocate. Prompt arenas and the
    // rest of the prompt scratch are shared by every sequence ([`prompt_scratch_bytes`]).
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
    bytes = add(bytes, projection_workspace(graph, weights, geometry)?)?;
    bytes = add(bytes, external_bytes(weights, hidden, geometry, profile)?)?;
    bytes = add(bytes, media_feature_bytes(graph, hidden, geometry)?)?;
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
/// Split-KV scratch is shared by sequential attention nodes with the same geometry.
/// Charge the supported upper bound (16 partitions), independent of device tuning.
/// External hidden rows for every lane; fused draft programs also retain embedding and two
/// normalized rows per lane, except where batched prompt fusion covers the prompt graph and only
/// decode and verification lanes keep their own.
/// Prompt-graph scratch one program allocates once and shares across its sequences
/// (`resident::planning::prompt_scratch`): per prompt width, the arena with its one logits row
/// (`prompt_logits`), the chunked recurrent workspace and the fusion workspace.
pub(super) fn prompt_scratch_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<u64> {
    let mut bytes = 0;
    let widths = geometry.prompt_widths();
    let widest = widths.first().copied().unwrap_or(0);
    for width in widths {
        bytes = add(
            bytes,
            width_scratch_bytes(graph, weights, (width, widest), profile)?,
        )?;
    }
    Ok(bytes)
}

/// Scratch one prompt width allocates. Only the widest owns its arena, logits row, split
/// partials and fusion rows; narrower rungs view them, and its recurrent workspace too when both
/// widths run the recurrence in whole chunks.
fn width_scratch_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    (width, widest): (usize, usize),
    profile: &DeviceProfile,
) -> Result<u64> {
    if width != widest && ordered_width(width) && ordered_width(widest) {
        return Ok(0);
    }
    let mut bytes = recurrent_prefill_required_bytes(graph, weights, width)?;
    if width == widest {
        let arena = prompt_logits::required_bytes(graph, weights, width)?;
        bytes = add(
            bytes,
            u64::try_from(arena).map_err(|_| Error::invalid("activation budget"))?,
        )?;
        bytes = add(bytes, required_bytes(weights, width, profile))?;
        bytes = add(bytes, prompt_partials_bytes(graph, weights, width)?)?;
        bytes = add(bytes, boundary_bytes(graph, weights, width)?)?;
        bytes = add(bytes, readout_copy_bytes(graph, weights, width)?)?;
    }
    Ok(bytes)
}

/// F32 copies of the hidden and feature rows a BF16 prompt arena widens for its readers.
fn readout_copy_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    width: usize,
) -> Result<u64> {
    if weights.activation_dtype != ActivationDtype::Bf16 {
        return Ok(0);
    }
    let mut elements = 0;
    for id in [graph.hidden, graph.features].into_iter().flatten() {
        let tensor = graph
            .tensors
            .iter()
            .find(|tensor| tensor.id == id)
            .ok_or_else(|| Error::invalid("prompt readout tensor"))?;
        elements = add(elements, tensor.elements()? as u64)?;
    }
    mul(mul(elements, width as u64)?, F32)
}

/// Split-K partial rows for every FP4 prompt projection at `width`, allocated once by the
/// shared prompt scratch and reused by every sequence.
fn prompt_partials_bytes(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    width: usize,
) -> Result<u64> {
    let sizes = graph
        .tensors
        .iter()
        .map(|tensor| Ok((tensor.id, tensor.elements()? as u64)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut partials = BTreeSet::new();
    let mut bytes = 0;
    for node in &graph.nodes {
        if node.op != TensorOp::Linear
            || weights.input_scales.contains_key(&node.inputs[1])
            || !weights
                .projections
                .get(&node.inputs[1])
                .is_some_and(ProjectionWeight::is_nvfp4)
        {
            continue;
        }
        let rows = *sizes
            .get(&node.outputs[0])
            .ok_or_else(|| Error::invalid("prefill linear output"))?;
        if partials.insert(rows) {
            bytes = add(bytes, mul(rows, (PREFILL_SPLIT_K * width) as u64 * F32)?)?;
        }
    }
    Ok(bytes)
}

/// The program's media feature store: one row per feature level and lane of its widest prompt.
fn media_feature_bytes(
    graph: &DataflowGraph,
    hidden: usize,
    geometry: ProgramGeometry,
) -> Result<u64> {
    let lanes = geometry.prompts.into_iter().max().unwrap_or(0) as u64;
    mul(
        mul(mul(graph.media_features() as u64, lanes)?, hidden as u64)?,
        F32,
    )
}

pub(super) fn external_bytes(
    weights: &ProgramWeights,
    hidden: usize,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<u64> {
    let width = geometry.widths().into_iter().max().unwrap_or(1) as u64;
    let external_lanes = 1 + width;
    let fused_lanes = if weights.fusion.is_none() {
        0
    } else if fusion_batch::batched(weights, weights.prefill_width, profile) {
        1 + (weights.batch_width.max(1) as u64).min(width)
    } else {
        external_lanes
    };
    let rows = external_lanes + fused_lanes * (MTP_FUSION_ROWS - 1);
    mul(mul(hidden as u64, rows)?, F32)
}

/// Scratch the attention cells of `graph` allocate, priced from the cells' declared formulas.
///
/// Every dense node runs split decode and, where the grouped verification accepts its heads,
/// keeps verification partials beside it; a node the `FlashInfer` prefill takes at
/// `prompt_lanes` shares the program's staging. Both prefill arithmetics declare the same
/// staging, and a program allocates one of them.
fn attention_scratch(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    architecture: &str,
    prompt_lanes: usize,
) -> Result<ScratchQuote> {
    let prefill: &KernelCell = match weights.attention_profile {
        AttentionProfile::Fp16 if weights.fusion.is_none() => &ATTENTION_PREFILL_FLASHINFER_F16,
        _ => &ATTENTION_PREFILL_FLASHINFER_BF16,
    };
    let draft = weights.fusion.is_some();
    let mut plan = ScratchPlan::default();
    for node in &graph.nodes {
        let TensorOp::Attention {
            query_heads,
            kv_heads,
            head_dim,
            sparse: None,
            ..
        } = node.op
        else {
            continue;
        };
        let shape = |lanes| ScratchShape {
            query_heads,
            kv_heads,
            head_dim,
            lanes,
        };
        plan.add(&ATTENTION_DECODE_SPLIT_KV, shape(1))?;
        if ATTENTION_VERIFY_GROUPED
            .geometry()
            .accepts(&grouped_verify_geometry(query_heads, kv_heads, head_dim))
        {
            plan.add(&ATTENTION_VERIFY_GROUPED, shape(VERIFY_LANES))?;
        }
        if node_eligible(architecture, node, weights, draft, prompt_lanes) {
            plan.add(prefill, shape(prompt_lanes))?;
        }
    }
    plan.quote()
}

/// Projection buffers are shared by geometry; prefill views use the activation arena.
pub(super) fn projection_workspace(
    graph: &DataflowGraph,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
) -> Result<u64> {
    let sizes = graph
        .tensors
        .iter()
        .map(|t| Ok((t.id, t.elements()? as u64)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut verification = BTreeSet::new();
    let mut partials = BTreeSet::new();
    let mut quantized = BTreeSet::new();
    let mut fp8_quantized = BTreeSet::new();
    let quantized_rows = geometry
        .widths()
        .into_iter()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .sum::<usize>() as u64;
    let mut bytes = 0;
    for node in &graph.nodes {
        if node.op != TensorOp::Linear {
            continue;
        }
        let columns = *sizes
            .get(&node.inputs[0])
            .ok_or_else(|| Error::invariant("projection input budget"))?;
        let rows = *sizes
            .get(&node.outputs[0])
            .ok_or_else(|| Error::invariant("projection output budget"))?;
        if weights.fp8_inputs.contains(&node.inputs[1]) && fp8_quantized.insert(columns) {
            bytes = add(bytes, mul(columns + F32, quantized_rows)?)?;
        }
        if weights.input_scales.contains_key(&node.inputs[1]) && quantized.insert(columns) {
            // Two FP4 values per byte, plus one E4M3 scale per block of 16.
            bytes = add(
                bytes,
                mul(
                    columns / 2 + columns / NVFP4_GROUP_SIZE as u64,
                    quantized_rows,
                )?,
            )?;
        }
        if geometry.verification > 1 && verification.insert((rows, columns)) {
            bytes = add(
                bytes,
                mul(add(rows, columns)?, geometry.verification as u64 * F32)?,
            )?;
        }
        if geometry.prompts.contains(&PREFILL_LANES)
            && !weights.input_scales.contains_key(&node.inputs[1])
            && weights
                .projections
                .get(&node.inputs[1])
                .is_some_and(ProjectionWeight::is_nvfp4)
            && partials.insert(rows)
        {
            bytes = add(
                bytes,
                mul(rows, (PREFILL_SPLIT_K * PREFILL_LANES) as u64 * F32)?,
            )?;
        }
    }
    let widest = geometry.widths().into_iter().max().unwrap_or_default();
    add(bytes, scale_tile_bytes(graph, weights, widest)?)
}
fn mul(a: u64, b: u64) -> Result<u64> {
    a.checked_mul(b)
        .ok_or_else(|| Error::invalid("CUDA state budget overflow"))
}
fn add(a: u64, b: u64) -> Result<u64> {
    a.checked_add(b)
        .ok_or_else(|| Error::invalid("CUDA state budget overflow"))
}
