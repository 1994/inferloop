// One shared crate serves every runtime, frontdoor and agent test target, so whatever a given
// scene does not use is dead code in that build.
#![allow(
    dead_code,
    reason = "shared test source, included once per test target"
)]

//! The declared protocol double for runtime scenes.
//!
//! Scenes that exercise admission, completion identity, checkpointing or resource ownership need
//! an engine, not a transformer. This module supplies the three declarations such a scene needs -
//! a model descriptor, the operations it lowers to, and a backend that completes work with fixed
//! outputs - so the scene can stop depending on a full CPU inference executor.
//!
//! Nothing here executes a model. `ProtocolBackend` reports a planning sample rather than a
//! device, hands out fixed outputs, and reports no timing, because a backend that runs nothing
//! has no timing to report.
use infer_core::{DeviceId, Error, ErrorCode, KernelId, ModelId, Result, StateId, map::BoundedMap};
use infer_ir::{
    BackboneKind, CapabilityRequirements, DType, DeviceCapabilities, ExecutionProgram,
    ExecutionTask, FeedForward, Head, Mixer, Modality, ModelIr, ModelOutput, Operation,
    OutputReadout, PositionSpec, PrecisionPlan, Rotary, StateKind, StateRequirement, StepPlan,
    TaskOutput, TokenBuffer,
};
use infer_model_recipes::decoder::lower;
use infer_spi::{
    BackendDescription, BackendFeature, BackendFeatures, BackendProvider, FeatureSupport,
    KernelProvider, KernelRegistration, SourceLocation,
};
use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// A small decoder descriptor: two attention layers, hidden 8, intermediate 16, vocabulary 32.
#[must_use]
pub fn model(id: ModelId) -> ModelIr {
    const HIDDEN: usize = 8;
    const LAYERS: usize = 2;
    const KV_ELEMENTS_PER_HEAD: usize = 2;
    ModelIr {
        id,
        backbone: BackboneKind::Decoder,
        vocab_size: 32,
        hidden_size: HIDDEN,
        embedding_dim: None,
        default_pooling: None,
        max_sequence: 128,
        mixers: vec![
            Mixer::Attention {
                query_heads: 1,
                kv_heads: 1,
                head_dim: HIDDEN,
                sliding_window: None,
                output_gate: false,
                qk_norm: false,
                sparse_indexer: None,
            };
            LAYERS
        ],
        feed_forward: FeedForward::Dense { intermediate: 16 },
        position: PositionSpec::Rotary(Rotary {
            rope_theta: 10_000.0,
            rotary_fraction: 1.0,
            multimodal_sections: vec![],
            interleaved: false,
        }),
        norm_epsilon: 1e-5,
        norm_weight_offset: 0.0,
        heads: vec![
            Head::LanguageModel,
            Head::Embedding,
            Head::Rank,
            Head::Decision,
        ],
        modalities: vec![Modality::Text],
        state: (0..LAYERS)
            .map(|layer| StateRequirement {
                layer,
                kind: StateKind::AttentionKv,
                dtype: DType::F32,
                elements: HIDDEN * KV_ELEMENTS_PER_HEAD,
                per_token: true,
            })
            .collect(),
        tied_embeddings: false,
        media_features: 0,
        topology: None,
        ple: None,
    }
}

/// The operations the descriptor above lowers to, declared so the engine can validate its plan.
pub struct DeclaredKernels;

const OPERATIONS: [Operation; 15] = [
    Operation::TokenEmbedding,
    Operation::RmsNorm,
    Operation::Attention,
    Operation::MatMul,
    Operation::Silu,
    Operation::Residual,
    Operation::LmHead,
    Operation::Pool,
    Operation::Rank,
    Operation::Decision,
    Operation::Split,
    Operation::Rope,
    Operation::Sigmoid,
    Operation::Multiply,
    Operation::GatedNorm,
];

impl KernelProvider for DeclaredKernels {
    fn kernels(&self) -> Vec<KernelRegistration> {
        OPERATIONS
            .into_iter()
            .enumerate()
            .map(|(index, operation)| KernelRegistration {
                backend: infer_ir::BackendKind::Cuda,
                id: KernelId::from_nonzero(
                    NonZeroU64::MIN.saturating_add(u64::try_from(index).unwrap_or(0)),
                ),
                operation,
                precision: PrecisionPlan::f32(),
                requirements: CapabilityRequirements {
                    compute_dtypes: vec![DType::F32],
                    ..CapabilityRequirements::default()
                },
                max_shape_elements: usize::MAX,
                workspace_bytes: 0,
                // Report the crate and file this module was compiled into, so a suite in another
                // crate that includes it does not claim to be the runtime's.
                source: SourceLocation {
                    crate_name: env!("CARGO_PKG_NAME").into(),
                    file: file!().into(),
                    function: "DeclaredKernels::kernels".into(),
                },
            })
            .collect()
    }
}

struct State {
    history: Vec<u32>,
    output_cursor: usize,
}

/// How the double treats the prefix boundaries submitted chunks name.
#[derive(Debug, Clone, Copy, Default)]
struct Publishing {
    /// Grow `cached_prefix` whenever a submitted chunk sets `publish_prefix`.
    promote: bool,
}

pub struct ProtocolTicket {
    owner: Arc<()>,
    outputs: Option<Vec<TaskOutput>>,
    polled: bool,
    states: Vec<StateId>,
}

/// `(chunk end, next_prefix)` per prompt task.
pub type ChunkBoundaries = Vec<(usize, Option<usize>)>;

pub struct ProtocolBackend {
    profile: Option<infer_ir::ExecutionProfileInspection>,
    description: BackendDescription,
    /// Tokens of any prompt this double already holds, so prefix reuse can attach them.
    cached_prefix: usize,
    publishing: Publishing,
    attached_prefixes: Arc<Mutex<Vec<usize>>>,
    /// Keys of every prefix lookup, in order.
    prefix_lookups: Arc<Mutex<Vec<Vec<u32>>>>,
    host_sampling_draft_depth: usize,
    media_tasks: Arc<AtomicUsize>,
    /// Sequence lengths at which a submitted chunk asked the backend to keep its prefix.
    published_prefixes: Arc<Mutex<Vec<usize>>>,
    /// `(chunk end, next_prefix)` of every prompt task submitted, in submission order.
    next_prefixes: Arc<Mutex<ChunkBoundaries>>,
    /// Sequence length after every prompt chunk, in submission order.
    chunk_ends: Arc<Mutex<Vec<usize>>>,
    media_reservations: Arc<AtomicUsize>,
    media_quotes: Arc<AtomicUsize>,
    normal_quotes: Arc<AtomicUsize>,
    quote_prices: Option<(u64, u64)>,
    states: BoundedMap<StateId, State>,
    template: ModelOutput,
    resources: infer_spi::ResourcePool,
    hidden: usize,
    capacity: usize,
    script: Vec<usize>,
    owner: Arc<()>,
    busy: BTreeSet<StateId>,
}

impl ProtocolBackend {
    /// The same double reporting `device` instead of no device.
    #[must_use]
    pub fn with_device(mut self, device: infer_ir::DeviceIdentity) -> Self {
        self.description.device = Some(device);
        self
    }
    /// Offer up to `tokens` of any prompt as an already cached prefix.
    #[must_use]
    pub const fn with_cached_prefix(mut self, tokens: usize) -> Self {
        self.cached_prefix = tokens;
        self
    }
    /// Reflect published prefixes back into `cached_prefix` so later lookups reuse them.
    #[must_use]
    pub const fn with_published_prefix_reuse(mut self) -> Self {
        self.publishing.promote = true;
        self
    }
    /// Declare that prefix snapshots can be kept inside a prompt chunk.
    #[must_use]
    pub const fn with_snapshots_inside_chunk(mut self) -> Self {
        self.description.snapshots_inside_chunk = true;
        self
    }
    /// Prefix lengths attached, in order.
    #[must_use]
    pub fn attached_prefixes(&self) -> Arc<Mutex<Vec<usize>>> {
        self.attached_prefixes.clone()
    }
    /// Keys of every prefix lookup, in order.
    #[must_use]
    pub fn prefix_lookups(&self) -> Arc<Mutex<Vec<Vec<u32>>>> {
        self.prefix_lookups.clone()
    }
    /// Sequences currently reserved.
    #[must_use]
    pub const fn reserved_states(&self) -> usize {
        self.states.len()
    }
    /// The same double reporting `profile` from an execution-profile query.
    #[must_use]
    pub fn with_profile(mut self, profile: infer_ir::ExecutionProfileInspection) -> Self {
        self.profile = Some(profile);
        self
    }
    /// # Errors
    /// Returns an invalid-input error when the configured request bound cannot be reserved.
    pub fn new(requests: usize, batch: usize, ir: &ModelIr) -> Result<Self> {
        Self::tagged("declared-protocol-double", requests, batch, ir)
    }

    /// The same double with a declared ramp that peaks at `token`.
    ///
    /// The default ramp peaks at the last vocabulary entry, which is the end-of-sequence token of
    /// some fixtures - a scene that counts generated tokens then stops after one. Declaring the peak
    /// states which token the sequence should continue with, so a token budget can be exercised
    /// without depending on a fixture's stop token.
    ///
    /// # Errors
    /// Returns an invalid-input error when the token is outside the vocabulary or the request bound
    /// cannot be reserved.
    pub fn peaking_at(token: usize, requests: usize, batch: usize, ir: &ModelIr) -> Result<Self> {
        if token >= ir.vocab_size {
            return Err(Error::invalid(format!(
                "declared peak token {token} is outside a vocabulary of {}",
                ir.vocab_size
            )));
        }
        let mut backend = Self::tagged("declared", requests, batch, ir)?;
        // A declared peak rather than a ramp: every other token is lower, so sampling's argmax is
        // the token the scene named no matter which index the sampler walks from.
        backend.template.logits = (0..ir.vocab_size)
            .map(|index| if index == token { 1.0 } else { 0.0 })
            .collect();
        Ok(backend)
    }

    /// A declared sequence of peaks, advanced once per logits readout for each request.
    ///
    /// # Errors
    /// Returns an invalid-input error when a token is outside the vocabulary or the request bound
    /// cannot be reserved.
    pub fn scripted(tokens: Vec<usize>, ir: &ModelIr) -> Result<Self> {
        if tokens.iter().any(|&token| token >= ir.vocab_size) {
            return Err(Error::invalid("script token outside vocabulary"));
        }
        let mut backend = Self::new(16, 8, ir)?;
        backend.script = tokens;
        Ok(backend)
    }

    /// The same double with a declared weight tag.
    ///
    /// A snapshot records the backend's `identity` as its weights fingerprint, so a scene that
    /// checks a restore rejects different weights gives each side a different tag. The double
    /// declares that identity instead of hashing tensors it never loads.
    ///
    /// # Errors
    /// Returns an invalid-input error when the configured request bound cannot be reserved.
    pub fn tagged(tag: &str, requests: usize, batch: usize, ir: &ModelIr) -> Result<Self> {
        let _ = batch;
        // A declared ramp rather than a constant: sampling has to pick a token that is not the stop
        // token for scenes that count generated tokens, and the ramp makes that deterministic
        // instead of depending on which index sampling happens to choose.
        let mut logits = Vec::with_capacity(ir.vocab_size);
        let mut value = 0.0_f32;
        for _ in 0..ir.vocab_size {
            logits.push(value);
            value += 1.0;
        }
        Ok(Self {
            profile: None,
            description: describe(tag),
            cached_prefix: 0,
            publishing: Publishing::default(),
            attached_prefixes: Arc::new(Mutex::new(Vec::new())),
            prefix_lookups: Arc::new(Mutex::new(Vec::new())),
            host_sampling_draft_depth: 0,
            media_tasks: Arc::new(AtomicUsize::new(0)),
            chunk_ends: Arc::new(Mutex::new(Vec::new())),
            published_prefixes: Arc::new(Mutex::new(Vec::new())),
            next_prefixes: Arc::new(Mutex::new(Vec::new())),
            media_reservations: Arc::new(AtomicUsize::new(0)),
            media_quotes: Arc::new(AtomicUsize::new(0)),
            normal_quotes: Arc::new(AtomicUsize::new(0)),
            quote_prices: None,
            states: BoundedMap::new(requests)?,
            template: ModelOutput {
                next_token: None,
                logits,
                hidden: vec![vec![0.5; ir.hidden_size]],
                tokens: Vec::with_capacity(8),
                audio_pcm24k: Vec::new(),
            },
            resources: infer_spi::ResourcePool::new(requests + 4)?,
            hidden: ir.hidden_size,
            capacity: requests,
            script: Vec::new(),
            owner: Arc::new(()),
            busy: BTreeSet::new(),
        })
    }
}

impl ProtocolBackend {
    /// The same double with some of its described facts changed.
    #[must_use]
    pub fn described(mut self, change: impl FnOnce(&mut BackendDescription)) -> Self {
        change(&mut self.description);
        self
    }
    /// Tokens of a prompt this double already holds, up to `maximum`.
    #[must_use]
    pub fn reusable_prefix(&self, tokens: &[u32], maximum: usize) -> usize {
        self.cached_prefix.min(maximum).min(tokens.len())
    }
    /// Advertise a bound multimodal encoder to admission and scheduler scenes.
    #[must_use]
    pub const fn multimodal(mut self) -> Self {
        self.description.multimodal = true;
        self
    }
    /// Declare whether media prefill runs while a loaded draft is active.
    #[must_use]
    pub const fn media_prefill_with_draft(mut self, supported: bool) -> Self {
        self.description.capabilities.speculation.media_prefill = supported;
        self
    }
    /// Number of submitted tasks that carried a prepared media plan.
    #[must_use]
    pub fn media_tasks(&self) -> Arc<AtomicUsize> {
        self.media_tasks.clone()
    }
    /// Sequence length after every submitted prompt chunk, in order.
    #[must_use]
    pub fn chunk_ends(&self) -> Arc<Mutex<Vec<usize>>> {
        self.chunk_ends.clone()
    }
    /// Prefix boundaries submitted chunks asked to keep, in order.
    #[must_use]
    pub fn published_prefixes(&self) -> Arc<Mutex<Vec<usize>>> {
        self.published_prefixes.clone()
    }
    /// `(chunk end, next_prefix)` of every prompt task submitted so far, shared across clones.
    #[must_use]
    pub fn next_prefixes(&self) -> Arc<Mutex<ChunkBoundaries>> {
        self.next_prefixes.clone()
    }
    /// Number of media-specific reservations that suppressed speculative state.
    #[must_use]
    pub fn media_reservations(&self) -> Arc<AtomicUsize> {
        self.media_reservations.clone()
    }
    /// Number of media-specific byte quotes requested by admission.
    #[must_use]
    pub fn media_quotes(&self) -> Arc<AtomicUsize> {
        self.media_quotes.clone()
    }
    /// Number of normal reservation-byte quotes requested by admission.
    #[must_use]
    pub fn normal_quotes(&self) -> Arc<AtomicUsize> {
        self.normal_quotes.clone()
    }
    /// Return distinct normal and media byte prices for quote-path scenes.
    #[must_use]
    pub const fn priced_quotes(mut self, normal: u64, media: u64) -> Self {
        self.quote_prices = Some((normal, media));
        self
    }
    /// Advertise a loaded draft while rejecting any task that permits backend sampling.
    #[must_use]
    pub const fn requiring_engine_sampling(mut self, draft_depth: usize) -> Self {
        self.host_sampling_draft_depth = draft_depth;
        self.description.capabilities.speculation.draft_depth = draft_depth;
        self.description.capabilities.speculation.greedy_only = draft_depth > 0;
        self
    }
}

/// Declarations of a double that implements exactly `implemented`.
#[must_use]
pub fn features(implemented: &[BackendFeature]) -> BackendFeatures {
    BackendFeatures::declare(|feature| {
        if implemented.contains(&feature) {
            FeatureSupport::Implemented
        } else {
            FeatureSupport::Unsupported {
                reason: "test double",
            }
        }
    })
}

/// The facts of a double tagged `tag`: a CUDA-shaped device without a model bound to it.
fn describe(tag: &str) -> BackendDescription {
    BackendDescription {
        identity: tag.to_owned(),
        capabilities: DeviceCapabilities {
            backend: infer_ir::DeviceBackend::Cuda(infer_ir::NvidiaCapabilities {
                architecture: infer_ir::NvidiaArchitecture {
                    compute_major: 12,
                    compute_minor: 0,
                    multiprocessors: 170,
                },
                tensor_core_generation: Some(5),
                warp_size: 32,
                graphs: true,
                tma: true,
                clusters: true,
                pinned_transfer: true,
                cuda_ipc: true,
                nvlink: false,
                gpu_direct: false,
            }),
            device: DeviceId::ONE,
            compute_dtypes: vec![DType::F32],
            memory_bytes: 0,
            unified_memory: true,
            profiling: false,
            speculation: infer_ir::SpeculationCapability {
                draft_depth: 0,
                greedy_only: false,
                media_prefill: true,
            },
        },
        formats: infer_ir::BackendFormats::default(),
        // The double has no device state to lose, so a scene may always recompute a sequence or
        // rebuild it from a checkpoint.
        features: features(&[
            BackendFeature::RecomputePreemption,
            BackendFeature::ControlCheckpoint,
        ]),
        device: None,
        kernel_matrix: None,
        state_recipe: None,
        state_budget_bytes: None,
        weight_backed_dataflow: false,
        multimodal: false,
        snapshots_inside_chunk: false,
        image_preprocessing: None,
        device_timing_variants: Vec::new(),
    }
}

impl BackendProvider for ProtocolBackend {
    fn execution_profile(&self) -> Option<infer_ir::ExecutionProfileInspection> {
        self.profile.clone()
    }
    type Ticket = ProtocolTicket;
    fn description(&self) -> &BackendDescription {
        &self.description
    }
    fn state_reservation_bytes(
        &self,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<Option<u64>> {
        if let Some((normal, media)) = self.quote_prices {
            if request.media.is_some() {
                self.media_quotes.fetch_add(1, Ordering::Relaxed);
                return Ok(Some(media));
            }
            self.normal_quotes.fetch_add(1, Ordering::Relaxed);
            return Ok(Some(normal));
        }
        Ok(None)
    }
    fn prepare_state_reservation(
        &mut self,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        if request.media.is_some() {
            self.media_quotes.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }
    fn capture_execution_state(&mut self) -> Result<Option<Vec<u8>>> {
        if !self.busy.is_empty() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "protocol work still in flight",
            ));
        }
        // The double's whole device state is the token history it has been given per state. That
        // history has to survive a checkpoint: the engine resumes from the cursor it committed, and
        // a restored double with an empty history rejects the next decode as a stale cursor.
        let history: Vec<(&StateId, &Vec<u32>)> = self
            .states
            .iter()
            .map(|(id, state)| (id, &state.history))
            .collect();
        serde_json::to_vec(&history)
            .map(Some)
            .map_err(|error| Error::invalid(error.to_string()))
    }
    fn restore_execution_state(&mut self, state: Option<&[u8]>) -> Result<()> {
        if !self.busy.is_empty() {
            return Err(Error::new(
                ErrorCode::Conflict,
                "protocol work still in flight",
            ));
        }
        let history: Vec<(StateId, Vec<u32>)> = state.map_or_else(
            || Ok(Vec::new()),
            |bytes| {
                serde_json::from_slice(bytes).map_err(|error| Error::invalid(error.to_string()))
            },
        )?;
        if history.len() > self.capacity {
            return Err(Error::invalid(
                "checkpoint holds more states than the double granted",
            ));
        }
        self.states.clear();
        for (id, tokens) in history {
            self.states.insert(
                id,
                State {
                    history: tokens,
                    output_cursor: 0,
                },
            )?;
        }
        Ok(())
    }
    fn execution_graph(&self, ir: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        lower(ir)
    }
    fn validate_program(&self, _: &ModelIr, _: &ExecutionProgram) -> Result<()> {
        Ok(())
    }
    fn begin_resource(
        &mut self,
        command: infer_spi::ResourceCommand,
    ) -> Result<infer_spi::ResourceTicket> {
        let (ticket, reply) = self.resources.channel()?;
        let _ = reply.send(infer_spi::execute_resource(self, command));
        Ok(ticket)
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        if request.media.is_some() {
            self.media_reservations.fetch_add(1, Ordering::Relaxed);
        }
        self.states.insert(
            state,
            State {
                history: Vec::new(),
                output_cursor: 0,
            },
        )?;
        Ok(())
    }
    fn reuse_prefix(
        &mut self,
        state: StateId,
        tokens: &TokenBuffer,
        maximum: usize,
    ) -> Result<usize> {
        self.prefix_lookups
            .lock()
            .map_err(|_| Error::invariant("prefix lookup log poisoned"))?
            .push(tokens.to_vec());
        let attached = self.reusable_prefix(tokens, maximum);
        let entry = self
            .states
            .get_mut(&state)
            .ok_or_else(|| Error::invalid("unknown state"))?;
        let attached = if attached > entry.history.len() {
            // The attached rows are this sequence's history, so the engine resumes after them.
            entry.history = tokens[..attached].to_vec();
            attached
        } else {
            0
        };
        self.attached_prefixes
            .lock()
            .map_err(|_| Error::invariant("attached prefix log poisoned"))?
            .push(attached);
        Ok(attached)
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        if self.busy.contains(&state) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "protocol work still in flight",
            ));
        }
        // A reset starts the sequence over, so the token cursor the engine sends next must start
        // from zero again; keeping the old history rejects the next prefill as a stale cursor.
        self.states
            .get_mut(&state)
            .ok_or_else(|| Error::invalid("unknown state"))?
            .history
            .clear();
        Ok(())
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        if self.busy.contains(&state) {
            return Err(Error::new(
                ErrorCode::Conflict,
                "protocol work still in flight",
            ));
        }
        self.states
            .remove(&state)
            .ok_or_else(|| Error::invariant("release state missing"))?;
        Ok(())
    }
    fn submit(
        &mut self,
        _: &ExecutionProgram,
        _: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        // A declared output per task. The double does not lease buffers: the engine may submit the
        // next unit before it returns the previous output, which a buffer pool would have to
        // tolerate anyway.
        let mut batch = Vec::with_capacity(tasks.len());
        for task in tasks {
            if task.media.is_some() {
                self.media_tasks.fetch_add(1, Ordering::Relaxed);
            }
            if task.media.is_none()
                && self.host_sampling_draft_depth > 0
                && (task.plain_greedy || task.sampling.is_some())
            {
                return Err(Error::invariant(
                    "constrained request allowed backend token selection",
                ));
            }
            let state = self
                .states
                .get_mut(&task.state)
                .ok_or_else(|| Error::invariant("submit state missing"))?;
            // The output must carry one hidden row per token in the sequence, because the engine
            // projects a hidden output only when the rows match the context it planned for.
            task.tokens.commit(&mut state.history)?;
            let rows = state.history.len();
            if !matches!(task.tokens, infer_ir::ExecutionInput::Decode { .. }) {
                self.chunk_ends
                    .lock()
                    .map_err(|_| Error::invariant("chunk log poisoned"))?
                    .push(rows);
                self.next_prefixes
                    .lock()
                    .map_err(|_| Error::invariant("next prefix log poisoned"))?
                    .push((rows, task.next_prefix));
            }
            if let Some(boundary) = task.publish_prefix {
                if boundary > rows || (boundary < rows && !self.description.snapshots_inside_chunk)
                {
                    return Err(Error::invariant("prefix boundary outside the chunk"));
                }
                if self.publishing.promote {
                    self.cached_prefix = self.cached_prefix.max(boundary);
                }
                self.published_prefixes
                    .lock()
                    .map_err(|_| Error::invariant("published prefix log poisoned"))?
                    .push(boundary);
            }
            let readout = task.tokens.readout();
            let mut output = self.template.clone();
            if readout == OutputReadout::Logits && !self.script.is_empty() {
                output.logits.fill(0.0);
                let token = self.script[state.output_cursor.min(self.script.len() - 1)];
                output.logits[token] = 10.0;
                state.output_cursor += 1;
            }
            if readout == OutputReadout::None {
                output.logits.clear();
            }
            output.hidden.resize(
                if readout == OutputReadout::Full {
                    rows
                } else {
                    0
                },
                vec![0.5; self.hidden],
            );
            batch.push(TaskOutput {
                request: task.request,
                output,
            });
        }
        let states: Vec<StateId> = tasks.iter().map(|task| task.state).collect();
        self.busy.extend(states.iter().copied());
        Ok(ProtocolTicket {
            owner: self.owner.clone(),
            outputs: Some(batch),
            polled: false,
            states,
        })
    }
    fn recycle_output(&mut self, _state: StateId, _output: ModelOutput) -> Result<()> {
        // The double allocates its declared outputs, so a returned buffer needs no bookkeeping.
        Ok(())
    }
    fn recycle_batch(&mut self, _outputs: Vec<TaskOutput>) -> Result<()> {
        Ok(())
    }
    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        if !Arc::ptr_eq(&ticket.owner, &self.owner) {
            return Err(Error::invariant(
                "protocol ticket belongs to another backend",
            ));
        }
        if ticket.polled {
            return Err(Error::invariant("protocol ticket already completed"));
        }
        ticket.polled = true;
        for state in &ticket.states {
            self.busy.remove(state);
        }
        Ok(ticket.outputs.take())
    }
}
