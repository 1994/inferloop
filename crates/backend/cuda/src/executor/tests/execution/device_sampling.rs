//! Device-decided sampling, speculative or not, emits the host's tokens.
use crate::constants::MAX_POOL_SLOTS;
use crate::device::ColdPath;
use crate::device::{CudaDevice, asynchronous::block_on};
use crate::executor::{CudaExecutor, drafting::serial_steps};
use crate::loading::{LoadOptions, LoadedModel};
use crate::resident::{decode_rounds, fallback_lanes, sampled_rounds, with_device_sampling};
use infer_core::{Error, ModelId, RequestId, Result, StateId};
use infer_ir::{ExecutionInput, ExecutionTask, ModelOutput, OutputReadout, Sampling, TokenBuffer};
use infer_model_providers::default_registry;
use infer_sampling::{SamplingHistory, SamplingWorkspace, sample_with_history};
use infer_spi::media::MediaLimits;
use std::env::var;
use std::sync::Mutex;

/// Sequences verified together, so one replay decides lanes of several slots.
const SEQUENCES: u64 = 7;
/// The sequence at unit temperature over the whole tail.
const WHOLE_TAIL: u64 = 4;
/// The plain-greedy sequence, whose lanes the device draws at temperature zero.
const GREEDY: u64 = 5;
/// The penalized sequence, which the device skips and the host decides.
const PENALIZED: u64 = 6;
/// Decodes without backend sampling, as a grammar-constrained request does: the host picks
/// each token from the returned logits.
const CONSTRAINED: u64 = 7;
/// Decode steps after the prompt.
const STEPS: usize = 40;
/// Draft depth of the speculative load; the target verifies the submitted token and two
/// candidates per step.
const DRAFT_DEPTH: usize = 2;
/// Prompt lanes of the pool's prefill worker.
const PREFILL_WIDTH: usize = 256;
/// Tokens each sequence reserves.
const RESERVED_TOKENS: usize = 384;
/// Prompt length.
const PROMPT_TOKENS: u32 = 24;

/// Sampling for sequence `id`: warm draws with and without truncation; one at unit temperature
/// over the whole tail, whose draws walk past the kernel's ranked prefix so the host decides
/// those lanes from their logits; one plain greedy; and one with a penalty the kernel skips.
fn sampling(id: u64) -> Sampling {
    let temperature = match id {
        WHOLE_TAIL => 1.0,
        GREEDY | CONSTRAINED => 0.0,
        _ => 0.7,
    };
    Sampling {
        temperature,
        presence_penalty: if id == PENALIZED { 0.5 } else { 0.0 },
        top_p: if id == 2 { 0.95 } else { 1.0 },
        top_k: (id == 3).then_some(20),
        seed: 11 + id,
        ..Sampling::default()
    }
}

/// One sequence as the runtime tracks it: its prompt and the tokens generated so far.
struct Sequence {
    request: RequestId,
    state: StateId,
    sampling: Sampling,
    prompt: Vec<u32>,
    generated: Vec<u32>,
}

impl Sequence {
    fn new(id: u64) -> Result<Self> {
        let base =
            1000 + 37 * u32::try_from(id).map_err(|error| Error::invalid(error.to_string()))?;
        Ok(Self {
            request: RequestId::new(id)?,
            state: StateId::new(id)?,
            sampling: sampling(id),
            prompt: (0..PROMPT_TOKENS).map(|index| base + index).collect(),
            generated: Vec::new(),
        })
    }

    fn task(&self, tokens: ExecutionInput) -> ExecutionTask {
        ExecutionTask {
            next_prefix: None,
            generated_tokens: self.generated.len(),
            plain_greedy: !self.constrained() && self.sampling.uses_plain_greedy(),
            publish_prefix: None,
            request: self.request,
            state: self.state,
            tokens,
            sampling: (!self.constrained()).then(|| self.sampling.clone()),
            media: None,
            stage: infer_core::StageId::ONE,
        }
    }

    fn constrained(&self) -> bool {
        self.request.get() == CONSTRAINED
    }

    /// Commit a step's output as the output stage does: the accepted prefix, then the backend's
    /// next token or a draw from the returned logits at the step's sampling index.
    fn complete(&mut self, mut output: ModelOutput, scratch: &mut SamplingWorkspace) -> Result<()> {
        let index = self.generated.len();
        self.generated.append(&mut output.tokens);
        let next = match output.next_token {
            Some(token) => token,
            None => sample_with_history(
                &output.logits,
                &self.sampling,
                self.request.get(),
                index,
                SamplingHistory {
                    prompt: &self.prompt,
                    generated: &self.generated,
                    pending: &[],
                },
                scratch,
            )?,
        };
        self.generated.push(next);
        Ok(())
    }
}

fn execute(backend: &mut CudaExecutor, tasks: &[ExecutionTask]) -> Result<Vec<ModelOutput>> {
    backend.prepare_execution()?;
    let result = block_on(backend.execute(tasks));
    backend.follow(tasks, result.is_ok())?;
    let fence = block_on(backend.loaded.device().fence());
    backend.busy = false;
    fence?;
    Ok(result?.into_iter().map(|output| output.output).collect())
}

/// Prefill and decode every sequence together on a fresh load drafting `mtp_depth` tokens per
/// step; each sequence's tokens.
fn generate(model_dir: &str, mtp_depth: usize) -> Result<Vec<Vec<u32>>> {
    CudaDevice::enable_kernel_cache()?;
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        model_dir,
        ModelId::ONE,
        LoadOptions {
            prefill_width: PREFILL_WIDTH,
            mtp_depth,
            autotune: false,
            media: MediaLimits::NONE,
            ..LoadOptions::with_machine_table()
        },
    )?;
    let budget = loaded
        .device()
        .allocatable_memory_bytes(ColdPath::for_test())?
        .saturating_sub(loaded.device().profile()?.device_headroom_bytes())
        .saturating_sub(loaded.shared_scratch_bytes()?);
    let mut backend = CudaExecutor::new_automatic(loaded, budget, MAX_POOL_SLOTS)?;
    // Serve from the pool captured at load, as a server does, so the sequences share slots.
    backend.capture_funded_pool();
    let mut sequences = (1..=SEQUENCES)
        .map(Sequence::new)
        .collect::<Result<Vec<_>>>()?;
    let mut scratch = SamplingWorkspace::default();
    for sequence in &sequences {
        backend.reserve_state_for(sequence.state, RESERVED_TOKENS, OutputReadout::Logits)?;
    }
    for sequence in &mut sequences {
        let prompt = TokenBuffer::from(sequence.prompt.clone());
        let task = sequence.task(ExecutionInput::Prefill {
            span: prompt.span(0..prompt.len())?,
            readout: OutputReadout::Logits,
        });
        let output = execute(&mut backend, &[task])?
            .pop()
            .ok_or_else(|| Error::invariant("prefill output"))?;
        sequence.complete(output, &mut scratch)?;
    }
    for _ in 0..STEPS {
        let tasks = sequences
            .iter()
            .map(|sequence| {
                let token = *sequence
                    .generated
                    .last()
                    .ok_or_else(|| Error::invariant("decode without a token"))?;
                Ok(sequence.task(ExecutionInput::Decode {
                    position: sequence.prompt.len() + sequence.generated.len() - 1,
                    token,
                }))
            })
            .collect::<Result<Vec<_>>>()?;
        let outputs = execute(&mut backend, &tasks)?;
        for (sequence, output) in sequences.iter_mut().zip(outputs) {
            sequence.complete(output, &mut scratch)?;
        }
    }
    Ok(sequences
        .into_iter()
        .map(|sequence| sequence.generated)
        .collect())
}

/// Serializes comparisons: the round counters are process-wide and each load claims the GPU.
static COMPARISONS: Mutex<()> = Mutex::new(());

/// Generate with device sampling, then on a host-only load, and compare every sequence.
fn compare(model_dir: &str, mtp_depth: usize) -> Result<()> {
    let _serial = COMPARISONS
        .lock()
        .map_err(|_| Error::invariant("device sampling comparison lock"))?;
    let (rounds, fallbacks, decode_start) = (sampled_rounds(), fallback_lanes(), decode_rounds());
    let serial = serial_steps();
    let device = generate(model_dir, mtp_depth)?;
    // Sequences whose heads pause or lack room still step in the batch, proposing nothing.
    assert_eq!(
        serial_steps(),
        serial,
        "a pooled step drafted one sequence at a time"
    );
    let drawn = decode_rounds() - decode_start;
    assert!(drawn > 0, "device sampling drew no decode round");
    if mtp_depth > 0 {
        assert!(
            sampled_rounds() - rounds > drawn,
            "device sampling decided no verify round"
        );
    }
    assert!(
        fallback_lanes() > fallbacks,
        "no lane fell back to the host"
    );
    let rounds = sampled_rounds();
    let host = with_device_sampling(false, || generate(model_dir, mtp_depth))?;
    assert_eq!(
        sampled_rounds(),
        rounds,
        "the host run sampled on the device"
    );
    for (id, (device, host)) in device.iter().zip(&host).enumerate() {
        let first = device.iter().zip(host).position(|(a, b)| a != b);
        assert_eq!(first, None, "sequence {id} diverges at token {first:?}");
        assert_eq!(device.len(), host.len(), "sequence {id} length");
    }
    Ok(())
}

#[test]
#[ignore = "cuda-model: real MTP checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn device_decided_speculative_sampling_emits_the_host_tokens() -> Result<()> {
    compare(
        &var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
        DRAFT_DEPTH,
    )
}

#[test]
#[ignore = "cuda-model: real checkpoint and CUDA; run inside safe-run with INFER_TEST_MODEL"]
fn device_decided_decode_sampling_emits_the_host_tokens() -> Result<()> {
    compare(
        &var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
        0,
    )
}
