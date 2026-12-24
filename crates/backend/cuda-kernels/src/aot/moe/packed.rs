//! Routed projections over packed weight-only expert banks (NVFP4, MXFP8, `Q8_0`) and dense
//! BF16 banks, through the hand-written `expert-ops` kernels of the CUDA backend, embedded as
//! nvcc PTX. Each launch checks its operands against the bank's extents and records without
//! waiting.
use super::prompt;
use crate::aot::driver::Function;
use crate::aot::fatbin::{LoadedFatbin, MIN_SM80, cached_device, embedded};
use crate::aot::runtime::{Argument, LaunchSpec};
use crate::contract::buffer::Buffer;
use crate::contract::kernels::{
    ExpertStaging, ExpertSwigluRecorded, ExpertWeight, Nvfp4Inputs, RouteCompaction,
};
use crate::contract::plan::{ExpertPlan, RoutePlan};
use crate::contract::recording::Recording;
use infer_core::{Error, Result};
use infer_ir::GroupedIntFormat;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Multi-architecture CUDA fatbin (`SM_80+` native SASS cubins + PTX fallback) built from
/// `expert_ops.cu`, enabling PDL on `SM_90+`.
const FATBIN: &[u8] = embedded::EXPERT_OPS;
/// Threads of one block: eight warps, one output each.
const THREADS: u32 = 256;
/// Threads of one fused down+combine block: four warps so narrow row counts fill all SMs.
const DOWN_COMBINE_THREADS: u32 = 128;
/// Threads per output.
const WARP: usize = 32;
/// Columns per NVFP4 scale.
const NVFP4_GROUP: usize = 16;
/// Columns per FP8 piece in expert-major blocks.
const FP8_MAJOR_PIECE: usize = 16;
/// Columns per MXFP8 exponent and per `Q8_0` block.
const BLOCK: usize = 32;
/// Bytes of one `Q8_0` block: an F16 scale and 32 int8 values.
const Q8_BYTES: usize = 34;
/// Elements in one k-quant super-block (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`).
const K_BLOCK: usize = 256;
/// Stored bytes of one `Q4_K` super-block.
const Q4_K_BYTES: usize = 144;
/// Stored bytes of one `Q5_K` super-block.
const Q5_K_BYTES: usize = 176;
/// Stored bytes of one `Q6_K` super-block.
const Q6_K_BYTES: usize = 210;
/// Stored bytes of one `IQ4_NL` block.
const IQ4_NL_BYTES: usize = 18;
/// Stored bytes of one `IQ4_XS` super-block.
const IQ4_XS_BYTES: usize = 136;
/// Every entry of the module.
/// The entry reporting whether the loaded code has the W4A4 FP4 tensor-core body.
const FP4_MMA_PROBE: &str = "expert_fp4_mma_probe";
/// Bytes of the probe's one `u32` answer.
const PROBE_BYTES: usize = 4;

const ENTRIES: [&str; 55] = [
    "expert_nvfp4",
    "expert_mxfp8",
    "expert_fp8_channel",
    "expert_fp8_block",
    "expert_q8_0",
    "expert_bf16",
    "expert_q4_k",
    "expert_q5_k",
    "expert_q6_k",
    "expert_iq4_nl",
    "expert_iq4_xs",
    "expert_major_nvfp4",
    "expert_major_mxfp8",
    "expert_major_fp8_channel",
    "expert_major_fp8_block",
    "expert_major_q8_0",
    "expert_major_bf16",
    "expert_major_q4_k",
    "expert_major_q5_k",
    "expert_major_q6_k",
    "expert_major_iq4_nl",
    "expert_major_iq4_xs",
    "expert_swiglu_nvfp4",
    "expert_swiglu_q8_0",
    "expert_swiglu_q4_k",
    "expert_swiglu_q5_k",
    "expert_swiglu_q6_k",
    "expert_swiglu_iq4_nl",
    "expert_swiglu_iq4_xs",
    "expert_down_combine_nvfp4",
    "expert_down_combine_q8_0",
    "expert_down_combine_q4_k",
    "expert_down_combine_q5_k",
    "expert_down_combine_q6_k",
    "expert_down_combine_iq4_nl",
    "expert_down_combine_iq4_xs",
    "expert_compact_routes",
    "expert_grouped_swiglu_nvfp4",
    "expert_grouped_swiglu_nvfp4_256",
    "expert_grouped_down_nvfp4",
    "expert_grouped_down_nvfp4_256",
    "expert_combine_routes",
    "expert_combine_routes_bf16",
    "expert_sort_routes",
    "expert_prompt_swiglu_nvfp4",
    "expert_prompt_swiglu_nvfp4_k64",
    "expert_quantize_nvfp4_rows",
    "expert_fp4_mma_probe",
    "expert_prompt_swiglu_w4a4",
    "expert_prompt_w4a4",
    "expert_prompt_nvfp4",
    "expert_prompt_swiglu_nvfp4_narrow",
    "expert_prompt_nvfp4_narrow",
    "expert_route_topk",
    "expert_route_and_compact",
];
/// Routed rows from which the expert-major form beats one warp per output: each weight is then
/// read once per pass, not once per routed row. Below it, most experts see no row at all.
const EXPERT_MAJOR_ROWS: usize = 64;
/// Routed rows one expert-major launch gathers per expert (`MAX_PAIRS` in the kernel). A token
/// routes to distinct experts, so this bounds the tokens of one launch, whatever `active` is.
const EXPERT_MAJOR_PAIRS: usize = 2048;
/// Weight rows one expert-major block takes.
const EXPERT_MAJOR_TILE: usize = 64;
/// Input columns one expert-major step stages; the input must be a multiple.
const EXPERT_MAJOR_COLUMNS: usize = 128;
/// Maximum total output rows where 2-warp split-expert down-combine beats 1-warp.
const SPLIT_EXPERT_MAX_OUTPUTS: usize = 4096;
/// Minimum active experts required before splitting experts across two warps per row.
const SPLIT_EXPERT_MIN_ACTIVE: usize = 4;
/// Threads per CTA for 2-warp split-expert down-combine (4 rows x 2 warps = 8 warps).
const SPLIT_EXPERT_THREADS: u32 = 256;
/// Minimum tokens for expert-grouped tensor-core NVFP4 `MoE` kernels.
const GROUPED_MIN_TOKENS: usize = 2;
/// Maximum tokens for expert-grouped tensor-core NVFP4 `MoE` kernels.
const GROUPED_MAX_TOKENS: usize = 16;
/// Maximum `(token, rank)` pairs supported by the ballot-compacted grouped `MoE` kernels.
const GROUPED_MAX_PAIRS: usize = 256;
/// Output row tile of one grouped NVFP4 `SwiGLU` tensor-core block (`m16n8k16`).
const GROUPED_ROW_TILE: usize = 16;
/// Output row tile of one grouped NVFP4 Down tensor-core block (2 x `m16n8k16`).
const GROUPED_DOWN_ROW_TILE: usize = 32;
/// Maximum unique active experts compacted by `expert_compact_routes`.
const GROUPED_MAX_UNIQUE: usize = 64;
/// Scratch elements (4 bytes each) reserved at the front of scratch for compacted route metadata.
const GROUPED_META_ELEMENTS: usize = 512;
/// Input column granularity of one grouped NVFP4 tensor-core step (4 warps x 16).
const GROUPED_K_STEP: usize = 64;
/// Input column granularity of the 128-byte coalesced warp-transpose grouped NVFP4 kernels.
const GROUPED_K_STEP_256: usize = 256;
/// Threads per CTA for grouped NVFP4 tensor-core `MoE` blocks (4 K-warps).
const GROUPED_THREADS: u32 = 128;

/// The loaded entries of one device, whether the loaded tier supports PDL, and whether the
/// device has the SM120 block-scaled FP4 tensor core the W4A4 prompt kernels need.
pub(super) struct Entries {
    pub(super) functions: BTreeMap<&'static str, Arc<Function>>,
    pub(super) pdl: bool,
    pub(super) native_fp4_mma: bool,
}

/// The loaded entries of one device; `None` when it cannot load either PTX tier.
type Loaded = Option<Arc<Entries>>;

/// Load the embedded multi-architecture fatbin on device `ordinal`.
fn load_module(ordinal: usize) -> Result<Loaded> {
    let Some(module) = LoadedFatbin::load(ordinal, "expert-ops", MIN_SM80, FATBIN)? else {
        return Ok(None);
    };
    let pdl = module.has_pdl();
    let mut functions = BTreeMap::new();
    for name in ENTRIES {
        let shared = prompt::dynamic_shared_limit(name);
        functions.insert(name, module.function_with_shared_memory(name, shared)?);
    }
    let native_fp4_mma = module.has_native_fp4_mma() && fp4_mma_loaded(ordinal, &functions)?;
    Ok(Some(Arc::new(Entries {
        functions,
        pdl,
        native_fp4_mma,
    })))
}

/// Whether the code the driver loaded for `ordinal` has the FP4 tensor-core body of the W4A4
/// entries: an `SM12x` device without a matching arch-specific build runs the portable PTX, whose
/// W4A4 entries trap. Synchronizes the device's own stream, so it runs at load, never in capture.
fn fp4_mma_loaded(ordinal: usize, functions: &BTreeMap<&str, Arc<Function>>) -> Result<bool> {
    let probe = functions
        .get(FP4_MMA_PROBE)
        .ok_or_else(|| Error::invariant("expert FP4 MMA probe not loaded"))?;
    let device = cached_device(ordinal)?;
    let output = device.alloc(PROBE_BYTES)?;
    LaunchSpec::new(
        Arc::clone(probe),
        (1, 1, 1),
        (1, 1, 1),
        vec![Argument::Address(output.pointer())],
    )
    .enqueue_on_stream(device.stream())?;
    // The download synchronizes the stream the probe ran on.
    let mut word = [0_u8; PROBE_BYTES];
    device.download(&output, &mut word)?;
    Ok(u32::from_le_bytes(word) != 0)
}

/// Preload `expert-ops` on `ordinal` outside stream capture.
pub(super) fn preload(ordinal: usize) {
    let _ = entries(ordinal);
}

/// Entries per device ordinal.
fn entries(ordinal: usize) -> Result<Loaded> {
    static LOADED: OnceLock<Mutex<BTreeMap<usize, Loaded>>> = OnceLock::new();
    let cache = LOADED.get_or_init(Mutex::default);
    let poisoned = || Error::invariant("expert kernel module cache poisoned");
    let cached = cache.lock().map_err(|_| poisoned())?.get(&ordinal).cloned();
    if let Some(entries) = cached {
        return Ok(entries);
    }
    let loaded = load_module(ordinal)?;
    Ok(cache
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(loaded)
        .clone())
}

pub(super) fn index(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("packed expert extent exceeds i32"))
}

/// Maximum experts handled by register-resident `expert_route_topk` (16 floats/lane × 32 lanes).
const ROUTE_TOPK_MAX_EXPERTS: usize = 512;
/// Maximum active experts per token handled by `expert_route_topk`.
const ROUTE_TOPK_MAX_ACTIVE: usize = 16;
/// Warps (rows) per CTA for `expert_route_topk`.
const ROUTE_TOPK_WARPS: usize = 8;
/// Threads per CTA for `expert_route_topk`.
const ROUTE_TOPK_THREADS: u32 = 256;

/// Record warp-per-row softmax + top-k expert routing with PDL when geometry fits.
pub(super) fn route_topk(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    plan: &RoutePlan,
    out: Buffer<'_, f32>,
    scores: Buffer<'_, f32>,
) -> Result<bool> {
    if rows == 0
        || plan.experts == 0
        || plan.experts > ROUTE_TOPK_MAX_EXPERTS
        || plan.active == 0
        || plan.active > ROUTE_TOPK_MAX_ACTIVE
    {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = entries.functions.get("expert_route_topk") else {
        return Ok(false);
    };
    let grid = u32::try_from(rows.div_ceil(ROUTE_TOPK_WARPS))
        .map_err(|_| Error::invalid("route topk grid"))?;
    recording.retain(out);
    recording.retain(scores);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        grid,
        ROUTE_TOPK_THREADS,
        vec![
            Argument::buffer(out),
            Argument::buffer(scores),
            Argument::I32(index(rows)?),
            Argument::I32(index(plan.experts)?),
            Argument::I32(index(plan.active)?),
            Argument::I32(i32::from(plan.normalize)),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

/// Record fused softmax + top-k expert routing + unique-expert compaction into the front of
/// `scratch` in one CTA, avoiding a separate `expert_compact_routes` launch.
pub(super) fn route_and_compact(
    ordinal: usize,
    recording: &Recording<'_>,
    rows: usize,
    plan: &RoutePlan,
    out: Buffer<'_, f32>,
    scores: Buffer<'_, f32>,
    scratch: Buffer<'_, f32>,
) -> Result<bool> {
    if !(GROUPED_MIN_TOKENS..=GROUPED_MAX_TOKENS).contains(&rows)
        || plan.experts == 0
        || plan.experts > ROUTE_TOPK_MAX_EXPERTS
        || plan.active == 0
        || plan.active > ROUTE_TOPK_MAX_ACTIVE
        || rows * plan.active > GROUPED_MAX_PAIRS.min(GROUPED_MAX_UNIQUE)
        || sorts_routes(rows * plan.active, plan.experts)
        || scratch.len() < GROUPED_META_ELEMENTS
    {
        return Ok(false);
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let Some(function) = entries.functions.get("expert_route_and_compact") else {
        return Ok(false);
    };
    let meta = scratch.slice(0..GROUPED_META_ELEMENTS)?;
    recording.retain(out);
    recording.retain(meta);
    recording.retain(scores);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        1,
        ROUTE_TOPK_THREADS,
        vec![
            Argument::buffer(out),
            Argument::buffer(meta),
            Argument::buffer(scores),
            Argument::I32(index(rows)?),
            Argument::I32(index(plan.experts)?),
            Argument::I32(index(plan.active)?),
            Argument::I32(i32::from(plan.normalize)),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

/// Record the routed projection of `(out, x, routes)` by an expert bank.
/// # Errors
/// Rejects extents that disagree with the plan or the bank, or a device without the kernels.
pub(super) fn experts(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    weight: ExpertWeight<'_>,
) -> Result<()> {
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    let per_token = active
        .checked_mul(rows)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::invalid("expert plan"))?;
    if !out.len().is_multiple_of(per_token) || experts == 0 {
        return Err(Error::invalid("expert output"));
    }
    let tokens = out.len() / per_token;
    let x_rows = tokens * if routed_input { active } else { 1 };
    let cells = experts * rows;
    let packed_block_aligned = !matches!(
        weight,
        ExpertWeight::Dense(_) | ExpertWeight::Fp8Channel { .. } | ExpertWeight::Fp8Block { .. }
    );
    let fp8_block_valid = match weight {
        ExpertWeight::Fp8Block { block_columns, .. } => {
            block_columns > 0 && input.is_multiple_of(block_columns)
        }
        _ => true,
    };
    if x.len() != x_rows * input
        || routes.len() != tokens * active * 2
        || (packed_block_aligned && !input.is_multiple_of(BLOCK))
        || !fp8_block_valid
    {
        return Err(Error::invalid("expert operands"));
    }
    if tokens == 0 {
        return Ok(());
    }
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    let entries =
        entries(ordinal)?.ok_or_else(|| Error::unsupported("expert kernels on this device"))?;
    // Many routed rows read each weight once through the expert-major form, a BF16 tensor-core
    // product: the weights decode exactly and the inputs round to BF16, with F32 accumulation.
    // Only amortize across all experts once routed pairs reach at least one expected row per
    // expert (or `EXPERT_MAJOR_ROWS` for small-expert models); sparser batches stay on the
    // warp-per-output kernels. One launch gathers at most `EXPERT_MAJOR_PAIRS` routed rows per
    // expert, at most one per token, so only a larger batch splits into even token ranges; each
    // range reads every weight again.
    let fp8_major_block_ok = match weight {
        ExpertWeight::Fp8Block { block_columns, .. } => {
            block_columns.is_multiple_of(FP8_MAJOR_PIECE)
        }
        _ => true,
    };
    let major_tokens = EXPERT_MAJOR_PAIRS;
    let major = tokens * active >= experts.max(EXPERT_MAJOR_ROWS)
        && input.is_multiple_of(EXPERT_MAJOR_COLUMNS)
        && fp8_major_block_ok;
    let span = if major {
        tokens.div_ceil(tokens.div_ceil(major_tokens))
    } else {
        tokens
    };
    // The kernels walk a launch's `tokens * active` routed entries with `int` indices.
    span.checked_mul(active)
        .ok_or_else(|| Error::invalid("expert routed pairs overflow"))
        .and_then(index)?;
    let x_width = if routed_input { active } else { 1 } * input;
    for first in (0..tokens).step_by(span) {
        let count = span.min(tokens - first);
        let head = [
            Argument::buffer(out.slice(first * per_token..(first + count) * per_token)?),
            Argument::buffer(x.slice(first * x_width..(first + count) * x_width)?),
            Argument::buffer(routes.slice(first * active * 2..(first + count) * active * 2)?),
        ];
        let (name, mut arguments) =
            bank_arguments(recording, weight, (experts, cells, input), &head)?;
        arguments.extend([
            Argument::I32(index(count)?),
            Argument::I32(index(active)?),
            Argument::I32(index(rows)?),
            Argument::I32(index(input)?),
            Argument::I32(i32::from(routed_input)),
            Argument::I32(index(experts)?),
        ]);
        // Expert-major blocks take one expert and a tile of rows; the others, one output per warp.
        let (name, threads) = if major {
            let blocks = experts * rows.div_ceil(EXPERT_MAJOR_TILE);
            (
                name.replacen("expert_", "expert_major_", 1),
                blocks * THREADS as usize,
            )
        } else {
            (name.to_owned(), count * per_token * WARP)
        };
        let function = entries
            .functions
            .get(name.as_str())
            .ok_or_else(|| Error::invariant("expert entry missing from its module"))?;
        let grid = u32::try_from(threads.div_ceil(THREADS as usize))
            .map_err(|_| Error::invalid("expert grid"))?;
        LaunchSpec::grid_1d(Arc::clone(function), grid, THREADS, arguments)
            .with_dependent(entries.pdl)
            .record(recording, Vec::new())?;
    }
    Ok(())
}

/// Format suffix and block extents for raw GGML expert banks.
const fn raw_bank_spec(
    weight: ExpertWeight<'_>,
) -> Option<(&'static str, Buffer<'_, u8>, usize, usize)> {
    match weight {
        ExpertWeight::Q8_0 { blocks } => Some(("q8_0", blocks, BLOCK, Q8_BYTES)),
        ExpertWeight::GroupedInt { blocks, format } => match format {
            GroupedIntFormat::Q8_0 => Some(("q8_0", blocks, BLOCK, Q8_BYTES)),
            GroupedIntFormat::Q4K => Some(("q4_k", blocks, K_BLOCK, Q4_K_BYTES)),
            GroupedIntFormat::Q5K => Some(("q5_k", blocks, K_BLOCK, Q5_K_BYTES)),
            GroupedIntFormat::Q6K => Some(("q6_k", blocks, K_BLOCK, Q6_K_BYTES)),
            GroupedIntFormat::Iq4Nl => Some(("iq4_nl", blocks, BLOCK, IQ4_NL_BYTES)),
            GroupedIntFormat::Iq4Xs => Some(("iq4_xs", blocks, K_BLOCK, IQ4_XS_BYTES)),
            _ => None,
        },
        _ => None,
    }
}

/// Whether `pairs` routed pairs over `experts` experts take the sorted prompt-width kernels: at
/// least one expected pair per expert (or `EXPERT_MAJOR_ROWS` for small-expert models). The
/// compacted grouped table and the sorted table share scratch, so a batch takes exactly one.
const fn sorts_routes(pairs: usize, experts: usize) -> bool {
    let floor = if experts > EXPERT_MAJOR_ROWS {
        experts
    } else {
        EXPERT_MAJOR_ROWS
    };
    pairs >= floor
}

/// Tokens of a batch whose `out_len` outputs are `per_token` each, when it routes enough pairs
/// that the sorted prompt-width kernels take it rather than the per-output and compacted forms.
fn prompt_tokens(plan: &ExpertPlan, out_len: usize, per_token: usize) -> Option<usize> {
    let tokens = out_len
        .checked_div(per_token)
        .filter(|_| out_len.is_multiple_of(per_token))?;
    sorts_routes(tokens.checked_mul(plan.active)?, plan.experts).then_some(tokens)
}

/// Record fused NVFP4 `SwiGLU`: the sorted kernels for prompt-width batches, otherwise the
/// per-output or compacted grouped forms.
fn swiglu_nvfp4(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    operands: prompt::Operands<'_>,
    (gate, up, inputs): (prompt::Nvfp4Bank<'_>, prompt::Nvfp4Bank<'_>, Nvfp4Inputs),
    staging: (Option<Buffer<'_, f32>>, RouteCompaction),
) -> Result<ExpertSwigluRecorded> {
    let Some(tokens) = plan
        .active
        .checked_mul(plan.rows)
        .and_then(|per_token| prompt_tokens(plan, operands.0.len(), per_token))
    else {
        return experts_swiglu_nvfp4(ordinal, recording, plan, operands, gate, up, staging);
    };
    let Some(entries) = entries(ordinal)? else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    prompt::swiglu(
        recording,
        &entries,
        (plan, tokens),
        operands,
        (gate, up, inputs),
        staging,
    )
}

/// The inputs contract of a gate and up projection that read the same activations: NVFP4 only
/// when both were calibrated against it.
const fn shared_inputs(gate: Nvfp4Inputs, up: Nvfp4Inputs) -> Nvfp4Inputs {
    match (gate, up) {
        (Nvfp4Inputs::Nvfp4, Nvfp4Inputs::Nvfp4) => Nvfp4Inputs::Nvfp4,
        _ => Nvfp4Inputs::Float,
    }
}

/// Record fused `silu(gate(x)) * up(x)` over two matched packed expert banks.
pub(super) fn experts_swiglu(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    (gate, up): (ExpertWeight<'_>, ExpertWeight<'_>),
    scratch: Option<Buffer<'_, f32>>,
    compaction: RouteCompaction,
) -> Result<ExpertSwigluRecorded> {
    if let (
        ExpertWeight::Nvfp4 {
            codes: g_codes,
            scales: g_scales,
            factors: g_factors,
            inputs: g_inputs,
        },
        ExpertWeight::Nvfp4 {
            codes: u_codes,
            scales: u_scales,
            factors: u_factors,
            inputs: u_inputs,
        },
    ) = (gate, up)
    {
        return swiglu_nvfp4(
            ordinal,
            recording,
            plan,
            (out, x, routes),
            (
                (g_codes, g_scales, g_factors),
                (u_codes, u_scales, u_factors),
                shared_inputs(g_inputs, u_inputs),
            ),
            (scratch, compaction),
        );
    }
    let (Some((gate_tag, gate_blocks, block_elems, block_bytes)), Some((up_tag, up_blocks, _, _))) =
        (raw_bank_spec(gate), raw_bank_spec(up))
    else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    if gate_tag != up_tag {
        return Ok(ExpertSwigluRecorded::Unsupported);
    }
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    let per_token = active
        .checked_mul(rows)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::invalid("fused expert plan"))?;
    if !out.len().is_multiple_of(per_token) || experts == 0 {
        return Err(Error::invalid("fused expert output"));
    }
    let tokens = out.len() / per_token;
    if tokens * active >= experts.max(EXPERT_MAJOR_ROWS) {
        return Ok(ExpertSwigluRecorded::Unsupported);
    }
    let expected = experts * rows * (input / block_elems) * block_bytes;
    if x.len() != tokens * if routed_input { active } else { 1 } * input
        || routes.len() != tokens * active * 2
        || !input.is_multiple_of(block_elems)
        || gate_blocks.len() != expected
        || up_blocks.len() != expected
    {
        return Err(Error::invalid("fused expert swiglu operands"));
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    let function = entries
        .functions
        .get(format!("expert_swiglu_{gate_tag}").as_str())
        .ok_or_else(|| Error::invariant("fused expert swiglu entry missing"))?;
    let grid = u32::try_from((out.len() * WARP).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("fused expert swiglu grid"))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(gate_blocks);
    recording.retain(up_blocks);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        grid,
        THREADS,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(routes),
            Argument::buffer(gate_blocks),
            Argument::buffer(up_blocks),
            Argument::I32(index(tokens)?),
            Argument::I32(index(active)?),
            Argument::I32(index(rows)?),
            Argument::I32(index(input)?),
            Argument::I32(i32::from(routed_input)),
            Argument::I32(index(experts)?),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(ExpertSwigluRecorded::Standard)
}

/// Record fused down-projection + weighted combine over a packed expert bank in decode.
pub(super) fn experts_down_combine(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    weight: ExpertWeight<'_>,
    staging: ExpertStaging<'_>,
    compaction: RouteCompaction,
) -> Result<bool> {
    if let ExpertWeight::Nvfp4 {
        codes,
        scales,
        factors,
        inputs,
    } = weight
    {
        if let Some(tokens) = prompt_tokens(plan, out.len(), plan.rows) {
            let Some(entries) = entries(ordinal)? else {
                return Ok(false);
            };
            let (operands, bank) = ((out, x, routes), ((codes, scales, factors), inputs));
            return prompt::down_combine(
                recording,
                &entries,
                (plan, tokens),
                operands,
                bank,
                (staging, compaction),
            );
        }
        return experts_down_combine_nvfp4(
            ordinal,
            recording,
            plan,
            (out, x, routes),
            (codes, scales, factors),
            staging,
            compaction,
        );
    }
    let Some((tag, blocks, block_elems, block_bytes)) = raw_bank_spec(weight) else {
        return Ok(false);
    };
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    if !routed_input || experts == 0 || active == 0 || rows == 0 || !out.len().is_multiple_of(rows)
    {
        return Ok(false);
    }
    let tokens = out.len() / rows;
    if tokens == 0 || tokens * active >= experts.max(EXPERT_MAJOR_ROWS) {
        return Ok(false);
    }
    let cells = experts * rows;
    let expected = cells * (input / block_elems) * block_bytes;
    if x.len() != tokens * active * input
        || routes.len() != tokens * active * 2
        || !input.is_multiple_of(block_elems)
        || blocks.len() != expected
    {
        return Err(Error::invalid("fused expert down combine operands"));
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let entry_name = format!("expert_down_combine_{tag}");
    let function = entries
        .functions
        .get(entry_name.as_str())
        .ok_or_else(|| Error::invariant("fused expert down combine entry missing"))?;
    let grid = u32::try_from((tokens * rows * WARP).div_ceil(DOWN_COMBINE_THREADS as usize))
        .map_err(|_| Error::invalid("fused expert down combine grid"))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(blocks);
    let arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(routes),
        Argument::buffer(blocks),
        Argument::I32(index(tokens)?),
        Argument::I32(index(active)?),
        Argument::I32(index(rows)?),
        Argument::I32(index(input)?),
        Argument::I32(index(experts)?),
    ];
    LaunchSpec::grid_1d(Arc::clone(function), grid, DOWN_COMBINE_THREADS, arguments)
        .with_dependent(entries.pdl)
        .record(recording, Vec::new())?;
    Ok(true)
}

fn experts_swiglu_nvfp4(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    (g_codes, g_scales, g_factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    (u_codes, u_scales, u_factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    (scratch, compaction): (Option<Buffer<'_, f32>>, RouteCompaction),
) -> Result<ExpertSwigluRecorded> {
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    let per_token = active
        .checked_mul(rows)
        .filter(|&n| n > 0)
        .ok_or_else(|| Error::invalid("fused NVFP4 expert plan"))?;
    if !out.len().is_multiple_of(per_token) || experts == 0 {
        return Err(Error::invalid("fused NVFP4 expert output"));
    }
    let tokens = out.len() / per_token;
    if tokens * active >= experts.max(EXPERT_MAJOR_ROWS) {
        return Ok(ExpertSwigluRecorded::Unsupported);
    }
    let x_rows = tokens * if routed_input { active } else { 1 };
    let cells = experts * rows;
    if x.len() != x_rows * input
        || routes.len() != tokens * active * 2
        || !input.is_multiple_of(BLOCK)
        || g_codes.len() != cells * input / 2
        || g_scales.len() != cells * input / NVFP4_GROUP
        || g_factors.len() != experts
        || u_codes.len() != cells * input / 2
        || u_scales.len() != cells * input / NVFP4_GROUP
        || u_factors.len() != experts
    {
        return Err(Error::invalid("fused NVFP4 expert swiglu operands"));
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(ExpertSwigluRecorded::Unsupported);
    };
    if let Some(scratch) = scratch
        && scratch.len() >= GROUPED_META_ELEMENTS
        && (GROUPED_MIN_TOKENS..=GROUPED_MAX_TOKENS).contains(&tokens)
        && tokens * active <= GROUPED_MAX_PAIRS
        && tokens * active <= GROUPED_MAX_UNIQUE
        && rows.is_multiple_of(GROUPED_ROW_TILE)
        && input.is_multiple_of(GROUPED_K_STEP)
    {
        record_grouped_swiglu_nvfp4(
            recording,
            &entries,
            plan,
            (out, x, routes, scratch),
            (g_codes, g_scales, g_factors),
            (u_codes, u_scales, u_factors),
            (tokens, compaction),
        )?;
        return Ok(ExpertSwigluRecorded::GroupedCompacted);
    }
    let function = entries
        .functions
        .get("expert_swiglu_nvfp4")
        .ok_or_else(|| Error::invariant("fused NVFP4 expert swiglu entry missing"))?;
    let grid = u32::try_from((out.len() * WARP).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("fused NVFP4 expert swiglu grid"))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(g_codes);
    recording.retain(g_scales);
    recording.retain(g_factors);
    recording.retain(u_codes);
    recording.retain(u_scales);
    recording.retain(u_factors);
    let arguments = vec![
        Argument::buffer(out),
        Argument::buffer(x),
        Argument::buffer(routes),
        Argument::buffer(g_codes),
        Argument::buffer(g_scales),
        Argument::buffer(g_factors),
        Argument::buffer(u_codes),
        Argument::buffer(u_scales),
        Argument::buffer(u_factors),
        Argument::I32(index(tokens)?),
        Argument::I32(index(active)?),
        Argument::I32(index(rows)?),
        Argument::I32(index(input)?),
        Argument::I32(i32::from(routed_input)),
        Argument::I32(index(experts)?),
    ];
    LaunchSpec::grid_1d(Arc::clone(function), grid, THREADS, arguments)
        .with_dependent(entries.pdl)
        .record(recording, Vec::new())?;
    Ok(ExpertSwigluRecorded::Standard)
}

fn record_compact_routes(
    recording: &Recording<'_>,
    entries: &Entries,
    meta: Buffer<'_, f32>,
    routes: Buffer<'_, f32>,
    (tokens, active, experts): (usize, usize, usize),
) -> Result<()> {
    let compact_fn = entries
        .functions
        .get("expert_compact_routes")
        .ok_or_else(|| Error::invariant("expert compact routes entry missing"))?;
    recording.retain(meta);
    recording.retain(routes);
    LaunchSpec::grid_1d(
        Arc::clone(compact_fn),
        1,
        GROUPED_THREADS,
        vec![
            Argument::buffer(meta),
            Argument::buffer(routes),
            Argument::I32(index(tokens)?),
            Argument::I32(index(active)?),
            Argument::I32(index(experts)?),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(())
}

fn record_grouped_swiglu_nvfp4(
    recording: &Recording<'_>,
    entries: &Entries,
    plan: &ExpertPlan,
    (out, x, routes, scratch): (
        Buffer<'_, f32>,
        Buffer<'_, f32>,
        Buffer<'_, f32>,
        Buffer<'_, f32>,
    ),
    (g_codes, g_scales, g_factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    (u_codes, u_scales, u_factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    (tokens, compaction): (usize, RouteCompaction),
) -> Result<bool> {
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    let meta = scratch.slice(0..GROUPED_META_ELEMENTS)?;
    if compaction == RouteCompaction::Compact {
        record_compact_routes(recording, entries, meta, routes, (tokens, active, experts))?;
    } else {
        recording.retain(meta);
    }
    let entry_name = if input.is_multiple_of(GROUPED_K_STEP_256) {
        "expert_grouped_swiglu_nvfp4_256"
    } else {
        "expert_grouped_swiglu_nvfp4"
    };
    let function = entries
        .functions
        .get(entry_name)
        .ok_or_else(|| Error::invariant("grouped NVFP4 expert swiglu entry missing"))?;
    let max_unique = experts.min(tokens * active).min(GROUPED_MAX_UNIQUE);
    let grid = u32::try_from(max_unique * (rows / GROUPED_ROW_TILE))
        .map_err(|_| Error::invalid("grouped NVFP4 expert swiglu grid"))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(g_codes);
    recording.retain(g_scales);
    recording.retain(g_factors);
    recording.retain(u_codes);
    recording.retain(u_scales);
    recording.retain(u_factors);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        grid,
        GROUPED_THREADS,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(meta),
            Argument::buffer(g_codes),
            Argument::buffer(g_scales),
            Argument::buffer(g_factors),
            Argument::buffer(u_codes),
            Argument::buffer(u_scales),
            Argument::buffer(u_factors),
            Argument::I32(index(active)?),
            Argument::I32(index(rows)?),
            Argument::I32(index(input)?),
            Argument::I32(i32::from(routed_input)),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

fn experts_down_combine_nvfp4(
    ordinal: usize,
    recording: &Recording<'_>,
    plan: &ExpertPlan,
    (out, x, routes): (Buffer<'_, f32>, Buffer<'_, f32>, Buffer<'_, f32>),
    (codes, scales, factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    staging: ExpertStaging<'_>,
    compaction: RouteCompaction,
) -> Result<bool> {
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        routed_input,
    } = *plan;
    if !routed_input || experts == 0 || active == 0 || rows == 0 || !out.len().is_multiple_of(rows)
    {
        return Ok(false);
    }
    let tokens = out.len() / rows;
    if tokens == 0 || tokens * active >= experts.max(EXPERT_MAJOR_ROWS) {
        return Ok(false);
    }
    let cells = experts * rows;
    if x.len() != tokens * active * input
        || routes.len() != tokens * active * 2
        || !input.is_multiple_of(BLOCK)
        || codes.len() != cells * input / 2
        || scales.len() != cells * input / NVFP4_GROUP
        || factors.len() != experts
    {
        return Err(Error::invalid("fused NVFP4 expert down combine operands"));
    }
    let Some(entries) = entries(ordinal)? else {
        return Ok(false);
    };
    let scratch = staging.scratch;
    let needed_scratch = tokens
        .checked_mul(active)
        .and_then(|pairs| pairs.checked_mul(rows))
        .and_then(|staged| staged.checked_add(GROUPED_META_ELEMENTS));
    if let Some(scratch) = scratch
        && needed_scratch.is_some_and(|need| scratch.len() >= need)
        && (GROUPED_MIN_TOKENS..=GROUPED_MAX_TOKENS).contains(&tokens)
        && tokens * active <= GROUPED_MAX_PAIRS.min(GROUPED_MAX_UNIQUE)
        && rows.is_multiple_of(GROUPED_DOWN_ROW_TILE)
        && input.is_multiple_of(GROUPED_K_STEP)
    {
        return record_grouped_down_combine_nvfp4(
            recording,
            &entries,
            plan,
            (out, x, routes, scratch),
            (codes, scales, factors),
            tokens,
            compaction,
        );
    }
    let function = entries
        .functions
        .get("expert_down_combine_nvfp4")
        .ok_or_else(|| Error::invariant("fused NVFP4 expert down combine entry missing"))?;
    let split_expert =
        tokens * rows <= SPLIT_EXPERT_MAX_OUTPUTS && active >= SPLIT_EXPERT_MIN_ACTIVE;
    let (grid, threads) = if split_expert {
        let rows_per_cta = (SPLIT_EXPERT_THREADS as usize) / (2 * WARP);
        (
            u32::try_from((tokens * rows).div_ceil(rows_per_cta))
                .map_err(|_| Error::invalid("fused NVFP4 expert down combine grid"))?,
            SPLIT_EXPERT_THREADS,
        )
    } else {
        (
            u32::try_from((tokens * rows * WARP).div_ceil(DOWN_COMBINE_THREADS as usize))
                .map_err(|_| Error::invalid("fused NVFP4 expert down combine grid"))?,
            DOWN_COMBINE_THREADS,
        )
    };
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(codes);
    recording.retain(scales);
    recording.retain(factors);
    LaunchSpec::grid_1d(
        Arc::clone(function),
        grid,
        threads,
        vec![
            Argument::buffer(out),
            Argument::buffer(x),
            Argument::buffer(routes),
            Argument::buffer(codes),
            Argument::buffer(scales),
            Argument::buffer(factors),
            Argument::I32(index(tokens)?),
            Argument::I32(index(active)?),
            Argument::I32(index(rows)?),
            Argument::I32(index(input)?),
            Argument::I32(index(experts)?),
        ],
    )
    .with_dependent(entries.pdl)
    .record(recording, Vec::new())?;
    Ok(true)
}

fn record_grouped_down_combine_nvfp4(
    recording: &Recording<'_>,
    entries: &Entries,
    plan: &ExpertPlan,
    (out, x, routes, scratch): (
        Buffer<'_, f32>,
        Buffer<'_, f32>,
        Buffer<'_, f32>,
        Buffer<'_, f32>,
    ),
    (codes, scales, factors): (Buffer<'_, u8>, Buffer<'_, u8>, Buffer<'_, f32>),
    tokens: usize,
    compaction: RouteCompaction,
) -> Result<bool> {
    let ExpertPlan {
        experts,
        active,
        rows,
        input,
        ..
    } = *plan;
    let meta = scratch.slice(0..GROUPED_META_ELEMENTS)?;
    let staged =
        scratch.slice(GROUPED_META_ELEMENTS..GROUPED_META_ELEMENTS + tokens * active * rows)?;
    if compaction == RouteCompaction::Compact {
        record_compact_routes(recording, entries, meta, routes, (tokens, active, experts))?;
    } else {
        recording.retain(meta);
    }
    let down_entry = if input.is_multiple_of(GROUPED_K_STEP_256) {
        "expert_grouped_down_nvfp4_256"
    } else {
        "expert_grouped_down_nvfp4"
    };
    let down_fn = entries
        .functions
        .get(down_entry)
        .ok_or_else(|| Error::invariant("grouped NVFP4 expert down entry missing"))?;
    let combine_fn = entries
        .functions
        .get("expert_combine_routes")
        .ok_or_else(|| Error::invariant("expert combine routes entry missing"))?;
    let max_unique = experts.min(tokens * active).min(GROUPED_MAX_UNIQUE);
    let down_grid = u32::try_from(max_unique * (rows / GROUPED_DOWN_ROW_TILE))
        .map_err(|_| Error::invalid("grouped NVFP4 expert down grid"))?;
    let combine_grid = u32::try_from((tokens * rows).div_ceil(THREADS as usize))
        .map_err(|_| Error::invalid("expert combine routes grid"))?;
    recording.retain(out);
    recording.retain(x);
    recording.retain(routes);
    recording.retain(staged);
    recording.retain(codes);
    recording.retain(scales);
    recording.retain(factors);
    let down_args = vec![
        Argument::buffer(staged),
        Argument::buffer(x),
        Argument::buffer(meta),
        Argument::buffer(codes),
        Argument::buffer(scales),
        Argument::buffer(factors),
        Argument::I32(index(rows)?),
        Argument::I32(index(input)?),
    ];
    LaunchSpec::grid_1d(Arc::clone(down_fn), down_grid, GROUPED_THREADS, down_args)
        .with_dependent(entries.pdl)
        .record(recording, Vec::new())?;
    let combine_args = vec![
        Argument::buffer(out),
        Argument::buffer(staged),
        Argument::buffer(routes),
        Argument::I32(index(tokens)?),
        Argument::I32(index(active)?),
        Argument::I32(index(rows)?),
    ];
    LaunchSpec::grid_1d(Arc::clone(combine_fn), combine_grid, THREADS, combine_args)
        .with_dependent(entries.pdl)
        .record(recording, Vec::new())?;
    Ok(true)
}

fn fp8_bank_arguments(
    recording: &Recording<'_>,
    weight: ExpertWeight<'_>,
    (cells, input): (usize, usize),
    head: &[Argument],
) -> Result<(&'static str, Vec<Argument>)> {
    match weight {
        ExpertWeight::Fp8Channel {
            weight,
            scales,
            quantized_inputs,
        } => {
            if weight.len() != cells * input || scales.len() != cells {
                return Err(Error::invalid("FP8 channel expert bank extents"));
            }
            recording.retain(weight);
            recording.retain(scales);
            let mut arguments = head.to_vec();
            arguments.extend([
                Argument::buffer(weight),
                Argument::buffer(scales),
                Argument::I32(i32::from(quantized_inputs)),
            ]);
            Ok(("expert_fp8_channel", arguments))
        }
        ExpertWeight::Fp8Block {
            weight,
            scales,
            block_columns,
            quantized_inputs,
        } => {
            if block_columns == 0
                || !input.is_multiple_of(block_columns)
                || weight.len() != cells * input
                || scales.len() != cells * (input / block_columns)
            {
                return Err(Error::invalid("FP8 block expert bank extents"));
            }
            recording.retain(weight);
            recording.retain(scales);
            let mut arguments = head.to_vec();
            arguments.extend([
                Argument::buffer(weight),
                Argument::buffer(scales),
                Argument::I32(index(block_columns)?),
                Argument::I32(i32::from(quantized_inputs)),
            ]);
            Ok(("expert_fp8_block", arguments))
        }
        _ => Err(Error::invariant("not an FP8 expert bank")),
    }
}

/// The entry and the bank's arguments after the shared `head`, with the bank's extents checked.
fn bank_arguments(
    recording: &Recording<'_>,
    weight: ExpertWeight<'_>,
    (experts, cells, input): (usize, usize, usize),
    head: &[Argument],
) -> Result<(&'static str, Vec<Argument>)> {
    Ok(match weight {
        ExpertWeight::Dense(weights) => {
            if weights.len() != cells * input {
                return Err(Error::invalid("dense expert bank extents"));
            }
            recording.retain(weights);
            let mut arguments = head.to_vec();
            arguments.push(Argument::buffer(weights));
            ("expert_bf16", arguments)
        }
        ExpertWeight::Nvfp4 {
            codes,
            scales,
            factors,
            ..
        } => {
            if codes.len() != cells * input / 2
                || scales.len() != cells * input / NVFP4_GROUP
                || factors.len() != experts
            {
                return Err(Error::invalid("NVFP4 expert bank extents"));
            }
            recording.retain(codes);
            recording.retain(scales);
            recording.retain(factors);
            let mut arguments = head.to_vec();
            arguments.extend([
                Argument::buffer(codes),
                Argument::buffer(scales),
                Argument::buffer(factors),
            ]);
            ("expert_nvfp4", arguments)
        }
        ExpertWeight::Mxfp8 { weight, scales } => {
            if weight.len() != cells * input || scales.len() != cells * input / BLOCK {
                return Err(Error::invalid("MXFP8 expert bank extents"));
            }
            recording.retain(weight);
            recording.retain(scales);
            let mut arguments = head.to_vec();
            arguments.extend([Argument::buffer(weight), Argument::buffer(scales)]);
            ("expert_mxfp8", arguments)
        }
        ExpertWeight::Fp8Channel { .. } | ExpertWeight::Fp8Block { .. } => {
            fp8_bank_arguments(recording, weight, (cells, input), head)?
        }
        ExpertWeight::Q8_0 { blocks } => {
            if blocks.len() != cells * input / BLOCK * Q8_BYTES {
                return Err(Error::invalid("Q8_0 expert bank extents"));
            }
            recording.retain(blocks);
            let mut arguments = head.to_vec();
            arguments.push(Argument::buffer(blocks));
            ("expert_q8_0", arguments)
        }
        ExpertWeight::GroupedInt { blocks, format } => {
            let (entry, block_elems, block_bytes) = match format {
                GroupedIntFormat::Q8_0 => ("expert_q8_0", BLOCK, Q8_BYTES),
                GroupedIntFormat::Q4K => ("expert_q4_k", K_BLOCK, Q4_K_BYTES),
                GroupedIntFormat::Q5K => ("expert_q5_k", K_BLOCK, Q5_K_BYTES),
                GroupedIntFormat::Q6K => ("expert_q6_k", K_BLOCK, Q6_K_BYTES),
                GroupedIntFormat::Iq4Nl => ("expert_iq4_nl", BLOCK, IQ4_NL_BYTES),
                GroupedIntFormat::Iq4Xs => ("expert_iq4_xs", K_BLOCK, IQ4_XS_BYTES),
                other => {
                    return Err(Error::unsupported(format!(
                        "CUDA packed expert bank format {}",
                        other.label()
                    )));
                }
            };
            if !input.is_multiple_of(block_elems)
                || blocks.len() != cells * (input / block_elems) * block_bytes
            {
                return Err(Error::invalid("grouped-int expert bank extents"));
            }
            recording.retain(blocks);
            let mut arguments = head.to_vec();
            arguments.push(Argument::buffer(blocks));
            (entry, arguments)
        }
    })
}
