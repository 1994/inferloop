//! Prompt-width routed NVFP4 experts (route sort, grouped tensor-core `SwiGLU` and down
//! projection, combine) against an F64 reference over the same bytes: BF16 activations for
//! banks calibrated against float activations, and for banks calibrated against NVFP4 activations
//! on an SM120 FP4 tensor core, the kernels' NVFP4 activation encoding for wide tables whose input
//! is a whole number of 128-column steps.
use super::nvfp4_reference::{e4m3_signed, w4a4_row};
use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device, bf16};
use crate::contract::kernels::{
    ExpertStaging, ExpertSwigluRecorded, ExpertWeight, Moe, Nvfp4Inputs, RouteCompaction,
};
use crate::contract::plan::{ExpertPlan, RoutePlan};
use crate::contract::recording::Recording;
use infer_core::Result;

/// Experts, active experts, weight rows and input columns: whole 128-row tiles, eight 64-column
/// steps, and four routes per token.
const EXPERTS: usize = 64;
const ACTIVE: usize = 4;
const ROWS: usize = 256;
const INPUT: usize = 512;
/// Input columns a multiple of 64 but not of 128 or 256: wide tables only, through the 64-column
/// fused `SwiGLU` kernel.
const INPUT_K64: usize = 320;
/// Distinct row magnitudes of the test activations, cycling through `ROW_GAINS` steps.
const ROW_GAINS: usize = 5;

/// The magnitude of activation row `row`: 1, 1.5, 2, 2.5 or 3.
fn row_gain(row: usize) -> f32 {
    small(row % ROW_GAINS).mul_add(0.5, 1.0)
}

/// Which tile a batch sorts into.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Table {
    Narrow,
    Wide,
}

/// Wide batches checked at `INPUT_K64`.
const TOKENS_K64: [usize; 2] = [300, 1100];
/// From the narrowest batch the sorted path takes (`tokens * active == experts`), through 8-pair
/// narrow tables (16 tokens with partial tiles; 200 with experts over a full and a partial tile),
/// to wide tables whose experts hold several whole and partial 32-pair tiles.
const TOKENS: [(usize, Table); 4] = [
    (16, Table::Narrow),
    (200, Table::Narrow),
    (300, Table::Wide),
    (1100, Table::Wide),
];
/// Columns of one W4A4 step: wide tables run W4A4 when `input` is a multiple.
const FP4_STEP: usize = 128;
/// Every this many tokens, one route names no expert (a padding row under sigmoid routing).
const UNROUTED_EVERY: usize = 7;
/// Scratch elements of the route compaction check: its sorted table fits with room to spare.
const SCRATCH: usize = 1 << 16;
const E2M1: [f64; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
/// Relative to each output's peak magnitude: F32 accumulation over `INPUT` products.
const TOLERANCE: f64 = 1e-4;

/// Largest relative error of rounding to BF16, whose significand has eight bits.
const BF16_ROUNDOFF: f64 = 1.0 / 256.0;

fn small(index: usize) -> f32 {
    f32::from(u16::try_from(index).expect("small test value"))
}

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

/// One NVFP4 bank with its exactly decoded `[experts, rows, input]` values.
struct Bank {
    input: usize,
    inputs: Nvfp4Inputs,
    codes: Allocation<u8>,
    scales: Allocation<u8>,
    factors: Allocation<f32>,
    values: Vec<f64>,
}

impl Bank {
    fn new(
        device: &Device,
        seed: usize,
        factor: f32,
        (input, inputs): (usize, Nvfp4Inputs),
    ) -> Self {
        let cells = EXPERTS * ROWS;
        let codes: Vec<u8> = (0..cells * input / 2)
            .map(|i| u8::try_from((i * 131 + seed * 7919) % 251).expect("byte"))
            .collect();
        // Moderate E4M3 scales, no NaN codes. The W4A16 kernels decode signed scales, so a third
        // are negative there; a W4A4 checkpoint's scales are non-negative, and the FP4 tensor
        // core reads them unsigned (`ue4m3`).
        let negative = |i: usize| match inputs {
            Nvfp4Inputs::Float => (i % 3 / 2) << 7,
            Nvfp4Inputs::Nvfp4 => 0,
        };
        let scales: Vec<u8> = (0..cells * input / 16)
            .map(|i| u8::try_from(0x30 | ((i * 37 + seed) % 16) | negative(i)).expect("byte"))
            .collect();
        let factors: Vec<f32> = (0..EXPERTS)
            .map(|e| small(e).mul_add(0.0004, factor))
            .collect();
        let mut values = Vec::with_capacity(cells * input);
        for cell in 0..cells {
            let expert_factor = f64::from(factors[cell / ROWS]);
            for col in 0..input {
                let element = cell * input + col;
                let byte = codes[element / 2];
                let code = if col % 2 == 0 { byte & 15 } else { byte >> 4 };
                let magnitude = E2M1[usize::from(code & 7)];
                let value = if code & 8 == 0 { magnitude } else { -magnitude };
                let scale = f64::from(e4m3_signed(scales[element / 16]));
                values.push(value * scale * expert_factor);
            }
        }
        Self {
            input,
            inputs,
            codes: device.upload(codes).expect("codes"),
            scales: device.upload(scales).expect("scales"),
            factors: device.upload(factors).expect("factors"),
            values,
        }
    }

    fn weight(&self) -> ExpertWeight<'_> {
        ExpertWeight::Nvfp4 {
            codes: self.codes.buffer(),
            scales: self.scales.buffer(),
            factors: self.factors.buffer(),
            inputs: self.inputs,
        }
    }

    /// The product of `expert`'s weight row `row` and activations `x`.
    fn dot(&self, expert: usize, row: usize, x: &[f64]) -> f64 {
        let base = (expert * ROWS + row) * self.input;
        (0..self.input)
            .map(|col| self.values[base + col] * x[col])
            .sum()
    }
}

/// The activations the kernels multiply for `rows` (each `input` wide): their NVFP4 encoding when
/// `w4a4`, else BF16 rounding.
fn activations(rows: &[f32], input: usize, w4a4: bool) -> Vec<f64> {
    if w4a4 {
        rows.chunks(input).flat_map(w4a4_row).collect()
    } else {
        rows.iter()
            .map(|&value| f64::from(bf16::from_f32(value).to_f32()))
            .collect()
    }
}

/// `[tokens, active]` expert ids then weights; distinct per token, one unrouted pair every
/// `UNROUTED_EVERY` tokens.
fn routes(tokens: usize) -> Vec<(Option<usize>, f32)> {
    (0..tokens * ACTIVE)
        .map(|pair| {
            let (token, rank) = (pair / ACTIVE, pair % ACTIVE);
            if rank == ACTIVE - 1 && token % UNROUTED_EVERY == 0 {
                return (None, 0.0);
            }
            (
                Some((token * 5 + rank * 17) % EXPERTS),
                small(rank + 1) * 0.1,
            )
        })
        .collect()
}

/// Compare within `TOLERANCE` of the peak, plus each value's own `rounding` bound when given.
fn check_close(label: &str, actual: &[f32], expected: &[Option<f64>], rounding: Option<&[f64]>) {
    let peak = expected
        .iter()
        .flatten()
        .fold(1.0f64, |p, v| p.max(v.abs()));
    for (index, (&got, want)) in actual.iter().zip(expected).enumerate() {
        if let Some(want) = want {
            let bound = rounding.map_or(0.0, |bounds| bounds[index]);
            assert!(
                (f64::from(got) - want).abs() <= TOLERANCE.mul_add(peak, bound),
                "{label} mismatch at {index}: {got} vs {want} (peak {peak})"
            );
        }
    }
}

/// Reference outputs of one prompt; an unrouted pair has none.
struct Expected {
    swiglu: Vec<Option<f64>>,
    combined: Vec<Option<f64>>,
    /// Error the combine may add per value because W4A4 stages each pair as BF16.
    rounding: Vec<f64>,
}

impl Expected {
    fn new(
        (gate, up): (&Bank, &Bank),
        routed: &[(Option<usize>, f32)],
        [xa, rxa]: [Vec<f64>; 2],
    ) -> Self {
        let input = gate.input;
        let values = routed.len() / ACTIVE * ROWS;
        let mut expected = Self {
            swiglu: Vec::with_capacity(routed.len() * ROWS),
            combined: vec![Some(0.0); values],
            rounding: vec![0.0; values],
        };
        for (pair, &(id, weight)) in routed.iter().enumerate() {
            let token = pair / ACTIVE;
            for row in 0..ROWS {
                let Some(expert) = id else {
                    expected.swiglu.push(None);
                    continue;
                };
                let shared = &xa[token * input..(token + 1) * input];
                let g = gate.dot(expert, row, shared);
                let u = up.dot(expert, row, shared);
                expected.swiglu.push(Some(g / (1.0 + (-g).exp()) * u));
                let d = gate.dot(expert, row, &rxa[pair * input..(pair + 1) * input]);
                let at = token * ROWS + row;
                let term = f64::from(weight) * d;
                expected.combined[at] = expected.combined[at].map(|sum| sum + term);
                expected.rounding[at] = term.abs().mul_add(BF16_ROUNDOFF, expected.rounding[at]);
            }
        }
        expected
    }
}

fn check_tokens(
    device: &Device,
    moe: &dyn Moe,
    (gate, up): (&Bank, &Bank),
    (tokens, table): (usize, Table),
    native_fp4: bool,
) {
    let input = gate.input;
    let w4a4 = native_fp4
        && gate.inputs == Nvfp4Inputs::Nvfp4
        && table == Table::Wide
        && input.is_multiple_of(FP4_STEP);
    let routed = routes(tokens);
    let mut table = Vec::with_capacity(tokens * ACTIVE * 2);
    for token in 0..tokens {
        let ranks = &routed[token * ACTIVE..(token + 1) * ACTIVE];
        table.extend(ranks.iter().map(|(id, _)| id.map_or(-1.0, small)));
        table.extend(ranks.iter().map(|&(_, weight)| weight));
    }
    // Each row has its own magnitude, so the W4A4 encoding's per-row scales differ and a row
    // read with another row's scale is caught.
    let x: Vec<f32> = (0..tokens * input)
        .map(|i| small(i % 29).mul_add(0.004, -0.056) * row_gain(i / input))
        .collect();
    let rx: Vec<f32> = (0..tokens * ACTIVE * input)
        .map(|i| small(i % 23).mul_add(0.005, -0.055) * row_gain(i / input))
        .collect();
    let d_x = device.upload(x.clone()).expect("x");
    let d_pair_inputs = device.upload(rx.clone()).expect("routed x");
    let d_table = device.upload(table).expect("routes");
    // Staging starts as stale NaN, as a reused arena slot may: an unrouted pair is never
    // written, so the combine must skip it rather than weight it by zero.
    let d_swiglu = device
        .upload(vec![f32::NAN; tokens * ACTIVE * ROWS])
        .expect("swiglu out");
    let d_pairs = device
        .upload(vec![f32::NAN; tokens * ACTIVE * ROWS])
        .expect("pair outputs");
    let d_out = device.zeros::<f32>(tokens * ROWS).expect("combined out");
    let plan = |routed_input| ExpertPlan {
        experts: EXPERTS,
        active: ACTIVE,
        rows: ROWS,
        input,
        routed_input,
    };
    // Scratch as the pool quotes it, so wide tables have room for the NVFP4 input encoding.
    let need = [false, true]
        .into_iter()
        .filter_map(|routed_input| plan(routed_input).sorted_routes_elements(tokens))
        .max()
        .expect("scratch quote");
    let d_scratch = device.zeros::<f32>(need).expect("scratch");
    run_graph(device, |record| {
        let swiglu = moe.experts_swiglu(
            record,
            &plan(false),
            (d_swiglu.buffer(), d_x.buffer(), d_table.buffer()),
            (gate.weight(), up.weight()),
            Some(d_scratch.buffer()),
        )?;
        let down = moe.experts_down_combine(
            record,
            &plan(true),
            (d_out.buffer(), d_pair_inputs.buffer(), d_table.buffer()),
            gate.weight(),
            ExpertStaging {
                scratch: Some(d_scratch.buffer()),
                pairs: Some(d_pairs.buffer()),
            },
            RouteCompaction::ReuseScratch,
        )?;
        assert_eq!(
            swiglu,
            ExpertSwigluRecorded::GroupedCompacted,
            "sorted SwiGLU at {tokens}"
        );
        assert!(down, "sorted down + combine at {tokens}");
        Ok(())
    })
    .expect("prompt-width experts");
    let expected = Expected::new(
        (gate, up),
        &routed,
        [&x, &rx].map(|rows| activations(rows, input, w4a4)),
    );
    check_close(
        &format!("swiglu t{tokens} w4a4={w4a4}"),
        &device.read(&d_swiglu).expect("read"),
        &expected.swiglu,
        None,
    );
    check_close(
        &format!("combine t{tokens} w4a4={w4a4}"),
        &device.read(&d_out).expect("read"),
        &expected.combined,
        w4a4.then_some(expected.rounding.as_slice()),
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_prompt_width_nvfp4_experts_match_reference() {
    let (device, arch) = Device::open(0).expect("open CUDA device 0");
    let native_fp4 = arch.supports_native_fp4_mma();
    let moe = &kernels(0).moe;
    for inputs in [Nvfp4Inputs::Float, Nvfp4Inputs::Nvfp4] {
        let gate = Bank::new(&device, 19, 0.05, (INPUT, inputs));
        let up = Bank::new(&device, 41, 0.04, (INPUT, inputs));
        for case in TOKENS {
            check_tokens(&device, moe.as_ref(), (&gate, &up), case, native_fp4);
        }
    }
    let gate = Bank::new(&device, 23, 0.05, (INPUT_K64, Nvfp4Inputs::Nvfp4));
    let up = Bank::new(&device, 43, 0.04, (INPUT_K64, Nvfp4Inputs::Nvfp4));
    for tokens in TOKENS_K64 {
        check_tokens(
            &device,
            moe.as_ref(),
            (&gate, &up),
            (tokens, Table::Wide),
            native_fp4,
        );
    }
}

/// At the narrowest sorted width the fused route + compaction declines, since its grouped table
/// and the sorted table share scratch and a layer must take exactly one of them.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn fatbin_route_compaction_declines_sorted_width() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let moe = &kernels(0).moe;
    let tokens = EXPERTS / ACTIVE;
    let plan = RoutePlan {
        experts: EXPERTS,
        active: ACTIVE,
        normalize: true,
    };
    let scores = device.zeros::<f32>(tokens * EXPERTS).expect("scores");
    let out = device.zeros::<f32>(tokens * ACTIVE * 2).expect("routes");
    let scratch = device.zeros::<f32>(SCRATCH).expect("scratch");
    let narrower = device.zeros::<f32>((tokens - 1) * EXPERTS).expect("scores");
    let narrower_out = device
        .zeros::<f32>((tokens - 1) * ACTIVE * 2)
        .expect("routes");
    run_graph(&device, |record| {
        let sorted = moe.route_and_compact(
            record,
            &plan,
            out.buffer(),
            scores.buffer(),
            scratch.buffer(),
        )?;
        let grouped = moe.route_and_compact(
            record,
            &plan,
            narrower_out.buffer(),
            narrower.buffer(),
            scratch.buffer(),
        )?;
        assert!(!sorted, "compaction at the sorted width {tokens}");
        assert!(grouped, "compaction just below the sorted width");
        Ok(())
    })
    .expect("route compaction");
}
