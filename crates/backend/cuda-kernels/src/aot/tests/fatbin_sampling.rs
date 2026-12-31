//! `core_sample_rows` against host sampling and an independent F64 reference.
use super::super::sampling::{SAMPLE_DRAFT_WORDS, SAMPLE_RESULT_WORDS, SAMPLE_ROW_WORDS};
use crate::aot::kernels;
use crate::aot::runtime::Device;
use crate::contract::plan::SamplePlan;
use infer_ir::Sampling;
use infer_kernel_api::abi::{self, SampleRow, SampleStatus};
use infer_sampling::{
    DraftTable, OneHotOutcome, SamplingHistory, SamplingWorkspace, sample, sampling_uniform,
    verify_drafted, verify_one_hot,
};

/// Qwen3.5's vocabulary: wide enough that the ranked prefix is a small part of the row.
const WIDE_VOCABULARY: usize = 248_320;
/// A vocabulary that is not a multiple of four, so rows take the scalar load path.
const ODD_VOCABULARY: usize = 1_003;
/// Decisions closer than this to a boundary (in probability) may round either way.
const BOUNDARY: f64 = 1e-6;
/// The kernel's ranked prefix: the largest set of whole key bins holding at most this many logits.
const PREFIX_CAPACITY: usize = 1_024;
/// Ordered-key bits below the kernel's histogram bin.
const BIN_SHIFT: u32 = 20;
/// Output words the kernel never writes, to detect skipped rows.
const UNTOUCHED: u32 = 0xdead_beef;
const SEED: u64 = 0x5eed;

/// A deterministic language-model-like row: Gaussian logits with a few dominant tokens.
fn lm_logits(vocabulary: usize, stream: u64) -> Vec<f32> {
    let mut state = stream.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut unit = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        f32::from(u16::try_from(state >> 48).expect("16-bit draw")) / 65_536.0
    };
    let mut logits: Vec<f32> = (0..vocabulary)
        .map(|_| 3.0 * (unit() + unit() + unit() + unit() - 2.0))
        .collect();
    let base = usize::try_from(stream).expect("stream") * 131;
    for spike in 0..8 {
        logits[(base + spike * 7_919) % vocabulary] = 12.0f32.mul_add(unit(), 9.0);
    }
    logits
}

/// Launch rows `[offset, offset + rows)` of `params` over `logits`; returns every output word.
fn launch(
    device: &Device,
    logits: &[f32],
    vocabulary: usize,
    params: &[SampleRow],
    offset: usize,
) -> Vec<u32> {
    let drafts = vec![UNTOUCHED; params.len() * SAMPLE_DRAFT_WORDS];
    launch_drafted(device, logits, vocabulary, (params, drafts), offset)
}

/// [`launch`] with the draft blocks of rows drawn from a distribution.
fn launch_drafted(
    device: &Device,
    logits: &[f32],
    vocabulary: usize,
    (params, drafts): (&[SampleRow], Vec<u32>),
    offset: usize,
) -> Vec<u32> {
    let words: Vec<u32> = params.iter().flat_map(SampleRow::words).collect();
    let d_logits = device.upload(logits.to_vec()).expect("logits");
    let d_params = device.upload(words).expect("params");
    let d_drafts = device.upload(drafts).expect("drafts");
    let d_output = device
        .upload(vec![UNTOUCHED; params.len() * SAMPLE_RESULT_WORDS])
        .expect("output");
    let plan = SamplePlan {
        rows: logits.len() / vocabulary,
        vocabulary,
        offset,
    };
    // The first use loads the modules, which synchronizes and so cannot happen while capturing.
    let kernels = kernels(0);
    let graph = device
        .capture(|recording| {
            kernels.sampling.sample_rows(
                recording,
                &plan,
                (d_params.buffer(), d_drafts.buffer()),
                d_logits.buffer(),
                d_output.buffer(),
            )
        })
        .expect("capture");
    device.submit(&graph).expect("submit");
    device.synchronize().expect("synchronize");
    device.read(&d_output).expect("read")
}

fn run_rows(
    device: &Device,
    logits: &[f32],
    vocabulary: usize,
    rows: &[SampleRow],
) -> Vec<(u32, SampleStatus)> {
    outcomes(&launch(device, logits, vocabulary, rows, 0))
}

fn outcomes(words: &[u32]) -> Vec<(u32, SampleStatus)> {
    words
        .chunks(SAMPLE_RESULT_WORDS)
        .map(|pair| {
            let status =
                SampleStatus::from_code(pair[1]).unwrap_or_else(|| panic!("status {}", pair[1]));
            (pair[0], status)
        })
        .collect()
}

fn ordered_key(value: f32) -> u32 {
    let bits = value.to_bits();
    let sign = 1 << 31;
    if bits < sign { bits | sign } else { !bits }
}

/// How many logits the kernel's ranked prefix holds for `logits`.
fn prefix_length(logits: &[f32]) -> usize {
    let mut bins = vec![0usize; 1 << (u32::BITS - BIN_SHIFT)];
    for &value in logits {
        bins[usize::try_from(ordered_key(value) >> BIN_SHIFT).expect("bin")] += 1;
    }
    let mut held = 0;
    for count in bins.iter().rev() {
        if held + count > PREFIX_CAPACITY {
            break;
        }
        held += count;
    }
    held
}

/// The retained candidates in sampling order with F64 weights, how close any filter decision
/// came to its boundary, and how many ranked entries the filters inspect.
struct Reference {
    retained: Vec<(u32, f64)>,
    sum: f64,
    margin: f64,
    needed: usize,
}

fn reference(logits: &[f32], sampling: &Sampling) -> Reference {
    let mut order: Vec<u32> = (0..u32::try_from(logits.len()).expect("vocabulary")).collect();
    let logit = |token: u32| logits[usize::try_from(token).expect("token")];
    order.sort_by(|&a, &b| logit(b).total_cmp(&logit(a)).then(a.cmp(&b)));
    // Top-k inspects its k entries; a bound at or past the vocabulary keeps every token.
    let mut needed = sampling.top_k.filter(|&k| k < order.len()).unwrap_or(0);
    if needed > 0 {
        order.truncate(needed);
    }
    let maximum = f64::from(logit(order[0]));
    let temperature = f64::from(sampling.temperature);
    let mut retained: Vec<(u32, f64)> = order
        .iter()
        .map(|&token| {
            (
                token,
                ((f64::from(logit(token)) - maximum) / temperature).exp(),
            )
        })
        .collect();
    let mut margin = f64::INFINITY;
    if sampling.min_p > 0.0 {
        let min_p = f64::from(sampling.min_p);
        margin = retained
            .iter()
            .map(|&(_, w)| (w - min_p).abs())
            .fold(margin, f64::min);
        retained.retain(|&(_, w)| w >= min_p);
    }
    let mut sum: f64 = retained.iter().map(|&(_, w)| w).sum();
    if sampling.top_p < 1.0 {
        let threshold = sum * f64::from(sampling.top_p);
        let mut cumulative = 0.0;
        let cut = retained.iter().position(|&(_, w)| {
            let before = cumulative;
            cumulative += w;
            let distance = (cumulative - threshold)
                .abs()
                .min((threshold - before).abs());
            margin = margin.min(distance / sum);
            cumulative >= threshold
        });
        let kept = cut.map_or(retained.len(), |cut| cut + 1);
        retained.truncate(kept);
        needed = needed.max(kept);
        sum = retained.iter().map(|&(_, w)| w).sum();
    }
    Reference {
        retained,
        sum,
        margin,
        needed,
    }
}

impl Reference {
    /// The drawn token, the ranked entries the draw inspects, and its distance from a boundary.
    fn draw(&self, uniform: f64) -> (u32, usize, f64) {
        let mut cumulative = 0.0;
        let mut before = 0.0;
        for (position, &(token, weight)) in self.retained.iter().enumerate() {
            before = cumulative;
            cumulative += weight / self.sum;
            if uniform < cumulative {
                let margin = self.margin.min(uniform - before).min(cumulative - uniform);
                return (token, self.needed.max(position + 1), margin);
            }
        }
        let last = self.retained.len();
        (
            self.retained[last - 1].0,
            self.needed.max(last),
            self.margin.min(uniform - before),
        )
    }

    /// The verification outcome, the ranked entries it inspects, and its distance from a
    /// boundary.
    fn verify(
        &self,
        candidate: u32,
        (acceptance, correction): (f64, f64),
    ) -> (OneHotOutcome, usize, f64) {
        let weight = self
            .retained
            .iter()
            .find(|&&(token, _)| token == candidate)
            .map_or(0.0, |&(_, weight)| weight);
        let margin = self.margin.min((acceptance - weight / self.sum).abs());
        let residual = self.sum - weight;
        if acceptance < weight / self.sum || residual <= 0.0 {
            return (OneHotOutcome::Accepted, self.needed, margin);
        }
        let threshold = correction * residual;
        let mut cumulative = 0.0;
        let mut last = 0;
        for (position, &(token, weight)) in self.retained.iter().enumerate() {
            if token == candidate || weight <= 0.0 {
                continue;
            }
            let before = cumulative;
            cumulative += weight;
            last = token;
            if threshold < cumulative {
                let distance = (threshold - before).min(cumulative - threshold) / residual;
                let needed = self.needed.max(position + 1);
                return (OneHotOutcome::Replaced(token), needed, margin.min(distance));
            }
        }
        let needed = self.needed.max(self.retained.len());
        (
            OneHotOutcome::Replaced(last),
            needed,
            margin.min((threshold - cumulative).abs() / residual),
        )
    }
}

fn sampling(temperature: f32, top_k: Option<usize>, top_p: f32, min_p: f32) -> Sampling {
    Sampling {
        temperature,
        top_k,
        top_p,
        min_p,
        seed: SEED,
        ..Sampling::default()
    }
}

/// Configurations covering each filter alone and the common combinations.
fn configurations() -> Vec<Sampling> {
    vec![
        sampling(0.7, None, 1.0, 0.0),
        sampling(0.7, None, 0.95, 0.0),
        sampling(0.6, Some(20), 0.95, 0.0),
        sampling(1.0, Some(50), 1.0, 0.0),
        sampling(1.0, None, 1.0, 0.05),
        sampling(1.5, None, 0.9, 0.02),
        sampling(0.8, Some(40), 0.9, 0.03),
        sampling(0.9, Some(WIDE_VOCABULARY + 1), 1.0, 0.0),
    ]
}

/// Tally of rows compared exactly, rows too close to a boundary, and fallbacks.
#[derive(Default, Debug)]
struct Tally {
    exact: usize,
    boundary: usize,
    fallback: usize,
}

/// One device decision and what the references expect of it.
struct Case<'a> {
    label: &'a str,
    status: SampleStatus,
    agrees: bool,
    needed: usize,
    prefix: usize,
    margin: f64,
}

impl Tally {
    fn record(&mut self, case: &Case<'_>) {
        let Case {
            label,
            status,
            agrees,
            needed,
            prefix,
            margin,
        } = *case;
        assert_ne!(
            status,
            SampleStatus::Invalid,
            "{label}: finite row rejected"
        );
        if status == SampleStatus::Fallback {
            assert!(
                needed > prefix || margin < BOUNDARY,
                "{label}: fallback needing {needed} of a {prefix}-entry prefix"
            );
            self.fallback += 1;
        } else if margin < BOUNDARY {
            self.boundary += 1;
        } else {
            assert!(
                agrees,
                "{label}: device and host differ (margin {margin:e})"
            );
            self.exact += 1;
        }
    }
}

#[test]
fn sample_row_blocks_match_the_kernel_abi() {
    assert_eq!(SAMPLE_ROW_WORDS, SampleRow::WORDS);
    assert_eq!(
        SAMPLE_DRAFT_WORDS,
        2 * usize::try_from(abi::SAMPLE_DRAFT_TOKENS).expect("words")
    );
    assert_eq!(
        SAMPLE_RESULT_WORDS,
        usize::try_from(abi::SAMPLE_RESULT_WORDS).expect("words")
    );
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn greedy_rows_follow_host_order_and_reject_non_finite_logits() {
    const VOCABULARY: usize = 21;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let greedy = Sampling::default();
    let mut logits = vec![-10.0f32; VOCABULARY * 4];
    logits[2] = 3.5;
    logits[14] = 3.5;
    logits[VOCABULARY + 5] = -0.0;
    logits[VOCABULARY + 9] = 0.0;
    logits[2 * VOCABULARY + 20] = f32::NAN;
    logits[3 * VOCABULARY + 7] = f32::INFINITY;
    let rows = [
        SampleRow::draw(&greedy, 0.5).expect("row"),
        SampleRow::draw(&greedy, 0.5).expect("row"),
        SampleRow::draw(&greedy, 0.5).expect("row"),
        SampleRow::draw(&sampling(0.7, None, 1.0, 0.0), 0.5).expect("row"),
    ];
    let got = run_rows(&device, &logits, VOCABULARY, &rows);
    assert_eq!(
        got[0],
        (2, SampleStatus::Drawn),
        "equal maxima pick the lowest index"
    );
    assert_eq!(got[1], (9, SampleStatus::Drawn), "+0.0 orders above -0.0");
    assert_eq!(
        got[2].1,
        SampleStatus::Invalid,
        "a NaN anywhere rejects the row"
    );
    assert_eq!(
        got[3].1,
        SampleStatus::Invalid,
        "a sampled row rejects infinities"
    );
    let verify = [
        SampleRow::verify(&greedy, 2, (0.5, 0.5)).expect("row"),
        SampleRow::verify(&greedy, 14, (0.5, 0.5)).expect("row"),
    ];
    let got = run_rows(&device, &logits[..2 * VOCABULARY], VOCABULARY, &verify);
    assert_eq!(got[0], (2, SampleStatus::Accepted));
    assert_eq!(got[1], (9, SampleStatus::Replaced));
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn skipped_rows_and_offsets_leave_other_output_untouched() {
    const VOCABULARY: usize = 64;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let logits = [lm_logits(VOCABULARY, 3), lm_logits(VOCABULARY, 4)].concat();
    let row = SampleRow::draw(&sampling(0.8, None, 1.0, 0.0), 0.25).expect("row");
    let params = [row, SampleRow::skip(), row];
    let got = launch(&device, &logits, VOCABULARY, &params, 1);
    assert_eq!(
        &got[..4],
        &[UNTOUCHED; 4],
        "rows before the offset and skipped rows"
    );
    assert_eq!(got[5], SampleStatus::Drawn.code());
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn draws_match_host_sampling_away_from_decision_boundaries() {
    const ROWS: usize = 8;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let mut tally = Tally::default();
    for vocabulary in [WIDE_VOCABULARY, ODD_VOCABULARY] {
        for (config, sampling) in configurations().iter().enumerate() {
            let stream = |row: usize| u64::try_from(config * ROWS + row).expect("stream");
            let logits: Vec<f32> = (0..ROWS)
                .flat_map(|row| lm_logits(vocabulary, stream(row)))
                .collect();
            let uniforms: Vec<f64> = (0..ROWS)
                .map(|row| sampling_uniform(SEED, stream(row), row))
                .collect();
            let rows: Vec<SampleRow> = uniforms
                .iter()
                .map(|&uniform| SampleRow::draw(sampling, uniform).expect("row"))
                .collect();
            let got = run_rows(&device, &logits, vocabulary, &rows);
            for (row, &(token, status)) in got.iter().enumerate() {
                let values = &logits[row * vocabulary..(row + 1) * vocabulary];
                let host = sample(values, sampling, stream(row), row).expect("host draw");
                let (expected, needed, margin) = reference(values, sampling).draw(uniforms[row]);
                let label = format!("vocabulary {vocabulary} config {config} row {row}");
                if margin >= BOUNDARY {
                    assert_eq!(expected, host, "{label}: reference");
                }
                tally.record(&Case {
                    label: &label,
                    status,
                    agrees: status == SampleStatus::Drawn && token == host,
                    needed,
                    prefix: prefix_length(values),
                    margin,
                });
            }
        }
    }
    assert!(tally.exact > tally.boundary + tally.fallback, "{tally:?}");
}

/// The token at `rank` in `values`' sampling order.
fn ranked_token(values: &[f32], rank: usize) -> u32 {
    let mut order: Vec<u32> = (0..u32::try_from(values.len()).expect("vocabulary")).collect();
    let value = |token: u32| values[usize::try_from(token).expect("token")];
    order.select_nth_unstable_by(rank, |&a, &b| value(b).total_cmp(&value(a)).then(a.cmp(&b)));
    order[rank]
}

fn device_outcome(token: u32, status: SampleStatus) -> Option<OneHotOutcome> {
    match status {
        SampleStatus::Accepted => Some(OneHotOutcome::Accepted),
        SampleStatus::Replaced => Some(OneHotOutcome::Replaced(token)),
        _ => None,
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn verification_matches_host_one_hot_away_from_decision_boundaries() {
    const RANKS: [usize; 5] = [0, 1, 3, 40, 5_000];
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let mut tally = Tally::default();
    let mut scratch = SamplingWorkspace::default();
    for (config, sampling) in configurations().iter().enumerate() {
        let stream = |at: usize| u64::try_from(config * RANKS.len() + at).expect("stream");
        let logits: Vec<f32> = (0..RANKS.len())
            .flat_map(|at| lm_logits(WIDE_VOCABULARY, stream(at)))
            .collect();
        let row = |at: usize| &logits[at * WIDE_VOCABULARY..(at + 1) * WIDE_VOCABULARY];
        let cases: Vec<(u32, (f64, f64))> = RANKS
            .iter()
            .enumerate()
            .map(|(at, &rank)| {
                let uniforms = (
                    sampling_uniform(SEED, stream(at), 1),
                    sampling_uniform(SEED, stream(at), 2),
                );
                (ranked_token(row(at), rank), uniforms)
            })
            .collect();
        let rows: Vec<SampleRow> = cases
            .iter()
            .map(|&(candidate, uniforms)| {
                SampleRow::verify(sampling, candidate, uniforms).expect("row")
            })
            .collect();
        let got = run_rows(&device, &logits, WIDE_VOCABULARY, &rows);
        for (at, (&(token, status), &(candidate, uniforms))) in got.iter().zip(&cases).enumerate() {
            let values = row(at);
            let host = verify_one_hot(
                values,
                sampling,
                SamplingHistory::default(),
                candidate,
                uniforms,
                &mut scratch,
            )
            .expect("host verification");
            let (expected, needed, margin) =
                reference(values, sampling).verify(candidate, uniforms);
            let label = format!("config {config} rank {}", RANKS[at]);
            if margin >= BOUNDARY {
                assert_eq!(expected, host, "{label}: reference");
            }
            tally.record(&Case {
                label: &label,
                status,
                agrees: device_outcome(token, status) == Some(host),
                needed,
                prefix: prefix_length(values),
                margin,
            });
        }
    }
    assert!(tally.exact > tally.boundary + tally.fallback, "{tally:?}");
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn edge_rows_match_host_sampling() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let mut scratch = SamplingWorkspace::default();
    let wide = lm_logits(WIDE_VOCABULARY, 21);
    let mut extremes = vec![-1.0f32; 64];
    extremes[9] = f32::MAX;
    extremes[3] = -f32::MAX;
    let mut tied = vec![0.5f32; 64];
    tied[7] = 4.0;
    tied[3] = 4.0;
    let single = vec![1.25f32];
    let cases: [(&[f32], Sampling, Option<u32>); 7] = [
        (&single, sampling(1.0, None, 1.0, 0.0), None),
        (&single, sampling(1.0, None, 1.0, 0.0), Some(5)),
        (&wide, sampling(0.7, Some(1), 1.0, 0.0), None),
        (&wide, sampling(0.7, None, 0.9, 0.0), Some(u32::MAX)),
        (&extremes, sampling(1.0, None, 1.0, 0.0), None),
        (&tied, sampling(1.0, Some(1), 1.0, 0.0), None),
        (&tied, sampling(1.0, None, 1.0, 1.0), Some(3)),
    ];
    for (at, (values, sampling, candidate)) in cases.iter().enumerate() {
        let uniforms = (0.999_999, 0.999_999);
        let row = candidate.map_or_else(
            || SampleRow::draw(sampling, uniforms.0),
            |candidate| SampleRow::verify(sampling, candidate, uniforms),
        );
        let (token, status) = run_rows(&device, values, values.len(), &[row.expect("row")])[0];
        let expected = candidate.map_or_else(
            || {
                (
                    sample_with_uniform(values, sampling, uniforms.0),
                    SampleStatus::Drawn,
                )
            },
            |candidate| {
                let host = verify_one_hot(
                    values,
                    sampling,
                    SamplingHistory::default(),
                    candidate,
                    uniforms,
                    &mut scratch,
                )
                .expect("host verification");
                match host {
                    OneHotOutcome::Accepted => (candidate, SampleStatus::Accepted),
                    OneHotOutcome::Replaced(token) => (token, SampleStatus::Replaced),
                }
            },
        );
        assert_eq!((token, status), expected, "edge case {at}");
    }
}

/// Host sampling at an explicit uniform, through the reference (no boundary is near).
fn sample_with_uniform(values: &[f32], sampling: &Sampling, uniform: f64) -> u32 {
    reference(values, sampling).draw(uniform).0
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn verification_emits_the_target_distribution() {
    const VOCABULARY: usize = 6;
    const GRID: usize = 128;
    const CANDIDATE: u32 = 1;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let row = [0.5f32, 1.5, -0.25, 1.0, -2.0, 0.75];
    let target = sampling(1.0, None, 1.0, 0.0);
    let cells = f64::from(u32::try_from(GRID).expect("grid"));
    let grid = |step: usize| (f64::from(u32::try_from(step).expect("step")) + 0.5) / cells;
    let rows: Vec<SampleRow> = (0..GRID * GRID)
        .map(|cell| {
            SampleRow::verify(&target, CANDIDATE, (grid(cell / GRID), grid(cell % GRID)))
                .expect("row")
        })
        .collect();
    let logits: Vec<f32> = rows.iter().flat_map(|_| row).collect();
    let got = run_rows(&device, &logits, VOCABULARY, &rows);
    let mut counts = [0u32; VOCABULARY];
    for &(token, status) in &got {
        match status {
            SampleStatus::Accepted => assert_eq!(token, CANDIDATE),
            SampleStatus::Replaced => assert_ne!(token, CANDIDATE),
            other => panic!("unexpected status {other:?}"),
        }
        counts[usize::try_from(token).expect("token")] += 1;
    }
    let reference = reference(&row, &target);
    let variation: f64 = reference
        .retained
        .iter()
        .map(|&(token, weight)| {
            let observed = f64::from(counts[usize::try_from(token).expect("token")]);
            (observed / (cells * cells) - weight / reference.sum).abs()
        })
        .sum::<f64>()
        / 2.0;
    assert!(variation < 2.0 / cells, "total variation {variation}");
}

/// Reference probability of each token under `params`.
fn probabilities(values: &[f32], params: &Sampling) -> impl Fn(u32) -> f64 {
    let reference = reference(values, params);
    move |token| {
        reference
            .retained
            .iter()
            .find(|&&(retained, _)| retained == token)
            .map_or(0.0, |&(_, weight)| weight / reference.sum)
    }
}

/// Every candidate of a draft distribution over a grid of uniforms: together they emit the
/// target's distribution and keep the mass both share. Checked against host verification, for
/// filters the ranked prefix covers and for none.
#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn candidates_drawn_from_a_draft_emit_the_target_distribution() {
    const GRID: usize = 48;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let values = lm_logits(ODD_VOCABULARY, 5);
    let cells = f64::from(u32::try_from(GRID).expect("grid"));
    let grid = |step: usize| (f64::from(u32::try_from(step).expect("step")) + 0.5) / cells;
    for target in [
        sampling(1.0, Some(20), 0.95, 0.0),
        sampling(1.0, None, 1.0, 0.0),
    ] {
        let mut tokens: Vec<u32> = [0, 1, 2, 5, 12]
            .map(|rank| ranked_token(&values, rank))
            .into();
        tokens.push(ranked_token(&values, 600));
        let listed = [0.5f32, 0.0625, 0.125, 0.125, 0.0625, 0.125];
        let mut table = DraftTable::new(1, listed.len());
        table
            .set(0, tokens.iter().copied().zip(listed))
            .expect("draft");
        let mut block = [0u32; SAMPLE_DRAFT_WORDS];
        for (at, (&token, probability)) in tokens.iter().zip(listed).enumerate() {
            block[at] = token;
            block[SAMPLE_DRAFT_WORDS / 2 + at] = probability.to_bits();
        }
        let mut emitted = vec![0.0; ODD_VOCABULARY];
        let mut kept = 0.0;
        let mut scratch = SamplingWorkspace::default();
        for (&candidate, proposed) in tokens.iter().zip(listed) {
            let uniforms = |cell: usize| (grid(cell / GRID), grid(cell % GRID));
            let rows: Vec<SampleRow> = (0..GRID * GRID)
                .map(|cell| {
                    SampleRow::verify(&target, candidate, uniforms(cell))
                        .and_then(|row| row.drawn_from(listed.len()))
                        .expect("row")
                })
                .collect();
            let logits: Vec<f32> = rows.iter().flat_map(|_| values.iter().copied()).collect();
            let words = launch_drafted(
                &device,
                &logits,
                ODD_VOCABULARY,
                (&rows, block.repeat(rows.len())),
                0,
            );
            let mut disagreements = 0;
            for (cell, &(token, status)) in outcomes(&words).iter().enumerate() {
                let host = verify_drafted(
                    &values,
                    &target,
                    SamplingHistory::default(),
                    candidate,
                    table.row(0),
                    uniforms(cell),
                    &mut scratch,
                )
                .expect("host verification");
                disagreements += usize::from(device_outcome(token, status) != Some(host));
                let mass = f64::from(proposed) / (cells * cells);
                let token = match host {
                    OneHotOutcome::Accepted => {
                        kept += mass;
                        candidate
                    }
                    OneHotOutcome::Replaced(token) => token,
                };
                emitted[usize::try_from(token).expect("token")] += mass;
            }
            // Only a uniform within rounding of a boundary may decide differently.
            assert!(
                disagreements <= 2,
                "{disagreements} device decisions differ"
            );
        }
        let probability = probabilities(&values, &target);
        let variation: f64 = (0..ODD_VOCABULARY)
            .map(|token| (emitted[token] - probability(u32::try_from(token).expect("token"))).abs())
            .sum::<f64>()
            / 2.0;
        assert!(variation < 3.0 / cells, "total variation {variation}");
        let shared: f64 = tokens
            .iter()
            .zip(listed)
            .map(|(&token, q)| f64::from(q).min(probability(token)))
            .sum();
        assert!(
            (kept - shared).abs() < 1.0 / cells,
            "kept {kept}, shared {shared}"
        );
    }
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn rows_past_the_ranked_prefix_fall_back_and_rows_decide_alike_in_every_slot() {
    const VOCABULARY: usize = 4_096;
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let flat = vec![0.25f32; VOCABULARY];
    let rows = [
        SampleRow::draw(&sampling(1.0, None, 1.0, 0.0), 0.5).expect("row"),
        SampleRow::draw(&Sampling::default(), 0.5).expect("row"),
    ];
    let got = run_rows(&device, &[flat.clone(), flat].concat(), VOCABULARY, &rows);
    assert_eq!(
        got[0].1,
        SampleStatus::Fallback,
        "one bin holds more than the prefix"
    );
    assert_eq!(got[1], (0, SampleStatus::Drawn), "greedy needs no prefix");

    let wide = lm_logits(VOCABULARY, 11);
    let prefix = prefix_length(&wide);
    let deep = [
        SampleRow::draw(&sampling(1.0, Some(prefix + 1), 1.0, 0.0), 0.5).expect("row"),
        SampleRow::draw(&sampling(4.0, None, 0.999, 0.0), 0.5).expect("row"),
        SampleRow::draw(&sampling(4.0, None, 1.0, 0.0), 0.999_9).expect("row"),
        SampleRow::verify(&sampling(4.0, None, 1.0, 0.0), 0, (0.999_9, 0.999_9)).expect("row"),
    ];
    let repeated: Vec<f32> = deep.iter().flat_map(|_| wide.iter().copied()).collect();
    let got = run_rows(&device, &repeated, VOCABULARY, &deep);
    for (at, &(_, status)) in got.iter().enumerate() {
        assert_eq!(
            status,
            SampleStatus::Fallback,
            "row {at} walks past {prefix} entries"
        );
    }

    let row = SampleRow::draw(&sampling(0.9, None, 0.95, 0.0), 0.625).expect("row");
    let repeated: Vec<f32> = (0..5).flat_map(|_| wide.iter().copied()).collect();
    let got = run_rows(&device, &repeated, VOCABULARY, &[row; 5]);
    assert!(got.iter().all(|&decision| decision == got[0]), "{got:?}");
    let again = run_rows(&device, &repeated, VOCABULARY, &[row; 5]);
    assert_eq!(got, again, "launches decide alike");
}
