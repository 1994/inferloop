//! Talker codec sampling and expert routing against scalar host references.
use crate::aot::runtime::Device;
use crate::aot::talker::{SampleParams, SlotSampleParams, TalkerLaunchers};
use infer_core::{ErrorCode, Result};

/// The kernel's candidate limit, which `top_k = 0` and larger cutoffs select.
const CANDIDATES: usize = 64;
/// Draws closer than this (relative to the total mass) to a boundary may round either way.
const BOUNDARY: f32 = 1e-5;
/// Output words the kernel never writes, to detect skipped rows.
const UNTOUCHED: u32 = 0xdead_beef;
const WEIGHT_TOLERANCE: f32 = 1e-6;
const ROWS: usize = 8;
const HISTORY_STRIDE: usize = 700;

/// A deterministic stream of uniform values in `[0, 1)`.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        f32::from(u16::try_from(self.0 >> 48).expect("16-bit draw")) / 65_536.0
    }

    fn below(&mut self, limit: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        usize::try_from(self.0 >> 33).expect("31-bit draw") % limit
    }
}

/// Rows whose logits repeat (`step > 0` quantizes them), so ranks depend on the tie rule.
fn logits(rows: usize, width: usize, step: f32, seed: u64) -> Vec<f32> {
    let mut unit = Uniform(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1);
    (0..rows * width)
        .map(|_| {
            let value = 6.0 * (unit.next() + unit.next() + unit.next() - 1.5);
            if step > 0.0 {
                (value / step).round() * step
            } else {
                value
            }
        })
        .collect()
}

#[derive(Clone, Copy)]
struct Case {
    vocab: usize,
    suppress_tail: usize,
    eos_id: u32,
    temperature: f32,
    top_k: u32,
    top_p: f32,
    rep_penalty: f32,
    greedy: bool,
    history_len: usize,
    step: f32,
}

const CODE0: Case = Case {
    vocab: 3072,
    suppress_tail: 1024,
    eos_id: 2150,
    temperature: 0.9,
    top_k: 50,
    top_p: 1.0,
    rep_penalty: 1.05,
    greedy: false,
    history_len: 600,
    step: 0.0,
};
const RESIDUAL: Case = Case {
    vocab: 2048,
    suppress_tail: 0,
    eos_id: u32::MAX,
    top_p: 0.8,
    rep_penalty: 1.0,
    history_len: 0,
    ..CODE0
};

fn cases() -> Vec<Case> {
    let mut cases = vec![CODE0, RESIDUAL];
    for base in [CODE0, RESIDUAL] {
        cases.push(Case {
            greedy: true,
            ..base
        });
        cases.push(Case {
            temperature: 0.0,
            step: 0.5,
            ..base
        });
        // Heavily tied rows: whole groups of equal logits straddle every cutoff.
        cases.push(Case { step: 0.5, ..base });
        for top_k in [0, 1, 2, 63, 64, 5000] {
            cases.push(Case { top_k, ..base });
        }
        for top_p in [0.0, 1e-6, 0.3, 0.999] {
            cases.push(Case { top_p, ..base });
        }
        cases.push(Case {
            temperature: -1.0,
            ..base
        });
        cases.push(Case {
            temperature: 0.1,
            ..base
        });
        cases.push(Case {
            temperature: 5.0,
            ..base
        });
    }
    // Fewer tokens than candidates or threads, odd widths, and the widest accepted row.
    for vocab in [1, 7, 33, 64, 257, 1003, 4096] {
        cases.push(Case { vocab, ..RESIDUAL });
        cases.push(Case {
            vocab,
            suppress_tail: vocab / 2,
            eos_id: u32::try_from(vocab - 1).expect("eos"),
            top_k: 0,
            step: 0.25,
            ..CODE0
        });
    }
    cases.push(Case {
        rep_penalty: 3.0,
        history_len: 1,
        ..CODE0
    });
    cases.push(Case {
        rep_penalty: 0.5,
        history_len: HISTORY_STRIDE,
        ..CODE0
    });
    cases
}

fn history(vocab: usize, seed: u64) -> Vec<u32> {
    // Ids above the vocabulary match no logit.
    let mut unit = Uniform(seed.wrapping_mul(0xbf58_476d_1ce4_e5b9) | 1);
    (0..ROWS * HISTORY_STRIDE)
        .map(|_| u32::try_from(unit.below(vocab + 9)).expect("token"))
        .collect()
}

/// The uniform value the kernel derives from a request, frame and codebook.
fn unit_draw(request: u64, frame: u64, group: u64) -> f32 {
    let mut state = request
        .wrapping_add(frame.wrapping_mul(0xd1b5_4a32_d192_ed03))
        .wrapping_add(group.wrapping_mul(0x94d0_49bb_1331_11eb))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    state = (state ^ (state >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    state = (state ^ (state >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    state ^= state >> 31;
    let top = u32::try_from(state >> 40).expect("24 bits");
    let high = f32::from(u16::try_from(top >> 8).expect("16 bits"));
    let low = f32::from(u8::try_from(top & 0xff).expect("8 bits"));
    high.mul_add(256.0, low) / 16_777_216.0
}

/// The code a scalar sampler picks, or `None` if the draw lies on a rounding boundary.
fn reference(case: &Case, row: &[f32], history: &[u32], draw: f32) -> Option<u32> {
    let tail = case.vocab.saturating_sub(case.suppress_tail);
    let mut ranked: Vec<(f32, u32)> = row
        .iter()
        .zip(0_u32..)
        .filter(|&(_, id)| usize::try_from(id).expect("id") < tail || id == case.eos_id)
        .map(|(&value, id)| {
            let penalized = (case.rep_penalty - 1.0).abs() > 1e-6 && history.contains(&id);
            let value = match (penalized, value < 0.0) {
                (false, _) => value,
                (true, true) => value * case.rep_penalty,
                (true, false) => value / case.rep_penalty,
            };
            (value, id)
        })
        .collect();
    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("no NaN").then(a.1.cmp(&b.1)));
    let Some(&(best, best_id)) = ranked.first() else {
        return Some(0);
    };
    if case.greedy || case.temperature <= 0.0 {
        return Some(if best > f32::NEG_INFINITY { best_id } else { 0 });
    }
    let top_k = usize::try_from(case.top_k).expect("top_k");
    let limited = top_k > 0 && top_k < CANDIDATES && top_k < case.vocab;
    ranked.truncate(if limited { top_k } else { CANDIDATES });
    let mut cumulative = Vec::with_capacity(ranked.len());
    let mut sum = 0.0_f32;
    for &(value, _) in &ranked {
        sum += ((value - best) * (1.0 / case.temperature)).exp();
        cumulative.push(sum);
    }
    if case.top_p > 0.0 && case.top_p < 1.0 {
        let target = case.top_p * sum;
        if cumulative
            .iter()
            .any(|c| (c - target).abs() < BOUNDARY * sum)
        {
            return None;
        }
        let kept = cumulative.iter().position(|&c| c >= target);
        cumulative.truncate(kept.map_or(ranked.len(), |at| at + 1));
    }
    let total = cumulative[cumulative.len() - 1];
    let threshold = draw * total;
    let (_, inner) = cumulative.split_last().expect("a candidate");
    if inner
        .iter()
        .any(|c| (c - threshold).abs() < BOUNDARY * total)
    {
        return None;
    }
    Some(ranked[inner.iter().take_while(|&&c| c <= threshold).count()].1)
}

/// Sample every row through the slot kernel, lane `b` reading history slot `slots[b]`: once eagerly,
/// and once through a graph captured while every input buffer held something else.
fn sample_slots(
    device: &Device,
    case: &Case,
    values: &[f32],
    tokens: &[u32],
    slots: &[u32],
    (request, frame, group): (u64, u64, u64),
) -> Result<Vec<u32>> {
    let lanes = slots.len();
    let low = |value: u64| u32::try_from(value & 0xffff_ffff).expect("low word");
    let high = |value: u64| u32::try_from(value >> 32).expect("high word");
    let requests: Vec<u64> = (request..).take(lanes).collect();
    let logits = device.upload(values.to_vec())?;
    let out = device.upload(vec![UNTOUCHED; lanes])?;
    let history = device.upload(tokens.to_vec())?;
    let slot_ids = device.upload(slots.to_vec())?;
    let length = u32::try_from(case.history_len).expect("length");
    let lengths = device.upload(vec![length; lanes])?;
    let request_low = device.upload(requests.iter().map(|&r| low(r)).collect())?;
    let request_high = device.upload(requests.iter().map(|&r| high(r)).collect())?;
    let frame_low = device.upload(vec![low(frame); lanes])?;
    let frame_high = device.upload(vec![high(frame); lanes])?;
    let launchers = TalkerLaunchers::new(0);
    let launch = || {
        launchers.sample_code_slots(
            device.stream_id(),
            logits.buffer(),
            out.buffer(),
            history.buffer(),
            slot_ids.buffer(),
            lengths.buffer(),
            request_low.buffer(),
            request_high.buffer(),
            frame_low.buffer(),
            frame_high.buffer(),
            SlotSampleParams {
                batch: lanes,
                history_stride: if case.history_len == 0 {
                    0
                } else {
                    HISTORY_STRIDE
                },
                vocab: case.vocab,
                suppress_tail: case.suppress_tail,
                eos_id: case.eos_id,
                temperature: case.temperature,
                top_k: case.top_k,
                top_p: case.top_p,
                rep_penalty: case.rep_penalty,
                greedy: case.greedy,
                group_idx: group,
            },
        )
    };
    // The first launch loads the module, which cannot happen while capturing.
    launch()?;
    let eager = device.read(&out)?;
    let floats = [&logits];
    let words = [
        &history,
        &slot_ids,
        &lengths,
        &request_low,
        &request_high,
        &frame_low,
        &frame_high,
    ];
    let saved_floats = floats.map(|a| device.read(a).and_then(|v| device.upload(v)));
    let saved_words = words.map(|a| device.read(a).and_then(|v| device.upload(v)));
    for memory in floats {
        device.zero(memory)?;
    }
    for memory in words {
        device.zero(memory)?;
    }
    let graph = device.capture(|_| launch())?;
    device.submit(&graph)?;
    for (memory, saved) in floats.into_iter().zip(saved_floats) {
        let saved = saved?;
        device.enqueue(|t| t.copy(memory.buffer(), saved.buffer()))?;
        device.synchronize()?;
    }
    for (memory, saved) in words.into_iter().zip(saved_words) {
        let saved = saved?;
        device.enqueue(|t| t.copy(memory.buffer(), saved.buffer()))?;
        device.synchronize()?;
    }
    device.submit(&graph)?;
    device.synchronize()?;
    assert_eq!(device.read(&out)?, eager, "graph replay");
    Ok(eager)
}

/// Sample every row through the eager kernel, row `b` reading history row `b`.
fn sample_rows(
    device: &Device,
    case: &Case,
    values: &[f32],
    tokens: &[u32],
    (request, frame, group): (u64, u64, u64),
) -> Result<Vec<u32>> {
    let rows = values.len() / case.vocab;
    let logits = device.upload(values.to_vec())?;
    let out = device.upload(vec![UNTOUCHED; rows])?;
    let history = device.upload(tokens.to_vec())?;
    TalkerLaunchers::new(0).sample_code(
        device.stream_id(),
        logits.buffer(),
        out.buffer(),
        history.buffer(),
        HISTORY_STRIDE,
        case.history_len,
        SampleParams {
            batch: rows,
            vocab: case.vocab,
            suppress_tail: case.suppress_tail,
            eos_id: case.eos_id,
            temperature: case.temperature,
            top_k: case.top_k,
            top_p: case.top_p,
            rep_penalty: case.rep_penalty,
            greedy: case.greedy,
            request_id_base: request,
            frame_idx: frame,
            group_idx: group,
        },
    )?;
    device.read(&out)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn codec_sampling_matches_a_scalar_sampler() -> Result<()> {
    const FRAMES: u64 = 12;
    let (device, _) = Device::open(0)?;
    // Not the identity, so a lane that reads its own index instead of its slot fails.
    let slots: Vec<u32> = (0..8).rev().collect();
    let mut checked = 0;
    let mut boundary = 0;
    for (index, case) in (1_u64..).zip(cases()) {
        for frame in 0..FRAMES {
            let seed = index * 1_000 + frame;
            let values = logits(ROWS, case.vocab, case.step, seed);
            let tokens = history(case.vocab, seed);
            let key = (u64::from(u32::MAX) - 3 + frame, frame, seed % 16);
            let eager = sample_rows(&device, &case, &values, &tokens, key)?;
            let slotted = sample_slots(&device, &case, &values, &tokens, &slots, key)?;
            for (b, row) in values.chunks(case.vocab).enumerate() {
                let lane = u64::try_from(b).expect("lane");
                let draw = unit_draw(key.0 + lane, key.1, key.2);
                for (got, slot) in [(eager[b], b), (slotted[b], ROWS - 1 - b)] {
                    let start = slot * HISTORY_STRIDE;
                    let past = &tokens[start..start + case.history_len];
                    match reference(&case, row, past, draw) {
                        Some(expected) => assert_eq!(got, expected, "case {index} row {b}"),
                        None => boundary += 1,
                    }
                    checked += 1;
                }
            }
        }
    }
    println!("{checked} draws checked, {boundary} on a boundary");
    assert!(boundary * 100 < checked, "{boundary} of {checked} skipped");
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn codec_sampling_handles_rows_without_a_finite_logit() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let tokens = history(RESIDUAL.vocab, 1);
    let empty = vec![f32::NEG_INFINITY; RESIDUAL.vocab];
    let greedy = Case {
        greedy: true,
        ..RESIDUAL
    };
    assert_eq!(
        sample_rows(&device, &greedy, &empty, &tokens, (1, 2, 3))?,
        [0]
    );
    // Without mass every draw falls through to the last candidate.
    assert_eq!(
        sample_rows(&device, &RESIDUAL, &empty, &tokens, (1, 2, 3))?,
        [49]
    );
    // Suppressing the whole row leaves no candidate.
    let suppressed = Case {
        suppress_tail: RESIDUAL.vocab,
        ..RESIDUAL
    };
    let values = logits(1, RESIDUAL.vocab, 0.0, 5);
    assert_eq!(
        sample_rows(&device, &suppressed, &values, &tokens, (1, 2, 3))?,
        [0]
    );
    let oversized = Case {
        suppress_tail: RESIDUAL.vocab + 1,
        ..RESIDUAL
    };
    assert_eq!(
        sample_rows(&device, &oversized, &values, &tokens, (1, 2, 3))?,
        [0]
    );
    let unordered = vec![f32::NAN; RESIDUAL.vocab];
    for case in [greedy, RESIDUAL] {
        assert_eq!(
            sample_rows(&device, &case, &unordered, &tokens, (1, 2, 3))?,
            [0]
        );
    }
    // One finite or comparable logit among `-inf` and NaN is the only choice with mass.
    let mut lone = vec![f32::NAN; RESIDUAL.vocab];
    lone[100] = f32::NEG_INFINITY;
    lone[1_777] = -40.0;
    for case in [greedy, RESIDUAL] {
        assert_eq!(
            sample_rows(&device, &case, &lone, &tokens, (1, 2, 3))?,
            [1_777]
        );
    }
    Ok(())
}

fn route(
    device: &Device,
    values: &[f32],
    (experts, active): (usize, usize),
    normalize: bool,
) -> Result<(Vec<u32>, Vec<f32>)> {
    let rows = values.len() / experts;
    let logits = device.upload(values.to_vec())?;
    let ids = device.upload(vec![UNTOUCHED; rows * active])?;
    let weights = device.upload(vec![f32::NAN; rows * active])?;
    let launch = || {
        TalkerLaunchers::new(0).moe_route_topk(
            device.stream_id(),
            logits.buffer(),
            ids.buffer(),
            weights.buffer(),
            rows,
            experts,
            active,
            normalize,
        )
    };
    launch()?;
    let eager = (device.read(&ids)?, device.read(&weights)?);
    let graph = device.capture(|_| launch())?;
    device.zero(&ids)?;
    device.zero(&weights)?;
    device.submit(&graph)?;
    device.synchronize()?;
    assert_eq!(device.read(&ids)?, eager.0, "graph replay");
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&device.read(&weights)?),
        bits(&eager.1),
        "graph replay"
    );
    Ok(eager)
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn expert_routing_matches_a_scalar_router() -> Result<()> {
    let (device, _) = Device::open(0)?;
    for (experts, active) in [(128, 6), (8, 2), (1, 1), (33, 5), (100, 32), (512, 16)] {
        for (rows, step) in [(1, 0.0), (2, 0.5), (3, 1.0), (9, 0.25), (512, 0.5)] {
            let mut values = logits(rows, experts, step, 77);
            if experts > active {
                // An expert without mass is routed only when nothing else is left.
                values[0] = f32::NEG_INFINITY;
            }
            if experts > 2 * active {
                // All but one probability of this row underflow to zero, so the lower IDs win
                // whatever their logits are.
                let row = &mut values[(rows - 1) * experts..];
                for (value, id) in row.iter_mut().zip(0_u16..) {
                    *value = f32::from(id) - 1_000.0;
                }
                row[experts - 1] = 1_000.0;
            }
            for normalize in [true, false] {
                let (ids, weights) = route(&device, &values, (experts, active), normalize)?;
                for (r, row) in values.chunks(experts).enumerate() {
                    let best = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let total: f32 = row.iter().map(|v| (v - best).exp()).sum();
                    let mass = |value: f32| (value - best).exp();
                    let mut ranked: Vec<(f32, u32)> =
                        row.iter().map(|&v| mass(v)).zip(0..).collect();
                    ranked.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("no NaN"));
                    ranked.truncate(active);
                    let kept: f32 = ranked.iter().map(|(p, _)| p).sum();
                    let scale = if normalize { kept } else { total };
                    let at = r * active..(r + 1) * active;
                    let expected: Vec<u32> = ranked.iter().map(|&(_, id)| id).collect();
                    assert_eq!(ids[at.clone()], expected, "{active}/{experts} row {r}");
                    for (got, (weight, _)) in weights[at].iter().zip(&ranked) {
                        let want = weight / scale;
                        assert!(
                            (got - want).abs() <= WEIGHT_TOLERANCE,
                            "{active}/{experts} row {r}: {got} vs {want}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn expert_routing_stays_in_range_without_a_comparable_logit() -> Result<()> {
    let (device, _) = Device::open(0)?;
    for value in [f32::NEG_INFINITY, f32::NAN] {
        let (ids, _) = route(&device, &[value; 256], (128, 6), true)?;
        assert!(ids.iter().all(|&id| id < 128), "{value}: {ids:?}");
    }
    Ok(())
}

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn shapes_the_kernels_cannot_rank_are_rejected() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let wide = Case {
        vocab: 4097,
        ..RESIDUAL
    };
    let values = vec![0.0; wide.vocab];
    let tokens = history(wide.vocab, 1);
    let sampled = sample_rows(&device, &wide, &values, &tokens, (1, 2, 3));
    assert_eq!(sampled.expect_err("wide row").code, ErrorCode::Unsupported);
    let slotted = sample_slots(&device, &wide, &values, &tokens, &[0], (1, 2, 3));
    assert_eq!(
        slotted.expect_err("wide slot row").code,
        ErrorCode::Unsupported
    );
    for shape in [(513, 6), (128, 33)] {
        let routed = route(&device, &vec![0.0; shape.0], shape, true);
        assert_eq!(
            routed.expect_err("route shape").code,
            ErrorCode::Unsupported
        );
    }
    Ok(())
}
