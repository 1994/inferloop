use super::*;
use crate::constants::KV_BLOCK_TOKENS;
use crate::kernel_source::runtime::bf16;
use crate::tuning::qualify::Times;
use crate::tuning::scope::DeviceScope;
use fixture::{Host, within};
use std::slice::from_ref;

const WIDE: &Contender = &CONTENDERS[0];
const GATHERED: &Contender = &CONTENDERS[1];
const CANDIDATE: Choice = WIDE.choice;

fn shape(window: usize) -> Shape {
    Shape {
        heads: 24,
        kv_heads: 4,
        dim: 256,
        lanes: 128,
        window,
    }
}

fn entry(speedups: [f32; 3]) -> Entry {
    let shape = shape(0);
    let times = |speedup: f32| Times {
        baseline_ms: vec![speedup; 10],
        candidate_ms: vec![1.0; 10],
    };
    let cases: Vec<_> = histories(shape, fixture::capacity(shape))
        .into_iter()
        .zip(speedups)
        .map(|(case, speedup)| Case {
            case,
            cold: times(speedup),
            warm: times(speedup),
        })
        .collect();
    Entry {
        key: Key::scoped(
            DeviceScope {
                hardware: r#"{"architecture":"sm_90"}"#.into(),
                driver_version: 13_040,
                driver_build: Some("test-driver".into()),
            },
            "b".repeat(64),
            SCHEMA,
            shape,
        ),
        selected: CANDIDATE,
        verified_fixtures: fixture::SPANS,
        verified_elements: fixture::SPANS * 128 * 24 * 256,
        history_verified_elements: 0,
        max_f64_error: 0.002,
        forward: cases.clone(),
        reverse: cases,
        cell: None,
    }
}

#[test]
fn the_wide_tile_needs_a_win_on_every_cached_history() {
    assert!(valid(WIDE, &entry([1.0, 1.4, 1.5])));
    // An empty history may cost up to the short-prompt bound, not more.
    assert!(valid(WIDE, &entry([0.97, 1.4, 1.5])));
    assert!(!valid(WIDE, &entry([0.8, 1.4, 1.5])));
    assert!(!valid(WIDE, &entry([1.4, 1.0, 1.5])));
    let mut kept = entry([1.4, 1.0, 1.5]);
    kept.selected = DEFAULT;
    assert!(valid(WIDE, &kept));
}

/// A record names the kernel it measured: neither contender may be served on the other's.
#[test]
fn a_contender_is_not_admitted_on_the_record_of_the_other() {
    let wide = entry([1.4; 3]);
    assert!(!valid(GATHERED, &wide));
    let mut gathered = entry([1.4; 3]);
    gathered.selected = GATHERED.choice;
    assert!(valid(GATHERED, &gathered));
    assert!(!valid(WIDE, &gathered));
}

#[test]
fn the_contender_that_saves_the_most_time_serves() {
    let wide = |speedups| entry(speedups);
    let gathered = |speedups| Entry {
        selected: GATHERED.choice,
        ..entry(speedups)
    };
    let lost = Entry {
        selected: DEFAULT,
        ..entry([9.0; 3])
    };
    assert_eq!(fastest(&[]), DEFAULT);
    assert_eq!(fastest(from_ref(&lost)), DEFAULT);
    assert_eq!(fastest(&[wide([1.2; 3]), lost]), WIDE.choice);
    assert_eq!(
        fastest(&[wide([1.2; 3]), gathered([1.0, 1.3, 1.5])]),
        GATHERED.choice
    );
    assert_eq!(
        fastest(&[wide([1.2, 1.4, 1.5]), gathered([1.0, 1.3, 1.4])]),
        WIDE.choice
    );
}

#[test]
fn an_unloadable_wide_kernel_falls_back_to_the_default_checked_with_it() {
    for contender in &CONTENDERS {
        assert!(stages(contender.choice).eq([contender.choice, DEFAULT]));
    }
    assert!(stages(DEFAULT).eq([DEFAULT]));
    assert!(stages(Choice::Simt).eq([Choice::Simt]));
}

/// A 2686-row prompt tail replays on the 3072-row graph, which loading never measures.
#[test]
fn graphs_between_the_measured_widths_follow_the_next_wider_one() -> Result<()> {
    let at = |lanes| {
        let mut key = entry([1.4; 3]).key;
        key.shape.lanes = lanes;
        key
    };
    let memo = FamilyMemo::new("test memo poisoned");
    let settled = |choice| Outcome {
        choice,
        finished: true,
    };
    memo.insert(at(4096), settled(CANDIDATE))?;
    // The narrowest graph, its own search unfinished, takes nothing from the wide one.
    assert_eq!(between(&memo, &at(256))?, None);
    let unfinished = Outcome {
        choice: DEFAULT,
        finished: false,
    };
    memo.insert(at(256), unfinished)?;
    assert_eq!(between(&memo, &at(3072))?, None);
    memo.insert(at(256), settled(DEFAULT))?;
    assert_eq!(between(&memo, &at(3072))?, Some(CANDIDATE));
    assert_eq!(between(&memo, &at(128))?, None);
    assert_eq!(between(&memo, &at(4096))?, None);
    let mut windowed = at(3072);
    windowed.shape.window = 1024;
    assert_eq!(between(&memo, &windowed)?, None);
    let mut rebuilt = at(3072);
    rebuilt.kernels = "c".repeat(64);
    assert_eq!(between(&memo, &rebuilt)?, None);
    Ok(())
}

#[test]
fn incomplete_or_foreign_evidence_is_measured_again() {
    let mut unverified = entry([1.4; 3]);
    unverified.verified_fixtures = 0;
    assert!(!valid(WIDE, &unverified));
    let mut inexact = entry([1.4; 3]);
    inexact.max_f64_error = f64::NAN;
    assert!(!valid(WIDE, &inexact));
    let mut one_order = entry([1.4; 3]);
    one_order.reverse.pop();
    assert!(!valid(WIDE, &one_order));
    let mut other_kernel = entry([1.4; 3]);
    other_kernel.selected = Choice::Simt;
    assert!(!valid(WIDE, &other_kernel));
    let mut other_dim = entry([1.4; 3]);
    other_dim.key.shape.dim = 128;
    assert!(!valid(WIDE, &other_dim));
}

#[test]
fn spans_stay_inside_the_cache_and_cover_the_edges() {
    let shape = shape(0);
    let spans = Span::all(shape);
    for span in spans {
        for row in 0..shape.lanes {
            assert!(
                span.position(row)
                    .is_none_or(|p| p < fixture::capacity(shape))
            );
        }
    }
    let long = spans[2];
    assert_eq!(
        long.position(shape.lanes - 1),
        Some(fixture::capacity(shape) - 1)
    );
    // The last span's only row precedes the first token.
    assert_eq!(spans[6].position(0), None);
}

/// With equal scores the output is the mean of exactly the attended values.
#[test]
fn the_reference_attends_the_causal_window_through_the_page_table() -> Result<()> {
    for (window, first) in [(0, 0), (40, 61)] {
        let shape = shape(window);
        let mut host = Host::new(shape, 256)?;
        host.query.fill(bf16::ZERO);
        let span = Span {
            start: 90,
            rows: 20,
            offset: 0,
        };
        // Row 10 is position 100; query head 7 reads KV head 1.
        let output = host.attend(span, 10, 7)?;
        let mean = (first..=100_usize)
            .map(|position| {
                let page = (position / KV_BLOCK_TOKENS + 3) % (256 / KV_BLOCK_TOKENS);
                let row = 256 + page * KV_BLOCK_TOKENS + position % KV_BLOCK_TOKENS;
                f64::from(host.values[row * shape.dim + 5].to_f32())
            })
            .sum::<f64>()
            / f64::from(101 - u32::try_from(first).map_err(|_| Error::invalid("first"))?);
        assert!((output[5] - mean).abs() < 1e-12);
    }
    Ok(())
}

#[test]
fn deviations_are_judged_elementwise_and_over_the_vector() {
    assert_eq!(within([0.0, 0.0].into_iter(), &[0.0, 0.0], 1.0), Ok(0.0));
    assert!(within([1.0, 1.0].into_iter(), &[1.0, 1.001], 1.0).is_ok());
    assert!(within([1.0, 1.0].into_iter(), &[1.0, 1.05], 1.0).is_err());
    // Small everywhere, but not small against the vector.
    assert!(within([0.001, 0.0].into_iter(), &[0.0, 0.001], 1.0).is_err());
    assert!(within([f64::NAN].into_iter(), &[1.0], 1.0).is_err());
}

/// Every kernel this device may run over a BF16 cache passes the check a load holds it to.
#[test]
#[ignore = "cuda-device: requires CUDA; run inside safe-run with --test-threads 1"]
fn eligible_kernels_pass_the_load_time_check_on_the_device() -> Result<()> {
    CudaDevice::enable_kernel_cache()?;
    let device = CudaDevice::new(0)?;
    for window in [0, 100] {
        let shape = Shape {
            lanes: 256,
            ..shape(window)
        };
        let fixture = Fixture::new(&device, shape)?;
        let kernels = Variant::eligible_on(
            &device.cell_target(),
            Some(shape.attention_geometry()),
            Some(KvCacheEncoding::Bf16),
        );
        assert!(kernels.contains(&Variant::FlashInfer));
        for variant in kernels {
            let choice = Choice::Mma { variant };
            fixture.verify(choice)?;
            fixture.agree(
                Choice::Mma {
                    variant: Variant::FlashInfer,
                },
                choice,
            )?;
        }
    }
    Ok(())
}
