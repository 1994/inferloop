//! The depth a pool proposes follows measured round time and acceptance.
use infer_speculation::RoundPlanner;

const DEEPEST: usize = 2;
/// Enough rounds to measure every depth and settle the estimates.
const WARMUP: usize = 400;

/// Serve `rounds` rounds of `users` sequences whose rounds cost `us[depth]` and whose targets
/// accept `accepts(round)` candidates; returns how often each depth was used.
fn serve(
    planner: &mut RoundPlanner,
    (slots, users): (usize, usize),
    us: [f64; DEEPEST + 1],
    rounds: usize,
    accepts: impl Fn(usize) -> usize,
) -> [usize; DEEPEST + 1] {
    let mut used = [0; DEEPEST + 1];
    for round in 0..rounds {
        let depth = planner.plan(slots, DEEPEST);
        used[depth] += 1;
        for user in 0..users {
            planner.observe(depth, accepts(round + user).min(depth));
        }
        planner.record(slots, depth, us[depth]);
    }
    used
}

/// The share of `rounds` a depth that does not pay may still take, to be measured again.
fn mostly(used: [usize; DEEPEST + 1], depth: usize) -> bool {
    used[depth] * 10 >= used.iter().sum::<usize>() * 9
}

#[test]
fn proposes_deeply_where_rows_are_nearly_free() {
    let mut planner = RoundPlanner::default();
    let all = |_| DEEPEST;
    serve(&mut planner, (1, 1), [1000.0, 1100.0, 1200.0], WARMUP, all);
    let used = serve(&mut planner, (1, 1), [1000.0, 1100.0, 1200.0], WARMUP, all);
    assert!(mostly(used, 2), "{used:?}");
}

#[test]
fn stops_proposing_where_a_row_costs_more_than_it_yields() {
    let mut planner = RoundPlanner::default();
    // Every other candidate is accepted, but its row costs three quarters of a step.
    let half = |round| (round % 2) * DEEPEST;
    let us = [1000.0, 1750.0, 2500.0];
    serve(&mut planner, (4, 4), us, WARMUP, half);
    let used = serve(&mut planner, (4, 4), us, WARMUP, half);
    assert!(mostly(used, 0), "{used:?}");
}

#[test]
fn each_slot_count_has_its_own_depth() {
    let mut planner = RoundPlanner::default();
    let half = |round| (round % 2) * DEEPEST;
    let (cheap, dear) = ([1000.0, 1100.0, 1150.0], [1000.0, 1800.0, 2600.0]);
    for _ in 0..4 {
        serve(&mut planner, (1, 1), cheap, WARMUP, half);
        serve(&mut planner, (4, 4), dear, WARMUP, half);
    }
    let narrow = serve(&mut planner, (1, 1), cheap, WARMUP, half);
    let wide = serve(&mut planner, (4, 4), dear, WARMUP, half);
    assert!(mostly(narrow, 2) && mostly(wide, 0), "{narrow:?} {wide:?}");
}

#[test]
fn resumes_when_the_text_turns_predictable() {
    let mut planner = RoundPlanner::default();
    let us = [1000.0, 1300.0, 1600.0];
    serve(&mut planner, (8, 8), us, WARMUP, |_| 0);
    let idle = serve(&mut planner, (8, 8), us, WARMUP, |_| 0);
    assert!(mostly(idle, 0), "{idle:?}");
    serve(&mut planner, (8, 8), us, 4 * WARMUP, |_| DEEPEST);
    let used = serve(&mut planner, (8, 8), us, WARMUP, |_| DEEPEST);
    assert!(mostly(used, 2), "{used:?}");
}

#[test]
fn a_depth_that_keeps_losing_is_measured_less_and_less() {
    let mut planner = RoundPlanner::default();
    let us = [1000.0, 1750.0, 2500.0];
    let early = serve(&mut planner, (4, 4), us, WARMUP, |_| 0);
    serve(&mut planner, (4, 4), us, 10 * WARMUP, |_| 0);
    let late = serve(&mut planner, (4, 4), us, 10 * WARMUP, |_| 0);
    assert!(
        late[1] + late[2] < 4 * (early[1] + early[2]),
        "{early:?} {late:?}"
    );
    assert!(late[1] > 0 && late[2] > 0, "{late:?}");
}

#[test]
fn a_depth_out_of_reach_leaves_the_others_measured() {
    let mut planner = RoundPlanner::default();
    let us = [1000.0, 1100.0];
    let mut used = [0; DEEPEST + 1];
    for _ in 0..WARMUP {
        let depth = planner.plan(1, DEEPEST);
        used[depth] += 1;
        // The sequence never has room for more than one candidate.
        if depth > 1 {
            planner.missed(1, depth);
        } else {
            planner.observe(depth, depth);
            planner.record(1, depth, us[depth]);
        }
    }
    assert!(mostly(used, 1), "{used:?}");
}

#[test]
fn a_round_after_an_unrecorded_one_is_not_priced() {
    let mut planner = RoundPlanner::default();
    let us = [1000.0, 1100.0, 1200.0];
    let all = |_| DEEPEST;
    serve(&mut planner, (1, 1), us, WARMUP, all);
    // A failed round leaves its cost to the next one, which is recorded far slower.
    for _ in 0..WARMUP / 8 {
        planner.plan(1, DEEPEST);
        let depth = planner.plan(1, DEEPEST);
        planner.record(1, depth, 9000.0);
    }
    let used = serve(&mut planner, (1, 1), us, WARMUP / 8, all);
    assert!(mostly(used, 2), "{used:?}");
}
