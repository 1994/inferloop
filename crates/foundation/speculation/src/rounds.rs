//! How many candidates a round shared by a slot pool proposes.
use std::collections::BTreeMap;

/// Weight of one candidate's outcome in the acceptance estimate of its position.
const ACCEPTANCE_WEIGHT: f64 = 1.0 / 32.0;
/// Acceptance assumed before any candidate was verified: high enough to try every depth.
const INITIAL_ACCEPTANCE: f64 = 0.7;
/// Weight of one round's duration in the estimate for its shape.
const TIME_WEIGHT: f64 = 0.2;
/// Rounds in a row that measure one depth. The first still pays for what the round before left on
/// the device, such as the draft's catch-up, so its duration is not recorded.
const PROBE_ROUNDS: u32 = 3;
/// Rounds after which a depth that was not used is measured again. Each measurement that leaves it
/// unused doubles the wait, so that depths which never pay cost next to nothing.
const PROBE_INTERVAL: u64 = 128;
/// Longest wait: a few seconds of rounds, after which the text may have turned predictable.
const LONGEST_PROBE_INTERVAL: u64 = 1024;

/// Measured cost of a round that proposes one number of candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RoundCost {
    /// Absent until a round that filled the depth was measured.
    us: Option<f64>,
    /// The round that measured it last, or tried to.
    at: Option<u64>,
    /// Rounds without a measurement after which it is due for one.
    wait: u64,
}

impl RoundCost {
    const UNTRIED: Self = Self {
        us: None,
        at: None,
        wait: PROBE_INTERVAL,
    };

    /// The last round before it is due; none when it was never tried.
    fn rests_until(&self) -> Option<u64> {
        self.at.map(|at| at + self.wait)
    }
}

/// Chooses each round's depth: the one that yields the most tokens per second, from measured
/// round durations and measured acceptance.
///
/// Whether a candidate pays depends on what one more verified row costs, which differs by weight
/// format, device and batch size, and on the text. Both are measured while serving, so no model
/// or device needs a depth of its own. A pool proposes one depth for all its sequences, because
/// its graph costs the same whichever of them fill their lanes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RoundPlanner {
    /// Probability that a position's candidate is accepted once those before it were.
    acceptance: Vec<f64>,
    /// Per slot count, the cost of a round by its candidates.
    costs: BTreeMap<usize, Vec<RoundCost>>,
    round: u64,
    /// Slot count, candidates and number of the last recorded round.
    last: Option<(usize, usize, u64)>,
    /// The slot count and depth being measured, and the rounds left for it.
    probe: Option<(usize, usize, u32)>,
}

impl RoundPlanner {
    /// Candidates the next round over `slots` slots should propose, at most `deepest`.
    pub fn plan(&mut self, slots: usize, deepest: usize) -> usize {
        self.round += 1;
        if self.acceptance.len() < deepest {
            self.acceptance.resize(deepest, INITIAL_ACCEPTANCE);
        }
        let costs = self.costs.entry(slots).or_default();
        if costs.len() <= deepest {
            costs.resize(deepest + 1, RoundCost::UNTRIED);
        }
        let probed = self
            .probe
            .take()
            .filter(|&(probed, depth, _)| probed == slots && depth <= deepest);
        if let Some((_, depth, left)) = probed
            && left > 0
        {
            self.probe = Some((slots, depth, left - 1));
            return depth;
        }
        let best = fastest(&costs[..=deepest], &self.acceptance);
        if let Some((_, depth, _)) = probed {
            let cost = &mut costs[depth];
            cost.wait = if depth == best {
                PROBE_INTERVAL
            } else {
                (2 * cost.wait).min(LONGEST_PROBE_INTERVAL)
            };
        }
        // Never tried sorts first, then the longest overdue.
        let next = (0..=deepest)
            .rev()
            .min_by_key(|&depth| costs[depth].rests_until());
        if let Some(depth) = next
            && costs[depth]
                .rests_until()
                .is_none_or(|until| self.round > until)
        {
            self.probe = Some((slots, depth, PROBE_ROUNDS - 1));
            return depth;
        }
        best
    }

    /// Record a round over `slots` slots that proposed `depth` candidates and took `elapsed_us`.
    pub fn record(&mut self, slots: usize, depth: usize, elapsed_us: f64) {
        let round = self.round;
        let settled = self.last.replace((slots, depth, round))
            == Some((slots, depth, round.saturating_sub(1)));
        if let Some(cost) = self
            .costs
            .get_mut(&slots)
            .and_then(|costs| costs.get_mut(depth))
            .filter(|_| settled && elapsed_us.is_finite() && elapsed_us > 0.0)
        {
            cost.us = Some(
                cost.us
                    .map_or(elapsed_us, |us| TIME_WEIGHT.mul_add(elapsed_us - us, us)),
            );
            cost.at = Some(round);
        }
    }

    /// Record that no sequence of a round over `slots` slots had room for the planned `depth`. The
    /// depth waits its turn again, so that one out of reach does not keep the others unmeasured.
    pub fn missed(&mut self, slots: usize, depth: usize) {
        self.probe = None;
        if let Some(cost) = self
            .costs
            .get_mut(&slots)
            .and_then(|costs| costs.get_mut(depth))
        {
            cost.at = Some(self.round);
        }
    }

    /// Record that the target accepted `accepted` of one sequence's `proposed` candidates.
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        // Nothing is known about the candidates after the first rejected one.
        let judged = proposed.min(accepted + 1);
        for (position, estimate) in self.acceptance.iter_mut().take(judged).enumerate() {
            let outcome = if position < accepted { 1.0 } else { 0.0 };
            *estimate = ACCEPTANCE_WEIGHT.mul_add(outcome - *estimate, *estimate);
        }
    }
}

/// The depth of the most tokens per microsecond among the measured `costs`.
fn fastest(costs: &[RoundCost], acceptance: &[f64]) -> usize {
    let mut best = (0, 0.0);
    let (mut tokens, mut reached) = (1.0, 1.0);
    for (depth, cost) in costs.iter().enumerate() {
        if let Some(us) = cost.us
            && tokens / us > best.1
        {
            best = (depth, tokens / us);
        }
        if let Some(acceptance) = acceptance.get(depth) {
            reached *= acceptance;
            tokens += reached;
        }
    }
    best.0
}
