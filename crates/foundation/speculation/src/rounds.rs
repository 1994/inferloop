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
/// Rounds after which a depth that was not used is measured again.
const PROBE_INTERVAL: u64 = 128;

/// Measured cost of a round that proposes one number of candidates.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RoundCost {
    us: f64,
    /// The round that measured it last.
    at: u64,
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
    costs: BTreeMap<usize, Vec<Option<RoundCost>>>,
    round: u64,
    /// Slot count and candidates of the last round.
    last: Option<(usize, usize)>,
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
            costs.resize(deepest + 1, None);
        }
        if let Some((probed, depth, left)) = self.probe.take()
            && probed == slots
            && depth <= deepest
            && left > 0
        {
            self.probe = Some((slots, depth, left - 1));
            return depth;
        }
        // Never measured sorts first, then the longest ago.
        let oldest = (0..=deepest)
            .rev()
            .min_by_key(|&depth| costs[depth].map(|cost| cost.at));
        if let Some(depth) = oldest
            && costs[depth].is_none_or(|cost| self.round > cost.at + PROBE_INTERVAL)
        {
            self.probe = Some((slots, depth, PROBE_ROUNDS - 1));
            return depth;
        }
        let mut best = (0, 0.0);
        let (mut tokens, mut reached) = (1.0, 1.0);
        for (depth, cost) in costs.iter().enumerate().take(deepest + 1) {
            if let Some(cost) = cost
                && tokens / cost.us > best.1
            {
                best = (depth, tokens / cost.us);
            }
            if let Some(acceptance) = self.acceptance.get(depth) {
                reached *= acceptance;
                tokens += reached;
            }
        }
        best.0
    }

    /// Record a round over `slots` slots that proposed `depth` candidates and took `elapsed_us`.
    pub fn record(&mut self, slots: usize, depth: usize, elapsed_us: f64) {
        let settled = self.last.replace((slots, depth)) == Some((slots, depth));
        let round = self.round;
        if let Some(cost) = self
            .costs
            .get_mut(&slots)
            .and_then(|costs| costs.get_mut(depth))
            .filter(|_| settled && elapsed_us.is_finite() && elapsed_us > 0.0)
        {
            let us = cost.map_or(elapsed_us, |cost| {
                TIME_WEIGHT.mul_add(elapsed_us - cost.us, cost.us)
            });
            *cost = Some(RoundCost { us, at: round });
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
