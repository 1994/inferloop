//! The distributions a draft model drew its candidates from.
use infer_core::{Error, Result};
use std::ops::Range;

/// The distribution `q` a draft drew one candidate from: a few tokens and their probabilities.
/// Tokens it does not list have probability zero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftDistribution<'a> {
    tokens: &'a [u32],
    probabilities: &'a [f32],
}

impl DraftDistribution<'_> {
    /// The listed tokens with their probabilities.
    pub fn iter(&self) -> impl Iterator<Item = (u32, f32)> {
        self.tokens
            .iter()
            .copied()
            .zip(self.probabilities.iter().copied())
    }

    /// The probability of `token`.
    #[must_use]
    pub fn probability(&self, token: u32) -> f64 {
        self.iter()
            .find(|&(listed, _)| listed == token)
            .map_or(0.0, |(_, probability)| f64::from(probability))
    }
}

/// One step's draft distributions, a row per verify lane.
///
/// A row that was never set has no distribution: its candidate was chosen outright, which
/// verification treats as a distribution with all its mass on the candidate.
#[derive(Clone, Debug, Default)]
pub struct DraftTable {
    width: usize,
    tokens: Vec<u32>,
    probabilities: Vec<f32>,
}

impl DraftTable {
    /// A table of `lanes` rows of up to `width` tokens, none set.
    #[must_use]
    pub fn new(lanes: usize, width: usize) -> Self {
        Self {
            width,
            tokens: vec![0; lanes * width],
            probabilities: vec![0.0; lanes * width],
        }
    }

    /// Set the row of `lane` to `entries`, which name distinct tokens; the rest of the row lists
    /// nothing.
    /// # Errors
    /// Rejects a lane outside the table, more entries than its width, and entries that are not
    /// probabilities summing to a positive total.
    pub fn set(
        &mut self,
        lane: usize,
        entries: impl ExactSizeIterator<Item = (u32, f32)>,
    ) -> Result<()> {
        let start = lane * self.width;
        let row = start..start + self.width;
        if entries.len() > self.width || row.end > self.tokens.len() {
            return Err(Error::invariant("draft distribution row"));
        }
        let tokens = &mut self.tokens[row.clone()];
        let probabilities = &mut self.probabilities[row];
        probabilities.fill(0.0);
        for (offset, (token, probability)) in entries.enumerate() {
            tokens[offset] = token;
            probabilities[offset] = probability;
        }
        if probabilities.iter().any(|p| !(0.0..=1.0).contains(p))
            || !probabilities.iter().any(|&p| p > 0.0)
        {
            probabilities.fill(0.0);
            return Err(Error::invariant("draft distribution probabilities"));
        }
        Ok(())
    }

    /// The distribution of `lane`, or `None` when its row was not set.
    #[must_use]
    pub fn row(&self, lane: usize) -> Option<DraftDistribution<'_>> {
        let row = lane * self.width..(lane + 1) * self.width;
        let probabilities = self.probabilities.get(row.clone())?;
        probabilities
            .iter()
            .any(|&p| p > 0.0)
            .then(|| DraftDistribution {
                tokens: &self.tokens[row],
                probabilities,
            })
    }

    /// The rows of one chain's verify lanes.
    #[must_use]
    pub const fn lanes(&self, lanes: Range<usize>) -> DraftLanes<'_> {
        DraftLanes {
            table: Some(self),
            first: lanes.start,
            count: lanes.end - lanes.start,
        }
    }
}

/// One chain's rows of a [`DraftTable`]; the default has none.
#[derive(Clone, Copy, Debug, Default)]
pub struct DraftLanes<'a> {
    table: Option<&'a DraftTable>,
    first: usize,
    count: usize,
}

impl<'a> DraftLanes<'a> {
    /// The distribution the candidate verified by lane `offset` was drawn from.
    #[must_use]
    pub fn row(&self, offset: usize) -> Option<DraftDistribution<'a>> {
        self.table
            .filter(|_| offset < self.count)
            .and_then(|table| table.row(self.first + offset))
    }
}
