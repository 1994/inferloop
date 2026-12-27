//! One description of the graph rows retained by capture, workspace preparation and admission.
use super::ProgramWeights;
use crate::constants::{BASE_WIDEST_PREFILL_LANES, PREFILL_LANES};
use std::iter::once;

/// Prompt graphs between the narrow and the wide graph, each half the next wider one.
const PROMPT_LADDER_RUNGS: usize = 2;
/// Steps between the widest graph and half its rows (at or below [`BASE_WIDEST_PREFILL_LANES`]),
/// so a long prompt pads at most this fraction (`1/16`) of the widest graph.
const WIDE_STEPS: usize = 16;
/// Coarse step divisor above [`BASE_WIDEST_PREFILL_LANES`], capturing only the midpoint rung
/// (e.g. `3072` between `4096` and `2048`) so wider prompts do not inflate graph capture memory
/// or startup projection tuning while keeping clean tail splitting.
const COARSE_WIDE_STEPS: usize = 4;
/// Widest graph worth stepping. Below it a replay's fixed cost outweighs the padded rows.
const MIN_STEPPED_WIDTH: usize = 1024;

/// Each prompt width owns an activation arena; projection buffers share distinct widths.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramGeometry {
    pub verification: usize,
    /// Wide and narrow prompt graphs, respectively; zero means absent.
    pub prompts: [usize; 2],
}
impl ProgramGeometry {
    pub(crate) const fn new(weights: &ProgramWeights, requested: bool) -> Self {
        let verification = requested || weights.prefill_width < PREFILL_LANES;
        let wide_prompt = verification || weights.narrow_prefill_width < PREFILL_LANES;
        Self::from_flags(
            weights.batch_width,
            weights.prefill_width,
            weights.narrow_prefill_width,
            verification,
            wide_prompt,
        )
    }
    pub(crate) const fn from_flags(
        batch: usize,
        wide: usize,
        narrow: usize,
        verification: bool,
        wide_prompt: bool,
    ) -> Self {
        Self {
            verification: if verification && batch > 1 { batch } else { 0 },
            prompts: [
                if wide_prompt && wide >= PREFILL_LANES {
                    wide
                } else {
                    0
                },
                if narrow >= PREFILL_LANES && (narrow < wide || !wide_prompt) {
                    narrow
                } else {
                    0
                },
            ],
        }
    }
    /// Shared workers can trade prompt scratch for more resident decode slots.
    pub(crate) const fn worker(weights: &ProgramWeights, width: usize) -> Self {
        let wide = if width < weights.prefill_width {
            width
        } else {
            weights.prefill_width
        };
        let narrow = if weights.narrow_prefill_width < wide {
            weights.narrow_prefill_width
        } else {
            wide
        };
        Self::from_flags(weights.batch_width, wide, narrow, false, true)
    }
    pub(crate) const fn prompt_lanes(self) -> usize {
        self.prompts[0] + self.prompts[1]
    }
    pub(crate) const fn arena_lanes(self) -> usize {
        1 + self.verification + self.prompt_lanes()
    }
    pub(crate) fn widths(self) -> Vec<usize> {
        let mut widths = vec![1];
        let prompts = self.prompt_widths();
        for width in once(self.verification).chain(prompts.into_iter().rev()) {
            if width > 1 && !widths.contains(&width) {
                widths.push(width);
            }
        }
        widths
    }
    /// Whether the prompt graph of `width` rows is one of the intermediate stepped rungs between
    /// power-of-two wide widths. Such a graph mostly holds the end of a prompt, so it is captured
    /// only with the logits readout, which a chunk that wants none can replay as well.
    pub(crate) const fn stepped(self, width: usize) -> bool {
        let [wide, narrow] = self.prompts;
        if width == 0 || width >= wide || width == narrow {
            return false;
        }
        if wide > BASE_WIDEST_PREFILL_LANES {
            let base = wide / 2;
            (width > base && width < wide) || (width > base / 2 && width < base)
        } else {
            width > wide / 2
        }
    }
    /// How many prompt graphs are such steps.
    pub(crate) fn stepped_graphs(self) -> usize {
        self.prompt_widths()
            .into_iter()
            .filter(|&width| self.stepped(width))
            .count()
    }
    /// Extra full (`prefill` + `prefill_last`) prompt graphs captured for widths strictly above
    /// [`BASE_WIDEST_PREFILL_LANES`]. Zero for `<= 2048`; `2` for `4096`.
    pub(crate) fn extra_wide_prompt_graphs(self) -> u64 {
        /// Each non-stepped prompt width captures both a middle (`prefill`) and final
        /// (`prefill_last`) CUDA graph.
        const GRAPHS_PER_FULL_WIDTH: u64 = 2;
        if self.prompts[0] <= BASE_WIDEST_PREFILL_LANES {
            return 0;
        }
        let extra_widths = self
            .prompt_widths()
            .into_iter()
            .filter(|&width| width > BASE_WIDEST_PREFILL_LANES && !self.stepped(width))
            .count() as u64;
        extra_widths.saturating_mul(GRAPHS_PER_FULL_WIDTH)
    }
    /// Every prompt graph width, widest first: the wide graph, the rungs that halve down from
    /// it while they stay above the narrow graph, then the narrow graph. Without a narrow graph
    /// there is no gap to fill and no rung.
    ///
    /// Widths above [`BASE_WIDEST_PREFILL_LANES`] step coarsely (`COARSE_WIDE_STEPS`) between the
    /// widest rung and its half, then keep the established `<= 2048` ladder rungs below that half.
    ///
    /// A prompt chunk costs one fixed-width replay whatever its token count, so a chunk
    /// replays on the narrowest graph that holds it. On a 27B hybrid model a 65-token chunk
    /// took 99 ms on the 1024-row graph and 37 ms on a 256-row one, while a 64-token chunk took
    /// 25 ms on the 64-row graph. Narrower graphs capture against the widest graph's
    /// activation scratch, so a rung costs graphs, not another arena.
    pub(crate) fn prompt_widths(self) -> Vec<usize> {
        let [wide, narrow] = self.prompts;
        let mut widths =
            Vec::with_capacity(PROMPT_LADDER_RUNGS + WIDE_STEPS / 2 + COARSE_WIDE_STEPS / 2 + 2);
        if wide > 0 {
            widths.push(wide);
        }
        // Rungs only fill the gap between two captured graphs; a lone graph keeps its width.
        if wide > 0 && narrow > 0 {
            if wide > BASE_WIDEST_PREFILL_LANES {
                let step = wide / COARSE_WIDE_STEPS;
                if step.is_multiple_of(PREFILL_LANES) {
                    widths.extend(
                        (1..COARSE_WIDE_STEPS / 2)
                            .map(|steps| wide - steps * step)
                            .take_while(|&width| width > narrow),
                    );
                }
                let base = wide / 2;
                if base > narrow && base >= PREFILL_LANES && base.is_multiple_of(PREFILL_LANES) {
                    widths.push(base);
                    push_ladder_below(&mut widths, base, narrow);
                }
            } else {
                push_ladder_below(&mut widths, wide, narrow);
            }
        }
        if narrow > 0 && !widths.contains(&narrow) {
            widths.push(narrow);
        }
        widths
    }
}

/// Append the fine stepped rungs and halving rungs strictly between `top` and `narrow`.
fn push_ladder_below(widths: &mut Vec<usize>, top: usize, narrow: usize) {
    let step = top / WIDE_STEPS;
    if top >= MIN_STEPPED_WIDTH && step.is_multiple_of(PREFILL_LANES) {
        widths.extend(
            (1..WIDE_STEPS / 2)
                .map(|steps| top - steps * step)
                .take_while(|&width| width > narrow),
        );
    }
    let mut rung = top;
    for _ in 0..PROMPT_LADDER_RUNGS {
        rung /= 2;
        if rung <= narrow || rung < PREFILL_LANES || !rung.is_multiple_of(PREFILL_LANES) {
            break;
        }
        widths.push(rung);
    }
}

/// Fraction denominator (`1/8 = 12.5%`) of saved padded rows required before splitting a
/// prompt tail across two smaller ladder rungs instead of padding up to one wider rung.
const LADDER_SPLIT_SAVING_DIVISOR: usize = 8;

/// Choose the next chunk length for `remaining` tokens across sorted ascending prompt `rungs`.
#[must_use]
pub(super) fn optimal_chunk_len(rungs: &[usize], remaining: usize) -> usize {
    let Some(&widest) = rungs.last() else {
        return remaining;
    };
    if remaining == 0 || remaining >= widest {
        return widest.min(remaining);
    }
    let up = rungs
        .iter()
        .copied()
        .find(|&width| width >= remaining)
        .unwrap_or(widest);
    let Some(down) = rungs.iter().rev().copied().find(|&width| width < remaining) else {
        return remaining;
    };
    let tail = remaining - down;
    let tail_rung = rungs
        .iter()
        .copied()
        .find(|&width| width >= tail)
        .unwrap_or(widest);
    if down.saturating_add(tail_rung) <= up.saturating_sub(up / LADDER_SPLIT_SAVING_DIVISOR) {
        down
    } else {
        remaining
    }
}
