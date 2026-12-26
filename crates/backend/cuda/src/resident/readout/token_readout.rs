//! Exact plain-greedy output for contiguous or separately allocated resident logits.
use crate::buffers::buffer;
use crate::device::{CudaDevice, ReadbackSource, Readbacks};
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Graph;
use crate::launch::greedy::{Greedy, TILE_SEARCH, TOKEN_FIELDS};
use crate::resident::ProgramWeights;
use crate::resident::extent::{bytes_of, elements, total};
use crate::resident::readout::activations::BatchOutput;
use crate::resident::weights::exact_lm_head::{ExactLmHeadIndex, ExactLmHeadScratch};
use crate::tuning::greedy::select;
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, TensorSpec};
#[cfg(test)]
use std::env::var;
use std::slice::from_ref;
use std::sync::Arc;

#[expect(
    dead_code,
    reason = "Retains device buffers referenced by the captured readout graph"
)]
enum ReadoutBacking {
    Logits(Vec<Greedy>),
    ExactLmHead(Box<ExactLmHeadScratch>),
}

pub struct TokenReadout {
    // The graph is destroyed before every buffer it references.
    graph: Graph,
    tokens: Allocation<i32>,
    readbacks: Readbacks<i32>,
    backing: ReadoutBacking,
    vocabulary: usize,
}
impl TokenReadout {
    /// Device bytes of the reduction and token pairs of `rows` lanes. Tuning picks the greedy tile
    /// later, so it counts the one with the most partials; capture falls back from the pruned
    /// head to it, so it counts the larger of the two.
    /// # Errors
    /// Rejects invalid graphs and sizes past the byte range.
    pub fn required_bytes(
        graph: &DataflowGraph,
        weights: &ProgramWeights,
        rows: usize,
    ) -> Result<u64> {
        let vocabulary = graph
            .logits
            .and_then(|id| graph.tensors.iter().find(|tensor| tensor.id == id))
            .map(TensorSpec::elements)
            .transpose()?
            .unwrap_or(0);
        let smallest = TILE_SEARCH
            .iter()
            .copied()
            .min()
            .ok_or_else(|| Error::invariant("empty greedy tile catalog"))?;
        let greedy = bytes_of::<i32>(Greedy::extents(rows, vocabulary, smallest)?)?;
        let pruned = ExactLmHeadScratch::required_bytes(graph, weights, rows)?;
        total([
            Ok(greedy.max(pruned)),
            bytes_of::<i32>([elements(&[rows, TOKEN_FIELDS])?]),
        ])
    }

    pub(in crate::resident) const fn uses_exact_lm_head(&self) -> bool {
        matches!(self.backing, ReadoutBacking::ExactLmHead(_))
    }

    pub(in crate::resident) fn exact_lm_head(
        device: &CudaDevice,
        hidden: &Allocation<f32>,
        rows: usize,
        index: Arc<ExactLmHeadIndex>,
    ) -> Result<Option<Self>> {
        #[cfg(test)]
        if var("INFER_CUDA_DEVICE_GREEDY").is_ok_and(|value| value == "0") {
            return Ok(None);
        }
        if rows == 0 || hidden.len() != rows * index.columns {
            return Ok(None);
        }
        let vocabulary = index.vocab;
        let scratch = ExactLmHeadScratch::new(device, rows, index)?;
        let tokens = device.runtime().zeros(rows * TOKEN_FIELDS)?;
        let mut recorded = false;
        let graph = device.tile().capture(|scope| {
            recorded = scratch.record(device, scope, buffer(hidden)?, buffer(&tokens)?)?;
            Ok(())
        })?;
        if !recorded {
            return Ok(None);
        }
        tracing::debug!(
            target: "infer::capture",
            device_token_readout = true,
            exact_lm_head_int8 = true,
            rows,
            vocabulary,
            "exact INT8-pruned BF16 lm_head GPU token readout captured"
        );
        Ok(Some(Self {
            graph,
            tokens,
            readbacks: Readbacks::allocated(device, rows * TOKEN_FIELDS)?,
            backing: ReadoutBacking::ExactLmHead(Box::new(scratch)),
            vocabulary,
        }))
    }
    pub(in crate::resident) fn contiguous(
        device: &CudaDevice,
        logits: &Allocation<f32>,
        rows: usize,
        weights: &ProgramWeights,
    ) -> Result<Option<Self>> {
        if rows == 0 {
            return Err(Error::invalid("token readout row count"));
        }
        Self::new(device, from_ref(logits), rows, logits.len() / rows, weights)
    }

    pub(in crate::resident) fn new(
        device: &CudaDevice,
        logits: &[Allocation<f32>],
        rows: usize,
        vocabulary: usize,
        weights: &ProgramWeights,
    ) -> Result<Option<Self>> {
        #[cfg(test)]
        if var("INFER_CUDA_DEVICE_GREEDY").is_ok_and(|value| value == "0") {
            return Ok(None);
        }
        if rows == 0 || vocabulary == 0 || logits.is_empty() {
            return Err(Error::invalid("token readout geometry"));
        }
        let per_input = if logits.len() == 1 { rows } else { 1 };
        if logits.len() * per_input != rows
            || logits
                .iter()
                .any(|input| input.len() != per_input * vocabulary)
        {
            return Err(Error::invalid("token readout logits layout"));
        }
        let tile = select(
            device,
            per_input,
            vocabulary,
            weights.autotune,
            &weights.resident_tuning,
        );
        let mut selectors = logits
            .iter()
            .map(|_| Greedy::new(device, per_input, vocabulary, tile))
            .collect::<Result<Vec<_>>>()?;
        let tokens = device.runtime().zeros(rows * TOKEN_FIELDS)?;
        let graph = device.tile().capture(|scope| {
            for (index, (selector, input)) in selectors.iter_mut().zip(logits).enumerate() {
                selector.record_into(scope, input, &tokens, index * per_input)?;
            }
            Ok(())
        })?;
        tracing::debug!(target: "infer::capture", device_token_readout=true,
            rows, vocabulary, tile, "GPU token readout captured");
        Ok(Some(Self {
            graph,
            tokens,
            readbacks: Readbacks::allocated(device, rows * TOKEN_FIELDS)?,
            backing: ReadoutBacking::Logits(selectors),
            vocabulary,
        }))
    }

    pub(in crate::resident) async fn run_async(
        &mut self,
        device: &CudaDevice,
        graph: &Graph,
        hidden_widen: Option<&Graph>,
        readbacks: &mut Readbacks,
        sources: &[Option<ReadbackSource>],
        active: &[usize],
    ) -> Result<(BatchOutput, Vec<u32>)> {
        if active.iter().any(|&row| row >= self.tokens.len() / 2) {
            return Err(Error::invalid("token readout active row"));
        }
        let (rows, pairs) = readbacks
            .run_with_tokens_async(
                device,
                graph,
                hidden_widen,
                sources,
                (&self.graph, &mut self.readbacks, self.tokens.clone()),
            )
            .await?;
        self.decode(rows, &pairs, active, sources.len() / 2)
    }

    fn decode(
        &self,
        rows: Vec<Vec<f32>>,
        pairs: &[Vec<i32>],
        active: &[usize],
        count: usize,
    ) -> Result<(BatchOutput, Vec<u32>)> {
        let pairs = pairs
            .first()
            .ok_or_else(|| Error::invariant("token readout pairs"))?;
        let tokens = active
            .iter()
            .map(|&row| Greedy::decode(&pairs[row * 2..row * 2 + 2], self.vocabulary))
            .collect::<Result<Vec<_>>>()?;
        let mut rows = rows.into_iter();
        let output = (0..count)
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("token hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("token logits readback"))?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok((output, tokens))
    }
}
