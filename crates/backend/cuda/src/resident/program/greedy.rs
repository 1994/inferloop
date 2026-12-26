//! Draft readout and external-hidden reuse on the program's owned CUDA stream.
use super::{CudaDevice, DeviceProgram, ExternalInput};
#[cfg(test)]
#[cfg(feature = "cuda-tile")]
use crate::device::asynchronous::block_on;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::Graph;
use crate::launch::greedy::Greedy;
use crate::resident::ActivationArena;
use crate::resident::readout::activations::{readout_graph, take_readout, take_result};
use crate::resident::readout::token_readout::TokenReadout;
use crate::resident::weights::ProgramWeights;
use crate::tuning::greedy::select;
use infer_core::{Error, Result};
use infer_spi::media::mrope::ROTARY_AXES;
#[cfg(test)]
use std::env::var;

pub(super) struct ProgramReadouts {
    pub greedy: Option<DeviceGreedy>,
    pub token_readout: Option<TokenReadout>,
    pub hidden: Allocation<f32>,
    pub logits: Allocation<f32>,
    pub readout: Option<Graph>,
}
impl ProgramReadouts {
    pub(super) fn new(
        device: &CudaDevice,
        arena: &ActivationArena,
        graph: &infer_ir::DataflowGraph,
        weights: &ProgramWeights,
        vocabulary: usize,
        forward_captured: bool,
    ) -> Result<Self> {
        let mut readout_entries = Vec::new();
        let hidden = take_readout(device, arena, graph.hidden, &mut readout_entries)?;
        let logits = take_result(arena, graph.logits)?;
        let refs: Vec<_> = readout_entries
            .iter()
            .map(|(id, out)| (arena, *id, out))
            .collect();
        let readout = readout_graph(device, weights, &refs)?;
        if !forward_captured {
            return Ok(Self {
                hidden,
                logits,
                greedy: None,
                token_readout: None,
                readout,
            });
        }
        let greedy = DeviceGreedy::new(device, &logits, vocabulary, weights)?;
        let token_readout = if logits.len() == vocabulary {
            TokenReadout::contiguous(device, &logits, 1, weights)?
        } else {
            None
        };
        Ok(Self {
            greedy,
            token_readout,
            hidden,
            logits,
            readout,
        })
    }
}

pub(super) struct DeviceGreedy {
    graph: Graph,
    selector: Greedy,
}
impl DeviceGreedy {
    pub(super) fn new(
        device: &CudaDevice,
        logits: &Allocation<f32>,
        vocabulary: usize,
        weights: &ProgramWeights,
    ) -> Result<Option<Self>> {
        if weights.fusion.is_none() || logits.len() != vocabulary {
            return Ok(None);
        }
        // Internal diagnostics may compare readout paths in one test executable.
        #[cfg(test)]
        if var("INFER_CUDA_DEVICE_GREEDY").is_ok_and(|v| v == "0") {
            return Ok(None);
        }
        let tile = select(
            device,
            1,
            vocabulary,
            weights.autotune,
            &weights.resident_tuning,
        );
        let selector = Greedy::new(device, 1, vocabulary, tile)?;
        let graph = device
            .tile()
            .capture(|scope| selector.record(scope, logits))?;
        tracing::debug!(target:"infer::capture", device_greedy=true, rows=1, vocabulary, tile, "draft GPU token readout captured");
        Ok(Some(Self { graph, selector }))
    }
}
impl DeviceProgram {
    pub(crate) const fn has_device_greedy(&self) -> bool {
        self.greedy.is_some()
    }
    /// The first draft consumes a target hidden row; later drafts reuse their own resident output.
    #[cfg(test)]
    #[cfg(feature = "cuda-tile")]
    pub(crate) fn step_greedy(
        &mut self,
        token: u32,
        position: usize,
        kv_position: usize,
        external: Option<&[f32]>,
    ) -> Result<u32> {
        block_on(self.step_greedy_async(token, position, kv_position, external))
    }

    pub(crate) async fn step_greedy_async(
        &mut self,
        token: u32,
        position: usize,
        kv_position: usize,
        external: Option<&[f32]>,
    ) -> Result<u32> {
        if self.greedy.is_none() {
            return Err(Error::unsupported("device greedy readout unavailable"));
        }
        let previous = self.hidden.clone();
        let external =
            external.map_or_else(|| ExternalInput::Device(&previous), ExternalInput::Host);
        self.prepare_step_async(
            token,
            [position; ROTARY_AXES],
            kv_position,
            Some(external),
            true,
        )
        .await?;
        let greedy = self
            .greedy
            .as_mut()
            .ok_or_else(|| Error::invariant("device greedy readout"))?;
        self.device
            .tile()
            .run(self.graph.launch().followed_by(|| greedy.graph.launch()))
            .await?;
        let tokens = greedy.selector.read_async(&self.device).await?;
        let token = *tokens
            .first()
            .ok_or_else(|| Error::invariant("device greedy token readback"))?;
        self.last_batch = None;
        self.next_position = kv_position + 1;
        Ok(token)
    }
}
