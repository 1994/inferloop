//! Rows a program's lanes read besides their activations: external hidden states, draft fusion
//! inputs and media features.
use super::fusion_batch;
use crate::device::{CudaDevice, DeviceProfile};
use crate::kernel_source::runtime::Allocation;
use crate::resident::ProgramWeights;
use crate::resident::capture::FusionWorkspace;
use crate::resident::extent::{bytes_of, elements};
use crate::resident::geometry::ProgramGeometry;
use infer_core::{Error, Result};
use infer_ir::DataflowGraph;

/// One contiguous external-hidden allocation with its whole view, its per-lane row views and
/// fusion workspaces.
type LaneFusion = (
    Allocation<f32>,
    Vec<Allocation<f32>>,
    Vec<Option<FusionWorkspace>>,
);

/// Per-lane external hidden row views and fusion workspaces for batched captures.
///
/// A fused program consumes one external hidden per lane. One contiguous owner makes a
/// prompt chunk one host transfer; the captured graphs keep pointing at the same disjoint
/// rows, so draft priming does not upload and rebind one buffer per token. Each row
/// holds the backing storage itself, so the owner handle is free to remain the upload target.
pub(super) fn allocate_lane_fusion(
    device: &CudaDevice,
    hidden: usize,
    weights: &ProgramWeights,
    geometry: ProgramGeometry,
) -> Result<LaneFusion> {
    let width = geometry.widths().into_iter().max().unwrap_or(1);
    let memory = device.runtime().zeros(elements(&[width, hidden])?)?;
    let external = memory.rows(width)?;
    let fused = fused_lanes(weights, width, device.profile()?);
    let mut fusion = Vec::with_capacity(width);
    for lane in 0..width {
        fusion.push(FusionWorkspace::allocate(device, hidden, lane < fused)?);
    }
    Ok((memory, external, fusion))
}

/// Device bytes of a program's external hidden rows and fusion workspaces: one of each for the
/// single-lane graph, then [`allocate_lane_fusion`]'s.
/// # Errors
/// Rejects a size past the byte range.
pub fn required_bytes(
    weights: &ProgramWeights,
    hidden: usize,
    geometry: ProgramGeometry,
    profile: &DeviceProfile,
) -> Result<u64> {
    let width = geometry.widths().into_iter().max().unwrap_or(1);
    let fused = if weights.fusion.is_some() {
        1 + fused_lanes(weights, width, profile)
    } else {
        0
    };
    row_bytes(hidden, 1 + width, fused)
}

/// Bytes of `external` hidden rows and the workspaces of `fused` lanes.
/// # Errors
/// Rejects a size past the byte range.
pub(super) fn row_bytes(hidden: usize, external: usize, fused: usize) -> Result<u64> {
    bytes_of::<f32>([
        elements(&[external, hidden])?,
        elements(&[fused, FusionWorkspace::ROWS, hidden])?,
    ])
}

/// Of `width` lanes, those that need their own fusion workspace: every lane, unless batched
/// prompt fusion covers the prompt graph and only decode and verification lanes record the fusion
/// per lane.
fn fused_lanes(weights: &ProgramWeights, width: usize, profile: &DeviceProfile) -> usize {
    if weights.fusion.is_none() {
        0
    } else if fusion_batch::batched(weights, weights.prefill_width, profile) {
        weights.batch_width.max(1).min(width)
    } else {
        width
    }
}

/// Media feature rows the prompt graphs read, `[level][lane][hidden]` over the widest prompt.
pub struct MediaFeatureStore {
    /// Levels the graph adds after the media embedding, whether or not a prompt graph reads them.
    pub(super) levels: usize,
    lanes: usize,
    /// Absent when the graph adds no levels or the program captures no prompt graph.
    memory: Option<Allocation<f32>>,
}

impl MediaFeatureStore {
    pub(super) fn allocate(
        device: &CudaDevice,
        graph: &DataflowGraph,
        hidden: usize,
        geometry: ProgramGeometry,
    ) -> Result<Self> {
        let [levels, lanes] = Self::rows(graph, geometry);
        let memory = match elements(&[levels, lanes, hidden])? {
            0 => None,
            elements => Some(device.runtime().zeros(elements)?),
        };
        Ok(Self {
            levels,
            lanes,
            memory,
        })
    }

    /// Device bytes of [`Self::allocate`].
    /// # Errors
    /// Rejects a size past the byte range.
    pub fn required_bytes(
        graph: &DataflowGraph,
        hidden: usize,
        geometry: ProgramGeometry,
    ) -> Result<u64> {
        let [levels, lanes] = Self::rows(graph, geometry);
        bytes_of::<f32>([elements(&[levels, lanes, hidden])?])
    }

    /// Feature levels, and the lanes of the widest prompt.
    fn rows(graph: &DataflowGraph, geometry: ProgramGeometry) -> [usize; 2] {
        [
            graph.media_features(),
            geometry.prompts.into_iter().max().unwrap_or(0),
        ]
    }

    pub(super) const fn memory(&self) -> Option<&Allocation<f32>> {
        self.memory.as_ref()
    }

    /// Copy each media lane's feature rows into the store. A graph that adds media features needs
    /// both the request's features and a store; one that adds none accepts no features.
    pub(super) fn stage(
        &self,
        device: &CudaDevice,
        features: Option<&Allocation<f32>>,
        rows: &[(usize, usize)],
        hidden: usize,
    ) -> Result<()> {
        if self.levels == 0 {
            return if features.is_none() {
                Ok(())
            } else {
                Err(Error::invalid("the program graph adds no media features"))
            };
        }
        let memory = self
            .memory
            .as_ref()
            .ok_or_else(|| Error::unsupported("media features require a prompt graph"))?;
        let features = features
            .ok_or_else(|| Error::invalid("media prefill lacks the request's media features"))?;
        let (levels, lanes) = (self.levels, self.lanes);
        let level_elements = features.len() / levels;
        if hidden == 0 || level_elements * levels != features.len() || level_elements % hidden != 0
        {
            return Err(Error::invalid("media feature rows"));
        }
        let media_rows = level_elements / hidden;
        if rows
            .iter()
            .any(|&(lane, row)| lane >= lanes || row >= media_rows)
        {
            return Err(Error::invalid("media feature lane or row"));
        }
        let runs = rows.iter().flat_map(|&(lane, row)| {
            (0..levels).map(move |level| {
                (
                    (level * lanes + lane) * hidden,
                    (level * media_rows + row) * hidden,
                    hidden,
                )
            })
        });
        device.copy_d2d_runs(memory, features, runs)
    }
}
