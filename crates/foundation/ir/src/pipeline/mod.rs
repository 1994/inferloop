//! Multi-stage pipeline IR joining compiled stage programs with device-resident links.
mod vocoder;
use crate::{ModelIr, PrecisionPlan};
use infer_core::{Error, Result, StageId};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path};
pub use vocoder::VocoderSpec;

/// A model executed as topologically ordered stages joined by device-resident streams.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "PipelineWire")]
pub struct Pipeline {
    stages: Box<[Stage]>,
    links: Box<[Link]>,
}

#[derive(Deserialize)]
struct PipelineWire {
    stages: Box<[Stage]>,
    links: Box<[Link]>,
}

impl TryFrom<PipelineWire> for Pipeline {
    type Error = Error;

    fn try_from(wire: PipelineWire) -> Result<Self> {
        let pipeline = Self {
            stages: wire.stages,
            links: wire.links,
        };
        pipeline.validate()?;
        Ok(pipeline)
    }
}

/// One execution stage inside a [`Pipeline`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "StageWire")]
pub struct Stage {
    id: StageId,
    kind: StageKind,
    model: ModelIr,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    precision: Option<PrecisionPlan>,
    #[serde(default)]
    weight_prefix: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    component_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    vocoder: Option<VocoderSpec>,
}

#[derive(Deserialize)]
struct StageWire {
    id: StageId,
    kind: StageKind,
    model: ModelIr,
    #[serde(default)]
    precision: Option<PrecisionPlan>,
    #[serde(default)]
    weight_prefix: String,
    #[serde(default)]
    component_dir: Option<String>,
    #[serde(default)]
    vocoder: Option<VocoderSpec>,
}

impl TryFrom<StageWire> for Stage {
    type Error = Error;

    fn try_from(wire: StageWire) -> Result<Self> {
        let stage = Self::new(
            wire.id,
            wire.kind,
            wire.model,
            wire.precision,
            wire.weight_prefix,
            wire.component_dir,
        )?;
        match wire.vocoder {
            Some(spec) => stage.with_vocoder(spec),
            None => Ok(stage),
        }
    }
}

/// Execution and state model of a [`Stage`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageKind {
    /// Paged KV, prompt prefill followed by one-token or one-frame decode steps.
    Autoregressive,
    /// Causal, fixed-size carried state consuming appended rows and emitting finalized output.
    Streaming {
        /// Total device state bytes retained across steps by one active streaming lane.
        carried_bytes: u64,
    },
}

/// Directed device-resident buffer connecting a producer stage tap to a consumer stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Link {
    /// Source stage and tapped representation.
    pub from: (StageId, Tap),
    /// Downstream consumer stage reading rows from this link.
    pub to: StageId,
    /// Capacity of the device ring buffer in rows; when full, the producer defers.
    pub capacity_rows: usize,
}

/// Intermediate representation exported from a producer stage over a [`Link`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Tap {
    /// Layer-0 token embedding row of each committed token.
    TokenEmbedding,
    /// Hidden state row from a specific layer at selected multimodal positions.
    Hidden {
        /// Zero-based producer mixer layer index supplying the hidden state.
        layer: usize,
    },
    /// Discrete codebook frames emitted per step.
    Frames {
        /// Number of codebook groups carried per frame.
        groups: usize,
    },
}

impl Pipeline {
    /// Construct a single-stage pipeline for a standalone model without links.
    #[must_use]
    pub fn single(model: ModelIr) -> Self {
        Self {
            stages: vec![Stage {
                id: StageId::ONE,
                kind: StageKind::Autoregressive,
                model,
                precision: None,
                weight_prefix: String::new(),
                component_dir: None,
                vocoder: None,
            }]
            .into_boxed_slice(),
            links: Vec::new().into_boxed_slice(),
        }
    }

    /// Construct and validate a multi-stage pipeline.
    ///
    /// # Errors
    /// Returns an invalid-input error if any stage, topological order constraint, carried-state
    /// size, component path, link capacity, or tap target fails validation.
    pub fn new(stages: Vec<Stage>, links: Vec<Link>) -> Result<Self> {
        let pipeline = Self {
            stages: stages.into_boxed_slice(),
            links: links.into_boxed_slice(),
        };
        pipeline.validate()?;
        Ok(pipeline)
    }

    /// Execution stages in topological order; the first stage receives request input.
    #[must_use]
    pub const fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// Directed device-resident links between stages.
    #[must_use]
    pub const fn links(&self) -> &[Link] {
        &self.links
    }

    /// The final stage in topological order, whose completion finishes the request.
    #[must_use]
    pub fn terminal_stage(&self) -> Option<&Stage> {
        self.stages.last()
    }

    /// Whether the pipeline has exactly one stage and no links.
    #[must_use]
    pub const fn is_single_stage(&self) -> bool {
        self.stages.len() == 1 && self.links.is_empty()
    }

    /// Look up a stage by its identity.
    #[must_use]
    pub fn stage(&self, id: StageId) -> Option<&Stage> {
        self.stages.iter().find(|stage| stage.id == id)
    }

    /// Iterate over links whose producer is `stage`.
    pub fn outgoing_links(&self, stage: StageId) -> impl Iterator<Item = &Link> {
        self.links.iter().filter(move |link| link.from.0 == stage)
    }

    /// Iterate over links whose consumer is `stage`.
    pub fn incoming_links(&self, stage: StageId) -> impl Iterator<Item = &Link> {
        self.links.iter().filter(move |link| link.to == stage)
    }

    /// Validate stage definitions, topological ordering, link references, and tap bounds.
    ///
    /// # Errors
    /// Returns an invalid-input error when stages are empty, stage identities repeat, streaming
    /// stages declare zero carried bytes, component directory names escape, links violate
    /// topological order or duplicate an endpoint tap, or taps reference out-of-range layers or
    /// zero frame groups.
    pub fn validate(&self) -> Result<()> {
        if self.stages.is_empty() {
            return Err(Error::invalid("pipeline must contain at least one stage"));
        }
        let mut index_by_id = BTreeMap::new();
        for (index, stage) in self.stages.iter().enumerate() {
            stage.validate()?;
            if index_by_id.insert(stage.id, index).is_some() {
                return Err(Error::invalid(format!(
                    "duplicate pipeline stage id {}",
                    stage.id
                )));
            }
        }
        let mut seen_links = BTreeSet::new();
        for link in &self.links {
            validate_link(link, &self.stages, &index_by_id, &mut seen_links)?;
        }
        Ok(())
    }
}

impl Stage {
    /// Construct and validate a single execution stage.
    ///
    /// # Errors
    /// Returns an invalid-input error for invalid model geometry, zero streaming state bytes, or
    /// non-trivial `component_dir` path names.
    pub fn new(
        id: StageId,
        kind: StageKind,
        model: ModelIr,
        precision: Option<PrecisionPlan>,
        weight_prefix: String,
        component_dir: Option<String>,
    ) -> Result<Self> {
        let stage = Self {
            id,
            kind,
            model,
            precision,
            weight_prefix,
            component_dir,
            vocoder: None,
        };
        stage.validate()?;
        Ok(stage)
    }

    /// Stable stage identity within the pipeline.
    #[must_use]
    pub const fn id(&self) -> StageId {
        self.id
    }

    /// State and scheduling discipline of this stage.
    #[must_use]
    pub const fn kind(&self) -> StageKind {
        self.kind
    }

    /// Canonical geometry and layer specification for this stage.
    #[must_use]
    pub const fn model(&self) -> &ModelIr {
        &self.model
    }

    /// Fixed stage precision when overridden independently of the package policy.
    #[must_use]
    pub const fn precision(&self) -> Option<&PrecisionPlan> {
        self.precision.as_ref()
    }

    /// Package weight prefix holding this stage's tensors in combined checkpoints.
    #[must_use]
    pub fn weight_prefix(&self) -> &str {
        &self.weight_prefix
    }

    /// Relative subdirectory name holding this stage in split-directory packages.
    #[must_use]
    pub fn component_dir(&self) -> Option<&str> {
        self.component_dir.as_deref()
    }

    /// Optional streaming neural audio vocoder specification attached to this stage.
    #[must_use]
    pub const fn vocoder(&self) -> Option<&VocoderSpec> {
        self.vocoder.as_ref()
    }

    /// Attach a validated [`VocoderSpec`] to a streaming stage.
    ///
    /// # Errors
    /// Returns an invalid-input error if the stage is not [`StageKind::Streaming`] or the vocoder
    /// specification fails validation.
    pub fn with_vocoder(mut self, spec: VocoderSpec) -> Result<Self> {
        if !matches!(self.kind, StageKind::Streaming { .. }) {
            return Err(Error::invalid(format!(
                "vocoder spec requires a streaming stage, got stage {}",
                self.id
            )));
        }
        spec.validate()?;
        self.vocoder = Some(spec);
        Ok(self)
    }

    /// Consume the stage and return its [`ModelIr`].
    #[must_use]
    pub fn into_model(self) -> ModelIr {
        self.model
    }

    /// Validate one stage's model IR, carried-state invariant, and component directory name.
    ///
    /// # Errors
    /// Returns an invalid-input error for invalid model geometry, zero streaming state bytes, or
    /// non-trivial `component_dir` path names.
    pub fn validate(&self) -> Result<()> {
        self.model.validate()?;
        if matches!(self.kind, StageKind::Streaming { carried_bytes: 0 }) {
            return Err(Error::invalid(format!(
                "streaming stage {} must declare positive carried_bytes",
                self.id
            )));
        }
        if let Some(dir) = &self.component_dir {
            validate_component_dir(dir)?;
        }
        if let Some(vocoder) = &self.vocoder {
            if !matches!(self.kind, StageKind::Streaming { .. }) {
                return Err(Error::invalid(format!(
                    "vocoder spec requires a streaming stage, got stage {}",
                    self.id
                )));
            }
            vocoder.validate()?;
        }
        Ok(())
    }
}

fn validate_component_dir(dir: &str) -> Result<()> {
    let mut components = Path::new(dir).components();
    let is_single_normal = !dir.is_empty()
        && !dir.contains('\\')
        && !dir.contains('/')
        && matches!(components.next(), Some(Component::Normal(_)))
        && components.next().is_none();
    if !is_single_normal {
        return Err(Error::invalid(format!(
            "invalid pipeline component directory name {dir:?}"
        )));
    }
    Ok(())
}

fn validate_link(
    link: &Link,
    stages: &[Stage],
    index_by_id: &BTreeMap<StageId, usize>,
    seen_links: &mut BTreeSet<((StageId, Tap), StageId)>,
) -> Result<()> {
    if link.capacity_rows == 0 {
        return Err(Error::invalid(
            "pipeline link capacity_rows must be positive",
        ));
    }
    let &(from_id, tap) = &link.from;
    let from_idx = *index_by_id
        .get(&from_id)
        .ok_or_else(|| Error::invalid(format!("unknown pipeline producer stage {from_id}")))?;
    let to_idx = *index_by_id
        .get(&link.to)
        .ok_or_else(|| Error::invalid(format!("unknown pipeline consumer stage {}", link.to)))?;
    if from_idx >= to_idx {
        return Err(Error::invalid(format!(
            "pipeline link {from_id} -> {} violates topological order",
            link.to
        )));
    }
    if !seen_links.insert((link.from, link.to)) {
        return Err(Error::invalid(format!(
            "duplicate pipeline link from stage {from_id} to stage {}",
            link.to
        )));
    }
    let producer = &stages[from_idx];
    match tap {
        Tap::TokenEmbedding => {}
        Tap::Hidden { layer } => {
            if layer >= producer.model.mixers.len() {
                return Err(Error::invalid(format!(
                    "pipeline hidden tap layer {layer} exceeds producer layer count {}",
                    producer.model.mixers.len()
                )));
            }
        }
        Tap::Frames { groups } => {
            if groups == 0 {
                return Err(Error::invalid(
                    "pipeline frames tap requires positive groups",
                ));
            }
        }
    }
    Ok(())
}
