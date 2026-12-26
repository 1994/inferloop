//! Device weights of an attached `block-draft` draft, with the target tensors it shares.
use crate::device::CudaDevice;
use crate::kernel_source::runtime::Allocation;
use crate::kernel_source::runtime::bf16;
use crate::mlp::{Matrix, ProjectionWeight};
use crate::stored_weights::floats;
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, TensorOp};
use infer_models::{
    DFlash2Package as BlockDraftPackage, DeviceWeight, QuantizedPackage, TensorDtype,
};

use super::super::ProgramWeights;
use super::budget;
use crate::kernel_source::runtime::DType;
use crate::resident::weights::exact_lm_head::ExactLmHeadIndex;
use std::sync::Arc;

/// Read budget for one BF16 selector codebook.
const CODEBOOK_READ_BYTES: u64 = 1 << 30;
/// Byte width of one F32 element in a selector codebook.
const F32_BYTES: usize = size_of::<f32>();

/// `spine-draft` bridge dimensions attached when the draft uses causal adjacent injection.
#[derive(Debug, Clone, Copy)]
pub struct SpineGeometry {
    pub transfer_dim: usize,
    pub message_dim: usize,
    pub transfer_eps: f32,
}

/// Static draft dimensions, taken from its configuration.
#[derive(Debug, Clone, Copy)]
pub struct Geometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocabulary: usize,
    pub block: usize,
    pub window: usize,
    pub rank: usize,
    pub top_k: usize,
    pub groups: usize,
    pub group_size: usize,
    pub mask_token: u32,
    pub epsilon: f32,
    pub causal: bool,
    pub spine: Option<SpineGeometry>,
}

/// One dynamic two-tap convolution: the base kernel `[side * tap, channels]` and the
/// projection producing its per-row group coefficients.
#[derive(Clone)]
pub struct Convolution {
    pub base: Allocation<f32>,
    pub projection: ProjectionWeight,
}

#[derive(Clone)]
pub struct Layer {
    pub input_norm: Allocation<f32>,
    pub post_norm: Allocation<f32>,
    pub q_norm: Allocation<f32>,
    pub k_norm: Allocation<f32>,
    pub attention_conv: Option<Convolution>,
    pub mlp_conv: Option<Convolution>,
    pub q: ProjectionWeight,
    pub k: ProjectionWeight,
    pub v: ProjectionWeight,
    pub o: ProjectionWeight,
    pub gate: ProjectionWeight,
    pub up: ProjectionWeight,
    pub down: ProjectionWeight,
}

/// Read budget for building the last-write transpose and Gram factor matrices.
const LAST_WRITE_MAX_BYTES: u64 = 128 * 1024 * 1024;
/// `AdjacentCausalInjection` bridge weights for `spine-draft` block-causal drafting.
#[derive(Clone)]
pub struct SpineWeights {
    pub codebook: Allocation<bf16>,
    pub readouts: Vec<ProjectionWeight>,
    pub writes: Vec<ProjectionWeight>,
    pub message: ProjectionWeight,
    pub receiver_gate: ProjectionWeight,
    pub predecessor_gate: ProjectionWeight,
    pub gate_bias: Allocation<f32>,
    /// Transpose `[message_dim, hidden]` of `writes[last]` for factorized refinement.
    pub last_write_t: ProjectionWeight,
    /// Symmetric Gram matrix `[message_dim, message_dim]` (`W_last^T W_last`).
    pub last_write_gram: ProjectionWeight,
}

/// Selector and path-scoring weights for one speculative draft variant.
#[derive(Clone)]
pub enum DraftSelector {
    Block {
        selector: Box<ProjectionWeight>,
        predecessor: Allocation<bf16>,
        successor: Allocation<bf16>,
    },
    Spine(Box<SpineWeights>),
}

#[derive(Clone)]
pub struct DraftWeights {
    pub geometry: Geometry,
    pub layers: Vec<Layer>,
    pub hidden_norm: Allocation<f32>,
    pub norm: Allocation<f32>,
    pub selector: DraftSelector,
    /// The target's input embedding and output head: the checkpoint ships neither.
    pub embedding: Allocation<bf16>,
    pub head: ProjectionWeight,
    /// Shared INT8 index over `head` when the target built one at load time.
    pub exact_head: Option<Arc<ExactLmHeadIndex>>,
    pub frequencies: Allocation<f32>,
}

impl DraftWeights {
    /// Upload the attached draft and bind the target's embedding and head to it.
    /// # Errors
    /// Rejects a package without an attached draft, unsupported encodings, a target graph
    /// without a bound embedding or head, and CUDA allocation failures.
    pub fn load(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        target: &ProgramWeights,
    ) -> Result<Self> {
        let draft = package
            .dflash2
            .take()
            .ok_or_else(|| Error::invalid("no block-draft draft is attached"))?;
        let result = Self::bind(device, package, &draft, target);
        package.dflash2 = Some(draft);
        result
    }

    fn bind(
        device: &CudaDevice,
        package: &mut QuantizedPackage,
        draft: &BlockDraftPackage,
        target: &ProgramWeights,
    ) -> Result<Self> {
        let geometry = Geometry::of(draft)?;
        if geometry.spine.is_some() && draft.config.num_hidden_layers == 0 {
            return Err(Error::invalid(
                "spine-draft requires at least one draft layer",
            ));
        }
        let with_convs = geometry.spine.is_none();
        let mut source = Source {
            device,
            package,
            draft,
        };
        let layers = (0..draft.config.num_hidden_layers)
            .map(|layer| source.layer(layer, with_convs))
            .collect::<Result<_>>()?;
        let half = geometry.head_dim / 2;
        let theta = draft.config.rope_theta();
        #[expect(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "rotary frequencies are computed in F64 and stored in F32 like the target's"
        )]
        let frequencies = (0..half)
            .map(|i| theta.powf(-((2 * i) as f64) / geometry.head_dim as f64) as f32)
            .collect();
        let selector = if geometry.spine.is_some() {
            DraftSelector::Spine(Box::new(
                source.spine_selector(draft.config.num_hidden_layers)?,
            ))
        } else {
            DraftSelector::Block {
                selector: Box::new(
                    source.projection("candidate_selector.hidden_projection.weight")?,
                ),
                predecessor: source.codebook("candidate_selector.predecessor_codebook", false)?,
                successor: source.codebook("candidate_selector.successor_codebook", false)?,
            }
        };
        let (embedding, head) = shared_target(&source.package.graph, target)?;
        if geometry.spine.is_some() && head.draft_weight().is_err() {
            return Err(Error::unsupported(
                "spine-draft requires a BF16 or FP8 target lm_head",
            ));
        }
        Ok(Self {
            geometry,
            layers,
            hidden_norm: source.vector("hidden_norm.weight")?,
            norm: source.vector("norm.weight")?,
            selector,
            embedding,
            head,
            exact_head: target.exact_lm_head.clone(),
            frequencies: device.runtime().upload(frequencies)?,
        })
    }

    /// Device bytes occupied by one exported sliding-window ring snapshot.
    ///
    /// # Errors
    /// Rejects arithmetic overflow in the ring dimensions.
    pub fn ring_snapshot_bytes(&self) -> Result<u64> {
        budget::ring_snapshot_bytes(&self.geometry, self.layers.len())
    }

    /// Device bytes the draft's own weights occupy, excluding the shared target tensors.
    pub fn bytes(&self) -> u64 {
        let projection = |weight: &ProjectionWeight| weight.bytes() as u64;
        let mut total = bytes(&self.hidden_norm)
            + bytes(&self.norm)
            + bytes(&self.frequencies)
            + match &self.selector {
                DraftSelector::Block {
                    selector,
                    predecessor,
                    successor,
                } => projection(selector.as_ref()) + bytes(predecessor) + bytes(successor),
                DraftSelector::Spine(ds) => {
                    bytes(&ds.codebook)
                        + bytes(&ds.gate_bias)
                        + projection(&ds.message)
                        + projection(&ds.receiver_gate)
                        + projection(&ds.predecessor_gate)
                        + projection(&ds.last_write_t)
                        + projection(&ds.last_write_gram)
                        + ds.readouts.iter().map(projection).sum::<u64>()
                        + ds.writes.iter().map(projection).sum::<u64>()
                }
            };
        for layer in &self.layers {
            total += [
                &layer.input_norm,
                &layer.post_norm,
                &layer.q_norm,
                &layer.k_norm,
            ]
            .into_iter()
            .map(bytes)
            .sum::<u64>();
            total += layer
                .attention_conv
                .as_ref()
                .map_or(0, |conv| bytes(&conv.base) + projection(&conv.projection));
            total += layer
                .mlp_conv
                .as_ref()
                .map_or(0, |conv| bytes(&conv.base) + projection(&conv.projection));
            total += [
                &layer.q,
                &layer.k,
                &layer.v,
                &layer.o,
                &layer.gate,
                &layer.up,
                &layer.down,
            ]
            .into_iter()
            .map(projection)
            .sum::<u64>();
        }
        total
    }
}

impl Geometry {
    fn of(draft: &BlockDraftPackage) -> Result<Self> {
        let config = &draft.config;
        let draft_config = &config.dflash_config;
        let mask_token = draft_config
            .mask_token_id
            .ok_or_else(|| Error::invalid("draft has no mask token"))?;
        let spine = draft.dspine.as_ref().map(|bridge| {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "spine-draft transfer_space_eps is representable in F32"
            )]
            let transfer_eps = bridge.transfer_space_eps as f32;
            SpineGeometry {
                transfer_dim: bridge.transfer_dim,
                message_dim: bridge.message_dim,
                transfer_eps,
            }
        });
        let (groups, group_size) = if spine.is_some() {
            (0, 0)
        } else {
            let group_size = draft_config.conv_group_size;
            if group_size == 0 || !config.hidden_size.is_multiple_of(group_size) {
                return Err(Error::invalid(
                    "block-draft conv_group_size must divide hidden_size",
                ));
            }
            (config.hidden_size / group_size, group_size)
        };
        Ok(Self {
            hidden: config.hidden_size,
            intermediate: config.intermediate_size,
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            vocabulary: config.vocab_size,
            block: draft_config.block_size,
            window: config.sliding_window,
            rank: draft_config.selector_rank,
            top_k: draft_config.selector_top_k,
            groups,
            group_size,
            mask_token: u32::try_from(mask_token).map_err(|e| Error::invalid(e.to_string()))?,
            // The norms run in F32; the configured epsilon is far above F32 resolution.
            #[expect(
                clippy::cast_possible_truncation,
                reason = "an RMSNorm epsilon is representable in F32"
            )]
            epsilon: config.rms_norm_eps as f32,
            causal: config.is_causal,
            spine,
        })
    }
}

/// Uploads the attached draft's tensors by checkpoint name.
struct Source<'a> {
    device: &'a CudaDevice,
    package: &'a mut QuantizedPackage,
    draft: &'a BlockDraftPackage,
}

impl Source<'_> {
    fn weight(&self, name: &str) -> Result<&DeviceWeight> {
        self.draft
            .weights
            .get(name)
            .ok_or_else(|| Error::invalid(format!("draft is missing {name}")))
    }

    fn vector(&mut self, name: &str) -> Result<Allocation<f32>> {
        let source = self.weight(name)?.data().clone();
        let values = floats(self.package, &source)?;
        self.device.runtime().upload(values)
    }

    fn projection(&mut self, name: &str) -> Result<ProjectionWeight> {
        let weight = self.weight(name)?.clone();
        ProjectionWeight::load(self.device, self.package, &weight)
    }

    fn codebook(&mut self, name: &str, allow_f32: bool) -> Result<Allocation<bf16>> {
        let weight = self.weight(name)?.clone();
        let dtype = weight.data().dtype;
        let bytes = self.package.read(weight.data(), CODEBOOK_READ_BYTES)?;
        let values: Vec<bf16> = match dtype {
            TensorDtype::BF16 => bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|v| bf16::from_bits(u16::from_le_bytes(*v)))
                .collect(),
            TensorDtype::F32 if allow_f32 => bytes
                .as_chunks::<F32_BYTES>()
                .0
                .iter()
                .map(|v| bf16::from_f32(f32::from_le_bytes(*v)))
                .collect(),
            _ => {
                return Err(Error::unsupported(
                    "draft selector codebooks must be BF16 (or F32 for spine-draft)",
                ));
            }
        };
        self.device.runtime().upload(values)
    }

    fn spine_factors(&mut self, last_layer: usize) -> Result<(ProjectionWeight, ProjectionWeight)> {
        let weight = self
            .weight(&format!("injection.writes.{last_layer}.weight"))?
            .data()
            .clone();
        if weight.bytes > LAST_WRITE_MAX_BYTES {
            return Err(Error::invalid("spine-draft last write exceeds read budget"));
        }
        let &[hidden, msg_dim] = weight.shape.as_slice() else {
            return Err(Error::invalid("spine-draft last write must be rank 2"));
        };
        let values = floats(self.package, &weight)?;
        let mut transposed_f32 = vec![0.0_f32; msg_dim * hidden];
        let mut transposed_bf16 = vec![bf16::from_f32(0.0); msg_dim * hidden];
        for h in 0..hidden {
            let src = &values[h * msg_dim..(h + 1) * msg_dim];
            for r in 0..msg_dim {
                let v = bf16::from_f32(src[r]);
                transposed_bf16[r * hidden + h] = v;
                transposed_f32[r * hidden + h] = v.to_f32();
            }
        }
        let mut gram = vec![bf16::from_f32(0.0); msg_dim * msg_dim];
        for i in 0..msg_dim {
            let row_i = &transposed_f32[i * hidden..(i + 1) * hidden];
            for j in i..msg_dim {
                let row_j = &transposed_f32[j * hidden..(j + 1) * hidden];
                let mut acc = 0.0_f64;
                for h in 0..hidden {
                    acc = f64::mul_add(f64::from(row_i[h]), f64::from(row_j[h]), acc);
                }
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "Gram matrix entries are computed in F64 and stored in BF16 for projection"
                )]
                let val = bf16::from_f32(acc as f32);
                gram[i * msg_dim + j] = val;
                gram[j * msg_dim + i] = val;
            }
        }
        Ok((
            ProjectionWeight::Dense(Matrix::upload(
                self.device,
                transposed_bf16,
                &[msg_dim, hidden],
            )?),
            ProjectionWeight::Dense(Matrix::upload(self.device, gram, &[msg_dim, msg_dim])?),
        ))
    }

    fn spine_selector(&mut self, layers: usize) -> Result<SpineWeights> {
        let readouts = (0..layers)
            .map(|layer| self.projection(&format!("injection.readouts.{layer}.weight")))
            .collect::<Result<_>>()?;
        let writes = (0..layers)
            .map(|layer| self.projection(&format!("injection.writes.{layer}.weight")))
            .collect::<Result<_>>()?;
        let (last_write_t, last_write_gram) = self.spine_factors(layers - 1)?;
        Ok(SpineWeights {
            codebook: self.codebook("transfer_codebook", true)?,
            readouts,
            writes,
            message: self.projection("injection.message.weight")?,
            receiver_gate: self.projection("injection.receiver_gate.weight")?,
            predecessor_gate: self.projection("injection.predecessor_gate.weight")?,
            gate_bias: self.vector("injection.gate_bias")?,
            last_write_t,
            last_write_gram,
        })
    }

    fn layer(&mut self, layer: usize, with_convs: bool) -> Result<Layer> {
        let name = |suffix: &str| format!("layers.{layer}.{suffix}");
        let conv = |source: &mut Self, prefix: &str| -> Result<Convolution> {
            Ok(Convolution {
                base: source.vector(&name(&format!("{prefix}.base_kernel")))?,
                projection: source
                    .projection(&name(&format!("{prefix}.kernel_projection.weight")))?,
            })
        };
        let (attention_conv, mlp_conv) = if with_convs {
            (
                Some(conv(self, "attention_conv")?),
                Some(conv(self, "mlp_conv")?),
            )
        } else {
            (None, None)
        };
        Ok(Layer {
            input_norm: self.vector(&name("input_layernorm.weight"))?,
            post_norm: self.vector(&name("post_attention_layernorm.weight"))?,
            q_norm: self.vector(&name("self_attn.q_norm.weight"))?,
            k_norm: self.vector(&name("self_attn.k_norm.weight"))?,
            attention_conv,
            mlp_conv,
            q: self.projection(&name("self_attn.q_proj.weight"))?,
            k: self.projection(&name("self_attn.k_proj.weight"))?,
            v: self.projection(&name("self_attn.v_proj.weight"))?,
            o: self.projection(&name("self_attn.o_proj.weight"))?,
            gate: self.projection(&name("mlp.gate_proj.weight"))?,
            up: self.projection(&name("mlp.up_proj.weight"))?,
            down: self.projection(&name("mlp.down_proj.weight"))?,
        })
    }
}

fn bytes<T: DType>(memory: &Allocation<T>) -> u64 {
    (memory.len() * size_of::<T>()) as u64
}

/// The target graph's token embedding and language-model head.
fn shared_target(
    graph: &DataflowGraph,
    target: &ProgramWeights,
) -> Result<(Allocation<bf16>, ProjectionWeight)> {
    let embedding = graph
        .nodes
        .iter()
        .find(|node| node.op == TensorOp::Embedding)
        .and_then(|node| target.embeddings.get(&node.inputs[0]))
        .ok_or_else(|| Error::invalid("target has no bound token embedding"))?;
    let logits = graph
        .logits
        .ok_or_else(|| Error::invalid("target graph has no logits"))?;
    let head = graph
        .nodes
        .iter()
        .find(|node| node.outputs.contains(&logits) && node.op == TensorOp::Linear)
        .and_then(|node| target.projections.get(&node.inputs[1]))
        .ok_or_else(|| Error::invalid("target has no bound language-model head"))?;
    Ok((embedding.clone(), head.clone()))
}
