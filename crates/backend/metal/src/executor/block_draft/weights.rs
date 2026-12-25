//! Device weights for a convolution-based block draft, sharing target embeddings and head.
use super::super::loading::{ResidentWeights, storage_encoding};
use super::super::speculation::{target_weight_id, upload_encoded_weight, upload_f32_weight};
use crate::constants::F32_BYTES;
use crate::device::MetalDevice;
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, ModelIr};
use infer_kernel_api::abi::StorageEncoding;
use infer_models::{BlockDraftSpec, DeviceWeight, QuantizedPackage};
use metal::Buffer;

/// Element count of one BF16 ring entry.
pub(super) const BF16_BYTES: usize = 2;
/// Convolution sides wrapping each layer sub-block (pre and post).
pub(super) const CONV_SIDES: usize = 2;
/// Convolution kernel taps per side.
pub(super) const CONV_TAPS: usize = 2;
/// Total base-kernel planes per dynamic convolution (`CONV_SIDES * CONV_TAPS`).
pub(super) const CONV_PLANES: usize = CONV_SIDES * CONV_TAPS;

/// Static geometry of a loaded convolution-based block draft.
#[derive(Debug, Clone, Copy)]
pub(super) struct DraftGeometry {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub block: usize,
    pub window: usize,
    pub ring_rows: usize,
    pub rank: usize,
    pub top_k: usize,
    pub groups: usize,
    pub group_size: usize,
    pub mask_token: u32,
    pub epsilon: f32,
    pub rope_theta: f32,
    pub causal: bool,
}

impl DraftGeometry {
    fn from_spec(spec: &BlockDraftSpec) -> Result<Self> {
        let group_size = spec.conv_group_size;
        if group_size == 0 || !spec.hidden_size.is_multiple_of(group_size) {
            return Err(Error::invalid(
                "block-draft conv_group_size must divide hidden_size",
            ));
        }
        if spec.kv_heads == 0 || !spec.heads.is_multiple_of(spec.kv_heads) {
            return Err(Error::invalid(
                "block-draft kv_heads must divide attention heads",
            ));
        }
        if spec.block_size < 2 || spec.sliding_window == 0 {
            return Err(Error::invalid("block-draft block_size or window invalid"));
        }
        let ring_rows = spec
            .sliding_window
            .checked_add(spec.block_size)
            .ok_or_else(|| Error::invalid("block-draft ring_rows overflow"))?;
        let mask_token = u32::try_from(spec.mask_token_id)
            .map_err(|_| Error::invalid("block-draft mask token exceeds u32"))?;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "RMSNorm epsilon and RoPE theta are computed in F32 on Metal"
        )]
        let (epsilon, rope_theta) = (spec.norm_epsilon as f32, spec.rope_theta as f32);
        Ok(Self {
            hidden: spec.hidden_size,
            intermediate: spec.intermediate_size,
            heads: spec.heads,
            kv_heads: spec.kv_heads,
            head_dim: spec.head_dim,
            vocab: spec.vocab_size,
            block: spec.block_size,
            window: spec.sliding_window,
            ring_rows,
            rank: spec.selector_rank,
            top_k: spec.selector_top_k,
            groups: spec.hidden_size / group_size,
            group_size,
            mask_token,
            epsilon,
            rope_theta,
            causal: spec.is_causal,
        })
    }

    pub(super) fn kv_ring_bytes(&self, layers: usize) -> Result<u64> {
        let per_layer_side = self
            .kv_heads
            .checked_mul(self.ring_rows)
            .and_then(|n| n.checked_mul(self.head_dim))
            .and_then(|n| n.checked_mul(BF16_BYTES))
            .ok_or_else(|| Error::invalid("block-draft KV ring size overflow"))?;
        (per_layer_side as u64)
            .checked_mul(2)
            .and_then(|n| n.checked_mul(layers as u64))
            .ok_or_else(|| Error::invalid("block-draft total ring size overflow"))
    }
}

/// One projected weight tensor and its Metal storage encoding.
pub(super) struct EncodedMatrix {
    pub buffer: Buffer,
    pub encoding: StorageEncoding,
}

/// Weights for one dynamic two-tap grouped convolution.
pub(super) struct ConvWeights {
    pub base: Buffer,
    pub projection: EncodedMatrix,
}

/// Weights for one block-draft decoder layer.
pub(super) struct DraftLayer {
    pub input_norm: Buffer,
    pub post_norm: Buffer,
    pub q_norm: Buffer,
    pub k_norm: Buffer,
    pub attention_conv: ConvWeights,
    pub mlp_conv: ConvWeights,
    pub q: EncodedMatrix,
    pub k: EncodedMatrix,
    pub v: EncodedMatrix,
    pub o: EncodedMatrix,
    pub gate: EncodedMatrix,
    pub up: EncodedMatrix,
    pub down: EncodedMatrix,
}

/// Resident weights shared across proposal and ingest calls.
pub(super) struct DraftWeights {
    pub geometry: DraftGeometry,
    pub layers: Vec<DraftLayer>,
    pub hidden_norm: Buffer,
    pub norm: Buffer,
    pub selector: EncodedMatrix,
    pub predecessor: EncodedMatrix,
    pub successor: EncodedMatrix,
    /// Shared with the target model (not counted in `own_bytes`).
    pub embedding: EncodedMatrix,
    /// Shared with the target model (not counted in `own_bytes`).
    pub head: EncodedMatrix,
    pub own_bytes: u64,
}

impl DraftWeights {
    pub(super) fn load(
        gpu: &MetalDevice,
        package: &mut QuantizedPackage,
        spec: &BlockDraftSpec,
        target_model: &ModelIr,
        target_graph: &DataflowGraph,
        target_weights: &ResidentWeights,
        chunk: usize,
    ) -> Result<Self> {
        let geometry = DraftGeometry::from_spec(spec)?;
        let mut own_bytes = 0u64;
        let mut loader = WeightLoader {
            gpu,
            package,
            spec,
            chunk,
            own_bytes: &mut own_bytes,
        };
        let hidden_norm = loader.vector("hidden_norm.weight")?;
        let norm = loader.vector("norm.weight")?;
        let selector = loader.matrix("candidate_selector.hidden_projection.weight")?;
        let predecessor = loader.matrix("candidate_selector.predecessor_codebook")?;
        let successor = loader.matrix("candidate_selector.successor_codebook")?;
        let mut layers = Vec::with_capacity(spec.layers);
        for index in 0..spec.layers {
            layers.push(loader.layer(index, geometry.hidden)?);
        }
        let embedding = shared_target(target_graph, target_weights, "embed_tokens.weight")?;
        let head_slot = if target_model.tied_embeddings {
            "embed_tokens.weight"
        } else {
            "lm_head.weight"
        };
        let head = shared_target(target_graph, target_weights, head_slot)?;
        Ok(Self {
            geometry,
            layers,
            hidden_norm,
            norm,
            selector,
            predecessor,
            successor,
            embedding,
            head,
            own_bytes,
        })
    }
}

struct WeightLoader<'a> {
    gpu: &'a MetalDevice,
    package: &'a mut QuantizedPackage,
    spec: &'a BlockDraftSpec,
    chunk: usize,
    own_bytes: &'a mut u64,
}

impl WeightLoader<'_> {
    fn lookup(&self, name: &str) -> Result<DeviceWeight> {
        self.spec
            .weights
            .get(name)
            .cloned()
            .ok_or_else(|| Error::invalid(format!("block-draft missing tensor {name}")))
    }

    fn charge(&mut self, bytes: u64) -> Result<()> {
        *self.own_bytes = self
            .own_bytes
            .checked_add(bytes)
            .ok_or_else(|| Error::invalid("block-draft weight size overflow"))?;
        Ok(())
    }

    fn vector(&mut self, name: &str) -> Result<Buffer> {
        let weight = self.lookup(name)?;
        let buffer = upload_f32_weight(self.gpu, self.package, &weight, self.chunk)?;
        self.charge(buffer.length())?;
        Ok(buffer)
    }

    fn matrix(&mut self, name: &str) -> Result<EncodedMatrix> {
        let weight = self.lookup(name)?;
        let encoding = storage_encoding(&weight, name)?;
        let buffer = upload_encoded_weight(self.gpu, self.package, &weight, self.chunk)?;
        self.charge(buffer.length())?;
        Ok(EncodedMatrix { buffer, encoding })
    }

    fn conv(&mut self, prefix: &str, hidden: usize) -> Result<ConvWeights> {
        let base_name = format!("{prefix}.base_kernel");
        let base = self.vector(&base_name)?;
        let expected = (CONV_PLANES * hidden * F32_BYTES) as u64;
        if base.length() != expected {
            return Err(Error::invalid(format!(
                "block-draft {base_name} has {} bytes, expected {expected}",
                base.length()
            )));
        }
        let projection = self.matrix(&format!("{prefix}.kernel_projection.weight"))?;
        Ok(ConvWeights { base, projection })
    }

    fn layer(&mut self, index: usize, hidden: usize) -> Result<DraftLayer> {
        let p = format!("layers.{index}");
        Ok(DraftLayer {
            input_norm: self.vector(&format!("{p}.input_layernorm.weight"))?,
            post_norm: self.vector(&format!("{p}.post_attention_layernorm.weight"))?,
            q_norm: self.vector(&format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: self.vector(&format!("{p}.self_attn.k_norm.weight"))?,
            attention_conv: self.conv(&format!("{p}.attention_conv"), hidden)?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"), hidden)?,
            q: self.matrix(&format!("{p}.self_attn.q_proj.weight"))?,
            k: self.matrix(&format!("{p}.self_attn.k_proj.weight"))?,
            v: self.matrix(&format!("{p}.self_attn.v_proj.weight"))?,
            o: self.matrix(&format!("{p}.self_attn.o_proj.weight"))?,
            gate: self.matrix(&format!("{p}.mlp.gate_proj.weight"))?,
            up: self.matrix(&format!("{p}.mlp.up_proj.weight"))?,
            down: self.matrix(&format!("{p}.mlp.down_proj.weight"))?,
        })
    }
}

fn shared_target(
    graph: &DataflowGraph,
    weights: &ResidentWeights,
    slot: &str,
) -> Result<EncodedMatrix> {
    let id = target_weight_id(graph, slot)?;
    let buffer = weights
        .buffers
        .get(&id)
        .ok_or_else(|| Error::invalid(format!("missing target buffer for {slot}")))?
        .clone();
    let encoding = weights
        .formats
        .get(&id)
        .copied()
        .ok_or_else(|| Error::invalid(format!("missing target format for {slot}")))?;
    Ok(EncodedMatrix { buffer, encoding })
}
