//! Weight loading and expert packing for the CUDA multi-codebook speech decoder.
//!
//! Converts F32 tensors to BF16 at load time so Tensor-Core `cublaslt::gemm_bf16` and packed BF16
//! `MoE` kernels share a single device layout. Zero `unsafe` blocks.
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, bf16};
use infer_core::{Error, Result};
use infer_ir::DType;
use infer_models::{SafetensorsFile, TensorDtype};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::read;
use std::path::Path;

/// Maximum raw byte size accepted for any single tensor (2 GiB).
const MAX_TENSOR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum head width supported by CUDA Q/K norm and attention kernels.
const MAX_HEAD_DIM: usize = 128;
/// Number of 3D multimodal `RoPE` axes (`[t, h, w]`).
const MROPE_AXES: usize = 3;
/// Byte width of one F32 element.
const F32_BYTES: usize = 4;
/// Byte width of one BF16 element.
const BF16_BYTES: usize = 2;

/// In-memory tensor source keyed by Hugging Face safetensors tensor name.
pub type TalkerTensorMap = BTreeMap<String, (Vec<usize>, DType, Vec<u8>)>;

/// Geometry for the dense intra-step residual code predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct CodePredictorConfig {
    /// Number of dense transformer layers.
    pub layers: usize,
    /// Hidden width.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate width.
    pub intermediate_size: usize,
    /// Query head count.
    pub query_heads: usize,
    /// Key/value head count.
    pub kv_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f64,
    /// Vocabulary size for each residual codebook group.
    pub vocab_size: usize,
}

/// Complete configuration for loading and running a multi-codebook speech decoder on CUDA.
#[derive(Debug, Clone, PartialEq)]
pub struct CudaTalkerConfig {
    /// Number of main backbone layers.
    pub layers: usize,
    /// Main backbone hidden width.
    pub hidden_size: usize,
    /// Main backbone dense/projection intermediate width (`ResizeMLP` projections).
    pub intermediate_size: usize,
    /// Main backbone query head count.
    pub query_heads: usize,
    /// Main backbone key/value head count.
    pub kv_heads: usize,
    /// Main backbone per-head width.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency.
    pub rope_theta: f64,
    /// Main backbone codec-0 vocabulary size.
    pub vocab_size: usize,
    /// Number of routed `MoE` experts per layer.
    pub num_experts: usize,
    /// Active routed experts selected per token.
    pub num_experts_per_tok: usize,
    /// Routed expert intermediate width.
    pub moe_intermediate_size: usize,
    /// Optional sigmoid-gated shared expert intermediate width.
    pub shared_expert_intermediate_size: usize,
    /// Whether top-k routing probabilities are renormalized to sum to 1.
    pub norm_topk_prob: bool,
    /// Whether 3D multimodal `RoPE` uses interleaved axis assignment.
    pub mrope_interleaved: bool,
    /// Section counts `[t, h, w]` for interleaved 3D `RoPE`.
    pub mrope_section: [usize; MROPE_AXES],
    /// Upstream hidden width accepted by `hidden_projection` and `text_projection`.
    pub thinker_hidden_size: usize,
    /// Total number of codebook groups including codebook 0.
    pub num_code_groups: usize,
    /// Intra-step dense code predictor geometry.
    pub code_predictor: CodePredictorConfig,
}

#[derive(Deserialize)]
struct RawRopeParams {
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    interleaved: Option<bool>,
    #[serde(default)]
    mrope_section: Option<[usize; MROPE_AXES]>,
}

#[derive(Deserialize)]
struct RawTextCfg {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    #[serde(default)]
    rope_scaling: Option<RawRopeParams>,
    vocab_size: usize,
    #[serde(alias = "num_local_experts")]
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    #[serde(default)]
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    norm_topk_prob: bool,
}

#[derive(Deserialize)]
struct RawCpCfg {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    rms_norm_eps: f32,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_parameters: Option<RawRopeParams>,
    vocab_size: usize,
}

#[derive(Deserialize)]
struct RawTalkerCfg {
    text_config: RawTextCfg,
    code_predictor_config: RawCpCfg,
    thinker_hidden_size: usize,
    num_code_groups: usize,
}

#[derive(Deserialize)]
struct RawCombinedTalker {
    talker_config: RawTalkerCfg,
}

impl CudaTalkerConfig {
    /// Validate backbone and code-predictor geometry before allocating CUDA buffers.
    ///
    /// # Errors
    /// Returns an invalid-input error if any dimension is zero, head widths exceed 128, or head
    /// counts do not divide cleanly.
    pub fn validate(&self) -> Result<()> {
        let cp = &self.code_predictor;
        if self.layers == 0
            || self.hidden_size == 0
            || self.intermediate_size == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.head_dim > MAX_HEAD_DIM
            || !self.head_dim.is_multiple_of(2)
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.vocab_size < 2
            || self.num_experts == 0
            || self.num_experts_per_tok == 0
            || self.num_experts_per_tok > self.num_experts
            || self.moe_intermediate_size == 0
            || self.thinker_hidden_size == 0
            || self.num_code_groups < 2
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || cp.layers == 0
            || cp.hidden_size != self.hidden_size
            || cp.intermediate_size == 0
            || cp.query_heads == 0
            || cp.kv_heads == 0
            || cp.head_dim == 0
            || cp.head_dim > MAX_HEAD_DIM
            || !cp.head_dim.is_multiple_of(2)
            || !cp.query_heads.is_multiple_of(cp.kv_heads)
            || cp.vocab_size < 2
            || !cp.rms_norm_eps.is_finite()
            || cp.rms_norm_eps <= 0.0
        {
            return Err(Error::invalid("invalid CUDA talker configuration"));
        }
        Ok(())
    }

    /// Parse either standalone `talker/config.json` or combined config carrying `talker_config`.
    ///
    /// Supports both transformers 4.x (`rope_theta`, `num_experts`) and transformers 5.x
    /// (`rope_parameters.rope_theta`, `num_local_experts`).
    ///
    /// # Errors
    /// Returns an invalid-input error if JSON parsing or validation fails.
    pub fn from_config_json(bytes: &[u8]) -> Result<Self> {
        let raw = serde_json::from_slice::<RawCombinedTalker>(bytes)
            .map(|c| c.talker_config)
            .or_else(|_| serde_json::from_slice::<RawTalkerCfg>(bytes))
            .map_err(|e| Error::invalid(format!("invalid talker config.json: {e}")))?;
        let t = raw.text_config;
        let cp = raw.code_predictor_config;
        let rope_theta = t
            .rope_theta
            .or_else(|| t.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .ok_or_else(|| Error::invalid("talker text_config missing rope_theta"))?;
        let cp_rope_theta = cp
            .rope_theta
            .or_else(|| cp.rope_parameters.as_ref().and_then(|p| p.rope_theta))
            .ok_or_else(|| Error::invalid("code_predictor_config missing rope_theta"))?;
        let mrope = t.rope_scaling.as_ref().or(t.rope_parameters.as_ref());
        let cfg = Self {
            layers: t.num_hidden_layers,
            hidden_size: t.hidden_size,
            intermediate_size: t.intermediate_size,
            query_heads: t.num_attention_heads,
            kv_heads: t.num_key_value_heads,
            head_dim: t.head_dim.unwrap_or(t.hidden_size / t.num_attention_heads),
            rms_norm_eps: t.rms_norm_eps,
            rope_theta,
            vocab_size: t.vocab_size,
            num_experts: t.num_experts,
            num_experts_per_tok: t.num_experts_per_tok,
            moe_intermediate_size: t.moe_intermediate_size,
            shared_expert_intermediate_size: t.shared_expert_intermediate_size,
            norm_topk_prob: t.norm_topk_prob,
            mrope_interleaved: mrope.and_then(|m| m.interleaved).unwrap_or(false),
            mrope_section: mrope.and_then(|m| m.mrope_section).unwrap_or([0, 0, 0]),
            thinker_hidden_size: raw.thinker_hidden_size,
            num_code_groups: raw.num_code_groups,
            code_predictor: CodePredictorConfig {
                layers: cp.num_hidden_layers,
                hidden_size: cp.hidden_size,
                intermediate_size: cp.intermediate_size,
                query_heads: cp.num_attention_heads,
                kv_heads: cp.num_key_value_heads,
                head_dim: cp
                    .head_dim
                    .unwrap_or(cp.hidden_size / cp.num_attention_heads),
                rms_norm_eps: cp.rms_norm_eps,
                rope_theta: cp_rope_theta,
                vocab_size: cp.vocab_size,
            },
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

pub(super) struct ResizeMlpWeights {
    pub(super) fc1_w: Allocation<bf16>,
    pub(super) fc1_b: Allocation<bf16>,
    pub(super) fc2_w: Allocation<bf16>,
    pub(super) fc2_b: Allocation<bf16>,
}

pub(super) struct TalkerLayerWeights {
    pub(super) input_ln: Allocation<bf16>,
    pub(super) q_proj: Allocation<bf16>,
    pub(super) k_proj: Allocation<bf16>,
    pub(super) v_proj: Allocation<bf16>,
    pub(super) o_proj: Allocation<bf16>,
    pub(super) q_norm: Allocation<bf16>,
    pub(super) k_norm: Allocation<bf16>,
    pub(super) post_ln: Allocation<bf16>,
    pub(super) router: Allocation<bf16>,
    pub(super) gate_experts: Allocation<bf16>,
    pub(super) up_experts: Allocation<bf16>,
    pub(super) down_experts: Allocation<bf16>,
    pub(super) shared_gate: Option<Allocation<bf16>>,
    pub(super) shared_up: Option<Allocation<bf16>>,
    pub(super) shared_down: Option<Allocation<bf16>>,
    pub(super) shared_gate_scalar: Option<Allocation<bf16>>,
}

pub(super) struct CpLayerWeights {
    pub(super) input_ln: Allocation<bf16>,
    pub(super) q_proj: Allocation<bf16>,
    pub(super) k_proj: Allocation<bf16>,
    pub(super) v_proj: Allocation<bf16>,
    pub(super) o_proj: Allocation<bf16>,
    pub(super) q_norm: Allocation<bf16>,
    pub(super) k_norm: Allocation<bf16>,
    pub(super) post_ln: Allocation<bf16>,
    pub(super) gate_proj: Allocation<bf16>,
    pub(super) up_proj: Allocation<bf16>,
    pub(super) down_proj: Allocation<bf16>,
}

pub(super) struct CudaTalkerWeights {
    pub(super) hidden_projection: ResizeMlpWeights,
    pub(super) text_projection: ResizeMlpWeights,
    pub(super) codec_embedding: Allocation<bf16>,
    pub(super) layers: Vec<TalkerLayerWeights>,
    pub(super) norm: Allocation<bf16>,
    pub(super) codec_head: Allocation<bf16>,
    pub(super) cp_embeddings: Vec<Allocation<bf16>>,
    pub(super) cp_layers: Vec<CpLayerWeights>,
    pub(super) cp_norm: Allocation<bf16>,
    pub(super) cp_heads: Vec<Allocation<bf16>>,
}

/// Load all safetensors files inside `dir` (single shard or `model.safetensors.index.json`).
///
/// # Errors
/// Returns an error if the directory cannot be read, any shard is invalid, or a tensor exceeds
/// the size bound.
pub fn load_safetensors_dir(dir: &Path, strip_prefix: &str) -> Result<TalkerTensorMap> {
    let mut map = TalkerTensorMap::new();
    let index_path = dir.join("model.safetensors.index.json");
    let shard_names: Vec<String> = if index_path.exists() {
        #[derive(Deserialize)]
        struct Index {
            weight_map: BTreeMap<String, String>,
        }
        let raw = read(&index_path).map_err(|e| Error::invalid(format!("read index: {e}")))?;
        let idx: Index = serde_json::from_slice(&raw)
            .map_err(|e| Error::invalid(format!("parse index: {e}")))?;
        let mut unique: Vec<String> = idx.weight_map.into_values().collect();
        unique.sort();
        unique.dedup();
        unique
    } else {
        vec!["model.safetensors".to_owned()]
    };
    for shard in shard_names {
        let st = SafetensorsFile::open(dir.join(&shard))?;
        for (name, header) in &st.tensors {
            let key = if strip_prefix.is_empty() {
                name.clone()
            } else if let Some(rest) = name.strip_prefix(strip_prefix) {
                rest.to_owned()
            } else {
                continue;
            };
            let dtype = match header.dtype {
                TensorDtype::F32 => DType::F32,
                TensorDtype::BF16 => DType::Bf16,
                other => {
                    return Err(Error::unsupported(format!(
                        "unsupported talker tensor dtype {other:?} for {key}"
                    )));
                }
            };
            let raw = st.bytes(name, MAX_TENSOR_BYTES)?;
            map.insert(key, (header.shape.clone(), dtype, raw.to_vec()));
        }
    }
    Ok(map)
}

fn raw_to_bf16_vec(dtype: DType, bytes: &[u8]) -> Result<Vec<bf16>> {
    match dtype {
        DType::Bf16 => {
            if !bytes.len().is_multiple_of(BF16_BYTES) {
                return Err(Error::invalid("unaligned BF16 tensor bytes"));
            }
            let (chunks, _) = bytes.as_chunks::<2>();
            Ok(chunks
                .iter()
                .map(|&pair| bf16::from_le_bytes(pair))
                .collect())
        }
        DType::F32 => {
            if !bytes.len().is_multiple_of(F32_BYTES) {
                return Err(Error::invalid("unaligned F32 tensor bytes"));
            }
            let (chunks, _) = bytes.as_chunks::<F32_BYTES>();
            Ok(chunks
                .iter()
                .map(|&quad| bf16::from_f32(f32::from_le_bytes(quad)))
                .collect())
        }
        other => Err(Error::unsupported(format!("unsupported dtype {other:?}"))),
    }
}

fn upload_bf16(
    device: &CudaDevice,
    map: &TalkerTensorMap,
    name: &str,
    expected: &[usize],
) -> Result<Allocation<bf16>> {
    let (shape, dtype, bytes) = map
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing talker tensor {name}")))?;
    if shape.as_slice() != expected {
        return Err(Error::invalid(format!(
            "talker tensor {name} shape {shape:?} != expected {expected:?}"
        )));
    }
    let vals = raw_to_bf16_vec(*dtype, bytes)?;
    device.runtime().upload(vals).map_err(device_error)
}

fn upload_packed_experts(
    device: &CudaDevice,
    map: &TalkerTensorMap,
    prefix: &str,
    proj: &str,
    experts: usize,
    rows: usize,
    cols: usize,
) -> Result<Allocation<bf16>> {
    let fused_name = match proj {
        "gate_proj" | "up_proj" => format!("{prefix}mlp.experts.gate_up_proj"),
        "down_proj" => format!("{prefix}mlp.experts.down_proj"),
        other => return Err(Error::invalid(format!("unknown expert projection {other}"))),
    };
    if let Some((shape, dtype, bytes)) = map.get(&fused_name) {
        let all = raw_to_bf16_vec(*dtype, bytes)?;
        let half = rows * cols;
        let packed = match proj {
            "down_proj" => {
                if shape.as_slice() != [experts, rows, cols] {
                    return Err(Error::invalid(format!(
                        "fused {fused_name} shape {shape:?}"
                    )));
                }
                all
            }
            "gate_proj" | "up_proj" => {
                if shape.as_slice() != [experts, rows * 2, cols] {
                    return Err(Error::invalid(format!(
                        "fused {fused_name} shape {shape:?}"
                    )));
                }
                let is_up = proj == "up_proj";
                let mut out = Vec::with_capacity(experts * half);
                for e in 0..experts {
                    let base = e * 2 * half + usize::from(is_up) * half;
                    out.extend_from_slice(&all[base..base + half]);
                }
                out
            }
            _ => unreachable!(),
        };
        return device.runtime().upload(packed).map_err(device_error);
    }
    let slice_elems = rows
        .checked_mul(cols)
        .ok_or_else(|| Error::invalid("expert slice overflow"))?;
    let mut packed = Vec::with_capacity(experts * slice_elems);
    for e in 0..experts {
        let name = format!("{prefix}mlp.experts.{e}.{proj}.weight");
        let (shape, dtype, bytes) = map
            .get(&name)
            .ok_or_else(|| Error::invalid(format!("missing talker tensor {name}")))?;
        if shape.as_slice() != [rows, cols] {
            return Err(Error::invalid(format!(
                "expert tensor {name} shape mismatch"
            )));
        }
        let vals = raw_to_bf16_vec(*dtype, bytes)?;
        packed.extend_from_slice(&vals);
    }
    device.runtime().upload(packed).map_err(device_error)
}

fn load_resize_mlp(
    device: &CudaDevice,
    map: &TalkerTensorMap,
    prefix: &str,
    in_dim: usize,
    inter_dim: usize,
    out_dim: usize,
) -> Result<ResizeMlpWeights> {
    Ok(ResizeMlpWeights {
        fc1_w: upload_bf16(
            device,
            map,
            &format!("{prefix}.linear_fc1.weight"),
            &[inter_dim, in_dim],
        )?,
        fc1_b: upload_bf16(
            device,
            map,
            &format!("{prefix}.linear_fc1.bias"),
            &[inter_dim],
        )?,
        fc2_w: upload_bf16(
            device,
            map,
            &format!("{prefix}.linear_fc2.weight"),
            &[out_dim, inter_dim],
        )?,
        fc2_b: upload_bf16(
            device,
            map,
            &format!("{prefix}.linear_fc2.bias"),
            &[out_dim],
        )?,
    })
}

struct SharedExpertWeights {
    gate: Option<Allocation<bf16>>,
    up: Option<Allocation<bf16>>,
    down: Option<Allocation<bf16>>,
    gate_scalar: Option<Allocation<bf16>>,
}

fn load_shared_expert(
    device: &CudaDevice,
    map: &TalkerTensorMap,
    prefix: &str,
    h: usize,
    sh: usize,
) -> Result<SharedExpertWeights> {
    if sh == 0 {
        return Ok(SharedExpertWeights {
            gate: None,
            up: None,
            down: None,
            gate_scalar: None,
        });
    }
    Ok(SharedExpertWeights {
        gate: Some(upload_bf16(
            device,
            map,
            &format!("{prefix}mlp.shared_expert.gate_proj.weight"),
            &[sh, h],
        )?),
        up: Some(upload_bf16(
            device,
            map,
            &format!("{prefix}mlp.shared_expert.up_proj.weight"),
            &[sh, h],
        )?),
        down: Some(upload_bf16(
            device,
            map,
            &format!("{prefix}mlp.shared_expert.down_proj.weight"),
            &[h, sh],
        )?),
        gate_scalar: Some(upload_bf16(
            device,
            map,
            &format!("{prefix}mlp.shared_expert_gate.weight"),
            &[1, h],
        )?),
    })
}

fn load_talker_layers(
    device: &CudaDevice,
    cfg: &CudaTalkerConfig,
    map: &TalkerTensorMap,
) -> Result<Vec<TalkerLayerWeights>> {
    let h = cfg.hidden_size;
    let q_w = cfg.query_heads * cfg.head_dim;
    let kv_w = cfg.kv_heads * cfg.head_dim;
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("model.layers.{l}.");
        let shared = load_shared_expert(device, map, &p, h, cfg.shared_expert_intermediate_size)?;
        layers.push(TalkerLayerWeights {
            input_ln: upload_bf16(device, map, &format!("{p}input_layernorm.weight"), &[h])?,
            q_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.q_proj.weight"),
                &[q_w, h],
            )?,
            k_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.k_proj.weight"),
                &[kv_w, h],
            )?,
            v_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.v_proj.weight"),
                &[kv_w, h],
            )?,
            o_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.o_proj.weight"),
                &[h, q_w],
            )?,
            q_norm: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.q_norm.weight"),
                &[cfg.head_dim],
            )?,
            k_norm: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.k_norm.weight"),
                &[cfg.head_dim],
            )?,
            post_ln: upload_bf16(
                device,
                map,
                &format!("{p}post_attention_layernorm.weight"),
                &[h],
            )?,
            router: upload_bf16(
                device,
                map,
                &format!("{p}mlp.gate.weight"),
                &[cfg.num_experts, h],
            )?,
            gate_experts: upload_packed_experts(
                device,
                map,
                &p,
                "gate_proj",
                cfg.num_experts,
                cfg.moe_intermediate_size,
                h,
            )?,
            up_experts: upload_packed_experts(
                device,
                map,
                &p,
                "up_proj",
                cfg.num_experts,
                cfg.moe_intermediate_size,
                h,
            )?,
            down_experts: upload_packed_experts(
                device,
                map,
                &p,
                "down_proj",
                cfg.num_experts,
                h,
                cfg.moe_intermediate_size,
            )?,
            shared_gate: shared.gate,
            shared_up: shared.up,
            shared_down: shared.down,
            shared_gate_scalar: shared.gate_scalar,
        });
    }
    Ok(layers)
}

fn load_cp_layers(
    device: &CudaDevice,
    cfg: &CodePredictorConfig,
    map: &TalkerTensorMap,
) -> Result<Vec<CpLayerWeights>> {
    let h = cfg.hidden_size;
    let q_w = cfg.query_heads * cfg.head_dim;
    let kv_w = cfg.kv_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let mut layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("code_predictor.model.layers.{l}.");
        layers.push(CpLayerWeights {
            input_ln: upload_bf16(device, map, &format!("{p}input_layernorm.weight"), &[h])?,
            q_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.q_proj.weight"),
                &[q_w, h],
            )?,
            k_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.k_proj.weight"),
                &[kv_w, h],
            )?,
            v_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.v_proj.weight"),
                &[kv_w, h],
            )?,
            o_proj: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.o_proj.weight"),
                &[h, q_w],
            )?,
            q_norm: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.q_norm.weight"),
                &[cfg.head_dim],
            )?,
            k_norm: upload_bf16(
                device,
                map,
                &format!("{p}self_attn.k_norm.weight"),
                &[cfg.head_dim],
            )?,
            post_ln: upload_bf16(
                device,
                map,
                &format!("{p}post_attention_layernorm.weight"),
                &[h],
            )?,
            gate_proj: upload_bf16(
                device,
                map,
                &format!("{p}mlp.gate_proj.weight"),
                &[inter, h],
            )?,
            up_proj: upload_bf16(device, map, &format!("{p}mlp.up_proj.weight"), &[inter, h])?,
            down_proj: upload_bf16(
                device,
                map,
                &format!("{p}mlp.down_proj.weight"),
                &[h, inter],
            )?,
        });
    }
    Ok(layers)
}

pub(super) fn load_weights(
    device: &CudaDevice,
    cfg: &CudaTalkerConfig,
    map: &TalkerTensorMap,
) -> Result<CudaTalkerWeights> {
    let h = cfg.hidden_size;
    let res_groups = cfg.num_code_groups - 1;
    let hidden_projection = load_resize_mlp(
        device,
        map,
        "hidden_projection",
        cfg.thinker_hidden_size,
        cfg.intermediate_size,
        h,
    )?;
    let text_projection = load_resize_mlp(
        device,
        map,
        "text_projection",
        cfg.thinker_hidden_size,
        cfg.intermediate_size,
        h,
    )?;
    let codec_embedding = upload_bf16(
        device,
        map,
        "model.codec_embedding.weight",
        &[cfg.vocab_size, h],
    )?;
    let layers = load_talker_layers(device, cfg, map)?;
    let norm = upload_bf16(device, map, "model.norm.weight", &[h])?;
    let codec_head = upload_bf16(device, map, "codec_head.weight", &[cfg.vocab_size, h])?;
    let cp = &cfg.code_predictor;
    let mut cp_embeddings = Vec::with_capacity(res_groups);
    let mut cp_heads = Vec::with_capacity(res_groups);
    for g in 0..res_groups {
        cp_embeddings.push(upload_bf16(
            device,
            map,
            &format!("code_predictor.model.codec_embedding.{g}.weight"),
            &[cp.vocab_size, h],
        )?);
        cp_heads.push(upload_bf16(
            device,
            map,
            &format!("code_predictor.lm_head.{g}.weight"),
            &[cp.vocab_size, h],
        )?);
    }
    let cp_layers = load_cp_layers(device, cp, map)?;
    let cp_norm = upload_bf16(device, map, "code_predictor.model.norm.weight", &[h])?;
    Ok(CudaTalkerWeights {
        hidden_projection,
        text_projection,
        codec_embedding,
        layers,
        norm,
        codec_head,
        cp_embeddings,
        cp_layers,
        cp_norm,
        cp_heads,
    })
}
