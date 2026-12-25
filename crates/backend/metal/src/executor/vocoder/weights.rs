//! Streaming causal audio vocoder weight loading and load-time packing on Metal.
use crate::device::MetalDevice;
use half::bf16;
use infer_core::{Error, Result};
use infer_ir::{DType, VocoderSpec};
use infer_kernel_api::abi::StorageEncoding;
use infer_models::{SafetensorsFile, TensorDtype};
use metal::Buffer;
use std::collections::BTreeMap;
use std::fs::read;
use std::path::Path;

/// Maximum raw byte size accepted for any single vocoder tensor (2 GiB).
const MAX_TENSOR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Default `LayerNorm` epsilon for `ConvNeXt` upsample blocks.
pub const DEFAULT_CONVNEXT_EPS: f32 = 1e-6;
/// Maximum pre-transformer head width supported by the sliding-window attention kernel.
const MAX_HEAD_DIM: usize = 128;
/// Default causal 1D convolution kernel width.
const DEFAULT_CAUSAL_KERNEL: usize = 7;
/// Default residual dilation schedule in each decoder block.
const DEFAULT_RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
/// Default additive denominator epsilon for `SnakeBeta` activations.
const DEFAULT_SNAKE_EPS: f32 = 1e-9;
/// Default waveform sample rate in Hz.
const DEFAULT_SAMPLE_RATE_HZ: u32 = 24_000;
/// Channel expansion factor of `ConvNeXt` pointwise MLP layers.
const CONVNEXT_EXPAND: usize = 4;
/// Byte width of one F32 element.
const F32_BYTES: usize = 4;
/// Byte width of one BF16 element.
const BF16_BYTES: usize = 2;
/// Bit shift of input slot 1 inside packed ABI `encodings` word.
const ENCODING_SLOT1_SHIFT: u32 = 5;
/// Bit shift of input slot 2 inside packed ABI `encodings` word.
const ENCODING_SLOT2_SHIFT: u32 = 10;

/// In-memory tensor source keyed by Hugging Face safetensors tensor name.
pub type VocoderTensorMap = BTreeMap<String, (Vec<usize>, DType, Vec<u8>)>;

/// Complete geometry needed to load and execute a streaming causal audio vocoder on Metal.
#[derive(Debug, Clone, PartialEq)]
pub struct MetalVocoderConfig {
    /// Shared vocoder pyramid specification.
    pub spec: VocoderSpec,
    /// Number of causal sliding-window pre-transformer layers.
    pub layers: usize,
    /// `SwiGLU` intermediate width of the pre-transformer MLP.
    pub intermediate_size: usize,
    /// Query attention head count in the pre-transformer.
    pub query_heads: usize,
    /// Key/value attention head count in the pre-transformer.
    pub kv_heads: usize,
    /// Per-head dimension in the pre-transformer.
    pub head_dim: usize,
    /// Causal sliding-window extent in codec frames.
    pub sliding_window: usize,
    /// `RMSNorm` epsilon in the pre-transformer.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency in the pre-transformer.
    pub rope_theta: f64,
    /// `LayerNorm` epsilon in `ConvNeXt` upsampling blocks.
    pub convnext_eps: f32,
}

impl MetalVocoderConfig {
    /// Validate pre-transformer and vocoder geometry before allocating device buffers.
    ///
    /// # Errors
    /// Returns an invalid-input error if any dimension is zero, head counts do not divide,
    /// `head_dim > 128`, or `spec` fails validation.
    pub fn validate(&self) -> Result<()> {
        self.spec.validate()?;
        if self.layers == 0
            || self.intermediate_size == 0
            || self.query_heads == 0
            || self.kv_heads == 0
            || self.head_dim == 0
            || self.head_dim > MAX_HEAD_DIM
            || !self.head_dim.is_multiple_of(2)
            || self.sliding_window == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.0
            || !self.convnext_eps.is_finite()
            || self.convnext_eps <= 0.0
        {
            return Err(Error::invalid("invalid Metal vocoder configuration"));
        }
        Ok(())
    }

    /// Parse a `config.json` file from a vocoder component directory.
    ///
    /// # Errors
    /// Returns an invalid-input error if the JSON cannot be read or fails validation.
    pub fn from_config_json(bytes: &[u8]) -> Result<Self> {
        #[derive(serde::Deserialize)]
        struct RopeParams {
            rope_theta: f64,
        }
        #[derive(serde::Deserialize)]
        struct RawConfig {
            hidden_size: usize,
            intermediate_size: usize,
            num_hidden_layers: usize,
            num_attention_heads: usize,
            num_key_value_heads: usize,
            sliding_window: usize,
            rms_norm_eps: f32,
            #[serde(default)]
            rope_theta: Option<f64>,
            #[serde(default)]
            rope_parameters: Option<RopeParams>,
            codebook_size: usize,
            #[serde(default)]
            semantic_codebook_size: Option<usize>,
            num_quantizers: usize,
            decoder_dim: usize,
            upsampling_ratios: Vec<usize>,
            upsample_rates: Vec<usize>,
            #[serde(default)]
            head_dim: Option<usize>,
        }
        let raw: RawConfig =
            serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?;
        let rope_theta = raw
            .rope_theta
            .or_else(|| raw.rope_parameters.map(|p| p.rope_theta))
            .ok_or_else(|| Error::invalid("missing rope_theta in vocoder config"))?;
        let head_dim = raw
            .head_dim
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        let cfg = Self {
            spec: VocoderSpec {
                codebook_size: raw.codebook_size,
                semantic_codebook_size: raw.semantic_codebook_size.unwrap_or(raw.codebook_size),
                num_quantizers: raw.num_quantizers,
                hidden_size: raw.hidden_size,
                decoder_dim: raw.decoder_dim,
                upsampling_ratios: raw.upsampling_ratios,
                upsample_kernel_sizes: raw.upsample_rates.iter().map(|r| r * 2).collect(),
                upsample_rates: raw.upsample_rates,
                causal_conv_kernel: DEFAULT_CAUSAL_KERNEL,
                residual_dilations: DEFAULT_RESIDUAL_DILATIONS.to_vec(),
                snake_eps: DEFAULT_SNAKE_EPS,
                sample_rate_hz: DEFAULT_SAMPLE_RATE_HZ,
            },
            layers: raw.num_hidden_layers,
            intermediate_size: raw.intermediate_size,
            query_heads: raw.num_attention_heads,
            kv_heads: raw.num_key_value_heads,
            head_dim,
            sliding_window: raw.sliding_window,
            rms_norm_eps: raw.rms_norm_eps,
            rope_theta,
            convnext_eps: DEFAULT_CONVNEXT_EPS,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Device-resident weight buffer paired with its storage encoding (`F32` or `Bf16`).
pub(super) struct WeightTensor {
    pub(super) buffer: Buffer,
    pub(super) encoding: StorageEncoding,
}

impl WeightTensor {
    pub(super) fn encodings_word(&self) -> u32 {
        let mut word = 0u32;
        word |= self.encoding.code() << ENCODING_SLOT1_SHIFT;
        word
    }

    pub(super) fn encodings_with_bias(&self, bias: Option<&Self>) -> u32 {
        let mut word = self.encoding.code() << ENCODING_SLOT1_SHIFT;
        if let Some(b) = bias {
            word |= b.encoding.code() << ENCODING_SLOT2_SHIFT;
        }
        word
    }
}

pub(super) struct PreLayerWeights {
    pub(super) input_ln: WeightTensor,
    pub(super) q_proj: WeightTensor,
    pub(super) k_proj: WeightTensor,
    pub(super) v_proj: WeightTensor,
    pub(super) o_proj: WeightTensor,
    pub(super) attn_scale: WeightTensor,
    pub(super) post_ln: WeightTensor,
    pub(super) gate_proj: WeightTensor,
    pub(super) up_proj: WeightTensor,
    pub(super) down_proj: WeightTensor,
    pub(super) mlp_scale: WeightTensor,
}

pub(super) struct ConvWeight {
    pub(super) weight: WeightTensor,
    pub(super) bias: Option<WeightTensor>,
    pub(super) in_channels: usize,
    pub(super) out_channels: usize,
    pub(super) kernel: usize,
    pub(super) dilation: usize,
}

pub(super) struct TransConvWeight {
    pub(super) weight: WeightTensor,
    pub(super) bias: Option<WeightTensor>,
    pub(super) in_channels: usize,
    pub(super) out_channels: usize,
    pub(super) kernel: usize,
    pub(super) stride: usize,
}

pub(super) struct SnakeWeight {
    /// Precomputed `exp(alpha)` in F32.
    pub(super) a_pre: Buffer,
    /// Precomputed `1 / (exp(beta) + eps)` in F32.
    pub(super) inv_b_pre: Buffer,
    pub(super) channels: usize,
}

pub(super) struct UpsampleStageWeights {
    pub(super) trans: TransConvWeight,
    pub(super) dwconv: ConvWeight,
    pub(super) norm_w: WeightTensor,
    pub(super) norm_b: WeightTensor,
    pub(super) pw1_w: WeightTensor,
    pub(super) pw1_b: WeightTensor,
    pub(super) pw2_w: WeightTensor,
    pub(super) pw2_b: WeightTensor,
    pub(super) gamma: WeightTensor,
}

pub(super) struct ResidualUnitWeights {
    pub(super) act1: SnakeWeight,
    pub(super) conv1: ConvWeight,
    pub(super) act2: SnakeWeight,
    pub(super) conv2: ConvWeight,
}

pub(super) struct DecoderBlockWeights {
    pub(super) act0: SnakeWeight,
    pub(super) trans: TransConvWeight,
    pub(super) units: Vec<ResidualUnitWeights>,
}

pub(super) struct MetalVocoderWeights {
    pub(super) code_embedding: WeightTensor,
    pub(super) pre_layers: Vec<PreLayerWeights>,
    pub(super) pre_norm: WeightTensor,
    pub(super) upsample: Vec<UpsampleStageWeights>,
    pub(super) decoder_init: ConvWeight,
    pub(super) decoder_blocks: Vec<DecoderBlockWeights>,
    pub(super) final_snake: SnakeWeight,
    pub(super) final_conv: ConvWeight,
}

/// Load a `config.json` and `model.safetensors` from a vocoder component directory.
///
/// # Errors
/// Returns an error if files are missing, shapes disagree, or tensors fail to upload.
pub fn load_safetensors_dir(dir: &Path) -> Result<(MetalVocoderConfig, VocoderTensorMap)> {
    let cfg_bytes = read(dir.join("config.json"))
        .map_err(|e| Error::invalid(format!("read vocoder config.json: {e}")))?;
    let cfg = MetalVocoderConfig::from_config_json(&cfg_bytes)?;
    let st = SafetensorsFile::open(dir.join("model.safetensors"))?;
    let mut map = VocoderTensorMap::new();
    for (name, header) in &st.tensors {
        let dtype = match header.dtype {
            TensorDtype::F32 => DType::F32,
            TensorDtype::BF16 => DType::Bf16,
            other => {
                return Err(Error::unsupported(format!(
                    "unsupported vocoder tensor dtype {other:?} for {name}"
                )));
            }
        };
        let bytes = st.bytes(name, MAX_TENSOR_BYTES)?.to_vec();
        map.insert(name.clone(), (header.shape.clone(), dtype, bytes));
    }
    Ok((cfg, map))
}

fn require<'a>(
    map: &'a VocoderTensorMap,
    name: &str,
    expected: &[usize],
) -> Result<(DType, &'a [u8])> {
    let (shape, dtype, bytes) = map
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing vocoder tensor {name}")))?;
    if shape.as_slice() != expected {
        return Err(Error::invalid(format!(
            "vocoder tensor {name} shape {shape:?} != expected {expected:?}"
        )));
    }
    Ok((*dtype, bytes.as_slice()))
}

fn upload_raw(device: &MetalDevice, dtype: DType, bytes: &[u8]) -> Result<WeightTensor> {
    let encoding = StorageEncoding::from_dtype(dtype)?;
    let buf = device.allocate_bytes(bytes.len() as u64)?;
    MetalDevice::write_bytes_idle(&buf, 0, bytes)?;
    Ok(WeightTensor {
        buffer: buf,
        encoding,
    })
}

fn upload_tensor(
    device: &MetalDevice,
    map: &VocoderTensorMap,
    name: &str,
    expected: &[usize],
) -> Result<WeightTensor> {
    let (dtype, bytes) = require(map, name, expected)?;
    upload_raw(device, dtype, bytes)
}

fn decode_f32(dtype: DType, bytes: &[u8]) -> Result<Vec<f32>> {
    match dtype {
        DType::F32 => Ok(bytes
            .as_chunks::<F32_BYTES>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()),
        DType::Bf16 => Ok(bytes
            .as_chunks::<BF16_BYTES>()
            .0
            .iter()
            .map(|c| bf16::from_le_bytes(*c).to_f32())
            .collect()),
        other => Err(Error::unsupported(format!(
            "unsupported vocoder decode dtype {other:?}"
        ))),
    }
}

fn encode_as(dtype: DType, values: &[f32]) -> Result<Vec<u8>> {
    match dtype {
        DType::F32 => {
            let mut out = Vec::with_capacity(values.len() * F32_BYTES);
            for &v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok(out)
        }
        DType::Bf16 => {
            let mut out = Vec::with_capacity(values.len() * BF16_BYTES);
            for &v in values {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            Ok(out)
        }
        other => Err(Error::unsupported(format!(
            "unsupported vocoder encode dtype {other:?}"
        ))),
    }
}

fn upload_snake(
    device: &MetalDevice,
    map: &VocoderTensorMap,
    prefix: &str,
    channels: usize,
    eps: f32,
) -> Result<SnakeWeight> {
    let (ad, ab) = require(map, &format!("{prefix}.alpha"), &[channels])?;
    let (bd, bb) = require(map, &format!("{prefix}.beta"), &[channels])?;
    let alpha = decode_f32(ad, ab)?;
    let beta = decode_f32(bd, bb)?;
    let a_pre: Vec<f32> = alpha.into_iter().map(f32::exp).collect();
    let inv_b_pre: Vec<f32> = beta.into_iter().map(|b| 1.0 / (b.exp() + eps)).collect();
    Ok(SnakeWeight {
        a_pre: device.upload(&a_pre)?,
        inv_b_pre: device.upload(&inv_b_pre)?,
        channels,
    })
}

fn upload_conv_dw(
    device: &MetalDevice,
    map: &VocoderTensorMap,
    prefix: &str,
    channels: usize,
    kernel: usize,
) -> Result<ConvWeight> {
    let weight = upload_tensor(
        device,
        map,
        &format!("{prefix}.conv.weight"),
        &[channels, 1, kernel],
    )?;
    let bias = Some(upload_tensor(
        device,
        map,
        &format!("{prefix}.conv.bias"),
        &[channels],
    )?);
    Ok(ConvWeight {
        weight,
        bias,
        in_channels: channels,
        out_channels: channels,
        kernel,
        dilation: 1,
    })
}

/// Repack dense `CausalConv1d` `[out_ch, in_ch, K]` -> `[out_ch, K * in_ch]` (`col = k * in_ch + ic`).
fn upload_conv_dense(
    device: &MetalDevice,
    map: &VocoderTensorMap,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    dilation: usize,
) -> Result<ConvWeight> {
    let (dtype, bytes) = require(
        map,
        &format!("{prefix}.conv.weight"),
        &[out_ch, in_ch, kernel],
    )?;
    let elem = if dtype == DType::Bf16 {
        BF16_BYTES
    } else {
        F32_BYTES
    };
    let mut packed = vec![0u8; out_ch * kernel * in_ch * elem];
    for oc in 0..out_ch {
        for ic in 0..in_ch {
            for k in 0..kernel {
                let src = ((oc * in_ch + ic) * kernel + k) * elem;
                let dst = (oc * (kernel * in_ch) + k * in_ch + ic) * elem;
                packed[dst..dst + elem].copy_from_slice(&bytes[src..src + elem]);
            }
        }
    }
    let weight = upload_raw(device, dtype, &packed)?;
    let bias = Some(upload_tensor(
        device,
        map,
        &format!("{prefix}.conv.bias"),
        &[out_ch],
    )?);
    Ok(ConvWeight {
        weight,
        bias,
        in_channels: in_ch,
        out_channels: out_ch,
        kernel,
        dilation,
    })
}

/// Repack `CausalTransConv1d` `[in_ch, out_ch, K]` -> `[S * out_ch, (1 or 2) * in_ch]`.
fn upload_trans_conv(
    device: &MetalDevice,
    map: &VocoderTensorMap,
    prefix: &str,
    in_ch: usize,
    out_ch: usize,
    kernel: usize,
    stride: usize,
) -> Result<TransConvWeight> {
    let (dtype, bytes) = require(
        map,
        &format!("{prefix}.conv.weight"),
        &[in_ch, out_ch, kernel],
    )?;
    let elem = if dtype == DType::Bf16 {
        BF16_BYTES
    } else {
        F32_BYTES
    };
    let cols = if kernel == stride { in_ch } else { 2 * in_ch };
    let mut packed = vec![0u8; stride * out_ch * cols * elem];
    for r in 0..stride {
        for oc in 0..out_ch {
            let row = r * out_ch + oc;
            for ic in 0..in_ch {
                let src0 = ((ic * out_ch + oc) * kernel + r) * elem;
                let dst0 = (row * cols + ic) * elem;
                packed[dst0..dst0 + elem].copy_from_slice(&bytes[src0..src0 + elem]);
                if kernel == 2 * stride {
                    let src1 = ((ic * out_ch + oc) * kernel + stride + r) * elem;
                    let dst1 = (row * cols + in_ch + ic) * elem;
                    packed[dst1..dst1 + elem].copy_from_slice(&bytes[src1..src1 + elem]);
                }
            }
        }
    }
    let weight = upload_raw(device, dtype, &packed)?;
    let bias = Some(upload_tensor(
        device,
        map,
        &format!("{prefix}.conv.bias"),
        &[out_ch],
    )?);
    Ok(TransConvWeight {
        weight,
        bias,
        in_channels: in_ch,
        out_channels: out_ch,
        kernel,
        stride,
    })
}

pub(super) fn load_weights(
    device: &MetalDevice,
    cfg: &MetalVocoderConfig,
    map: &VocoderTensorMap,
) -> Result<MetalVocoderWeights> {
    let h = cfg.spec.hidden_size;
    let code_embedding = upload_tensor(
        device,
        map,
        "code_embedding.weight",
        &[cfg.spec.num_quantizers * cfg.spec.codebook_size, h],
    )?;
    let pre_layers = load_pre_layers(device, cfg, map)?;
    let pre_norm = upload_tensor(device, map, "pre_transformer.norm.weight", &[h])?;
    let upsample = load_upsample(device, cfg, map)?;
    let (decoder_init, decoder_blocks, final_snake, final_conv) = load_decoder(device, cfg, map)?;
    Ok(MetalVocoderWeights {
        code_embedding,
        pre_layers,
        pre_norm,
        upsample,
        decoder_init,
        decoder_blocks,
        final_snake,
        final_conv,
    })
}

fn load_pre_layers(
    device: &MetalDevice,
    cfg: &MetalVocoderConfig,
    map: &VocoderTensorMap,
) -> Result<Vec<PreLayerWeights>> {
    let h = cfg.spec.hidden_size;
    let q_width = cfg.query_heads * cfg.head_dim;
    let kv_width = cfg.kv_heads * cfg.head_dim;
    let mut pre_layers = Vec::with_capacity(cfg.layers);
    for l in 0..cfg.layers {
        let p = format!("pre_transformer.layers.{l}.");
        pre_layers.push(PreLayerWeights {
            input_ln: upload_tensor(device, map, &format!("{p}input_layernorm.weight"), &[h])?,
            q_proj: upload_tensor(
                device,
                map,
                &format!("{p}self_attn.q_proj.weight"),
                &[q_width, h],
            )?,
            k_proj: upload_tensor(
                device,
                map,
                &format!("{p}self_attn.k_proj.weight"),
                &[kv_width, h],
            )?,
            v_proj: upload_tensor(
                device,
                map,
                &format!("{p}self_attn.v_proj.weight"),
                &[kv_width, h],
            )?,
            o_proj: upload_tensor(
                device,
                map,
                &format!("{p}self_attn.o_proj.weight"),
                &[h, q_width],
            )?,
            attn_scale: upload_tensor(
                device,
                map,
                &format!("{p}self_attn_layer_scale.scale"),
                &[h],
            )?,
            post_ln: upload_tensor(
                device,
                map,
                &format!("{p}post_attention_layernorm.weight"),
                &[h],
            )?,
            gate_proj: upload_tensor(
                device,
                map,
                &format!("{p}mlp.gate_proj.weight"),
                &[cfg.intermediate_size, h],
            )?,
            up_proj: upload_tensor(
                device,
                map,
                &format!("{p}mlp.up_proj.weight"),
                &[cfg.intermediate_size, h],
            )?,
            down_proj: upload_tensor(
                device,
                map,
                &format!("{p}mlp.down_proj.weight"),
                &[h, cfg.intermediate_size],
            )?,
            mlp_scale: upload_tensor(device, map, &format!("{p}mlp_layer_scale.scale"), &[h])?,
        });
    }
    Ok(pre_layers)
}

fn load_upsample(
    device: &MetalDevice,
    cfg: &MetalVocoderConfig,
    map: &VocoderTensorMap,
) -> Result<Vec<UpsampleStageWeights>> {
    let h = cfg.spec.hidden_size;
    let mut upsample = Vec::with_capacity(cfg.spec.upsampling_ratios.len());
    for (i, &ratio) in cfg.spec.upsampling_ratios.iter().enumerate() {
        let p = format!("upsample.{i}");
        upsample.push(UpsampleStageWeights {
            trans: upload_trans_conv(device, map, &format!("{p}.0"), h, h, ratio, ratio)?,
            dwconv: upload_conv_dw(
                device,
                map,
                &format!("{p}.1.dwconv"),
                h,
                cfg.spec.causal_conv_kernel,
            )?,
            norm_w: upload_tensor(device, map, &format!("{p}.1.norm.weight"), &[h])?,
            norm_b: upload_tensor(device, map, &format!("{p}.1.norm.bias"), &[h])?,
            pw1_w: upload_tensor(
                device,
                map,
                &format!("{p}.1.pwconv1.weight"),
                &[CONVNEXT_EXPAND * h, h],
            )?,
            pw1_b: upload_tensor(
                device,
                map,
                &format!("{p}.1.pwconv1.bias"),
                &[CONVNEXT_EXPAND * h],
            )?,
            pw2_w: upload_tensor(
                device,
                map,
                &format!("{p}.1.pwconv2.weight"),
                &[h, CONVNEXT_EXPAND * h],
            )?,
            pw2_b: upload_tensor(device, map, &format!("{p}.1.pwconv2.bias"), &[h])?,
            gamma: upload_tensor(device, map, &format!("{p}.1.gamma"), &[h])?,
        });
    }
    Ok(upsample)
}

fn load_decoder(
    device: &MetalDevice,
    cfg: &MetalVocoderConfig,
    map: &VocoderTensorMap,
) -> Result<(
    ConvWeight,
    Vec<DecoderBlockWeights>,
    SnakeWeight,
    ConvWeight,
)> {
    let h = cfg.spec.hidden_size;
    let decoder_init = upload_conv_dense(
        device,
        map,
        "decoder.0",
        h,
        cfg.spec.decoder_dim,
        cfg.spec.causal_conv_kernel,
        1,
    )?;
    let layer_ch = cfg.spec.layer_channels()?;
    let mut decoder_blocks = Vec::with_capacity(layer_ch.len());
    for (i, &(in_ch, out_ch)) in layer_ch.iter().enumerate() {
        let rate = cfg.spec.upsample_rates[i];
        let kernel = cfg.spec.upsample_kernel_sizes[i];
        let p = format!("decoder.{}.block", i + 1);
        let act0 = upload_snake(device, map, &format!("{p}.0"), in_ch, cfg.spec.snake_eps)?;
        let trans = upload_trans_conv(device, map, &format!("{p}.1"), in_ch, out_ch, kernel, rate)?;
        let mut units = Vec::with_capacity(cfg.spec.residual_dilations.len());
        for (u, &dil) in cfg.spec.residual_dilations.iter().enumerate() {
            let up = format!("{p}.{}", u + 2);
            units.push(ResidualUnitWeights {
                act1: upload_snake(
                    device,
                    map,
                    &format!("{up}.act1"),
                    out_ch,
                    cfg.spec.snake_eps,
                )?,
                conv1: upload_conv_dense(
                    device,
                    map,
                    &format!("{up}.conv1"),
                    out_ch,
                    out_ch,
                    cfg.spec.causal_conv_kernel,
                    dil,
                )?,
                act2: upload_snake(
                    device,
                    map,
                    &format!("{up}.act2"),
                    out_ch,
                    cfg.spec.snake_eps,
                )?,
                conv2: upload_conv_dense(
                    device,
                    map,
                    &format!("{up}.conv2"),
                    out_ch,
                    out_ch,
                    1,
                    1,
                )?,
            });
        }
        decoder_blocks.push(DecoderBlockWeights { act0, trans, units });
    }
    let last_ch = layer_ch
        .last()
        .map_or(cfg.spec.decoder_dim, |&(_, out_ch)| out_ch);
    let final_idx = layer_ch.len() + 1;
    let final_snake = upload_snake(
        device,
        map,
        &format!("decoder.{final_idx}"),
        last_ch,
        cfg.spec.snake_eps,
    )?;
    let final_conv = upload_conv_dense(
        device,
        map,
        &format!("decoder.{}", final_idx + 1),
        last_ch,
        1,
        cfg.spec.causal_conv_kernel,
        1,
    )?;
    Ok((decoder_init, decoder_blocks, final_snake, final_conv))
}

/// Convert raw F32 bytes to packed BF16 bytes (unused on Metal, kept for future quant options).
#[expect(dead_code, reason = "helper for float encoding symmetry in tests")]
pub(super) fn convert_f32_to_dtype(values: &[f32], dtype: DType) -> Result<Vec<u8>> {
    encode_as(dtype, values)
}
