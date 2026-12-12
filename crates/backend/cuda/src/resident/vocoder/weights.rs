//! Resident BF16 weights and load-time matrix packing for [`StreamingVocoder`].
use crate::device::{CudaDevice, device_error};
use infer_core::{Error, Result};
use infer_cuda_kernels::runtime::{Allocation, bf16};
use infer_ir::{
    CausalConv1dLayer, CausalTransConv1dLayer, ConvNeXtBlockSpec, DecoderBlockSpec,
    SnakeBetaParams, StreamingVocoder,
};

const PAIR_FACTORS: usize = 2;

pub(super) struct AttnWeights {
    pub(super) input_norm: Allocation<bf16>,
    pub(super) qkv_proj: Allocation<bf16>,
    pub(super) o_proj: Allocation<bf16>,
    pub(super) attn_scale: Allocation<bf16>,
    pub(super) post_norm: Allocation<bf16>,
    pub(super) gate_up_proj: Allocation<bf16>,
    pub(super) down_proj: Allocation<bf16>,
    pub(super) mlp_scale: Allocation<bf16>,
}

pub(super) struct Conv1dWeights {
    pub(super) weight: Allocation<bf16>,
    pub(super) bias: Allocation<bf16>,
}

pub(super) struct SnakeWeights {
    pub(super) alpha: Allocation<bf16>,
    pub(super) beta: Allocation<bf16>,
}

pub(super) struct ConvNeXtWeights {
    pub(super) dwconv: Conv1dWeights,
    pub(super) norm_weight: Allocation<bf16>,
    pub(super) norm_bias: Allocation<bf16>,
    pub(super) pwconv1_weight: Allocation<bf16>,
    pub(super) pwconv1_bias: Allocation<bf16>,
    pub(super) pwconv2_weight: Allocation<bf16>,
    pub(super) pwconv2_bias: Allocation<bf16>,
    pub(super) gamma: Allocation<bf16>,
}

pub(super) struct UpsampleWeights {
    pub(super) transconv: Conv1dWeights,
    pub(super) convnext: ConvNeXtWeights,
}

pub(super) struct DecoderResWeights {
    pub(super) act1: SnakeWeights,
    pub(super) conv1: Conv1dWeights,
    pub(super) act2: SnakeWeights,
    pub(super) conv2: Conv1dWeights,
}

pub(super) struct DecoderBlockWeights {
    pub(super) act: SnakeWeights,
    pub(super) transconv: Conv1dWeights,
    pub(super) residuals: Vec<DecoderResWeights>,
}

pub(super) struct VocoderWeights {
    pub(super) embedding: Allocation<bf16>,
    pub(super) pre_layers: Vec<AttnWeights>,
    pub(super) final_norm: Allocation<bf16>,
    pub(super) upsample: Vec<UpsampleWeights>,
    pub(super) input_conv: Conv1dWeights,
    pub(super) decoder_blocks: Vec<DecoderBlockWeights>,
    pub(super) output_act: SnakeWeights,
    pub(super) output_conv: Conv1dWeights,
}

fn read_checked(
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    slot: &str,
    shape: &[usize],
) -> Result<Vec<f32>> {
    let expected = shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or_else(|| Error::invalid("vocoder weight shape overflow"))?;
    let values = read(slot, shape)?;
    if values.len() != expected {
        return Err(Error::invalid(format!(
            "vocoder weight {slot} length {} != expected {expected}",
            values.len()
        )));
    }
    Ok(values)
}

fn upload_bf16(device: &CudaDevice, values: Vec<f32>) -> Result<Allocation<bf16>> {
    let bf16_vals: Vec<bf16> = values.into_iter().map(bf16::from_f32).collect();
    device.runtime().upload(bf16_vals).map_err(device_error)
}

fn load_tensor(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    slot: &str,
    shape: &[usize],
) -> Result<Allocation<bf16>> {
    let values = read_checked(read, slot, shape)?;
    upload_bf16(device, values)
}

fn load_snake(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    spec: &SnakeBetaParams,
) -> Result<SnakeWeights> {
    Ok(SnakeWeights {
        alpha: load_tensor(device, read, &spec.alpha, &[spec.channels])?,
        beta: load_tensor(device, read, &spec.beta, &[spec.channels])?,
    })
}

fn load_causal_conv(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    spec: &CausalConv1dLayer,
) -> Result<Conv1dWeights> {
    let in_per_group = spec.in_channels / spec.groups;
    let raw = read_checked(
        read,
        &spec.weight,
        &[spec.out_channels, in_per_group, spec.kernel],
    )?;
    let weight = if spec.groups == 1 && spec.kernel > 1 {
        let mut packed = vec![0.0_f32; raw.len()];
        for oc in 0..spec.out_channels {
            for j in 0..spec.kernel {
                for ic in 0..spec.in_channels {
                    let src = (oc * spec.in_channels + ic) * spec.kernel + j;
                    let dst = oc * (spec.kernel * spec.in_channels) + j * spec.in_channels + ic;
                    packed[dst] = raw[src];
                }
            }
        }
        upload_bf16(device, packed)?
    } else {
        upload_bf16(device, raw)?
    };
    let bias = load_tensor(device, read, &spec.bias, &[spec.out_channels])?;
    Ok(Conv1dWeights { weight, bias })
}

fn load_transconv(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    spec: &CausalTransConv1dLayer,
) -> Result<Conv1dWeights> {
    let raw = read_checked(
        read,
        &spec.weight,
        &[spec.in_channels, spec.out_channels, spec.kernel],
    )?;
    let packed = if spec.kernel == spec.stride {
        let mut out = vec![0.0_f32; spec.stride * spec.out_channels * spec.in_channels];
        for m in 0..spec.stride {
            for oc in 0..spec.out_channels {
                for ic in 0..spec.in_channels {
                    let src = (ic * spec.out_channels + oc) * spec.kernel + m;
                    let dst = (m * spec.out_channels + oc) * spec.in_channels + ic;
                    out[dst] = raw[src];
                }
            }
        }
        out
    } else {
        let cols = PAIR_FACTORS * spec.in_channels;
        let mut out = vec![0.0_f32; spec.stride * spec.out_channels * cols];
        for m in 0..spec.stride {
            for oc in 0..spec.out_channels {
                let row = m * spec.out_channels + oc;
                for ic in 0..spec.in_channels {
                    let base = (ic * spec.out_channels + oc) * spec.kernel;
                    out[row * cols + ic] = raw[base + spec.stride + m];
                    out[row * cols + spec.in_channels + ic] = raw[base + m];
                }
            }
        }
        out
    };
    Ok(Conv1dWeights {
        weight: upload_bf16(device, packed)?,
        bias: load_tensor(device, read, &spec.bias, &[spec.out_channels])?,
    })
}

fn load_convnext(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    spec: &ConvNeXtBlockSpec,
) -> Result<ConvNeXtWeights> {
    Ok(ConvNeXtWeights {
        dwconv: load_causal_conv(device, read, &spec.dwconv)?,
        norm_weight: load_tensor(device, read, &spec.norm_weight, &[spec.channels])?,
        norm_bias: load_tensor(device, read, &spec.norm_bias, &[spec.channels])?,
        pwconv1_weight: load_tensor(
            device,
            read,
            &spec.pwconv1_weight,
            &[spec.intermediate, spec.channels],
        )?,
        pwconv1_bias: load_tensor(device, read, &spec.pwconv1_bias, &[spec.intermediate])?,
        pwconv2_weight: load_tensor(
            device,
            read,
            &spec.pwconv2_weight,
            &[spec.channels, spec.intermediate],
        )?,
        pwconv2_bias: load_tensor(device, read, &spec.pwconv2_bias, &[spec.channels])?,
        gamma: load_tensor(device, read, &spec.gamma, &[spec.channels])?,
    })
}

fn load_decoder_block(
    device: &CudaDevice,
    read: &mut impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    spec: &DecoderBlockSpec,
) -> Result<DecoderBlockWeights> {
    let residuals = spec
        .residuals
        .iter()
        .map(|res| {
            Ok(DecoderResWeights {
                act1: load_snake(device, read, &res.act1)?,
                conv1: load_causal_conv(device, read, &res.conv1)?,
                act2: load_snake(device, read, &res.act2)?,
                conv2: load_causal_conv(device, read, &res.conv2)?,
            })
        })
        .collect::<Result<_>>()?;
    Ok(DecoderBlockWeights {
        act: load_snake(device, read, &spec.act)?,
        transconv: load_transconv(device, read, &spec.transconv)?,
        residuals,
    })
}

impl VocoderWeights {
    pub(super) fn load(
        device: &CudaDevice,
        vocoder: &StreamingVocoder,
        mut read: impl FnMut(&str, &[usize]) -> Result<Vec<f32>>,
    ) -> Result<Self> {
        let emb = &vocoder.embedding;
        let embed_rows = emb.num_quantizers * emb.codebook_size;
        let embedding = load_tensor(
            device,
            &mut read,
            &emb.weight,
            &[embed_rows, emb.hidden_size],
        )?;

        let pt = &vocoder.pre_transformer;
        let h = pt.hidden_size;
        let q_dim = pt.num_heads * pt.head_dim;
        let kv_dim = pt.kv_heads * pt.head_dim;
        let mut pre_layers = Vec::with_capacity(pt.layers.len());
        for layer in &pt.layers {
            let mut qkv = read_checked(&mut read, &layer.q_proj, &[q_dim, h])?;
            qkv.extend(read_checked(&mut read, &layer.k_proj, &[kv_dim, h])?);
            qkv.extend(read_checked(&mut read, &layer.v_proj, &[kv_dim, h])?);
            let mut gate_up =
                read_checked(&mut read, &layer.gate_proj, &[pt.intermediate_size, h])?;
            gate_up.extend(read_checked(
                &mut read,
                &layer.up_proj,
                &[pt.intermediate_size, h],
            )?);
            pre_layers.push(AttnWeights {
                input_norm: load_tensor(device, &mut read, &layer.input_norm, &[h])?,
                qkv_proj: upload_bf16(device, qkv)?,
                o_proj: load_tensor(device, &mut read, &layer.o_proj, &[h, q_dim])?,
                attn_scale: load_tensor(device, &mut read, &layer.attn_scale, &[h])?,
                post_norm: load_tensor(device, &mut read, &layer.post_norm, &[h])?,
                gate_up_proj: upload_bf16(device, gate_up)?,
                down_proj: load_tensor(
                    device,
                    &mut read,
                    &layer.down_proj,
                    &[h, pt.intermediate_size],
                )?,
                mlp_scale: load_tensor(device, &mut read, &layer.mlp_scale, &[h])?,
            });
        }
        let final_norm = load_tensor(device, &mut read, &pt.final_norm, &[h])?;
        let upsample = vocoder
            .upsample
            .iter()
            .map(|stage| {
                Ok(UpsampleWeights {
                    transconv: load_transconv(device, &mut read, &stage.transconv)?,
                    convnext: load_convnext(device, &mut read, &stage.convnext)?,
                })
            })
            .collect::<Result<_>>()?;
        let input_conv = load_causal_conv(device, &mut read, &vocoder.input_conv)?;
        let decoder_blocks = vocoder
            .decoder_blocks
            .iter()
            .map(|block| load_decoder_block(device, &mut read, block))
            .collect::<Result<_>>()?;
        let output_act = load_snake(device, &mut read, &vocoder.output_act)?;
        let output_conv = load_causal_conv(device, &mut read, &vocoder.output_conv)?;
        Ok(Self {
            embedding,
            pre_layers,
            final_norm,
            upsample,
            input_conv,
            decoder_blocks,
            output_act,
            output_conv,
        })
    }
}
