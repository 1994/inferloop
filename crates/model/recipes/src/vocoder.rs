//! Structural recipes for streaming neural vocoders (`Qwen3-Omni` `code2wav`).
use infer_core::{Error, Result};
use infer_ir::{
    CausalConv1dLayer, CausalTransConv1dLayer, CodebookEmbed, ConvNeXtBlockSpec, DecoderBlockSpec,
    DecoderResidualSpec, SnakeBetaParams, StreamingVocoder, UpsampleStageSpec,
    VocoderAttentionLayer, VocoderPreTransformer,
};

const CAUSAL_CONV_KERNEL: usize = 7;
const CONVNEXT_EXPANSION: usize = 4;
const CONVNEXT_NORM_EPS: f32 = 1e-6;
const DECODER_RESIDUAL_DILATIONS: [usize; 3] = [1, 3, 9];
const PCM_CLAMP_ABS: f32 = 1.0;

/// Geometry and checkpoint prefix needed to build a `Qwen3-Omni` `code2wav` [`StreamingVocoder`].
#[derive(Debug, Clone, PartialEq)]
pub struct Code2WavSpec {
    pub weight_prefix: String,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub sliding_window: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub codebook_size: usize,
    pub num_quantizers: usize,
    pub decoder_dim: usize,
    pub upsampling_ratios: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    pub sample_rate: u32,
}

fn conv1d(
    in_channels: usize,
    out_channels: usize,
    kernel: usize,
    dilation: usize,
    groups: usize,
    prefix: &str,
) -> CausalConv1dLayer {
    CausalConv1dLayer {
        in_channels,
        out_channels,
        kernel,
        dilation,
        groups,
        weight: format!("{prefix}.conv.weight"),
        bias: format!("{prefix}.conv.bias"),
    }
}

fn snake(channels: usize, prefix: &str) -> SnakeBetaParams {
    SnakeBetaParams {
        channels,
        alpha: format!("{prefix}.alpha"),
        beta: format!("{prefix}.beta"),
    }
}

fn build_pre_transformer(spec: &Code2WavSpec) -> Result<VocoderPreTransformer> {
    if spec.num_attention_heads == 0 || !spec.hidden_size.is_multiple_of(spec.num_attention_heads) {
        return Err(Error::invalid(
            "code2wav hidden_size not divisible by num_attention_heads",
        ));
    }
    let head_dim = spec.hidden_size / spec.num_attention_heads;
    let p = &spec.weight_prefix;
    let layers = (0..spec.num_hidden_layers)
        .map(|i| {
            let base = format!("{p}pre_transformer.layers.{i}");
            VocoderAttentionLayer {
                input_norm: format!("{base}.input_layernorm.weight"),
                q_proj: format!("{base}.self_attn.q_proj.weight"),
                k_proj: format!("{base}.self_attn.k_proj.weight"),
                v_proj: format!("{base}.self_attn.v_proj.weight"),
                o_proj: format!("{base}.self_attn.o_proj.weight"),
                attn_scale: format!("{base}.self_attn_layer_scale.scale"),
                post_norm: format!("{base}.post_attention_layernorm.weight"),
                gate_proj: format!("{base}.mlp.gate_proj.weight"),
                up_proj: format!("{base}.mlp.up_proj.weight"),
                down_proj: format!("{base}.mlp.down_proj.weight"),
                mlp_scale: format!("{base}.mlp_layer_scale.scale"),
            }
        })
        .collect();
    Ok(VocoderPreTransformer {
        layers,
        final_norm: format!("{p}pre_transformer.norm.weight"),
        hidden_size: spec.hidden_size,
        intermediate_size: spec.intermediate_size,
        num_heads: spec.num_attention_heads,
        kv_heads: spec.num_key_value_heads,
        head_dim,
        sliding_window: spec.sliding_window,
        rms_norm_eps: spec.rms_norm_eps,
        rope_theta: spec.rope_theta,
    })
}

fn build_upsample(spec: &Code2WavSpec) -> Result<Vec<UpsampleStageSpec>> {
    let p = &spec.weight_prefix;
    let c = spec.hidden_size;
    let intermediate = c
        .checked_mul(CONVNEXT_EXPANSION)
        .ok_or_else(|| Error::invalid("code2wav ConvNeXt intermediate overflow"))?;
    Ok(spec
        .upsampling_ratios
        .iter()
        .enumerate()
        .map(|(i, &ratio)| {
            let base = format!("{p}upsample.{i}");
            UpsampleStageSpec {
                transconv: CausalTransConv1dLayer {
                    in_channels: c,
                    out_channels: c,
                    kernel: ratio,
                    stride: ratio,
                    weight: format!("{base}.0.conv.weight"),
                    bias: format!("{base}.0.conv.bias"),
                },
                convnext: ConvNeXtBlockSpec {
                    channels: c,
                    intermediate,
                    norm_eps: CONVNEXT_NORM_EPS,
                    dwconv: conv1d(c, c, CAUSAL_CONV_KERNEL, 1, c, &format!("{base}.1.dwconv")),
                    norm_weight: format!("{base}.1.norm.weight"),
                    norm_bias: format!("{base}.1.norm.bias"),
                    pwconv1_weight: format!("{base}.1.pwconv1.weight"),
                    pwconv1_bias: format!("{base}.1.pwconv1.bias"),
                    pwconv2_weight: format!("{base}.1.pwconv2.weight"),
                    pwconv2_bias: format!("{base}.1.pwconv2.bias"),
                    gamma: format!("{base}.1.gamma"),
                },
            }
        })
        .collect())
}

fn build_decoder_blocks(spec: &Code2WavSpec) -> Result<(Vec<DecoderBlockSpec>, usize)> {
    let p = &spec.weight_prefix;
    let mut in_ch = spec.decoder_dim;
    let mut blocks = Vec::with_capacity(spec.upsample_rates.len());
    for (idx, &rate) in spec.upsample_rates.iter().enumerate() {
        if !in_ch.is_multiple_of(2) {
            return Err(Error::invalid("code2wav decoder_dim not divisible by 2"));
        }
        let out_ch = in_ch / 2;
        let block_prefix = format!("{p}decoder.{}.block", idx + 1);
        let kernel = rate
            .checked_mul(2)
            .ok_or_else(|| Error::invalid("code2wav decoder transconv kernel overflow"))?;
        let residuals = DECODER_RESIDUAL_DILATIONS
            .iter()
            .enumerate()
            .map(|(r_idx, &dilation)| {
                let res_prefix = format!("{block_prefix}.{}", r_idx + 2);
                DecoderResidualSpec {
                    act1: snake(out_ch, &format!("{res_prefix}.act1")),
                    conv1: conv1d(
                        out_ch,
                        out_ch,
                        CAUSAL_CONV_KERNEL,
                        dilation,
                        1,
                        &format!("{res_prefix}.conv1"),
                    ),
                    act2: snake(out_ch, &format!("{res_prefix}.act2")),
                    conv2: conv1d(out_ch, out_ch, 1, 1, 1, &format!("{res_prefix}.conv2")),
                }
            })
            .collect();
        blocks.push(DecoderBlockSpec {
            act: snake(in_ch, &format!("{block_prefix}.0")),
            transconv: CausalTransConv1dLayer {
                in_channels: in_ch,
                out_channels: out_ch,
                kernel,
                stride: rate,
                weight: format!("{block_prefix}.1.conv.weight"),
                bias: format!("{block_prefix}.1.conv.bias"),
            },
            residuals,
        });
        in_ch = out_ch;
    }
    Ok((blocks, in_ch))
}

/// Construct and validate a [`StreamingVocoder`] matching Qwen3-Omni `code2wav`.
///
/// # Errors
/// Returns an invalid-input or unsupported error when dimensions overflow or fail validation.
pub fn build_code2wav(spec: &Code2WavSpec) -> Result<StreamingVocoder> {
    let p = &spec.weight_prefix;
    let (decoder_blocks, final_ch) = build_decoder_blocks(spec)?;
    let out_idx = spec.upsample_rates.len() + 1;
    let vocoder = StreamingVocoder {
        embedding: CodebookEmbed {
            weight: format!("{p}code_embedding.weight"),
            num_quantizers: spec.num_quantizers,
            codebook_size: spec.codebook_size,
            hidden_size: spec.hidden_size,
        },
        pre_transformer: build_pre_transformer(spec)?,
        upsample: build_upsample(spec)?,
        input_conv: conv1d(
            spec.hidden_size,
            spec.decoder_dim,
            CAUSAL_CONV_KERNEL,
            1,
            1,
            &format!("{p}decoder.0"),
        ),
        decoder_blocks,
        output_act: snake(final_ch, &format!("{p}decoder.{out_idx}")),
        output_conv: conv1d(
            final_ch,
            1,
            CAUSAL_CONV_KERNEL,
            1,
            1,
            &format!("{p}decoder.{}", out_idx + 1),
        ),
        sample_rate: spec.sample_rate,
        clamp_abs: PCM_CLAMP_ABS,
    };
    vocoder.validate()?;
    Ok(vocoder)
}

#[cfg(test)]
mod tests;
