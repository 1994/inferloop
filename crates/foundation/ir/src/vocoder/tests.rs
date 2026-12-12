use super::{
    CausalConv1dLayer, CausalTransConv1dLayer, CodebookEmbed, ConvNeXtBlockSpec, DecoderBlockSpec,
    DecoderResidualSpec, SnakeBetaParams, StreamingVocoder, UpsampleStageSpec,
    VocoderAttentionLayer, VocoderPreTransformer,
};
use infer_core::Result;

fn dummy_attn_layer(i: usize) -> VocoderAttentionLayer {
    VocoderAttentionLayer {
        input_norm: format!("l{i}.in"),
        q_proj: format!("l{i}.q"),
        k_proj: format!("l{i}.k"),
        v_proj: format!("l{i}.v"),
        o_proj: format!("l{i}.o"),
        attn_scale: format!("l{i}.as"),
        post_norm: format!("l{i}.post"),
        gate_proj: format!("l{i}.g"),
        up_proj: format!("l{i}.u"),
        down_proj: format!("l{i}.d"),
        mlp_scale: format!("l{i}.ms"),
    }
}

fn conv1d(in_c: usize, out_c: usize, k: usize, d: usize, g: usize, tag: &str) -> CausalConv1dLayer {
    CausalConv1dLayer {
        in_channels: in_c,
        out_channels: out_c,
        kernel: k,
        dilation: d,
        groups: g,
        weight: format!("{tag}.w"),
        bias: format!("{tag}.b"),
    }
}

fn snake(c: usize, tag: &str) -> SnakeBetaParams {
    SnakeBetaParams {
        channels: c,
        alpha: format!("{tag}.a"),
        beta: format!("{tag}.b"),
    }
}

fn qwen_like_vocoder() -> StreamingVocoder {
    let upsample = [0usize, 1]
        .into_iter()
        .map(|i| UpsampleStageSpec {
            transconv: CausalTransConv1dLayer {
                in_channels: 1024,
                out_channels: 1024,
                kernel: 2,
                stride: 2,
                weight: format!("up{i}.tc.w"),
                bias: format!("up{i}.tc.b"),
            },
            convnext: ConvNeXtBlockSpec {
                channels: 1024,
                intermediate: 4096,
                norm_eps: 1e-6,
                dwconv: conv1d(1024, 1024, 7, 1, 1024, &format!("up{i}.dw")),
                norm_weight: format!("up{i}.nw"),
                norm_bias: format!("up{i}.nb"),
                pwconv1_weight: format!("up{i}.pw1w"),
                pwconv1_bias: format!("up{i}.pw1b"),
                pwconv2_weight: format!("up{i}.pw2w"),
                pwconv2_bias: format!("up{i}.pw2b"),
                gamma: format!("up{i}.g"),
            },
        })
        .collect();
    let mut in_ch = 1536usize;
    let decoder_blocks = [8usize, 5, 4, 3]
        .into_iter()
        .enumerate()
        .map(|(idx, rate)| {
            let out_ch = in_ch / 2;
            let residuals = [1usize, 3, 9]
                .into_iter()
                .map(|d| DecoderResidualSpec {
                    act1: snake(out_ch, &format!("dec{idx}.d{d}.a1")),
                    conv1: conv1d(out_ch, out_ch, 7, d, 1, &format!("dec{idx}.d{d}.c1")),
                    act2: snake(out_ch, &format!("dec{idx}.d{d}.a2")),
                    conv2: conv1d(out_ch, out_ch, 1, 1, 1, &format!("dec{idx}.d{d}.c2")),
                })
                .collect();
            let block = DecoderBlockSpec {
                act: snake(in_ch, &format!("dec{idx}.act")),
                transconv: CausalTransConv1dLayer {
                    in_channels: in_ch,
                    out_channels: out_ch,
                    kernel: 2 * rate,
                    stride: rate,
                    weight: format!("dec{idx}.tc.w"),
                    bias: format!("dec{idx}.tc.b"),
                },
                residuals,
            };
            in_ch = out_ch;
            block
        })
        .collect();
    StreamingVocoder {
        embedding: CodebookEmbed {
            weight: "code_embedding.weight".into(),
            num_quantizers: 16,
            codebook_size: 2048,
            hidden_size: 1024,
        },
        pre_transformer: VocoderPreTransformer {
            layers: (0..8).map(dummy_attn_layer).collect(),
            final_norm: "pt.norm".into(),
            hidden_size: 1024,
            intermediate_size: 3072,
            num_heads: 16,
            kv_heads: 16,
            head_dim: 64,
            sliding_window: 72,
            rms_norm_eps: 1e-5,
            rope_theta: 10_000.0,
        },
        upsample,
        input_conv: conv1d(1024, 1536, 7, 1, 1, "dec.in"),
        decoder_blocks,
        output_act: snake(96, "dec.out_act"),
        output_conv: conv1d(96, 1, 7, 1, 1, "dec.out"),
        sample_rate: 24_000,
        clamp_abs: 1.0,
    }
}

#[test]
fn vocoder_geometry_and_streaming_lengths_match_qwen3_omni() -> Result<()> {
    let vocoder = qwen_like_vocoder();
    vocoder.validate()?;
    assert_eq!(vocoder.samples_per_frame()?, 1920);
    assert_eq!(vocoder.output_samples(1, false)?, 1365);
    assert_eq!(vocoder.output_samples(2, false)?, 3285);
    assert_eq!(vocoder.output_samples(4, false)?, 7125);
    assert_eq!(vocoder.output_samples(10, false)?, 18645);
    assert_eq!(vocoder.output_samples(1, true)?, 1920);
    assert_eq!(vocoder.output_samples(4, true)?, 7680);
    // Chunk concat invariance: first chunk unprimed + later chunks primed == whole clip.
    assert_eq!(
        vocoder.output_samples(3, false)?
            + vocoder.output_samples(7, true)?
            + vocoder.output_samples(10, true)?,
        vocoder.output_samples(20, false)?
    );
    assert_eq!(vocoder.carried_elements()?, 1_313_856);
    assert_eq!(vocoder.carried_bytes()?, 2_627_712);
    Ok(())
}

#[test]
fn vocoder_validation_rejects_broken_channel_chaining() {
    let mut vocoder = qwen_like_vocoder();
    vocoder.output_conv.out_channels = 2;
    assert!(vocoder.validate().is_err());
    let mut vocoder = qwen_like_vocoder();
    vocoder.decoder_blocks[1].transconv.kernel = 9;
    assert!(vocoder.validate().is_err());
}
