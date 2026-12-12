use super::{Code2WavSpec, build_code2wav};
use infer_core::Result;

fn collect_slots(vocoder: &infer_ir::StreamingVocoder) -> Vec<&str> {
    let mut slots = vec![vocoder.embedding.weight.as_str()];
    for layer in &vocoder.pre_transformer.layers {
        slots.extend([
            layer.input_norm.as_str(),
            layer.q_proj.as_str(),
            layer.k_proj.as_str(),
            layer.v_proj.as_str(),
            layer.o_proj.as_str(),
            layer.attn_scale.as_str(),
            layer.post_norm.as_str(),
            layer.gate_proj.as_str(),
            layer.up_proj.as_str(),
            layer.down_proj.as_str(),
            layer.mlp_scale.as_str(),
        ]);
    }
    slots.push(vocoder.pre_transformer.final_norm.as_str());
    for stage in &vocoder.upsample {
        slots.extend([
            stage.transconv.weight.as_str(),
            stage.transconv.bias.as_str(),
            stage.convnext.dwconv.weight.as_str(),
            stage.convnext.dwconv.bias.as_str(),
            stage.convnext.norm_weight.as_str(),
            stage.convnext.norm_bias.as_str(),
            stage.convnext.pwconv1_weight.as_str(),
            stage.convnext.pwconv1_bias.as_str(),
            stage.convnext.pwconv2_weight.as_str(),
            stage.convnext.pwconv2_bias.as_str(),
            stage.convnext.gamma.as_str(),
        ]);
    }
    slots.extend([
        vocoder.input_conv.weight.as_str(),
        vocoder.input_conv.bias.as_str(),
    ]);
    for block in &vocoder.decoder_blocks {
        slots.extend([
            block.act.alpha.as_str(),
            block.act.beta.as_str(),
            block.transconv.weight.as_str(),
            block.transconv.bias.as_str(),
        ]);
        for res in &block.residuals {
            slots.extend([
                res.act1.alpha.as_str(),
                res.act1.beta.as_str(),
                res.conv1.weight.as_str(),
                res.conv1.bias.as_str(),
                res.act2.alpha.as_str(),
                res.act2.beta.as_str(),
                res.conv2.weight.as_str(),
                res.conv2.bias.as_str(),
            ]);
        }
    }
    slots.extend([
        vocoder.output_act.alpha.as_str(),
        vocoder.output_act.beta.as_str(),
        vocoder.output_conv.weight.as_str(),
        vocoder.output_conv.bias.as_str(),
    ]);
    slots
}

#[test]
fn qwen3_omni_code2wav_recipe_matches_230_checkpoint_tensors() -> Result<()> {
    let vocoder = build_code2wav(&Code2WavSpec {
        weight_prefix: String::new(),
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: 8,
        num_attention_heads: 16,
        num_key_value_heads: 16,
        sliding_window: 72,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        codebook_size: 2048,
        num_quantizers: 16,
        decoder_dim: 1536,
        upsampling_ratios: vec![2, 2],
        upsample_rates: vec![8, 5, 4, 3],
        sample_rate: 24_000,
    })?;
    let slots = collect_slots(&vocoder);
    assert_eq!(slots.len(), 230);
    assert!(slots.contains(&"code_embedding.weight"));
    assert!(slots.contains(&"pre_transformer.layers.0.self_attn_layer_scale.scale"));
    assert!(slots.contains(&"upsample.1.1.pwconv2.bias"));
    assert!(slots.contains(&"decoder.4.block.4.conv2.conv.bias"));
    assert!(slots.contains(&"decoder.6.conv.weight"));
    assert_eq!(vocoder.samples_per_frame()?, 1920);
    assert_eq!(vocoder.output_samples(1, false)?, 1365);
    assert_eq!(vocoder.output_samples(4, true)?, 7680);
    assert_eq!(vocoder.carried_bytes()?, 2_627_712);
    Ok(())
}
