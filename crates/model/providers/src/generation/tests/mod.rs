use crate::qwen::QwenProvider;
use infer_core::Result;
use infer_ir::Sampling;
use infer_model_input::{GenerationDefaults, SamplingOverrides};
use infer_spi::ModelProvider;
use std::collections::BTreeMap;

#[test]
fn mode_defaults_and_explicit_zero_overrides_are_distinct() -> Result<()> {
    let base = Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: Some(20),
        eos_tokens: vec![10, 11],
        ..Sampling::default()
    };
    let policy =
        QwenProvider.generation_policy(b"{}", Some("---\nbase_model:\n- Qwen/Qwen3.8-27B\n---"))?;
    let defaults = GenerationDefaults::new(base.clone(), policy.clone(), BTreeMap::new());
    let thinking = defaults.resolve(&SamplingOverrides::default())?;
    assert_eq!(thinking.enable_thinking, Some(true));
    assert_eq!(thinking.sampling.temperature, 1.0);
    let overrides = SamplingOverrides {
        enable_thinking: Some(false),
        ..SamplingOverrides::default()
    };
    let mut greedy_base = base;
    greedy_base.temperature = 0.0;
    let greedy_defaults = GenerationDefaults::new(greedy_base, policy, BTreeMap::new());
    let greedy = greedy_defaults.resolve(&overrides)?;
    assert_eq!(greedy.sampling.temperature, 0.0);
    let resampled = greedy_defaults.resolve(&SamplingOverrides {
        enable_thinking: Some(false),
        do_sample: Some(true),
        ..SamplingOverrides::default()
    })?;
    assert_eq!(resampled.sampling.temperature, 0.7);
    assert_eq!(resampled.sampling.top_p, 0.8);
    let temperature = greedy_defaults.resolve(&SamplingOverrides {
        enable_thinking: Some(false),
        temperature: Some(0.4),
        ..SamplingOverrides::default()
    })?;
    assert_eq!(temperature.sampling.temperature, 0.4);
    assert_eq!(temperature.sampling.top_p, 0.8);
    let instruct = defaults.resolve(&overrides)?;
    assert_eq!(instruct.sampling.temperature, 0.7);
    assert_eq!(instruct.sampling.top_p, 0.8);
    assert_eq!(instruct.sampling.presence_penalty, 1.5);
    let zero_temperature = defaults.resolve(&SamplingOverrides {
        enable_thinking: Some(false),
        temperature: Some(0.0),
        ..SamplingOverrides::default()
    })?;
    assert_eq!(zero_temperature.sampling.temperature, 0.0);
    assert_eq!(zero_temperature.sampling.presence_penalty, 1.5);
    let custom = defaults.resolve(&SamplingOverrides {
        temperature: Some(0.0),
        top_k: Some(0),
        presence_penalty: Some(0.0),
        ..overrides
    })?;
    assert_eq!(custom.sampling.temperature, 0.0);
    assert_eq!(custom.sampling.top_k, None);
    assert_eq!(custom.sampling.presence_penalty, 0.0);
    assert!(custom.sampling.is_eos(11));
    assert!(
        defaults
            .resolve(&SamplingOverrides {
                top_p: Some(0.0),
                ..SamplingOverrides::default()
            })
            .is_err()
    );
    Ok(())
}

#[test]
fn every_resolved_parameter_records_the_layer_that_set_it() -> Result<()> {
    let defaults = GenerationDefaults::new(
        Sampling {
            temperature: 1.0,
            top_p: 0.95,
            ..Sampling::default()
        },
        QwenProvider.generation_policy(b"{}", Some("---\nbase_model:\n- Qwen/Qwen3.8-27B\n---"))?,
        BTreeMap::from([
            ("temperature".to_string(), "package default".to_string()),
            ("top_p".to_string(), "package default".to_string()),
        ]),
    );
    // The recognized model's non-thinking preset is recorded as its own source.
    let instruct = defaults.resolve(&SamplingOverrides {
        enable_thinking: Some(false),
        ..SamplingOverrides::default()
    })?;
    assert_eq!(
        instruct.sources.get("temperature").map(String::as_str),
        Some("Qwen3.8 model-card non-thinking recommendation")
    );
    // A request field wins and says so, rather than inheriting the preset's description.
    let overridden = defaults.resolve(&SamplingOverrides {
        temperature: Some(0.25),
        ..SamplingOverrides::default()
    })?;
    assert_eq!(overridden.sampling.temperature, 0.25);
    assert_eq!(
        overridden.sources.get("temperature").map(String::as_str),
        Some("request override")
    );
    // A parameter the request did not touch keeps the package's own description.
    assert_eq!(
        overridden.sources.get("top_p").map(String::as_str),
        Some("package default")
    );
    Ok(())
}

#[test]
fn qwen_generation_policy_is_shared_across_family_sizes() {
    for name in ["0.6B", "8B", "9B", "30B-A3B"] {
        let card = format!("---\nbase_model:\n- Qwen/Qwen3-{name}-Base\n---\n# Qwen3-{name}\n");
        let policy = QwenProvider.generation_policy(b"{}", Some(&card)).unwrap();
        assert_eq!(policy.enable_thinking, Some(true), "{name}");
        assert_eq!(policy.non_thinking.unwrap().temperature, Some(0.7));
        let derivative = format!("---\nbase_model:\n- Qwen/Qwen3-{name}\n---\n");
        assert_eq!(
            QwenProvider
                .generation_policy(b"{}", Some(&derivative))
                .unwrap()
                .enable_thinking,
            Some(true)
        );
    }
    for name in ["27B", "60B-A6B"] {
        for card in [
            format!("---\nbase_model:\n- Qwen/Qwen3.8-{name}\n---\n"),
            format!("---\nlibrary_name: transformers\n---\n# Qwen3.8-{name}\n"),
        ] {
            let policy = QwenProvider.generation_policy(b"{}", Some(&card)).unwrap();
            assert_eq!(policy.enable_thinking, Some(true), "{name}");
            assert_eq!(policy.non_thinking.unwrap().presence_penalty, Some(1.5));
        }
    }
    for name in ["Qwen3-VL-2B", "Qwen3-4B-Instruct-2507", "Qwen3-8B-Coder"] {
        let card = format!("---\nbase_model:\n- Qwen/{name}-Base\n---\n");
        assert!(
            QwenProvider
                .generation_policy(b"{}", Some(&card))
                .unwrap()
                .enable_thinking
                .is_none(),
            "{name}"
        );
    }
}

#[test]
fn qwen_base_lineage_alone_does_not_imply_hybrid_chat() -> Result<()> {
    let card = "---\nbase_model:\n- Qwen/Qwen3-4B-Base\n---\n# Qwen3-Reranker-4B\n# Qwen3-4B\n";
    let policy = QwenProvider.generation_policy(b"{}", Some(card))?;
    assert!(policy.enable_thinking.is_none());
    assert!(policy.non_thinking.is_none());
    Ok(())
}

#[test]
fn qwen_quantized_card_accepts_scalar_base_model() -> Result<()> {
    for name in ["Qwen3.8-27B", "Qwen3-8B"] {
        let card = format!("---\nbase_model: Qwen/{name}\n---\n# Quantized model\n");
        let policy = QwenProvider.generation_policy(b"{}", Some(&card))?;
        assert_eq!(policy.enable_thinking, Some(true), "{name}");
    }
    Ok(())
}
