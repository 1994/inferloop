use super::super::defaults::*;
use super::super::{CudaAttentionProfile, SpeculativeTokens};
use crate::arguments::Cli;
use clap::Parser;

#[test]
fn omitted_cli_options_require_the_complete_fast_capability_gate() {
    let cli = Cli::try_parse_from(["infer", "/models/example"]).unwrap();
    assert_eq!(
        resolve(cli.num_speculative_tokens, cli.cuda_attention_profile, true),
        (SpeculativeTokens::Auto, CudaAttentionProfile::Bf16),
    );
    // A missing head, unsupported geometry/device or non-FP8 KV cannot change prior loadability.
    assert_eq!(
        resolve(
            cli.num_speculative_tokens,
            cli.cuda_attention_profile,
            false
        ),
        (SpeculativeTokens::Depth(0), CudaAttentionProfile::Canonical),
    );
}

/// Turning speculation off once also turned the prefill to the scalar kernel, 17 times slower.
#[test]
fn an_explicit_depth_keeps_the_fast_attention_profile() {
    for (value, depth) in [
        ("0", SpeculativeTokens::Depth(0)),
        ("2", SpeculativeTokens::Depth(2)),
        ("auto", SpeculativeTokens::Auto),
    ] {
        let cli = parse(&["--num-speculative-tokens", value]);
        for (supported, profile) in [
            (true, CudaAttentionProfile::Bf16),
            (false, CudaAttentionProfile::Canonical),
        ] {
            assert_eq!(
                resolve(
                    cli.num_speculative_tokens,
                    cli.cuda_attention_profile,
                    supported
                ),
                (depth, profile),
            );
        }
    }
}

#[test]
fn an_explicit_profile_is_kept_and_leaves_speculation_to_the_caller() {
    for (args, expected) in [
        (
            vec!["--cuda-attention-profile", "canonical"],
            (SpeculativeTokens::Depth(0), CudaAttentionProfile::Canonical),
        ),
        (
            vec!["--cuda-attention-profile", "bf16"],
            (SpeculativeTokens::Depth(0), CudaAttentionProfile::Bf16),
        ),
        (
            vec!["--cuda-attention-profile", "fp16"],
            (SpeculativeTokens::Depth(0), CudaAttentionProfile::Fp16),
        ),
        (
            vec![
                "--num-speculative-tokens",
                "2",
                "--cuda-attention-profile",
                "canonical",
            ],
            (SpeculativeTokens::Depth(2), CudaAttentionProfile::Canonical),
        ),
    ] {
        let cli = parse(&args);
        for supported in [false, true] {
            assert_eq!(
                resolve(
                    cli.num_speculative_tokens,
                    cli.cuda_attention_profile,
                    supported
                ),
                expected
            );
        }
    }
}

fn parse(args: &[&str]) -> Cli {
    Cli::try_parse_from(["infer", "/models/example"].iter().chain(args)).unwrap()
}
