//! The family × checkpoint-format support matrix is verified, not assumed: every adapter a
//! builtin family registers names a compiled, non-ignored test that exercises it, and every gap
//! states why.
use infer_model_providers::builtin_registry;
use infer_models::{AdapterKind, AdapterOwner, AdapterSupport};
use std::collections::BTreeSet;
use std::error::Error;
use std::fs::read_to_string;
use std::path::Path;

type TestResult = Result<(), Box<dyn Error>>;

/// One supported adapter and the test covering it.
struct Covered {
    kind: AdapterKind,
    key: &'static str,
    /// The test file, relative to this crate; it must name the adapter's key as a literal.
    file: &'static str,
    /// A `#[test]` function in `file` that runs the adapter.
    test: &'static str,
}

const fn covered(
    kind: AdapterKind,
    key: &'static str,
    file: &'static str,
    test: &'static str,
) -> Covered {
    Covered {
        kind,
        key,
        file,
        test,
    }
}

const GGUF: AdapterKind = AdapterKind::GgufArchitecture;
const MMPROJ: AdapterKind = AdapterKind::GgufProjector;

/// The test covering each supported adapter.
const COVERAGE: &[Covered] = &[
    covered(
        GGUF,
        "qwen3vl",
        "tests/integration/gguf/qwen3vl.rs",
        "synthesizes_the_hf_configuration",
    ),
    covered(
        GGUF,
        "qwen35",
        "tests/integration/gguf/qwen35.rs",
        "the_synthesized_config_imports_as_the_hybrid_with_its_mtp_head",
    ),
    covered(
        GGUF,
        "qwen35moe",
        "tests/integration/gguf/qwen35.rs",
        "the_expert_architecture_routes_the_same_backbone",
    ),
    covered(
        GGUF,
        "qwen4exp",
        "tests/integration/gguf/qwen4.rs",
        "synthesized_config_imports_and_lowers_hyper_connection_graph",
    ),
    covered(
        GGUF,
        "gemma-embedding2",
        "src/gemma/tests/mod.rs",
        "gguf_validation_rejects_a_short_window_pattern_and_causal_checkpoints",
    ),
    covered(
        GGUF,
        "inkling2_loop",
        "tests/integration/gguf/inkling.rs",
        "validation_requires_the_sliding_pattern_to_cover_every_layer",
    ),
    covered(
        GGUF,
        "dflash",
        "tests/integration/gguf/dflash2.rs",
        "a_causal_draft_is_rejected",
    ),
    covered(
        MMPROJ,
        "qwen3vl_merger",
        "tests/integration/gguf/qwen3vl.rs",
        "the_merger_rejects_an_incomplete_file_and_a_wrong_deepstack_count",
    ),
    covered(
        MMPROJ,
        "gemma4v",
        "src/gemma/tests/mod.rs",
        "gguf_mmproj_gemma4v_validates_maps_and_synthesizes_vision_config",
    ),
    covered(
        AdapterKind::Mlx,
        "qwen3",
        "tests/integration/model_family.rs",
        "mlx_layouts_rename_restore_norms_and_locate_stacked_experts",
    ),
    covered(
        AdapterKind::Mlx,
        "qwen3_5",
        "tests/integration/model_family.rs",
        "mlx_layouts_rename_restore_norms_and_locate_stacked_experts",
    ),
    covered(
        AdapterKind::Mlx,
        "qwen3_moe",
        "tests/integration/mlx.rs",
        "each_expert_binds_its_own_slice_of_a_quantized_switch_mlp_bank",
    ),
];

/// The attribute name that skips a test.
const IGNORE: &str = "ignore";

/// Whether `text` declares `name` as a test that runs: `#[test]` directly above `fn name(`,
/// with no ignore attribute between them.
fn declares_running_test(text: &str, name: &str) -> bool {
    let lines: Vec<_> = text.lines().map(str::trim).collect();
    lines.iter().enumerate().any(|(index, line)| {
        line.starts_with(&format!("fn {name}(")) && {
            let names: Vec<_> = lines[..index]
                .iter()
                .rev()
                .map_while(|line| line.strip_prefix("#["))
                .collect();
            names.contains(&"test]") && !names.iter().any(|name| name.starts_with(IGNORE))
        }
    })
}

#[test]
fn every_supported_adapter_has_exactly_one_running_covering_test() -> TestResult {
    let matrix = builtin_registry()?.support_matrix();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for entry in &matrix {
        let AdapterSupport::Adapter(key) = entry.support else {
            continue;
        };
        let rows: Vec<_> = COVERAGE
            .iter()
            .filter(|row| row.kind == entry.kind && row.key == key)
            .collect();
        let [row] = rows[..] else {
            panic!(
                "{:?} {key} needs exactly one COVERAGE row, has {}",
                entry.kind,
                rows.len()
            );
        };
        let text = read_to_string(root.join(row.file))?;
        assert!(
            text.contains(&format!("\"{key}\"")),
            "{} no longer names the {key} adapter",
            row.file
        );
        assert!(
            declares_running_test(&text, row.test),
            "{} has no running #[test] fn {}",
            row.file,
            row.test
        );
    }
    Ok(())
}

#[test]
fn the_coverage_table_lists_only_registered_adapters() -> TestResult {
    let matrix = builtin_registry()?.support_matrix();
    for row in COVERAGE {
        assert!(
            matrix
                .iter()
                .any(|entry| entry.kind == row.kind
                    && entry.support == AdapterSupport::Adapter(row.key)),
            "COVERAGE lists {:?} {}, which no family registers; delete the entry",
            row.kind,
            row.key
        );
    }
    Ok(())
}

#[test]
fn every_provider_takes_a_position_on_every_adapter_role() -> TestResult {
    let registry = builtin_registry()?;
    let matrix = registry.support_matrix();
    let providers = registry.providers();
    assert_ne!(providers.len(), 0);
    for provider in &providers {
        let owner = AdapterOwner::Family(provider.name.as_str().into());
        for kind in AdapterKind::ALL {
            assert!(
                matrix
                    .iter()
                    .any(|entry| entry.owner == owner && entry.kind == kind),
                "{} declares nothing for {kind:?}",
                provider.name
            );
        }
    }
    for entry in &matrix {
        if let AdapterSupport::Unsupported(reason) = entry.support {
            assert!(
                !reason.trim().is_empty(),
                "{:?} gives an empty reason",
                entry.owner
            );
        }
    }
    Ok(())
}

#[test]
fn the_draft_format_is_the_only_standalone_adapter() -> TestResult {
    let matrix = builtin_registry()?.support_matrix();
    let standalone: BTreeSet<_> = matrix
        .iter()
        .filter(|entry| entry.owner == AdapterOwner::Standalone)
        .map(|entry| (entry.kind, entry.support))
        .collect();
    assert_eq!(
        standalone,
        BTreeSet::from([(GGUF, AdapterSupport::Adapter("dflash"))])
    );
    Ok(())
}
