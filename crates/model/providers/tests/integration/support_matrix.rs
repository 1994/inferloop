//! The family × checkpoint-format support matrix is verified, not assumed: every adapter a
//! builtin family registers names the test file that exercises it (configuration synthesis,
//! tensor mapping and validation), and every gap states why.
use infer_model_providers::builtin_registry;
use infer_models::{Container, Support};
use std::error::Error;
use std::fs::read_to_string;
use std::path::Path;

/// The test file covering each supported adapter, relative to this crate. The file must name the
/// adapter's key as a string literal, so deleting the cases breaks the entry.
const COVERAGE: &[(Container, &str, &str)] = &[
    (
        Container::GgufArchitecture,
        "qwen3vl",
        "tests/integration/gguf/qwen3vl.rs",
    ),
    (
        Container::GgufArchitecture,
        "qwen35",
        "tests/integration/gguf/qwen35.rs",
    ),
    (
        Container::GgufArchitecture,
        "qwen4exp",
        "tests/integration/gguf/qwen4.rs",
    ),
    (
        Container::GgufArchitecture,
        "gemma-embedding2",
        "src/gemma/tests/mod.rs",
    ),
    (
        Container::GgufArchitecture,
        "inkling2_loop",
        "tests/integration/gguf/inkling.rs",
    ),
    (
        Container::GgufArchitecture,
        "dflash",
        "tests/integration/gguf/dflash2.rs",
    ),
    (
        Container::GgufProjector,
        "qwen3vl_merger",
        "tests/integration/gguf/qwen3vl.rs",
    ),
    (
        Container::GgufProjector,
        "gemma4v",
        "src/gemma/tests/mod.rs",
    ),
    (Container::Mlx, "qwen3_5", "tests/integration/mlx.rs"),
    (Container::Mlx, "qwen3_moe", "tests/integration/mlx.rs"),
];

#[test]
fn every_supported_adapter_has_a_covering_test() -> Result<(), Box<dyn Error>> {
    let matrix = builtin_registry()?.support_matrix();
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut uncovered = Vec::new();
    for entry in &matrix {
        let Support::Adapter(key) = entry.support else {
            continue;
        };
        let Some(&(_, _, file)) = COVERAGE
            .iter()
            .find(|(container, covered, _)| *container == entry.container && *covered == key)
        else {
            uncovered.push(format!("{:?} {key}", entry.container));
            continue;
        };
        let text = read_to_string(root.join(file))?;
        assert!(
            text.contains(&format!("\"{key}\"")),
            "{file} no longer names the {key} adapter it is listed as covering"
        );
    }
    assert!(
        uncovered.is_empty(),
        "supported adapters without a covering test (add cases and a COVERAGE entry): {uncovered:?}"
    );
    Ok(())
}

#[test]
fn the_coverage_table_lists_only_registered_adapters() -> Result<(), Box<dyn Error>> {
    let matrix = builtin_registry()?.support_matrix();
    for &(container, key, _) in COVERAGE {
        assert!(
            matrix
                .iter()
                .any(|entry| entry.container == container && entry.support == Support::Adapter(key)),
            "COVERAGE lists {container:?} {key}, which no family registers; delete the entry"
        );
    }
    Ok(())
}

#[test]
fn every_family_takes_a_position_on_every_container_with_a_reason_for_each_gap()
-> Result<(), Box<dyn Error>> {
    let matrix = builtin_registry()?.support_matrix();
    let families: Vec<_> = matrix
        .iter()
        .filter_map(|entry| entry.family.clone())
        .collect();
    assert!(!families.is_empty());
    for family in &families {
        for container in [
            Container::GgufArchitecture,
            Container::GgufProjector,
            Container::Mlx,
        ] {
            assert!(
                matrix
                    .iter()
                    .any(|entry| entry.family.as_ref() == Some(family)
                        && entry.container == container),
                "{family} declares nothing for {container:?}"
            );
        }
    }
    for entry in &matrix {
        if let Support::Unsupported(reason) = entry.support {
            assert!(
                !reason.trim().is_empty(),
                "{:?} gives an empty reason",
                entry.family
            );
        }
    }
    Ok(())
}

#[test]
fn a_standalone_draft_adapter_is_listed_without_a_family() -> Result<(), Box<dyn Error>> {
    let matrix = builtin_registry()?.support_matrix();
    let draft = matrix
        .iter()
        .find(|entry| entry.support == Support::Adapter("dflash"))
        .map(|entry| entry.family.clone());
    assert_eq!(draft, Some(None));
    Ok(())
}
