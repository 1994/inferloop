//! Which grouped-integer formats the compiled kernels read.
use crate::contract::grouped_int::{GroupedIntKind, TermForm};
use infer_ir::GroupedIntFormat;

/// The kernels index the terms of a span with a compiled group size, so a format with another
/// one must not reach them even when its codes pack the same way.
#[test]
fn a_kind_only_reads_formats_with_its_group_size() {
    for format in GroupedIntFormat::ALL {
        for form in [TermForm::Values, TermForm::smallest(format)] {
            let Some(kind) = GroupedIntKind::of(format, form) else {
                continue;
            };
            let groups = match kind {
                GroupedIntKind::HighTwoZero | GroupedIntKind::HighTwoScaled => 16,
                _ => 8,
            };
            assert_eq!(format.span_groups(), groups, "{}", format.label());
            let biased = matches!(
                kind,
                GroupedIntKind::NibbleBias
                    | GroupedIntKind::HighOneBias
                    | GroupedIntKind::NibbleScaled
                    | GroupedIntKind::HighOneScaled
            );
            assert_eq!(format.has_biases(), biased, "{}", format.label());
        }
    }
    for format in [
        GroupedIntFormat::Q2_0,
        GroupedIntFormat::Iq2Xs,
        GroupedIntFormat::Iq2S,
        GroupedIntFormat::Nvfp4,
    ] {
        let kind = GroupedIntKind::of(format, TermForm::Values);
        assert_eq!(kind, None, "{}", format.label());
    }
}

/// A format whose terms load in the scaled form always has a kernel that reads them.
#[test]
fn every_scaled_format_has_a_kind() {
    let scaled: Vec<_> = GroupedIntFormat::ALL
        .into_iter()
        .filter(|&format| TermForm::smallest(format) == TermForm::Scaled)
        .collect();
    assert_ne!(scaled, []);
    for format in scaled {
        let kind = GroupedIntKind::of(format, TermForm::Scaled);
        assert!(kind.is_some(), "{}", format.label());
    }
}
