//! Which grouped-integer formats the compiled kernels read.
use crate::contract::grouped_int::GroupedIntKind;
use infer_ir::{CodeOffset, GroupedIntFormat};

/// The kernels index the terms of a span with a compiled group size, so a format with another
/// one must not reach them even when its codes pack the same way.
#[test]
fn a_kind_only_reads_formats_with_its_group_size() {
    for format in GroupedIntFormat::ALL {
        let Some(kind) = GroupedIntKind::of(format) else {
            continue;
        };
        let groups = if kind == GroupedIntKind::HighTwoZero {
            16
        } else {
            8
        };
        assert_eq!(format.span_groups(), groups, "{}", format.label());
        let biased = matches!(
            kind,
            GroupedIntKind::NibbleBias | GroupedIntKind::HighOneBias
        );
        assert_eq!(
            matches!(format.offset(), CodeOffset::Bias),
            biased,
            "{}",
            format.label()
        );
    }
    for format in [
        GroupedIntFormat::Q2_0,
        GroupedIntFormat::Iq2Xs,
        GroupedIntFormat::Iq2S,
        GroupedIntFormat::Nvfp4,
    ] {
        assert_eq!(GroupedIntKind::of(format), None, "{}", format.label());
    }
}
