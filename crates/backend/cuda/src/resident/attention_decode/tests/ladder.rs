//! A node falls back only along the choices tuning qualified, and only past cells that cannot
//! run.
use super::super::ladder::Ladder;
use crate::resident::attention_mma::catalog::Variant;
use crate::tuning::attention::Choice;
use infer_cuda_kernels::contract::catalog::{
    COMBINED_ATTENTION_ARTIFACT, FLASHINFER_PREFILL_ARTIFACT, SHARED_ATTENTION_ARTIFACT,
    SIMT_ATTENTION_ARTIFACT, VECTOR_ATTENTION_ARTIFACT,
};
use infer_ir::ComputeCapability;
use infer_ir::kernel_catalog::{ArtifactSet, CellTarget};
use std::collections::BTreeSet;

const BLACKWELL: ComputeCapability = ComputeCapability::new(12, 0);
const TURING: ComputeCapability = ComputeCapability::new(7, 5);
const MMA: Choice = Choice::Mma {
    variant: Variant::FlashInfer,
};
const ALL: [&str; 5] = [
    FLASHINFER_PREFILL_ARTIFACT,
    SIMT_ATTENTION_ARTIFACT,
    SHARED_ATTENTION_ARTIFACT,
    VECTOR_ATTENTION_ARTIFACT,
    COMBINED_ATTENTION_ARTIFACT,
];

fn target(capability: ComputeCapability, missing: &[&str]) -> CellTarget {
    let mut target = CellTarget::cuda_architecture(capability);
    target.artifacts = ArtifactSet::Present(
        ALL.into_iter()
            .filter(|artifact| !missing.contains(artifact))
            .collect::<BTreeSet<_>>(),
    );
    target
}

fn full() -> Ladder {
    Ladder::new([
        MMA,
        Choice::VectorSharedKvCombined,
        Choice::VectorSharedKv,
        Choice::SharedKv,
        Choice::RustSimt,
    ])
}

#[test]
fn ladders_collapse_repeated_stages_and_end_with_the_canonical_prefill() {
    let kept = Ladder::new([Choice::SharedKv, Choice::SharedKv, Choice::RustSimt]);
    assert_eq!(
        kept,
        Ladder::new([Choice::SharedKv, Choice::RustSimt, Choice::Simt])
    );
    assert_eq!(Ladder::new([Choice::Simt]).choice(), Choice::Simt);
    assert_eq!(full().artifact(), Some(FLASHINFER_PREFILL_ARTIFACT));
    assert_eq!(Ladder::new([Choice::Simt]).artifact(), None);
}

#[test]
fn each_missing_module_demotes_to_the_next_qualified_choice() {
    let cases: [(&[&str], Choice); 6] = [
        (&[], MMA),
        (
            &[FLASHINFER_PREFILL_ARTIFACT],
            Choice::VectorSharedKvCombined,
        ),
        (
            &[FLASHINFER_PREFILL_ARTIFACT, COMBINED_ATTENTION_ARTIFACT],
            Choice::VectorSharedKv,
        ),
        (
            &[
                FLASHINFER_PREFILL_ARTIFACT,
                COMBINED_ATTENTION_ARTIFACT,
                VECTOR_ATTENTION_ARTIFACT,
            ],
            Choice::SharedKv,
        ),
        (
            &[
                FLASHINFER_PREFILL_ARTIFACT,
                COMBINED_ATTENTION_ARTIFACT,
                VECTOR_ATTENTION_ARTIFACT,
                SHARED_ATTENTION_ARTIFACT,
            ],
            Choice::RustSimt,
        ),
        (&ALL, Choice::Simt),
    ];
    for (missing, expected) in cases {
        let mut ladder = full();
        ladder.demote(&target(BLACKWELL, missing));
        assert_eq!(ladder.choice(), expected, "missing {missing:?}");
    }
}

#[test]
fn a_module_only_falls_back_to_choices_its_node_qualified() {
    // Without a qualified shared stage, a vector failure goes to the exact SIMT prefill.
    let mut ladder = Ladder::new([Choice::VectorSharedKv, Choice::RustSimt]);
    ladder.demote(&target(BLACKWELL, &[VECTOR_ATTENTION_ARTIFACT]));
    assert_eq!(ladder.choice(), Choice::RustSimt);
    // A BF16-KV node never lands on an FP8-only SIMT kernel.
    let mut bf16 = Ladder::new([MMA]);
    bf16.demote(&target(BLACKWELL, &[FLASHINFER_PREFILL_ARTIFACT]));
    assert_eq!(bf16.choice(), Choice::Simt);
    // A module that loads keeps its choice even when an unrelated one is missing.
    let mut shared = Ladder::new([Choice::SharedKv, Choice::RustSimt]);
    shared.demote(&target(BLACKWELL, &[SIMT_ATTENTION_ARTIFACT]));
    assert_eq!(shared.choice(), Choice::SharedKv);
}

#[test]
fn the_canonical_prefill_is_never_demoted() {
    let mut ladder = full();
    ladder.demote(&target(TURING, &ALL));
    assert_eq!(ladder.choice(), Choice::Simt);
    ladder.demote(&target(TURING, &ALL));
    assert_eq!(ladder.choice(), Choice::Simt);
}

#[test]
fn the_canonical_prefill_is_always_the_one_last_entry() {
    let ladder = Ladder::new([Choice::SharedKv, Choice::Simt, Choice::RustSimt]);
    assert_eq!(ladder, Ladder::new([Choice::SharedKv]));
    let mut ladder = ladder;
    // A device that cannot run anything above the canonical prefill keeps it.
    ladder.demote(&target(TURING, &ALL));
    assert_eq!(ladder.choice(), Choice::Simt);
}
