use crate::contract::catalog::{
    ATTENTION_PREFILL_FLASHINFER_BF16, ATTENTION_PREFILL_FLASHINFER_F16, CELLS, PROJECTION,
    PROJECTION_FP8_GEMV_NATIVE, catalog,
};
use crate::contract::target::{Arch, COMPATIBILITY, CompatibilityRow};
use infer_core::Result;
use infer_ir::kernel_catalog::{
    ArtifactSet, CellScenario, CellTarget, CudaTarget, NumericProfile, Phase, TargetDevice,
};
use infer_ir::{KernelTierStatus, VendorLibAvailability};

#[test]
fn declarations_form_a_valid_catalog() -> Result<()> {
    assert_eq!(catalog()?.cells().len(), CELLS.len());
    Ok(())
}

/// Every choice point is summarized: each cell is in the compatibility view, or is an
/// alternative of a summarized cell of the same family and profile (shape-specialized
/// prefills), or a declared profile variant. The summary cannot silently omit a point.
#[test]
fn compatibility_summary_covers_the_catalog() {
    let summarized: Vec<_> = COMPATIBILITY
        .iter()
        .filter_map(|row| match row {
            CompatibilityRow::Cells { cells, .. } => Some(cells.iter().copied()),
            CompatibilityRow::Feature(_) => None,
        })
        .flatten()
        .collect();
    // A profile variant shares its row with the profile the summary names.
    let known: Vec<_> = summarized
        .into_iter()
        .chain([&ATTENTION_PREFILL_FLASHINFER_F16])
        .collect();
    for cell in CELLS {
        for phase in cell.phases().iter() {
            for profile in cell.profiles() {
                let covered = known.iter().any(|known| {
                    known.family() == cell.family()
                        && known.phases().contains(phase)
                        && known.profiles().contains(profile)
                });
                assert!(
                    covered,
                    "{} ({phase:?}, {}) is missing from the compatibility summary",
                    cell.id().as_str(),
                    profile.as_str()
                );
            }
        }
    }
    assert_eq!(
        ATTENTION_PREFILL_FLASHINFER_F16.geometry(),
        ATTENTION_PREFILL_FLASHINFER_BF16.geometry()
    );
}

/// The summary's active or fallback path is the cell baseline resolution picks for the same
/// point, on every architecture, driver and vendor-library combination. A row whose first cell
/// does not lead its point (a row-band variant such as the narrow prompt layout, which the host
/// picks by prompt width) summarizes that variant alone and is skipped.
#[test]
fn compatibility_summary_agrees_with_baseline_resolution() -> Result<()> {
    let catalog = catalog()?;
    let architectures = [(7, 5), (8, 0), (8, 9), (9, 0), (10, 0), (12, 0), (13, 0)];
    let drivers = [11_080, 12_000, 12_040, 12_080, 13_020];
    let libraries = [(true, true), (true, false), (false, true), (false, false)];
    for (major, minor) in architectures {
        let arch = Arch::from_sm(major, minor);
        for driver_api in drivers {
            for (cublas, cublas_lt) in libraries {
                let libs = VendorLibAvailability { cublas, cublas_lt };
                let target = CellTarget {
                    device: TargetDevice::Cuda(CudaTarget {
                        capability: arch.capability(),
                        driver_api: Some(driver_api),
                        libraries: libs,
                    }),
                    artifacts: ArtifactSet::Assumed,
                };
                let entries = arch.resolve_compatibility(driver_api, libs);
                for (row, entry) in COMPATIBILITY.iter().zip(&entries) {
                    let CompatibilityRow::Cells { cells, .. } = row else {
                        continue;
                    };
                    let first = cells[0];
                    let phase = first.phases().iter().next().expect("declared phase");
                    let scenario = CellScenario {
                        family: first.family(),
                        phase,
                        profile: first.profiles()[0],
                        kv: None,
                        attention: None,
                    };
                    let leads = catalog.cells().iter().find(|cell| {
                        cell.family() == first.family()
                            && cell.phases().contains(phase)
                            && cell.profiles().contains(&first.profiles()[0])
                    });
                    if leads.map(|cell| cell.id()) != Some(first.id()) {
                        continue;
                    }
                    let resolved = catalog.resolve(&scenario, &target).ok();
                    match entry.status {
                        KernelTierStatus::Unsupported => assert!(
                            resolved.is_none(),
                            "{} on {arch:?}/{driver_api}",
                            entry.family
                        ),
                        KernelTierStatus::Active | KernelTierStatus::Fallback => assert_eq!(
                            resolved.map(|r| r.cell.label()),
                            Some(entry.variant.as_str()),
                            "{} on {arch:?}/{driver_api}",
                            entry.family
                        ),
                    }
                }
            }
        }
    }
    Ok(())
}

/// The decode GEMV reads both FP8 weight contracts, so both resolve to it rather than to an
/// unsupported point.
#[test]
fn decode_gemv_serves_block_and_channel_fp8_weights() -> Result<()> {
    let catalog = catalog()?;
    let target = CellTarget::cuda_architecture(Arch::from_sm(9, 0).capability());
    for profile in [NumericProfile::FP8_BLOCK_128, NumericProfile::FP8_CHANNEL] {
        let scenario = CellScenario {
            family: PROJECTION,
            phase: Phase::Decode,
            profile,
            kv: None,
            attention: None,
        };
        assert_eq!(
            catalog.resolve(&scenario, &target)?.cell.id(),
            PROJECTION_FP8_GEMV_NATIVE.id(),
            "{profile:?}"
        );
    }
    Ok(())
}
