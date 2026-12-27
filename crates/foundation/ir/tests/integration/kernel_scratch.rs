use infer_core::Result;
use infer_ir::ComputeCapability;
use infer_ir::kernel_catalog::{
    CellFamily, CellId, CellRequirements, CudaCellRequirements, KernelCell, KernelFramework,
    NumericProfile, Phase, Phases, ProjectionGeometry, ScratchFormula, ScratchPlan, ScratchQuote,
    ScratchShape,
};

const REQUIREMENTS: CellRequirements = CellRequirements::Cuda(CudaCellRequirements::portable(
    ComputeCapability::new(8, 0),
    12_040,
));
const BF16: &[NumericProfile] = &[NumericProfile::BF16];

/// A cell that allocates `scratch`, everything else fixed.
const fn cell(id: &'static str, scratch: ScratchFormula) -> KernelCell {
    KernelCell::new(
        CellId::new(id),
        CellFamily::ATTENTION,
        KernelFramework::Aot,
        "scratch probe",
        REQUIREMENTS,
    )
    .serves(Phases::of(&[Phase::Decode]), BF16)
    .allocates(scratch)
}

/// 16-bit pairs with a 32-byte header.
const STAGING: KernelCell = cell(
    "attention.staging",
    ScratchFormula::Staging {
        element_bytes: 2,
        header_bytes: 32,
    },
);
/// F32 partials: 16 rows per query head or 1024 per KV head, two reduction values per row.
const PARTIALS: KernelCell = cell(
    "attention.partials",
    ScratchFormula::Partials {
        query_head_rows: 16,
        kv_head_rows: 1024,
        scalars: 2,
        element_bytes: 4,
    },
);
const STAGING_WITH_LSE: KernelCell = cell(
    "attention.staging_lse",
    ScratchFormula::StagingWithLse {
        element_bytes: 2,
        lse_element_bytes: 4,
        header_bytes: 32,
    },
);
const NONE: KernelCell = cell("attention.none", ScratchFormula::None);

const fn shape(query_heads: usize, kv_heads: usize, head_dim: usize, lanes: usize) -> ScratchShape {
    ScratchShape {
        query_heads,
        kv_heads,
        head_dim,
        lanes,
    }
}

/// Staging is one buffer per program at the widest node, however many layers run the cell.
#[test]
fn staging_is_charged_once_at_the_widest_node() -> Result<()> {
    let mut plan = ScratchPlan::default();
    for _ in 0..32 {
        plan.add(&STAGING, shape(16, 2, 128, 64))?;
    }
    plan.add(&STAGING, shape(8, 4, 128, 64))?;
    plan.add(&NONE, shape(64, 64, 512, 64))?;
    // Rows: 64 lanes × 16 heads × 128 = 131072 elements, × 2 members × 2 bytes, plus the header.
    // Tokens: the widest K/V width is 4 × 128 = 512 elements, × 2 members × 2 bytes.
    assert_eq!(
        plan.quote()?,
        ScratchQuote {
            fixed_bytes: 524_320,
            per_token_bytes: 2048,
        }
    );
    assert_eq!(plan.quote()?.at(1000)?, 524_320 + 2_048_000);
    Ok(())
}

/// Partials are one buffer per distinct `(query_heads, head_dim)`, sized by the larger layout.
#[test]
fn partials_are_charged_once_per_geometry_at_the_larger_layout() -> Result<()> {
    let mut plan = ScratchPlan::default();
    plan.add(&PARTIALS, shape(16, 2, 128, 1))?;
    plan.add(&PARTIALS, shape(16, 2, 128, 1))?;
    plan.add(&PARTIALS, shape(256, 2, 64, 1))?;
    // 2 KV heads × 1024 rows = 2048 rows > 256 query rows; (128 + 2) × 4 bytes each.
    let grouped = 2048 * 130 * 4;
    // 256 query heads × 16 rows = 4096 rows > 2048; (64 + 2) × 4 bytes each.
    let ungrouped = 4096 * 66 * 4;
    assert_eq!(
        plan.quote()?,
        ScratchQuote {
            fixed_bytes: grouped + ungrouped,
            per_token_bytes: 0,
        }
    );
    assert_eq!(
        PARTIALS.scratch().quote(shape(16, 2, 128, 1))?.fixed_bytes,
        grouped
    );
    Ok(())
}

#[test]
fn staging_with_lse_adds_query_row_logsumexp_bytes_and_shares_them() -> Result<()> {
    let mut plan = ScratchPlan::default();
    for _ in 0..8 {
        plan.add(&STAGING_WITH_LSE, shape(16, 2, 128, 64))?;
    }
    plan.add(&STAGING_WITH_LSE, shape(32, 4, 64, 64))?;
    // Max rows = 64 * 16 * 128 = 131072 (524_288 B), header 32 B,
    // max LSE rows = 64 * 32 = 2048 * 4 B = 8_192 B, max token = 4 * 64 = 256 (1024 B).
    assert_eq!(
        plan.quote()?,
        ScratchQuote {
            fixed_bytes: 524_288 + 32 + 8_192,
            per_token_bytes: 1024,
        }
    );
    assert!(
        STAGING_WITH_LSE
            .scratch()
            .quote(shape(usize::MAX, 1, 1, 2))
            .is_err()
    );
    Ok(())
}

#[test]
fn overflowing_scratch_is_an_error() {
    let mut plan = ScratchPlan::default();
    assert!(plan.add(&PARTIALS, shape(usize::MAX, 1, 1, 1)).is_err());
    assert!(STAGING.scratch().quote(shape(usize::MAX, 1, 2, 1)).is_err());
    let quote = ScratchQuote {
        fixed_bytes: 1,
        per_token_bytes: u64::MAX,
    };
    assert!(quote.at(2).is_err());
}

/// Nodes sharing a geometry are charged at the largest of them, whichever comes first.
#[test]
fn partials_take_the_largest_node_of_a_geometry_in_any_order() -> Result<()> {
    let narrow = shape(16, 1, 128, 1);
    let wide = shape(16, 4, 128, 1);
    let quote = |first, second| -> Result<ScratchQuote> {
        let mut plan = ScratchPlan::default();
        plan.add(&PARTIALS, first)?;
        plan.add(&PARTIALS, second)?;
        plan.quote()
    };
    // 4 KV heads × 1024 rows, (128 + 2) × 4 bytes each.
    let expected = ScratchQuote {
        fixed_bytes: 4 * 1024 * 130 * 4,
        per_token_bytes: 0,
    };
    assert_eq!(quote(narrow, wide)?, expected);
    assert_eq!(quote(wide, narrow)?, expected);
    Ok(())
}

#[test]
fn projection_split_partials_share_by_output_width_and_reject_overflow() -> Result<()> {
    const SPLIT_PROJ: KernelCell = KernelCell::new(
        CellId::new("projection.split_probe"),
        CellFamily::PROJECTION,
        KernelFramework::Aot,
        "split projection probe",
        REQUIREMENTS,
    )
    .serves(Phases::of(&[Phase::Prefill]), &[NumericProfile::NVFP4])
    .allocates(ScratchFormula::ProjectionSplitPartials {
        splits: 4,
        element_bytes: 4,
    });

    let mut plan = ScratchPlan::default();
    let shape_a = ProjectionGeometry {
        rows: 32,
        outputs: 256,
        columns: 1024,
    };
    let shape_b = ProjectionGeometry {
        rows: 32,
        outputs: 512,
        columns: 1024,
    };
    plan.add_projection(&SPLIT_PROJ, shape_a)?;
    // Second projection with the same output width shares the buffer.
    plan.add_projection(&SPLIT_PROJ, shape_a)?;
    plan.add_projection(&SPLIT_PROJ, shape_b)?;
    // (4 * 32 * 256 * 4) + (4 * 32 * 512 * 4) = 131_072 + 262_144 = 393_216
    assert_eq!(
        plan.quote()?,
        ScratchQuote {
            fixed_bytes: 393_216,
            per_token_bytes: 0,
        }
    );
    assert_eq!(SPLIT_PROJ.scratch().quote_projection(shape_a)?, 131_072);
    assert_eq!(
        SPLIT_PROJ.scratch().quote(shape(8, 2, 128, 32))?,
        ScratchQuote::default()
    );
    assert!(
        SPLIT_PROJ
            .scratch()
            .quote_projection(ProjectionGeometry {
                rows: usize::MAX,
                outputs: 256,
                columns: 64,
            })
            .is_err()
    );
    Ok(())
}
