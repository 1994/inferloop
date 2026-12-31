//! Every Metal MSL kernel implementation the backend can choose, declared once as a cell.
//!
//! Declaration order is the baseline preference within a family. Capability diagnostics, the
//! compatibility summary, compiler selection proofs, and dispatch provenance all evaluate these
//! declarations.
use infer_core::Result;
use infer_ir::kernel_catalog::{
    CellFamily, CellGeometry, CellId, CellRequirements, CellTarget, DimSet, KernelCatalog,
    KernelCell, KernelFramework, KernelSelectionStatus, MetalCellRequirements, NumericProfile,
    Phase, Phases,
};
use infer_ir::{KernelCompatibilityEntry, KvCacheEncoding};

/// Expected lanes per Apple GPU SIMD group.
pub const METAL_SIMD_WIDTH: u32 = 32;
/// Largest head dimension causal paged attention accepts on Metal.
pub const ATTENTION_MAX_HEAD_DIM: usize = 256;
/// Largest head dimension handled by the single-chunk GQA decode kernel.
pub const ATTENTION_GQA_MAX_HEAD_DIM: usize = 128;
/// Head widths compiled into the blocked prompt attention kernel.
pub const ATTENTION_BLOCK_DIMS: &[usize] = &[64, 128, 256];
/// Largest head dimension accepted by bidirectional encoder attention.
pub const BIDIR_ATTENTION_MAX_HEAD_DIM: usize = 512;

const PREFILL: Phases = Phases::of(&[Phase::Prefill]);
const DECODE_OR_PREFILL: Phases = Phases::of(&[Phase::Prefill, Phase::Decode]);
const ENCODE: Phases = Phases::of(&[Phase::Encoder]);

const F32: &[NumericProfile] = &[NumericProfile::F32];
const DENSE: &[NumericProfile] = &[
    NumericProfile::F32,
    NumericProfile::BF16,
    NumericProfile::FP16,
];
const BLOCK_QUANT: &[NumericProfile] = &[NumericProfile::GROUPED_INT, NumericProfile::MLX_AFFINE];
const KV_ENCODINGS: &[KvCacheEncoding] = &[KvCacheEncoding::F32, KvCacheEncoding::F16];

const fn metal(requirements: MetalCellRequirements) -> CellRequirements {
    CellRequirements::Metal(requirements)
}

/// Matrix-unit dense projection for multi-row prefill dispatches.
pub const PROJECTION_DENSE_MATRIX: KernelCell = KernelCell::new(
    CellId::new("projection.dense.simdgroup_matrix"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "linear_matrix (simdgroup_matrix)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH).with_simdgroup_matrix()),
)
.serves(PREFILL, DENSE);

/// Vectorized `float4` GEMV for aligned dense projections.
pub const PROJECTION_DENSE_VECTOR: KernelCell = KernelCell::new(
    CellId::new("projection.dense.vector"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "linear_vector (float4 GEMV)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, DENSE);

/// Scalar SIMD-row projection for unaligned dense rows.
pub const PROJECTION_DENSE_SCALAR: KernelCell = KernelCell::new(
    CellId::new("projection.dense.scalar"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "linear (scalar SIMD)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, DENSE);

/// Matrix-unit block-quantized projection for multi-row prefill dispatches.
pub const PROJECTION_BLOCKS_MATRIX: KernelCell = KernelCell::new(
    CellId::new("projection.blocks.simdgroup_matrix"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "linear_matrix_blocks (simdgroup_matrix)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH).with_simdgroup_matrix()),
)
.serves(PREFILL, BLOCK_QUANT);

/// SIMD GEMV for block-quantized projections (grouped integer and affine formats).
pub const PROJECTION_BLOCKS_VECTOR: KernelCell = KernelCell::new(
    CellId::new("projection.blocks.vector"),
    CellFamily::PROJECTION,
    KernelFramework::Msl,
    "linear_blocks (SIMD GEMV)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, BLOCK_QUANT);

/// Blocked matrix-unit prompt attention over compiled head widths.
pub const ATTENTION_PREFILL_BLOCKED: KernelCell = KernelCell::new(
    CellId::new("attention.prefill.blocked"),
    CellFamily::ATTENTION,
    KernelFramework::Msl,
    "attention_block (simdgroup_matrix)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH).with_simdgroup_matrix()),
)
.serves(PREFILL, F32)
.reads_kv(KV_ENCODINGS)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(ATTENTION_BLOCK_DIMS),
    ..CellGeometry::ANY
});

/// Matrix-unit decode attention of the query heads that share a KV head, over compiled widths.
pub const ATTENTION_SHARED_HEADS: KernelCell = KernelCell::new(
    CellId::new("attention.decode.shared_heads"),
    CellFamily::ATTENTION,
    KernelFramework::Msl,
    "attention_heads (simdgroup_matrix)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH).with_simdgroup_matrix()),
)
.serves(DECODE_OR_PREFILL, F32)
.reads_kv(KV_ENCODINGS)
.accepts(CellGeometry {
    head_dims: DimSet::OneOf(ATTENTION_BLOCK_DIMS),
    ..CellGeometry::ANY
});

/// Single-chunk vectorized GQA decode attention (`head_dim <= 128`).
pub const ATTENTION_GQA_VECTOR: KernelCell = KernelCell::new(
    CellId::new("attention.decode.gqa_vector"),
    CellFamily::ATTENTION,
    KernelFramework::Msl,
    "attention_gqa (vec4, head_dim <= 128)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, F32)
.reads_kv(KV_ENCODINGS)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(ATTENTION_GQA_MAX_HEAD_DIM),
    ..CellGeometry::ANY
});

/// Two-chunk vectorized GQA decode attention (`head_dim <= 256`).
pub const ATTENTION_GQA_WIDE: KernelCell = KernelCell::new(
    CellId::new("attention.decode.gqa_wide"),
    CellFamily::ATTENTION,
    KernelFramework::Msl,
    "attention_gqa_wide (vec4, head_dim <= 256)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, F32)
.reads_kv(KV_ENCODINGS)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(ATTENTION_MAX_HEAD_DIM),
    ..CellGeometry::ANY
});

/// General per-(row, query head) causal attention fallback.
pub const ATTENTION_PER_ROW: KernelCell = KernelCell::new(
    CellId::new("attention.per_row"),
    CellFamily::ATTENTION,
    KernelFramework::Msl,
    "attention_scalar (per-row fallback)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(DECODE_OR_PREFILL, F32)
.reads_kv(KV_ENCODINGS)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(ATTENTION_MAX_HEAD_DIM),
    ..CellGeometry::ANY
});

/// Matrix-unit dense projection for bidirectional encoder blocks.
pub const ENCODER_PROJECTION_MATRIX: KernelCell = KernelCell::new(
    CellId::new("encoder.projection.simdgroup_matrix"),
    CellFamily::ENCODER,
    KernelFramework::Msl,
    "linear_matrix (encoder simdgroup_matrix)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH).with_simdgroup_matrix()),
)
.serves(ENCODE, DENSE);

/// Vectorized GEMV projection for bidirectional encoder blocks.
pub const ENCODER_PROJECTION_VECTOR: KernelCell = KernelCell::new(
    CellId::new("encoder.projection.vector"),
    CellFamily::ENCODER,
    KernelFramework::Msl,
    "linear_vector (encoder GEMV)",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(ENCODE, DENSE);

/// Bidirectional encoder attention with online softmax over run windows.
pub const ENCODER_ATTENTION_BIDIR: KernelCell = KernelCell::new(
    CellId::new("encoder_attention.bidirectional"),
    CellFamily::ENCODER_ATTENTION,
    KernelFramework::Msl,
    "bidirectional_attention",
    metal(MetalCellRequirements::portable(METAL_SIMD_WIDTH)),
)
.serves(ENCODE, F32)
.accepts(CellGeometry {
    head_dims: DimSet::UpTo(BIDIR_ATTENTION_MAX_HEAD_DIM),
    ..CellGeometry::ANY
});

/// Every Metal cell in baseline preference order.
pub static CELLS: &[&KernelCell] = &[
    &PROJECTION_DENSE_MATRIX,
    &PROJECTION_DENSE_VECTOR,
    &PROJECTION_DENSE_SCALAR,
    &PROJECTION_BLOCKS_MATRIX,
    &PROJECTION_BLOCKS_VECTOR,
    &ATTENTION_PREFILL_BLOCKED,
    &ATTENTION_SHARED_HEADS,
    &ATTENTION_GQA_VECTOR,
    &ATTENTION_GQA_WIDE,
    &ATTENTION_PER_ROW,
    &ENCODER_PROJECTION_MATRIX,
    &ENCODER_PROJECTION_VECTOR,
    &ENCODER_ATTENTION_BIDIR,
];

/// The validated Metal kernel catalog.
///
/// # Errors
/// Fails only if a declaration above is malformed, which the catalog contract tests rule out.
pub fn catalog() -> Result<KernelCatalog> {
    KernelCatalog::new(CELLS.iter().copied())
}

/// Baseline resolution of every `(family, phase, profile)` point on `target`.
///
/// # Errors
/// Fails only if the catalog declarations are malformed.
pub fn kernel_selections(target: &CellTarget) -> Result<Vec<KernelSelectionStatus>> {
    Ok(catalog()?.selections(target))
}

/// Host compatibility summary for each Metal kernel family on `target`.
#[must_use]
pub fn compatibility_entries(target: &CellTarget) -> Vec<KernelCompatibilityEntry> {
    let rows: &[(&str, &str, &[&KernelCell])] = &[
        (
            "dense_gemm",
            "f32/bf16/fp16",
            &[
                &PROJECTION_DENSE_MATRIX,
                &PROJECTION_DENSE_VECTOR,
                &PROJECTION_DENSE_SCALAR,
            ],
        ),
        (
            "block_quant_gemm",
            "grouped-int/mlx-affine",
            &[&PROJECTION_BLOCKS_MATRIX, &PROJECTION_BLOCKS_VECTOR],
        ),
        (
            "attention_prefill",
            "f32/f16-kv",
            &[&ATTENTION_PREFILL_BLOCKED, &ATTENTION_PER_ROW],
        ),
        (
            "attention_decode",
            "f32/f16-kv",
            &[
                &ATTENTION_SHARED_HEADS,
                &ATTENTION_GQA_VECTOR,
                &ATTENTION_GQA_WIDE,
                &ATTENTION_PER_ROW,
            ],
        ),
        ("encoder_attention", "f32", &[&ENCODER_ATTENTION_BIDIR]),
    ];
    rows.iter()
        .map(|&(family, recipe, ranked)| {
            KernelCompatibilityEntry::from_cells(family, recipe, ranked, target)
        })
        .collect()
}
