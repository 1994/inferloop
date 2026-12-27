use super::*;
use infer_core::{OpId, TensorId};
use infer_ir::{
    AffineFormat, FusedRun, GateActivation, GatedProduct, GroupedIntFormat, RelativeBias,
    RouteScoring, SigmoidGatedNorm, SparseAttention, TensorNode, TensorOp, TensorSpec,
    TensorStorage, ValueHeadOrder,
};
use std::collections::BTreeMap;

const PAGES: PageGeometry = PageGeometry {
    page_tokens: 16,
    pool_pages: 8,
};

fn spec(id: u64, width: usize) -> Result<TensorSpec> {
    Ok(TensorSpec {
        id: TensorId::new(id)?,
        shape: vec![1, width],
        dtype: DType::F32,
        storage: TensorStorage::Activation,
    })
}

fn lowered_node(
    op: TensorOp,
    inputs: &[u64],
    outputs: &[(u64, usize)],
) -> Result<(TensorNode, BTreeMap<TensorId, TensorSpec>)> {
    let mut specs = BTreeMap::new();
    for (id, width) in outputs {
        let spec = spec(*id, *width)?;
        specs.insert(spec.id, spec);
    }
    Ok((
        TensorNode {
            id: OpId::new(1)?,
            layer: None,
            op,
            inputs: inputs
                .iter()
                .map(|id| TensorId::new(*id))
                .collect::<Result<_>>()?,
            outputs: outputs
                .iter()
                .map(|(id, _)| TensorId::new(*id))
                .collect::<Result<_>>()?,
            states: vec![],
        },
        specs,
    ))
}

#[test]
fn committed_header_matches_the_rust_definitions() {
    assert_eq!(
        include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/include/infer_abi.h")),
        header(),
        "regenerate with `cargo run -q -p infer-kernel-api --example abi_header > crates/backend/kernel-api/include/infer_abi.h`"
    );
}

#[test]
fn committed_codebooks_match_the_rust_tables() {
    assert_eq!(
        CODEBOOK_HEADER,
        codebook_header(),
        "regenerate with `cargo run -q -p infer-kernel-api --example codebook_header > crates/backend/kernel-api/include/infer_codebooks.h`"
    );
}

#[test]
fn parameter_blocks_have_no_padding() {
    assert_eq!(size_of::<RowSpan>(), RowSpan::WORDS * size_of::<u32>());
    assert_eq!(
        size_of::<AttentionArgs>(),
        AttentionArgs::WORDS * size_of::<u32>()
    );
    assert_eq!(size_of::<DeltaArgs>(), DeltaArgs::WORDS * size_of::<u32>());
    assert_eq!(size_of::<NormArgs>(), NormArgs::WORDS * size_of::<u32>());
}

#[test]
fn words_follow_declaration_order_and_keep_float_bits() {
    let norm = NormArgs {
        width: 8,
        head_dim: 4,
        epsilon: 1e-6,
        offset: 1.0,
        encodings: 3,
    };
    assert_eq!(norm.words(), [8, 4, 1e-6f32.to_bits(), 1.0f32.to_bits(), 3]);
}

#[test]
fn packed_encodings_unpack_per_slot() -> Result<()> {
    let mixes = [
        vec![
            StorageEncoding::F16,
            StorageEncoding::F32,
            StorageEncoding::Bf16,
        ],
        vec![
            StorageEncoding::F32,
            StorageEncoding::Grouped(GroupedIntFormat::Q6K),
            StorageEncoding::Grouped(GroupedIntFormat::Q4_0),
            StorageEncoding::Affine(AffineFormat::new(8, 128)?),
            StorageEncoding::Affine(AffineFormat::new(4, 32)?),
        ],
    ];
    for slots in mixes {
        let word = StorageEncoding::pack(&slots)?;
        for (slot, encoding) in slots.iter().enumerate() {
            assert_eq!(StorageEncoding::unpack(word, slot)?, *encoding);
        }
    }
    assert!(StorageEncoding::unpack(0, INPUT_SLOTS).is_err());
    assert!(StorageEncoding::pack(&[StorageEncoding::F32; INPUT_SLOTS + 1]).is_err());
    Ok(())
}

#[test]
fn split_outputs_take_consecutive_offsets_within_each_head_group() -> Result<()> {
    let (node, specs) = lowered_node(
        TensorOp::Split {
            widths: vec![4, 4, 2],
            heads: 2,
        },
        &[1],
        &[(2, 8), (3, 8), (4, 4)],
    )?;
    let NodeArgs::Split(parts) = NodeArgs::lower(&node, &specs, &[StorageEncoding::F32], PAGES)?
    else {
        panic!("split lowers to split blocks");
    };
    let offsets: Vec<_> = parts
        .iter()
        .map(|p| (p.offset, p.part_width, p.width))
        .collect();
    assert_eq!(offsets, [(0, 4, 8), (4, 4, 8), (8, 2, 4)]);
    assert!(parts.iter().all(|p| p.source_width == 10));
    Ok(())
}

#[test]
fn attention_appends_one_kv_row_of_all_kv_heads() -> Result<()> {
    let (node, specs) = lowered_node(
        TensorOp::Attention {
            query_heads: 8,
            kv_heads: 2,
            head_dim: 16,
            window: Some(32),
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        },
        &[1, 2, 3],
        &[(4, 128)],
    )?;
    let NodeArgs::Attention { append, attention } =
        NodeArgs::lower(&node, &specs, &[StorageEncoding::F32; 3], PAGES)?
    else {
        panic!("attention lowers to append + attention");
    };
    assert_eq!(append.kv_width, 32);
    assert_eq!((append.page_tokens, append.pool_pages), (16, 8));
    assert_eq!((attention.width, attention.window), (128, 32));
    Ok(())
}

#[test]
fn delta_reads_key_heads_in_the_declared_value_order() -> Result<()> {
    let (node, specs) = lowered_node(
        TensorOp::Delta {
            key_heads: 2,
            value_heads: 6,
            key_dim: 4,
            value_dim: 4,
            value_order: ValueHeadOrder::default(),
        },
        &[1],
        &[(2, 24)],
    )?;
    let NodeArgs::Delta(delta) = NodeArgs::lower(&node, &specs, &[StorageEncoding::F32], PAGES)?
    else {
        panic!("delta lowers to delta");
    };
    assert_eq!(
        delta.key_run as usize,
        ValueHeadOrder::default().key_run(2, 6)
    );
    Ok(())
}

#[test]
fn a_grouped_projection_weight_lowers_and_keeps_its_format() -> Result<()> {
    let (node, mut specs) = lowered_node(TensorOp::Linear, &[1, 2], &[(3, 8)])?;
    let input = spec(1, 256)?;
    specs.insert(input.id, input);
    let grouped = StorageEncoding::Grouped(GroupedIntFormat::Q8_0);
    let NodeArgs::Linear(linear) =
        NodeArgs::lower(&node, &specs, &[StorageEncoding::F32, grouped], PAGES)?
    else {
        panic!("linear lowers to linear");
    };
    assert_eq!(StorageEncoding::unpack(linear.encodings, 1)?, grouped);
    // Activations are never grouped: the projection's matrix is its second input.
    assert!(NodeArgs::lower(&node, &specs, &[grouped, StorageEncoding::F32], PAGES).is_err());
    Ok(())
}

#[test]
fn storage_encodings_follow_input_order() -> Result<()> {
    let (node, specs) = lowered_node(TensorOp::Linear, &[1, 2], &[(3, 8)])?;
    let mut specs = specs;
    let input = spec(1, 16)?;
    specs.insert(input.id, input);
    let NodeArgs::Linear(linear) = NodeArgs::lower(
        &node,
        &specs,
        &[StorageEncoding::F32, StorageEncoding::Bf16],
        PAGES,
    )?
    else {
        panic!("linear lowers to linear");
    };
    assert_eq!((linear.inputs, linear.outputs), (16, 8));
    assert_eq!(
        linear.encodings >> ENCODING_BITS & ENCODING_MASK,
        StorageEncoding::Bf16.code()
    );
    Ok(())
}

#[test]
fn operators_without_a_dense_abi_and_quantized_storage_are_rejected() -> Result<()> {
    let bidir_with_sinks = TensorOp::Attention {
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        window: None,
        bias: None,
        sinks: true,
        bidirectional: true,
        scale: None,
        sparse: None,
    };
    let (node, specs) = lowered_node(bidir_with_sinks, &[1, 2, 3, 4], &[(5, 64)])?;
    assert!(NodeArgs::lower(&node, &specs, &[StorageEncoding::F32; 4], PAGES).is_err());
    assert!(StorageEncoding::from_dtype(DType::Fp8E4M3).is_err());
    let grouped = StorageEncoding::Grouped(GroupedIntFormat::Q4K);
    let (node, specs) = lowered_node(TensorOp::Silu, &[1], &[(2, 8)])?;
    assert!(NodeArgs::lower(&node, &specs, &[grouped], PAGES).is_err());
    Ok(())
}

#[test]
fn subtract_concat_media_feature_and_unencoded_lowering_carry_expected_scalars() -> Result<()> {
    let (sub_node, sub_specs) = lowered_node(TensorOp::Subtract, &[1, 2], &[(3, 16)])?;
    let NodeArgs::Binary(sub) = NodeArgs::lower_unencoded(&sub_node, &sub_specs, PAGES)? else {
        panic!("subtract lowers to BinaryArgs");
    };
    assert_eq!(
        (sub.width, sub.function),
        (16, BinaryFunction::Subtract.code())
    );

    let (cat_node, cat_specs) = lowered_node(TensorOp::Concat, &[1, 2], &[(3, 32)])?;
    let NodeArgs::Concat(cat) = NodeArgs::lower_unencoded(&cat_node, &cat_specs, PAGES)? else {
        panic!("concat lowers to ConcatArgs");
    };
    assert_eq!(cat.width, 32);

    let (media_node, media_specs) =
        lowered_node(TensorOp::MediaFeature { index: 2 }, &[1], &[(2, 64)])?;
    let NodeArgs::MediaFeature(media) =
        NodeArgs::lower_unencoded(&media_node, &media_specs, PAGES)?
    else {
        panic!("media feature lowers to MediaFeatureArgs");
    };
    assert_eq!((media.width, media.active, media.index), (64, 0, 2));

    // ExpertLinear with many expert matrices and DepthMix with > INPUT_SLOTS sources both lower
    // cleanly without requiring per-slot StorageEncoding arrays.
    let (expert_node, expert_specs) = lowered_node(
        TensorOp::ExpertLinear {
            experts: 8,
            active: 2,
            input: 16,
            output: 32,
            routed_input: true,
        },
        &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        &[(11, 64)],
    )?;
    let NodeArgs::ExpertLinear(expert) =
        NodeArgs::lower_unencoded(&expert_node, &expert_specs, PAGES)?
    else {
        panic!("expert linear lowers to ExpertLinearArgs");
    };
    assert_eq!(
        (
            expert.inputs,
            expert.outputs,
            expert.experts,
            expert.active,
            expert.routed
        ),
        (16, 32, 8, 2, 1)
    );

    let (mix_node, mix_specs) = lowered_node(
        TensorOp::DepthMix {
            queries: 2,
            hidden: 16,
            epsilon: 1e-5,
        },
        &[1, 2, 3, 4, 5, 6, 7, 8],
        &[(9, 16), (10, 16)],
    )?;
    let NodeArgs::DepthMix(parts) = NodeArgs::lower_unencoded(&mix_node, &mix_specs, PAGES)? else {
        panic!("depth mix lowers to DepthMixArgs");
    };
    assert_eq!(parts.len(), 2);
    assert_eq!(
        (parts[0].hidden, parts[0].sources, parts[0].query),
        (16, 7, 0)
    );
    assert_eq!(
        (parts[1].hidden, parts[1].sources, parts[1].query),
        (16, 7, 1)
    );
    Ok(())
}

#[test]
fn an_expert_projection_binds_activation_routes_and_one_bank() -> Result<()> {
    let op = TensorOp::ExpertLinear {
        experts: 4,
        active: 2,
        input: 8,
        output: 6,
        routed_input: true,
    };
    let (node, specs) = lowered_node(op, &[1, 2, 3, 4, 5, 6], &[(7, 12)])?;
    let bank = StorageEncoding::Grouped(GroupedIntFormat::Q8_0);
    let bound = [StorageEncoding::F32, StorageEncoding::F32, bank];
    let NodeArgs::ExpertLinear(args) = NodeArgs::lower(&node, &specs, &bound, PAGES)? else {
        panic!("expert projection lowers to its own block");
    };
    assert_eq!(
        (
            args.inputs,
            args.outputs,
            args.experts,
            args.active,
            args.routed
        ),
        (8, 6, 4, 2, 1)
    );
    assert_eq!(
        StorageEncoding::unpack(args.encodings, EXPERT_BANK_SLOT)?,
        bank
    );
    // One storage entry per expert matrix is not a bound layout.
    assert!(NodeArgs::lower(&node, &specs, &[StorageEncoding::F32; 6][..5], PAGES).is_err());
    Ok(())
}

#[test]
fn causal_attention_carries_its_relative_bias_and_sinks() -> Result<()> {
    let attention = |bias, sinks, bidirectional| TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 16,
        window: Some(4),
        bias,
        sinks,
        bidirectional,
        scale: None,
        sparse: None,
    };
    let bias = Some(RelativeBias { rank: 3, extent: 6 });
    let bound = [
        StorageEncoding::F32,
        StorageEncoding::F32,
        StorageEncoding::F32,
        StorageEncoding::F32,
        StorageEncoding::Bf16,
        StorageEncoding::F32,
    ];
    let (node, specs) = lowered_node(
        attention(bias, true, false),
        &[1, 2, 3, 5, 6, 7],
        &[(4, 128)],
    )?;
    let NodeArgs::Attention {
        attention: args, ..
    } = NodeArgs::lower(&node, &specs, &bound, PAGES)?
    else {
        panic!("causal attention lowers to the paged attention blocks");
    };
    assert_eq!((args.rank, args.extent, args.sinks), (3, 6, 1));
    assert_eq!(args.encodings, StorageEncoding::pack(&bound)?);
    let (node, specs) = lowered_node(attention(None, false, false), &[1, 2, 3], &[(4, 128)])?;
    let NodeArgs::Attention {
        attention: args, ..
    } = NodeArgs::lower(&node, &specs, &[StorageEncoding::F32; 3], PAGES)?
    else {
        panic!("causal attention lowers to the paged attention blocks");
    };
    assert_eq!((args.rank, args.sinks), (0, 0));
    let (node, specs) = lowered_node(attention(None, true, true), &[1, 2, 3, 7], &[(4, 128)])?;
    assert!(NodeArgs::lower(&node, &specs, &[StorageEncoding::F32; 4], PAGES).is_err());
    let sparse_bidir = TensorOp::Attention {
        query_heads: 8,
        kv_heads: 2,
        head_dim: 16,
        window: None,
        bias: None,
        sinks: false,
        bidirectional: true,
        scale: None,
        sparse: Some(SparseAttention {
            query_heads: 4,
            kv_heads: 1,
            head_dim: 16,
            compress_ratio: 4,
            budget: 16,
            rotary_dim: 16,
            rope_theta: 10_000.0,
            norm_epsilon: 1e-6,
            norm_offset: 0.0,
        }),
    };
    let (node, specs) = lowered_node(sparse_bidir, &[1, 2, 3], &[(4, 128)])?;
    assert!(NodeArgs::lower_unencoded(&node, &specs, PAGES).is_err());
    Ok(())
}

#[test]
fn sigmoid_routing_lowers_its_scale_and_bias_storage() -> Result<()> {
    let op = TensorOp::MoeRoute {
        experts: 8,
        active: 2,
        normalize: true,
        scoring: RouteScoring::Sigmoid { scale: 2.5 },
    };
    let (node, specs) = lowered_node(op, &[1, 2], &[(3, 4)])?;
    let bound = [StorageEncoding::F32, StorageEncoding::Bf16];
    let NodeArgs::MoeRoute(args) = NodeArgs::lower(&node, &specs, &bound, PAGES)? else {
        panic!("routing lowers to its own block");
    };
    assert_eq!((args.sigmoid, args.scale, args.normalize), (1, 2.5, 1));
    assert_eq!(args.encodings, StorageEncoding::pack(&bound)?);
    Ok(())
}

#[test]
fn fused_runs_lower_to_one_gated_kernel_block() -> Result<()> {
    let id = TensorId::new;
    let specs = BTreeMap::from([(id(4)?, spec(4, 8)?)]);
    let product = FusedRun::GatedProduct(GatedProduct {
        activation: GateActivation::Sigmoid,
        gate: id(1)?,
        value: id(2)?,
        output: id(4)?,
    });
    let dense = [StorageEncoding::F32, StorageEncoding::Bf16];
    let NodeArgs::GatedProduct(args) = NodeArgs::lower_fused(&product, &specs, &dense)? else {
        panic!("a gated product lowers to its own block");
    };
    assert_eq!(
        (args.width, args.activation),
        (8, UnaryFunction::Sigmoid.code())
    );

    let norm = FusedRun::SigmoidGatedNorm(SigmoidGatedNorm {
        input: id(1)?,
        weight: id(3)?,
        gate: id(2)?,
        output: id(4)?,
        head_dim: 4,
        epsilon: 1e-6,
    });
    let bound = [
        StorageEncoding::F32,
        StorageEncoding::F32,
        StorageEncoding::Bf16,
    ];
    let NodeArgs::GatedNorm(args) = NodeArgs::lower_fused(&norm, &specs, &bound)? else {
        panic!("a sigmoid-gated norm lowers to the gated-norm block");
    };
    assert_eq!(
        (args.width, args.head_dim, args.gate),
        (8, 4, UnaryFunction::Sigmoid.code())
    );
    assert_eq!(args.encodings, StorageEncoding::pack(&bound)?);
    let grouped = [
        StorageEncoding::F32,
        StorageEncoding::F32,
        StorageEncoding::Grouped(GroupedIntFormat::Q8_0),
    ];
    assert!(NodeArgs::lower_fused(&norm, &specs, &grouped).is_err());
    Ok(())
}
