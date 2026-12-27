//! Compiler operation registrations and [`KernelCatalog`] provider for the Metal backend.
//!
//! Competing MSL implementations are declared in [`crate::catalog`] and selected through
//! compiler-bound `SelectionGroup`s rather than placeholder priority scores.
use crate::catalog::catalog;
use infer_core::{KernelId, Result};
use infer_ir::kernel_catalog::KernelCatalog;
use infer_ir::{BackendKind, CapabilityRequirements, DType, Operation, PrecisionPlan};
use infer_spi::{KernelProvider, KernelRegistration, SourceLocation};
use std::num::NonZeroU64;

/// First kernel id reserved for the Metal backend's registration table.
const KERNEL_ID_BASE: u64 = 2000;

pub struct MetalKernels;
impl KernelProvider for MetalKernels {
    fn catalog(&self) -> Result<Option<KernelCatalog>> {
        catalog().map(Some)
    }

    fn kernels(&self) -> Vec<KernelRegistration> {
        [
            Operation::TokenEmbedding,
            Operation::MatMul,
            Operation::RmsNorm,
            Operation::LayerNorm,
            Operation::Bias,
            Operation::Split,
            Operation::Rope,
            Operation::Attention,
            Operation::Convolution,
            Operation::LinearAttention,
            Operation::GatedNorm,
            Operation::UnitNorm,
            Operation::Silu,
            Operation::Sigmoid,
            Operation::GeluTanh,
            Operation::GeluErf,
            Operation::Multiply,
            Operation::Residual,
            Operation::LmHead,
            Operation::MoeRoute,
            Operation::ExpertMatMul,
            Operation::MoeCombine,
            Operation::StreamBroadcast,
            Operation::GroupedRmsNorm,
            Operation::StreamGateMean,
            Operation::StreamScatterAdd,
            Operation::PleEmbed,
            Operation::PleGate,
            Operation::DilatedConvolution,
            Operation::ShortConvolution,
            Operation::DepthMix,
            Operation::HeadClip,
            Operation::Softcap,
            Operation::SoftcapGlu,
            Operation::GatedUpdate,
            Operation::CausalConv1d,
            Operation::CausalConvTranspose1d,
            Operation::SnakeBeta,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, operation)| KernelRegistration {
            backend: BackendKind::Metal,
            id: KernelId::from_nonzero(
                NonZeroU64::MIN.saturating_add((KERNEL_ID_BASE + i as u64) - 1),
            ),
            operation,
            precision: PrecisionPlan::f32(),
            requirements: CapabilityRequirements {
                compute_dtypes: vec![DType::F32],
                ..Default::default()
            },
            max_shape_elements: usize::MAX,
            workspace_bytes: 0,
            source: SourceLocation {
                crate_name: "infer-backend-metal".into(),
                file: format!(
                    "crates/backend/metal/src/kernels/{}.metal",
                    family(operation)
                ),
                function: shader(operation).into(),
            },
        })
        .collect()
    }
}
/// The kernel family file under `src/kernels` that holds the operation's shader.
const fn family(op: Operation) -> &'static str {
    match op {
        Operation::TokenEmbedding
        | Operation::Split
        | Operation::Silu
        | Operation::Sigmoid
        | Operation::GeluTanh
        | Operation::GeluErf
        | Operation::Bias
        | Operation::Multiply
        | Operation::Residual
        | Operation::Softcap
        | Operation::SoftcapGlu
        | Operation::GatedUpdate => "elementwise",
        Operation::MatMul | Operation::LmHead => "linear",
        Operation::RmsNorm | Operation::LayerNorm | Operation::GatedNorm | Operation::UnitNorm => {
            "norm"
        }
        Operation::Rope | Operation::Attention => "attention",
        Operation::Convolution | Operation::LinearAttention | Operation::ShortConvolution => {
            "recurrent"
        }
        Operation::MoeRoute | Operation::ExpertMatMul | Operation::MoeCombine => "moe",
        Operation::DepthMix | Operation::HeadClip => "block_residual",
        Operation::CausalConv1d | Operation::CausalConvTranspose1d | Operation::SnakeBeta => {
            "vocoder"
        }
        _ => "stream_residual",
    }
}
pub const fn shader(op: Operation) -> &'static str {
    match op {
        Operation::TokenEmbedding => "embedding",
        Operation::MatMul | Operation::LmHead => "linear",
        Operation::RmsNorm => "norm",
        Operation::LayerNorm => "layer_norm",
        Operation::Bias => "bias_add",
        Operation::Split => "split",
        Operation::Rope => "rope",
        Operation::Attention => "attention",
        Operation::Convolution => "conv",
        Operation::LinearAttention => "delta",
        Operation::GatedNorm => "gated_norm",
        Operation::UnitNorm => "unit_norm",
        Operation::Silu | Operation::Sigmoid | Operation::GeluTanh | Operation::GeluErf => "unary",
        Operation::Multiply | Operation::Residual => "binary",
        Operation::MoeRoute => "moe_route",
        Operation::ExpertMatMul => "expert",
        Operation::MoeCombine => "moe_combine",
        Operation::StreamBroadcast => "stream_broadcast",
        Operation::GroupedRmsNorm => "grouped_rms_norm",
        Operation::StreamGateMean => "stream_gate_mean",
        Operation::StreamScatterAdd => "stream_scatter_add",
        Operation::PleEmbed => "ple_embed",
        Operation::PleGate => "ple_gate",
        Operation::DilatedConvolution => "dilated_conv",
        Operation::ShortConvolution => "short_conv",
        Operation::DepthMix => "depth_mix",
        Operation::HeadClip => "head_clip",
        Operation::Softcap => "softcap",
        Operation::SoftcapGlu => "softcap_glu",
        Operation::GatedUpdate => "gated_update",
        Operation::CausalConv1d => "causal_conv1d",
        Operation::CausalConvTranspose1d => "causal_conv_transpose1d",
        Operation::SnakeBeta => "snake_beta",
        _ => "unsupported",
    }
}
