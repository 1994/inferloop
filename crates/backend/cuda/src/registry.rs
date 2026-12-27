//! Compiler operation registrations for the CUDA resident graph dispatcher.
//!
//! Each registration names the lowering entrypoint for its operation; competing implementations
//! within an operator family are declared as cells in [`catalog`] and selected via compiler-bound
//! `SelectionGroup`s rather than placeholder priority scores. Shapes no cell records are refused
//! when the model loads (`resident::require_kernel_geometry`), after narrow heads are padded.
use infer_core::{KernelId, Result};
use infer_cuda_kernels::contract::catalog::catalog;
use infer_ir::kernel_catalog::KernelCatalog;
use infer_ir::{BackendKind, CapabilityRequirements, DType, Operation, PrecisionPlan};
use infer_spi::{KernelProvider, KernelRegistration, SourceLocation};
use std::num::NonZeroU64;

/// First kernel id assigned to this provider's operation registrations.
const KERNEL_ID_BASE: u64 = 3000;

pub struct CudaKernels;
impl KernelProvider for CudaKernels {
    fn catalog(&self) -> Result<Option<KernelCatalog>> {
        catalog().map(Some)
    }

    fn kernels(&self) -> Vec<KernelRegistration> {
        [
            Operation::TokenEmbedding,
            Operation::MatMul,
            Operation::RmsNorm,
            Operation::Split,
            Operation::Rope,
            Operation::Attention,
            Operation::Convolution,
            Operation::LinearAttention,
            Operation::GatedNorm,
            Operation::MoeRoute,
            Operation::ExpertMatMul,
            Operation::MoeCombine,
            Operation::ShortConvolution,
            Operation::DepthMix,
            Operation::HeadClip,
            Operation::UnitNorm,
            Operation::Softcap,
            Operation::Concat,
            Operation::Subtract,
            Operation::Silu,
            Operation::Sigmoid,
            Operation::GeluTanh,
            Operation::GeluErf,
            Operation::LayerNorm,
            Operation::Bias,
            Operation::Multiply,
            Operation::Residual,
            Operation::LmHead,
            Operation::GatedUpdate,
            Operation::SoftcapGlu,
            Operation::StreamBroadcast,
            Operation::GroupedRmsNorm,
            Operation::StreamGateMean,
            Operation::StreamScatterAdd,
            Operation::PleEmbed,
            Operation::PleGate,
            Operation::DilatedConvolution,
            Operation::CausalConv1d,
            Operation::CausalConvTranspose1d,
            Operation::SnakeBeta,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, operation)| KernelRegistration {
            backend: BackendKind::Cuda,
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
            source: {
                let (file, function) = lowering(operation);
                SourceLocation {
                    crate_name: "infer-backend-cuda".into(),
                    file: format!("crates/backend/cuda/src/resident/{file}"),
                    function: function.into(),
                }
            },
        })
        .collect()
    }
}

/// The module and function that lower `operation` into recorded kernels.
const fn lowering(operation: Operation) -> (&'static str, &'static str) {
    match operation {
        Operation::MatMul | Operation::LmHead => {
            ("projection_lowering.rs", "projection_lowering::lower")
        }
        Operation::RmsNorm | Operation::GatedNorm => ("norm_lowering.rs", "norm_lowering::layout"),
        Operation::Attention => ("attention_lowering.rs", "attention_lowering::lower"),
        Operation::Convolution | Operation::LinearAttention => {
            ("recurrent_lowering.rs", "recurrent_lowering::lower")
        }
        Operation::Rope => ("capture/rope.rs", "Capture::record_rope"),
        Operation::MoeRoute | Operation::ExpertMatMul | Operation::MoeCombine => {
            ("moe.rs", "Capture::record_moe")
        }
        Operation::TokenEmbedding => ("capture.rs", "Capture::embedding"),
        Operation::GeluErf | Operation::LayerNorm | Operation::Bias => {
            ("encoder/graph.rs", "EncoderGraph::run")
        }
        Operation::Split => ("capture.rs", "Capture::record_split"),
        Operation::Silu
        | Operation::Sigmoid
        | Operation::GeluTanh
        | Operation::Multiply
        | Operation::Residual
        | Operation::Pool
        | Operation::Rank
        | Operation::Decision => ("capture.rs", "Capture::operation"),
        Operation::ShortConvolution
        | Operation::DepthMix
        | Operation::HeadClip
        | Operation::UnitNorm
        | Operation::Softcap
        | Operation::Concat
        | Operation::Subtract
        | Operation::GatedUpdate
        | Operation::SoftcapGlu => (
            "capture/block_residual.rs",
            "Capture::record_block_residual",
        ),
        Operation::StreamBroadcast
        | Operation::GroupedRmsNorm
        | Operation::StreamGateMean
        | Operation::StreamScatterAdd => (
            "capture/stream_residual.rs",
            "Capture::record_stream_residual",
        ),
        Operation::PleEmbed | Operation::PleGate | Operation::DilatedConvolution => {
            ("capture/ple.rs", "Capture::record_ple")
        }
        Operation::CausalConv1d | Operation::CausalConvTranspose1d | Operation::SnakeBeta => {
            ("vocoder/stream.rs", "CudaVocoder::decode_chunk")
        }
    }
}
