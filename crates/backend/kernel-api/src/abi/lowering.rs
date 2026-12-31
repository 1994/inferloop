//! Lowering one dataflow node to its kernel parameter blocks.
use super::{
    AttentionArgs, BiasArgs, BidirectionalAttentionArgs, BinaryArgs, BinaryFunction,
    CausalConv1dArgs, CausalConvTranspose1dArgs, ConcatArgs, ConvArgs, DeltaArgs, DepthMixArgs,
    DilatedConvArgs, EmbeddingArgs, ExpertLinearArgs, GatedNormArgs, GatedProductArgs,
    GatedUpdateArgs, GroupedRmsNormArgs, HeadClipArgs, KvAppendArgs, LayerNormArgs, LinearArgs,
    MediaFeatureArgs, MoeCombineArgs, MoeRouteArgs, NormArgs, PleEmbedArgs, PleGateArgs, RopeArgs,
    ScaleArgs, ScaleConstArgs, ShortConvArgs, SnakeBetaArgs, SoftcapArgs, SoftcapGluArgs,
    SplitArgs, StorageEncoding, StreamBroadcastArgs, StreamGateMeanArgs, StreamScatterAddArgs,
    UnaryArgs, UnaryFunction, UnitNormArgs,
};

/// The bound slot of an expert projection's bank (after the activation and the routes).
pub const EXPERT_BANK_SLOT: usize = 2;
/// The slot a backend binds an expert bank's per-expert output scales to (`ExpertLinearArgs::scaled`).
pub const EXPERT_SCALE_SLOT: usize = EXPERT_BANK_SLOT + 1;
use infer_core::{Error, Result, TensorId};
use infer_ir::{
    FusedRun, GateActivation, RouteScoring, TensorNode, TensorOp, TensorSpec, TensorStorage,
};
use std::collections::BTreeMap;

/// Paged KV pool geometry an attention node addresses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageGeometry {
    /// Token rows per page.
    pub page_tokens: usize,
    /// Pages in the pool.
    pub pool_pages: usize,
}

/// The parameter blocks one dataflow node dispatches, in dispatch order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NodeArgs {
    Embedding(EmbeddingArgs),
    Linear(LinearArgs),
    Norm(NormArgs),
    LayerNorm(LayerNormArgs),
    Bias(BiasArgs),
    MediaFeature(MediaFeatureArgs),
    /// One block per output, in output order.
    Split(Box<[SplitArgs]>),
    Rope(RopeArgs),
    /// The append of this chunk's keys and values precedes attention over the pool.
    Attention {
        append: KvAppendArgs,
        attention: AttentionArgs,
    },
    Conv(ConvArgs),
    Delta(DeltaArgs),
    GatedNorm(GatedNormArgs),
    Unary(UnaryArgs),
    Binary(BinaryArgs),
    Concat(ConcatArgs),
    /// A fused [`infer_ir::GatedProduct`] run.
    GatedProduct(GatedProductArgs),
    MoeRoute(MoeRouteArgs),
    /// Binds three slots: activation, routes, expert bank.
    ExpertLinear(ExpertLinearArgs),
    MoeCombine(MoeCombineArgs),
    Scale(ScaleArgs),
    ScaleConst(ScaleConstArgs),
    UnitNorm(UnitNormArgs),
    BidirectionalAttention(BidirectionalAttentionArgs),
    StreamBroadcast(StreamBroadcastArgs),
    GroupedRmsNorm(GroupedRmsNormArgs),
    StreamGateMean(StreamGateMeanArgs),
    StreamScatterAdd(StreamScatterAddArgs),
    PleEmbed(PleEmbedArgs),
    PleGate(PleGateArgs),
    DilatedConv(DilatedConvArgs),
    CausalConv1d(CausalConv1dArgs),
    CausalConvTranspose1d(CausalConvTranspose1dArgs),
    SnakeBeta(SnakeBetaArgs),
    ShortConv(ShortConvArgs),
    /// One block per query, in output order. Binds the query weights and the address table of
    /// the sources.
    DepthMix(Box<[DepthMixArgs]>),
    HeadClip(HeadClipArgs),
    Softcap(SoftcapArgs),
    SoftcapGlu(SoftcapGluArgs),
    GatedUpdate(GatedUpdateArgs),
}

fn word(value: usize) -> Result<u32> {
    u32::try_from(value).map_err(|_| Error::unsupported("shape exceeds the 32-bit kernel ABI"))
}

fn elements(specs: &BTreeMap<TensorId, TensorSpec>, id: Option<&TensorId>) -> Result<u32> {
    let spec = id
        .and_then(|id| specs.get(id))
        .ok_or_else(|| Error::invariant("dataflow node tensor has no spec"))?;
    word(spec.elements()?)
}

impl NodeArgs {
    /// Lowers `node` to the parameter blocks its kernels read.
    ///
    /// `specs` gives every tensor's per-token shape, `storage` the stored encoding of each bound
    /// input slot in order, and `pages` the KV pool an attention node addresses. An expert
    /// projection binds three slots (activation, routes, expert bank), so its `storage` has three
    /// entries whatever its expert count.
    ///
    /// # Errors
    /// Returns an unsupported error for operators without a dense kernel ABI, grouped storage in
    /// an input no matrix kernel reads, and shapes beyond 32 bits; an invariant error for
    /// missing specs.
    pub fn lower(
        node: &TensorNode,
        specs: &BTreeMap<TensorId, TensorSpec>,
        storage: &[StorageEncoding],
        pages: PageGeometry,
    ) -> Result<Self> {
        let encodings = matrix_encodings(&node.op, storage)?;
        let width = elements(specs, node.outputs.first())?;
        Ok(match &node.op {
            TensorOp::Embedding => Self::Embedding(EmbeddingArgs { width, encodings }),
            TensorOp::Linear => Self::Linear(LinearArgs {
                inputs: elements(specs, node.inputs.first())?,
                outputs: width,
                encodings,
            }),
            TensorOp::Norm {
                epsilon,
                offset,
                head_dim,
            } => Self::Norm(NormArgs {
                width,
                head_dim: word(*head_dim)?,
                epsilon: *epsilon,
                offset: *offset,
                encodings,
            }),
            TensorOp::Split { widths, .. } => Self::split(node, specs, widths)?,
            TensorOp::Rope {
                head_dim,
                rotary_dim,
                theta,
                ..
            } => Self::Rope(RopeArgs {
                width,
                head_dim: word(*head_dim)?,
                rotary_dim: word(*rotary_dim)?,
                theta: narrow(*theta),
            }),
            TensorOp::Attention { .. } => Self::attention_op(&node.op, width, encodings, pages)?,
            TensorOp::Conv { channels, kernel } => Self::Conv(ConvArgs {
                channels: word(*channels)?,
                taps: word(*kernel)?,
                encodings,
            }),
            TensorOp::Delta { .. } => Self::delta(&node.op, width, encodings)?,
            TensorOp::GatedNorm { head_dim, epsilon } => Self::GatedNorm(GatedNormArgs {
                width,
                head_dim: word(*head_dim)?,
                epsilon: *epsilon,
                encodings,
                gate: UnaryFunction::Silu.code(),
            }),
            TensorOp::Silu => Self::unary(width, UnaryFunction::Silu),
            TensorOp::GeluTanh => Self::unary(width, UnaryFunction::GeluTanh),
            TensorOp::GeluErf => Self::unary(width, UnaryFunction::GeluErf),
            TensorOp::Sigmoid => Self::unary(width, UnaryFunction::Sigmoid),
            TensorOp::LayerNorm { epsilon } => Self::LayerNorm(LayerNormArgs {
                width,
                epsilon: *epsilon,
                encodings,
            }),
            TensorOp::Bias => Self::Bias(BiasArgs { width, encodings }),
            TensorOp::MediaFeature { index } => Self::MediaFeature(MediaFeatureArgs {
                width,
                active: 0,
                index: word(*index)?,
            }),
            TensorOp::ScaleConst { scale } => Self::ScaleConst(ScaleConstArgs {
                width,
                scale: *scale,
            }),
            TensorOp::UnitNorm { head_dim, epsilon } => Self::UnitNorm(UnitNormArgs {
                width,
                head_dim: word(*head_dim)?,
                epsilon: *epsilon,
                sources: word(node.inputs.len())?,
            }),
            TensorOp::Add => Self::binary(width, BinaryFunction::Add),
            TensorOp::Multiply => Self::binary(width, BinaryFunction::Multiply),
            TensorOp::Subtract => Self::binary(width, BinaryFunction::Subtract),
            TensorOp::Concat => Self::Concat(ConcatArgs { width }),
            TensorOp::Scale => Self::scale(node, specs, width, encodings),
            TensorOp::MoeRoute { .. }
            | TensorOp::ExpertLinear { .. }
            | TensorOp::MoeCombine { .. } => Self::moe(&node.op, encodings, storage.len())?,
            TensorOp::StreamBroadcast { .. }
            | TensorOp::GroupedRmsNorm { .. }
            | TensorOp::StreamGateMean { .. }
            | TensorOp::StreamScatterAdd { .. }
            | TensorOp::PleEmbed { .. }
            | TensorOp::PleGate { .. }
            | TensorOp::DilatedConv { .. } => Self::stream_and_ple(node, specs, width, encodings)?,
            TensorOp::CausalConv1d { .. }
            | TensorOp::CausalConvTranspose1d { .. }
            | TensorOp::SnakeBeta { .. } => Self::vocoder(node, encodings)?,
            TensorOp::ShortConv { .. }
            | TensorOp::DepthMix { .. }
            | TensorOp::HeadClip { .. }
            | TensorOp::Softcap { .. }
            | TensorOp::GatedUpdate
            | TensorOp::SoftcapGlu { .. } => Self::block_residual(node, width, encodings)?,
        })
    }

    /// Lowers `node`'s scalar and shape arguments with default (`F32`) storage encodings.
    ///
    /// Backends that track weight storage formats outside [`StorageEncoding`] call this to extract
    /// every operator's validated scalar and shape parameters through the shared ABI lowering.
    ///
    /// # Errors
    /// Returns the same shape, binding, and unsupported-operator errors as [`Self::lower`].
    pub fn lower_unencoded(
        node: &TensorNode,
        specs: &BTreeMap<TensorId, TensorSpec>,
        pages: PageGeometry,
    ) -> Result<Self> {
        let storage: &[StorageEncoding] = match node.op {
            TensorOp::ExpertLinear { .. } => &[StorageEncoding::F32; EXPERT_BANK_SLOT + 1],
            _ => &[],
        };
        Self::lower(node, specs, storage, pages)
    }

    fn delta(op: &TensorOp, width: u32, encodings: u32) -> Result<Self> {
        let TensorOp::Delta {
            key_heads,
            value_heads,
            key_dim,
            value_dim,
            value_order,
        } = op
        else {
            return Err(Error::invariant("delta lowering mismatch"));
        };
        Ok(Self::Delta(DeltaArgs {
            width,
            key_heads: word(*key_heads)?,
            value_heads: word(*value_heads)?,
            key_dim: word(*key_dim)?,
            value_dim: word(*value_dim)?,
            key_run: word(value_order.key_run(*key_heads, *value_heads))?,
            encodings,
        }))
    }

    /// Lowers causal streaming audio vocoder operators.
    fn vocoder(node: &TensorNode, encodings: u32) -> Result<Self> {
        Ok(match &node.op {
            TensorOp::CausalConv1d {
                in_channels,
                out_channels,
                kernel,
                dilation,
                groups,
            } => Self::CausalConv1d(CausalConv1dArgs {
                frames: 1,
                in_channels: word(*in_channels)?,
                out_channels: word(*out_channels)?,
                taps: word(*kernel)?,
                dilation: word(*dilation)?,
                groups: word(*groups)?,
                has_bias: u32::from(node.inputs.len() > 2),
                encodings,
            }),
            TensorOp::CausalConvTranspose1d {
                in_channels,
                out_channels,
                kernel,
                stride,
            } => Self::CausalConvTranspose1d(CausalConvTranspose1dArgs {
                frames: 1,
                in_channels: word(*in_channels)?,
                out_channels: word(*out_channels)?,
                taps: word(*kernel)?,
                stride: word(*stride)?,
                has_prev: 0,
                has_bias: u32::from(node.inputs.len() > 2),
                encodings,
            }),
            TensorOp::SnakeBeta { channels, eps } => Self::SnakeBeta(SnakeBetaArgs {
                frames: 1,
                channels: word(*channels)?,
                eps: *eps,
                encodings,
            }),
            _ => return Err(Error::invariant("vocoder lowering mismatch")),
        })
    }

    /// Lowers multi-stream residual and Engram/PLE operators.
    fn stream_and_ple(
        node: &TensorNode,
        specs: &BTreeMap<TensorId, TensorSpec>,
        width: u32,
        encodings: u32,
    ) -> Result<Self> {
        Ok(match &node.op {
            TensorOp::StreamBroadcast { streams } => Self::StreamBroadcast(StreamBroadcastArgs {
                hidden: elements(specs, node.inputs.first())?,
                streams: word(*streams)?,
            }),
            TensorOp::GroupedRmsNorm {
                streams,
                head_dim,
                epsilon,
                ..
            } => Self::GroupedRmsNorm(GroupedRmsNormArgs {
                streams: word(*streams)?,
                head_dim: word(*head_dim)?,
                epsilon: *epsilon,
                encodings,
            }),
            TensorOp::StreamGateMean { streams } => Self::StreamGateMean(StreamGateMeanArgs {
                streams: word(*streams)?,
                hidden: width,
            }),
            TensorOp::StreamScatterAdd { streams } => {
                Self::StreamScatterAdd(StreamScatterAddArgs {
                    streams: word(*streams)?,
                    hidden: elements(specs, node.inputs.get(1))?,
                })
            }
            TensorOp::PleEmbed { width } => Self::PleEmbed(PleEmbedArgs {
                width: word(*width)?,
            }),
            TensorOp::PleGate { streams, hidden } => Self::PleGate(PleGateArgs {
                streams: word(*streams)?,
                hidden: word(*hidden)?,
            }),
            TensorOp::DilatedConv {
                channels,
                kernel,
                dilation,
            } => Self::DilatedConv(DilatedConvArgs {
                channels: word(*channels)?,
                taps: word(*kernel)?,
                dilation: word(*dilation)?,
                encodings,
            }),
            _ => {
                return Err(Error::invariant(
                    "multi-stream residual or PLE lowering mismatch",
                ));
            }
        })
    }

    /// Lowers the mixture-of-experts operators; `bound` is the number of bound input slots.
    fn moe(op: &TensorOp, encodings: u32, bound: usize) -> Result<Self> {
        Ok(match op {
            TensorOp::MoeRoute {
                experts,
                active,
                normalize,
                scoring,
            } => Self::MoeRoute(MoeRouteArgs {
                experts: word(*experts)?,
                active: word(*active)?,
                normalize: u32::from(*normalize),
                sigmoid: u32::from(matches!(scoring, RouteScoring::Sigmoid { .. })),
                scale: match scoring {
                    RouteScoring::Sigmoid { scale } => *scale,
                    RouteScoring::Softmax => 1.0,
                },
                encodings,
            }),
            TensorOp::ExpertLinear {
                experts,
                active,
                input,
                output,
                routed_input,
            } => {
                if bound != EXPERT_BANK_SLOT + 1 {
                    return Err(Error::invalid(
                        "an expert projection binds activation, routes and one expert bank",
                    ));
                }
                Self::ExpertLinear(ExpertLinearArgs {
                    inputs: word(*input)?,
                    outputs: word(*output)?,
                    experts: word(*experts)?,
                    active: word(*active)?,
                    routed: u32::from(*routed_input),
                    scaled: 0,
                    encodings,
                })
            }
            TensorOp::MoeCombine { active, hidden } => Self::MoeCombine(MoeCombineArgs {
                active: word(*active)?,
                hidden: word(*hidden)?,
            }),
            _ => return Err(Error::invariant("MoE lowering of a dense operator")),
        })
    }

    fn scale(
        node: &TensorNode,
        specs: &BTreeMap<TensorId, TensorSpec>,
        width: u32,
        encodings: u32,
    ) -> Self {
        let scalar = node
            .inputs
            .get(1)
            .and_then(|id| specs.get(id))
            .is_some_and(|spec| matches!(spec.storage, TensorStorage::Weight { .. }));
        Self::Scale(ScaleArgs {
            width,
            scalar: u32::from(scalar),
            encodings,
        })
    }

    fn attention_op(
        op: &TensorOp,
        width: u32,
        encodings: u32,
        pages: PageGeometry,
    ) -> Result<Self> {
        match op {
            TensorOp::Attention {
                bidirectional: true,
                bias: Some(_),
                ..
            }
            | TensorOp::Attention {
                bidirectional: true,
                sinks: true,
                ..
            }
            | TensorOp::Attention {
                bidirectional: true,
                sparse: Some(_),
                ..
            } => Err(Error::unsupported(
                "no dense kernel ABI for bidirectional attention with a relative bias, sinks, or sparse indexing",
            )),
            TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                bidirectional: true,
                scale,
                ..
            } => Ok(Self::BidirectionalAttention(BidirectionalAttentionArgs {
                width,
                query_heads: word(*query_heads)?,
                kv_heads: word(*kv_heads)?,
                head_dim: word(*head_dim)?,
                window: word(window.unwrap_or(0))?,
                scale: scale.unwrap_or_else(|| default_attention_scale(*head_dim)),
            })),
            TensorOp::Attention {
                query_heads,
                kv_heads,
                head_dim,
                window,
                bias,
                sinks,
                ..
            } => {
                let mut lowered =
                    Self::attention(width, *query_heads, *kv_heads, *head_dim, *window, pages)?;
                if let Self::Attention { attention, .. } = &mut lowered {
                    if let Some(bias) = bias {
                        attention.rank = word(bias.rank)?;
                        attention.extent = word(bias.extent)?;
                    }
                    attention.sinks = u32::from(*sinks);
                    attention.encodings = encodings;
                }
                Ok(lowered)
            }
            _ => Err(Error::invariant("attention lowering of a non-attention op")),
        }
    }

    fn attention(
        width: u32,
        query_heads: usize,
        kv_heads: usize,
        head_dim: usize,
        window: Option<usize>,
        pages: PageGeometry,
    ) -> Result<Self> {
        let page_tokens = word(pages.page_tokens)?;
        let pool_pages = word(pages.pool_pages)?;
        Ok(Self::Attention {
            append: KvAppendArgs {
                kv_width: word(
                    kv_heads
                        .checked_mul(head_dim)
                        .ok_or_else(|| Error::invalid("KV width overflow"))?,
                )?,
                page_tokens,
                pool_pages,
            },
            attention: AttentionArgs {
                width,
                query_heads: word(query_heads)?,
                kv_heads: word(kv_heads)?,
                head_dim: word(head_dim)?,
                window: word(window.unwrap_or(0))?,
                page_tokens,
                pool_pages,
                rank: 0,
                extent: 0,
                sinks: 0,
                encodings: 0,
            },
        })
    }

    /// Lowers the block-residual operators.
    #[expect(
        clippy::cast_precision_loss,
        reason = "Convolution tap counts are small kernel sizes far below 2^24"
    )]
    fn block_residual(node: &TensorNode, width: u32, encodings: u32) -> Result<Self> {
        Ok(match &node.op {
            TensorOp::ShortConv {
                channels,
                kernel,
                dynamic_heads,
            } => {
                let taps = kernel
                    .checked_mul(1 + usize::from(dynamic_heads.is_some()))
                    .ok_or_else(|| Error::invalid("short convolution taps overflow"))?;
                Self::ShortConv(ShortConvArgs {
                    channels: word(*channels)?,
                    window: word(*kernel)?,
                    heads: word(dynamic_heads.unwrap_or(0))?,
                    divisor: narrow(((taps + 1) as f64).sqrt()),
                    encodings,
                })
            }
            TensorOp::DepthMix {
                queries,
                hidden,
                epsilon,
            } => {
                let sources = word(node.inputs.len().saturating_sub(1))?;
                if sources == 0 || node.outputs.len() != *queries {
                    return Err(Error::invalid("depth mix binds queries and sources"));
                }
                (0..*queries)
                    .map(|query| {
                        Ok(DepthMixArgs {
                            hidden: word(*hidden)?,
                            sources,
                            query: word(query)?,
                            epsilon: *epsilon,
                            encodings,
                        })
                    })
                    .collect::<Result<Box<[_]>>>()
                    .map(Self::DepthMix)?
            }
            TensorOp::HeadClip {
                head_dim,
                threshold,
                scaled,
                log_scale,
                ..
            } => Self::HeadClip(HeadClipArgs {
                width,
                head_dim: word(*head_dim)?,
                threshold: *threshold,
                scaled: u32::from(*scaled),
                alpha: log_scale.map_or(0.0, |log| log.alpha),
                floor: log_scale.map_or(1.0, |log| log.floor),
                encodings,
            }),
            TensorOp::Softcap { cap } => Self::Softcap(SoftcapArgs { width, cap: *cap }),
            TensorOp::SoftcapGlu {
                gate_cap,
                up_cap,
                run,
            } => Self::SoftcapGlu(SoftcapGluArgs {
                width,
                run: word(*run)?,
                gate_cap: *gate_cap,
                up_cap: *up_cap,
            }),
            TensorOp::GatedUpdate => Self::GatedUpdate(GatedUpdateArgs { width }),
            _ => return Err(Error::invariant("block-residual lowering mismatch")),
        })
    }

    fn split(
        node: &TensorNode,
        specs: &BTreeMap<TensorId, TensorSpec>,
        widths: &[usize],
    ) -> Result<Self> {
        if widths.len() != node.outputs.len() {
            return Err(Error::invalid("split widths do not match its outputs"));
        }
        let source_width = word(widths.iter().try_fold(0usize, |sum, width| {
            sum.checked_add(*width)
                .ok_or_else(|| Error::invalid("split width overflow"))
        })?)?;
        let mut offset = 0u32;
        let mut parts = Vec::with_capacity(widths.len());
        for (output, part) in node.outputs.iter().zip(widths) {
            let part_width = word(*part)?;
            parts.push(SplitArgs {
                width: elements(specs, Some(output))?,
                source_width,
                offset,
                part_width,
            });
            offset = offset
                .checked_add(part_width)
                .ok_or_else(|| Error::invalid("split width overflow"))?;
        }
        Ok(Self::Split(parts.into_boxed_slice()))
    }

    /// Lowers a fused `run` to the parameter blocks of its one kernel, which binds
    /// [`FusedRun::inputs`] in order and writes [`FusedRun::output`].
    ///
    /// `specs` and `storage` are as for [`Self::lower`], with `storage` following the run's
    /// inputs.
    ///
    /// # Errors
    /// Returns an unsupported error for grouped storage in any input and shapes beyond 32 bits;
    /// an invariant error for missing specs.
    pub fn lower_fused(
        run: &FusedRun,
        specs: &BTreeMap<TensorId, TensorSpec>,
        storage: &[StorageEncoding],
    ) -> Result<Self> {
        let encodings = dense_encodings(None, storage)?;
        let width = elements(specs, Some(&run.output()))?;
        Ok(match run {
            FusedRun::GatedProduct(product) => Self::GatedProduct(GatedProductArgs {
                width,
                activation: match product.activation {
                    GateActivation::Silu => UnaryFunction::Silu,
                    GateActivation::Sigmoid => UnaryFunction::Sigmoid,
                }
                .code(),
            }),
            FusedRun::StreamGateProjection(_) => {
                return Err(Error::unsupported(
                    "stream gate projection has no fused kernel lowering",
                ));
            }
            FusedRun::DepthMixNorm(_) => {
                return Err(Error::unsupported(
                    "depth mix norm has no fused kernel lowering",
                ));
            }
            FusedRun::GatedAddScatter(_) => {
                return Err(Error::unsupported(
                    "gated add scatter has no fused kernel lowering",
                ));
            }
            FusedRun::ScatterNorm(_) => {
                return Err(Error::unsupported(
                    "scatter norm has no fused kernel lowering",
                ));
            }
            FusedRun::ResidualProjection(_) => {
                return Err(Error::unsupported(
                    "residual projection has no fused kernel lowering",
                ));
            }
            FusedRun::ResidualNorm(_) => {
                return Err(Error::unsupported(
                    "residual norm has no fused kernel lowering",
                ));
            }
            FusedRun::ScaledSilu(_) | FusedRun::ScaleSplitSilu(_) | FusedRun::ScalePairSilu(_) => {
                return Err(Error::unsupported(
                    "scaled silu has no fused kernel lowering",
                ));
            }
            FusedRun::ExpertDownCombine(_) => {
                return Err(Error::unsupported(
                    "expert down combine has no fused kernel lowering",
                ));
            }
            FusedRun::ExpertSwiGLU(_) => {
                return Err(Error::unsupported(
                    "expert swiglu has no fused kernel lowering",
                ));
            }
            FusedRun::DenseGroup(_) => {
                return Err(Error::unsupported(
                    "dense group has no fused kernel lowering",
                ));
            }
            FusedRun::NormRope(_) => {
                return Err(Error::unsupported("norm rope has no fused kernel lowering"));
            }
            FusedRun::AttentionInputs(_) => {
                return Err(Error::unsupported(
                    "attention inputs have no fused kernel lowering",
                ));
            }
            FusedRun::RouteExpertSwiGLU(_) => {
                return Err(Error::unsupported(
                    "route expert swiglu has no fused kernel lowering",
                ));
            }
            FusedRun::NormGroup(_) => {
                return Err(Error::unsupported(
                    "norm group has no fused kernel lowering",
                ));
            }
            FusedRun::NormConsumer(_) => {
                return Err(Error::unsupported(
                    "norm consumer has no fused kernel lowering",
                ));
            }
            FusedRun::SigmoidGatedNorm(norm) => Self::GatedNorm(GatedNormArgs {
                width,
                head_dim: word(norm.head_dim)?,
                epsilon: norm.epsilon,
                encodings,
                gate: UnaryFunction::Sigmoid.code(),
            }),
        })
    }

    const fn unary(width: u32, function: UnaryFunction) -> Self {
        Self::Unary(UnaryArgs {
            width,
            function: function.code(),
        })
    }

    const fn binary(width: u32, function: BinaryFunction) -> Self {
        Self::Binary(BinaryArgs {
            width,
            function: function.code(),
        })
    }
}

#[expect(
    clippy::cast_precision_loss,
    reason = "Head dimensions are bounded attention widths far below 2^24"
)]
fn default_attention_scale(head_dim: usize) -> f32 {
    (head_dim as f32).sqrt().recip()
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "RoPE kernels compute in F32; the configured F64 base is rounded once at lowering"
)]
const fn narrow(theta: f64) -> f32 {
    theta as f32
}

/// Packs the bound storage encodings, rejecting block storage outside the slot an operator reads
/// as a matrix (a projection's weight, an embedding's table).
fn matrix_encodings(op: &TensorOp, storage: &[StorageEncoding]) -> Result<u32> {
    let matrix_input = match op {
        TensorOp::Embedding => Some(0),
        TensorOp::Linear => Some(1),
        TensorOp::ExpertLinear { .. } => Some(EXPERT_BANK_SLOT),
        _ => None,
    };
    dense_encodings(matrix_input, storage)
}

/// Packs `storage`, which must be dense in every slot but `matrix_input`.
fn dense_encodings(matrix_input: Option<usize>, storage: &[StorageEncoding]) -> Result<u32> {
    if storage
        .iter()
        .enumerate()
        .any(|(slot, encoding)| !encoding.is_dense() && Some(slot) != matrix_input)
    {
        return Err(Error::unsupported(
            "grouped-integer storage is read only as a projection or embedding matrix",
        ));
    }
    StorageEncoding::pack(storage)
}
