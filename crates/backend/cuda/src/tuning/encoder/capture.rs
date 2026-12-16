//! Deterministic fixtures, CUDA Graph capture, output verification, and paired timing for all
//! packed bidirectional encoder kernel families.
use super::evidence::{Choice, INEXACT_MAX_ERROR, Key, SCHEMA, Shape, Trial};
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Graph, bf16, cutlass_fmha_image};
use crate::tuning::hardware::HardwareContext;
use crate::tuning::measure::measure_cold_warm;
use crate::tuning::resident_gemm::MeasurementOrder;
use infer_core::digest::lower_hex;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::{
    ENCODER_ATTN_BR, EncoderAttentionBuffers, EncoderAttentionChoice, EncoderAttentionSpec,
    EncoderBlockThreads, EncoderNormVariant, EncoderPoolMode, EncoderQkvBuffers,
    EncoderQkvNormRope, EncoderQkvVariant, EncoderVisionRopeWarps, Kernels,
};
use sha2::{Digest, Sha256};

/// Representative packed text sequence count during load-time kernel timing.
const TEXT_BATCH_SEQS: usize = 8;
/// Representative packed text sequence length during load-time kernel timing.
const TEXT_SEQ_LEN: usize = 512;
/// Representative packed text token rows (`TEXT_BATCH_SEQS * TEXT_SEQ_LEN`).
const TEXT_ROWS: usize = TEXT_BATCH_SEQS * TEXT_SEQ_LEN;
/// Representative vision image count during load-time kernel timing.
const VISION_IMAGES: usize = 4;
/// Representative vision patch grid edge length (`14x14 = 196` patches per image).
const VISION_GRID_SIDE: usize = 14;
/// Representative vision patches per image (`14x14 = 196`).
const VISION_PATCHES_PER_IMAGE: usize = VISION_GRID_SIDE * VISION_GRID_SIDE;
/// Representative vision patch rows (`VISION_IMAGES * VISION_PATCHES_PER_IMAGE`).
const VISION_ROWS: usize = VISION_IMAGES * VISION_PATCHES_PER_IMAGE;
/// Synthetic vocabulary rows allocated for `embed_scale` timing.
const EMBED_VOCAB_ROWS: usize = 256;
/// Synthetic 2D position table length allocated for `vision_add_pos` timing.
const VISION_POS_TABLE: usize = 64;
/// Standard `RMSNorm` epsilon for synthetic fixtures.
const FIXTURE_EPS: f32 = 1e-6;
/// Standard `RoPE` base frequency for synthetic fixtures.
const FIXTURE_THETA: f32 = 10_000.0;
/// Deterministic value generation parameters.
const PATTERN_MOD: usize = 71;
const PATTERN_STRIDE: usize = 31;
const PATTERN_SEED_STEP: usize = 13;
const PATTERN_CENTER: f32 = 35.0;
const PATTERN_SCALE: f32 = 0.025;
const WEIGHT_MOD: usize = 17;
const WEIGHT_SEED_STEP: usize = 5;
const WEIGHT_BASE: f32 = 0.75;
const WEIGHT_STEP: f32 = 0.03;
const SEED_V: usize = 3;
const HEAD_DIM_64: usize = 64;
const QKV_PROJECTIONS: usize = 3;
const COORDS_PER_PATCH: usize = 2;

fn pattern_bf16(len: usize, seed: usize) -> Vec<bf16> {
    (0..len)
        .map(|i| {
            let v = u16::try_from(
                i.wrapping_mul(PATTERN_STRIDE)
                    .wrapping_add(seed.wrapping_mul(PATTERN_SEED_STEP))
                    % PATTERN_MOD,
            )
            .unwrap_or(0);
            bf16::from_f32((f32::from(v) - PATTERN_CENTER) * PATTERN_SCALE)
        })
        .collect()
}

fn weight_bf16(len: usize, seed: usize) -> Vec<bf16> {
    (0..len)
        .map(|i| {
            let v = u16::try_from(i.wrapping_add(seed.wrapping_mul(WEIGHT_SEED_STEP)) % WEIGHT_MOD)
                .unwrap_or(0);
            bf16::from_f32(f32::from(v).mul_add(WEIGHT_STEP, WEIGHT_BASE))
        })
        .collect()
}

/// Build the complete hardware, driver, PTX digest, and geometry tuning key for `shape`.
pub fn build_key(device: &CudaDevice, shape: Shape) -> Result<Key> {
    let hw = HardwareContext::for_device(device)?;
    let ptx_digest = device.kernels().encoder.ptx_fingerprint()?;
    let mut kernel_fingerprint = format!("{SCHEMA}:{ptx_digest}");
    // Only shapes whose candidates include CUTLASS depend on its module.
    if let Shape::Attention { cutlass: true, .. } = shape {
        let image = cutlass_fmha_image()
            .ok_or_else(|| Error::invariant("CUTLASS admitted without its artifact"))?;
        kernel_fingerprint.push_str(":cutlass:");
        kernel_fingerprint.push_str(&lower_hex(&Sha256::digest(image)));
    }
    Ok(Key {
        hardware: hw.hardware_json().to_owned(),
        driver_version: hw.driver_api(),
        driver_build: hw.driver_build_owned(),
        kernel_fingerprint,
        shape,
    })
}

/// Device buffers for one autotuned encoder operator shape.
pub struct Fixture {
    shape: Shape,
    inner: FixtureBuffers,
}

enum FixtureBuffers {
    Attention(AttentionBuffers),
    Norm(NormBuffers),
    Qkv(QkvBuffers),
    Elementwise(ElementwiseBuffers),
}

struct AttentionBuffers {
    rows: usize,
    num_tiles: usize,
    /// Output elements per row: `q_heads * head_dim`.
    width: usize,
    /// Zeros the output is reset from, so a candidate that skips rows cannot inherit them.
    clear: Allocation<bf16>,
    out: Allocation<bf16>,
    q: Allocation<bf16>,
    k: Allocation<bf16>,
    v: Allocation<bf16>,
    cu_seqlens: Allocation<u32>,
    work_seq: Allocation<u32>,
    work_qtile: Allocation<u32>,
}

struct NormBuffers {
    rows: usize,
    dim: usize,
    init_residual: Allocation<bf16>,
    residual: Allocation<bf16>,
    next_normed: Allocation<bf16>,
    x: Allocation<bf16>,
    weight: Allocation<bf16>,
    next_weight: Allocation<bf16>,
}

struct QkvBuffers {
    rows: usize,
    q_out: Allocation<bf16>,
    k_out: Allocation<bf16>,
    v_out: Allocation<bf16>,
    qkv: Allocation<bf16>,
    q_norm: Allocation<bf16>,
    k_norm: Allocation<bf16>,
    pos_ids: Allocation<u32>,
}

struct ElementwiseBuffers {
    rows: usize,
    width: usize,
    init_in_place: Option<Allocation<bf16>>,
    out: Allocation<bf16>,
    a: Allocation<bf16>,
    b: Allocation<bf16>,
    idx: Allocation<u32>,
}

impl Fixture {
    /// Allocate deterministic device inputs and output buffers for `shape`.
    pub fn new(device: &CudaDevice, shape: Shape) -> Result<Self> {
        device.kernels().encoder.preload()?;
        let inner = match shape {
            Shape::Attention {
                q_heads,
                kv_heads,
                head_dim,
                ..
            } => FixtureBuffers::Attention(alloc_attention(device, q_heads, kv_heads, head_dim)?),
            Shape::RmsNorm { dim }
            | Shape::PostNormResidual { dim }
            | Shape::PostNormResRmsNorm { dim } => FixtureBuffers::Norm(alloc_norm(device, dim)?),
            Shape::QkvNormRope {
                q_heads,
                kv_heads,
                head_dim,
            } => FixtureBuffers::Qkv(alloc_text_qkv(device, q_heads, kv_heads, head_dim)?),
            Shape::VisionQkvRope2d { heads, head_dim } => {
                FixtureBuffers::Qkv(alloc_vision_qkv(device, heads, head_dim)?)
            }
            other => FixtureBuffers::Elementwise(alloc_elementwise(device, other)?),
        };
        Ok(Self { shape, inner })
    }

    /// Reset any in-place destination buffers in place (preserving device addresses for captured
    /// graphs) before verification runs.
    pub fn reset_in_place(&self, device: &CudaDevice) -> Result<()> {
        let stream = device.tile().stream_id();
        let kernels = device.kernels();
        match &self.inner {
            FixtureBuffers::Norm(buf) => {
                kernels.encoder.scatter_rows(
                    stream,
                    buf.residual.operand(),
                    buf.init_residual.operand(),
                    (0, buf.rows, buf.dim),
                    EncoderBlockThreads::Threads256,
                )?;
                device.runtime().synchronize().map_err(device_error)?;
            }
            FixtureBuffers::Elementwise(buf) => {
                if let Some(init) = &buf.init_in_place {
                    kernels.encoder.scatter_rows(
                        stream,
                        buf.out.operand(),
                        init.operand(),
                        (0, buf.rows, buf.width),
                        EncoderBlockThreads::Threads256,
                    )?;
                    device.runtime().synchronize().map_err(device_error)?;
                }
            }
            FixtureBuffers::Attention(buf) => {
                kernels.encoder.scatter_rows(
                    stream,
                    buf.out.operand(),
                    buf.clear.operand(),
                    (0, buf.rows, buf.width),
                    EncoderBlockThreads::Threads256,
                )?;
                device.runtime().synchronize().map_err(device_error)?;
            }
            FixtureBuffers::Qkv(_) => {}
        }
        Ok(())
    }

    /// Capture one CUDA Graph launching `choice` on this fixture's device buffers.
    pub fn capture(&self, device: &CudaDevice, choice: Choice) -> Result<Graph> {
        let stream = device.tile().stream_id();
        let kernels = device.kernels();
        device.runtime().capture(|_recording| match &self.inner {
            FixtureBuffers::Attention(buf) => {
                launch_attention(&kernels, stream, self.shape, buf, choice)
            }
            FixtureBuffers::Norm(buf) => launch_norm(&kernels, stream, self.shape, buf, choice),
            FixtureBuffers::Qkv(buf) => launch_qkv(&kernels, stream, self.shape, buf, choice),
            FixtureBuffers::Elementwise(buf) => {
                launch_elementwise(&kernels, stream, self.shape, buf, choice)
            }
        })
    }

    /// Launch `graph` once and read back the complete output vector for verification.
    pub fn read(&self, device: &CudaDevice, graph: &Graph) -> Result<Vec<bf16>> {
        device.tile().sync(graph.launch())?;
        let rt = device.runtime();
        match &self.inner {
            FixtureBuffers::Attention(buf) => rt.read(&buf.out).map_err(device_error),
            FixtureBuffers::Norm(buf) => match self.shape {
                Shape::RmsNorm { .. } => rt.read(&buf.next_normed).map_err(device_error),
                Shape::PostNormResidual { .. } => rt.read(&buf.residual).map_err(device_error),
                Shape::PostNormResRmsNorm { .. } => {
                    let mut out = rt.read(&buf.residual).map_err(device_error)?;
                    out.extend(rt.read(&buf.next_normed).map_err(device_error)?);
                    Ok(out)
                }
                _ => Err(Error::invariant("norm fixture shape mismatch")),
            },
            FixtureBuffers::Qkv(buf) => {
                let mut out = rt.read(&buf.q_out).map_err(device_error)?;
                out.extend(rt.read(&buf.k_out).map_err(device_error)?);
                out.extend(rt.read(&buf.v_out).map_err(device_error)?);
                Ok(out)
            }
            FixtureBuffers::Elementwise(buf) => rt.read(&buf.out).map_err(device_error),
        }
    }
}

fn alloc_attention(
    device: &CudaDevice,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<AttentionBuffers> {
    let (seqs, seq_len) = if head_dim == HEAD_DIM_64 {
        (VISION_IMAGES, VISION_PATCHES_PER_IMAGE)
    } else {
        (TEXT_BATCH_SEQS, TEXT_SEQ_LEN)
    };
    let rows = seqs * seq_len;
    let mut cu = Vec::with_capacity(seqs + 1);
    let mut work_seq = Vec::new();
    let mut work_qtile = Vec::new();
    let mut offset = 0u32;
    cu.push(0);
    for s in 0..seqs {
        let tiles = seq_len.div_ceil(ENCODER_ATTN_BR);
        for t in 0..tiles {
            work_seq.push(u32::try_from(s).map_err(device_error)?);
            work_qtile.push(u32::try_from(t).map_err(device_error)?);
        }
        offset += u32::try_from(seq_len).map_err(device_error)?;
        cu.push(offset);
    }
    let num_tiles = work_seq.len();
    let rt = device.runtime();
    let q_len = rows * q_heads * head_dim;
    let kv_len = rows * kv_heads * head_dim;
    Ok(AttentionBuffers {
        rows,
        num_tiles,
        width: q_heads * head_dim,
        clear: rt.zeros::<bf16>(q_len).map_err(device_error)?,
        out: rt.zeros::<bf16>(q_len).map_err(device_error)?,
        q: rt.upload(pattern_bf16(q_len, 1)).map_err(device_error)?,
        k: rt.upload(pattern_bf16(kv_len, 2)).map_err(device_error)?,
        v: rt
            .upload(pattern_bf16(kv_len, SEED_V))
            .map_err(device_error)?,
        cu_seqlens: rt.upload(cu).map_err(device_error)?,
        work_seq: rt.upload(work_seq).map_err(device_error)?,
        work_qtile: rt.upload(work_qtile).map_err(device_error)?,
    })
}

fn alloc_norm(device: &CudaDevice, dim: usize) -> Result<NormBuffers> {
    let rows = TEXT_ROWS;
    let total = rows * dim;
    let init_data = pattern_bf16(total, 1);
    let rt = device.runtime();
    Ok(NormBuffers {
        rows,
        dim,
        init_residual: rt.upload(init_data.clone()).map_err(device_error)?,
        residual: rt.upload(init_data).map_err(device_error)?,
        next_normed: rt.zeros::<bf16>(total).map_err(device_error)?,
        x: rt.upload(pattern_bf16(total, 2)).map_err(device_error)?,
        weight: rt.upload(weight_bf16(dim, 1)).map_err(device_error)?,
        next_weight: rt.upload(weight_bf16(dim, 2)).map_err(device_error)?,
    })
}

fn alloc_text_qkv(
    device: &CudaDevice,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<QkvBuffers> {
    let rows = TEXT_ROWS;
    let total_heads = q_heads + 2 * kv_heads;
    let pos: Vec<u32> = (0..rows)
        .map(|i| u32::try_from(i % TEXT_SEQ_LEN).unwrap_or(0))
        .collect();
    let rt = device.runtime();
    Ok(QkvBuffers {
        rows,
        q_out: rt
            .zeros::<bf16>(rows * q_heads * head_dim)
            .map_err(device_error)?,
        k_out: rt
            .zeros::<bf16>(rows * kv_heads * head_dim)
            .map_err(device_error)?,
        v_out: rt
            .zeros::<bf16>(rows * kv_heads * head_dim)
            .map_err(device_error)?,
        qkv: rt
            .upload(pattern_bf16(rows * total_heads * head_dim, 1))
            .map_err(device_error)?,
        q_norm: rt.upload(weight_bf16(head_dim, 1)).map_err(device_error)?,
        k_norm: rt.upload(weight_bf16(head_dim, 2)).map_err(device_error)?,
        pos_ids: rt.upload(pos).map_err(device_error)?,
    })
}

fn alloc_vision_qkv(device: &CudaDevice, heads: usize, head_dim: usize) -> Result<QkvBuffers> {
    let rows = VISION_ROWS;
    let width = heads * head_dim;
    let mut pos_xy = Vec::with_capacity(rows * COORDS_PER_PATCH);
    for i in 0..rows {
        pos_xy.push(u32::try_from(i % VISION_GRID_SIDE).unwrap_or(0));
        pos_xy.push(u32::try_from((i / VISION_GRID_SIDE) % VISION_GRID_SIDE).unwrap_or(0));
    }
    let rt = device.runtime();
    Ok(QkvBuffers {
        rows,
        q_out: rt.zeros::<bf16>(rows * width).map_err(device_error)?,
        k_out: rt.zeros::<bf16>(rows * width).map_err(device_error)?,
        v_out: rt.zeros::<bf16>(rows * width).map_err(device_error)?,
        qkv: rt
            .upload(pattern_bf16(rows * width * QKV_PROJECTIONS, 1))
            .map_err(device_error)?,
        q_norm: rt.upload(weight_bf16(head_dim, 1)).map_err(device_error)?,
        k_norm: rt.upload(weight_bf16(head_dim, 2)).map_err(device_error)?,
        pos_ids: rt.upload(pos_xy).map_err(device_error)?,
    })
}

fn alloc_elementwise(device: &CudaDevice, shape: Shape) -> Result<ElementwiseBuffers> {
    let rt = device.runtime();
    match shape {
        Shape::GeluTanhMul { inter } => Ok(ElementwiseBuffers {
            rows: TEXT_ROWS,
            width: inter,
            init_in_place: None,
            out: rt.zeros::<bf16>(TEXT_ROWS * inter).map_err(device_error)?,
            a: rt
                .upload(pattern_bf16(TEXT_ROWS * 2 * inter, 1))
                .map_err(device_error)?,
            b: rt.zeros::<bf16>(1).map_err(device_error)?,
            idx: rt.zeros::<u32>(1).map_err(device_error)?,
        }),
        Shape::PleGateMul { num_layers, hidden } => Ok(ElementwiseBuffers {
            rows: TEXT_ROWS,
            width: hidden,
            init_in_place: None,
            out: rt.zeros::<bf16>(TEXT_ROWS * hidden).map_err(device_error)?,
            a: rt
                .upload(pattern_bf16(TEXT_ROWS * hidden, 1))
                .map_err(device_error)?,
            b: rt
                .upload(pattern_bf16(TEXT_ROWS * num_layers * hidden, 2))
                .map_err(device_error)?,
            idx: rt.zeros::<u32>(1).map_err(device_error)?,
        }),
        Shape::EmbedScale { hidden } => {
            let tokens: Vec<u32> = (0..TEXT_ROWS)
                .map(|i| u32::try_from(i % EMBED_VOCAB_ROWS).unwrap_or(0))
                .collect();
            Ok(ElementwiseBuffers {
                rows: TEXT_ROWS,
                width: hidden,
                init_in_place: None,
                out: rt.zeros::<bf16>(TEXT_ROWS * hidden).map_err(device_error)?,
                a: rt
                    .upload(pattern_bf16(EMBED_VOCAB_ROWS * hidden, 1))
                    .map_err(device_error)?,
                b: rt.zeros::<bf16>(1).map_err(device_error)?,
                idx: rt.upload(tokens).map_err(device_error)?,
            })
        }
        Shape::Pool { hidden } => {
            let cu: Vec<u32> = (0..=TEXT_BATCH_SEQS)
                .map(|s| u32::try_from(s * TEXT_SEQ_LEN).unwrap_or(0))
                .collect();
            Ok(ElementwiseBuffers {
                rows: TEXT_ROWS,
                width: hidden,
                init_in_place: None,
                out: rt
                    .zeros::<bf16>(TEXT_BATCH_SEQS * hidden)
                    .map_err(device_error)?,
                a: rt
                    .upload(pattern_bf16(TEXT_ROWS * hidden, 1))
                    .map_err(device_error)?,
                b: rt.zeros::<bf16>(1).map_err(device_error)?,
                idx: rt.upload(cu).map_err(device_error)?,
            })
        }
        Shape::VisionAddPos { hidden } => {
            let init = pattern_bf16(VISION_ROWS * hidden, 1);
            let mut pos_xy = Vec::with_capacity(VISION_ROWS * COORDS_PER_PATCH);
            for i in 0..VISION_ROWS {
                pos_xy.push(u32::try_from(i % VISION_GRID_SIDE).unwrap_or(0));
                pos_xy.push(u32::try_from((i / VISION_GRID_SIDE) % VISION_GRID_SIDE).unwrap_or(0));
            }
            Ok(ElementwiseBuffers {
                rows: VISION_ROWS,
                width: hidden,
                init_in_place: Some(rt.upload(init.clone()).map_err(device_error)?),
                out: rt.upload(init).map_err(device_error)?,
                a: rt
                    .upload(pattern_bf16(2 * VISION_POS_TABLE * hidden, 2))
                    .map_err(device_error)?,
                b: rt.zeros::<bf16>(1).map_err(device_error)?,
                idx: rt.upload(pos_xy).map_err(device_error)?,
            })
        }
        Shape::ScatterRows { hidden } => Ok(ElementwiseBuffers {
            rows: VISION_ROWS,
            width: hidden,
            init_in_place: None,
            out: rt
                .zeros::<bf16>(VISION_ROWS * hidden)
                .map_err(device_error)?,
            a: rt
                .upload(pattern_bf16(VISION_ROWS * hidden, 1))
                .map_err(device_error)?,
            b: rt.zeros::<bf16>(1).map_err(device_error)?,
            idx: rt.zeros::<u32>(1).map_err(device_error)?,
        }),
        _ => Err(Error::invariant("unexpected shape for elementwise fixture")),
    }
}

fn launch_attention(
    kernels: &Kernels,
    stream: usize,
    shape: Shape,
    buf: &AttentionBuffers,
    choice: Choice,
) -> Result<()> {
    let Shape::Attention {
        q_heads,
        kv_heads,
        head_dim,
        window,
        ..
    } = shape
    else {
        return Err(Error::invariant("expected attention shape"));
    };
    let Choice::Attention(attention) = choice else {
        return Err(Error::invalid("expected attention choice"));
    };
    kernels.encoder.bidirectional_attention(
        stream,
        EncoderAttentionBuffers {
            out: buf.out.operand(),
            q: buf.q.operand(),
            k: buf.k.operand(),
            v: buf.v.operand(),
            cu_seqlens: buf.cu_seqlens.operand(),
            work_seq: buf.work_seq.operand(),
            work_qtile: buf.work_qtile.operand(),
        },
        EncoderAttentionSpec {
            rows: buf.rows,
            num_tiles: buf.num_tiles,
            q_heads,
            kv_heads,
            head_dim,
            window,
            scale: 1.0,
            choice: EncoderAttentionChoice::from(attention),
        },
    )
}

fn launch_norm(
    kernels: &Kernels,
    stream: usize,
    shape: Shape,
    buf: &NormBuffers,
    choice: Choice,
) -> Result<()> {
    let Choice::Norm(variant) = choice else {
        return Err(Error::invalid("expected norm choice"));
    };
    let variant = EncoderNormVariant::from(variant);
    match shape {
        Shape::RmsNorm { dim } => kernels.encoder.rmsnorm(
            stream,
            buf.next_normed.operand(),
            buf.x.operand(),
            buf.weight.operand(),
            (buf.rows, dim),
            (1.0, FIXTURE_EPS, variant),
        ),
        Shape::PostNormResidual { dim } => kernels.encoder.post_norm_residual(
            stream,
            (
                buf.residual.operand(),
                buf.x.operand(),
                buf.weight.operand(),
            ),
            None,
            (buf.rows, dim),
            (FIXTURE_EPS, variant),
        ),
        Shape::PostNormResRmsNorm { dim } => kernels.encoder.post_norm_res_rmsnorm(
            stream,
            (
                buf.residual.operand(),
                buf.next_normed.operand(),
                buf.x.operand(),
            ),
            (buf.weight.operand(), buf.next_weight.operand()),
            None,
            (buf.rows, dim),
            (FIXTURE_EPS, variant),
        ),
        _ => Err(Error::invariant("expected norm shape")),
    }
}

fn launch_qkv(
    kernels: &Kernels,
    stream: usize,
    shape: Shape,
    buf: &QkvBuffers,
    choice: Choice,
) -> Result<()> {
    let buffers = EncoderQkvBuffers {
        q_out: buf.q_out.operand(),
        k_out: buf.k_out.operand(),
        v_out: buf.v_out.operand(),
        qkv: buf.qkv.operand(),
        q_norm: buf.q_norm.operand(),
        k_norm: buf.k_norm.operand(),
        pos_ids: buf.pos_ids.operand(),
    };
    match (shape, choice) {
        (
            Shape::QkvNormRope {
                q_heads,
                kv_heads,
                head_dim,
            },
            Choice::Qkv(variant),
        ) => kernels.encoder.qkv_norm_rope(
            stream,
            buffers,
            EncoderQkvNormRope {
                rows: buf.rows,
                q_heads,
                kv_heads,
                head_dim,
                theta: FIXTURE_THETA,
                eps: FIXTURE_EPS,
                variant: EncoderQkvVariant::from(variant),
                vision_warps: EncoderVisionRopeWarps::default(),
            },
        ),
        (Shape::VisionQkvRope2d { heads, head_dim }, Choice::VisionRope(warps)) => {
            kernels.encoder.vision_qkv_rope2d(
                stream,
                buffers,
                EncoderQkvNormRope {
                    rows: buf.rows,
                    q_heads: heads,
                    kv_heads: heads,
                    head_dim,
                    theta: FIXTURE_THETA,
                    eps: FIXTURE_EPS,
                    variant: EncoderQkvVariant::default(),
                    vision_warps: EncoderVisionRopeWarps::from(warps),
                },
            )
        }
        _ => Err(Error::invalid("QKV shape/choice mismatch")),
    }
}

fn launch_elementwise(
    kernels: &Kernels,
    stream: usize,
    shape: Shape,
    buf: &ElementwiseBuffers,
    choice: Choice,
) -> Result<()> {
    let Choice::Block(block) = choice else {
        return Err(Error::invalid("expected block-width choice"));
    };
    let threads = EncoderBlockThreads::from(block);
    match shape {
        Shape::GeluTanhMul { inter } => kernels.encoder.gelu_tanh_mul(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            (buf.rows, inter),
            threads,
        ),
        Shape::PleGateMul { num_layers, hidden } => kernels.encoder.ple_gate_mul(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            buf.b.operand(),
            (buf.rows, num_layers, 0, hidden),
            threads,
        ),
        Shape::EmbedScale { hidden } => kernels.encoder.embed_scale(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            buf.idx.operand(),
            (buf.rows, hidden, EMBED_VOCAB_ROWS),
            (1.0, threads),
        ),
        Shape::Pool { hidden } => kernels.encoder.pool(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            buf.idx.operand(),
            (buf.rows, TEXT_BATCH_SEQS, hidden),
            (EncoderPoolMode::Mean, threads),
        ),
        Shape::VisionAddPos { hidden } => kernels.encoder.vision_add_pos(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            buf.idx.operand(),
            (buf.rows, hidden, VISION_POS_TABLE),
            threads,
        ),
        Shape::ScatterRows { hidden } => kernels.encoder.scatter_rows(
            stream,
            buf.out.operand(),
            buf.a.operand(),
            (0, buf.rows, hidden),
            threads,
        ),
        _ => Err(Error::invariant("unexpected elementwise shape")),
    }
}

/// Verify candidate BF16 output against baseline: exact bits for an exact choice, or bounded
/// absolute deviation for one that changes the reduction order. Returns the observed max error
/// (`None` for an exact choice).
pub fn verify_output(choice: Choice, actual: &[bf16], expected: &[bf16]) -> Result<Option<f64>> {
    if actual.len() != expected.len() {
        return Err(Error::invariant("encoder tuning output length mismatch"));
    }
    if !choice.exact() {
        let mut max_err = 0.0f64;
        for (&a, &b) in actual.iter().zip(expected) {
            let af = f64::from(a.to_f32());
            let bf = f64::from(b.to_f32());
            if !af.is_finite() || !bf.is_finite() {
                return Err(Error::invariant(
                    "encoder candidate produced non-finite value",
                ));
            }
            max_err = max_err.max((af - bf).abs());
        }
        if max_err >= INEXACT_MAX_ERROR {
            return Err(Error::invariant(format!(
                "encoder candidate diverged: max_error={max_err:.6} >= {INEXACT_MAX_ERROR}"
            )));
        }
        return Ok(Some(max_err));
    }
    if actual.iter().zip(expected).any(|(a, b)| {
        !a.to_f32().is_finite() || !b.to_f32().is_finite() || a.to_bits() != b.to_bits()
    }) {
        return Err(Error::invariant(
            "encoder candidate changed native BF16 output bits",
        ));
    }
    Ok(None)
}

/// Time `candidate` against `baseline` cold and warm, in `order`.
pub fn measure(
    device: &CudaDevice,
    baseline: &Graph,
    candidate: &Graph,
    choice: Choice,
    order: MeasurementOrder,
) -> Result<Trial> {
    measure_cold_warm(device, baseline, candidate, choice, order)
}
