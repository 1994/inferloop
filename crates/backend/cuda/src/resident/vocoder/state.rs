//! Carried streaming state layout and reusable step workspace for [`super::VocoderProgram`].
use crate::device::{CudaDevice, device_error};
use infer_core::{Error, Result};
use infer_cuda_kernels::runtime::{Allocation, Staging, bf16};
use infer_ir::StreamingVocoder;
use std::ops::Range;

const PAIR_FACTORS: usize = 2;
const CODE_STAGING_SLOTS: usize = 2;

/// Slice offsets inside one flat carried-state allocation (`vocoder.carried_elements()`).
pub(super) struct VocoderStateLayout {
    pub(super) total_elements: usize,
    pub(super) kv_rings: Vec<(Range<usize>, Range<usize>)>,
    pub(super) upsample_prev: Vec<Option<Range<usize>>>,
    pub(super) upsample_dw_tails: Vec<Range<usize>>,
    pub(super) input_conv_tail: Range<usize>,
    pub(super) decoder_prev: Vec<Option<Range<usize>>>,
    pub(super) decoder_res_tails: Vec<Vec<(Range<usize>, Range<usize>)>>,
    pub(super) output_conv_tail: Range<usize>,
}

impl VocoderStateLayout {
    pub(super) fn build(vocoder: &StreamingVocoder) -> Result<Self> {
        let pt = &vocoder.pre_transformer;
        let ring_elems = pt.sliding_window * pt.kv_heads * pt.head_dim;
        let mut cursor = 0usize;
        let mut alloc = |count: usize| -> Result<Range<usize>> {
            let end = cursor
                .checked_add(count)
                .ok_or_else(|| Error::invalid("vocoder state layout overflow"))?;
            let range = cursor..end;
            cursor = end;
            Ok(range)
        };
        let mut kv_rings = Vec::with_capacity(pt.layers.len());
        for _ in &pt.layers {
            kv_rings.push((alloc(ring_elems)?, alloc(ring_elems)?));
        }
        let mut upsample_prev = Vec::with_capacity(vocoder.upsample.len());
        let mut upsample_dw_tails = Vec::with_capacity(vocoder.upsample.len());
        for stage in &vocoder.upsample {
            upsample_prev.push(if stage.transconv.carries_prev_frame() {
                Some(alloc(stage.transconv.in_channels)?)
            } else {
                None
            });
            upsample_dw_tails.push(alloc(stage.convnext.dwconv.tail_elements()?)?);
        }
        let input_conv_tail = alloc(vocoder.input_conv.tail_elements()?)?;
        let mut decoder_prev = Vec::with_capacity(vocoder.decoder_blocks.len());
        let mut decoder_res_tails = Vec::with_capacity(vocoder.decoder_blocks.len());
        for block in &vocoder.decoder_blocks {
            decoder_prev.push(if block.transconv.carries_prev_frame() {
                Some(alloc(block.transconv.in_channels)?)
            } else {
                None
            });
            let res_ranges = block
                .residuals
                .iter()
                .map(|r| {
                    Ok((
                        alloc(r.conv1.tail_elements()?)?,
                        alloc(r.conv2.tail_elements()?)?,
                    ))
                })
                .collect::<Result<Vec<_>>>()?;
            decoder_res_tails.push(res_ranges);
        }
        let output_conv_tail = alloc(vocoder.output_conv.tail_elements()?)?;
        Ok(Self {
            total_elements: cursor,
            kv_rings,
            upsample_prev,
            upsample_dw_tails,
            input_conv_tail,
            decoder_prev,
            decoder_res_tails,
            output_conv_tail,
        })
    }
}

/// Carried streaming state across chunk calls for one active vocoder lane.
pub struct VocoderState {
    pub(super) buffer: Allocation<bf16>,
    pub(super) position: usize,
    pub(super) upsample_primed: Vec<bool>,
    pub(super) decoder_primed: Vec<bool>,
}

impl VocoderState {
    pub(super) fn new(
        device: &CudaDevice,
        layout: &VocoderStateLayout,
        vocoder: &StreamingVocoder,
    ) -> Result<Self> {
        let buffer = device
            .runtime()
            .zeros::<bf16>(layout.total_elements.max(1))
            .map_err(device_error)?;
        Ok(Self {
            buffer,
            position: 0,
            upsample_primed: vec![false; vocoder.upsample.len()],
            decoder_primed: vec![false; vocoder.decoder_blocks.len()],
        })
    }

    /// Clear carried KV rings and convolution tails to zero for reuse on a new audio stream.
    ///
    /// # Errors
    /// Returns a backend error if zeroing device state fails.
    pub fn reset(&mut self, device: &CudaDevice) -> Result<()> {
        let zeros = device
            .runtime()
            .zeros::<bf16>(self.buffer.len())
            .map_err(device_error)?;
        self.buffer = zeros;
        self.position = 0;
        self.upsample_primed.fill(false);
        self.decoder_primed.fill(false);
        Ok(())
    }
}

/// Reusable per-step device buffers sized up to `max_chunk_frames` codec frames.
pub struct VocoderWorkspace {
    pub(super) max_chunk_frames: usize,
    pub(super) codes_staging: Staging<u32>,
    pub(super) codes: Allocation<u32>,
    pub(super) hidden: Allocation<bf16>,
    pub(super) normed: Allocation<bf16>,
    pub(super) qkv: Allocation<bf16>,
    pub(super) q: Allocation<bf16>,
    pub(super) attn_out: Allocation<bf16>,
    pub(super) mlp_gate_up: Allocation<bf16>,
    pub(super) mlp_act: Allocation<bf16>,
    pub(super) act_a: Allocation<bf16>,
    pub(super) act_b: Allocation<bf16>,
    pub(super) res_act: Allocation<bf16>,
    pub(super) res_tmp: Allocation<bf16>,
    pub(super) convnext_mid: Allocation<bf16>,
    pub(super) col_or_pairs: Allocation<bf16>,
    pub(super) tail_scratch: Allocation<bf16>,
    pub(super) pcm_out: Allocation<f32>,
}

struct ExtentRequirement {
    max_stage_act: usize,
    max_res_act: usize,
    max_res_tmp: usize,
    max_convnext_mid: usize,
    max_col_or_pairs: usize,
    max_tail: usize,
}

fn measure_extents(vocoder: &StreamingVocoder, max_frames: usize) -> Result<ExtentRequirement> {
    let mut len = max_frames;
    let mut req = ExtentRequirement {
        max_stage_act: len * vocoder.pre_transformer.hidden_size,
        max_res_act: 1,
        max_res_tmp: 1,
        max_convnext_mid: 1,
        max_col_or_pairs: 1,
        max_tail: vocoder.input_conv.tail_elements()?,
    };
    for stage in &vocoder.upsample {
        if stage.transconv.carries_prev_frame() {
            req.max_col_or_pairs = req
                .max_col_or_pairs
                .max(len * PAIR_FACTORS * stage.transconv.in_channels);
        }
        len *= stage.transconv.stride;
        let cn = &stage.convnext;
        req.max_stage_act = req.max_stage_act.max(len * cn.channels);
        req.max_res_act = req.max_res_act.max(len * cn.channels);
        req.max_res_tmp = req.max_res_tmp.max(len * cn.channels);
        req.max_convnext_mid = req.max_convnext_mid.max(len * cn.intermediate);
        req.max_tail = req.max_tail.max(cn.dwconv.tail_elements()?);
    }
    req.max_stage_act = req.max_stage_act.max(len * vocoder.input_conv.out_channels);
    req.max_col_or_pairs = req
        .max_col_or_pairs
        .max(len * vocoder.input_conv.kernel * vocoder.input_conv.in_channels);
    for block in &vocoder.decoder_blocks {
        req.max_stage_act = req.max_stage_act.max(len * block.transconv.in_channels);
        if block.transconv.carries_prev_frame() {
            req.max_col_or_pairs = req
                .max_col_or_pairs
                .max(len * PAIR_FACTORS * block.transconv.in_channels);
        }
        len *= block.transconv.stride;
        req.max_stage_act = req.max_stage_act.max(len * block.transconv.out_channels);
        for res in &block.residuals {
            let c1 = &res.conv1;
            let c2 = &res.conv2;
            req.max_res_act = req.max_res_act.max(len * c1.out_channels);
            req.max_res_tmp = req.max_res_tmp.max(len * c1.out_channels);
            req.max_col_or_pairs = req
                .max_col_or_pairs
                .max(len * c1.kernel * c1.in_channels)
                .max(len * c2.kernel * c2.in_channels);
            req.max_tail = req
                .max_tail
                .max(c1.tail_elements()?)
                .max(c2.tail_elements()?);
        }
    }
    req.max_tail = req.max_tail.max(vocoder.output_conv.tail_elements()?);
    Ok(req)
}

impl VocoderWorkspace {
    pub(super) fn new(
        device: &CudaDevice,
        vocoder: &StreamingVocoder,
        max_chunk_frames: usize,
    ) -> Result<Self> {
        if max_chunk_frames == 0 {
            return Err(Error::invalid(
                "vocoder workspace max_chunk_frames must be positive",
            ));
        }
        let runtime = device.runtime();
        let pt = &vocoder.pre_transformer;
        let max_codes = max_chunk_frames * vocoder.embedding.num_quantizers;
        let q_cols = pt.num_heads * pt.head_dim;
        let qkv_cols = (pt.num_heads + PAIR_FACTORS * pt.kv_heads) * pt.head_dim;
        let req = measure_extents(vocoder, max_chunk_frames)?;
        let total_samples = vocoder.output_samples(max_chunk_frames, true)?;
        Ok(Self {
            max_chunk_frames,
            codes_staging: runtime
                .staging(max_codes, CODE_STAGING_SLOTS)
                .map_err(device_error)?,
            codes: runtime.zeros(max_codes.max(1)).map_err(device_error)?,
            hidden: runtime
                .zeros((max_chunk_frames * pt.hidden_size).max(1))
                .map_err(device_error)?,
            normed: runtime
                .zeros((max_chunk_frames * pt.hidden_size).max(1))
                .map_err(device_error)?,
            qkv: runtime
                .zeros((max_chunk_frames * qkv_cols).max(1))
                .map_err(device_error)?,
            q: runtime
                .zeros((max_chunk_frames * q_cols).max(1))
                .map_err(device_error)?,
            attn_out: runtime
                .zeros((max_chunk_frames * q_cols).max(1))
                .map_err(device_error)?,
            mlp_gate_up: runtime
                .zeros((max_chunk_frames * PAIR_FACTORS * pt.intermediate_size).max(1))
                .map_err(device_error)?,
            mlp_act: runtime
                .zeros((max_chunk_frames * pt.intermediate_size).max(1))
                .map_err(device_error)?,
            act_a: runtime
                .zeros(req.max_stage_act.max(1))
                .map_err(device_error)?,
            act_b: runtime
                .zeros(req.max_stage_act.max(1))
                .map_err(device_error)?,
            res_act: runtime
                .zeros(req.max_res_act.max(1))
                .map_err(device_error)?,
            res_tmp: runtime
                .zeros(req.max_res_tmp.max(1))
                .map_err(device_error)?,
            convnext_mid: runtime
                .zeros(req.max_convnext_mid.max(1))
                .map_err(device_error)?,
            col_or_pairs: runtime
                .zeros(req.max_col_or_pairs.max(1))
                .map_err(device_error)?,
            tail_scratch: runtime.zeros(req.max_tail.max(1)).map_err(device_error)?,
            pcm_out: runtime.zeros(total_samples.max(1)).map_err(device_error)?,
        })
    }
}
