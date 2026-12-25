//! Streaming speech synthesis worker backing `/v1/omni/sessions` on CUDA and Metal.
use super::embeddings::EmbedTable;
#[cfg(cuda_backend)]
use infer_backend_cuda::resident::talker::{CudaTalker, CudaTalkerState, FrameSampling};
#[cfg(cuda_backend)]
use infer_backend_cuda::resident::vocoder::{CudaVocoder, CudaVocoderState};
#[cfg(metal_backend)]
use infer_backend_metal::{MetalTalker, MetalTalkerState, MetalVocoder, MetalVocoderState};
use infer_core::{Error, RequestId, Result};
use infer_model_input::TextAssets;
#[cfg(metal_backend)]
use infer_model_input::talker::TalkerSampler;
use infer_model_input::talker::{
    CodecSamplingConfig, TalkerPromptConfig, TalkerPromptInputs, TalkerPromptRow, TalkerRowSource,
    build_talker_prompt_plan,
};
use infer_realtime::{EngineEvent, TALKER_FRAME_SAMPLES_24K};
use serde::Deserialize;
use std::collections::{BTreeMap, VecDeque};
use std::fs::read;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, warn};

const TALKER_CONFIG_FILE: &str = "config.json";
const DEFAULT_MAX_TALKER_SEQ: usize = 1024;
const DEFAULT_MAX_TALKER_PREFILL: usize = 512;
const DEFAULT_MAX_SPEECH_FRAMES: usize = 600;
const TALKER_KV_HEADROOM: usize = 16;
const ASSISTANT_HEADER_TOKENS: usize = 3;
const FIRST_VOCODER_CHUNK_FRAMES: usize = 2;
const STEADY_VOCODER_CHUNK_FRAMES: usize = 4;
const SPEECH_JOB_QUEUE_CAPACITY: usize = 8;
const DEFAULT_SUPPRESS_TAIL_TOKENS: usize = 1024;
const DEFAULT_CODEC_VOCAB_SIZE: usize = 3072;
const THINKER_EMBED_CANDIDATES: &[&str] = &[
    "model.embed_tokens.weight",
    "thinker.model.embed_tokens.weight",
    "embed_tokens.weight",
];
const TALKER_CODEC_EMBED_CANDIDATES: &[&str] = &[
    "model.codec_embedding.weight",
    "talker.model.codec_embedding.weight",
    "codec_embedding.weight",
];
const DEFAULT_TTS_PAD: &str = "<tts_pad>";
const DEFAULT_TTS_BOS: &str = "<tts_text_bos>";
const DEFAULT_TTS_EOS: &str = "<tts_text_eod>";
const IM_START_TOKEN: &str = "<|im_start|>";
const ASSISTANT_ROLE_TEXT: &str = "assistant\n";
const DEFAULT_SPEAKER_NAME: &str = "chelsie";
const MROPE_AXES: usize = 3;

/// Parsed speech-decoder metadata needed to build prompt plans and resolve speakers.
#[derive(Debug, Clone, Deserialize)]
pub struct TalkerMeta {
    pub(crate) accept_hidden_layer: usize,
    pub(crate) thinker_hidden_size: usize,
    pub(crate) num_code_groups: usize,
    pub(crate) codec_bos_id: u32,
    pub(crate) codec_eos_token_id: u32,
    pub(crate) codec_pad_id: u32,
    pub(crate) codec_nothink_id: u32,
    pub(crate) codec_think_bos_id: u32,
    pub(crate) codec_think_eos_id: u32,
    #[serde(default)]
    pub(crate) speaker_id: BTreeMap<String, u32>,
}

impl TalkerMeta {
    pub(crate) fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join(TALKER_CONFIG_FILE);
        let bytes =
            read(&path).map_err(|e| Error::invalid(format!("read {}: {e}", path.display())))?;
        serde_json::from_slice(&bytes)
            .map_err(|e| Error::invalid(format!("parse {}: {e}", path.display())))
    }

    pub(crate) fn resolve_speaker_id(&self, name: &str) -> Result<u32> {
        let key = name.to_ascii_lowercase();
        if let Some(&id) = self.speaker_id.get(&key) {
            return Ok(id);
        }
        if let Some(&id) = self.speaker_id.get(DEFAULT_SPEAKER_NAME) {
            return Ok(id);
        }
        self.speaker_id
            .values()
            .next()
            .copied()
            .ok_or_else(|| Error::invalid(format!("unknown speaker `{name}` and no default")))
    }
}

/// Tokenizer special token IDs used by the thinker prompt and talker row schedule.
#[derive(Debug, Clone, Copy)]
pub struct TextSpecialIds {
    pub(crate) tts_pad: u32,
    pub(crate) tts_bos: u32,
    pub(crate) tts_eos: u32,
    pub(crate) assistant_header: [u32; ASSISTANT_HEADER_TOKENS],
}

impl TextSpecialIds {
    pub(crate) fn resolve(assets: &TextAssets) -> Result<Self> {
        let one = |marker: &str| -> Result<u32> {
            let ids = assets.encode(marker, false)?;
            ids.first()
                .copied()
                .filter(|_| ids.len() == 1)
                .ok_or_else(|| Error::invalid(format!("expected single token for {marker}")))
        };
        let im_start = one(IM_START_TOKEN)?;
        let header_tail = assets.encode(ASSISTANT_ROLE_TEXT, false)?;
        if header_tail.len() < 2 {
            return Err(Error::invalid(
                "assistant header tokenization produced fewer than 2 tokens",
            ));
        }
        Ok(Self {
            tts_pad: one(DEFAULT_TTS_PAD)?,
            tts_bos: one(DEFAULT_TTS_BOS)?,
            tts_eos: one(DEFAULT_TTS_EOS)?,
            assistant_header: [im_start, header_tail[0], header_tail[1]],
        })
    }
}

/// One queued turn synthesis request executed by the dedicated speech worker thread.
pub struct SpeechJob {
    pub(crate) request_id: RequestId,
    pub(crate) speaker: String,
    pub(crate) user_prompt_tokens: Vec<u32>,
    pub(crate) token_rx: mpsc::Receiver<u32>,
    pub(crate) event_tx: mpsc::Sender<EngineEvent>,
    pub(crate) cancel_flag: Arc<AtomicBool>,
    pub(crate) done_tx: oneshot::Sender<Result<()>>,
}

/// Handle to the bounded background GPU speech worker (`talker` + `code2wav`).
pub struct SpeechWorker {
    tx: Option<mpsc::Sender<SpeechJob>>,
    handle: Option<JoinHandle<()>>,
}

impl SpeechWorker {
    /// Load `talker`, `code2wav`, and embedding tables, then start the dedicated worker thread.
    ///
    /// # Errors
    /// Returns an error if config parsing, weight loading, or thread creation fails.
    pub(crate) fn start(
        device_index: usize,
        thinker_dir: &Path,
        talker_dir: &Path,
        code2wav_dir: &Path,
        special: TextSpecialIds,
    ) -> Result<(Self, mpsc::Sender<SpeechJob>)> {
        let meta = TalkerMeta::from_dir(talker_dir)?;
        let thinker_embeds = EmbedTable::open_first(thinker_dir, THINKER_EMBED_CANDIDATES)?;
        let codec_embeds = EmbedTable::open_first(talker_dir, TALKER_CODEC_EMBED_CANDIDATES)?;
        if thinker_embeds.width() != meta.thinker_hidden_size {
            return Err(Error::invalid(format!(
                "thinker embed width {} != talker thinker_hidden_size {}",
                thinker_embeds.width(),
                meta.thinker_hidden_size
            )));
        }
        let mut synth = SpeechSynthesizer::open(
            device_index,
            talker_dir,
            code2wav_dir,
            meta,
            special,
            thinker_embeds,
            codec_embeds,
        )?;
        let (tx, mut rx) = mpsc::channel::<SpeechJob>(SPEECH_JOB_QUEUE_CAPACITY);
        let sender = tx.clone();
        let handle = thread::Builder::new()
            .name("infer-omni-speech".to_owned())
            .spawn(move || {
                while let Some(job) = rx.blocking_recv() {
                    let cancel = Arc::clone(&job.cancel_flag);
                    let request_id = job.request_id;
                    let result = synth.run_job(job, &cancel);
                    if let Err(ref err) = result {
                        warn!(request = request_id.get(), error = %err, "omni speech synthesis failed");
                    }
                }
            })
            .map_err(|e| Error::invalid(format!("spawn speech worker thread: {e}")))?;
        Ok((
            Self {
                tx: Some(tx),
                handle: Some(handle),
            },
            sender,
        ))
    }
}

impl Drop for SpeechWorker {
    fn drop(&mut self) {
        // Close the command channel before joining so the worker exits cleanly instead of hanging.
        drop(self.tx.take());
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

enum SpeechBackend {
    #[cfg(cuda_backend)]
    Cuda {
        talker: CudaTalker,
        vocoder: CudaVocoder,
        t_state: CudaTalkerState,
        v_state: CudaVocoderState,
        t_max_rows: usize,
        t_max_seq: usize,
    },
    #[cfg(metal_backend)]
    Metal {
        talker: MetalTalker,
        vocoder: MetalVocoder,
        t_state: MetalTalkerState,
        v_state: MetalVocoderState,
        t_max_rows: usize,
        t_max_seq: usize,
    },
}

impl SpeechBackend {
    fn open(device_index: usize, talker_dir: &Path, code2wav_dir: &Path) -> Result<Self> {
        #[cfg(cuda_backend)]
        let mut backend = {
            let talker = CudaTalker::open_dir(device_index, talker_dir, "")?;
            let vocoder = CudaVocoder::open_dir(device_index, code2wav_dir)?;
            let t_state =
                talker.new_state(1, DEFAULT_MAX_TALKER_PREFILL, DEFAULT_MAX_TALKER_SEQ)?;
            let v_state = vocoder.new_state(STEADY_VOCODER_CHUNK_FRAMES)?;
            Self::Cuda {
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows: DEFAULT_MAX_TALKER_PREFILL,
                t_max_seq: DEFAULT_MAX_TALKER_SEQ,
            }
        };
        #[cfg(all(not(cuda_backend), metal_backend))]
        let mut backend = {
            let _ = device_index;
            let talker = MetalTalker::open_dir(talker_dir, "")?;
            let vocoder = MetalVocoder::open_dir(code2wav_dir)?;
            let t_state = talker.new_state(DEFAULT_MAX_TALKER_PREFILL, DEFAULT_MAX_TALKER_SEQ)?;
            let v_state = vocoder.new_state(STEADY_VOCODER_CHUNK_FRAMES)?;
            Self::Metal {
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows: DEFAULT_MAX_TALKER_PREFILL,
                t_max_seq: DEFAULT_MAX_TALKER_SEQ,
            }
        };
        #[cfg(all(not(cuda_backend), not(metal_backend)))]
        {
            let _ = (device_index, talker_dir, code2wav_dir);
            return Err(Error::unsupported(
                "omni speech synthesis requires CUDA or Metal backend",
            ));
        }
        #[cfg(any(cuda_backend, metal_backend))]
        {
            backend.warmup()?;
            Ok(backend)
        }
    }

    #[cfg(any(cuda_backend, metal_backend))]
    fn warmup(&mut self) -> Result<()> {
        match self {
            #[cfg(cuda_backend)]
            Self::Cuda {
                talker,
                vocoder,
                t_state,
                v_state,
                ..
            } => {
                let hidden = talker.config().hidden_size;
                let groups = talker.config().num_code_groups;
                let zero_emb = vec![0.0_f32; hidden];
                let _ = talker.prefill(t_state, &zero_emb, &[[0, 0, 0]])?;
                let _ = talker.step_frame_batched(
                    t_state,
                    1,
                    &zero_emb,
                    FrameSampling::greedy(0, 0, 0),
                    false,
                )?;
                let mut pcm = Vec::new();
                for chunk in [FIRST_VOCODER_CHUNK_FRAMES, STEADY_VOCODER_CHUNK_FRAMES] {
                    let codes = vec![0_u32; chunk * groups];
                    pcm.clear();
                    vocoder.decode_pcm16_into(v_state, &codes, chunk, &mut pcm)?;
                }
                vocoder.reset_state(v_state)?;
                Ok(())
            }
            #[cfg(metal_backend)]
            Self::Metal {
                talker,
                vocoder,
                t_state,
                v_state,
                ..
            } => {
                let hidden = talker.config().hidden_size;
                let groups = talker.config().num_code_groups;
                let zero_emb = vec![0.0_f32; hidden];
                let (last_h, _) = talker.prefill(t_state, &zero_emb, &[[0, 0, 0]])?;
                let (_, next_emb) = talker.predict_codes_and_next_embed(
                    t_state,
                    &last_h,
                    0,
                    &zero_emb,
                    |_, _| Ok(0),
                )?;
                let _ = talker.decode_step(t_state, &next_emb, &[[1, 1, 1]])?;
                let mut pcm = Vec::new();
                let codes = vec![0_u32; FIRST_VOCODER_CHUNK_FRAMES * groups];
                vocoder.decode_pcm16_into(v_state, &codes, FIRST_VOCODER_CHUNK_FRAMES, &mut pcm)?;
                v_state.reset()?;
                Ok(())
            }
        }
    }

    fn project_text(&self, rows: &[f32], count: usize) -> Result<Vec<f32>> {
        match self {
            #[cfg(cuda_backend)]
            Self::Cuda { talker, .. } => talker.project_text(rows, count),
            #[cfg(metal_backend)]
            Self::Metal { talker, .. } => talker.project_text(rows, count),
        }
    }

    const fn vocab_size(&self) -> usize {
        match self {
            #[cfg(cuda_backend)]
            Self::Cuda { talker, .. } => talker.config().vocab_size,
            #[cfg(metal_backend)]
            Self::Metal { talker, .. } => talker.config().vocab_size,
        }
    }

    const fn hidden_size(&self) -> usize {
        match self {
            #[cfg(cuda_backend)]
            Self::Cuda { talker, .. } => talker.config().hidden_size,
            #[cfg(metal_backend)]
            Self::Metal { talker, .. } => talker.config().hidden_size,
        }
    }
}

struct SpeechSynthesizer {
    backend: SpeechBackend,
    meta: TalkerMeta,
    special: TextSpecialIds,
    thinker_embeds: EmbedTable,
    codec_embeds: EmbedTable,
    tts_pad_proj: Vec<f32>,
    tts_bos_proj: Vec<f32>,
    tts_eos_proj: Vec<f32>,
}

impl SpeechSynthesizer {
    fn open(
        device_index: usize,
        talker_dir: &Path,
        code2wav_dir: &Path,
        meta: TalkerMeta,
        special: TextSpecialIds,
        thinker_embeds: EmbedTable,
        codec_embeds: EmbedTable,
    ) -> Result<Self> {
        let backend = SpeechBackend::open(device_index, talker_dir, code2wav_dir)?;
        let pad_raw = thinker_embeds.lookup_row(special.tts_pad)?;
        let bos_raw = thinker_embeds.lookup_row(special.tts_bos)?;
        let eos_raw = thinker_embeds.lookup_row(special.tts_eos)?;
        let tts_pad_proj = backend.project_text(&pad_raw, 1)?;
        let start_proj = backend.project_text(&bos_raw, 1)?;
        let end_proj = backend.project_text(&eos_raw, 1)?;
        Ok(Self {
            backend,
            meta,
            special,
            thinker_embeds,
            codec_embeds,
            tts_pad_proj,
            tts_bos_proj: start_proj,
            tts_eos_proj: end_proj,
        })
    }

    fn run_job(&mut self, mut job: SpeechJob, cancel: &AtomicBool) -> Result<()> {
        let result = self.synthesize_inner(&mut job, cancel);
        let send_res = match &result {
            Ok(()) => Ok(()),
            Err(err) => Err(err.clone()),
        };
        let _ = job.done_tx.send(send_res);
        result
    }

    fn synthesize_inner(&mut self, job: &mut SpeechJob, cancel: &AtomicBool) -> Result<()> {
        let Some(first_text_tok) = job.token_rx.blocking_recv() else {
            return Ok(());
        };
        if cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let speaker_id = self.meta.resolve_speaker_id(&job.speaker)?;
        let prompt_cfg = TalkerPromptConfig {
            accept_hidden_layer: self.meta.accept_hidden_layer,
            speaker_id,
            tts_bos_token_id: self.special.tts_bos,
            tts_eos_token_id: self.special.tts_eos,
            tts_pad_token_id: self.special.tts_pad,
            codec_bos_id: self.meta.codec_bos_id,
            codec_eos_token_id: self.meta.codec_eos_token_id,
            codec_pad_id: self.meta.codec_pad_id,
            codec_nothink_id: self.meta.codec_nothink_id,
            codec_think_bos_id: self.meta.codec_think_bos_id,
            codec_think_eos_id: self.meta.codec_think_eos_id,
        };
        let user_tokens = job
            .user_prompt_tokens
            .strip_suffix(&self.special.assistant_header)
            .unwrap_or(&job.user_prompt_tokens);
        let user_len = user_tokens.len();
        let user_pos: Vec<usize> = (0..user_len).collect();
        let user_mask = vec![false; user_len];
        let mut assistant_tokens = Vec::with_capacity(self.special.assistant_header.len() + 1);
        assistant_tokens.extend_from_slice(&self.special.assistant_header);
        assistant_tokens.push(first_text_tok);
        let assistant_pos: Vec<usize> = (0..assistant_tokens.len()).collect();
        let plan = build_talker_prompt_plan(
            &prompt_cfg,
            TalkerPromptInputs {
                user_multimodal_mask: &user_mask,
                user_positions: &user_pos,
                assistant_positions: &assistant_pos,
                user_pos_3d: None,
            },
        )?;
        let (prefill_embeds, pos_3d) =
            self.build_prefill_embeds(&plan.prefill_rows, user_tokens, &assistant_tokens)?;
        let suppress_tail = self
            .backend
            .vocab_size()
            .saturating_sub(DEFAULT_CODEC_VOCAB_SIZE.saturating_sub(DEFAULT_SUPPRESS_TAIL_TOKENS))
            .min(DEFAULT_SUPPRESS_TAIL_TOKENS);
        let mut pending_text: VecDeque<Vec<f32>> = VecDeque::new();
        let mut text_closed = false;
        let mut emit_ctx = AudioEmitter {
            request_id: job.request_id,
            groups: self.meta.num_code_groups,
            event_tx: &job.event_tx,
            cancel,
            frame_codes: Vec::with_capacity(
                STEADY_VOCODER_CHUNK_FRAMES * self.meta.num_code_groups,
            ),
            queued_frames: 0,
            first_flushed: false,
            pcm_scratch: Vec::new(),
            pcm_remainder: Vec::new(),
        };
        let sampling_cfg = CodecSamplingConfig::default();
        self.drive_stream(
            job.request_id,
            &prefill_embeds,
            &pos_3d,
            suppress_tail,
            &sampling_cfg,
            &mut job.token_rx,
            &mut pending_text,
            &mut text_closed,
            &mut emit_ctx,
            cancel,
        )
    }

    fn build_prefill_embeds(
        &self,
        rows: &[TalkerPromptRow],
        user_tokens: &[u32],
        assistant_tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<[u32; MROPE_AXES]>)> {
        let h = self.backend.hidden_size();
        let in_w = self.thinker_embeds.width();
        let mut raw_text_rows = Vec::with_capacity(rows.len() * in_w);
        let mut projected_indices = Vec::new();
        let mut raw_row = vec![0.0_f32; in_w];
        for (idx, row) in rows.iter().enumerate() {
            match row.text_source {
                TalkerRowSource::TextProjection { thinker_pos } => {
                    let tok = if idx < user_tokens.len() {
                        user_tokens[thinker_pos]
                    } else {
                        assistant_tokens[thinker_pos]
                    };
                    self.thinker_embeds.lookup_into(tok, &mut raw_row)?;
                    raw_text_rows.extend_from_slice(&raw_row);
                    projected_indices.push(idx);
                }
                TalkerRowSource::HiddenProjection { thinker_pos } => {
                    self.thinker_embeds
                        .lookup_into(user_tokens[thinker_pos], &mut raw_row)?;
                    raw_text_rows.extend_from_slice(&raw_row);
                    projected_indices.push(idx);
                }
                TalkerRowSource::TtsPad | TalkerRowSource::TtsBos | TalkerRowSource::TtsEos => {}
            }
        }
        let proj_count = projected_indices.len();
        let projected = self.backend.project_text(&raw_text_rows, proj_count)?;
        let mut out = vec![0.0_f32; rows.len() * h];
        let mut proj_cursor = 0usize;
        let mut codec_row = vec![0.0_f32; h];
        let mut pos_3d = Vec::with_capacity(rows.len());
        for (idx, row) in rows.iter().enumerate() {
            let dst = &mut out[idx * h..(idx + 1) * h];
            match row.text_source {
                TalkerRowSource::TextProjection { .. }
                | TalkerRowSource::HiddenProjection { .. } => {
                    dst.copy_from_slice(&projected[proj_cursor * h..(proj_cursor + 1) * h]);
                    proj_cursor += 1;
                }
                TalkerRowSource::TtsPad => dst.copy_from_slice(&self.tts_pad_proj),
                TalkerRowSource::TtsBos => dst.copy_from_slice(&self.tts_bos_proj),
                TalkerRowSource::TtsEos => dst.copy_from_slice(&self.tts_eos_proj),
            }
            if let Some(codec_id) = row.codec_token {
                self.codec_embeds.lookup_into(codec_id, &mut codec_row)?;
                for (d, c) in dst.iter_mut().zip(&codec_row) {
                    *d += *c;
                }
            }
            pos_3d.push(row.pos_3d);
        }
        Ok((out, pos_3d))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Explicit streaming synthesis loop operands"
    )]
    fn drive_stream(
        &mut self,
        request_id: RequestId,
        prefill_embeds: &[f32],
        pos_3d: &[[u32; MROPE_AXES]],
        suppress_tail: usize,
        sampling_cfg: &CodecSamplingConfig,
        token_rx: &mut mpsc::Receiver<u32>,
        pending_text: &mut VecDeque<Vec<f32>>,
        text_closed: &mut bool,
        emitter: &mut AudioEmitter<'_>,
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut ctx = StreamLoop {
            request_id,
            prefill_embeds,
            pos_3d,
            suppress_tail,
            sampling_cfg,
            token_rx,
            pending_text,
            text_closed,
            emitter,
            cancel,
        };
        match &mut self.backend {
            #[cfg(cuda_backend)]
            SpeechBackend::Cuda {
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows,
                t_max_seq,
            } => drive_cuda_inner(
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows,
                t_max_seq,
                &self.thinker_embeds,
                &self.tts_pad_proj,
                &self.tts_eos_proj,
                self.meta.codec_eos_token_id,
                &mut ctx,
            ),
            #[cfg(metal_backend)]
            SpeechBackend::Metal {
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows,
                t_max_seq,
            } => drive_metal_inner(
                talker,
                vocoder,
                t_state,
                v_state,
                t_max_rows,
                t_max_seq,
                &self.thinker_embeds,
                &self.tts_pad_proj,
                &self.tts_eos_proj,
                self.meta.codec_eos_token_id,
                &mut ctx,
            ),
        }
    }
}

#[cfg(cuda_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "Disjoint backend and synthesizer borrows"
)]
fn drive_cuda_inner(
    talker: &CudaTalker,
    vocoder: &CudaVocoder,
    t_state: &mut CudaTalkerState,
    v_state: &mut CudaVocoderState,
    t_max_rows: &mut usize,
    t_max_seq: &mut usize,
    thinker_embeds: &EmbedTable,
    tts_pad_proj: &[f32],
    tts_eos_proj: &[f32],
    eos_id: u32,
    ctx: &mut StreamLoop<'_, '_>,
) -> Result<()> {
    let need_rows = ctx.pos_3d.len() + TALKER_KV_HEADROOM;
    let need_seq = ctx.pos_3d.len() + DEFAULT_MAX_SPEECH_FRAMES + TALKER_KV_HEADROOM;
    if need_rows > *t_max_rows || need_seq > *t_max_seq {
        let new_rows = (*t_max_rows).max(need_rows);
        let new_seq = (*t_max_seq).max(need_seq);
        *t_state = talker.new_state(1, new_rows, new_seq)?;
        *t_max_rows = new_rows;
        *t_max_seq = new_seq;
    }
    vocoder.reset_state(v_state)?;
    let _ = talker.prefill(t_state, ctx.prefill_embeds, ctx.pos_3d)?;
    for frame in 0..DEFAULT_MAX_SPEECH_FRAMES {
        if ctx.cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let Some(trailing) = pop_trailing_embed_with(
            thinker_embeds,
            tts_pad_proj,
            tts_eos_proj,
            |raw| talker.project_text(raw, 1),
            ctx.token_rx,
            ctx.pending_text,
            ctx.text_closed,
            ctx.cancel,
        )?
        else {
            return Ok(());
        };
        let frame_idx = u64::try_from(frame).map_err(|_| Error::invalid("frame index overflow"))?;
        let code0_top_k = u32::try_from(ctx.sampling_cfg.code0_top_k)
            .map_err(|_| Error::invalid("code0_top_k overflow"))?;
        let pred_top_k = u32::try_from(ctx.sampling_cfg.predictor_top_k)
            .map_err(|_| Error::invalid("pred_top_k overflow"))?;
        let sampling = FrameSampling {
            suppress_tail: ctx.suppress_tail,
            eos_id,
            code0_temperature: ctx.sampling_cfg.code0_temperature,
            code0_top_k,
            code0_top_p: ctx.sampling_cfg.code0_top_p,
            code0_rep_penalty: ctx.sampling_cfg.code0_repetition_penalty,
            pred_temperature: ctx.sampling_cfg.predictor_temperature,
            pred_top_k,
            pred_top_p: ctx.sampling_cfg.predictor_top_p,
            greedy: ctx.sampling_cfg.greedy,
            request_id_base: ctx.request_id.get(),
            frame_idx,
        };
        let (codes, _) = talker.step_frame_batched(t_state, 1, &trailing, sampling, false)?;
        let primary = codes.first().copied().unwrap_or(eos_id);
        if primary == eos_id {
            break;
        }
        ctx.emitter.push_frame(&codes, |chunk, count, out| {
            vocoder.decode_pcm16_into(v_state, chunk, count, out)
        })?;
    }
    if !ctx.cancel.load(Ordering::Acquire) {
        ctx.emitter
            .flush_all(|chunk, count, out| vocoder.decode_pcm16_into(v_state, chunk, count, out))?;
    }
    debug!(
        request = ctx.request_id.get(),
        "CUDA speech synthesis finished"
    );
    Ok(())
}

#[cfg(metal_backend)]
#[expect(
    clippy::too_many_arguments,
    reason = "Disjoint backend and synthesizer borrows"
)]
fn drive_metal_inner(
    talker: &MetalTalker,
    vocoder: &MetalVocoder,
    t_state: &mut MetalTalkerState,
    v_state: &mut MetalVocoderState,
    t_max_rows: &mut usize,
    t_max_seq: &mut usize,
    thinker_embeds: &EmbedTable,
    tts_pad_proj: &[f32],
    tts_eos_proj: &[f32],
    eos_id: u32,
    ctx: &mut StreamLoop<'_, '_>,
) -> Result<()> {
    let need_rows = ctx.pos_3d.len() + TALKER_KV_HEADROOM;
    let need_seq = ctx.pos_3d.len() + DEFAULT_MAX_SPEECH_FRAMES + TALKER_KV_HEADROOM;
    if need_rows > *t_max_rows || need_seq > *t_max_seq {
        let new_rows = (*t_max_rows).max(need_rows);
        let new_seq = (*t_max_seq).max(need_seq);
        *t_state = talker.new_state(new_rows, new_seq)?;
        *t_max_rows = new_rows;
        *t_max_seq = new_seq;
    }
    v_state.reset()?;
    let (mut last_h, mut logits0) = talker.prefill(t_state, ctx.prefill_embeds, ctx.pos_3d)?;
    let mut sampler = TalkerSampler::new(*ctx.sampling_cfg);
    let mut code0_history = Vec::new();
    for frame in 0..DEFAULT_MAX_SPEECH_FRAMES {
        if ctx.cancel.load(Ordering::Acquire) {
            return Ok(());
        }
        let frame_idx = u64::try_from(frame).map_err(|_| Error::invalid("frame index overflow"))?;
        let primary =
            sampler.sample_code0_into(&logits0, &code0_history, ctx.request_id.get(), frame_idx)?;
        if primary == eos_id {
            break;
        }
        code0_history.push(primary);
        let Some(trailing) = pop_trailing_embed_with(
            thinker_embeds,
            tts_pad_proj,
            tts_eos_proj,
            |raw| talker.project_text(raw, 1),
            ctx.token_rx,
            ctx.pending_text,
            ctx.text_closed,
            ctx.cancel,
        )?
        else {
            return Ok(());
        };
        let (frame_codes, next_emb) = talker.predict_codes_and_next_embed(
            t_state,
            &last_h,
            primary,
            &trailing,
            |logits, group| {
                let group_u64 =
                    u64::try_from(group).map_err(|_| Error::invalid("group index overflow"))?;
                sampler.sample_residual_into(logits, ctx.request_id.get(), frame_idx, group_u64)
            },
        )?;
        ctx.emitter.push_frame(&frame_codes, |chunk, count, out| {
            vocoder.decode_pcm16_into(v_state, chunk, count, out)
        })?;
        let pos = u32::try_from(ctx.pos_3d.len() + frame)
            .map_err(|_| Error::invalid("talker position overflow"))?;
        (last_h, logits0) = talker.decode_step(t_state, &next_emb, &[[pos, pos, pos]])?;
    }
    if !ctx.cancel.load(Ordering::Acquire) {
        ctx.emitter
            .flush_all(|chunk, count, out| vocoder.decode_pcm16_into(v_state, chunk, count, out))?;
    }
    debug!(
        request = ctx.request_id.get(),
        "Metal speech synthesis finished"
    );
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "Borrowed synthesizer state without double-borrow"
)]
fn pop_trailing_embed_with(
    thinker_embeds: &EmbedTable,
    tts_pad_proj: &[f32],
    tts_eos_proj: &[f32],
    project: impl FnOnce(&[f32]) -> Result<Vec<f32>>,
    token_rx: &mut mpsc::Receiver<u32>,
    pending_text: &mut VecDeque<Vec<f32>>,
    text_closed: &mut bool,
    cancel: &AtomicBool,
) -> Result<Option<Vec<f32>>> {
    if pending_text.is_empty() && !*text_closed {
        if cancel.load(Ordering::Acquire) {
            return Ok(None);
        }
        if let Some(tok) = token_rx.blocking_recv() {
            let raw = thinker_embeds.lookup_row(tok)?;
            let proj = project(&raw)?;
            pending_text.push_back(proj);
        } else {
            *text_closed = true;
            if cancel.load(Ordering::Acquire) {
                return Ok(None);
            }
            pending_text.push_back(tts_eos_proj.to_vec());
        }
    }
    Ok(Some(
        pending_text
            .pop_front()
            .unwrap_or_else(|| tts_pad_proj.to_vec()),
    ))
}

struct StreamLoop<'a, 'b> {
    request_id: RequestId,
    prefill_embeds: &'a [f32],
    pos_3d: &'a [[u32; MROPE_AXES]],
    #[cfg_attr(
        not(cuda_backend),
        expect(
            dead_code,
            reason = "CUDA kernel takes suppress_tail explicitly; Metal reads it from TalkerSampler"
        )
    )]
    suppress_tail: usize,
    sampling_cfg: &'a CodecSamplingConfig,
    token_rx: &'a mut mpsc::Receiver<u32>,
    pending_text: &'a mut VecDeque<Vec<f32>>,
    text_closed: &'a mut bool,
    emitter: &'a mut AudioEmitter<'b>,
    cancel: &'a AtomicBool,
}

struct AudioEmitter<'a> {
    request_id: RequestId,
    groups: usize,
    event_tx: &'a mpsc::Sender<EngineEvent>,
    cancel: &'a AtomicBool,
    frame_codes: Vec<u32>,
    queued_frames: usize,
    first_flushed: bool,
    pcm_scratch: Vec<i16>,
    pcm_remainder: Vec<i16>,
}

impl AudioEmitter<'_> {
    fn push_frame(
        &mut self,
        codes: &[u32],
        decode: impl FnOnce(&[u32], usize, &mut Vec<i16>) -> Result<()>,
    ) -> Result<()> {
        if codes.len() != self.groups {
            return Err(Error::invalid("talker frame codebook width mismatch"));
        }
        self.frame_codes.extend_from_slice(codes);
        self.queued_frames += 1;
        let threshold = if self.first_flushed {
            STEADY_VOCODER_CHUNK_FRAMES
        } else {
            FIRST_VOCODER_CHUNK_FRAMES
        };
        if self.queued_frames >= threshold {
            self.flush_all(decode)?;
        }
        Ok(())
    }

    fn flush_all(
        &mut self,
        decode: impl FnOnce(&[u32], usize, &mut Vec<i16>) -> Result<()>,
    ) -> Result<()> {
        if self.queued_frames == 0 {
            return Ok(());
        }
        self.pcm_scratch.clear();
        decode(&self.frame_codes, self.queued_frames, &mut self.pcm_scratch)?;
        self.frame_codes.clear();
        self.queued_frames = 0;
        self.first_flushed = true;
        self.pcm_remainder.extend_from_slice(&self.pcm_scratch);
        let full_frames = self.pcm_remainder.len() / TALKER_FRAME_SAMPLES_24K;
        if full_frames == 0 {
            return Ok(());
        }
        let emit_samples = full_frames * TALKER_FRAME_SAMPLES_24K;
        let mut cursor = 0usize;
        while cursor < emit_samples {
            if self.cancel.load(Ordering::Acquire) {
                return Ok(());
            }
            let chunk = self.pcm_remainder[cursor..cursor + TALKER_FRAME_SAMPLES_24K].to_vec();
            cursor += TALKER_FRAME_SAMPLES_24K;
            if self
                .event_tx
                .blocking_send(EngineEvent::AudioFrame {
                    request_id: self.request_id,
                    pcm24k: chunk,
                })
                .is_err()
            {
                return Ok(());
            }
        }
        let tail = self.pcm_remainder.split_off(emit_samples);
        self.pcm_remainder = tail;
        Ok(())
    }
}
