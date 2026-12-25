//! Cross-session batched EDF CUDA speech synthesis worker (`talker` + `code2wav`).
use super::embeddings::EmbedTable;
use super::speech::{
    AudioEmitter, DEFAULT_CODEC_VOCAB_SIZE, DEFAULT_MAX_SPEECH_FRAMES, DEFAULT_MAX_TALKER_PREFILL,
    DEFAULT_MAX_TALKER_SEQ, DEFAULT_SUPPRESS_TAIL_TOKENS, FIRST_VOCODER_CHUNK_FRAMES, MROPE_AXES,
    SpeechJob, TALKER_KV_HEADROOM, TalkerMeta, TextSpecialIds,
};
use infer_backend_cuda::resident::talker::{
    CudaTalker, CudaTalkerState, FrameSampling, SlotStepInput,
};
use infer_backend_cuda::resident::vocoder::{CudaVocoder, CudaVocoderState};
use infer_core::{Error, RequestId, Result};
use infer_model_input::talker::{
    CodecSamplingConfig, TalkerPromptConfig, TalkerPromptInputs, TalkerPromptRow, TalkerRowSource,
    build_talker_prompt_plan,
};
use infer_realtime::EngineEvent;
use std::collections::VecDeque;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use tokio::sync::mpsc::error::TryRecvError;
use tokio::sync::{mpsc, oneshot};
use tracing::{debug, info, warn};

/// Maximum concurrent streaming speech sessions batched into one `CudaTalker` step.
pub(super) const MAX_CUDA_SPEECH_SLOTS: usize = 4;
/// Nominal duration of one 12.5 Hz codec frame in microseconds.
const FRAME_DURATION_US: u64 = 80_000;
/// Safety multiplier over measured `(talker_step * chunk + vocoder_chunk)` for EDF admission.
const EDF_MARGIN_MULTIPLIER: u64 = 2;
/// Brief yield when active slots are waiting on upstream thinker tokens.
const THINKER_WAIT_BACKOFF_MS: u64 = 1;
/// Graph capture tiers pre-warmed at startup so every runtime batch hits a captured graph.
const GRAPH_TIERS: [usize; MAX_CUDA_SPEECH_SLOTS] = [1, 2, 3, 4];

fn build_frame_sampling(
    cfg: &CodecSamplingConfig,
    suppress_tail: usize,
    eos_id: u32,
) -> Result<FrameSampling> {
    let code0_top_k =
        u32::try_from(cfg.code0_top_k).map_err(|_| Error::invalid("code0_top_k overflow"))?;
    let pred_top_k =
        u32::try_from(cfg.predictor_top_k).map_err(|_| Error::invalid("pred_top_k overflow"))?;
    Ok(FrameSampling {
        suppress_tail,
        eos_id,
        code0_temperature: cfg.code0_temperature,
        code0_top_k,
        code0_top_p: cfg.code0_top_p,
        code0_rep_penalty: cfg.code0_repetition_penalty,
        pred_temperature: cfg.predictor_temperature,
        pred_top_k,
        pred_top_p: cfg.predictor_top_p,
        greedy: cfg.greedy,
        request_id_base: 0,
        frame_idx: 0,
    })
}

fn suppress_tail_for(vocab_size: usize) -> usize {
    vocab_size
        .saturating_sub(DEFAULT_CODEC_VOCAB_SIZE.saturating_sub(DEFAULT_SUPPRESS_TAIL_TOKENS))
        .min(DEFAULT_SUPPRESS_TAIL_TOKENS)
}

struct ReadySteps {
    indices: Vec<usize>,
    meta: Vec<(usize, u64, u64)>,
    trailing: Vec<Vec<f32>>,
}

/// Pre-loaded CUDA speech engine, captured step graphs, and load-time measured EDF guard.
pub(super) struct CudaBatchedEngine {
    talker: CudaTalker,
    vocoder: CudaVocoder,
    t_state: CudaTalkerState,
    v_states: Vec<CudaVocoderState>,
    steady_chunk_frames: usize,
    edf_slack_guard_us: u64,
    sampling: FrameSampling,
    meta: TalkerMeta,
    special: TextSpecialIds,
    thinker_embeds: EmbedTable,
    codec_embeds: EmbedTable,
    tts_pad_proj: Vec<f32>,
    tts_bos_proj: Vec<f32>,
    tts_eos_proj: Vec<f32>,
}

impl CudaBatchedEngine {
    pub(super) fn open(
        device_index: usize,
        talker_dir: &Path,
        code2wav_dir: &Path,
        meta: TalkerMeta,
        special: TextSpecialIds,
        thinker_embeds: EmbedTable,
        codec_embeds: EmbedTable,
    ) -> Result<Self> {
        let talker = CudaTalker::open_dir(device_index, talker_dir, "")?;
        let vocoder = CudaVocoder::open_dir(device_index, code2wav_dir)?.with_chunk_autotune()?;
        let steady_chunk_frames = vocoder
            .preferred_chunk_frames()
            .max(FIRST_VOCODER_CHUNK_FRAMES);
        let mut t_state = talker.new_state(
            MAX_CUDA_SPEECH_SLOTS,
            DEFAULT_MAX_TALKER_PREFILL,
            DEFAULT_MAX_TALKER_SEQ,
        )?;
        let mut v_states = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS);
        for _ in 0..MAX_CUDA_SPEECH_SLOTS {
            v_states.push(vocoder.new_state(steady_chunk_frames)?);
        }
        let suppress_tail = suppress_tail_for(talker.config().vocab_size);
        let sampling_cfg = CodecSamplingConfig::default();
        let sampling = build_frame_sampling(&sampling_cfg, suppress_tail, meta.codec_eos_token_id)?;
        let edf_slack_guard_us = warmup_and_measure(
            &talker,
            &vocoder,
            &mut t_state,
            &mut v_states,
            steady_chunk_frames,
            sampling,
        )?;

        let pad_raw = thinker_embeds.lookup_row(special.tts_pad)?;
        let bos_raw = thinker_embeds.lookup_row(special.tts_bos)?;
        let eos_raw = thinker_embeds.lookup_row(special.tts_eos)?;
        let tts_pad_proj = talker.project_text(&pad_raw, 1)?;
        let start_proj = talker.project_text(&bos_raw, 1)?;
        let end_proj = talker.project_text(&eos_raw, 1)?;

        Ok(Self {
            talker,
            vocoder,
            t_state,
            v_states,
            steady_chunk_frames,
            edf_slack_guard_us,
            sampling,
            meta,
            special,
            thinker_embeds,
            codec_embeds,
            tts_pad_proj,
            tts_bos_proj: start_proj,
            tts_eos_proj: end_proj,
        })
    }

    pub(super) fn run_loop(mut self, mut rx: mpsc::Receiver<SpeechJob>) {
        let mut waiting: VecDeque<SpeechJob> = VecDeque::new();
        let mut slots: [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS] = Default::default();
        let mut raw_batch = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS * self.thinker_embeds.width());
        let mut proj_batch =
            Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS * self.talker.config().hidden_size);
        let mut raw_row = vec![0.0_f32; self.thinker_embeds.width()];

        loop {
            let active_count = slots.iter().filter(|s| s.is_some()).count();
            if active_count == 0 && waiting.is_empty() {
                let Some(job) = rx.blocking_recv() else {
                    break;
                };
                waiting.push_back(job);
            }
            while let Ok(job) = rx.try_recv() {
                waiting.push_back(job);
            }
            evict_cancelled_waiting(&mut waiting);
            Self::evict_cancelled_active(&mut slots);
            self.try_admit_waiting(&mut waiting, &mut slots);

            if slots.iter().all(Option::is_none) {
                if waiting.is_empty() {
                    continue;
                }
                thread::sleep(Duration::from_millis(THINKER_WAIT_BACKOFF_MS));
                continue;
            }
            let stepped = match self.step_ready_slots(
                &mut slots,
                &mut raw_batch,
                &mut proj_batch,
                &mut raw_row,
            ) {
                Ok(n) => n,
                Err(err) => {
                    warn!(error = %err, "batched CUDA speech step failed");
                    Self::fail_all_slots(&mut slots, &err);
                    continue;
                }
            };
            if stepped == 0 {
                thread::sleep(Duration::from_millis(THINKER_WAIT_BACKOFF_MS));
            }
        }
    }

    fn evict_cancelled_active(slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS]) {
        for slot in slots.iter_mut() {
            let cancelled = slot
                .as_ref()
                .is_some_and(|s| s.cancel.load(Ordering::Acquire));
            if cancelled && let Some(active) = slot.take() {
                let _ = active.done_tx.send(Ok(()));
            }
        }
    }

    fn fail_all_slots(slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS], err: &Error) {
        for slot in slots.iter_mut() {
            if let Some(active) = slot.take() {
                let _ = active.done_tx.send(Err(err.clone()));
            }
        }
    }

    fn min_slack_us(slots: &[Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS]) -> u64 {
        let mut min_slack = u64::MAX;
        for active in slots.iter().flatten() {
            let elapsed_us =
                u64::try_from(active.started_at.elapsed().as_micros()).unwrap_or(u64::MAX);
            let deadline_us =
                (active.frames_emitted.saturating_add(1)).saturating_mul(FRAME_DURATION_US);
            min_slack = min_slack.min(deadline_us.saturating_sub(elapsed_us));
        }
        min_slack
    }

    fn try_admit_waiting(
        &mut self,
        waiting: &mut VecDeque<SpeechJob>,
        slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS],
    ) {
        let mut idx = 0usize;
        while idx < waiting.len() {
            let Some(free_slot) = slots.iter().position(Option::is_none) else {
                break;
            };
            let active_count = slots.iter().filter(|s| s.is_some()).count();
            if active_count > 0 && Self::min_slack_us(slots) < self.edf_slack_guard_us {
                break;
            }
            let first_tok = match waiting[idx].token_rx.try_recv() {
                Ok(tok) => Some(tok),
                Err(TryRecvError::Empty) => {
                    idx += 1;
                    continue;
                }
                Err(TryRecvError::Disconnected) => {
                    if let Some(job) = waiting.remove(idx) {
                        let _ = job.done_tx.send(Ok(()));
                    }
                    continue;
                }
            };
            let Some(job) = waiting.remove(idx) else {
                break;
            };
            let Some(tok) = first_tok else {
                continue;
            };
            if job.cancel_flag.load(Ordering::Acquire) {
                let _ = job.done_tx.send(Ok(()));
                continue;
            }
            match self.admit_job(free_slot, job, tok) {
                Ok(active) => slots[free_slot] = Some(active),
                Err(err) => {
                    warn!(slot = free_slot, error = %err, "failed to admit omni speech slot");
                }
            }
        }
    }

    fn admit_job(&mut self, slot: usize, job: SpeechJob, first_tok: u32) -> Result<ActiveSlot> {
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
        assistant_tokens.push(first_tok);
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
        let need_rows = pos_3d.len() + TALKER_KV_HEADROOM;
        let need_seq = pos_3d.len() + DEFAULT_MAX_SPEECH_FRAMES + TALKER_KV_HEADROOM;
        if need_rows > DEFAULT_MAX_TALKER_PREFILL || need_seq > DEFAULT_MAX_TALKER_SEQ {
            let err = Error::invalid("talker prompt exceeds pre-allocated slot capacity");
            let _ = job.done_tx.send(Err(err.clone()));
            return Err(err);
        }
        self.vocoder.reset_state(&mut self.v_states[slot])?;
        if let Err(err) =
            self.talker
                .prefill_slot(&mut self.t_state, slot, &prefill_embeds, &pos_3d)
        {
            let _ = job.done_tx.send(Err(err.clone()));
            return Err(err);
        }
        debug!(
            request = job.request_id.get(),
            slot,
            rows = pos_3d.len(),
            "admitted CUDA speech slot"
        );
        Ok(ActiveSlot {
            request_id: job.request_id,
            token_rx: job.token_rx,
            event_tx: job.event_tx,
            cancel: job.cancel_flag,
            done_tx: job.done_tx,
            pending_text: VecDeque::new(),
            text_closed: false,
            eos_emitted: false,
            frame_idx: 0,
            frames_emitted: 0,
            started_at: Instant::now(),
            frame_codes: Vec::with_capacity(self.steady_chunk_frames * self.meta.num_code_groups),
            queued_frames: 0,
            first_flushed: false,
            pcm_scratch: Vec::new(),
            pcm_remainder: Vec::new(),
        })
    }

    fn build_prefill_embeds(
        &mut self,
        rows: &[TalkerPromptRow],
        user_tokens: &[u32],
        assistant_tokens: &[u32],
    ) -> Result<(Vec<f32>, Vec<[u32; MROPE_AXES]>)> {
        let h = self.talker.config().hidden_size;
        let in_w = self.thinker_embeds.width();
        let mut raw_text_rows = Vec::with_capacity(rows.len() * in_w);
        let mut proj_count = 0usize;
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
                    proj_count += 1;
                }
                TalkerRowSource::HiddenProjection { thinker_pos } => {
                    self.thinker_embeds
                        .lookup_into(user_tokens[thinker_pos], &mut raw_row)?;
                    raw_text_rows.extend_from_slice(&raw_row);
                    proj_count += 1;
                }
                TalkerRowSource::TtsPad | TalkerRowSource::TtsBos | TalkerRowSource::TtsEos => {}
            }
        }
        let mut projected = Vec::with_capacity(proj_count * h);
        self.talker.project_text_into(
            &mut self.t_state,
            &raw_text_rows,
            proj_count,
            &mut projected,
        )?;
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

    fn step_ready_slots(
        &mut self,
        slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS],
        raw_batch: &mut Vec<f32>,
        proj_batch: &mut Vec<f32>,
        raw_row: &mut [f32],
    ) -> Result<usize> {
        self.project_pending_tokens(slots, raw_batch, proj_batch, raw_row)?;
        let ready = self.collect_ready_steps(slots);
        if ready.indices.is_empty() {
            return Ok(0);
        }
        let step_inputs: Vec<SlotStepInput<'_>> = ready
            .meta
            .iter()
            .zip(&ready.trailing)
            .map(|(&(slot, request_id, frame_idx), emb)| SlotStepInput {
                slot,
                request_id,
                frame_idx,
                trailing_embed: emb,
            })
            .collect();
        let codes = self
            .talker
            .step_slots(&mut self.t_state, &step_inputs, self.sampling)?;
        self.finish_stepped_slots(slots, &ready.indices, &codes)?;
        Ok(ready.indices.len())
    }

    fn project_pending_tokens(
        &mut self,
        slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS],
        raw_batch: &mut Vec<f32>,
        proj_batch: &mut Vec<f32>,
        raw_row: &mut [f32],
    ) -> Result<()> {
        let h = self.talker.config().hidden_size;
        raw_batch.clear();
        let mut proj_targets = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS);
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            let Some(active) = slot.as_mut() else {
                continue;
            };
            if active.pending_text.is_empty() && !active.text_closed {
                match active.token_rx.try_recv() {
                    Ok(tok) => {
                        self.thinker_embeds.lookup_into(tok, raw_row)?;
                        raw_batch.extend_from_slice(raw_row);
                        proj_targets.push(slot_idx);
                    }
                    Err(TryRecvError::Disconnected) => {
                        active.text_closed = true;
                        if !active.eos_emitted {
                            active.eos_emitted = true;
                            active.pending_text.push_back(self.tts_eos_proj.clone());
                        }
                    }
                    Err(TryRecvError::Empty) => {}
                }
            }
        }
        if !proj_targets.is_empty() {
            self.talker.project_text_into(
                &mut self.t_state,
                raw_batch,
                proj_targets.len(),
                proj_batch,
            )?;
            for (i, slot_idx) in proj_targets.into_iter().enumerate() {
                if let Some(active) = slots[slot_idx].as_mut() {
                    active
                        .pending_text
                        .push_back(proj_batch[i * h..(i + 1) * h].to_vec());
                }
            }
        }
        Ok(())
    }

    fn collect_ready_steps(
        &self,
        slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS],
    ) -> ReadySteps {
        let mut indices = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS);
        let mut trailing: Vec<Vec<f32>> = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS);
        let mut meta: Vec<(usize, u64, u64)> = Vec::with_capacity(MAX_CUDA_SPEECH_SLOTS);
        for (slot_idx, slot) in slots.iter_mut().enumerate() {
            let Some(active) = slot.as_mut() else {
                continue;
            };
            let next_emb = if let Some(emb) = active.pending_text.pop_front() {
                Some(emb)
            } else if active.text_closed {
                Some(self.tts_pad_proj.clone())
            } else {
                None
            };
            if let Some(emb) = next_emb {
                indices.push(slot_idx);
                meta.push((slot_idx, active.request_id.get(), active.frame_idx));
                trailing.push(emb);
            }
        }
        ReadySteps {
            indices,
            meta,
            trailing,
        }
    }

    fn finish_stepped_slots(
        &mut self,
        slots: &mut [Option<ActiveSlot>; MAX_CUDA_SPEECH_SLOTS],
        ready_indices: &[usize],
        codes: &[u32],
    ) -> Result<()> {
        let groups = self.meta.num_code_groups;
        let eos_id = self.meta.codec_eos_token_id;
        let steady_chunk = self.steady_chunk_frames;

        for (b, &slot_idx) in ready_indices.iter().enumerate() {
            let frame_codes = &codes[b * groups..(b + 1) * groups];
            let primary = frame_codes.first().copied().unwrap_or(eos_id);
            let mut finish_slot = primary == eos_id;
            if let Some(active) = slots[slot_idx].as_mut() {
                active.frame_idx += 1;
                if active.frame_idx >= u64::try_from(DEFAULT_MAX_SPEECH_FRAMES).unwrap_or(u64::MAX)
                {
                    finish_slot = true;
                }
                let mut emitter = AudioEmitter::from_parts(
                    active.request_id,
                    groups,
                    &active.event_tx,
                    &active.cancel,
                    steady_chunk,
                    &mut active.frame_codes,
                    &mut active.queued_frames,
                    &mut active.first_flushed,
                    &mut active.pcm_scratch,
                    &mut active.pcm_remainder,
                );
                if primary != eos_id {
                    emitter.push_frame(frame_codes, |chunk, count, out| {
                        self.vocoder.decode_pcm16_into(
                            &mut self.v_states[slot_idx],
                            chunk,
                            count,
                            out,
                        )
                    })?;
                    active.frames_emitted += 1;
                }
                if finish_slot && !active.cancel.load(Ordering::Acquire) {
                    emitter.flush_all(|chunk, count, out| {
                        self.vocoder.decode_pcm16_into(
                            &mut self.v_states[slot_idx],
                            chunk,
                            count,
                            out,
                        )
                    })?;
                }
            }
            if finish_slot && let Some(active) = slots[slot_idx].take() {
                debug!(
                    request = active.request_id.get(),
                    slot = slot_idx,
                    frames = active.frames_emitted,
                    "CUDA batched speech slot finished"
                );
                let _ = active.done_tx.send(Ok(()));
            }
        }
        Ok(())
    }
}

fn evict_cancelled_waiting(waiting: &mut VecDeque<SpeechJob>) {
    let mut idx = 0usize;
    while idx < waiting.len() {
        if waiting[idx].cancel_flag.load(Ordering::Acquire) {
            if let Some(job) = waiting.remove(idx) {
                let _ = job.done_tx.send(Ok(()));
            }
        } else {
            idx += 1;
        }
    }
}

fn warmup_and_measure(
    talker: &CudaTalker,
    vocoder: &CudaVocoder,
    t_state: &mut CudaTalkerState,
    v_states: &mut [CudaVocoderState],
    steady_chunk_frames: usize,
    sampling: FrameSampling,
) -> Result<u64> {
    let h = talker.config().hidden_size;
    let groups = talker.config().num_code_groups;
    let zero_emb = vec![0.0_f32; h];
    talker.prefill_slot(t_state, 0, &zero_emb, &[[0, 0, 0]])?;
    talker.warm_step_graphs(t_state, &GRAPH_TIERS, sampling)?;

    // Time one warm captured step and one steady vocoder chunk to derive the EDF slack guard.
    talker.prefill_slot(t_state, 0, &zero_emb, &[[0, 0, 0]])?;
    let t_step = Instant::now();
    let _ = talker.step_slots(
        t_state,
        &[SlotStepInput {
            slot: 0,
            request_id: 0,
            frame_idx: 0,
            trailing_embed: &zero_emb,
        }],
        sampling,
    )?;
    let measured_step_us = u64::try_from(t_step.elapsed().as_micros()).unwrap_or(0);

    let mut pcm = Vec::new();
    let first_codes = vec![0_u32; FIRST_VOCODER_CHUNK_FRAMES * groups];
    vocoder.decode_pcm16_into(
        &mut v_states[0],
        &first_codes,
        FIRST_VOCODER_CHUNK_FRAMES,
        &mut pcm,
    )?;
    pcm.clear();
    let steady_codes = vec![0_u32; steady_chunk_frames * groups];
    let t_voc = Instant::now();
    vocoder.decode_pcm16_into(
        &mut v_states[0],
        &steady_codes,
        steady_chunk_frames,
        &mut pcm,
    )?;
    let measured_voc_us = u64::try_from(t_voc.elapsed().as_micros()).unwrap_or(0);
    for v_state in v_states.iter_mut() {
        vocoder.reset_state(v_state)?;
    }

    let chunk_u64 = u64::try_from(steady_chunk_frames).unwrap_or(1);
    let edf_slack_guard_us = measured_step_us
        .saturating_mul(chunk_u64)
        .saturating_add(measured_voc_us)
        .saturating_mul(EDF_MARGIN_MULTIPLIER);
    info!(
        target: "infer::omni",
        max_slots = MAX_CUDA_SPEECH_SLOTS,
        steady_chunk_frames,
        measured_step_us,
        measured_voc_us,
        edf_slack_guard_us,
        "CUDA batched speech worker warmed and graph-captured"
    );
    Ok(edf_slack_guard_us)
}

struct ActiveSlot {
    request_id: RequestId,
    token_rx: mpsc::Receiver<u32>,
    event_tx: mpsc::Sender<EngineEvent>,
    cancel: Arc<AtomicBool>,
    done_tx: oneshot::Sender<Result<()>>,
    pending_text: VecDeque<Vec<f32>>,
    text_closed: bool,
    eos_emitted: bool,
    frame_idx: u64,
    frames_emitted: u64,
    started_at: Instant,
    frame_codes: Vec<u32>,
    queued_frames: usize,
    first_flushed: bool,
    pcm_scratch: Vec<i16>,
    pcm_remainder: Vec<i16>,
}
