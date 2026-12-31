//! Multimodal prompt embedding preparation, chunked media prefill, and rotary anchoring.
use super::super::drafter::DraftModelEngine;
use super::super::{CachedMedia, ModelOutput, Sequence, prefix};
use super::speculation::{chunk_needs_draft_features, prompt_chunk_hidden_readout};
use crate::kernel_source::runtime::Allocation;
use crate::loading::{LoadedModel, LoadedTower};
use crate::resident::{BatchOutput, HiddenReadout, MediaRows};
use infer_core::{Error, Result};
use infer_executor::{draft_window_end, window_boundary};
use infer_ir::{ExecutionTask, MediaItem, MediaPlan, OutputReadout};
use infer_spi::media::media_plan_layout;
use std::ops::Range;

/// `(chunk row, media row)` pairs for the media tokens inside one prompt chunk.
fn chunk_rows(items: &[MediaItem], bases: &[usize], chunk: Range<usize>) -> Vec<(usize, usize)> {
    let mut rows = Vec::new();
    for (item, base) in items.iter().zip(bases) {
        let start = item.span.start.max(chunk.start);
        let stop = item.span.end.min(chunk.end);
        rows.extend(
            (start..stop).map(|token| (token - chunk.start, base + (token - item.span.start))),
        );
    }
    rows
}

/// Upload media rows for one prompt. When every item already sits in a reused prefix there are
/// none, and one zero row stands in so the prompt still owns a buffer it never reads.
fn upload_rows(loaded: &LoadedModel, mut rows: Vec<f32>) -> Result<Allocation<f32>> {
    if rows.is_empty() {
        rows.resize(loaded.model().hidden_size, 0.0);
    }
    loaded.device().runtime().upload(rows)
}

impl Sequence {
    /// Prefill one media prompt chunk with embeddings cached for the whole prompt. A block
    /// draft's ring follows from the target's feature rows, which hold media positions like any
    /// other.
    pub(in crate::executor) async fn run_media(
        &mut self,
        task: &ExecutionTask,
        plan: &MediaPlan,
        loaded: &LoadedModel,
        mut engine: Option<&mut DraftModelEngine>,
    ) -> Result<ModelOutput> {
        if self.speculation.is_some() {
            return Err(Error::invariant(
                "a media sequence was reserved with a draft head",
            ));
        }
        let ingest = self.should_ingest_draft(engine.is_some(), task);
        let tokens = task.tokens.delta(self.record.tokens.len())?;
        let readout = task.tokens.readout();
        if readout == OutputReadout::Full {
            return Err(Error::unsupported(
                "multimodal full-hidden readout is not supported",
            ));
        }
        let prompt_len = plan.prompt().len();
        if tokens.is_empty()
            || self
                .record
                .tokens
                .len()
                .checked_add(tokens.len())
                .is_none_or(|end| end > prompt_len)
        {
            return Err(Error::invalid("media prefill token range"));
        }
        if self.media.is_none() {
            self.prepare_media(plan, loaded).await?;
        }
        if self.program.prefill_width() == 0 {
            return Err(Error::unsupported(
                "multimodal prefill requires a prompt graph",
            ));
        }
        let mut offset = 0usize;
        let mut logits = Vec::new();
        while offset < tokens.len() {
            let count = self.program.optimal_chunk_len(tokens.len() - offset);
            let position = self.record.tokens.len() + offset;
            let read_logits = position + count == prompt_len && readout != OutputReadout::None;
            let window_end = draft_window_end(
                window_boundary(task.publish_prefix, task.next_prefix, position + count),
                position + count,
                prompt_len,
                Some(prefix::PREFIX_GRANULARITY),
            );
            let ring = engine.as_deref().map_or(0, DraftModelEngine::ring_capacity);
            let features =
                chunk_needs_draft_features(ingest, ring, (position, count), (0, window_end));
            let output = self
                .replay_media_chunk(
                    (&tokens[offset..offset + count], position),
                    plan,
                    loaded.model().hidden_size,
                    (
                        read_logits,
                        prompt_chunk_hidden_readout(false, false, features),
                    ),
                )
                .await?;
            if ingest {
                self.ingest_chunk(
                    engine.as_deref_mut(),
                    loaded.device(),
                    (position, count),
                    (0, window_end),
                    None,
                )?;
            }
            if read_logits {
                logits = output
                    .into_iter()
                    .next_back()
                    .map(|(_, row)| row)
                    .ok_or_else(|| Error::invariant("media prefill logits"))?;
            }
            offset += count;
        }
        if self.record.tokens.len() + tokens.len() == prompt_len {
            let next_rotary = self
                .media
                .as_ref()
                .map(|media| media.layout.next_rotary)
                .ok_or_else(|| Error::invariant("media prefill has no prepared media"))?;
            let items_end = plan.items().iter().map(|item| item.span.end).max();
            self.anchor_rotary(items_end.unwrap_or(prompt_len), prompt_len, next_rotary)?;
            self.media = None;
        }
        // A media sequence's history holds the prompt's identity keys, so its snapshots never
        // match a prompt whose media content differs.
        let start = self.record.tokens.len();
        let keys = plan
            .identity()
            .get(start..start + tokens.len())
            .ok_or_else(|| Error::invariant("media identity is shorter than its prompt"))?;
        self.record.tokens.extend_from_slice(keys);
        Ok(self.output(readout, None, logits))
    }

    /// Replay one chunk of the prompt with the prepared rows of the media inside it.
    async fn replay_media_chunk(
        &mut self,
        (chunk, position): (&[u32], usize),
        plan: &MediaPlan,
        hidden: usize,
        readout: (bool, HiddenReadout),
    ) -> Result<BatchOutput> {
        // On error, keep the source with the sequence until the submission fences or is isolated.
        let media = self
            .media
            .as_ref()
            .ok_or_else(|| Error::invariant("media prefill has no prepared media"))?;
        if media.bases.len() != plan.items().len() {
            return Err(Error::invariant("cached media does not match its plan"));
        }
        let end = position + chunk.len();
        let rows = chunk_rows(plan.items(), &media.bases, position..end);
        let rotary = media
            .layout
            .positions
            .as_ref()
            .map(|positions| &positions[position..end]);
        self.program
            .prefill_media_chunk_async(
                chunk,
                position,
                MediaRows {
                    embeddings: &media.tensor,
                    features: media.features.as_ref(),
                    rows: &rows,
                    hidden,
                },
                rotary,
                readout,
            )
            .await
    }

    /// Encode the prompt's media and keep its rows with the sequence.
    async fn prepare_media(&mut self, plan: &MediaPlan, loaded: &LoadedModel) -> Result<()> {
        self.encode_media(plan, loaded).await?;
        self.media_pending = 0;
        Ok(())
    }

    async fn encode_media(&mut self, plan: &MediaPlan, loaded: &LoadedModel) -> Result<()> {
        if let Some(tower) = loaded.tower(plan.modality()) {
            return self.prepare_tower_media(plan, loaded, tower);
        }
        let tower = loaded
            .vision()
            .ok_or_else(|| Error::unsupported("model has no bound vision encoder"))?;
        let layout = media_plan_layout(plan, loaded.imported())?;
        if layout.spans.len() != plan.items().len() {
            return Err(Error::invalid("media layout does not cover every item"));
        }
        let hidden = loaded.model().hidden_size;
        let levels = loaded.graph().media_features();
        let mut data = Vec::new();
        let mut features = vec![Vec::new(); levels];
        let mut bases = Vec::with_capacity(plan.items().len());
        let from = self.record.tokens.len();
        for image in plan.items() {
            bases.push(data.len() / hidden);
            if image.span.end <= from {
                continue;
            }
            let keys = plan
                .identity()
                .get(image.span.clone())
                .ok_or_else(|| Error::invariant("media identity is shorter than its prompt"))?;
            let encoded = tower.encode_item(loaded.device(), image, keys).await?;
            if encoded.features.len() != levels
                || encoded
                    .features
                    .iter()
                    .any(|level| level.len() != encoded.embeddings.len())
            {
                return Err(Error::invalid(
                    "vision deepstack features do not match the text graph",
                ));
            }
            data.extend_from_slice(&encoded.embeddings);
            for (level, rows) in features.iter_mut().zip(&encoded.features) {
                level.extend_from_slice(rows);
            }
        }
        let rows = data.len() / hidden;
        tracing::debug!(target: "infer::executor", rows, bases = ?bases,
            spans = ?layout.spans, positions = layout.positions.as_ref().map(Vec::len),
            "prepared CUDA media embeddings");
        let tensor = upload_rows(loaded, data)?;
        let features = if levels == 0 {
            None
        } else if rows == 0 {
            Some(loaded.device().runtime().zeros(levels * hidden)?)
        } else {
            Some(upload_rows(loaded, features.concat())?)
        };
        self.media = Some(CachedMedia {
            tensor,
            features,
            layout,
            bases,
        });
        Ok(())
    }

    /// Encode media through its graph-described tower. Tower media add no features of their own,
    /// so a graph that adds media features (deepstack) gets zero rows for them.
    fn prepare_tower_media(
        &mut self,
        plan: &MediaPlan,
        loaded: &LoadedModel,
        tower: &LoadedTower,
    ) -> Result<()> {
        let layout = media_plan_layout(plan, loaded.imported())?;
        if layout.spans.len() != plan.items().len() {
            return Err(Error::invalid("media layout does not cover every item"));
        }
        let (rows, bases) = tower.encode(loaded.device(), plan, self.record.tokens.len())?;
        let hidden = loaded.model().hidden_size;
        let count = rows.len() / hidden;
        let levels = loaded.graph().media_features();
        tracing::debug!(target: "infer::executor", modality = ?plan.modality(), rows = count,
            bases = ?bases, "prepared CUDA tower media embeddings");
        let tensor = upload_rows(loaded, rows)?;
        let features = if levels == 0 {
            None
        } else {
            // One row at least, matching the stand-in row `upload_rows` keeps.
            Some(
                loaded
                    .device()
                    .runtime()
                    .zeros(levels * count.max(1) * hidden)?,
            )
        };
        self.media = Some(CachedMedia {
            tensor,
            features,
            layout,
            bases,
        });
        Ok(())
    }

    /// Whether this sequence has media rows, or positions shifted by them. Its rotary position
    /// then differs from its KV position, and shared text graphs know only one of the two.
    pub(in crate::executor) const fn holds_media(&self) -> bool {
        self.media.is_some() || self.media_prompt_len != 0
    }

    /// Keep the rotary position of the first token after the last media item, given the one after
    /// the prompt. Text advances one position a token, so it yields every later position, those
    /// inside the prompt's text tail included.
    pub(in crate::executor) fn anchor_rotary(
        &mut self,
        items_end: usize,
        prompt_len: usize,
        next_rotary: usize,
    ) -> Result<()> {
        self.rotary_base = prompt_len
            .checked_sub(items_end)
            .and_then(|tail| next_rotary.checked_sub(tail))
            .ok_or_else(|| Error::invariant("media rotary positions end inside the prompt"))?;
        self.media_prompt_len = items_end;
        Ok(())
    }

    pub(in crate::executor) const fn rotary_at(&self, position: usize) -> usize {
        if self.media_prompt_len == 0 {
            position
        } else {
            self.rotary_base
                .saturating_add(position.saturating_sub(self.media_prompt_len))
        }
    }
}
