//! Multimodal prompt embedding preparation, chunked media prefill, and rotary anchoring.
use super::super::{CachedMedia, ModelOutput, Sequence};
use crate::kernel_source::runtime::Allocation;
use crate::loading::{LoadedModel, LoadedTower};
use crate::resident::MediaRows;
use infer_core::{Error, Result};
use infer_ir::{ExecutionTask, MediaItem, MediaPixels, MediaPlan, OutputReadout};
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
    /// Prefill one media prompt chunk with embeddings cached for the whole prompt.
    pub(in crate::executor) async fn run_media(
        &mut self,
        task: &ExecutionTask,
        plan: &MediaPlan,
        loaded: &LoadedModel,
    ) -> Result<ModelOutput> {
        if self.speculation.is_some() {
            return Err(Error::unsupported(
                "multimodal prefill with MTP speculation is not supported",
            ));
        }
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
        // On error, keep the source with the sequence until the submission fences or is isolated.
        let media = self
            .media
            .as_ref()
            .ok_or_else(|| Error::invariant("media prefill has no prepared media"))?;
        if media.bases.len() != plan.items().len() {
            return Err(Error::invariant("cached media does not match its plan"));
        }
        let width = self.program.prefill_width();
        if width == 0 {
            return Err(Error::unsupported(
                "multimodal prefill requires a prompt graph",
            ));
        }
        let hidden = loaded.model().hidden_size;
        tracing::debug!(target: "infer::executor", prompt_len, tokens = tokens.len(), width,
            bases = ?media.bases, spans = ?plan.items().iter().map(|item| item.span.clone()).collect::<Vec<_>>(),
            "running CUDA media prefill");
        let mut offset = 0usize;
        let mut logits = Vec::new();
        while offset < tokens.len() {
            let count = self.program.optimal_chunk_len(tokens.len() - offset);
            let position = self.record.tokens.len() + offset;
            let chunk = &tokens[offset..offset + count];
            let last = self.record.tokens.len() + offset + count == prompt_len;
            let read_logits = last && readout != OutputReadout::None;
            let rows = chunk_rows(plan.items(), &media.bases, position..position + count);
            let rotary = media
                .layout
                .positions
                .as_ref()
                .map(|positions| &positions[position..position + count]);
            let output = self
                .program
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
                    read_logits,
                )
                .await?;
            tracing::debug!(target: "infer::executor", last, read_logits, position, count, rows = output.len(),
                last_logits = output.last().map(|(_, row)| row.len()), "media chunk output");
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
            let next_rotary = media.layout.next_rotary;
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

    async fn prepare_media(&mut self, plan: &MediaPlan, loaded: &LoadedModel) -> Result<()> {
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
            let encoded = match &image.pixels {
                MediaPixels::Patches(pixels) => {
                    tower.encode_pixels(loaded.device(), image.grid, pixels)?
                }
                MediaPixels::Image(input) => {
                    tower
                        .encode_image(loaded.device(), image.grid, input)
                        .await?
                }
                MediaPixels::EncodedImage(input) => {
                    tower
                        .encode_encoded_image(loaded.device(), image.grid, input)
                        .await?
                }
                MediaPixels::Segments(_) => {
                    return Err(Error::unsupported(
                        "segmented media is not supported by the vision tower",
                    ));
                }
            };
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
            data.extend(encoded.embeddings);
            for (level, rows) in features.iter_mut().zip(encoded.features) {
                level.extend(rows);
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
