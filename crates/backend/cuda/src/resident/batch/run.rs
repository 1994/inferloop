//! Replay, readback, and metadata staging for batch and slot-decode graphs.
use super::{
    BatchGraph, BatchReadout, HiddenReadout, LaneReadout, PromptGraphs, PromptOverrides,
    SlotDecodeGraph, SlotLane,
};
use crate::attention_profile::precise_prefix_positions;
use crate::constants::{INACTIVE_LANE_STATE_POSITION, METADATA_FIELDS, PREFILL_LANES};
use crate::device::{CudaDevice, PinnedUpload, ReadbackSource, Readbacks, device_error as error};
use crate::diagnostics::{PrefillReplayTiming, duration_us, millis_to_micros};
use crate::kernel_source::runtime::{Allocation, Event, Graph};
#[cfg(test)]
use crate::resident::fusion_batch;
use crate::resident::metadata;
use crate::resident::profile::PrefillProfile;
use crate::resident::readout::activations::BatchOutput;
#[cfg(test)]
use crate::resident::readout::sample_readout::count_decode_round;
use crate::resident::readout::sample_readout::host_rows;
use crate::resident::states::States;
#[cfg(test)]
use crate::resident::tests::prefill_demand;
use infer_core::{Error, ErrorCode, Result};
use infer_kernel_api::abi::SampleRow;
use infer_speculation::LaneDecision;
use infer_spi::media::mrope::ROTARY_AXES;
use std::future::Future;
use std::mem::take;
use std::time::Instant;

/// Chunk replay parameters grouped to keep timed and untimed helpers concise.
struct ChunkReplay<'a> {
    graph: &'a Graph,
    readout: Option<&'a Graph>,
    profile: Option<&'a PrefillProfile>,
    report_last: bool,
    lanes: usize,
    position: usize,
    hidden_dim: usize,
    read_hidden: bool,
}

impl BatchGraph {
    /// Device hidden rows of this graph's prompt lanes, valid after a replay.
    pub(crate) fn hidden_rows(&self) -> Allocation<f32> {
        self.hidden[0].clone()
    }

    /// Device draft features of this graph's prompt lanes, valid after a replay.
    pub(crate) fn feature_rows(&self) -> Option<Allocation<f32>> {
        self.features.clone()
    }

    /// The storage of the recurrent state at a chunk's boundary, when these graphs store it.
    pub(crate) const fn boundary_states(&self) -> Option<&States> {
        self.boundary.as_ref()
    }

    /// Replay one prompt chunk, storing the recurrent state after its first `boundary` rows,
    /// with optional structured host/device timing breakdown.
    pub(crate) async fn run_prompt_timed_async(
        &mut self,
        device: &CudaDevice,
        (tokens, position): (&[u32], usize),
        (read_logits, hidden_readout): (bool, HiddenReadout),
        boundary: usize,
        timing: Option<&mut PrefillReplayTiming>,
    ) -> Result<BatchOutput> {
        if self.width >= PREFILL_LANES {
            let overrides = PromptOverrides {
                lanes: &[],
                rotary: None,
                boundary,
            };
            return self
                .run32_timed_async(
                    device,
                    (tokens, position),
                    Some(read_logits),
                    hidden_readout,
                    overrides,
                    timing,
                )
                .await;
        }
        if let Some(timing) = timing {
            return self
                .run_narrow_prompt_timed_async(
                    device,
                    (tokens, position),
                    (read_logits, hidden_readout),
                    timing,
                )
                .await;
        }
        self.run_narrow_prompt_unprofiled_async(
            device,
            (tokens, position),
            (read_logits, hidden_readout),
        )
        .await
    }

    fn ensure_chunk_events(&mut self, device: &CudaDevice) -> Result<()> {
        if self.chunk_events.is_none() {
            let start = device.tile().event()?;
            let end = device.tile().event()?;
            self.chunk_events = Some((start, end));
        }
        Ok(())
    }

    /// Narrow (`width < PREFILL_LANES`) prompt chunk replay with host/device timing breakdown.
    async fn run_narrow_prompt_timed_async(
        &mut self,
        device: &CudaDevice,
        (tokens, position): (&[u32], usize),
        (read_logits, hidden_readout): (bool, HiddenReadout),
        timing: &mut PrefillReplayTiming,
    ) -> Result<BatchOutput> {
        self.ensure_chunk_events(device)?;
        let prep_started = Instant::now();
        let read_hidden = hidden_readout == HiddenReadout::Host;
        let graph = if read_logits {
            &self.prefill_last
        } else {
            self.prefill.as_ref().unwrap_or(&self.prefill_last)
        };
        Self::update_metadata(
            graph,
            &mut self.metadata,
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            PromptOverrides {
                lanes: &[],
                rotary: None,
                boundary: 0,
            },
        )?;
        Self::validate_prefill_state(tokens.len(), position, self.state_offset, self.capacity)?;
        if let Some(info) = self.prefill_info.as_ref() {
            metadata::update(
                graph,
                info.buffer(),
                [
                    i32::try_from(position).map_err(error)?,
                    i32::try_from(tokens.len()).map_err(error)?,
                    self.state_offset,
                    0,
                ],
            )?;
        }
        let mut sources = Vec::with_capacity(2 * tokens.len());
        for lane in 0..tokens.len() {
            let logits = read_logits && lane + 1 == tokens.len();
            sources.push(read_hidden.then(|| ReadbackSource::all(&self.hidden[lane])));
            sources.push(logits.then(|| ReadbackSource::all(&self.logits[lane])));
        }
        timing.host_prep_us = duration_us(prep_started.elapsed());
        let widen = (hidden_readout != HiddenReadout::None)
            .then_some(self.readout.as_ref())
            .flatten();
        Self::submit_and_fence_chunk(device, graph, widen, self.chunk_events.as_ref(), timing)
            .await?;
        let readback_started = Instant::now();
        let mut rows = self
            .readbacks
            .read_sources_async(device, &sources)
            .await?
            .into_iter();
        let output = (0..tokens.len())
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch logits readback"))?,
                ))
            })
            .collect::<Result<BatchOutput>>()?;
        timing.readback_d2h_us = duration_us(readback_started.elapsed());
        Ok(output)
    }

    /// Narrow (`width < PREFILL_LANES`) unprofiled prompt chunk replay honoring [`HiddenReadout`].
    async fn run_narrow_prompt_unprofiled_async(
        &mut self,
        device: &CudaDevice,
        (tokens, position): (&[u32], usize),
        (read_logits, hidden_readout): (bool, HiddenReadout),
    ) -> Result<BatchOutput> {
        let read_hidden = hidden_readout == HiddenReadout::Host;
        let graph = if read_logits {
            &self.prefill_last
        } else {
            self.prefill.as_ref().unwrap_or(&self.prefill_last)
        };
        Self::update_metadata(
            graph,
            &mut self.metadata,
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            PromptOverrides {
                lanes: &[],
                rotary: None,
                boundary: 0,
            },
        )?;
        Self::validate_prefill_state(tokens.len(), position, self.state_offset, self.capacity)?;
        if let Some(info) = self.prefill_info.as_ref() {
            metadata::update(
                graph,
                info.buffer(),
                [
                    i32::try_from(position).map_err(error)?,
                    i32::try_from(tokens.len()).map_err(error)?,
                    self.state_offset,
                    0,
                ],
            )?;
        }
        let mut sources = Vec::with_capacity(2 * tokens.len());
        for lane in 0..tokens.len() {
            let logits = read_logits && lane + 1 == tokens.len();
            sources.push(read_hidden.then(|| ReadbackSource::all(&self.hidden[lane])));
            sources.push(logits.then(|| ReadbackSource::all(&self.logits[lane])));
        }
        let widen = (hidden_readout != HiddenReadout::None)
            .then_some(self.readout.as_ref())
            .flatten();
        let mut rows = self
            .readbacks
            .run_async(device, graph, widen, &sources)
            .await?
            .into_iter();
        (0..tokens.len())
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch logits readback"))?,
                ))
            })
            .collect()
    }

    /// Bracket graph + optional widen with two stream events, fence, and record device/wait times.
    async fn submit_and_fence_chunk(
        device: &CudaDevice,
        graph: &Graph,
        readout: Option<&Graph>,
        events: Option<&(Event, Event)>,
        timing: &mut PrefillReplayTiming,
    ) -> Result<()> {
        let submit_started = Instant::now();
        let started_ev = events.is_some_and(|(start, _)| start.record(device.tile()).is_ok());
        device.tile().submit(graph)?;
        if let Some(widen) = readout {
            device.tile().submit(widen)?;
        }
        let ended_ev =
            started_ev && events.is_some_and(|(_, end)| end.record(device.tile()).is_ok());
        timing.graph_submit_us = duration_us(submit_started.elapsed());
        let wait_started = Instant::now();
        device.fence().await?;
        let await_us = duration_us(wait_started.elapsed());
        let chunk_device_us = if ended_ev && let Some((start, end)) = events {
            start.elapsed_ms(end).ok().map_or(0, millis_to_micros)
        } else {
            0
        };
        timing.chunk_device_us = chunk_device_us;
        timing.cuda_wait_us = await_us.saturating_sub(chunk_device_us);
        Ok(())
    }

    pub(crate) async fn run_readout_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
        read_hidden: bool,
        plain_greedy: bool,
    ) -> Result<BatchReadout> {
        if self.width >= PREFILL_LANES {
            let hidden_readout = if read_hidden {
                HiddenReadout::Host
            } else {
                HiddenReadout::Device
            };
            return self
                .run32_async(
                    device,
                    tokens,
                    position,
                    prefill,
                    hidden_readout,
                    PromptOverrides {
                        lanes: &[],
                        rotary: None,
                        boundary: 0,
                    },
                )
                .await
                .map(BatchReadout::host);
        }
        let device_tokens = plain_greedy && prefill.is_none() && self.token_readout.is_some();
        self.prepare_narrow_readout(tokens, position, prefill)?;
        let sources =
            self.narrow_readback_sources(tokens.len(), prefill, read_hidden, device_tokens);
        let graph = match prefill {
            None => self
                .graph
                .as_ref()
                .ok_or_else(|| Error::invalid("prompt-only batch cannot verify"))?,
            Some(false) => self.prefill.as_ref().unwrap_or(&self.prefill_last),
            Some(true) => &self.prefill_last,
        };
        if device_tokens {
            let active: Vec<_> = (0..tokens.len()).collect();
            let readout = self
                .token_readout
                .as_mut()
                .ok_or_else(|| Error::invariant("batch token readout"))?;
            let widen = (read_hidden || readout.uses_exact_lm_head())
                .then_some(self.readout.as_ref())
                .flatten();
            let (rows, tokens) = readout
                .run_async(device, graph, widen, &mut self.readbacks, &sources, &active)
                .await?;
            return Ok(BatchReadout {
                rows,
                tokens: Some(tokens.into_iter().map(Some).collect()),
                decisions: None,
            });
        }
        let mut rows = self
            .readbacks
            .run_async(device, graph, self.readout.as_ref(), &sources)
            .await?
            .into_iter();
        (0..tokens.len())
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("batch logits readback"))?,
                ))
            })
            .collect::<Result<_>>()
            .map(BatchReadout::host)
    }

    fn prepare_narrow_readout(
        &mut self,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
    ) -> Result<()> {
        let graph = match prefill {
            None => self
                .graph
                .as_ref()
                .ok_or_else(|| Error::invalid("prompt-only batch cannot verify"))?,
            Some(false) => self.prefill.as_ref().unwrap_or(&self.prefill_last),
            Some(true) => &self.prefill_last,
        };
        Self::update_metadata(
            graph,
            &mut self.metadata,
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            PromptOverrides {
                lanes: &[],
                rotary: None,
                boundary: 0,
            },
        )?;
        if prefill.is_some() {
            // A prompt graph's append and recurrent kernels resolve positions from this sidecar
            // rather than from the per-lane metadata. run32 writes it; this narrow path replayed
            // the same graphs without writing it, so they read the previous chunk's base - which
            // silently placed KV rows outside the chunk and, with a block table, out of the arena.
            // A verification-only graph has no sidecar: it reads the per-lane metadata above.
            Self::validate_prefill_state(tokens.len(), position, self.state_offset, self.capacity)?;
            if let Some(info) = self.prefill_info.as_ref() {
                metadata::update(
                    graph,
                    info.buffer(),
                    [
                        i32::try_from(position).map_err(error)?,
                        i32::try_from(tokens.len()).map_err(error)?,
                        self.state_offset,
                        0,
                    ],
                )?;
            }
        }
        Ok(())
    }

    fn narrow_readback_sources(
        &self,
        lanes: usize,
        prefill: Option<bool>,
        read_hidden: bool,
        device_tokens: bool,
    ) -> Vec<Option<ReadbackSource>> {
        let mut sources = Vec::with_capacity(2 * lanes);
        for lane in 0..lanes {
            let logits =
                !device_tokens && (prefill.is_none() || prefill == Some(true) && lane + 1 == lanes);
            sources.push(read_hidden.then(|| ReadbackSource::all(&self.hidden[lane])));
            sources.push(logits.then(|| ReadbackSource::all(&self.logits[lane])));
        }
        sources
    }

    /// State positions this graph lags its `RoPE` position by.
    fn validate_prefill_state(
        count: usize,
        position: usize,
        state_offset: i32,
        capacity: usize,
    ) -> Result<()> {
        let last_row =
            i64::try_from(position).map_err(error)? + i64::try_from(count).map_err(error)? - 1
                + i64::from(state_offset);
        if last_row >= i64::try_from(capacity).map_err(error)? {
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "prompt state rows end at {last_row} (base {position}, {count} tokens, offset {state_offset}), past the {capacity}-token KV arena"
                ),
            ));
        }
        Ok(())
    }
    #[must_use]
    pub const fn state_offset(&self) -> i32 {
        self.state_offset
    }

    /// One lane's metadata tuple, with the same inactive-tail and capacity contract as the
    /// per-lane updater. Both the scalar and the batched staging paths consume this function.
    fn metadata_rows(
        width: usize,
        capacity: usize,
        tokens: &[u32],
        position: usize,
        state_offset: i32,
        overrides: PromptOverrides<'_>,
    ) -> Result<Vec<[i32; METADATA_FIELDS]>> {
        let mut rows = Vec::with_capacity(width);
        for lane in 0..width {
            let token = tokens.get(lane).copied().unwrap_or(0);
            let pos = i32::try_from(position + lane).map_err(error)?;
            let state_pos = if width >= PREFILL_LANES && lane >= tokens.len() {
                -1
            } else {
                pos.saturating_add(state_offset)
            };
            // A KV row past the arena would be written out of bounds by the state kernels, and
            // the earlier kernels only report that on a checked load. Refuse it here, where the
            // numbers are still host-side.
            // `-1` is the inactive sentinel the kernels skip; anything below it, or at or past
            // the arena depth, would address a row the state kernels do not check on store.
            if state_pos < -1 || state_pos >= i32::try_from(capacity).map_err(error)? {
                return Err(Error::new(
                    ErrorCode::Capacity,
                    format!(
                        "state position {state_pos} (base {position}, lane {lane}, offset {state_offset}) \
                         exceeds the {capacity}-token KV arena"
                    ),
                ));
            }
            rows.push([
                pos,
                i32::try_from(token).map_err(error)?,
                state_pos,
                i32::from(overrides.lanes.get(lane).copied().unwrap_or(false)),
            ]);
        }
        Ok(rows)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "Launch fields are independent scalars; bundling them would hide the metadata contract"
    )]
    fn update_metadata(
        graph: &Graph,
        metadata: &mut [Allocation<i32>],
        width: usize,
        capacity: usize,
        tokens: &[u32],
        position: usize,
        state_offset: i32,
        overrides: PromptOverrides<'_>,
    ) -> Result<()> {
        let rows = Self::metadata_rows(width, capacity, tokens, position, state_offset, overrides)?;
        for (metadata, values) in metadata.iter_mut().take(width).zip(rows) {
            metadata::update(graph, metadata.buffer(), values)?;
        }
        Ok(())
    }

    /// Stage all prompt lanes' metadata in one host-to-device copy instead of one tiny
    /// `graph.update` kernel per lane. The rows stay in the same owner the captured graph
    /// already points at, so only the transfer granularity changes.
    fn update_metadata_batch(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        overrides: PromptOverrides<'_>,
    ) -> Result<()> {
        let owner = self
            .metadata_owner
            .as_mut()
            .ok_or_else(|| Error::invariant("batched metadata owner"))?;
        stage_metadata_batch(
            device,
            owner,
            (&mut self.metadata_upload, &mut self.metadata_staging),
            self.width,
            self.capacity,
            tokens,
            position,
            self.state_offset,
            overrides,
        )
    }

    fn validate_prompt_positions(&self, count: usize, position: usize) -> Result<()> {
        // The slot-decode path already refuses a state position past the arena
        // (`stage_lanes`); the prompt path has to as well, because the prefill append and
        // decode kernels address that many rows of KV without a checked load.
        let last_row =
            i64::try_from(position).map_err(error)? + i64::try_from(count).map_err(error)? - 1
                + i64::from(self.state_offset);
        if last_row >= i64::try_from(self.capacity).map_err(error)? {
            return Err(Error::new(
                ErrorCode::Capacity,
                format!(
                    "prompt state rows end at {last_row} (base {position}, {} tokens, offset {}), \
                     past the {}-token KV arena",
                    count, self.state_offset, self.capacity
                ),
            ));
        }
        Ok(())
    }

    fn prompt_readout_graph<'a>(
        regular: (Option<&'a Graph>, &'a Graph),
        selected: Option<&'a PromptGraphs>,
        state: Option<&'a Graph>,
        readout: Option<bool>,
        read_hidden: bool,
    ) -> Result<&'a Graph> {
        let last = selected.map_or(regular.1, |graphs| &graphs.prefill_last);
        let prefill = selected
            .map_or(regular.0, |graphs| graphs.prefill.as_ref())
            .unwrap_or(last);
        match readout {
            Some(false) => {
                #[cfg(test)]
                if !read_hidden && prefill_demand::enabled() {
                    let state = selected.map_or(state, |graphs| graphs.state_prefill.as_ref());
                    return Ok(state.unwrap_or(prefill));
                }
                #[cfg(not(test))]
                let _ = (read_hidden, state);
                Ok(prefill)
            }
            Some(true) => Ok(last),
            None => Err(Error::invalid("prompt-only batch cannot verify")),
        }
    }

    /// Batched slots read back in one copy each; per-lane rows are split on host.
    async fn run32_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        prefill: Option<bool>,
        hidden_readout: HiddenReadout,
        overrides: PromptOverrides<'_>,
    ) -> Result<BatchOutput> {
        self.run32_timed_async(
            device,
            (tokens, position),
            prefill,
            hidden_readout,
            overrides,
            None,
        )
        .await
    }

    /// Build `[hidden, logits]` readback source descriptors for one wide prompt replay.
    fn prompt_readback_sources(
        &self,
        lanes: usize,
        prefill: Option<bool>,
        read_hidden: bool,
    ) -> ([Option<ReadbackSource>; 2], usize) {
        let hidden_dim = self.hidden[0].len() / self.width;
        // A one-row logits slot already holds the final lane.
        let single_logits = self.prompt_row.is_some();
        let vocabulary = self.logits[0].len() / if single_logits { 1 } else { self.width };
        let sources = [
            read_hidden.then(|| ReadbackSource::slice(&self.hidden[0], 0, lanes * hidden_dim)),
            (prefill == Some(true)).then(|| {
                ReadbackSource::slice(
                    &self.logits[0],
                    if single_logits {
                        0
                    } else {
                        (lanes - 1) * vocabulary
                    },
                    vocabulary,
                )
            }),
        ];
        (sources, hidden_dim)
    }

    /// Batched prompt chunk replay with optional structured host/device timing breakdown.
    async fn run32_timed_async(
        &mut self,
        device: &CudaDevice,
        (tokens, position): (&[u32], usize),
        prefill: Option<bool>,
        hidden_readout: HiddenReadout,
        overrides: PromptOverrides<'_>,
        mut timing: Option<&mut PrefillReplayTiming>,
    ) -> Result<BatchOutput> {
        if timing.is_some() {
            self.ensure_chunk_events(device)?;
        }
        let host_prep_started = timing.as_ref().map(|_| Instant::now());
        let read_hidden = hidden_readout == HiddenReadout::Host;
        self.validate_prompt_positions(tokens.len(), position)?;
        self.update_prompt_rotary(device, tokens.len(), position, overrides.rotary)?;
        // Stage batched metadata before taking the graph borrow; the owner is a disjoint
        // field and the copy is ordered on the same stream as the later replay.
        let staged_metadata = self.metadata_owner.is_some();
        if staged_metadata {
            self.update_metadata_batch(device, tokens, position, overrides)?;
        }
        let precise = self.precise.is_some()
            && position
                .checked_add(tokens.len())
                .is_some_and(|end| end <= precise_prefix_positions());
        #[cfg(test)]
        let state = self.state_prefill.as_ref();
        #[cfg(not(test))]
        let state = None;
        let graph = Self::prompt_readout_graph(
            (self.prefill.as_ref(), &self.prefill_last),
            self.precise.as_ref().filter(|_| precise),
            state,
            prefill,
            read_hidden,
        )?;
        if !staged_metadata {
            Self::update_metadata(
                graph,
                &mut self.metadata,
                self.width,
                self.capacity,
                tokens,
                position,
                self.state_offset,
                overrides,
            )?;
        }
        metadata::update(
            graph,
            self.prefill_info
                .as_ref()
                .ok_or_else(|| Error::invariant("prefill metadata"))?
                .buffer(),
            [
                i32::try_from(position).map_err(error)?,
                i32::try_from(tokens.len()).map_err(error)?,
                self.state_offset,
                i32::try_from(overrides.boundary).map_err(error)?,
            ],
        )?;
        let (sources, hidden_dim) =
            self.prompt_readback_sources(tokens.len(), prefill, read_hidden);
        if let (Some(t), Some(started)) = (timing.as_deref_mut(), host_prep_started) {
            t.host_prep_us = duration_us(started.elapsed());
        }
        let profile = if precise {
            &self.precise_profile
        } else {
            &self.profile
        };
        let widen = (hidden_readout != HiddenReadout::None)
            .then_some(self.readout.as_ref())
            .flatten();
        let replay = ChunkReplay {
            graph,
            readout: widen,
            profile: profile.as_ref().filter(|p| p.needs_report()),
            report_last: prefill == Some(true) || self.prefill.is_none(),
            lanes: tokens.len(),
            position,
            hidden_dim,
            read_hidden,
        };
        if let Some(timing) = timing {
            return Self::replay_chunk_timed_async(
                device,
                &mut self.readbacks,
                self.chunk_events.as_ref(),
                &replay,
                &sources,
                timing,
            )
            .await;
        }
        Self::replay_chunk_unprofiled_async(device, &mut self.readbacks, &replay, &sources).await
    }

    async fn replay_chunk_unprofiled_async(
        device: &CudaDevice,
        readbacks: &mut Readbacks,
        replay: &ChunkReplay<'_>,
        sources: &[Option<ReadbackSource>],
    ) -> Result<BatchOutput> {
        if sources.iter().all(Option::is_none) && replay.profile.is_none() {
            // The host reads nothing; launch the widen graph only when a device consumer reads
            // this chunk's widened hidden or draft feature rows.
            match replay.readout {
                Some(widen) => {
                    device.tile().submit(replay.graph)?;
                    device.tile().run(widen.launch()).await?;
                }
                None => device.tile().run(replay.graph.launch()).await?,
            }
            return Ok(vec![(Vec::new(), Vec::new()); replay.lanes]);
        }
        let rows = readbacks
            .run_async(device, replay.graph, replay.readout, sources)
            .await;
        if rows.is_ok()
            && let Some(profile) = replay.profile
        {
            let _ = profile.report(replay.report_last, replay.lanes, replay.position);
        }
        Self::prompt_rows(rows?, (replay.lanes, replay.hidden_dim), replay.read_hidden)
    }

    async fn replay_chunk_timed_async(
        device: &CudaDevice,
        readbacks: &mut Readbacks,
        events: Option<&(Event, Event)>,
        replay: &ChunkReplay<'_>,
        sources: &[Option<ReadbackSource>],
        timing: &mut PrefillReplayTiming,
    ) -> Result<BatchOutput> {
        Self::submit_and_fence_chunk(device, replay.graph, replay.readout, events, timing).await?;
        if let Some(profile) = replay.profile {
            let report_started = Instant::now();
            timing.op_class_ns = profile.report(replay.report_last, replay.lanes, replay.position);
            timing.profile_report_us = duration_us(report_started.elapsed());
        }
        if sources.iter().all(Option::is_none) {
            return Ok(vec![(Vec::new(), Vec::new()); replay.lanes]);
        }
        let readback_started = Instant::now();
        let rows = readbacks.read_sources_async(device, sources).await?;
        let output =
            Self::prompt_rows(rows, (replay.lanes, replay.hidden_dim), replay.read_hidden)?;
        timing.readback_d2h_us = duration_us(readback_started.elapsed());
        Ok(output)
    }

    fn prompt_rows(
        rows: Vec<Vec<f32>>,
        (lanes, hidden_dim): (usize, usize),
        read_hidden: bool,
    ) -> Result<BatchOutput> {
        let mut rows = rows.into_iter();
        let hidden_rows = rows
            .next()
            .ok_or_else(|| Error::invariant("batch hidden readback"))?;
        let mut logits = rows
            .next()
            .ok_or_else(|| Error::invariant("batch logits readback"))?;
        (0..lanes)
            .map(|lane| {
                let hidden = if read_hidden {
                    hidden_rows[lane * hidden_dim..(lane + 1) * hidden_dim].to_vec()
                } else {
                    Vec::new()
                };
                let logits = if lane + 1 == lanes {
                    take(&mut logits)
                } else {
                    Vec::new()
                };
                Ok((hidden, logits))
            })
            .collect()
    }

    /// Write the per-lane `(t, h, w)` table a prompt chunk's M-RoPE kernel reads.
    fn update_prompt_rotary(
        &mut self,
        device: &CudaDevice,
        lanes: usize,
        position: usize,
        rotary: Option<&[[usize; ROTARY_AXES]]>,
    ) -> Result<()> {
        let Some(table) = self.prefill_rotary.as_mut() else {
            return Ok(());
        };
        let values = prompt_rotary_values(self.width, lanes, position, rotary)?;
        self.rotary_staging.copy(device, table, &values)
    }

    /// Replay one prompt chunk whose media lanes carry precomputed embeddings.
    ///
    /// The caller has already copied each media row into its lane's external slot on the device
    /// stream; `overrides[lane]` selects that slot in the embedding kernel.
    pub(crate) async fn run_media_async(
        &mut self,
        device: &CudaDevice,
        tokens: &[u32],
        position: usize,
        (read_logits, hidden_readout): (bool, HiddenReadout),
        overrides: PromptOverrides<'_>,
    ) -> Result<BatchOutput> {
        if overrides.lanes.len() != tokens.len() {
            return Err(Error::invalid("media prefill overrides"));
        }
        self.run32_async(
            device,
            tokens,
            position,
            Some(read_logits),
            hidden_readout,
            overrides,
        )
        .await
    }

    #[cfg(test)]
    #[expect(
        clippy::used_underscore_binding,
        reason = "Test observes the retained graph owner allocation"
    )]
    pub(in crate::resident) fn test_fusion_scratch_bytes(&self) -> usize {
        // Prompt graphs share their fusion rows through the program's scratch.
        let scratch = self._prompt_scratch.as_ref().map_or(0, |scratch| {
            scratch.lock().map_or(0, |scratch| {
                scratch
                    .fusion
                    .as_ref()
                    .map_or(0, fusion_batch::Workspace::bytes)
            })
        });
        scratch
            + self
                ._fusion
                .as_ref()
                .map_or(0, fusion_batch::Workspace::bytes)
    }

    /// Passive readback of the most recent prompt replay; never launches a graph.
    #[cfg(test)]
    pub(in crate::resident) fn test_retained_prompt_hidden(
        &self,
        device: &CudaDevice,
        position: usize,
        rows: usize,
    ) -> Result<Vec<Vec<f32>>> {
        if rows == 0 || rows > self.width || self.hidden.len() != 1 {
            return Err(Error::invalid("test retained prompt rows"));
        }
        let info = device.runtime().read(
            self.prefill_info
                .as_ref()
                .ok_or_else(|| Error::invariant("test retained prompt metadata"))?,
        )?;
        let expected = [
            i32::try_from(position).map_err(error)?,
            i32::try_from(rows).map_err(error)?,
        ];
        if info.get(..2) != Some(expected.as_slice()) {
            return Err(Error::invalid(
                "test retained prompt is not the requested replay",
            ));
        }
        let values = device.runtime().read(&self.hidden[0])?;
        let columns = values.len() / self.width;
        if columns == 0 || values.len() % self.width != 0 {
            return Err(Error::invariant("test retained prompt hidden shape"));
        }
        Ok(values
            .chunks_exact(columns)
            .take(rows)
            .map(<[f32]>::to_vec)
            .collect())
    }

    pub(crate) fn restore_async<'a>(
        &self,
        device: &'a CudaDevice,
        count: usize,
    ) -> impl Future<Output = Result<()>> + Send + 'a {
        let launch = self
            .restore
            .get(count - 1)
            .map(Graph::launch)
            .ok_or_else(|| Error::invalid("batch commit count"));
        async move { device.tile().run(launch?).await }
    }
}

pub(in crate::resident) fn prompt_rotary_values(
    width: usize,
    lanes: usize,
    position: usize,
    rotary: Option<&[[usize; ROTARY_AXES]]>,
) -> Result<Vec<i32>> {
    if lanes > width || rotary.is_some_and(|values| values.len() != lanes) {
        return Err(Error::invalid("prompt rotary table width"));
    }
    let elements = width
        .checked_mul(ROTARY_AXES)
        .ok_or_else(|| Error::invalid("prompt rotary table overflow"))?;
    let mut values = vec![0_i32; elements];
    for lane in 0..lanes {
        let axes = if let Some(rotary) = rotary {
            rotary[lane]
        } else {
            let value = position
                .checked_add(lane)
                .ok_or_else(|| Error::invalid("prompt rotary position overflow"))?;
            [value; ROTARY_AXES]
        };
        for (target, axis) in values[lane * ROTARY_AXES..][..ROTARY_AXES]
            .iter_mut()
            .zip(axes)
        {
            *target = i32::try_from(axis).map_err(error)?;
        }
    }
    Ok(values)
}

/// Stage one prompt chunk's batched metadata rows into their existing owner.
///
/// The pinned source remains owned by the graph. The caller awaits replay completion
/// before the next prompt chunk can overwrite this staging storage.
#[expect(
    clippy::too_many_arguments,
    reason = "The staging contract names each launch scalar explicitly instead of hiding them"
)]
pub(in crate::resident) fn stage_metadata_batch(
    device: &CudaDevice,
    owner: &Allocation<i32>,
    (upload, staging): (&mut Vec<i32>, &mut PinnedUpload<i32>),
    width: usize,
    capacity: usize,
    tokens: &[u32],
    position: usize,
    state_offset: i32,
    overrides: PromptOverrides<'_>,
) -> Result<()> {
    let rows =
        BatchGraph::metadata_rows(width, capacity, tokens, position, state_offset, overrides)?;
    upload.clear();
    for row in rows {
        upload.extend_from_slice(&row);
    }
    staging.copy(device, owner, upload)
}

impl SlotDecodeGraph {
    #[cfg(test)]
    pub(in crate::resident) fn test_hidden(
        &self,
        device: &CudaDevice,
        slot: usize,
    ) -> Result<Vec<f32>> {
        if slot >= self.width {
            return Err(Error::invalid("test hidden slot"));
        }
        let values = device.runtime().read(&self.hidden)?;
        let columns = values.len() / self.width;
        Ok(values[slot * columns..(slot + 1) * columns].to_vec())
    }

    /// Validate the lane set against the cursors, then stage every slot's metadata for
    /// the next replay. `graph` only retains the metadata writes until that replay.
    fn stage_lanes(
        metadata: &mut Vec<i32>,
        cursors: &[usize],
        width: usize,
        external_hidden: bool,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
    ) -> Result<()> {
        if lanes.is_empty() || lanes.len() > width {
            return Err(Error::invalid("slot decode lane count"));
        }
        let mut per_slot = vec![None; width];
        for &(slot, token, rope_pos, state_pos) in lanes {
            if slot >= width
                || per_slot[slot].is_some()
                || usize::try_from(token).map_err(error)? >= vocabulary
                || state_pos >= capacity
            {
                return Err(Error::invalid("slot decode slot, token or position"));
            }
            if state_pos != cursors[slot] {
                return Err(Error::invalid("nonsequential slot state position"));
            }
            per_slot[slot] = Some((token, rope_pos, state_pos));
        }
        metadata.clear();
        for entry in per_slot.iter().take(width) {
            let values = match *entry {
                Some((token, rope_pos, state_pos)) => [
                    i32::try_from(rope_pos).map_err(error)?,
                    i32::try_from(token).map_err(error)?,
                    i32::try_from(state_pos).map_err(error)?,
                    i32::from(external_hidden),
                ],
                None => [0, 0, INACTIVE_LANE_STATE_POSITION, 0],
            };
            metadata.extend_from_slice(&values);
        }
        Ok(())
    }

    /// Device hidden buffer and per-slot row width in `f32` elements.
    pub(in crate::resident) fn hidden_allocation(&self) -> (&Allocation<f32>, usize) {
        (&self.hidden, self.hidden.len() / self.width)
    }

    /// Replay one decode step for the active lanes in `lanes` (output order); every other
    /// lane is masked with a `-1` state position so its slot's state stays untouched.
    ///
    /// Each active lane's state position must equal the slot cursor (same nonsequential
    /// rejection as the single-step path) and advances it by one on success. Returns one
    /// `(hidden, logits)` pair per active lane; external-hidden draft graphs return
    /// hidden rows for their next step, while target decode uses logits-only readout.
    /// # Errors
    /// Rejects empty/oversized lane sets, duplicate or unknown slots, out-of-vocabulary
    /// tokens, out-of-capacity state positions, stale cursors and CUDA replay failures.
    #[cfg(test)]
    pub(crate) async fn run_lanes_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
        read_logits: bool,
    ) -> Result<BatchOutput> {
        Ok(self
            .run_lanes_readout_async(
                device,
                lanes,
                (capacity, vocabulary),
                read_logits,
                LaneReadout::Host,
                if self.external_hidden {
                    HiddenReadout::Host
                } else {
                    HiddenReadout::None
                },
            )
            .await?
            .rows)
    }

    /// Whether the graph samples its lanes on the device instead of reading their logits.
    pub(in crate::resident) const fn samples_on_device(&self) -> bool {
        self.sample_readout.is_some()
    }

    /// [`Self::run_lanes_async`] with the lanes' tokens decided as `readout` asks: plain-greedy
    /// selection or device sampling reads hidden rows plus a token per lane instead of logits.
    /// # Errors
    /// As [`Self::run_lanes_async`], plus rejected device decisions.
    async fn run_lane_tokens(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        active: &[usize],
        read_logits: bool,
        needs_widen: bool,
    ) -> Result<(BatchOutput, Vec<u32>)> {
        let graph = if read_logits {
            &self.graph
        } else {
            self.state_only
                .as_ref()
                .ok_or_else(|| Error::invalid("state-only draft graph"))?
        };
        let readout = self
            .token_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot token readout"))?;
        let widen = (needs_widen || readout.uses_exact_lm_head())
            .then_some(self.readout.as_ref())
            .flatten();
        let readout_base = if readout.uses_exact_lm_head() {
            self.state_only
                .as_ref()
                .ok_or_else(|| Error::invariant("exact lm_head state-only graph missing"))?
        } else {
            graph
        };
        readout
            .run_async(
                device,
                readout_base,
                widen,
                &mut self.readbacks,
                sources,
                active,
            )
            .await
    }

    pub(crate) async fn run_lanes_readout_async(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        (capacity, vocabulary): (usize, usize),
        read_logits: bool,
        readout: LaneReadout<'_>,
        hidden_readout: HiddenReadout,
    ) -> Result<BatchReadout> {
        let device_tokens = read_logits
            && matches!(readout, LaneReadout::PlainGreedy)
            && self.token_readout.is_some();
        let sample_rows = match readout {
            LaneReadout::Sample(rows, _) if read_logits && self.sample_readout.is_some() => {
                Some(rows)
            }
            _ => None,
        };
        let needs_widen =
            read_logits && self.external_hidden && hidden_readout != HiddenReadout::None;
        let reads_hidden =
            read_logits && self.external_hidden && hidden_readout == HiddenReadout::Host;
        Self::stage_lanes(
            &mut self.metadata_upload,
            &self.cursors,
            self.width,
            self.external_hidden,
            lanes,
            capacity,
            vocabulary,
        )?;
        self.metadata_staging
            .copy(device, &self.metadata_owner, &self.metadata_upload)?;
        let vocabulary = self.logits.len() / self.width;
        let mut sources = Vec::with_capacity(2 * lanes.len());
        for &(slot, ..) in lanes {
            sources.push(reads_hidden.then(|| {
                ReadbackSource::slice(
                    &self.hidden,
                    slot * (self.hidden.len() / self.width),
                    self.hidden.len() / self.width,
                )
            }));
            sources.push(
                (read_logits && !device_tokens && sample_rows.is_none())
                    .then(|| ReadbackSource::slice(&self.logits, slot * vocabulary, vocabulary)),
            );
        }
        if let Some(rows) = sample_rows {
            return self
                .sample_lanes(device, &sources, lanes, rows, needs_widen)
                .await;
        }
        let (output, tokens) = if device_tokens {
            let active: Vec<_> = lanes.iter().map(|&(slot, ..)| slot).collect();
            let (rows, tokens) = self
                .run_lane_tokens(device, &sources, &active, read_logits, needs_widen)
                .await?;
            (Some(rows), Some(tokens.into_iter().map(Some).collect()))
        } else {
            (None, None)
        };
        let rows = if output.is_none() {
            let graph = if read_logits {
                &self.graph
            } else {
                self.state_only
                    .as_ref()
                    .ok_or_else(|| Error::invalid("state-only draft graph"))?
            };
            let widen = needs_widen.then_some(self.readout.as_ref()).flatten();
            self.readbacks
                .run_async(device, graph, widen, &sources)
                .await?
        } else {
            Vec::new()
        };
        self.advance(lanes, read_logits);
        let mut rows = rows.into_iter();
        if let Some(rows) = output {
            return Ok(BatchReadout {
                rows,
                tokens,
                decisions: None,
            });
        }
        lanes
            .iter()
            .map(|_| {
                Ok((
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot hidden readback"))?,
                    rows.next()
                        .ok_or_else(|| Error::invariant("slot logits readback"))?,
                ))
            })
            .collect::<Result<_>>()
            .map(BatchReadout::host)
    }

    /// Replay with device sampling over `rows` (one per graph lane), read each lane's hidden row
    /// and decision, then the logits of lanes the kernel left to the host.
    async fn sample_lanes(
        &mut self,
        device: &CudaDevice,
        sources: &[Option<ReadbackSource>],
        lanes: &[SlotLane],
        rows: &[SampleRow],
        needs_widen: bool,
    ) -> Result<BatchReadout> {
        let active = |slot: usize| lanes.iter().any(|&(lane, ..)| lane == slot);
        let sample = self
            .sample_readout
            .as_mut()
            .ok_or_else(|| Error::invariant("slot decode sample readout"))?;
        sample.upload(device, (rows, None), active)?;
        #[cfg(test)]
        count_decode_round();
        let widen = (needs_widen || sources.iter().step_by(2).any(Option::is_some))
            .then_some(self.readout.as_ref())
            .flatten();
        let (read, words) = self
            .readbacks
            .run_with_tokens_async(device, &self.graph, widen, sources, sample.tail())
            .await?;
        // The replay advanced the slots even if reading the rest fails.
        self.advance(lanes, true);
        let words = words
            .first()
            .ok_or_else(|| Error::invariant("slot decode sample results"))?;
        let by_slot = self
            .sample_readout
            .as_ref()
            .ok_or_else(|| Error::invariant("slot decode sample readout"))?
            .decisions(rows, words, active)?;
        let decisions: Vec<_> = lanes
            .iter()
            .map(|&(slot, ..)| by_slot.get(slot).copied().unwrap_or(LaneDecision::Fallback))
            .collect();
        let fallback: Vec<_> = lanes
            .iter()
            .zip(&decisions)
            .map(|(&(slot, ..), decision)| (*decision == LaneDecision::Fallback).then_some(slot))
            .collect();
        let vocabulary = self.logits.len() / self.width;
        let rows = host_rows(
            device,
            &mut self.readbacks,
            read,
            (&self.logits, vocabulary),
            &fallback,
        )
        .await?;
        Ok(BatchReadout {
            rows,
            tokens: None,
            decisions: Some(decisions),
        })
    }

    /// Advance the cursors of `lanes` past a replay, and report its profile when it read logits.
    fn advance(&mut self, lanes: &[SlotLane], read_logits: bool) {
        if read_logits
            && let Some(profile) = &self.profile
            && let Some(&(.., rope_pos, _)) = lanes.first()
        {
            profile.report("slot_decode", lanes.len(), rope_pos);
        }
        for &(slot, ..) in lanes {
            self.cursors[slot] += 1;
        }
    }

    /// Replay the state-only graph for `lanes` without a readback or a stream sync: a
    /// draft catch-up needs the state writes, never the outputs. Completion is carried
    /// by the next readback on this stream or the pool's drop barrier.
    /// # Errors
    /// Rejects the same lane/position errors as [`Self::run_lanes`], a missing state-only
    /// graph, and CUDA launch failures detected at enqueue time.
    pub fn replay_detached(
        &mut self,
        device: &CudaDevice,
        lanes: &[SlotLane],
        capacity: usize,
        vocabulary: usize,
    ) -> Result<()> {
        let graph = self
            .state_only
            .as_ref()
            .ok_or_else(|| Error::invalid("state-only draft graph"))?;
        Self::stage_lanes(
            &mut self.metadata_upload,
            &self.cursors,
            self.width,
            self.external_hidden,
            lanes,
            capacity,
            vocabulary,
        )?;
        self.metadata_staging
            .copy(device, &self.metadata_owner, &self.metadata_upload)?;
        device.tile().submit(graph)?;
        for &(slot, ..) in lanes {
            self.cursors[slot] += 1;
        }
        Ok(())
    }

    /// Drain the capture stream: the pool's teardown barrier for detached replays.
    /// # Errors
    /// Returns the driver error when the stream cannot be synchronized.
    pub(in crate::resident) fn barrier(&self) -> Result<()> {
        self.graph.drain()
    }

    /// Host-side state cursors of every slot.
    #[must_use]
    pub fn cursors(&self) -> &[usize] {
        &self.cursors
    }

    /// Seed a slot's cursor after binding a sequence's covered prefix into it.
    /// # Errors
    /// Rejects unknown slot indices.
    pub fn set_cursor(&mut self, slot: usize, position: usize) -> Result<()> {
        let cursor = self
            .cursors
            .get_mut(slot)
            .ok_or_else(|| Error::invalid("slot decode cursor"))?;
        *cursor = position;
        Ok(())
    }
}
