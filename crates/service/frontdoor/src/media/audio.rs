//! Audio inputs: WAV clips decoded to mono samples, then log-mel features and expanded audio
//! placeholders.
use super::{MediaIngest, MediaRequest, SOURCE_DIGEST_BYTES, read_url, source_digest};
use crate::cpu::CpuContext;
use infer_core::digest::lower_hex;
use infer_core::{Error, MediaId, Result};
use infer_ir::{MediaInput, MediaItem, Modality};
use infer_media_input::decode_wav;
use infer_model_input::{PreparedAudio, TextAssets};
use sha2::{Digest, Sha256};

/// Identity namespace for WAV sources and the log-mel extraction contract.
const AUDIO_IDENTITY_DOMAIN: &[u8] = b"inferloop-audio-wav-logmel-v1\0";

impl MediaIngest {
    /// Decode every clip, extract its features and expand the prompt's audio placeholders.
    ///
    /// `downloads` holds the fetched bytes of each remote clip; inline clips are decoded here.
    pub(super) fn prepare_audio_from(
        &self,
        assets: &TextAssets,
        prompt: &str,
        requests: &[MediaRequest],
        downloads: Vec<Option<Vec<u8>>>,
        context: &CpuContext,
    ) -> Result<(Vec<u32>, Vec<MediaInput>)> {
        let extractor = self
            .assets
            .audio
            .as_ref()
            .ok_or_else(|| Error::unsupported("this model accepts no audio input"))?;
        let rate = extractor.sampling_rate();
        let mut clips = Vec::with_capacity(requests.len());
        let mut digests = Vec::with_capacity(requests.len());
        for (request, bytes) in requests.iter().zip(downloads) {
            let bytes = match bytes {
                Some(bytes) => bytes,
                None => read_url(&request.url, None, self.source, Some(context))?,
            };
            digests.push(source_digest(&bytes, Some(context))?);
            let clip = decode_wav(&bytes)?;
            if usize::try_from(clip.sample_rate()).ok() != Some(rate) {
                return Err(Error::unsupported(format!(
                    "audio must be sampled at {rate} Hz, got {} Hz",
                    clip.sample_rate()
                )));
            }
            clips.push(clip.into_samples());
            context.check()?;
        }
        let samples: Vec<&[f32]> = clips.iter().map(Vec::as_slice).collect();
        let prepared = self.assets.prepare_audio(assets, prompt, &samples)?;
        context.check()?;
        let identity = (rate, extractor.bins());
        let media = audio_inputs(&prepared, digests.iter().map(|d| d.0), identity)?;
        Ok((prepared.tokens, media))
    }
}

/// One media input per clip, identified by its source bytes and the extraction geometry.
fn audio_inputs(
    prepared: &PreparedAudio,
    sources: impl ExactSizeIterator<Item = [u8; SOURCE_DIGEST_BYTES]>,
    geometry: (usize, usize),
) -> Result<Vec<MediaInput>> {
    if sources.len() != prepared.clips.len() || prepared.spans.len() != prepared.clips.len() {
        return Err(Error::invariant("audio clips, spans and sources disagree"));
    }
    let mut media = Vec::with_capacity(prepared.clips.len());
    for (index, ((clip, span), source)) in prepared
        .clips
        .iter()
        .zip(&prepared.spans)
        .zip(sources)
        .enumerate()
    {
        let id = u64::try_from(index)
            .ok()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Error::invalid("media identity overflow"))?;
        let mut digest = Sha256::new();
        digest.update(AUDIO_IDENTITY_DOMAIN);
        digest.update(source);
        for value in <[usize; 2]>::from(geometry) {
            digest.update(
                u64::try_from(value)
                    .map_err(|_| Error::invalid("audio identity geometry overflow"))?
                    .to_le_bytes(),
            );
        }
        media.push(MediaInput {
            id: MediaId::new(id)?,
            modality: Modality::Audio,
            content_digest: format!("sha256-source-v1:{}", lower_hex(&digest.finalize())),
            item: Some(MediaItem {
                modality: Modality::Audio,
                pixels: clip.features.clone().into(),
                grid: (1, clip.bins, clip.frames),
                span: span.clone(),
            }),
        });
    }
    Ok(media)
}
