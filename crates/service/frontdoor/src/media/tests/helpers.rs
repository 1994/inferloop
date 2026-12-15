//! Synchronous reference helpers and test-only constructors moved out of `media.rs`.
use super::super::images::Downloads;
use super::super::options::{ResizeMode, ResolvedOptions};
use super::super::{
    DECODE_TIMEOUT_SECONDS, MediaIngest, MediaRequest, PROBE_TIMEOUT_SECONDS, RGB_CHANNELS,
    SUBPROCESS_STREAM_BYTES, SourceDigest, SourcePolicy, TempPath, check_image_dimensions,
    create_exclusive, decode_frames, digest, image_digest_with_mode, load_image_bytes, materialize,
    probe, read_url, rgb_image, run_bounded,
};
use crate::cpu::CpuContext;
use infer_core::{Error, MediaId, Result};
use infer_ir::{MediaInput, MediaItem, Modality};
use infer_model_input::{ImageProcessor, RawImage, RawVideo, RgbImage, TextAssets};
use infer_spi::media::PreparedPrompt;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Duration;

impl MediaIngest {
    /// Synchronous test reference path: preprocess all media and expand placeholders.
    pub(super) fn prepare(
        &self,
        assets: &TextAssets,
        prompt: &str,
        requests: &[MediaRequest],
        context: &CpuContext,
    ) -> Result<(PreparedPrompt, Vec<MediaInput>)> {
        let modality = self.validate_requests(requests)?;
        let image_options = if modality == Modality::Image {
            Some(
                self.image_options
                    .resolve(None, self.assets.image_processor())?,
            )
        } else {
            None
        };
        let (prepared, image_sources) = match modality {
            Modality::Image => {
                let mut sources = Downloads(Vec::new());
                let (images, sources) = self.load_images(
                    requests,
                    &mut sources,
                    context,
                    super::super::ImageDecoder::Cpu,
                )?;
                let images = images
                    .into_iter()
                    .map(|image| image.into_raw(context))
                    .collect::<Result<Vec<_>>>()?;
                let options = image_options
                    .as_ref()
                    .ok_or_else(|| Error::invariant("image processor options"))?;
                (
                    options.prepare(assets, &self.assets.imported, prompt, images)?,
                    sources,
                )
            }
            Modality::Video => {
                let videos = requests
                    .iter()
                    .map(|request| load_video_with(&request.url, self.source, Some(context)))
                    .collect::<Result<Vec<_>>>()?;
                (
                    self.assets.prepare_video(assets, prompt, &videos)?,
                    Vec::new(),
                )
            }
            Modality::Text | Modality::Audio | Modality::Extension(_) => {
                return Err(Error::unsupported("unsupported media modality"));
            }
        };
        let media = media_inputs(&prepared, &modality, image_options.as_ref(), image_sources)?;
        Ok((prepared, media))
    }
}

impl TempPath {
    pub(super) fn create_at(path: PathBuf) -> Result<(Self, File)> {
        let file = create_exclusive(&path)?;
        Ok((Self { path }, file))
    }
}

fn media_inputs(
    prepared: &PreparedPrompt,
    modality: &Modality,
    image_options: Option<&ResolvedOptions>,
    image_sources: Vec<SourceDigest>,
) -> Result<Vec<MediaInput>> {
    if prepared.images.is_empty() || prepared.images.len() != prepared.spans.len() {
        return Err(Error::invalid(
            "prepared media is empty or has inconsistent spans",
        ));
    }
    if *modality == Modality::Image && image_sources.len() != prepared.images.len() {
        return Err(Error::invariant(
            "image source identities do not match prepared images",
        ));
    }
    let mut sources = image_sources.into_iter();
    let mut media = Vec::with_capacity(prepared.images.len());
    for (index, (image, span)) in prepared.images.iter().zip(&prepared.spans).enumerate() {
        let id = u64::try_from(index)
            .ok()
            .and_then(|value| value.checked_add(1))
            .ok_or_else(|| Error::invalid("media identity overflow"))?;
        let item = MediaItem {
            modality: modality.clone(),
            pixels: Arc::<[f32]>::from(image.pixels.as_slice()).into(),
            grid: image.grid,
            span: span.clone(),
        };
        media.push(MediaInput {
            id: MediaId::new(id)?,
            modality: (*modality).clone(),
            content_digest: if *modality == Modality::Image {
                let source = sources
                    .next()
                    .ok_or_else(|| Error::invariant("missing image source identity"))?;
                let options = image_options
                    .as_ref()
                    .ok_or_else(|| Error::invariant("image processor options"))?;
                image_digest_with_mode(source, &options.processor, options.resize)?
            } else {
                digest(&image.pixels, image.grid)
            },
            item: Some(item),
        });
    }
    Ok(media)
}

pub(super) fn image_digest(source: SourceDigest, processor: &ImageProcessor) -> Result<String> {
    image_digest_with_mode(source, processor, ResizeMode::Smart)
}

pub(super) fn load_image(url: &str) -> Result<RawImage> {
    load_image_with(url, SourcePolicy::Public, None).map(|(image, _)| image)
}

pub(super) fn load_image_with(
    url: &str,
    source: SourcePolicy,
    context: Option<&CpuContext>,
) -> Result<(RawImage, SourceDigest)> {
    let bytes = read_url(url, None, source, context)?;
    load_image_bytes(&bytes, context)
}

pub(super) fn load_video_with(
    url: &str,
    source: SourcePolicy,
    context: Option<&CpuContext>,
) -> Result<RawVideo> {
    let bytes = read_url(url, None, source, context)?;
    load_video_bytes(&bytes, context)
}

fn load_video_bytes(bytes: &[u8], context: Option<&CpuContext>) -> Result<RawVideo> {
    let temp = materialize(bytes, "video")?;
    let (width, height, fps) = probe_video_with_fps(&temp.path, context)?;
    let frames = decode_frames(&temp.path, width, height, None, context)?;
    if frames.is_empty() {
        return Err(Error::invalid("video decoder produced no frames"));
    }
    let frames = frames
        .into_iter()
        .map(|pixels| rgb_frame(width, height, pixels))
        .collect::<Result<Vec<_>>>()?;
    Ok(RawVideo { fps, frames })
}

fn probe_video_with_fps(path: &Path, context: Option<&CpuContext>) -> Result<(u32, u32, f64)> {
    let geometry = probe(path, context)?;
    let mut command = Command::new("ffprobe");
    command.args([
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=avg_frame_rate",
        "-of",
        "json",
        &path.to_string_lossy(),
    ]);
    let output = run_bounded(
        &mut command,
        SUBPROCESS_STREAM_BYTES,
        SUBPROCESS_STREAM_BYTES,
        Duration::from_secs(PROBE_TIMEOUT_SECONDS),
        context,
    )?;
    if !output.status.success() {
        return Err(Error::invalid(format!(
            "media probe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    let value: serde_json::Value = serde_json::from_slice(&output.stdout)
        .map_err(|error| Error::invalid(format!("media probe JSON: {error}")))?;
    let rate = value
        .get("streams")
        .and_then(serde_json::Value::as_array)
        .and_then(|streams| streams.first())
        .and_then(|stream| stream.get("avg_frame_rate"))
        .and_then(serde_json::Value::as_str)
        .unwrap_or("30/1");
    let fps = parse_rate(rate)?;
    check_image_dimensions(geometry.width, geometry.height)?;
    let _ = DECODE_TIMEOUT_SECONDS;
    let _ = RGB_CHANNELS;
    Ok((geometry.width, geometry.height, fps))
}

fn rgb_frame(width: u32, height: u32, pixels: Vec<u8>) -> Result<RgbImage> {
    let raw = rgb_image(width, height, pixels)?;
    Ok(RgbImage {
        height: raw.height,
        width: raw.width,
        pixels: raw.pixels,
    })
}

pub(super) fn parse_rate(rate: &str) -> Result<f64> {
    let (num, den) = rate.split_once('/').unwrap_or((rate, "1"));
    let num: f64 = num
        .parse()
        .map_err(|_| Error::invalid("media frame rate"))?;
    let den: f64 = den
        .parse()
        .map_err(|_| Error::invalid("media frame rate"))?;
    if !num.is_finite() || !den.is_finite() || num <= 0.0 || den <= 0.0 {
        return Err(Error::invalid("media frame rate must be positive"));
    }
    let fps = num / den;
    if !fps.is_finite() || fps <= 0.0 {
        return Err(Error::invalid(
            "media frame rate is outside the supported range",
        ));
    }
    Ok(fps)
}
