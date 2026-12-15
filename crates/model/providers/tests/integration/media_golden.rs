use infer_core::{Error, Result};
use infer_model_input::{ImageProcessor, RawVideo, RgbImage, VideoProcessor};
use infer_models::SafetensorsFile;
use std::env::var;
use std::fs::read;
use std::path::Path;

const RGB_CHANNELS: usize = 3;

/// The image pipeline must reproduce the reference processor's pixels.
///
/// Skipped unless both the package and the image golden are provided.
#[test]
fn image_preprocessing_matches_the_reference_processor() -> Result<()> {
    // RGB8 resize must match; only final F32 normalization rounding may differ.
    const RESAMPLE_TOLERANCE: f32 = 1e-6;
    let (Ok(package), Ok(golden)) = (
        var("INFER_VISION_PACKAGE"),
        var("INFER_VISION_IMAGE_GOLDEN"),
    ) else {
        return Ok(());
    };
    let processor = ImageProcessor::from_json(
        &read(Path::new(&package).join("preprocessor_config.json"))
            .map_err(|error| Error::invalid(error.to_string()))?,
    )?;
    let mut file = SafetensorsFile::open(&golden)?;
    let expected = file.read_f32("pixel_values", 1 << 30)?;
    let grid = file.read_bytes("image_grid_thw", 1 << 20)?;
    let dimensions = file.read_bytes("image", 1 << 20)?;
    let pixels = file.read_bytes("image_pixels", 1 << 30)?;
    let grid: Vec<i64> = grid
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();
    let dimensions: Vec<i64> = dimensions
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();
    let image = RgbImage {
        height: usize::try_from(dimensions[0]).map_err(|_| Error::invalid("golden height"))?,
        width: usize::try_from(dimensions[1]).map_err(|_| Error::invalid("golden width"))?,
        pixels,
    };
    let processed = processor.preprocess(&image)?;
    let expected_grid = (
        usize::try_from(grid[0]).map_err(|_| Error::invalid("golden grid"))?,
        usize::try_from(grid[1]).map_err(|_| Error::invalid("golden grid"))?,
        usize::try_from(grid[2]).map_err(|_| Error::invalid("golden grid"))?,
    );
    assert_eq!(processed.grid, expected_grid);
    assert_eq!(processed.pixels.len(), expected.data.len());
    let mut max_abs = 0f32;
    let mut differing = 0usize;
    for (value, gold) in processed.pixels.iter().zip(expected.data.iter()) {
        let difference = (value - gold).abs();
        if difference > 1e-6 {
            differing += 1;
        }
        max_abs = max_abs.max(difference);
    }
    assert!(
        max_abs <= RESAMPLE_TOLERANCE,
        "preprocessing deviates by {max_abs} across {differing} values"
    );
    Ok(())
}

/// The video pipeline must reproduce the reference processor's pixels and grid.
///
/// Skipped unless both the package and the video golden are provided.
#[test]
fn video_preprocessing_matches_the_reference_processor() -> Result<()> {
    const TOLERANCE: f32 = 1e-6;
    let (Ok(package), Ok(golden)) = (
        var("INFER_VISION_PACKAGE"),
        var("INFER_VISION_VIDEO_GOLDEN"),
    ) else {
        return Ok(());
    };
    let config = read(Path::new(&package).join("video_preprocessor_config.json"))
        .map_err(|error| Error::invalid(error.to_string()))?;
    let processor = VideoProcessor::from_json(&config)?;
    let mut file = SafetensorsFile::open(&golden)?;
    let expected = file.read_f32("pixel_values", 1 << 30)?;
    let grid = file.read_bytes("grid_thw", 1 << 20)?;
    let shape = file.read_bytes("shape", 1 << 20)?;
    let fps = file.read_f32("fps", 1 << 20)?;
    let pixels = file.read_bytes("frames", 1 << 30)?;
    let values = |bytes: &[u8]| -> Vec<i64> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| i64::from_le_bytes(*chunk))
            .collect()
    };
    let shape = values(&shape);
    let grid = values(&grid);
    let (frames, height, width) = (
        usize::try_from(shape[0]).map_err(|_| Error::invalid("golden frame count"))?,
        usize::try_from(shape[1]).map_err(|_| Error::invalid("golden height"))?,
        usize::try_from(shape[2]).map_err(|_| Error::invalid("golden width"))?,
    );
    let stride = height
        .checked_mul(width)
        .and_then(|value| value.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| Error::invalid("golden frame shape"))?;
    let frames = (0..frames)
        .map(|index| RgbImage {
            height,
            width,
            pixels: pixels[index * stride..(index + 1) * stride].to_vec(),
        })
        .collect();
    let video = RawVideo {
        fps: f64::from(fps.data[0]),
        frames,
    };
    let processed = processor.preprocess(&video)?;
    assert_eq!(
        processed.image.grid,
        (
            usize::try_from(grid[0]).map_err(|_| Error::invalid("golden grid"))?,
            usize::try_from(grid[1]).map_err(|_| Error::invalid("golden grid"))?,
            usize::try_from(grid[2]).map_err(|_| Error::invalid("golden grid"))?,
        )
    );
    assert_eq!(processed.image.pixels.len(), expected.data.len());
    let mut max_abs = 0f32;
    for (value, gold) in processed.image.pixels.iter().zip(expected.data.iter()) {
        max_abs = max_abs.max((value - gold).abs());
    }
    assert!(
        max_abs <= TOLERANCE,
        "video preprocessing deviates by {max_abs}"
    );
    Ok(())
}
