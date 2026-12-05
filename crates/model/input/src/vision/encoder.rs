//! Gemma4 / `EmbeddingGemma` 2 image preprocessing: aspect-ratio-preserving bicubic resize,
//! `[-1, 1]` rescaling, and `(ph, pw, patch_size, patch_size, 3)` patchification.
use fast_image_resize::images::Image;
use fast_image_resize::{FilterType, PixelType, ResizeAlg, ResizeOptions, Resizer};
use infer_core::{Error, Result};
use infer_ir::PleVision;

/// RGB channels per pixel.
const RGB_CHANNELS: usize = 3;
/// Reciprocal byte scale mapping `[0, 255]` to `[0.0, 1.0]`.
const INV_U8_MAX: f32 = 1.0 / 255.0;
/// Center offset for `2 * (x - 0.5)` normalization into `[-1, 1]`.
const UNIT_MIDPOINT: f32 = 0.5;
/// Scale factor mapping `[-0.5, 0.5]` to `[-1, 1]`.
const RANGE_SCALE: f32 = 2.0;

/// Compute the largest `(target_height, target_width)` preserving aspect ratio such that both
/// dimensions are divisible by `pooling_kernel_size * patch_size` and total patches do not exceed
/// `max_patches`.
///
/// # Errors
/// Rejects zero image dimensions or configurations where resized dimensions collapse to zero.
pub fn encoder_target_size(
    height: usize,
    width: usize,
    vision: &PleVision,
) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error::invalid("image dimensions must be positive"));
    }
    let patch = vision.patch_size;
    let pool = vision.pooling_kernel_size;
    let max_patches = vision
        .max_soft_tokens
        .checked_mul(pool.saturating_mul(pool))
        .ok_or_else(|| Error::invalid("vision max_patches overflow"))?;
    let side_mult = patch
        .checked_mul(pool)
        .ok_or_else(|| Error::invalid("vision side multiple overflow"))?;
    #[expect(
        clippy::cast_precision_loss,
        reason = "Image dimensions fit cleanly in f64 precision for aspect-ratio scaling"
    )]
    let (h_f, w_f, target_px, side_mult_f) = (
        height as f64,
        width as f64,
        (max_patches * patch * patch) as f64,
        side_mult as f64,
    );
    let factor = (target_px / (h_f * w_f)).sqrt();
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "Floored non-negative target dimensions fit in usize"
    )]
    let (mut target_h, mut target_w) = (
        ((factor * h_f / side_mult_f).floor() as usize) * side_mult,
        ((factor * w_f / side_mult_f).floor() as usize) * side_mult,
    );
    if target_h == 0 && target_w == 0 {
        return Err(Error::invalid("image collapses to zero resized patches"));
    }
    let max_side = vision.max_soft_tokens.saturating_mul(side_mult);
    if target_h == 0 {
        target_h = side_mult;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Floored non-negative aspect ratio fits in usize"
        )]
        let scaled_w = ((w_f / h_f).floor() as usize).saturating_mul(side_mult);
        target_w = scaled_w.clamp(side_mult, max_side);
    } else if target_w == 0 {
        target_w = side_mult;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "Floored non-negative aspect ratio fits in usize"
        )]
        let scaled_h = ((h_f / w_f).floor() as usize).saturating_mul(side_mult);
        target_h = scaled_h.clamp(side_mult, max_side);
    }
    if (target_h / patch) * (target_w / patch) > max_patches {
        return Err(Error::invalid("resized image exceeds vision patch budget"));
    }
    Ok((target_h, target_w))
}

/// Resize an RGB8 image with bicubic filtering, rescale to `[-1, 1]`, and pack into
/// `(patch_height, patch_width, patch_size, patch_size, 3)` row-major patch vectors.
///
/// Returns `(patches_f32, patch_height, patch_width)`.
///
/// # Errors
/// Rejects malformed RGB buffers or failed resizing.
pub fn prepare_encoder_image(
    rgb: &[u8],
    width: usize,
    height: usize,
    vision: &PleVision,
) -> Result<(Vec<f32>, usize, usize)> {
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(RGB_CHANNELS))
        .ok_or_else(|| Error::invalid("RGB image buffer extent overflow"))?;
    if rgb.len() != expected {
        return Err(Error::invalid(
            "RGB buffer length disagrees with dimensions",
        ));
    }
    let (target_h, target_w) = encoder_target_size(height, width, vision)?;
    let resized = resize_bicubic_rgb(rgb, (width, height), (target_w, target_h))?;
    let patch = vision.patch_size;
    let ph = target_h / patch;
    let pw = target_w / patch;
    let patch_elems = patch * patch * RGB_CHANNELS;
    let mut patches = Vec::with_capacity(ph * pw * patch_elems);
    for py in 0..ph {
        for px in 0..pw {
            for dy in 0..patch {
                let row_base = ((py * patch + dy) * target_w + px * patch) * RGB_CHANNELS;
                for dx in 0..patch {
                    let off = row_base + dx * RGB_CHANNELS;
                    for c in 0..RGB_CHANNELS {
                        let unit = f32::from(resized[off + c]) * INV_U8_MAX;
                        patches.push(RANGE_SCALE * (unit - UNIT_MIDPOINT));
                    }
                }
            }
        }
    }
    Ok((patches, ph, pw))
}

fn resize_bicubic_rgb(
    rgb: &[u8],
    (src_w, src_h): (usize, usize),
    (dst_w, dst_h): (usize, usize),
) -> Result<Vec<u8>> {
    if src_w == dst_w && src_h == dst_h {
        return Ok(rgb.to_vec());
    }
    let to_u32 = |v: usize| u32::try_from(v).map_err(|_| Error::invalid("image dimension > u32"));
    let src = Image::from_vec_u8(
        to_u32(src_w)?,
        to_u32(src_h)?,
        rgb.to_vec(),
        PixelType::U8x3,
    )
    .map_err(|e| Error::invalid(format!("invalid source RGB image: {e}")))?;
    let mut dst = Image::new(to_u32(dst_w)?, to_u32(dst_h)?, PixelType::U8x3);
    let mut resizer = Resizer::new();
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::CatmullRom));
    resizer
        .resize(&src, &mut dst, Some(&options))
        .map_err(|e| Error::invalid(format!("image resize failed: {e}")))?;
    Ok(dst.into_vec())
}
