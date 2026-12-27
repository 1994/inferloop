mod helpers;
mod options;
mod source;

use super::{
    MediaIngest, MediaRequest, ResolvedMedia, SourcePolicy, TempPath, read_url, run_bounded,
    source_digest,
};
use crate::cpu::{CpuConfig, CpuPool, cancelled_context};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use helpers::{image_digest, load_image, load_image_with, load_video_with, parse_rate};
use infer_ir::{EncodedImageInfo, ImageEncoding, ImageTransform, MediaPixels, Modality};
use infer_model_input::{ImageProcessor, VideoProcessor};
use infer_spi::media::MediaLimits;
use std::assert_matches;
use std::env::{temp_dir, var};
use std::fs::{read, remove_file, write};
use std::io::{self, Cursor, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::id;
use std::slice::from_ref;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::task::JoinHandle;

const ONE_PIXEL_PNG: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";

struct TestImageCapability(bool);
impl infer_spi::ImagePreprocessing for TestImageCapability {
    fn supports(&self, _: &ImageTransform) -> bool {
        self.0
    }
}

struct TestJpegCapability(Arc<AtomicUsize>);
impl infer_spi::ImagePreprocessing for TestJpegCapability {
    fn supports(&self, _: &ImageTransform) -> bool {
        true
    }
    fn inspect_encoded(&self, bytes: &[u8]) -> infer_core::Result<Option<EncodedImageInfo>> {
        self.0.fetch_add(1, Ordering::Relaxed);
        if bytes.starts_with(&[0xff, 0xd8]) {
            EncodedImageInfo::new([64, 96], ImageEncoding::Jpeg, "test-jpeg".into()).map(Some)
        } else {
            Ok(None)
        }
    }
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn image_decoder_auto_retains_supported_jpeg_and_cpu_override_decodes_it() {
    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 4096).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let inspections = Arc::new(AtomicUsize::new(0));
    let capability = Arc::new(TestJpegCapability(Arc::clone(&inspections)));
    let automatic = MediaIngest::new(multimodal.clone(), MediaLimits::default())
        .with_image_preprocessing(capability.clone());
    let cpu = MediaIngest::new(multimodal, MediaLimits::default())
        .with_image_preprocessing(capability)
        .with_image_decoder(super::ImageDecoder::Cpu);
    let fixture = encoded(noisy_image(96, 64), image::ImageFormat::Jpeg);
    let request = MediaRequest {
        modality: Modality::Image,
        url: format!("data:image/jpeg;base64,{}", STANDARD.encode(fixture)),
    };
    let png = MediaRequest {
        modality: Modality::Image,
        url: format!(
            "data:image/png;base64,{}",
            STANDARD.encode(encoded(noisy_image(96, 64), image::ImageFormat::Png))
        ),
    };
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let (automatic, cpu, automatic_png, cpu_png) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|image_pad|><|vision_end|>describe";
            let automatic_jpeg = automatic.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            let cpu_jpeg = cpu.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            let automatic_png = automatic.prepare_resolved(
                &assets,
                prompt,
                from_ref(&png),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            let cpu_png = cpu.prepare_resolved(
                &assets,
                prompt,
                from_ref(&png),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            Ok((automatic_jpeg, cpu_jpeg, automatic_png, cpu_png))
        })
        .await
        .unwrap();
    assert_eq!(inspections.load(Ordering::Relaxed), 2);
    assert_eq!(automatic.0, cpu.0);
    assert_ne!(automatic.1[0].content_digest, cpu.1[0].content_digest);
    let device = automatic.1[0].item.as_ref().unwrap();
    let cpu = cpu.1[0].item.as_ref().unwrap();
    assert_eq!(device.grid, cpu.grid);
    assert_eq!(device.span, cpu.span);
    assert_matches!(&device.pixels, MediaPixels::EncodedImage(_));
    assert_matches!(&cpu.pixels, MediaPixels::Image(_));
    assert_eq!(automatic_png.0, cpu_png.0);
    assert_eq!(
        automatic_png.1[0].content_digest,
        cpu_png.1[0].content_digest
    );
    assert_matches!(
        &automatic_png.1[0].item.as_ref().unwrap().pixels,
        MediaPixels::Image(_)
    );
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn image_preparation_follows_backend_capability() {
    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 4096).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let gpu = MediaIngest::new(multimodal.clone(), MediaLimits::default())
        .with_image_preprocessing(Arc::new(TestImageCapability(true)));
    let host = MediaIngest::new(multimodal, MediaLimits::default())
        .with_image_preprocessing(Arc::new(TestImageCapability(false)));
    let request = MediaRequest {
        modality: Modality::Image,
        url: format!("data:image/png;base64,{ONE_PIXEL_PNG}"),
    };
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let (gpu, host) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|image_pad|><|vision_end|>describe";
            let gpu = gpu.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            let host = host.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            Ok((gpu, host))
        })
        .await
        .unwrap();
    assert_eq!(gpu.0, host.0);
    assert_eq!(gpu.1[0].content_digest, host.1[0].content_digest);
    let device_item = gpu.1[0].item.as_ref().unwrap();
    let host_item = host.1[0].item.as_ref().unwrap();
    assert_eq!(device_item.grid, host_item.grid);
    assert_eq!(device_item.span, host_item.span);
    assert_matches!(&device_item.pixels, MediaPixels::Image(_));
    assert_matches!(&host_item.pixels, MediaPixels::Patches(_));
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn default_image_limit_accepts_multiple_images_in_one_prompt() {
    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 8192).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let service = MediaIngest::new(multimodal, MediaLimits::default())
        .with_image_preprocessing(Arc::new(TestImageCapability(true)));
    let requests = (0..3)
        .map(|_| MediaRequest {
            modality: Modality::Image,
            url: format!("data:image/png;base64,{ONE_PIXEL_PNG}"),
        })
        .collect::<Vec<_>>();
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let (tokens, inputs) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|image_pad|><|vision_end|>".repeat(requests.len());
            service.prepare_resolved(
                &assets,
                &prompt,
                &requests,
                (0..3).map(|_| ResolvedMedia::Image(None)).collect(),
                None,
                context,
            )
        })
        .await
        .unwrap();
    assert_eq!(inputs.len(), 3);
    for input in inputs {
        let item = input.item.unwrap();
        assert!(item.span.start < item.span.end && item.span.end <= tokens.len());
        assert_matches!(item.pixels, MediaPixels::Image(_));
    }
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn image_options_match_between_deferred_and_host_processing() {
    use super::ImageProcessingOptions;

    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 8192).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let global = ImageProcessingOptions::parse(r#"{"min_pixels":1024,"max_pixels":1024}"#).unwrap();
    let gpu = MediaIngest::new(multimodal.clone(), MediaLimits::default())
        .with_image_options(global.clone())
        .with_image_preprocessing(Arc::new(TestImageCapability(true)));
    let host = MediaIngest::new(multimodal, MediaLimits::default())
        .with_image_options(global)
        .with_image_preprocessing(Arc::new(TestImageCapability(false)));
    let png = encoded(
        image::RgbImage::from_pixel(96, 64, image::Rgb([7, 91, 231])),
        image::ImageFormat::Png,
    );
    let request = MediaRequest {
        modality: Modality::Image,
        url: format!("data:image/png;base64,{}", STANDARD.encode(png)),
    };
    let options =
        ImageProcessingOptions::parse(r#"{"images_kwargs":{"do_resize":false}}"#).unwrap();
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let (gpu, host, resized) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|image_pad|><|vision_end|>describe";
            let gpu_result = gpu.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                Some(&options),
                context,
            )?;
            let host_result = host.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                Some(&options),
                context,
            )?;
            let resized = gpu.prepare_resolved(
                &assets,
                prompt,
                from_ref(&request),
                vec![ResolvedMedia::Image(None)],
                None,
                context,
            )?;
            Ok((gpu_result, host_result, resized))
        })
        .await
        .unwrap();
    assert_eq!(gpu.0, host.0);
    assert_eq!(gpu.1[0].content_digest, host.1[0].content_digest);
    assert_ne!(gpu.1[0].content_digest, resized.1[0].content_digest);
    let device = gpu.1[0].item.as_ref().unwrap();
    let cpu = host.1[0].item.as_ref().unwrap();
    assert_eq!(device.grid, (1, 4, 6));
    assert_eq!(device.grid, cpu.grid);
    assert_eq!(device.span, cpu.span);
    assert_ne!(device.grid, resized.1[0].item.as_ref().unwrap().grid);
    assert_matches!(&device.pixels, MediaPixels::Image(_));
    assert_matches!(&cpu.pixels, MediaPixels::Patches(_));
}

fn noisy_image(width: u32, height: u32) -> image::RgbImage {
    let mut image = image::RgbImage::new(width, height);
    let mut state = 0x1234_5678_u32;
    for pixel in image.pixels_mut() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *pixel = image::Rgb([
            u8::try_from(state & 0xff).expect("byte"),
            u8::try_from((state >> 8) & 0xff).expect("byte"),
            u8::try_from((state >> 16) & 0xff).expect("byte"),
        ]);
    }
    image
}

fn encoded(image: image::RgbImage, format: image::ImageFormat) -> Vec<u8> {
    let mut output = Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(image)
        .write_to(&mut output, format)
        .expect("encode fixture");
    output.into_inner()
}

fn identity_processor() -> ImageProcessor {
    ImageProcessor {
        patch_size: 16,
        temporal_patch_size: 2,
        merge_size: 2,
        min_pixels: 256,
        max_pixels: 65_536,
        mean: [0.5; 3],
        std: [0.5; 3],
        rescale: 1.0 / 255.0,
    }
}

async fn video_fixture_server(encoded: Vec<u8>) -> (SocketAddr, JoinHandle<io::Result<()>>) {
    use axum::{Router, routing::get};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/clip",
        get(move || {
            let encoded = encoded.clone();
            async move { encoded }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await });
    (address, server)
}

#[test]
fn image_identity_tracks_source_and_every_processor_parameter() {
    let source = source_digest(b"abc", None).expect("source identity");
    assert_eq!(
        source.0,
        [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ]
    );
    let processor = identity_processor();
    let identity = image_digest(source, &processor).expect("image identity");
    assert_eq!(identity, image_digest(source, &processor).unwrap());
    let other = source_digest(b"abd", None).unwrap();
    assert_ne!(identity, image_digest(other, &processor).unwrap());
    let mut variants = Vec::new();
    for axis in 0..5 {
        let mut changed = processor.clone();
        match axis {
            0 => changed.patch_size += 1,
            1 => changed.temporal_patch_size += 1,
            2 => changed.merge_size += 1,
            3 => changed.min_pixels += 1,
            _ => changed.max_pixels += 1,
        }
        variants.push(changed);
    }
    for channel in 0..3 {
        let mut mean = processor.clone();
        mean.mean[channel] += 0.25;
        variants.push(mean);
        let mut std = processor.clone();
        std.std[channel] += 0.25;
        variants.push(std);
    }
    let mut scale = processor;
    scale.rescale *= 2.0;
    variants.push(scale);
    for changed in variants {
        assert_ne!(identity, image_digest(source, &changed).unwrap());
    }
    assert!(source_digest(b"", Some(&cancelled_context())).is_err());
}

#[test]
fn image_source_identity_follows_content_not_the_url() {
    let bytes = STANDARD.decode(ONE_PIXEL_PNG).expect("fixture");
    let uri = format!("data:image/png;base64,{}", STANDARD.encode(&bytes));
    let path = temp_dir().join(format!(
        "inferloop-image-identity-{}-{}.png",
        id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let (temp, mut file) = TempPath::create_at(path).expect("fixture file");
    file.write_all(&bytes).unwrap();
    drop(file);
    let (inline, inline_source) = load_image_with(&uri, SourcePolicy::Public, None).unwrap();
    let (file, file_source) = load_image_with(
        temp.path.to_str().unwrap(),
        SourcePolicy::TrustedLocal,
        None,
    )
    .unwrap();
    assert_eq!(inline, file);
    assert_eq!(inline_source.0, file_source.0);
    let mut trailing = bytes;
    trailing.push(0);
    let alternative = format!("data:image/png;base64,{}", STANDARD.encode(trailing));
    let (same_pixels, other_source) =
        load_image_with(&alternative, SourcePolicy::Public, None).unwrap();
    assert_eq!(inline, same_pixels);
    assert_ne!(inline_source.0, other_source.0);
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn prepared_images_preserve_order_and_source_identity() {
    use axum::{Router, routing::get};
    use tokio::net::TcpListener;

    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 4096).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let processor = multimodal.images.clone();
    let service = MediaIngest::new(multimodal, MediaLimits::default());
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let image = STANDARD.decode(ONE_PIXEL_PNG).unwrap();
    let mut second = image.clone();
    second.push(0);
    let requests = [image, second.clone()]
        .into_iter()
        .map(|bytes| MediaRequest {
            modality: Modality::Image,
            url: format!("data:image/png;base64,{}", STANDARD.encode(bytes)),
        })
        .collect::<Vec<_>>();
    let expected = requests
        .iter()
        .map(|request| {
            let bytes = STANDARD
                .decode(request.url.split_once(',').unwrap().1)
                .unwrap();
            image_digest(source_digest(&bytes, None).unwrap(), &processor).unwrap()
        })
        .collect::<Vec<_>>();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/image",
        get(move || {
            let bytes = second.clone();
            async move { bytes }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await });
    let mut remote_requests = requests.clone();
    remote_requests[1].url = format!("http://{address}/image");
    let (remote_requests, downloads) = service.resolve(remote_requests, &pool).await.unwrap();
    let (tokens, media, direct, direct_media) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|image_pad|><|vision_end|><|vision_start|><|image_pad|><|vision_end|>describe";
            let (direct, direct_media) = service.prepare(&assets, prompt, &requests, context)?;
            let (tokens, media) = service.prepare_resolved(
                &assets,
                prompt,
                &remote_requests,
                downloads,
                None,
                context,
            )?;
            Ok((tokens, media, direct, direct_media))
        })
        .await
        .unwrap();
    server.abort();
    assert_eq!(tokens, direct.tokens);
    for (resolved, original) in media.iter().zip(&direct_media) {
        assert_eq!(resolved.content_digest, original.content_digest);
        assert_eq!(
            resolved.item.as_ref().unwrap().pixels,
            original.item.as_ref().unwrap().pixels
        );
    }
    assert_eq!(media.len(), 2);
    assert_eq!(media[0].content_digest, expected[0]);
    assert_eq!(media[1].content_digest, expected[1]);
    assert_ne!(media[0].content_digest, media[1].content_digest);
    assert_eq!(direct.images[0].pixels, direct.images[1].pixels);
    assert_eq!(
        media[0].item.as_ref().unwrap().pixels,
        media[1].item.as_ref().unwrap().pixels
    );
}

#[tokio::test]
#[ignore = "vision-package: requires a real Qwen3-VL package in INFER_VISION_PACKAGE"]
async fn prepared_video_groups_match_the_complete_clip() {
    use std::process::Command;
    use std::time::Duration;

    let (clip, file) = TempPath::create("video-prompt", "mkv").unwrap();
    drop(file);
    let mut encode = Command::new("ffmpeg");
    encode.args([
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=red:s=320x240:r=1:d=2",
        "-frames:v",
        "2",
        "-c:v",
        "ffv1",
        &clip.path.to_string_lossy(),
    ]);
    let output = run_bounded(&mut encode, 1 << 20, 1 << 20, Duration::from_secs(10), None)
        .expect("ffmpeg encode");
    assert!(output.status.success(), "{:?}", output.stderr);
    let request = MediaRequest {
        modality: Modality::Video,
        url: format!(
            "data:video/x-matroska;base64,{}",
            STANDARD.encode(read(&clip.path).unwrap())
        ),
    };
    let package = PathBuf::from(var("INFER_VISION_PACKAGE").unwrap());
    let assets = infer_model_providers::open_text_assets(&package, 4096).unwrap();
    let multimodal = infer_model_providers::open_multimodal_assets(&package)
        .unwrap()
        .unwrap();
    let service = MediaIngest::new(multimodal, MediaLimits::default());
    let pool = CpuPool::new(CpuConfig {
        workers: 2,
        max_jobs: 4,
        ..CpuConfig::default()
    })
    .unwrap();
    let (requests, groups) = service.resolve(vec![request.clone()], &pool).await.unwrap();
    let (tokens, media, direct, direct_media) = pool
        .run(0, move |context| {
            let prompt = "<|vision_start|><|video_pad|><|vision_end|>describe";
            let (direct, direct_media) = service.prepare(&assets, prompt, &[request], context)?;
            let (tokens, media) =
                service.prepare_resolved(&assets, prompt, &requests, groups, None, context)?;
            Ok((tokens, media, direct, direct_media))
        })
        .await
        .unwrap();
    assert_eq!(tokens, direct.tokens);
    assert_eq!(media.len(), direct_media.len());
    for (actual, expected) in media.iter().zip(&direct_media) {
        assert_eq!(actual.content_digest, expected.content_digest);
        assert_eq!(
            actual.item.as_ref().unwrap().pixels,
            expected.item.as_ref().unwrap().pixels
        );
    }
}

#[test]
fn data_uri_png_is_decoded_into_rgb8() {
    let image = load_image(&format!("data:image/png;base64,{ONE_PIXEL_PNG}")).expect("tiny PNG");
    assert_eq!((image.width, image.height), (1, 1));
    assert_eq!(image.pixels.len(), 3);
}

#[tokio::test]
async fn synchronous_media_api_can_use_the_shared_http_client() {
    use axum::{Router, routing::get};
    use tokio::net::TcpListener;

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let bytes = STANDARD.decode(ONE_PIXEL_PNG).unwrap();
    let app = Router::new().route(
        "/image",
        get(move || {
            let bytes = bytes.clone();
            async move { bytes }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await });
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 2,
        ..CpuConfig::default()
    })
    .unwrap();
    let image = pool
        .run(0, move |context| {
            load_image_with(
                &format!("http://{address}/image"),
                SourcePolicy::Public,
                Some(context),
            )
            .map(|(image, _)| image)
        })
        .await
        .unwrap();
    assert_eq!((image.width, image.height), (1, 1));
    server.abort();
}

#[test]
fn native_png_conversion_preserves_rgb_values_for_color_and_grayscale_inputs() {
    use image::{DynamicImage, GrayImage, RgbImage, RgbaImage};

    let cases = [
        (
            DynamicImage::ImageRgb8(RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap()),
            vec![1, 2, 3, 4, 5, 6],
        ),
        (
            DynamicImage::ImageRgba8(
                RgbaImage::from_raw(2, 1, vec![7, 8, 9, 0, 10, 11, 12, 255]).unwrap(),
            ),
            vec![7, 8, 9, 10, 11, 12],
        ),
        (
            DynamicImage::ImageLuma8(GrayImage::from_raw(2, 1, vec![13, 14]).unwrap()),
            vec![13, 13, 13, 14, 14, 14],
        ),
    ];
    for (image, expected) in cases {
        let mut encoded = Cursor::new(Vec::new());
        image
            .write_to(&mut encoded, image::ImageFormat::Png)
            .unwrap();
        let uri = format!(
            "data:image/png;base64,{}",
            STANDARD.encode(encoded.into_inner())
        );
        let decoded = load_image(&uri).expect("native PNG");
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.pixels, expected);
    }
}

#[test]
fn valid_inline_image_may_exceed_the_short_url_limit() {
    let png = encoded(noisy_image(128, 128), image::ImageFormat::Png);
    assert!(png.len() > 8192, "fixture must exceed the URL limit");
    let uri = format!("data:image/png;base64,{}", STANDARD.encode(&png));
    assert!(uri.len() > 8192);
    let image = load_image(&uri).expect("large inline PNG");
    assert_eq!((image.width, image.height), (128, 128));
}

#[test]
fn inline_image_can_exceed_the_former_encoded_byte_limit() {
    let mut bytes = STANDARD.decode(ONE_PIXEL_PNG).expect("fixture");
    bytes.resize(24 * 1024 * 1024 + 1, 0);
    let uri = format!("data:image/png;base64,{}", STANDARD.encode(bytes));
    let image = load_image(&uri).expect("valid image over former byte cap");
    assert_eq!((image.width, image.height), (1, 1));
}

#[test]
fn decoded_image_can_exceed_the_former_dimensions_and_allocation_limits() {
    let (width, height) = (8193, 2732);
    let bytes = encoded(image::RgbImage::new(width, height), image::ImageFormat::Png);
    let uri = format!("data:image/png;base64,{}", STANDARD.encode(bytes));
    let image = load_image(&uri).expect("valid large image");
    assert_eq!(
        (image.width, image.height),
        (width as usize, height as usize)
    );
    assert_eq!(image.pixels.len(), width as usize * height as usize * 3);
    assert_eq!(&image.pixels[..3], &[0, 0, 0]);
    assert_eq!(&image.pixels[image.pixels.len() - 3..], &[0, 0, 0]);
}

#[test]
fn common_native_image_codecs_decode_without_external_tools() {
    for format in [image::ImageFormat::Jpeg, image::ImageFormat::WebP] {
        let bytes = encoded(noisy_image(64, 48), format);
        let mime = match format {
            image::ImageFormat::Jpeg => "jpeg",
            image::ImageFormat::WebP => "webp",
            _ => unreachable!(),
        };
        let uri = format!("data:image/{mime};base64,{}", STANDARD.encode(bytes));
        let image = load_image(&uri).expect("native codec");
        assert_eq!((image.width, image.height), (64, 48));
    }
}

#[test]
fn malformed_image_is_rejected() {
    let mut png = STANDARD.decode(ONE_PIXEL_PNG).expect("fixture");
    png[16..20].copy_from_slice(&100_u32.to_be_bytes());
    png[20..24].copy_from_slice(&100_u32.to_be_bytes());
    let crc = crc32fast::hash(&png[12..29]);
    png[29..33].copy_from_slice(&crc.to_be_bytes());
    let uri = format!("data:image/png;base64,{}", STANDARD.encode(png));
    assert!(load_image(&uri).is_err());
}

#[test]
fn malformed_data_uris_and_bounded_video_inputs_are_rejected() {
    assert!(load_image("data:image/png;base64,!!!").is_err());
    let encoded_over_limit = format!("data:image/png;base64,{}", "A".repeat(5000));
    assert!(read_url(&encoded_over_limit, Some(1), SourcePolicy::Public, None).is_err());
    assert!(load_image("ftp://example.invalid/a.png").is_err());
}

#[test]
fn public_source_policy_rejects_server_local_paths() {
    for url in ["file:///etc/passwd", "/etc/passwd"] {
        let error = read_url(url, Some(1024), SourcePolicy::Public, None).expect_err("local path");
        assert_eq!(error.code, infer_core::ErrorCode::Unsupported);
    }
    assert!(
        read_url(
            "data:image/png;base64,AAAA",
            Some(1024),
            SourcePolicy::Public,
            None
        )
        .is_ok()
    );
}

#[test]
fn source_fps_is_preserved_not_clamped() {
    assert!((parse_rate("1/2").expect("half fps") - 0.5).abs() < f64::EPSILON);
    assert!((parse_rate("30000/1001").expect("ntsc") - 29.970_029_970_03).abs() < 1e-9);
    assert!(parse_rate("0/1").is_err());
    assert!(parse_rate("1/0").is_err());
}

#[test]
fn limits_are_per_modality_and_zero_disallows_a_modality() {
    let limits = MediaLimits::default();
    assert!(limits.vision() && limits.allows(&Modality::Audio));
    assert!(limits.check(&Modality::Image, 1).is_ok());
    assert!(limits.check(&Modality::Image, 64).is_ok());
    assert!(limits.check(&Modality::Video, 2).is_err());
    let configured = MediaLimits {
        images: 2,
        ..limits
    };
    assert!(configured.check(&Modality::Image, 3).is_err());
    let images_only = MediaLimits {
        videos: 0,
        audios: 0,
        ..limits
    };
    assert!(images_only.vision());
    assert!(!images_only.allows(&Modality::Video) && !images_only.allows(&Modality::Audio));
    let text_only = MediaLimits::NONE;
    assert!(!text_only.vision() && !text_only.allows(&Modality::Audio));
    assert!(text_only.check(&Modality::Image, 1).is_err());
}

#[cfg(unix)]
#[test]
fn stuck_subprocess_is_killed_reaped_and_bounded() {
    use std::process::Command;
    use std::time::{Duration, Instant};
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "sleep 30"]);
    let started = Instant::now();
    let error = run_bounded(&mut command, 1024, 1024, Duration::from_millis(100), None)
        .expect_err("stuck subprocess");
    assert_eq!(error.code, infer_core::ErrorCode::Backend);
    assert!(started.elapsed() < Duration::from_secs(2));
}

#[cfg(unix)]
#[test]
fn failing_subprocess_drains_stderr_and_reaps() {
    use std::process::Command;
    use std::time::Duration;
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "echo boom >&2; exit 7"]);
    let output = run_bounded(&mut command, 1024, 1024, Duration::from_secs(2), None)
        .expect("failing subprocess ran");
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("boom"));
}

#[cfg(unix)]
#[test]
fn subprocess_stdout_cap_is_enforced() {
    use std::process::Command;
    use std::time::Duration;
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "yes x | head -c 4096"]);
    let error = run_bounded(&mut command, 16, 1024, Duration::from_secs(2), None)
        .expect_err("capped output");
    assert_eq!(error.code, infer_core::ErrorCode::Capacity);
}

#[test]
fn temp_path_is_exclusive_and_removed_on_drop() {
    let path = temp_dir().join(format!(
        "inferloop-test-{}-{}.tmp",
        id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    write(&path, b"occupied").expect("seed");
    assert!(TempPath::create_at(path.clone()).is_err());
    remove_file(&path).expect("remove seed");
    let (temp, file) = TempPath::create_at(path.clone()).expect("exclusive");
    drop(file);
    assert!(path.exists());
    drop(temp);
    assert!(!path.exists());
}

#[cfg(unix)]
#[test]
fn lossless_video_roundtrip_preserves_frames_and_fps() {
    use std::io::Write;
    use std::process::Command;
    use std::time::Duration;

    let width = 100u32;
    let height = 60u32;
    let frames: Vec<Vec<u8>> = (0..4u8)
        .map(|frame| {
            (0..height as usize)
                .flat_map(|y| {
                    (0..width as usize).flat_map(move |x| {
                        [
                            u8::try_from(y).unwrap_or(0),
                            u8::try_from(x + usize::from(frame) * 10).unwrap_or(0),
                            frame,
                        ]
                    })
                })
                .collect()
        })
        .collect();
    let raw: Vec<u8> = frames.concat();
    let (raw_path, mut raw_file) = TempPath::create("raw-video", "rgb").expect("raw temp");
    raw_file.write_all(&raw).expect("raw write");
    drop(raw_file);
    let (clip, clip_file) = TempPath::create("clip", "mkv").expect("clip temp");
    drop(clip_file);
    let mut encode = Command::new("ffmpeg");
    encode.args([
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "100x60",
        "-r",
        "30",
        "-i",
        &raw_path.path.to_string_lossy(),
        "-c:v",
        "ffv1",
        "-pix_fmt",
        "gbrp",
        "-an",
        &clip.path.to_string_lossy(),
    ]);
    let encoded = run_bounded(&mut encode, 1 << 20, 1 << 20, Duration::from_secs(10), None)
        .expect("ffmpeg encode");
    assert!(encoded.status.success(), "{:?}", encoded.stderr);
    let video = load_video_with(
        &clip.path.to_string_lossy(),
        SourcePolicy::TrustedLocal,
        None,
    )
    .expect("lossless video");
    assert!((video.fps - 30.0).abs() < f64::EPSILON);
    assert_eq!(video.frames.len(), 4);
    for (loaded, expected) in video.frames.iter().zip(&frames) {
        assert_eq!(loaded.width, width as usize);
        assert_eq!(loaded.height, height as usize);
        assert_eq!(&loaded.pixels, expected);
    }
}

#[cfg(unix)]
#[tokio::test]
async fn short_video_at_standard_resolution_is_not_rejected_by_a_raw_byte_budget() {
    use std::process::Command;
    use std::time::Duration;

    let (clip, file) = TempPath::create("short-video", "mkv").unwrap();
    drop(file);
    let mut encode = Command::new("ffmpeg");
    encode.args([
        "-v",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=red:s=320x240:r=1:d=2",
        "-frames:v",
        "2",
        "-c:v",
        "ffv1",
        &clip.path.to_string_lossy(),
    ]);
    let output = run_bounded(&mut encode, 1 << 20, 1 << 20, Duration::from_secs(10), None)
        .expect("ffmpeg encode");
    assert!(output.status.success(), "{:?}", output.stderr);
    let video = load_video_with(
        &clip.path.to_string_lossy(),
        SourcePolicy::TrustedLocal,
        None,
    )
    .expect("small video must be accepted");
    assert_eq!(video.frames.len(), 2);
    assert_eq!((video.frames[0].width, video.frames[0].height), (320, 240));
    let image = identity_processor();
    let processor = VideoProcessor {
        patch_size: image.patch_size,
        temporal_patch_size: image.temporal_patch_size,
        merge_size: image.merge_size,
        min_pixels: image.min_pixels,
        max_pixels: image.max_pixels,
        mean: image.mean,
        std: image.std,
        rescale: image.rescale,
        fps: 2.0,
        min_frames: 1,
        max_frames: 4,
    };
    let reference = processor.preprocess(&video).unwrap();
    let encoded = read(&clip.path).unwrap();
    let inline = format!("data:video/x-matroska;base64,{}", STANDARD.encode(&encoded));
    let (address, server) = video_fixture_server(encoded).await;
    let pool = CpuPool::new(CpuConfig {
        workers: 1,
        max_jobs: 1,
        ..CpuConfig::default()
    })
    .unwrap();
    let source = clip.path.to_string_lossy().into_owned();
    let (first, second, third) = tokio::join!(
        super::video::resolve(
            source,
            SourcePolicy::TrustedLocal,
            processor.clone(),
            pool.clone(),
        ),
        super::video::resolve(
            inline,
            SourcePolicy::Public,
            processor.clone(),
            pool.clone()
        ),
        super::video::resolve(
            format!("http://{address}/clip"),
            SourcePolicy::Public,
            processor,
            pool,
        ),
    );
    server.abort();
    for parts in [first.unwrap(), second.unwrap(), third.unwrap()] {
        assert_eq!(parts.len(), reference.image.grid.0);
        assert_eq!(
            parts
                .iter()
                .flat_map(|part| part.image.pixels.iter().copied())
                .collect::<Vec<_>>(),
            reference.image.pixels
        );
        assert_eq!(
            parts
                .iter()
                .flat_map(|part| part.timestamps.iter().copied())
                .collect::<Vec<_>>(),
            reference.timestamps
        );
    }
}

#[cfg(unix)]
#[test]
fn cancellation_guard_kills_and_reaps_a_subprocess() {
    use std::process::Command;
    use std::time::{Duration, Instant};
    let context = cancelled_context();
    let mut command = Command::new("/bin/sh");
    command.args(["-c", "sleep 30"]);
    let started = Instant::now();
    let error = run_bounded(
        &mut command,
        1024,
        1024,
        Duration::from_secs(5),
        Some(&context),
    )
    .expect_err("cancelled subprocess");
    assert_eq!(error.code, infer_core::ErrorCode::Capacity);
    assert!(started.elapsed() < Duration::from_secs(2));
}
