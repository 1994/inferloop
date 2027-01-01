//! End-to-end parity against the official Qwen3-VL implementation on a small package.
//!
//! Consumes the dump produced by `tools/vision/qwen3vl_2b_parity_reference.py` and reproduces the
//! same step with this repository's pipeline: the provider imports the package, the real processor
//! and tokenizer assemble the prompt, the vision tower encodes the image, the encodings are placed
//! at the media tokens and the resident program prefills and decodes.
//!
//! Both sides run the released configuration, `DeepStack` included: the dump's per-level features
//! are compared with this tower's, and the logits and continuation follow from both.
#[cfg(cuda_backend)]
#[cfg(cuda_backend)]
use infer_backend_cuda::device::CudaDevice;
#[cfg(cuda_backend)]
use infer_backend_cuda::loading::LoadOptions;
#[cfg(cuda_backend)]
use infer_backend_cuda::loading::LoadedModel;
use infer_backend_cuda::tuning::{kernel_identity_dir_from, table_path_from};
#[cfg(cuda_backend)]
use infer_model_providers::default_registry;
#[cfg(cuda_backend)]
use infer_spi::media::PromptImage;
#[cfg(cuda_backend)]
use std::env::args as env_args;
use std::env::var_os;
#[cfg(cuda_backend)]
#[cfg(cuda_backend)]
use std::error::Error as StdError;
#[cfg(cuda_backend)]
use std::fs::read;
#[cfg(cuda_backend)]
use std::ops::Range;
#[cfg(cuda_backend)]
use std::path::Path;
#[cfg(cuda_backend)]
use std::slice::from_ref;
/// Open the package on its device with the persistent kernel caches enabled.
#[cfg(cuda_backend)]
fn open_model(root: &str) -> Result<LoadedModel, Box<dyn StdError>> {
    use infer_core::ModelId;
    CudaDevice::enable_kernel_cache()?;
    CudaDevice::enable_identity_cache(kernel_identity_dir_from(var_os).as_deref());
    Ok(LoadedModel::open(
        default_registry()?,
        device_of(root)?,
        root,
        ModelId::ONE,
        load_options(),
    )?)
}

#[cfg(cuda_backend)]
fn main() -> Result<(), Box<dyn StdError>> {
    use infer_backend_cuda::vision;
    use infer_core::Error;
    use infer_ir::Modality;
    use infer_model_input::prepare;

    let (root, reference_path) = paths()?;
    let loaded = open_model(&root)?;
    let imported = loaded.imported().clone();
    let vision = loaded
        .vision()
        .ok_or_else(|| Error::unsupported("package declares no vision encoder"))?;
    let hidden = loaded.model().hidden_size;

    let reference = load_reference(&reference_path)?;
    let assets = infer_model_providers::open_text_assets(&root, 4096)?;
    let processor = image_processor(&root)?;
    let prepared = prepare(
        &assets,
        &processor,
        &imported,
        &reference.text,
        from_ref(&reference.image),
        &Modality::Image,
    )?;

    // 1. Token stream: expansion must reproduce the reference ids exactly.
    let tokens_match = prepared.tokens == reference.ids;

    // 2. Encoded media and 3. final prompt logits.
    let official_pixels = var_os("INFER_PARITY_OFFICIAL_PIXELS").is_some();
    let official = PromptImage {
        pixels: reference.pixels,
        grid: reference.grid,
    };
    let image = if official_pixels {
        &official
    } else {
        &prepared.images[0]
    };
    let encoded = vision.encode_media(loaded.device(), image)?;
    let (vision_abs, vision_rel) = compare_media(&encoded.embeddings, &reference.vision);
    let (deepstack_abs, deepstack_rel) = compare_deepstack(&encoded.features, &reference.deepstack);
    let encoded_levels = encoded.features.len();
    let encodings = [encoded];
    let mut program = loaded.sequence(4096)?;
    let prefilled = vision::prefill(
        &mut program,
        &imported,
        &prepared,
        &Modality::Image,
        &encodings,
        hidden,
        0,
    )?;
    let (max_abs, theirs) = compare_logits(&prefilled.logits, &reference.logits);
    let mine = vision::argmax(&prefilled.logits)?;

    // 4. Greedy continuation.
    let generated = vision::decode(
        &mut program,
        prepared.tokens.len(),
        &prefilled,
        reference.generated.len(),
        &[],
    )?;
    let matching = generated
        .iter()
        .zip(reference.generated.iter())
        .take_while(|(left, right)| left == right)
        .count();

    let verdict = verdict(
        tokens_match,
        mine == theirs && matching == reference.generated.len(),
        [vision_rel, deepstack_rel],
    );
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "passed": verdict.is_ok(),
            "package": root,
            "official_pixels": official_pixels,
            "reference": reference_path,
            "prompt_tokens": prepared.tokens.len(),
            "reference_prompt_tokens": reference.ids.len(),
            "tokens_match": tokens_match,
            "media_tokens": prepared.spans.iter().map(Range::len).sum::<usize>(),
            "first_token": mine,
            "reference_first_token": theirs,
            "vision_max_abs": vision_abs,
            "vision_max_rel": vision_rel,
            "deepstack_levels": encoded_levels,
            "deepstack_max_abs": deepstack_abs,
            "deepstack_max_rel": deepstack_rel,
            "logits_max_abs": max_abs,
            "generated": generated,
            "reference_generated": reference.generated,
            "matching_prefix": matching,
            "scope": "released configuration: preprocess -> tower (+ deepstack) -> merger -> merge -> decode",
        }))?
    );
    Ok(verdict?)
}

/// The first parity failure: token streams, then the greedy continuation, then vision rows.
#[cfg(cuda_backend)]
fn verdict(
    tokens_match: bool,
    continuations_match: bool,
    relative_errors: [f32; 2],
) -> Result<(), infer_core::Error> {
    use infer_core::Error;
    if !tokens_match {
        return Err(Error::invariant("prompt token streams disagree"));
    }
    if !continuations_match {
        return Err(Error::invariant("greedy continuations disagree"));
    }
    if !relative_errors
        .iter()
        .all(|rel| rel.is_finite() && *rel <= VISION_TOLERANCE)
    {
        return Err(Error::invariant(
            "vision or deepstack rows exceed the parity tolerance",
        ));
    }
    Ok(())
}

/// Match the per-stage vision golden gate; never accept a matching first token alone.
#[cfg(cuda_backend)]
const VISION_TOLERANCE: f32 = 1e-2;

/// Open the device that runs the parity check.
#[cfg(cuda_backend)]
fn device_of(_root: &str) -> Result<CudaDevice, Box<dyn StdError>> {
    Ok(CudaDevice::new(0)?)
}

/// Loading options for a parity run: autotuning would add measurement noise to the comparison.
#[cfg(cuda_backend)]
fn load_options() -> LoadOptions {
    LoadOptions {
        // Fused prompt chunks: the media prefill must exercise the path the engine uses.
        prefill_width: 0,
        autotune: false,
        tuning_table: table_path_from(var_os),
        ..LoadOptions::default()
    }
}

/// Decode the reference `(temporal, height, width)` patch grid.
#[cfg(cuda_backend)]
fn decode_grid(bytes: &[u8]) -> Result<(usize, usize, usize), Box<dyn StdError>> {
    use infer_core::Error;
    let values: Vec<i64> = bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();
    let axis = |index: usize| -> Result<usize, Box<dyn StdError>> {
        usize::try_from(values[index]).map_err(|_| Error::invalid("reference patch grid").into())
    };
    Ok((axis(0)?, axis(1)?, axis(2)?))
}

/// Absolute and reference-relative difference of the encoded media.
#[cfg(cuda_backend)]
fn compare_media(mine: &[f32], theirs: &[f32]) -> (f32, f32) {
    if mine.len() != theirs.len() || mine.is_empty() {
        return (f32::INFINITY, f32::INFINITY);
    }
    let mut max_abs = 0f32;
    for (left, right) in mine.iter().zip(theirs.iter()) {
        if !left.is_finite() || !right.is_finite() {
            return (f32::INFINITY, f32::INFINITY);
        }
        max_abs = max_abs.max((left - right).abs());
    }
    let scale = theirs
        .iter()
        .fold(0f32, |scale, value| scale.max(value.abs()));
    (
        max_abs,
        if scale > 0.0 {
            max_abs / scale
        } else {
            max_abs
        },
    )
}

/// [`compare_media`] over every deepstack level; a model and dump without levels agree.
#[cfg(cuda_backend)]
fn compare_deepstack(mine: &[Vec<f32>], theirs: &[f32]) -> (f32, f32) {
    if mine.is_empty() && theirs.is_empty() {
        (0.0, 0.0)
    } else {
        compare_media(&mine.concat(), theirs)
    }
}

/// Largest absolute logits difference and the reference's greedy token.
#[cfg(cuda_backend)]
fn compare_logits(mine: &[f32], theirs: &[f32]) -> (f32, u32) {
    let mut max_abs = 0f32;
    let mut best = 0usize;
    for (index, value) in theirs.iter().enumerate() {
        if *value > theirs[best] {
            best = index;
        }
    }
    for (left, right) in mine.iter().zip(theirs.iter()) {
        max_abs = max_abs.max((left - right).abs());
    }
    (max_abs, u32::try_from(best).unwrap_or(u32::MAX))
}

/// Everything the reference run dumped for one image and prompt.
#[cfg(cuda_backend)]
struct Reference {
    image: infer_model_input::RawImage,
    text: String,
    ids: Vec<u32>,
    logits: Vec<f32>,
    generated: Vec<u32>,
    vision: Vec<f32>,
    /// Per-level `DeepStack` features, level-major; empty for a `--no-deepstack` dump.
    deepstack: Vec<f32>,
    pixels: Vec<f32>,
    grid: (usize, usize, usize),
}

/// Read the reference dump written by the Python reference runner.
#[cfg(cuda_backend)]
fn load_reference(path: &str) -> Result<Reference, Box<dyn StdError>> {
    use infer_core::Error;
    use infer_models::SafetensorsFile;

    let decode = |bytes: &[u8]| -> Vec<u32> {
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|chunk| i64::from_le_bytes(*chunk))
            .map(|value| u32::try_from(value).unwrap_or(u32::MAX))
            .collect()
    };
    let mut file = SafetensorsFile::open(path)?;
    let image_bytes = file.read_bytes("image", 1 << 28)?;
    let shape = file.read_bytes("image_shape", 1 << 12)?;
    let text_bytes = file.read_bytes("text", 1 << 20)?;
    let ids = decode(&file.read_bytes("input_ids", 1 << 20)?);
    let logits = file.read_f32("logits", 1 << 30)?.data;
    let generated = decode(&file.read_bytes("generated", 1 << 16)?);
    let vision = file.read_f32("vision_embeddings", 1 << 30)?.data;
    let deepstack = file
        .read_f32("deepstack_features", 1 << 30)
        .map_or_else(|_| Vec::new(), |tensor| tensor.data);
    let pixels = file.read_f32("pixel_values", 1 << 30)?.data;
    let grid = decode_grid(&file.read_bytes("grid_thw", 1 << 12)?)?;
    let dimensions: Vec<i64> = shape
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect();
    let text = String::from_utf8(text_bytes)
        .map_err(|error| Error::invalid(format!("reference prompt text: {error}")))?;
    Ok(Reference {
        image: infer_model_input::RawImage {
            height: usize::try_from(dimensions[0])
                .map_err(|_| Error::invalid("reference height"))?,
            width: usize::try_from(dimensions[1]).map_err(|_| Error::invalid("reference width"))?,
            pixels: image_bytes,
        },
        text,
        ids,
        logits,
        generated,
        vision,
        deepstack,
        pixels,
        grid,
    })
}

#[cfg(not(cuda_backend))]
fn main() {
    use std::process::exit;

    eprintln!("CUDA parity checks require Linux or Windows");
    exit(1);
}

#[cfg(cuda_backend)]
fn image_processor(root: &str) -> Result<infer_model_input::ImageProcessor, Box<dyn StdError>> {
    Ok(infer_model_input::ImageProcessor::from_json(&read(
        Path::new(root).join("preprocessor_config.json"),
    )?)?)
}

#[cfg(cuda_backend)]
fn paths() -> Result<(String, String), Box<dyn StdError>> {
    use infer_core::Error;
    let mut args = env_args().skip(1);
    let root = args
        .next()
        .ok_or_else(|| Error::invalid("model package path required"))?;
    let reference_path = args
        .next()
        .ok_or_else(|| Error::invalid("reference safetensors path required"))?;
    Ok((root, reference_path))
}
