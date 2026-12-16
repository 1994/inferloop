//! Greedy decoding of a loaded package against a reference export
//! (`tools/fixtures/export-inkling-reference.py` for llama.cpp): prompt tokens in, greedy tokens
//! compared.
//!
//! A reference that also carries `step_logits` (the full logits of every step along its own
//! greedy path) is compared teacher-forced instead: each step consumes the reference token, so
//! one near-tie flip does not invalidate the rest, and every step reports its largest absolute
//! logit error. Argmax must agree wherever the reference's top-1 margin exceeds `margin`.
#[cfg(cuda_backend)]
use infer_backend_cuda::resident::DeviceProgram;
use infer_backend_cuda::tuning::{kernel_identity_dir_from, table_path_from};
#[cfg(cuda_backend)]
use infer_core::{Error, Result};
#[cfg(cuda_backend)]
use infer_model_providers::default_registry;
use std::env::var_os;
#[cfg(cuda_backend)]
use std::error::Error as StdError;
#[cfg(cuda_backend)]
use std::result::Result as StdResult;

#[cfg(cuda_backend)]
#[derive(serde::Deserialize)]
struct Reference {
    cases: Vec<Case>,
}

#[cfg(cuda_backend)]
#[derive(serde::Deserialize)]
struct Case {
    prompt_tokens: Vec<u32>,
    tokens: Vec<u32>,
    #[serde(default)]
    step_logits: Vec<Vec<f32>>,
    #[serde(default)]
    margins: Vec<f32>,
}

#[cfg(cuda_backend)]
fn top(values: &[f32]) -> u32 {
    let index = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(index, _)| index);
    u32::try_from(index).unwrap_or(u32::MAX)
}

/// Largest absolute difference between two logit rows of the same width.
#[cfg(cuda_backend)]
fn max_abs(left: &[f32], right: &[f32]) -> f32 {
    left.iter()
        .zip(right)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

/// Compare one case teacher-forced; returns matching and total decisive steps.
#[cfg(cuda_backend)]
fn teacher_forced(
    sequence: &mut DeviceProgram,
    case: &Case,
    steps: usize,
    margin: f32,
) -> Result<(usize, usize)> {
    let rows = sequence.prefill_batch(&case.prompt_tokens, 0, true)?;
    let mut logits = rows
        .last()
        .ok_or_else(|| Error::invalid("no prefill rows"))?
        .1
        .clone();
    let steps = case.step_logits.len().min(steps);
    let mut errors = Vec::with_capacity(steps);
    let mut decisive = (0usize, 0usize);
    for (step, expected) in case.step_logits.iter().enumerate().take(steps) {
        errors.push(max_abs(&logits, expected));
        if case.margins.get(step).is_some_and(|m| *m > margin) {
            decisive.1 += 1;
            decisive.0 += usize::from(top(&logits) == case.tokens[step]);
        }
        if step + 1 < steps {
            let position = case.prompt_tokens.len() + step;
            logits = sequence
                .step(case.tokens[step], position, position, None, true)?
                .1;
        }
    }
    println!(
        "{}",
        serde_json::json!({"teacher_forced": true, "max_abs_error": errors,
            "decisive_argmax_matches": decisive.0, "decisive_steps": decisive.1})
    );
    Ok(decisive)
}

#[cfg(cuda_backend)]
fn main() -> StdResult<(), Box<dyn StdError>> {
    use infer_backend_cuda::{
        device::CudaDevice,
        loading::{LoadOptions, LoadedModel},
    };
    use infer_core::ModelId;
    use std::env::args;
    use std::fs::read;
    use std::time::Instant;

    let mut arguments = args().skip(1);
    let (model, reference) = arguments.next().zip(arguments.next()).ok_or_else(|| {
        Error::invalid("usage: cuda-greedy-check <model> <reference.json> [steps] [margin]")
    })?;
    let steps: usize = arguments.next().map_or(Ok(16), |s| s.parse())?;
    let margin: f32 = arguments.next().map_or(Ok(0.05), |s| s.parse())?;
    let reference: Reference = serde_json::from_slice(&read(reference)?)?;
    CudaDevice::enable_kernel_cache()?;
    if let Some(directory) = kernel_identity_dir_from(var_os) {
        CudaDevice::enable_identity_cache(&directory);
    }
    let started = Instant::now();
    let loaded = LoadedModel::open(
        default_registry()?,
        CudaDevice::new(0)?,
        &model,
        ModelId::ONE,
        LoadOptions {
            autotune: false,
            prefill_width: 32,
            verification_width: 0,
            tuning_table: table_path_from(var_os),
            ..LoadOptions::default()
        },
    )?;
    eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let mut sequence = loaded.sequence(512)?;
    let mut total = (0usize, 0usize);
    for case in &reference.cases {
        sequence.reset()?;
        if !case.step_logits.is_empty() {
            let (matched, of) = teacher_forced(&mut sequence, case, steps, margin)?;
            total = (total.0 + matched, total.1 + of);
            continue;
        }
        let rows = sequence.prefill_batch(&case.prompt_tokens, 0, true)?;
        let mut token = top(&rows
            .last()
            .ok_or_else(|| Error::invalid("no prefill rows"))?
            .1);
        let mut generated = vec![token];
        let decode = Instant::now();
        for step in 1..steps.min(case.tokens.len()) {
            let position = case.prompt_tokens.len() + step - 1;
            let (_, logits) = sequence.step(token, position, position, None, true)?;
            token = top(&logits);
            generated.push(token);
        }
        let per_token = decode.elapsed().as_secs_f64() * 1e3
            / f64::from(u32::try_from(generated.len().max(1))?);
        let matches = generated
            .iter()
            .zip(&case.tokens)
            .take_while(|(a, b)| a == b)
            .count();
        total = (total.0 + matches, total.1 + generated.len());
        println!(
            "{}",
            serde_json::json!({"prefix_matches": matches, "steps": generated.len(),
                "generated": generated, "reference": &case.tokens[..generated.len()],
                "decode_ms_per_token": per_token})
        );
    }
    println!("{}", serde_json::json!({"matched": total.0, "of": total.1}));
    Ok(())
}

#[cfg(not(cuda_backend))]
fn main() {
    eprintln!("CUDA greedy check requires Linux");
    std::process::exit(1);
}
