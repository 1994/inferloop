//! Greedy decoding of a loaded package against a llama.cpp reference export
//! (`tools/fixtures/export-inkling-reference.py`): prompt tokens in, greedy tokens compared.
#[cfg(cuda_backend)]
use std::error::Error as StdError;

#[cfg(cuda_backend)]
fn main() -> Result<(), Box<dyn StdError>> {
    use cutile::jit_cache::enable_default;
    use infer_backend_cuda::{
        device::CudaDevice,
        loading::{LoadOptions, LoadedModel},
    };
    use infer_core::{Error, ModelId};
    use std::env::args;
    use std::fs::read;
    use std::time::Instant;

    #[derive(serde::Deserialize)]
    struct Reference {
        cases: Vec<Case>,
    }
    #[derive(serde::Deserialize)]
    struct Case {
        prompt_tokens: Vec<u32>,
        tokens: Vec<u32>,
    }
    fn top(values: &[f32]) -> u32 {
        let index = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(index, _)| index);
        u32::try_from(index).unwrap_or(u32::MAX)
    }

    let mut arguments = args().skip(1);
    let (model, reference) = arguments.next().zip(arguments.next()).ok_or_else(|| {
        Error::invalid("usage: cuda-greedy-check <model> <reference.json> [steps]")
    })?;
    let steps: usize = arguments.next().map_or(Ok(16), |s| s.parse())?;
    let reference: Reference = serde_json::from_slice(&read(reference)?)?;
    enable_default()?;
    let started = Instant::now();
    let loaded = LoadedModel::open(
        CudaDevice::new(0)?,
        &model,
        ModelId::ONE,
        LoadOptions {
            autotune: false,
            prefill_width: 32,
            verification_width: 0,
            ..LoadOptions::default()
        },
    )?;
    eprintln!("loaded in {:.1} s", started.elapsed().as_secs_f64());
    let mut sequence = loaded.sequence(512)?;
    let mut total = (0usize, 0usize);
    for case in &reference.cases {
        sequence.reset()?;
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
