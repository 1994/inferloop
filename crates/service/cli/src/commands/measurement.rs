//! Measurement commands.
#[cfg(native_backend)]
use super::{BenchmarkOptions, backend, example, results, write_json};
use super::{CompareOptions, print, read_json};
#[cfg(native_backend)]
use crate::constants::MAX_IDLE_TICKS;
#[cfg(native_backend)]
use crate::support::configured_engine;
use infer_core::{Error, Result};
#[cfg(native_backend)]
use infer_ir::{RequestInput, Workload};
#[cfg(native_backend)]
use std::time::Instant;

/// Maximum request count one benchmark run admits.
#[cfg(native_backend)]
const MAX_BENCHMARK_REQUESTS: usize = 256;

#[cfg(native_backend)]
pub fn benchmark(options: BenchmarkOptions, backend_choice: backend::Selection) -> Result<()> {
    let BenchmarkOptions {
        requests,
        input_tokens,
        output_tokens,
        ttft_slo_us,
        tpot_slo_us,
        output,
        package,
        host_memory_mib,
    } = options;
    // Measure the configuration `serve` would run: derived from the backend and model, not the
    // fixed defaults whose workspace cannot hold a large vocabulary's logits row.
    let mut engine = configured_engine(
        None,
        None,
        package.as_deref(),
        host_memory_mib,
        backend_choice,
    )?;
    if requests == 0
        || requests > MAX_BENCHMARK_REQUESTS
        || input_tokens == 0
        || input_tokens
            .checked_add(output_tokens)
            .is_none_or(|v| v > engine.model().max_sequence)
        || output_tokens == 0
    {
        return Err(Error::invalid(
            "benchmark limits: 1..256 requests, total context within model capacity",
        ));
    }
    let start = Instant::now();
    let mut ids = Vec::new();
    for id in 1..=requests {
        let mut request = example(
            id as u64,
            Workload::Generate {
                max_new_tokens: output_tokens,
            },
        )?;
        request.input = RequestInput::Sequence {
            tokens: (0..input_tokens)
                .map(|i| {
                    u32::try_from(i % engine.model().vocab_size)
                        .map_err(|_| Error::invalid("vocabulary exceeds token ABI"))
                })
                .collect::<Result<Vec<_>>>()?
                .into(),
            media: vec![],
        };
        ids.push(request.id);
        engine.submit(request)?;
    }
    for _ in 0..MAX_IDLE_TICKS {
        if engine.is_idle() {
            break;
        }
        engine.tick(u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX))?;
        engine.drain_events();
    }
    if !engine.is_idle() {
        return Err(Error::invariant("benchmark did not finish"));
    }
    let samples = results(&engine, &ids)?
        .into_iter()
        .map(|r| r.measurement)
        .collect::<Vec<_>>();
    let report = infer_quality::benchmark(
        engine.inspect().backend,
        format!(
            "closed-generate-v2:requests={requests}:input={input_tokens}:output={output_tokens}"
        ),
        &samples,
        (u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX)).max(1),
        ttft_slo_us,
        tpot_slo_us,
    )?;
    if let Some(path) = output {
        write_json(&path, &report)?;
    }
    print(&report)?;

    Ok(())
}
pub fn compare(options: CompareOptions) -> Result<()> {
    let CompareOptions {
        baseline,
        candidate,
        correctness_passed,
        max_p99_regression,
    } = options;
    let verdict = infer_quality::experiment(
        &read_json(&baseline)?,
        &read_json(&candidate)?,
        correctness_passed,
        max_p99_regression,
    )?;
    print(&verdict)?;
    if !verdict.accepted {
        return Err(Error::invariant("experiment rejected"));
    }

    Ok(())
}
