//! Deterministic per-graph CUDA capture sequence digests for verifying capture refactors.
use infer_core::{Error, Result};
#[cfg(feature = "cuda")]
use infer_cuda_kernels::runtime::capture_trace::{CaptureTrace, CapturedGraph};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt::{self, Display, Formatter};

/// Digest entry for one captured CUDA graph within a capture section.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct GraphDigestEntry {
    index: usize,
    launches: usize,
    digest: String,
}

#[cfg(feature = "cuda")]
impl From<&CapturedGraph> for GraphDigestEntry {
    fn from(graph: &CapturedGraph) -> Self {
        Self {
            index: graph.index(),
            launches: graph.launches().len(),
            digest: graph.digest_hex(),
        }
    }
}

/// Per-section summary of captured graphs (for example `sequence`, `slot_pool`, `ragged`, `draft`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SectionDigest {
    combined_digest: String,
    total_launches: usize,
    graphs: Vec<GraphDigestEntry>,
}

#[cfg(feature = "cuda")]
impl From<&CaptureTrace> for SectionDigest {
    fn from(trace: &CaptureTrace) -> Self {
        Self {
            combined_digest: trace.combined_digest_hex(),
            total_launches: trace.total_launches(),
            graphs: trace.graphs().iter().map(GraphDigestEntry::from).collect(),
        }
    }
}

/// Complete per-graph capture digest report across all captured sections of a model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
struct ModelCaptureReport {
    sections: BTreeMap<String, SectionDigest>,
}

impl ModelCaptureReport {
    #[cfg(feature = "cuda")]
    fn insert(&mut self, name: impl Into<String>, trace: &CaptureTrace) {
        self.sections
            .insert(name.into(), SectionDigest::from(trace));
    }

    fn first_difference(&self, other: &Self) -> Option<String> {
        let keys_left: Vec<&str> = self.sections.keys().map(String::as_str).collect();
        let keys_right: Vec<&str> = other.sections.keys().map(String::as_str).collect();
        if keys_left != keys_right {
            return Some(format!(
                "section set differs: expected {keys_left:?}, actual {keys_right:?}"
            ));
        }
        for (name, left) in &self.sections {
            let right = &other.sections[name];
            if left == right {
                continue;
            }
            if left.graphs.len() != right.graphs.len() {
                return Some(format!(
                    "section `{name}` graph count differs: expected {}, actual {}",
                    left.graphs.len(),
                    right.graphs.len()
                ));
            }
            for (g_left, g_right) in left.graphs.iter().zip(&right.graphs) {
                if g_left != g_right {
                    return Some(format!(
                        "section `{name}` graph#{} differs: expected launches={} digest={}, actual launches={} digest={}",
                        g_left.index,
                        g_left.launches,
                        g_left.digest,
                        g_right.launches,
                        g_right.digest
                    ));
                }
            }
            return Some(format!(
                "section `{name}` combined digest differs: expected {}, actual {}",
                left.combined_digest, right.combined_digest
            ));
        }
        None
    }

    fn to_json_pretty(&self) -> Result<String> {
        serde_json::to_string_pretty(self).map_err(|error| Error::invalid(error.to_string()))
    }

    fn from_json(text: &str) -> Result<Self> {
        serde_json::from_str(text).map_err(|error| Error::invalid(error.to_string()))
    }
}

impl Display for ModelCaptureReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        for (name, section) in &self.sections {
            writeln!(
                f,
                "section={name} graphs={} total_launches={} combined={}",
                section.graphs.len(),
                section.total_launches,
                section.combined_digest
            )?;
            for graph in &section.graphs {
                writeln!(
                    f,
                    "  graph#{}: launches={} digest={}",
                    graph.index, graph.launches, graph.digest
                )?;
            }
        }
        Ok(())
    }
}

#[test]
fn capture_digest_report_round_trips_and_detects_section_drift() -> Result<()> {
    let mut left = ModelCaptureReport::default();
    left.sections.insert(
        "sequence".to_owned(),
        SectionDigest {
            combined_digest: "aa".repeat(32),
            total_launches: 12,
            graphs: vec![
                GraphDigestEntry {
                    index: 0,
                    launches: 5,
                    digest: "11".repeat(32),
                },
                GraphDigestEntry {
                    index: 1,
                    launches: 7,
                    digest: "22".repeat(32),
                },
            ],
        },
    );
    let encoded = left.to_json_pretty()?;
    let decoded = ModelCaptureReport::from_json(&encoded)?;
    assert_eq!(left, decoded);
    assert!(left.first_difference(&decoded).is_none());
    assert!(left.to_string().contains("section=sequence graphs=2"));

    let mut mutated = decoded;
    let section = mutated
        .sections
        .get_mut("sequence")
        .ok_or_else(|| Error::invariant("sequence section missing"))?;
    section.graphs[1].digest = "33".repeat(32);
    let diff = left
        .first_difference(&mutated)
        .ok_or_else(|| Error::invariant("mutated graph digest must be reported"))?;
    assert!(
        diff.contains("section `sequence` graph#1 differs"),
        "{diff}"
    );
    Ok(())
}

#[cfg(feature = "cuda")]
mod gpu {
    use super::ModelCaptureReport;
    use crate::AttentionProfile;
    use crate::device::CudaDevice;
    use crate::loading::{LoadOptions, LoadedModel};
    use crate::resident::pool_gemv;
    use crate::resident::ragged_program::RaggedConfig;
    use crate::resident::slot_batch::LANES_DISABLED;
    use crate::resident::{
        assert_zero_mismatches, lanes_attention_recorded, narrow_dense_captures, verify_captures,
        with_dense_reference,
    };
    use infer_core::{Error, ErrorCode, ModelId, Result};
    use infer_cuda_kernels::runtime::capture_trace::{CaptureTrace, record};
    use infer_model_providers::default_registry;
    use infer_spi::media::MediaLimits;
    use std::collections::BTreeMap;
    use std::env::var;
    use std::fs::{read_to_string, write};
    use std::mem::DropGuard;

    /// Fixed deterministic sequence capacity so capture geometry never depends on free VRAM.
    const CAPTURE_CAPACITY: usize = 256;
    /// Fixed slot-pool width exercising full-width and narrow rungs plus lane-batched attention.
    const CAPTURE_POOL_WIDTH: usize = 4;
    /// Fixed paged KV budget for the slot pool.
    const CAPTURE_POOL_KV_TOKENS: usize = 512;
    /// Fixed ragged bucket width for deterministic ragged capture comparison.
    const CAPTURE_RAGGED_BUCKET: usize = 32;
    /// Fixed speculative verification width exercising pooled `SlotVerify` graphs.
    const CAPTURE_VERIFY_WIDTH: usize = 3;

    fn load_fixture_model_with_verify(
        verification_width: usize,
        mtp_depth: usize,
    ) -> Result<LoadedModel> {
        CudaDevice::enable_kernel_cache()?;
        LoadedModel::open(
            default_registry()?,
            CudaDevice::new(0)?,
            var("INFER_TEST_MODEL").map_err(|error| Error::invalid(error.to_string()))?,
            ModelId::ONE,
            LoadOptions {
                prefill_width: 0,
                verification_width,
                mtp_depth,
                autotune: false,
                attention_profile: AttentionProfile::Canonical,
                media: MediaLimits::NONE,
                ..LoadOptions::with_machine_table()
            },
        )
    }

    fn load_fixture_model() -> Result<LoadedModel> {
        load_fixture_model_with_verify(0, 0)
    }

    fn capture_slot_pool(loaded: &LoadedModel) -> Result<CaptureTrace> {
        let (result, trace) = record(|| {
            loaded.slot_pool(
                CAPTURE_POOL_WIDTH,
                CAPTURE_CAPACITY,
                Some(CAPTURE_POOL_KV_TOKENS),
            )
        });
        drop(result?);
        Ok(trace)
    }

    fn capture_all_sections(
        loaded: &LoadedModel,
    ) -> Result<(BTreeMap<String, CaptureTrace>, ModelCaptureReport)> {
        let mut traces = BTreeMap::new();
        let mut report = ModelCaptureReport::default();

        let (sequence_result, sequence_trace) = record(|| loaded.sequence(CAPTURE_CAPACITY));
        drop(sequence_result?);
        report.insert("sequence", &sequence_trace);
        traces.insert("sequence".to_owned(), sequence_trace);

        let (pool_result, pool_trace) = record(|| {
            loaded.slot_pool(
                CAPTURE_POOL_WIDTH,
                CAPTURE_CAPACITY,
                Some(CAPTURE_POOL_KV_TOKENS),
            )
        });
        let pool = pool_result?;
        report.insert("slot_pool", &pool_trace);
        traces.insert("slot_pool".to_owned(), pool_trace);

        if let Some(binding) = pool.ragged_binding()?
            && loaded.ragged_eligible(&binding).is_ok()
        {
            let config = RaggedConfig {
                buckets: vec![CAPTURE_RAGGED_BUCKET],
                max_segments: CAPTURE_POOL_WIDTH,
                max_readouts: CAPTURE_POOL_WIDTH,
                max_kv_pages: pool.kv_pages().0.max(1),
                hidden: loaded.model().hidden_size,
                vocabulary: loaded.model().vocab_size,
            };
            let (ragged_result, ragged_trace) = record(|| loaded.ragged_program(&binding, &config));
            drop(ragged_result?);
            report.insert("ragged", &ragged_trace);
            traces.insert("ragged".to_owned(), ragged_trace);
        }
        drop(pool);

        if loaded.draft_graph().is_some() {
            let (draft_result, draft_trace) = record(|| loaded.draft(CAPTURE_CAPACITY));
            drop(draft_result?);
            report.insert("draft", &draft_trace);
            traces.insert("draft".to_owned(), draft_trace);
        }

        Ok((traces, report))
    }

    fn with_lanes_disabled<T>(run: impl FnOnce() -> T) -> T {
        let _restore = DropGuard::new(LANES_DISABLED.replace(true), |prev| {
            LANES_DISABLED.set(prev);
        });
        run()
    }

    fn assert_sensitive(
        label: &str,
        baseline: &CaptureTrace,
        alternate: &CaptureTrace,
    ) -> Result<()> {
        assert_ne!(
            baseline.combined_digest(),
            alternate.combined_digest(),
            "disabling `{label}` did not change the capture digest"
        );
        let diff = baseline
            .diff(alternate)
            .ok_or_else(|| Error::invariant(format!("missing diff for `{label}`")))?;
        println!("sensitivity[{label}]: {diff}");
        Ok(())
    }

    /// Capturing the same model twice with fresh allocations must emit identical per-graph
    /// launch digests (independent of device pointer addresses).
    ///
    /// Optional environment variables for cross-commit comparison:
    /// - `INFER_CAPTURE_DIGEST_OUT`: write the JSON [`ModelCaptureReport`] to this path.
    /// - `INFER_CAPTURE_DIGEST_BASELINE`: compare against a previously recorded JSON report.
    #[test]
    #[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
    fn model_capture_sequence_digests_are_deterministic() -> Result<()> {
        let loaded = load_fixture_model()?;
        let (first_traces, first_report) = capture_all_sections(&loaded)?;
        let (second_traces, second_report) = capture_all_sections(&loaded)?;

        for required in ["sequence", "slot_pool"] {
            let trace = first_traces
                .get(required)
                .ok_or_else(|| Error::invariant(format!("missing `{required}` capture trace")))?;
            assert!(
                !trace.is_empty() && trace.total_launches() > 0,
                "section `{required}` recorded no captured launches"
            );
        }

        for (name, first_trace) in &first_traces {
            let second_trace = &second_traces[name];
            let diff = first_trace.diff(second_trace);
            assert!(
                diff.is_none(),
                "capture section `{name}` was non-deterministic across runs:\n{}",
                diff.map_or_else(String::new, |d| d.to_string())
            );
            assert_eq!(
                first_trace.digests(),
                second_trace.digests(),
                "section `{name}` per-graph digests changed across identical captures"
            );
        }
        assert_eq!(first_report, second_report);
        println!("{first_report}");

        if let Ok(out_path) = var("INFER_CAPTURE_DIGEST_OUT") {
            write(&out_path, first_report.to_json_pretty()?)
                .map_err(|error| Error::invalid(format!("write {out_path}: {error}")))?;
        }
        if let Ok(baseline_path) = var("INFER_CAPTURE_DIGEST_BASELINE") {
            let text = read_to_string(&baseline_path)
                .map_err(|error| Error::invalid(format!("read {baseline_path}: {error}")))?;
            let baseline = ModelCaptureReport::from_json(&text)?;
            let diff = baseline.first_difference(&first_report);
            assert!(
                diff.is_none(),
                "capture digest regressed against {baseline_path}: {}",
                diff.unwrap_or_default()
            );
        }
        Ok(())
    }

    /// Artificially disabling a fused kernel must change the recorded capture digest and produce
    /// an actionable first-divergence diff.
    #[test]
    #[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
    fn disabling_a_fused_kernel_changes_the_capture_digest() -> Result<()> {
        let loaded = load_fixture_model()?;
        let mut verified_sensitivity = false;

        // 1. Disabling fused lane-batched decode attention (`LANES_DISABLED`).
        let lanes_before = lanes_attention_recorded();
        let baseline_pool = capture_slot_pool(&loaded)?;
        if lanes_attention_recorded() > lanes_before {
            let unfused_pool = with_lanes_disabled(|| capture_slot_pool(&loaded))?;
            assert_sensitive("lanes_disabled", &baseline_pool, &unfused_pool)?;
            verified_sensitivity = true;
        }

        // 2. Disabling fused pool GEMV (`with_pool_gemv(false)`), when used by the model.
        let gemv_before = pool_gemv::captures();
        let gemv_baseline = capture_slot_pool(&loaded)?;
        if pool_gemv::captures() > gemv_before {
            let no_gemv = pool_gemv::with_pool_gemv(false, || capture_slot_pool(&loaded))?;
            assert_sensitive("pool_gemv_disabled", &gemv_baseline, &no_gemv)?;
            verified_sensitivity = true;
        }

        // 3. Disabling narrow dense prefill projection (`with_dense_reference`), when used.
        let narrow_before = narrow_dense_captures();
        let (seq_base_res, seq_base_trace) = record(|| loaded.sequence(CAPTURE_CAPACITY));
        drop(seq_base_res?);
        if narrow_dense_captures() > narrow_before {
            let (seq_ref_res, seq_ref_trace) =
                with_dense_reference(|| record(|| loaded.sequence(CAPTURE_CAPACITY)));
            drop(seq_ref_res?);
            assert_sensitive("dense_reference", &seq_base_trace, &seq_ref_trace)?;
            verified_sensitivity = true;
        }

        assert!(
            verified_sensitivity,
            "fixture model exercised none of the toggled fused kernels"
        );
        Ok(())
    }

    /// Pure load-time `LoweredGraph` plans must agree 100% node-for-node with actual capture
    /// decisions across every captured section (`sequence`, `slot_pool`, `ragged`, `draft`, and
    /// pooled `slot_verify`).
    #[test]
    #[ignore = "cuda-model: real CUDA checkpoint; run under safe-run with INFER_TEST_MODEL"]
    fn lowered_graph_matches_all_model_captures() -> Result<()> {
        let loaded = load_fixture_model()?;
        let (sections_res, sections_summary) = verify_captures(|| capture_all_sections(&loaded));
        drop(sections_res?);
        assert!(
            sections_summary.total_graphs() > 0,
            "sections parity pass captured zero graphs"
        );
        println!(
            "parity[sections]: graphs={} nodes={} per_mode={:?}",
            sections_summary.total_graphs(),
            sections_summary.total_nodes(),
            sections_summary.per_mode_graphs
        );
        assert_zero_mismatches(&sections_summary);
        drop(loaded);

        let verify_loaded =
            match load_fixture_model_with_verify(CAPTURE_VERIFY_WIDTH, CAPTURE_VERIFY_WIDTH - 1) {
                Ok(model) => model,
                Err(error) if error.code == ErrorCode::Unsupported => {
                    load_fixture_model_with_verify(CAPTURE_VERIFY_WIDTH, 0)?
                }
                Err(error) => return Err(error),
            };
        let (verify_res, verify_summary) = verify_captures(|| capture_all_sections(&verify_loaded));
        drop(verify_res?);
        assert!(
            verify_summary.total_graphs() > 0,
            "verify parity pass captured zero graphs"
        );
        if verify_loaded.draft_depth() > 0 {
            assert!(
                verify_summary.per_mode_graphs.contains_key("slot_verify"),
                "slot_verify parity pass captured no slot_verify graphs: {:?}",
                verify_summary.per_mode_graphs
            );
        }
        println!(
            "parity[verify]: graphs={} nodes={} per_mode={:?}",
            verify_summary.total_graphs(),
            verify_summary.total_nodes(),
            verify_summary.per_mode_graphs
        );
        assert_zero_mismatches(&verify_summary);
        Ok(())
    }
}
