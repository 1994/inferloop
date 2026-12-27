use super::super::profiling::{
    CaptureDisposition, CaptureOutcome, ChunkProfileRecord, ExecutionPhase, PhaseScope,
    PhaseWallMap, SnapshotSyncMode, StepSpansRecord, capture_outcome_record, is_active,
    memory_increment, phase, record_chunk, record_snapshot_capture, span,
};
use crate::diagnostics::{OpClassTotals, PrefillReplayTiming};
use infer_ir::{OpClass, TimedGraph, TimedPhase, TimedSegment};

#[test]
fn physical_stage_deltas_reset_at_each_unpublished_capture() {
    let before = memory_increment("before_pool", None, 1_000);
    assert_eq!(before, 0);
    assert_eq!(memory_increment("target_pool", Some(1_000), 600), 400);
    assert_eq!(memory_increment("draft_pool", Some(600), 550), 50);
    assert_eq!(memory_increment("worker", Some(550), 700), 0);
    assert_eq!(memory_increment("before_pool", Some(700), 900), 0);
    assert_eq!(memory_increment("target_pool", Some(900), 850), 50);
}

#[test]
fn rejected_capture_preserves_unquoted_cost_and_replan_funding() {
    let record = capture_outcome_record(&CaptureOutcome {
        attempt: 1,
        outcome: CaptureDisposition::Rejected,
        quoted: 100,
        allocated: Some(125),
        envelope: 110,
        next_funding: Some(80),
        error: None,
    });
    assert_eq!(record["capture_attempt"], 1);
    assert_eq!(record["pool_capture_outcome"], "rejected");
    assert_eq!(record["quoted_bytes"], 100);
    assert_eq!(record["allocated_bytes"], 125);
    assert_eq!(record["unquoted_bytes"], 25);
    assert_eq!(record["allocated_over_envelope_bytes"], 15);
    assert_eq!(record["next_quote_budget"], 80);
}

#[test]
fn failed_capture_without_an_allocation_measurement_keeps_the_error() {
    let record = capture_outcome_record(&CaptureOutcome {
        attempt: 0,
        outcome: CaptureDisposition::Rejected,
        quoted: 100,
        allocated: None,
        envelope: 110,
        next_funding: None,
        error: Some("OOM"),
    });
    assert_eq!(record["allocated_bytes"], serde_json::Value::Null);
    assert_eq!(record["unquoted_bytes"], serde_json::Value::Null);
    assert_eq!(record["next_quote_budget"], serde_json::Value::Null);
    assert_eq!(record["error"], "OOM");
}

#[test]
fn phase_wall_map_emits_only_nonzero_phases() {
    let mut map = PhaseWallMap::default();
    map.add(ExecutionPhase::PrefillChunk, 12_500);
    map.add(ExecutionPhase::DraftIngest, 80);
    map.add(ExecutionPhase::PrefillChunk, 500);
    let value = serde_json::to_value(map).unwrap();
    let object = value.as_object().unwrap();
    assert_eq!(object.len(), 2);
    assert_eq!(object["prefill_chunk"], 13_000);
    assert_eq!(object["draft_ingest"], 80);
}

#[test]
fn snapshot_capture_distinguishes_deferred_and_drain_sync() {
    let mut spans = StepSpansRecord::default();
    spans.record_snapshot_capture(42, SnapshotSyncMode::DeferToStepFence);
    assert_eq!(spans.snapshot_capture_us, 42);
    assert_eq!(spans.snapshot_capture_defer_us, 42);
    assert_eq!(spans.snapshot_capture_drain_us, 0);
    assert_eq!(
        spans.snapshot_sync,
        Some(SnapshotSyncMode::DeferToStepFence)
    );

    spans.record_snapshot_capture(108, SnapshotSyncMode::Drain);
    assert_eq!(spans.snapshot_capture_us, 150);
    assert_eq!(spans.snapshot_capture_defer_us, 42);
    assert_eq!(spans.snapshot_capture_drain_us, 108);
    assert_eq!(spans.snapshot_sync, Some(SnapshotSyncMode::Drain));
    assert_eq!(spans.total_us(), 150);

    let json = serde_json::to_value(spans).unwrap();
    assert_eq!(json["snapshot_sync"], "drain");
    assert_eq!(json["snapshot_capture_defer_us"], 42);
    assert_eq!(json["snapshot_capture_drain_us"], 108);
}

#[test]
fn chunk_profile_record_conserves_replay_and_chunk_attribution() {
    let ops = OpClassTotals::from_segments(&[
        TimedSegment {
            phase: TimedPhase::Prefill,
            graph: TimedGraph::Target,
            node: Some(0),
            op: OpClass::Projection,
            layer: Some(0),
            variant: None,
            start_ns: 0,
            duration_ns: 60_000_000,
        },
        TimedSegment {
            phase: TimedPhase::Prefill,
            graph: TimedGraph::Target,
            node: Some(1),
            op: OpClass::Attention,
            layer: Some(0),
            variant: None,
            start_ns: 60_000_000,
            duration_ns: 40_000_000,
        },
    ]);
    let mut chunk = ChunkProfileRecord {
        chunk_seq: 3,
        pos_start: 6_144,
        pos_end: 8_192,
        tokens: 2_048,
        boundary: 0,
        cold_prefix: true,
        ple_upload_us: 10,
        prefill_boundary_us: 101_000,
        prime_chunk_us: 0,
        ingest_chunk_us: 120,
        draft_ring_export_us: 30,
        draft_ingest_submit_us: 85,
        collect_chunk_rows_us: 5,
        ..ChunkProfileRecord::default()
    };
    chunk.apply_replay(PrefillReplayTiming {
        reset_us: 0,
        host_prep_us: 200,
        graph_submit_us: 150,
        chunk_device_us: 100_000,
        cuda_wait_us: 400,
        readback_d2h_us: 100,
        profile_report_us: 150,
        op_class_ns: ops,
    });
    assert_eq!(chunk.replay_subspans_us(), 101_000);
    assert_eq!(chunk.total_wall_us(), 101_135);
    let json = serde_json::to_value(chunk).unwrap();
    assert_eq!(json["chunk_seq"], 3);
    assert_eq!(json["pos_start"], 6_144);
    assert_eq!(json["pos_end"], 8_192);
    assert_eq!(json["tokens"], 2_048);
    assert_eq!(json["chunk_device_us"], 100_000);
    assert_eq!(json["op_class_ns"]["projection"], 60_000_000);
    assert_eq!(json["op_class_ns"]["attention"], 40_000_000);
}

#[test]
fn phase_scope_records_spans_and_chunks_only_while_bound() {
    assert!(!is_active());
    span(|s, us| s.slot_settle_grow_us += us + 1, || {});
    record_chunk(ChunkProfileRecord::default());

    let recorder = PhaseScope::recorder();
    {
        let _scope = PhaseScope::bind(Some(recorder.clone()), None);
        assert!(is_active());
        phase(ExecutionPhase::WorkerLoad, || {});
        span(|s, _| s.worker_load_us += 17, || {});
        record_snapshot_capture(25, SnapshotSyncMode::DeferToStepFence);
        record_chunk(ChunkProfileRecord {
            chunk_seq: 0,
            pos_start: 0,
            pos_end: 2_048,
            tokens: 2_048,
            cold_prefix: true,
            ..ChunkProfileRecord::default()
        });
    }
    assert!(!is_active());
    let summary = PhaseScope::take_recording(Some(recorder));
    assert_eq!(summary.spans.worker_load_us, 17);
    assert_eq!(summary.spans.snapshot_capture_defer_us, 25);
    assert_eq!(summary.chunks.len(), 1);
    assert_eq!(summary.chunks[0].tokens, 2_048);
}
