use super::super::device_timer::*;
use crate::device::ColdPath;
use crate::device::CudaDevice;
use infer_core::{Error, Result};
use infer_ir::DeviceTimingConfig;
use infer_ir::DeviceTimingMode;
use infer_ir::TimedPhase::{Commit, Decode, Draft, Other, Verify};
use infer_ir::{IdleCause, OpClass, TimedGraph, TimedSegment};

#[test]
fn intra_step_idle_attributes_only_other_intervals() {
    let marks = [
        (0, Other, [0, 0, 0, 0]),
        (100, Draft, [0, 0, 40, 0]),
        (500, Other, [99, 99, 99, 99]),
        (700, Verify, [10, 20, 0, 150]),
        (1_200, Other, [0, 0, 0, 500]),
        (1_300, Other, [0, 0, 0, 100]),
    ];
    let idle = intra_step_idle(&marks);
    assert_eq!(idle.total_ns, 400);
    assert_eq!(idle.by_cause(IdleCause::InputPreparation), 40);
    assert_eq!(idle.by_cause(IdleCause::Transfer), 10);
    assert_eq!(idle.by_cause(IdleCause::Memory), 20);
    assert_eq!(idle.by_cause(IdleCause::Completion), 250);
    assert_eq!(idle.unattributed_ns(), 80);
}

#[test]
fn unsampled_timer_ignores_recorded_segments() -> Result<()> {
    let mut timer = DeviceTimer::new(DeviceTimingConfig {
        mode: DeviceTimingMode::Node,
        sample_every: 1,
    });
    timer.record_segments([TimedSegment {
        phase: Decode,
        graph: TimedGraph::Target,
        node: Some(0),
        op: OpClass::Projection,
        layer: Some(0),
        variant: Some(0),
        start_ns: 0,
        duration_ns: 500,
    }]);
    assert!(timer.sample()?.is_none());
    Ok(())
}

#[test]
fn each_stretch_belongs_to_the_phase_that_owned_its_start() {
    let marks = [
        (0, Other),
        (10, Draft),
        (40, Verify),
        (40, Verify),
        (90, Draft),
        (95, Other),
        (95, Other),
    ];
    let spans: Vec<_> = intervals(&marks)
        .iter()
        .map(|i| (i.phase, i.start_ns, i.duration_ns))
        .collect();
    assert_eq!(
        spans,
        [
            (Other, 0, 10),
            (Draft, 10, 30),
            (Verify, 40, 50),
            (Draft, 90, 5)
        ]
    );
}

#[test]
fn a_nested_return_to_the_same_phase_merges_into_one_interval() {
    let spans = intervals(&[(0, Decode), (5, Decode), (9, Other), (12, Other)]);
    assert_eq!(spans.len(), 2);
    assert_eq!((spans[0].phase, spans[0].duration_ns), (Decode, 9));
    assert_eq!(spans.iter().map(|i| i.duration_ns).sum::<u64>(), 12);
}

#[test]
fn verify_completion_and_draft_ingest_attribute_separately() {
    let marks = [
        (0, Verify, [0, 0, 0, 0]),
        (24_000_000, Other, [0, 0, 0, 0]),
        (24_600_000, Commit, [0, 0, 0, 600_000]),
        (24_700_000, Draft, [0, 0, 0, 0]),
        (24_806_000, Other, [0, 0, 0, 0]),
    ];
    let idle = intra_step_idle(&marks);
    assert_eq!(idle.total_ns, 600_000);
    assert_eq!(idle.by_cause(IdleCause::Completion), 600_000);
    assert_eq!(idle.unattributed_ns(), 0);
    let phase_marks: Vec<_> = marks.iter().map(|&(at, phase, _)| (at, phase)).collect();
    let spans = intervals(&phase_marks);
    assert_eq!(spans.len(), 4);
    assert_eq!((spans[0].phase, spans[0].duration_ns), (Verify, 24_000_000));
    assert_eq!((spans[1].phase, spans[1].duration_ns), (Other, 600_000));
    assert_eq!((spans[2].phase, spans[2].duration_ns), (Commit, 100_000));
    assert_eq!((spans[3].phase, spans[3].duration_ns), (Draft, 106_000));
}

#[test]
fn readings_convert_to_nanoseconds_and_clamp_negative() {
    assert_eq!(nanos(1.5).unwrap(), 1_500_000);
    assert_eq!(nanos(-1.0).unwrap(), 0);
}

#[test]
fn timer_preserves_configured_sampling_cadence() {
    let default_timer = DeviceTimer::new(DeviceTimingConfig::default());
    assert_eq!(default_timer.config().mode, DeviceTimingMode::Graph);
    assert_eq!(default_timer.config().sample_every, 16);
    let every_step = DeviceTimer::new(DeviceTimingConfig {
        mode: DeviceTimingMode::Node,
        sample_every: 1,
    });
    assert_eq!(every_step.config().mode, DeviceTimingMode::Node);
    assert_eq!(every_step.config().sample_every, 1);
}

#[test]
#[ignore = "cuda-device: requires CUDA"]
fn sampled_steps_cover_nested_phases_and_unsampled_steps_record_nothing() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let mut timer = DeviceTimer::new(DeviceTimingConfig {
        mode: DeviceTimingMode::Graph,
        sample_every: 2,
    });
    for step in 0..2 {
        let mark = timer.begin_step(&device, 3)?;
        assert_eq!(mark.execution, step);
        assert_eq!(mark.sampled, step == 0);
        timer.enter(&device, Verify)?;
        timer.enter(&device, Draft)?;
        timer.record_segments([TimedSegment {
            phase: Draft,
            graph: TimedGraph::Draft,
            node: Some(1),
            op: OpClass::Projection,
            layer: Some(0),
            variant: Some(0),
            start_ns: 0,
            duration_ns: 420,
        }]);
        timer.exit(&device)?;
        timer.exit(&device)?;
        timer.end_step(&device)?;
        device.synchronize(ColdPath::for_test())?;
        let sample = timer.sample()?;
        if step == 1 {
            assert!(sample.is_none());
            continue;
        }
        let sample = sample.ok_or_else(|| Error::invariant("first step is sampled"))?;
        assert_eq!(sample.rows, 3);
        assert_eq!(sample.segments.len(), 1);
        assert_eq!(sample.segments[0].duration_ns, 420);
        let mut end = 0;
        for interval in &sample.intervals {
            assert_eq!(interval.start_ns, end);
            end = interval.end_ns();
        }
        assert_eq!(end, sample.total_ns());
    }
    Ok(())
}
