//! Host and driver-level tests for the CUDA graph capture sequence recorder.
use super::super::driver::trace::{
    CaptureDiff, CaptureTrace, RecordedArg, begin_graph, enter_typed_launch, is_active,
    is_capturing_stream, record, record_foreign, record_memcpy, record_raw_launch,
    record_typed_launch, suspend,
};
use super::super::runtime::{Argument, Device, LaunchSpec};
use crate::contract::recording::ForeignTrace;
use infer_core::{Error, Result};
use std::assert_matches;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

const STREAM_A: usize = 0x1000;
const STREAM_B: usize = 0x2000;

fn simulate_fused_graph(
    stream: usize,
    include_fused_norm_rope: bool,
    ptr_non_null: bool,
) -> Result<()> {
    let guard = begin_graph(stream).ok_or_else(|| Error::invariant("recorder inactive"))?;
    if include_fused_norm_rope {
        record_typed_launch(
            stream,
            "core_rms_norm_rope_bf16",
            (32, 1, 1),
            (256, 1, 1),
            0,
            false,
            vec![
                RecordedArg::Address {
                    non_null: ptr_non_null,
                },
                RecordedArg::Address { non_null: true },
                RecordedArg::I32(32),
                RecordedArg::I32(128),
                RecordedArg::F32Bits(1e-6_f32.to_bits()),
            ],
        );
    } else {
        record_typed_launch(
            stream,
            "core_rms_norm_bf16",
            (32, 1, 1),
            (256, 1, 1),
            0,
            false,
            vec![
                RecordedArg::Address {
                    non_null: ptr_non_null,
                },
                RecordedArg::I32(32),
                RecordedArg::I32(128),
                RecordedArg::F32Bits(1e-6_f32.to_bits()),
            ],
        );
        record_typed_launch(
            stream,
            "core_rope_bf16",
            (32, 1, 1),
            (256, 1, 1),
            0,
            false,
            vec![
                RecordedArg::Address { non_null: true },
                RecordedArg::I32(32),
                RecordedArg::I32(128),
            ],
        );
    }
    record_foreign(
        stream as *mut c_void,
        ForeignTrace {
            name: "cublas::gemm_bf16",
            scalars: vec![32, 2048, 2048, 14, 0],
        },
    );
    record_memcpy(stream, 8192);
    guard.commit();
    Ok(())
}

fn record_single(emit: impl FnOnce(usize)) -> Result<CaptureTrace> {
    let (res, trace) = record(|| -> Result<()> {
        let guard = begin_graph(STREAM_A).ok_or_else(|| Error::invariant("recorder inactive"))?;
        emit(STREAM_A);
        guard.commit();
        Ok(())
    });
    res?;
    Ok(trace)
}

#[test]
fn capture_trace_is_inactive_by_default_and_deterministic_across_streams() -> Result<()> {
    assert!(!is_active());
    assert!(!is_capturing_stream(STREAM_A));

    let (res_a, first) = record(|| -> Result<()> {
        assert!(is_active());
        simulate_fused_graph(STREAM_A, true, true)
    });
    res_a?;
    let (res_b, second) = record(|| simulate_fused_graph(STREAM_B, true, true));
    res_b?;

    assert!(!is_active());
    assert_eq!(first.len(), 1);
    assert_eq!(first.total_launches(), 3);
    assert_eq!(first, second);
    assert_eq!(first.digests(), second.digests());
    assert_eq!(first.combined_digest(), second.combined_digest());
    assert_eq!(first.combined_digest_hex().len(), 64);
    assert!(first.diff(&second).is_none());
    assert!(first.summary().contains("graph#0: launches=3 digest="));
    Ok(())
}

#[test]
fn removing_a_fused_kernel_changes_the_digest() -> Result<()> {
    let (res_fused, fused) = record(|| simulate_fused_graph(STREAM_A, true, true));
    res_fused?;
    let (res_unfused, unfused) = record(|| simulate_fused_graph(STREAM_A, false, true));
    res_unfused?;

    assert_ne!(fused.combined_digest(), unfused.combined_digest());
    assert_ne!(fused.digests(), unfused.digests());
    assert_matches!(
        fused.diff(&unfused),
        Some(CaptureDiff::LaunchMismatch {
            graph: 0,
            launch: 0,
            ..
        })
    );

    // Null vs non-null device pointer (e.g. optional residual fusion) changes the digest.
    let (res_null, null_ptr) = record(|| simulate_fused_graph(STREAM_A, true, false));
    res_null?;
    assert_ne!(fused.combined_digest(), null_ptr.combined_digest());
    Ok(())
}

fn scalar_variant_traces() -> Result<Vec<CaptureTrace>> {
    let kernel = |grid, block, smem, dep, arg| {
        record_single(move |s| {
            record_typed_launch(s, "k", grid, block, smem, dep, vec![arg]);
        })
    };
    let foreign = |m| {
        record_single(move |s| {
            record_foreign(
                s as *mut c_void,
                ForeignTrace {
                    name: "cublas::gemm_bf16",
                    scalars: vec![m, 64, 64, 14, 0],
                },
            );
        })
    };
    Ok(vec![
        kernel((2, 1, 1), (32, 1, 1), 0, false, RecordedArg::U32(7))?,
        kernel((4, 1, 1), (32, 1, 1), 0, false, RecordedArg::U32(7))?,
        kernel((2, 1, 1), (64, 1, 1), 0, false, RecordedArg::U32(7))?,
        kernel((2, 1, 1), (32, 1, 1), 4096, false, RecordedArg::U32(7))?,
        kernel((2, 1, 1), (32, 1, 1), 0, true, RecordedArg::U32(7))?,
        kernel((2, 1, 1), (32, 1, 1), 0, false, RecordedArg::U32(8))?,
        kernel(
            (2, 1, 1),
            (32, 1, 1),
            0,
            false,
            RecordedArg::StructBytes(64),
        )?,
        kernel(
            (2, 1, 1),
            (32, 1, 1),
            0,
            false,
            RecordedArg::StructBytes(128),
        )?,
        record_single(|s| record_memcpy(s, 1024))?,
        record_single(|s| record_memcpy(s, 2048))?,
        foreign(16)?,
        foreign(32)?,
    ])
}

#[test]
fn changing_geometry_scalars_memcpy_or_foreign_args_changes_the_digest() -> Result<()> {
    let variants = scalar_variant_traces()?;
    for i in 0..variants.len() {
        for j in (i + 1)..variants.len() {
            assert_ne!(
                variants[i].combined_digest(),
                variants[j].combined_digest(),
                "variant {i} and variant {j} collided"
            );
        }
    }
    Ok(())
}

#[test]
fn failed_captures_suspend_typed_dedup_and_panics_leave_clean_state() -> Result<()> {
    let (res, trace) = record(|| -> Result<()> {
        // Uncommitted (failed) capture must be discarded.
        {
            let _failed = begin_graph(STREAM_A).ok_or_else(|| Error::invariant("inactive"))?;
            record_memcpy(STREAM_A, 512);
        }

        // Suspended warmup probe must be omitted.
        suspend(|| {
            assert!(!is_active());
            assert!(begin_graph(STREAM_A).is_none());
        });
        assert!(is_active());

        // Typed launch guard suppresses raw fallback while still allowing direct raw launches.
        let guard = begin_graph(STREAM_A).ok_or_else(|| Error::invariant("inactive"))?;
        {
            let _typed = enter_typed_launch();
            record_raw_launch(STREAM_A, "ignored_raw", (1, 1, 1), (32, 1, 1), 0, false, 2);
        }
        record_typed_launch(
            STREAM_A,
            "typed_kernel",
            (1, 1, 1),
            (32, 1, 1),
            0,
            false,
            vec![RecordedArg::U32(42)],
        );
        record_raw_launch(STREAM_A, "direct_raw", (2, 1, 1), (64, 1, 1), 0, false, 1);
        guard.commit();
        Ok(())
    });
    res?;

    assert!(!is_active());
    assert_eq!(trace.len(), 1);
    let launches = trace.graphs()[0].launches();
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[0].kernel, "typed_kernel");
    assert_eq!(launches[0].args, vec![RecordedArg::U32(42)]);
    assert_eq!(launches[1].kernel, "direct_raw");
    assert_eq!(launches[1].args, vec![RecordedArg::Opaque]);

    // Unwinding inside `record` restores `ACTIVE` to false cleanly.
    let unwound = catch_unwind(AssertUnwindSafe(|| {
        let _ = record(|| {
            let _guard = begin_graph(STREAM_A);
            assert_eq!(0_usize, 1, "intentional unwind test");
        });
    }));
    assert!(unwound.is_err());
    assert!(!is_active());
    assert!(!is_capturing_stream(STREAM_A));
    Ok(())
}

const FILL_PTX: &str = r"
.version 7.0
.target sm_52
.address_size 64
.visible .entry fill_trace(.param .u64 out, .param .u32 value)
{
    .reg .b32 %r<3>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r1, [value];
    cvta.to.global.u64 %rd2, %rd1;
    mov.u32 %r2, %tid.x;
    mul.wide.u32 %rd3, %r2, 4;
    add.s64 %rd2, %rd2, %rd3;
    st.global.u32 [%rd2], %r1;
    ret;
}
";

#[test]
#[ignore = "cuda-device: requires a CUDA device"]
fn driver_capture_digest_ignores_device_addresses_and_detects_scalar_changes() -> Result<()> {
    let (device, _) = Device::open(0)?;
    let function = Arc::new(device.load_ptx(FILL_PTX)?.function("fill_trace")?);
    let out_a = device.zeros::<u32>(32)?;
    let out_b = device.zeros::<u32>(32)?;
    let copy_a = device.zeros::<u32>(32)?;
    let copy_b = device.zeros::<u32>(32)?;
    assert_ne!(out_a.buffer().address(), out_b.buffer().address());

    let (graph_a, trace_a) = record(|| {
        device.capture(|recording| {
            LaunchSpec::grid_1d(
                Arc::clone(&function),
                1,
                32,
                vec![Argument::buffer(out_a.buffer()), Argument::U32(7)],
            )
            .record(recording, Vec::new())?;
            recording.copy(copy_a.operand(), out_a.operand())
        })
    });
    let _graph_a = graph_a?;

    let (graph_b, trace_b) = record(|| {
        device.capture(|recording| {
            LaunchSpec::grid_1d(
                Arc::clone(&function),
                1,
                32,
                vec![Argument::buffer(out_b.buffer()), Argument::U32(7)],
            )
            .record(recording, Vec::new())?;
            recording.copy(copy_b.operand(), out_b.operand())
        })
    });
    let _graph_b = graph_b?;

    // Different device addresses, identical sequence => identical digest.
    assert_eq!(trace_a.len(), 1);
    assert_eq!(trace_a.total_launches(), 2);
    assert_eq!(trace_a.digests(), trace_b.digests());
    assert_eq!(trace_a.combined_digest(), trace_b.combined_digest());

    // Changing the scalar arg changes the digest.
    let (graph_c, trace_c) = record(|| {
        device.capture(|recording| {
            LaunchSpec::grid_1d(
                Arc::clone(&function),
                1,
                32,
                vec![Argument::buffer(out_a.buffer()), Argument::U32(9)],
            )
            .record(recording, Vec::new())?;
            recording.copy(copy_a.operand(), out_a.operand())
        })
    });
    let _graph_c = graph_c?;
    assert_ne!(trace_a.combined_digest(), trace_c.combined_digest());
    assert_matches!(
        trace_a.diff(&trace_c),
        Some(CaptureDiff::LaunchMismatch {
            graph: 0,
            launch: 0,
            ..
        })
    );
    Ok(())
}
