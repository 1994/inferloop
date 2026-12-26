//! A direct backend (no runner) whose reservation is busy while another state is live, the way
//! the CUDA pool decision answers `Wait` while a solo sequence holds its private program.
use super::{deadline, request, support};
use infer_core::{Error, ErrorCode, FinishReason, ModelId, RequestId, Result, StateId};
use infer_ir::{
    DeviceCapabilities, ExecutionProgram, ExecutionTask, ModelIr, PrecisionPlan, StepPlan,
    TaskOutput,
};
use infer_kernel_api::KernelRegistry;
use infer_runtime::{Engine, RuntimeConfig};
use infer_spi::BackendProvider;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Holds at most one state; a second reservation is refused for capacity until the first is
/// released. As on CUDA, releasing a state it never reserved is an error, and no resource command
/// is accepted while a submitted step's completion is unconsumed.
struct SoloBackend {
    inner: support::ProtocolBackend,
    live: usize,
    attempts: Arc<AtomicUsize>,
    busy: bool,
}
impl SoloBackend {
    fn idle(&self) -> Result<()> {
        if self.busy {
            return Err(Error::new(
                ErrorCode::Conflict,
                "completion must be consumed first",
            ));
        }
        Ok(())
    }
}
impl BackendProvider for SoloBackend {
    type Ticket = <support::ProtocolBackend as BackendProvider>::Ticket;
    fn identity(&self) -> &str {
        self.inner.identity()
    }
    fn capabilities(&self) -> DeviceCapabilities {
        self.inner.capabilities()
    }
    fn formats(&self) -> infer_ir::BackendFormats {
        self.inner.formats()
    }
    fn validate_program(&self, model: &ModelIr, program: &ExecutionProgram) -> Result<()> {
        self.inner.validate_program(model, program)
    }
    fn execution_graph(&self, model: &ModelIr) -> Result<infer_ir::DataflowGraph> {
        self.inner.execution_graph(model)
    }
    fn reserve_state(
        &mut self,
        state: StateId,
        request: infer_spi::StateReservation<'_>,
    ) -> Result<()> {
        self.idle()?;
        self.attempts.fetch_add(1, Ordering::AcqRel);
        if self.live > 0 {
            return Err(Error::new(
                ErrorCode::Capacity,
                "concurrent request waits for the solo state",
            ));
        }
        self.inner.reserve_state(state, request)?;
        self.live += 1;
        Ok(())
    }
    fn reset_state(&mut self, state: StateId) -> Result<()> {
        self.inner.reset_state(state)
    }
    fn release_state(&mut self, state: StateId) -> Result<()> {
        self.idle()?;
        self.inner.release_state(state)?;
        self.live -= 1;
        Ok(())
    }
    fn submit(
        &mut self,
        program: &ExecutionProgram,
        step: &Arc<StepPlan>,
        tasks: &[ExecutionTask],
    ) -> Result<Self::Ticket> {
        self.idle()?;
        let ticket = self.inner.submit(program, step, tasks)?;
        self.busy = true;
        Ok(ticket)
    }
    fn poll(&mut self, ticket: &mut Self::Ticket) -> Result<Option<Vec<TaskOutput>>> {
        let outputs = self.inner.poll(ticket)?;
        if outputs.is_some() {
            self.busy = false;
        }
        Ok(outputs)
    }
}

fn engine() -> Result<(Engine<SoloBackend>, Arc<AtomicUsize>)> {
    let ir = support::model(ModelId::ONE);
    let attempts = Arc::new(AtomicUsize::new(0));
    let backend = SoloBackend {
        inner: support::ProtocolBackend::new(16, 8, &ir)?,
        live: 0,
        attempts: attempts.clone(),
        busy: false,
    };
    let mut registry = KernelRegistry::default();
    registry.register(&support::DeclaredKernels)?;
    let engine = Engine::new(
        backend,
        ir,
        PrecisionPlan::f32(),
        &registry,
        RuntimeConfig {
            max_num_seqs: 2,
            ..RuntimeConfig::default()
        },
    )?;
    Ok((engine, attempts))
}

fn run_to_idle(engine: &mut Engine<SoloBackend>) -> Result<()> {
    let limit = Instant::now() + Duration::from_secs(3);
    while !engine.is_idle() {
        engine.tick(engine.now_us() + 1)?;
        deadline(limit)?;
    }
    engine.check_invariants()
}

fn reason(engine: &Engine<SoloBackend>, id: u64) -> Result<FinishReason> {
    engine
        .request(RequestId::new(id)?)?
        .completed
        .as_ref()
        .map(|done| done.reason.clone())
        .ok_or_else(|| Error::invariant("request did not complete"))
}

#[test]
fn a_busy_reservation_waits_for_the_live_state_instead_of_failing() -> Result<()> {
    let (mut engine, attempts) = engine()?;
    engine.submit(request(1)?)?;
    engine.submit(request(2)?)?;
    run_to_idle(&mut engine)?;
    for id in [1, 2] {
        assert_eq!(reason(&engine, id)?, FinishReason::Length);
        assert_eq!(engine.request(RequestId::new(id)?)?.generated.len(), 2);
    }
    assert!(
        attempts.load(Ordering::Acquire) >= 3,
        "the second reservation is retried after the first state drains"
    );
    Ok(())
}

#[test]
fn a_waiting_reservation_cancels_without_releasing_state_the_backend_never_held() -> Result<()> {
    let (mut engine, _) = engine()?;
    engine.submit(request(1)?)?;
    engine.submit(request(2)?)?;
    engine.cancel(RequestId::new(2)?)?;
    run_to_idle(&mut engine)?;
    assert_eq!(reason(&engine, 1)?, FinishReason::Length);
    assert_eq!(reason(&engine, 2)?, FinishReason::Cancelled);
    Ok(())
}
