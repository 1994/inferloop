//! Actual-weight, complete-code `SwiGLU` tile search with reverse confirmation.
mod capture;
mod evidence;
use super::{
    GemmConfig, GemmTrial, MeasurementOrder, ResidentGemmKey, ResidentTuningSession, Verification,
    WeightKey, measure_cold_warm, require_release_jit,
};
use crate::device::CudaDevice;
use crate::mlp::ProjectionWeight;
use crate::tuning::engine::{FamilyMemo, ResolutionSource, TunableFamily, TuningEngine};
use crate::tuning::hardware::{FAMILY_NVFP4, HardwareContext};
use crate::tuning::projection_budget::{ProjectionKind, ProjectionShape};
use crate::tuning::search::{self, Record};
use crate::tuning::tiles::rank_tiles_for_hardware;
pub use capture::record;
use capture::{Captured, key, verify};
pub use evidence::Entry;
pub use evidence::{baseline, compatible};
use evidence::{candidates, protocol, valid};
use infer_core::{Error, Result};
#[cfg(test)]
use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// Name of this family's records in the tuning table.
pub const FAMILY: &str = "resident_swiglu";
/// Exact immutable operands and scalar values bound to one prompt geometry.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Binding {
    weights: [WeightKey; 2],
    down_scale: u32,
    shape: ProjectionShape,
}
impl Binding {
    #[cfg(test)]
    pub const fn shape(&self) -> ProjectionShape {
        self.shape
    }
    pub fn new(
        weights: (&ProjectionWeight, &ProjectionWeight),
        scales: (f32, f32),
        shape: ProjectionShape,
    ) -> Result<Self> {
        Ok(Self {
            weights: [
                WeightKey::new(weights.0, scales.0)?,
                WeightKey::new(weights.1, scales.0)?,
            ],
            down_scale: scales.1.to_bits(),
            shape,
        })
    }
}
/// One independent confirmation plus a baseline confirmation if a candidate is rejected.
const CONFIRMATIONS: usize = 2;
pub fn search_trials(shape: ProjectionShape) -> usize {
    candidates(shape).count().saturating_sub(1) + CONFIRMATIONS
}
fn memo() -> &'static FamilyMemo<ResidentGemmKey, GemmConfig> {
    static MEMO: FamilyMemo<ResidentGemmKey, GemmConfig> = FamilyMemo::new("SwiGLU cache poisoned");
    &MEMO
}
type Proofs = Mutex<BTreeMap<(ResidentGemmKey, Binding, GemmConfig), [Verification; 2]>>;
fn proofs() -> &'static Proofs {
    static PROOFS: OnceLock<Proofs> = OnceLock::new();
    PROOFS.get_or_init(|| Mutex::new(BTreeMap::new()))
}
fn alive(proof: &[Verification; 2]) -> bool {
    proof
        .iter()
        .all(|p| p.codes.is_live() && p.scales.is_live())
}
fn weak(weight: &ProjectionWeight, accepted: bool) -> Result<Verification> {
    let ProjectionWeight::Fp4(codes, scales, _) = weight else {
        return Err(Error::invalid("SwiGLU verification weight"));
    };
    Ok(Verification {
        codes: codes.watch(),
        scales: scales.watch(),
        accepted,
    })
}
fn verified(
    device: &CudaDevice,
    weights: (&ProjectionWeight, &ProjectionWeight),
    scales: (f32, f32),
    key: &ResidentGemmKey,
    config: GemmConfig,
) -> Result<GemmConfig> {
    if config == baseline() {
        return Ok(config);
    }
    let shape = [key.m, key.n, key.k];
    let binding = (key.clone(), Binding::new(weights, scales, shape)?, config);
    let accepted = proofs()
        .lock()
        .map_err(|_| Error::invariant("SwiGLU proof cache poisoned"))?
        .get(&binding)
        .filter(|proof| alive(proof))
        .map(|proof| proof[0].accepted);
    if let Some(accepted) = accepted {
        return Ok(if accepted { config } else { baseline() });
    }
    let base = Captured::new(device, weights, scales, shape, baseline())?;
    let candidate = Captured::new(device, weights, scales, shape, config)?;
    base.run(device)?;
    let expected = base.bytes(device)?;
    candidate.run(device)?;
    let accepted = verify(&candidate.bytes(device)?, &expected).is_ok();
    if !accepted {
        tracing::warn!(target: "infer::tuning", ?shape, ?config,
            "SwiGLU cached tile rejected by complete real-weight code/scale proof");
    }
    let mut proofs = proofs()
        .lock()
        .map_err(|_| Error::invariant("SwiGLU proof cache poisoned"))?;
    proofs.retain(|_, proof| alive(proof));
    proofs.insert(
        binding,
        [weak(weights.0, accepted)?, weak(weights.1, accepted)?],
    );
    drop(proofs);
    Ok(if accepted { config } else { baseline() })
}
pub fn select(
    device: &CudaDevice,
    weights: (&ProjectionWeight, &ProjectionWeight),
    scales: (f32, f32),
    shape: ProjectionShape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> GemmConfig {
    match resolve(device, weights, scales, shape, autotune, session) {
        Ok(config) => config,
        Err(error) => {
            tracing::warn!(target: "infer::tuning", ?shape, %error,
                "fused SwiGLU conservative tile fallback");
            baseline()
        }
    }
}
struct SwigluFamily<'a> {
    device: &'a CudaDevice,
    weights: (&'a ProjectionWeight, &'a ProjectionWeight),
    scales: (f32, f32),
    shape: ProjectionShape,
    session: &'a ResidentTuningSession,
}

impl TunableFamily for SwigluFamily<'_> {
    type Key = ResidentGemmKey;
    type Choice = GemmConfig;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn compatibility_family(&self) -> Option<&'static str> {
        Some(FAMILY_NVFP4)
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.driver_build.as_ref().is_some_and(|s| !s.is_empty())
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        baseline()
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        valid(record)
    }

    fn prioritize_candidates(
        &self,
        hw: &HardwareContext,
        candidates: Vec<Self::Choice>,
    ) -> Vec<Self::Choice> {
        let mut tiles: Vec<[usize; 2]> = candidates.iter().map(|c| c.tile()).collect();
        rank_tiles_for_hardware(&mut tiles, self.shape[0], self.shape[1], hw);
        let mut ordered = Vec::with_capacity(candidates.len());
        for tile in tiles {
            for &candidate in &candidates {
                if candidate.tile() == tile && !ordered.contains(&candidate) {
                    ordered.push(candidate);
                }
            }
        }
        ordered
    }

    fn permits_search(&self) -> bool {
        true
    }

    fn measure(
        &mut self,
        hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune_with_hw(
            self.device,
            self.weights,
            self.scales,
            key,
            self.session,
            Some(hw),
        )
    }
}

fn resolve(
    device: &CudaDevice,
    weights: (&ProjectionWeight, &ProjectionWeight),
    scales: (f32, f32),
    shape: ProjectionShape,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<GemmConfig> {
    if !compatible(baseline(), shape) {
        return Err(Error::invalid("SwiGLU fusion geometry"));
    }
    let hw = HardwareContext::for_device(device)?;
    let key = key(device, shape)?;
    let mut family = SwigluFamily {
        device,
        weights,
        scales,
        shape,
        session,
    };
    let outcome = TuningEngine::new(&hw, session.store().clone(), autotune).resolve(
        &mut family,
        key.clone(),
        Some(memo()),
    )?;
    if matches!(outcome.source, ResolutionSource::HardwareDefault) {
        return Ok(outcome.choice);
    }
    let config = verified(device, weights, scales, &key, outcome.choice)?;
    session.complete_projection(ProjectionKind::Swiglu, shape)?;
    tracing::debug!(target: "infer::tuning", ?shape, ?config, ?outcome.source, "fused SwiGLU tile selected");
    Ok(config)
}
struct Search<'a> {
    device: &'a CudaDevice,
    weights: (&'a ProjectionWeight, &'a ProjectionWeight),
    scales: (f32, f32),
    shape: ProjectionShape,
    base: &'a Captured,
    expected: &'a (Vec<u8>, Vec<u8>),
}
impl Search<'_> {
    fn trial(&self, config: GemmConfig, order: MeasurementOrder) -> Result<GemmTrial> {
        let candidate = Captured::new(self.device, self.weights, self.scales, self.shape, config)?;
        candidate.run(self.device)?;
        verify(&candidate.bytes(self.device)?, self.expected)?;
        let measured = measure_cold_warm(
            self.device,
            &self.base.graph,
            &candidate.graph,
            config,
            order,
        )?;
        verify(&candidate.bytes(self.device)?, self.expected)?;
        self.check_baseline()?;
        Ok(measured)
    }
    fn check_baseline(&self) -> Result<()> {
        self.base.run(self.device)?;
        verify(&self.base.bytes(self.device)?, self.expected)
    }
}
fn tune_with_hw(
    device: &CudaDevice,
    weights: (&ProjectionWeight, &ProjectionWeight),
    scales: (f32, f32),
    key: ResidentGemmKey,
    session: &ResidentTuningSession,
    hw: Option<&HardwareContext>,
) -> Result<Option<Entry>> {
    let shape = [key.m, key.n, key.k];
    session.plan_projection(ProjectionKind::Swiglu, shape, search_trials(shape))?;
    let _search = session.projection_search()?;
    if session.exhausted(&key) {
        return Ok(None);
    }
    require_release_jit("SwiGLU")?;
    let base = Captured::new(device, weights, scales, shape, baseline())?;
    base.run(device)?;
    let expected = base.bytes(device)?;
    verify(&expected, &expected)?;
    let search = Search {
        device,
        weights,
        scales,
        shape,
        base: &base,
        expected: &expected,
    };
    let mut proto = protocol(shape);
    if let Some(hw) = hw {
        let mut tiles: Vec<[usize; 2]> = proto.candidates.iter().map(|c| c.tile()).collect();
        rank_tiles_for_hardware(&mut tiles, shape[0], shape[1], hw);
        let mut ranked = Vec::with_capacity(proto.candidates.len());
        for tile in tiles {
            for &candidate in &proto.candidates {
                if candidate.tile() == tile && !ranked.contains(&candidate) {
                    ranked.push(candidate);
                }
            }
        }
        proto.candidates = ranked;
    }
    let Some(evidence) = search::run(
        &proto,
        || !session.exhausted(&key),
        |config, order| search.trial(config, order),
        |config, error| {
            tracing::warn!(target: "infer::tuning", ?shape, ?config, %error,
                "fused SwiGLU candidate rejected; baseline rechecked");
            search.check_baseline()
        },
    )?
    else {
        return Ok(None);
    };
    let entry = Record { key, evidence };
    if !valid(&entry) {
        return Err(Error::invariant("incomplete SwiGLU tuning evidence"));
    }
    Ok(Some(entry))
}

#[cfg(test)]
std::thread_local! {
    static BASELINE_ONLY: Cell<bool> = const { Cell::new(false) };
    static CAPTURES: Cell<(usize,usize)> = const { Cell::new((0,0)) };
}
#[cfg(test)]
pub fn capture_counts() -> (usize, usize) {
    CAPTURES.with(Cell::get)
}
#[cfg(test)]
pub fn recorded_config(config: GemmConfig) -> GemmConfig {
    let baseline_only = BASELINE_ONLY.with(Cell::get);
    CAPTURES.with(|count| {
        let (tuned, reference) = count.get();
        count.set(if baseline_only {
            (tuned, reference + 1)
        } else {
            (tuned + 1, reference)
        });
    });
    if baseline_only { baseline() } else { config }
}
#[cfg(test)]
pub fn with_baseline<T>(run: impl FnOnce() -> T) -> T {
    struct Restore(bool);
    impl Drop for Restore {
        fn drop(&mut self) {
            BASELINE_ONLY.with(|enabled| enabled.set(self.0));
        }
    }
    let _restore = Restore(BASELINE_ONLY.with(|enabled| enabled.replace(true)));
    run()
}

#[cfg(test)]
mod tests;
