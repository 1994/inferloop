//! Exact integer greedy reductions: per-device geometry search with independent confirmation.
use super::engine::{FamilyMemo, TunableFamily, TuningEngine};
use super::hardware::HardwareContext;
use super::measure::{MIN_REPS, measure_cold_warm, require_release_jit};
use super::resident_gemm::{MeasurementOrder, ResidentTuningSession};
use super::search::{self, Evidence, FormerTrial, Protocol, Record};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, Graph};
use crate::resident::greedy::{Greedy, TILE_SEARCH};
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
};

pub(super) const BASELINE_TILE: usize = TILE_SEARCH[0];
const SCHEMA: &str = "f32-total-cmp:lowest-index:all-finite:two-stage-u32-bounded-offset-v3";
const SAMPLE_PERIOD: usize = 257;
const SAMPLE_CENTER: i16 = 128;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct Key {
    pub hardware: String,
    pub driver_version: u32,
    pub driver_build: Option<String>,
    pub kernel_fingerprint: String,
    pub rows: usize,
    pub vocabulary: usize,
}
/// The family's records in the shared table section.
pub const FAMILY: &str = "greedy";
/// A reduction tile measured against the baseline tile.
pub type Trial = search::Trial<usize>;
pub type Entry = Record<Key, usize>;
/// Every searched tile against the first.
pub(super) fn protocol() -> Protocol<usize> {
    Protocol {
        baseline: BASELINE_TILE,
        candidates: TILE_SEARCH[1..].to_vec(),
    }
}
impl Entry {
    pub(super) fn valid(&self) -> bool {
        self.evidence.sampled(MIN_REPS)
            && self
                .evidence
                .valid(&protocol(), |tile| TILE_SEARCH.contains(&tile))
    }
}
fn memo() -> &'static FamilyMemo<Key, Entry> {
    static MEMO: FamilyMemo<Key, Entry> = FamilyMemo::new("greedy tuning cache poisoned");
    &MEMO
}

#[derive(Deserialize)]
struct LegacyTrial {
    tile: usize,
    #[serde(flatten)]
    trial: FormerTrial,
}
#[derive(Deserialize)]
struct LegacyEntry {
    key: Key,
    selected: usize,
    search: Vec<LegacyTrial>,
    confirmation: LegacyTrial,
}

/// A record from the family's former table section in the shared form; one that does not
/// convert stays as stored. Every former trial matched the reference tokens, and its search
/// kept no rejections.
pub(super) fn legacy(stored: Value) -> Value {
    convert(&stored).unwrap_or(stored)
}

fn convert(stored: &Value) -> Option<Value> {
    let legacy = LegacyEntry::deserialize(stored).ok()?;
    let trial = |legacy: LegacyTrial| legacy.trial.into_trial(legacy.tile);
    let entry = Entry {
        key: legacy.key,
        evidence: Evidence {
            selected: legacy.selected,
            exact_candidates_verified: true,
            trials: legacy
                .search
                .into_iter()
                .map(trial)
                .collect::<Option<_>>()?,
            rejected: None,
            confirmation: trial(legacy.confirmation)?,
            max_error: None,
        },
    };
    serde_json::to_value(entry).ok()
}
/// Kernel code, compiler options and driver identity are immutable in a live context.
/// Keep the full identity; only its repeated construction is memoized, not validation.
pub(super) fn key(device: &CudaDevice, rows: usize, vocabulary: usize) -> Result<Key> {
    type Identity = (usize, usize, usize, usize);
    type Identities = Mutex<BTreeMap<Identity, Key>>;
    static KEYS: OnceLock<Identities> = OnceLock::new();
    let keys = KEYS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let identity = (
        device.ordinal(),
        device.tile().stream_id(),
        rows,
        vocabulary,
    );
    let cached = keys
        .lock()
        .map_err(|_| Error::invariant("greedy identity cache poisoned"))?
        .get(&identity)
        .cloned();
    if let Some(key) = cached {
        return Ok(key);
    }
    let key = build_key(device, rows, vocabulary)?;
    keys.lock()
        .map_err(|_| Error::invariant("greedy identity cache poisoned"))?
        .insert(identity, key.clone());
    Ok(key)
}

fn build_key(device: &CudaDevice, rows: usize, vocabulary: usize) -> Result<Key> {
    let hw = HardwareContext::for_device(device)?;
    let mut identities = Vec::new();
    for tile in TILE_SEARCH {
        let greedy = Greedy::new(device, rows, vocabulary, tile)?;
        identities.push(greedy.fingerprint(device)?);
    }
    Ok(Key {
        hardware: hw.hardware_json().to_owned(),
        driver_version: hw.driver_api(),
        driver_build: hw.driver_build_owned(),
        kernel_fingerprint: format!("{SCHEMA}:{}", identities.join(":")),
        rows,
        vocabulary,
    })
}

struct GreedyFamily<'a> {
    device: &'a CudaDevice,
    session: &'a ResidentTuningSession,
}

impl TunableFamily for GreedyFamily<'_> {
    type Key = Key;
    type Choice = usize;

    fn family_name(&self) -> &'static str {
        FAMILY
    }

    fn is_persistable(&self, key: &Self::Key) -> bool {
        key.driver_build.is_some()
    }

    fn hardware_default(&self, _hw: &HardwareContext) -> Self::Choice {
        BASELINE_TILE
    }

    fn validate_record(&self, record: &Record<Self::Key, Self::Choice>) -> bool {
        record.valid()
    }

    fn permits_search(&self) -> bool {
        self.session.permits_greedy_search()
    }

    fn measure(
        &mut self,
        _hw: &HardwareContext,
        key: Self::Key,
    ) -> Result<Option<Record<Self::Key, Self::Choice>>> {
        tune(self.device, key, self.session)
    }
}

/// Select before capture; incomplete or rejected measurements retain a portable baseline.
pub(crate) fn select(
    device: &CudaDevice,
    rows: usize,
    vocabulary: usize,
    autotune: bool,
    session: &ResidentTuningSession,
) -> usize {
    match resolve(device, rows, vocabulary, autotune, session) {
        Ok(tile) => tile,
        Err(error) => {
            tracing::warn!(target:"infer::tuning", rows, vocabulary, %error, "greedy reduction baseline fallback");
            BASELINE_TILE
        }
    }
}
fn resolve(
    device: &CudaDevice,
    rows: usize,
    vocabulary: usize,
    autotune: bool,
    session: &ResidentTuningSession,
) -> Result<usize> {
    let hw = HardwareContext::for_device(device)?;
    let key = key(device, rows, vocabulary)?;
    let mut family = GreedyFamily { device, session };
    let outcome = TuningEngine::new(&hw, session.store().clone(), autotune).resolve(
        &mut family,
        key,
        Some(memo()),
    )?;
    Ok(outcome.choice)
}

pub(super) struct Captured {
    graph: Graph,
    greedy: Greedy,
}
impl Captured {
    fn new(
        device: &CudaDevice,
        input: &Allocation<f32>,
        shape: [usize; 2],
        tile: usize,
    ) -> Result<Self> {
        let greedy = Greedy::new(device, shape[0], shape[1], tile)?;
        let graph = device.tile().capture(|scope| greedy.record(scope, input))?;
        Ok(Self { graph, greedy })
    }
    fn verify(&self, device: &CudaDevice, expected: &[u32]) -> Result<()> {
        device.tile().sync(self.graph.launch())?;
        if self.greedy.read(device)? != expected {
            return Err(Error::invalid("greedy candidate changed token decisions"));
        }
        Ok(())
    }
}
struct Search<'a> {
    device: &'a CudaDevice,
    input: &'a Allocation<f32>,
    shape: [usize; 2],
    base: &'a Captured,
    expected: &'a [u32],
}
impl Search<'_> {
    fn trial(&self, tile: usize, order: MeasurementOrder) -> Result<Trial> {
        let candidate = Captured::new(self.device, self.input, self.shape, tile)?;
        candidate.verify(self.device, self.expected)?;
        let trial =
            measure_cold_warm(self.device, &self.base.graph, &candidate.graph, tile, order)?;
        candidate.verify(self.device, self.expected)?;
        Ok(trial)
    }
}
fn fixture(rows: usize, vocabulary: usize) -> Result<(Vec<f32>, Vec<u32>)> {
    let count = rows
        .checked_mul(vocabulary)
        .ok_or_else(|| Error::invalid("greedy fixture dimensions"))?;
    let values: Vec<f32> = (0..count)
        .map(|i| f32::from(i16::try_from(i % SAMPLE_PERIOD).unwrap_or_default() - SAMPLE_CENTER))
        .collect();
    let expected = values
        .chunks_exact(vocabulary)
        .map(|row| infer_sampling::sample(row, &infer_ir::Sampling::default(), 0, 0))
        .collect::<Result<Vec<_>>>()?;
    Ok((values, expected))
}
pub(super) fn tune(
    device: &CudaDevice,
    key: Key,
    session: &ResidentTuningSession,
) -> Result<Option<Entry>> {
    if require_release_jit("greedy").is_err() {
        return Ok(None);
    }
    let (values, expected) = fixture(key.rows, key.vocabulary)?;
    let shape = [key.rows, key.vocabulary];
    let input = device.runtime().upload(values)?;
    let base = Captured::new(device, &input, shape, BASELINE_TILE)?;
    base.verify(device, &expected)?;
    let search = Search {
        device,
        input: &input,
        shape,
        base: &base,
        expected: &expected,
    };
    let evidence = search::run(
        &protocol(),
        || session.permits_greedy_search(),
        |tile, order| search.trial(tile, order),
        |tile, error| {
            tracing::warn!(target:"infer::tuning", tile, %error, "greedy candidate rejected");
            Ok(())
        },
    )?;
    Ok(evidence.map(|evidence| Entry { key, evidence }))
}
