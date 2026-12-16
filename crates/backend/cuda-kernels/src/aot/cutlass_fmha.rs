//! CUTLASS fused multi-head attention over the packed bidirectional encoder layout.
//!
//! The kernels take their shared storage dynamically and only the compiler knows its size, so
//! the module reports its launch facts from a probe kernel once per device when it loads.
//! Loading synchronizes: [`preload`] runs it before any graph capture, and [`launch`] never loads.
use super::fatbin::{LoadedFatbin, MIN_SM80, cached_device, embedded};
use super::runtime::{Argument, Function, LaunchSpec};
use crate::contract::catalog::{CUTLASS_FMHA_ARTIFACT, CUTLASS_FMHA_HEAD_DIM};
use crate::contract::encoder::{
    EncoderAttentionBuffers, EncoderAttentionSpec, EncoderAttentionTile,
};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

const FATBIN: &[u8] = embedded::CUTLASS_FMHA;
/// Threads per warp: the block's x extent in the upstream kernel's thread layout.
const WARP_THREADS: u32 = 32;
const WIDE_ENTRY: &str = "cutlass_fmha_bf16_d64";
const COMPACT_ENTRY: &str = "cutlass_fmha_bf16_d64_br32";
const FACTS_ENTRY: &str = "cutlass_fmha_launch_facts";
/// Facts per entry: `[shared bytes, warps, sub-blocks per work tile]`.
const ENTRY_FACTS: usize = 3;
/// Both entries' facts, wide then compact.
const FACTS_WORDS: usize = 2 * ENTRY_FACTS;
const WORD_BYTES: usize = 4;
/// The largest grid y extent, which carries the query head.
const MAX_GRID_Y: usize = 65_535;
/// Byte alignment of the aligned kernels' vector accesses.
const OPERAND_ALIGNMENT: u64 = 16;

/// One entry with the launch facts its compiled kernel reported.
struct Entry {
    function: Arc<Function>,
    shared_bytes: u32,
    warps: u32,
    sub_blocks: u32,
}

struct Kernels {
    wide: Entry,
    compact: Entry,
}

type Loaded = Mutex<BTreeMap<usize, Option<Arc<Kernels>>>>;

fn loaded() -> &'static Loaded {
    static LOADED: OnceLock<Loaded> = OnceLock::new();
    LOADED.get_or_init(Mutex::default)
}

fn poisoned() -> Error {
    Error::invariant("CUTLASS FMHA module cache poisoned")
}

/// Load the module on device `ordinal` and read its launch facts; `false` when the device is
/// below SM80. Synchronizes the device's own stream, so it must not run during a capture.
/// # Errors
/// Fails when the module or its probe fails to load or run.
pub(super) fn preload(ordinal: usize) -> Result<bool> {
    if let Some(kernels) = loaded().lock().map_err(|_| poisoned())?.get(&ordinal) {
        return Ok(kernels.is_some());
    }
    let kernels = load(ordinal)?.map(Arc::new);
    let available = kernels.is_some();
    loaded()
        .lock()
        .map_err(|_| poisoned())?
        .entry(ordinal)
        .or_insert(kernels);
    Ok(available)
}

fn load(ordinal: usize) -> Result<Option<Kernels>> {
    let Some(module) = LoadedFatbin::load(ordinal, CUTLASS_FMHA_ARTIFACT, MIN_SM80, FATBIN)? else {
        return Ok(None);
    };
    let [
        wide_bytes,
        wide_warps,
        wide_subs,
        compact_bytes,
        compact_warps,
        compact_subs,
    ] = probe(ordinal, &module)?;
    let entry = |name, [shared_bytes, warps, sub_blocks]: [u32; ENTRY_FACTS]| -> Result<Entry> {
        Ok(Entry {
            function: module.function_with_shared_memory(name, shared_bytes)?,
            shared_bytes,
            warps,
            sub_blocks,
        })
    };
    Ok(Some(Kernels {
        wide: entry(WIDE_ENTRY, [wide_bytes, wide_warps, wide_subs])?,
        compact: entry(COMPACT_ENTRY, [compact_bytes, compact_warps, compact_subs])?,
    }))
}

/// Run the facts kernel on the device's own stream and read its words back.
fn probe(ordinal: usize, module: &LoadedFatbin) -> Result<[u32; FACTS_WORDS]> {
    let device = cached_device(ordinal)?;
    let output = device.alloc(FACTS_WORDS * WORD_BYTES)?;
    LaunchSpec::new(
        module.function(FACTS_ENTRY)?,
        (1, 1, 1),
        (1, 1, 1),
        vec![Argument::Address(output.pointer())],
    )
    .enqueue_on_stream(device.stream())?;
    // The download synchronizes the stream the probe ran on.
    let mut bytes = [0_u8; FACTS_WORDS * WORD_BYTES];
    device.download(&output, &mut bytes)?;
    let mut facts = [0_u32; FACTS_WORDS];
    let (words, _) = bytes.as_chunks::<WORD_BYTES>();
    for (fact, word) in facts.iter_mut().zip(words) {
        *fact = u32::from_le_bytes(*word);
    }
    if facts.contains(&0) {
        return Err(Error::invariant(
            "CUTLASS FMHA reported an empty launch fact",
        ));
    }
    Ok(facts)
}

/// Launch packed bidirectional attention through CUTLASS on `stream`.
/// # Errors
/// Rejects shapes the wrappers do not instantiate (a head dimension other than 64, a sliding
/// window, uneven head groups), a device whose module was not preloaded, and launch failures.
pub(super) fn launch(
    ordinal: usize,
    stream: usize,
    buffers: &EncoderAttentionBuffers<'_>,
    spec: &EncoderAttentionSpec,
) -> Result<()> {
    if spec.head_dim != CUTLASS_FMHA_HEAD_DIM {
        return Err(Error::unsupported(
            "CUTLASS FMHA instantiates head_dim 64 only",
        ));
    }
    if spec.window != 0 {
        return Err(Error::unsupported(
            "CUTLASS FMHA has no sliding-window mask",
        ));
    }
    if spec.kv_heads == 0 || !spec.q_heads.is_multiple_of(spec.kv_heads) {
        return Err(Error::invalid("encoder attention head ratio"));
    }
    // The kernel computes row strides as `heads * head_dim` in 32-bit and walks heads on grid y.
    let row_stride = spec
        .q_heads
        .checked_mul(CUTLASS_FMHA_HEAD_DIM)
        .and_then(|stride| i32::try_from(stride).ok());
    if spec.q_heads == 0 || spec.q_heads > MAX_GRID_Y || row_stride.is_none() {
        return Err(Error::invalid("encoder attention head count out of range"));
    }
    // The aligned kernels issue 128-bit loads and stores on every operand row.
    let aligned = [buffers.out, buffers.q, buffers.k, buffers.v]
        .iter()
        .all(|buffer| buffer.address().is_multiple_of(OPERAND_ALIGNMENT));
    if !aligned {
        return Err(Error::invalid(
            "CUTLASS FMHA operands must be 16-byte aligned",
        ));
    }
    let kernels = loaded()
        .lock()
        .map_err(|_| poisoned())?
        .get(&ordinal)
        .cloned()
        .ok_or_else(|| Error::invariant("CUTLASS FMHA launched before preload"))?
        .ok_or_else(|| Error::unsupported("CUTLASS FMHA needs SM80 or newer"))?;
    if spec.num_tiles == 0 || spec.rows == 0 {
        return Ok(());
    }
    let entry = match spec.choice.tile {
        EncoderAttentionTile::Wide => &kernels.wide,
        EncoderAttentionTile::Compact => &kernels.compact,
    };
    let blocks = u32::try_from(spec.num_tiles)
        .ok()
        .and_then(|tiles| tiles.checked_mul(entry.sub_blocks))
        .ok_or_else(|| Error::invalid("encoder attention grid overflow"))?;
    let grid = (
        blocks,
        u32::try_from(spec.q_heads).map_err(|_| Error::invalid("encoder attention heads"))?,
        1,
    );
    LaunchSpec::new(
        Arc::clone(&entry.function),
        grid,
        (WARP_THREADS, entry.warps, 1),
        vec![
            Argument::buffer(buffers.out),
            Argument::buffer(buffers.q),
            Argument::buffer(buffers.k),
            Argument::buffer(buffers.v),
            Argument::buffer(buffers.cu_seqlens),
            Argument::buffer(buffers.work_seq),
            Argument::buffer(buffers.work_qtile),
            Argument::I32(index(spec.q_heads)?),
            Argument::I32(index(spec.kv_heads)?),
            Argument::F32(spec.scale),
        ],
    )
    .with_shared_mem(entry.shared_bytes)
    .enqueue_on_stream_id(stream)
}

fn index(value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| Error::invalid("encoder attention extent exceeds i32"))
}
