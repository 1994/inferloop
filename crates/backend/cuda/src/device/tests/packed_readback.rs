//! Rows read back into one pinned arena.
use crate::device::CudaDevice;
use crate::device::asynchronous::block_on;
use crate::device::readback::{ReadbackSource, Readbacks};
use infer_core::Result;
use std::slice;

/// Neighbouring rows share a copy only where both sides are contiguous, so any subset in any order
/// returns the rows it names.
#[test]
#[ignore = "cuda-device: requires NVIDIA GPU; run under tools/bench/safe-run.sh"]
fn packed_rows_return_what_each_source_names() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let [low, high] = [0..8_u8, 8..16].map(|range| range.map(f32::from).collect::<Vec<_>>());
    let first = runtime.upload(low.clone())?;
    let second = runtime.upload(high.clone())?;
    let row = |memory, index: usize| Some(ReadbackSource::slice(memory, 2 * index, 2));
    let all: Vec<_> = (0..4)
        .flat_map(|i| [row(&first, i), row(&second, i)])
        .collect();
    let mut readbacks =
        Readbacks::pairs(&device, slice::from_ref(&first), slice::from_ref(&second))?;
    let graph = device.tile().capture(|_| Ok(()))?;
    for sources in [
        vec![row(&first, 0), None, row(&first, 1), row(&first, 3)],
        vec![
            row(&first, 3),
            row(&second, 0),
            row(&second, 1),
            row(&first, 0),
        ],
        all,
    ] {
        let want: Vec<Vec<f32>> = sources
            .iter()
            .map(|source| {
                source.as_ref().map_or_else(Vec::new, |source| {
                    let second = source.source.identity() != first.identity();
                    let values = if second { &high } else { &low };
                    values[source.skip..source.skip + source.len].to_vec()
                })
            })
            .collect();
        assert_eq!(
            block_on(readbacks.run_async(&device, &graph, None, &sources))?,
            want
        );
    }
    Ok(())
}
