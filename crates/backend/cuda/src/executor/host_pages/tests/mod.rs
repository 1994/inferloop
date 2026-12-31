use super::*;
use crate::constants::KV_BLOCK_TOKENS;
use crate::kernel_source::runtime::{HostShelf, bf16};
use crate::resident::narrow_kv::{KvLayout, KvState, NarrowState};

fn run(bytes: u64) -> PageRun {
    PageRun {
        caches: BTreeMap::new(),
        bytes,
        largest: bytes,
    }
}

fn conversation(turns: u32) -> Vec<u32> {
    (0..turns * 10).collect()
}

#[test]
fn a_longer_turn_shares_the_runs_before_it_and_holds_them_alone_later() -> Result<()> {
    let mut index = HostPageIndex::default();
    let first = index.extend(None, &conversation(2), run(200))?;
    let shared = index.longest(&conversation(3));
    assert_eq!(shared.as_deref().map(HostPages::covered), Some(20));
    let second = index.extend(shared, &conversation(3), run(100))?;
    assert_eq!((second.covered(), second.bytes()), (30, 300));
    assert_eq!(index.held(), 300, "the shared run is counted once");

    drop(first);
    assert_eq!(
        index.held(),
        300,
        "the later turn still needs the first run"
    );
    let found = index.longest(&conversation(3));
    assert!(found.is_some_and(|found| Arc::ptr_eq(&found, &second)));
    drop(second);
    assert_eq!(index.held(), 0);
    assert!(index.longest(&conversation(3)).is_none());
    Ok(())
}

#[test]
fn a_prefix_shares_only_whole_runs_that_begin_alike() -> Result<()> {
    let mut index = HostPageIndex::default();
    let first = index.extend(None, &conversation(1), run(1))?;
    let second = index.extend(Some(first), &conversation(2), run(1))?;
    let mut branch = conversation(3);
    branch[15] = u32::MAX;
    let shared = index.longest(&branch);
    assert_eq!(shared.as_deref().map(HostPages::covered), Some(10));
    assert!(index.longest(&conversation(1)[..5]).is_none());
    assert!(
        index
            .extend(Some(second), &conversation(2), run(1))
            .is_err(),
        "nothing is left to cover"
    );
    Ok(())
}

#[test]
fn a_very_long_conversation_is_released_without_recursion() -> Result<()> {
    const TURNS: u32 = 200_000;
    let mut index = HostPageIndex::default();
    let tokens: Vec<u32> = (0..TURNS).collect();
    let mut last = None;
    for covered in 1..=tokens.len() {
        last = Some(index.extend(last, &tokens[..covered], run(1))?);
    }
    assert_eq!(index.held(), u64::from(TURNS));
    drop(last);
    assert_eq!(index.held(), 0);
    Ok(())
}

/// Runs parked one after another come back as the cache they were cut from.
#[test]
#[ignore = "cuda-device: copies pages through a slot pool"]
fn parked_runs_join_into_the_cache_they_were_cut_from() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let runtime = device.runtime();
    let (heads, dim, runs) = (2, 16, [1, 3]);
    let covered = 4 * KV_BLOCK_TOKENS;
    let value = |head: usize, row: usize, column: usize| -> Result<bf16> {
        let value = u16::try_from((head * covered + row) * dim + column)
            .map_err(|_| Error::invariant("test value"))?;
        Ok(bf16::from_bits(value))
    };
    let cut = |start: usize, rows: usize| -> Result<PublishedKv> {
        let mut data = Vec::with_capacity(heads * rows * dim);
        for head in 0..heads {
            for row in start..start + rows {
                for column in 0..dim {
                    data.push(value(head, row, column)?);
                }
            }
        }
        Ok(PublishedKv::Narrow(NarrowState::Bf16(KvState {
            keys: runtime.upload(data.clone())?,
            values: runtime.upload(data)?,
            layout: KvLayout { heads, rows, dim },
        })))
    };
    let shelf = HostShelf::new(device.tile(), 0, 0)?;
    let tokens: Vec<u32> = (0..).take(covered).collect();
    let (mut index, mut pages, mut start) = (HostPageIndex::default(), None, 0);
    for blocks in runs {
        let rows = blocks * KV_BLOCK_TOKENS;
        let mut run = PageRun::default();
        let mut sink = HostSink::Parked(shelf.pack());
        run.take(&mut sink, TensorId::ONE, &cut(start, rows)?)?;
        start += rows;
        pages = Some(index.extend(pages, &tokens[..start], run)?);
    }
    let pages = pages.ok_or_else(|| Error::invariant("test runs"))?;
    let mut whole: Option<PublishedKv> = None;
    pages.upload(&device, |_, run, span| {
        if whole.is_none() {
            whole = Some(run.empty(covered, None, &device)?);
        }
        whole
            .as_ref()
            .map_or(Ok(()), |whole| whole.place(&run, None, span, &device))
    })?;
    let expected = cut(0, covered)?;
    let (
        Some(PublishedKv::Narrow(NarrowState::Bf16(joined))),
        PublishedKv::Narrow(NarrowState::Bf16(expected)),
    ) = (whole, expected)
    else {
        return Err(Error::invariant("test cache kind"));
    };
    let bits = |values: Vec<bf16>| values.into_iter().map(bf16::to_bits).collect::<Vec<_>>();
    assert_eq!(
        bits(runtime.read(&joined.keys)?),
        bits(runtime.read(&expected.keys)?)
    );
    assert_eq!(
        bits(runtime.read(&joined.values)?),
        bits(runtime.read(&expected.values)?)
    );
    Ok(())
}
