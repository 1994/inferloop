use crate::contract::catalog::KV_PAGE_TOKENS;
use crate::contract::fa3::{Fa3Operands, TensorMapElement};
use crate::contract::fa3_wide::{CacheRows, FA3_WIDE_HEAD_DIM, Fa3WideKernel, GatherOperands};
use std::collections::BTreeMap;

const CAPACITY: u32 = 4096;

fn operands(window_left: i32) -> Fa3Operands {
    Fa3Operands {
        query: 0x1000_0000,
        keys: 0x2000_0000,
        values: 0x2800_0000,
        pages: 0x5000_0000,
        output: 0x3000_0000,
        lse: 0x4000_0000,
        used: 0x6000_0000,
        lanes: 512,
        heads: 24,
        kv_heads: 4,
        capacity: CAPACITY,
        window_left,
        sm_scale: 0.0625,
    }
}

/// Non-zero 64-bit words by byte offset.
fn words(bytes: &[u8]) -> BTreeMap<usize, u64> {
    bytes
        .as_chunks()
        .0
        .iter()
        .enumerate()
        .map(|(index, word)| (index * size_of::<u64>(), u64::from_ne_bytes(*word)))
        .filter(|(_, word)| *word != 0)
        .collect()
}

/// The words upstream's host launcher wrote for these operands, padding zeroed, without the
/// tensor-map descriptors this instantiation never reads and with this crate's schedule.
fn upstream(windowed: bool) -> BTreeMap<usize, u64> {
    let mut words = BTreeMap::from([
        (0, 0x1000_0000),
        (8, 0x0000_0100_0000_0200),
        (16, 0x0000_0001_0000_0018),
        (24, 0x1800),
        (32, 0x100),
        (48, 0x0000_0200_0000_0006),
        (56, 0x0000_0004_0000_0100),
        (64, 0x1),
        (72, 0x100),
        (80, 0x1800),
        (88, 0x600),
        (104, 0x2000_0000),
        (112, 0x0000_0100_0000_0020),
        (120, 0x0000_0080_0000_0004),
        (128, 0x100),
        (136, 0x10_0000),
        (144, 0x2000),
        (152, 0x2800_0000),
        (160, 0x100),
        (168, 0x100),
        (176, 0x10_0000),
        (184, 0x2000),
        (200, 0x0000_0100_0000_0000),
        (208, 0x0000_0001_0000_0004),
        (304, 0x0000_0200_0000_0006),
        (312, 0x0000_0004_0000_0100),
        (320, 0x1),
        (408, 0x5000_0000),
        (416, 0x0000_0080_0000_0001),
        (432, 0x8000_0000_0000_0020),
        (440, 0x0000_0001_0000_0004),
        (456, 0xaaaa_aaab_0000_0006),
        (464, 0x2),
        (1800, 0x3db8_aa3b),
        (1904, 0x1),
        (1944, 0x6000_0000),
        (1952, 0x6000_0004),
        (2048, 0x3000_0000),
        (2056, 0x0000_0100_0000_0200),
        (2064, 0x0000_0001_0000_0018),
        (2072, 0x1),
        (2080, 0x1800),
        (2088, 0x100),
        (2112, 0x0000_0200_0000_0006),
        (2120, 0x0000_0004_0000_0100),
        (2128, 0x0000_0001_0000_0001),
        (2136, 0x100),
        (2144, 0x1800),
        (2152, 0x600),
        (2256, 0x4000_0000),
        (2264, 0x200),
        (2288, 0x0000_0200_0000_0006),
        (2296, 0x0000_0001_0000_0004),
        (2304, 0x1),
        (2312, 0x200),
        (2320, 0xc00),
        (2408, 0xaaaa_aaab_0000_0006),
        (2416, 0x2),
        (2440, 0x6000_0000),
        (2488, 0x6000_0000),
        (2496, 0x0000_0006_0000_0004),
    ]);
    if windowed {
        words.insert(1880, 0x0000_0064_0000_0000);
    } else {
        words.insert(1880, 0xffff_ffff_0000_0000);
        words.insert(1888, 0xffff_ffff);
    }
    words
}

#[test]
fn parameters_equal_the_words_upstream_builds() {
    for (windowed, window_left) in [(false, -1), (true, 100)] {
        let built =
            Fa3WideKernel::new(windowed, CacheRows::Paged).parameters(&operands(window_left), None);
        assert_eq!(built.len(), 2560);
        assert_eq!(words(&built), upstream(windowed), "windowed={windowed}");
    }
}

/// The words upstream's host launcher wrote for a contiguous cache differ from the paged ones only
/// where the cache is described, and hold the two encoded copies.
#[test]
fn gathered_parameters_equal_the_words_upstream_builds() {
    let copies = [[7_u64; 16], [9; 16]];
    for (windowed, window_left) in [(false, -1), (true, 100)] {
        let mut expected = upstream(windowed);
        for paged_only in [120, 144, 184, 408, 416] {
            expected.remove(&paged_only);
        }
        expected.extend([
            (112, 0x0000_0100_0000_1000),
            (120, 0x0000_0001_0000_0004),
            (432, 0x1),
            (440, 0x0000_0001_0000_0000),
        ]);
        expected.extend((0..16).map(|word| (768 + word * 8, 7)));
        expected.extend((0..16).map(|word| (1024 + word * 8, 9)));
        let built = Fa3WideKernel::new(windowed, CacheRows::Gathered)
            .parameters(&operands(window_left), Some(&copies));
        assert_eq!(words(&built), expected, "windowed={windowed}");
    }
}

/// The arguments CUTLASS passed to `cuTensorMapEncodeTiled` for the same cache.
#[test]
fn cache_maps_describe_the_copies_upstream_encodes() {
    for (windowed, tile_keys) in [(false, 80), (true, 64)] {
        let kernel = Fa3WideKernel::new(windowed, CacheRows::Gathered);
        let maps = kernel.cache_maps(&operands(-1)).unwrap();
        assert_eq!(maps.map(|map| map.address), [0x2000_0000, 0x2800_0000]);
        for map in maps {
            assert_eq!(map.element, TensorMapElement::Bf16);
            assert_eq!(map.extents, [256, 4096, 4, 1]);
            assert_eq!(map.strides[..3], [2, 512, 2_097_152]);
            assert_eq!(map.tile, [64, tile_keys, 1, 1]);
        }
    }
    let paged = Fa3WideKernel::new(false, CacheRows::Paged);
    assert_eq!(paged.cache_maps(&operands(-1)), None);
}

#[test]
fn a_gathering_grid_never_exceeds_the_device_or_the_pages() {
    let gather = |capacity| GatherOperands {
        source_capacity: capacity,
        capacity,
        kv_heads: 4,
    };
    assert_eq!(gather(65_536).grid(132), 132 * 8);
    assert_eq!(gather(64).grid(132), 8);
    assert_eq!(gather(0).grid(132), 1);
}

/// The cache is stored one KV head after another in whole pages, as every paged prefill reads it.
#[test]
fn cache_strides_address_one_head_after_another() {
    let built = words(&Fa3WideKernel::new(false, CacheRows::Paged).parameters(&operands(-1), None));
    let (page_rows, dim) = (KV_PAGE_TOKENS as u64, FA3_WIDE_HEAD_DIM as u64);
    for base in [128, 168] {
        let [row, head, page] = [built[&base], built[&(base + 8)], built[&(base + 16)]];
        let address = |h: u64, p: u64, entry: u64| h * head + p * page + entry * row;
        assert_eq!(address(0, 1, 0), page_rows * dim);
        let last = u64::from(CAPACITY) / page_rows - 1;
        assert_eq!(address(1, 0, 0), address(0, last, page_rows - 1) + dim);
    }
}

#[test]
fn a_persistent_grid_never_exceeds_the_device_or_the_work() {
    let kernel = Fa3WideKernel::new(false, CacheRows::Paged);
    let sized = |lanes| Fa3Operands {
        lanes,
        ..operands(-1)
    };
    assert_eq!(kernel.grid(132, &sized(4096)), 132);
    // 64 rows of six packed heads are three 128-row tiles for each of four KV heads.
    assert_eq!(kernel.grid(132, &sized(64)), 12);
    assert_eq!(kernel.grid(132, &sized(0)), 1);
}

#[test]
fn shared_memory_fits_the_device_limit() {
    // Largest dynamic shared memory of one `sm_90` block (227 KiB).
    const LIMIT: u32 = 232_448;
    for windowed in [false, true] {
        assert!(Fa3WideKernel::new(windowed, CacheRows::Gathered).shared_memory() <= LIMIT);
    }
}
