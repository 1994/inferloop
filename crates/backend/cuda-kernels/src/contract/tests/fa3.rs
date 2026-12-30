use crate::contract::fa3::{Fa3Kernel, Fa3Operands, Fa3Precision, TensorMapElement};
use infer_core::{Error, Result};

const QUERY: u64 = 0x1000_0000;
const KEYS: u64 = 0x2000_0000;
const VALUES: u64 = 0x2800_0000;
const OUTPUT: u64 = 0x3000_0000;
const LSE: u64 = 0x4000_0000;
const PAGES: u64 = 0x5000_0000;
const USED: u64 = 0x6000_0000;
const CAPACITY: u32 = 4096;

fn operands(heads: u32, kv_heads: u32, window_left: i32) -> Fa3Operands {
    Fa3Operands {
        query: QUERY,
        keys: KEYS,
        values: VALUES,
        pages: PAGES,
        output: OUTPUT,
        lse: LSE,
        used: USED,
        lanes: 512,
        heads,
        kv_heads,
        capacity: CAPACITY,
        window_left,
        sm_scale: 0.5,
    }
}

fn kernel(precision: Fa3Precision, dim: usize, windowed: bool) -> Result<Fa3Kernel> {
    Fa3Kernel::new(precision, dim, windowed)
        .ok_or_else(|| Error::invalid(format!("no {precision:?} kernel for {dim}")))
}

fn words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks()
        .0
        .iter()
        .map(|word| u64::from_ne_bytes(*word))
        .collect()
}

/// The words upstream's `to_underlying_arguments` wrote for these operands on the host, padding
/// zeroed, with the descriptor the driver encoded.
#[test]
fn bf16_parameters_equal_the_bytes_upstream_builds() -> Result<()> {
    let descriptor = [
        0x1000_0000,
        0x0000_0180_0004_6520,
        0x10,
        0,
        0x0000_01ff_0000_007f,
        0x17,
        0x3f00_0000_0000_0000,
        0x7f,
        0x4000,
        0x400,
        0,
        0,
        0,
        0,
        0,
        0,
    ];
    let mut load = vec![0_u64; 64];
    load[..12].copy_from_slice(&[
        0x0000_0080_0000_0200,
        0x18,
        0xc00,
        0x80,
        0x0000_0080_0000_1000,
        0x8,
        0x80,
        0x8_0000,
        0x0000_0080_0000_1000,
        0x8,
        0x80,
        0x8_0000,
    ]);
    load[16..32].copy_from_slice(&descriptor);
    load[48..56].copy_from_slice(&[
        0x2000_0000,
        0x2800_0000,
        0x5000_0000,
        0x64,
        0x1000,
        0x1000,
        0x0000_0005_0000_0020,
        0x3f00_0000_0000_0001,
    ]);
    let store = [
        0x3000_0000,
        0x0000_0080_0000_0200,
        0x18,
        0xc00,
        0x80,
        0x4000_0000,
        0x0000_0200_0000_0018,
        0x18,
    ];
    let windowed = kernel(Fa3Precision::Bf16, 128, true)?;
    let built = windowed.parameters(&operands(24, 8, 100), &descriptor);
    assert_eq!(words(&built[0]), load);
    assert_eq!(words(&built[1]), store);
    assert_eq!(words(&built[2]), [USED, 0x0000_0003_0000_0018]);
    Ok(())
}

/// The cache is stored one KV head after another, as the paged `FlashInfer` prefill reads it.
#[test]
fn cache_strides_address_one_head_after_another() -> Result<()> {
    let (heads, kv_heads, dim) = (24, 8, 256_u64);
    let built =
        kernel(Fa3Precision::Fp8, 256, false)?.parameters(&operands(heads, kv_heads, -1), &[0; 16]);
    let load = words(&built[0]);
    let [row, head, page] = [load[49], load[50], load[51]];
    let address = |h: u64, p: u64, entry: u64| h * head + p * page + entry * row;
    assert_eq!(address(0, 1, 0), 32 * dim);
    assert_eq!(address(1, 0, 0), u64::from(CAPACITY) * dim);
    let last = u64::from(CAPACITY) / 32 - 1;
    assert_eq!(address(1, 0, 0), address(0, last, 31) + dim);
    Ok(())
}

#[test]
fn fp8_parameters_equal_the_bytes_upstream_builds() -> Result<()> {
    let descriptor = [7_u64; 16];
    let mut load = vec![0_u64; 64];
    load[..4].copy_from_slice(&[0x0000_0100_0000_0200, 0x8, 0x800, 0x100]);
    load[16..32].copy_from_slice(&descriptor);
    load[48..60].copy_from_slice(&[
        0x2000_0000,
        0x100,
        0x10_0000,
        0x2000,
        0x2800_0000,
        0x100,
        0x10_0000,
        0x2000,
        0x5000_0000,
        0x0000_0005_0000_0020,
        0xffff_ffff_0000_0001,
        0x3f00_0000,
    ]);
    let built = kernel(Fa3Precision::Fp8, 256, false)?.parameters(&operands(8, 2, -1), &descriptor);
    assert_eq!(words(&built[0]), load);
    assert_eq!(built[1].len(), 64);
    Ok(())
}

/// The arguments CUTLASS passed to `cuTensorMapEncodeTiled` for the same tensors.
#[test]
fn query_maps_describe_the_copies_upstream_encodes() -> Result<()> {
    let bf16 = kernel(Fa3Precision::Bf16, 64, false)?.query_map(&operands(16, 4, -1));
    assert_eq!(bf16.element, TensorMapElement::Bf16);
    assert_eq!(bf16.extents, [64, 512, 16]);
    assert_eq!(bf16.strides, [2, 2048, 128]);
    assert_eq!(bf16.tile, [64, 192, 1]);
    let fp8 = kernel(Fa3Precision::Fp8, 256, false)?.query_map(&operands(8, 2, -1));
    assert_eq!(fp8.element, TensorMapElement::Byte);
    assert_eq!(fp8.extents, [256, 512, 8]);
    assert_eq!(fp8.strides, [1, 2048, 256]);
    assert_eq!(fp8.tile, [128, 128, 1]);
    Ok(())
}

/// Names the compiler gave the kernels, read from the compiled fatbin.
#[test]
fn symbols_are_the_names_in_the_compiled_module() -> Result<()> {
    let names = [
        (
            kernel(Fa3Precision::Bf16, 64, false)?,
            "_ZN10flashinfer24PrefillWithKVCacheKernelIN9infer_fa36Load64ENS1_7Store64ENS1_8Traits64ELb0ELb1ENS1_7Tiles64ELb0EEEvNT_6ParamsENT0_6ParamsENT4_6ParamsE",
        ),
        (
            kernel(Fa3Precision::Bf16, 256, true)?,
            "_ZN10flashinfer24PrefillWithKVCacheKernelIN9infer_fa37Load256ENS1_8Store256ENS1_9Traits256ELb1ELb1ENS1_8Tiles256ELb0EEEvNT_6ParamsENT0_6ParamsENT4_6ParamsE",
        ),
        (
            kernel(Fa3Precision::Fp8, 128, false)?,
            "_ZN10flashinfer27FP8PrefillWithKVCacheKernelIN9infer_fa38Load8128ENS1_9Store8128ENS1_10Traits8128ELb0ELb1ENS1_9Tiles8128EEEvNT_6ParamsENT0_6ParamsENT4_6ParamsE",
        ),
    ];
    for (kernel, name) in names {
        assert_eq!(kernel.symbol(), name);
    }
    Ok(())
}

#[test]
fn a_persistent_grid_never_exceeds_the_device_or_the_work() -> Result<()> {
    let wide = kernel(Fa3Precision::Bf16, 64, false)?;
    assert_eq!(wide.threads(), 512);
    assert_eq!(kernel(Fa3Precision::Fp8, 256, true)?.threads(), 384);
    assert_eq!(wide.grid(132, 8192, 32), 132);
    // 200 rows are two 192-row tiles for each of 16 heads.
    assert_eq!(wide.grid(132, 200, 16), 32);
    assert_eq!(wide.grid(132, 0, 16), 1);
    assert!(Fa3Kernel::new(Fa3Precision::Fp8, 64, false).is_none());
    Ok(())
}

#[test]
fn shared_memory_matches_hopper_traits_and_fits_sm90_limit() -> Result<()> {
    // Hopper sm_90 max opt-in dynamic shared memory per block (227 KiB).
    const SM90_MAX_DYNAMIC_SHARED_BYTES: u32 = 232_448;
    let cases = [
        (Fa3Precision::Bf16, 64, 73_808),
        (Fa3Precision::Bf16, 128, 131_152),
        (Fa3Precision::Bf16, 256, 163_920),
        (Fa3Precision::Fp8, 128, 114_800),
        (Fa3Precision::Fp8, 256, 163_952),
    ];
    for (precision, dim, expected_bytes) in cases {
        for windowed in [false, true] {
            let k = kernel(precision, dim, windowed)?;
            assert_eq!(k.shared_memory(), expected_bytes);
            assert!(k.shared_memory() <= SM90_MAX_DYNAMIC_SHARED_BYTES);
        }
    }
    Ok(())
}
