use crate::device::CudaDevice;
use crate::kernel_source::runtime::encode_tensor_map;
use infer_core::{Error, Result};
use infer_cuda_kernels::contract::fa3::{Fa3Kernel, Fa3Operands, Fa3Precision, TENSOR_MAP_WORDS};
use std::cell::Cell;

/// A descriptor is host-encoded, so any driver that knows tensor maps must reproduce the words
/// CUTLASS built for the same query tensor.
#[test]
#[ignore = "cuda-device: encodes a descriptor through the driver"]
fn query_copies_encode_to_the_descriptor_cutlass_builds() -> Result<()> {
    let device = CudaDevice::new(0)?;
    let kernel = Fa3Kernel::new(Fa3Precision::Bf16, 128, true)
        .ok_or_else(|| Error::invalid("no 128-wide kernel"))?;
    let map = kernel.query_map(&Fa3Operands {
        query: 0x1000_0000,
        keys: 0,
        values: 0,
        pages: 0,
        output: 0,
        lse: 0,
        used: 0,
        lanes: 512,
        heads: 24,
        kv_heads: 8,
        capacity: 4096,
        window_left: 100,
        sm_scale: 0.5,
    });
    let descriptor = Cell::new([0; TENSOR_MAP_WORDS]);
    device.tile().capture(|_| {
        descriptor.set(encode_tensor_map(&map)?);
        Ok(())
    })?;
    let mut expected = [0; TENSOR_MAP_WORDS];
    expected[..10].copy_from_slice(&[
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
    ]);
    assert_eq!(descriptor.get(), expected);
    Ok(())
}
