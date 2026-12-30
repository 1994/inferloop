//! Tensor-map descriptors: what a hardware tensor copy on `sm_90+` moves, encoded by the driver.
use super::{CuDeviceptr, CuResult, shared};
use crate::contract::fa3::{L2Promotion, Swizzle, TENSOR_MAP_WORDS, TensorMap, TensorMapElement};
use infer_core::{Error, Result};

/// `CU_TENSOR_MAP_DATA_TYPE_UINT8`.
const ELEMENT_UINT8: i32 = 0;
/// `CU_TENSOR_MAP_DATA_TYPE_FLOAT32`.
const ELEMENT_FLOAT32: i32 = 7;
/// `CU_TENSOR_MAP_DATA_TYPE_BFLOAT16`.
const ELEMENT_BFLOAT16: i32 = 9;
/// `CU_TENSOR_MAP_INTERLEAVE_NONE`.
const INTERLEAVE_NONE: i32 = 0;
/// `CU_TENSOR_MAP_SWIZZLE_NONE`, `_32B`, `_64B` and `_128B`.
const SWIZZLE_NONE: i32 = 0;
const SWIZZLE_32B: i32 = 1;
const SWIZZLE_64B: i32 = 2;
const SWIZZLE_128B: i32 = 3;
/// `CU_TENSOR_MAP_L2_PROMOTION_L2_128B` and `_256B`.
const L2_PROMOTION_128B: i32 = 2;
const L2_PROMOTION_256B: i32 = 3;
/// `CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE`.
const OUT_OF_BOUNDS_ZERO: i32 = 0;
/// Bit of the descriptor's second word that lets the hardware assume the tensor's first 128 KiB are
/// contiguous. CUTLASS clears it for tensors that are not; clearing it always is safe.
const CONTIGUOUS_PREFIX: u64 = 1 << 21;

pub(super) type Encode = unsafe extern "C" fn(
    *mut u64,
    i32,
    u32,
    CuDeviceptr,
    *const u64,
    *const u64,
    *const u32,
    *const u32,
    i32,
    i32,
    i32,
    i32,
) -> CuResult;

/// Alignment the driver requires of a `CUtensorMap`, at most the descriptor's own size.
const DESCRIPTOR_ALIGN: usize = 64;

/// Encode `map` for a kernel to take by value. The calling thread's CUDA context must be current,
/// as it is while a recording is open.
/// # Errors
/// Fails when the driver predates tensor maps or rejects the shape.
pub fn encode_tensor_map<const RANK: usize>(
    map: &TensorMap<RANK>,
) -> Result<[u64; TENSOR_MAP_WORDS]> {
    let driver = shared()?;
    let encode = driver
        .tensor_map_encode
        .ok_or_else(|| Error::unsupported("the CUDA driver has no cuTensorMapEncodeTiled"))?;
    let element = match map.element {
        TensorMapElement::Byte => ELEMENT_UINT8,
        TensorMapElement::Bf16 => ELEMENT_BFLOAT16,
        TensorMapElement::Float => ELEMENT_FLOAT32,
    };
    let swizzle = match map.swizzle {
        Swizzle::None => SWIZZLE_NONE,
        Swizzle::Bytes32 => SWIZZLE_32B,
        Swizzle::Bytes64 => SWIZZLE_64B,
        Swizzle::Bytes128 => SWIZZLE_128B,
    };
    let promotion = match map.promotion {
        L2Promotion::Bytes128 => L2_PROMOTION_128B,
        L2Promotion::Bytes256 => L2_PROMOTION_256B,
    };
    let rank = u32::try_from(RANK).map_err(|_| Error::invalid("tensor map rank exceeds u32"))?;
    // The driver takes the strides of the outer dimensions only.
    let outer_strides = map
        .strides
        .get(1..)
        .ok_or_else(|| Error::invalid("tensor map without dimensions"))?;
    // Consecutive elements in every dimension of the copied box.
    let dense_box = [1; RANK];
    // Twice the words hold an aligned descriptor wherever the array lands.
    let mut storage = [[0; TENSOR_MAP_WORDS]; 2];
    let words = storage.as_flattened_mut();
    let start = words.as_ptr().align_offset(DESCRIPTOR_ALIGN);
    let descriptor: &mut [u64; TENSOR_MAP_WORDS] = words
        .get_mut(start..)
        .and_then(<[u64]>::first_chunk_mut)
        .ok_or_else(|| Error::invariant("tensor map descriptor alignment"))?;
    // SAFETY: the descriptor is a live, 64-byte-aligned 128-byte output; the extent, box and
    // element-stride arrays hold `rank` entries and the stride array `rank - 1`. The driver only
    // encodes the device address.
    let status = unsafe {
        encode(
            descriptor.as_mut_ptr(),
            element,
            rank,
            map.address,
            map.extents.as_ptr(),
            outer_strides.as_ptr(),
            map.tile.as_ptr(),
            dense_box.as_ptr(),
            INTERLEAVE_NONE,
            swizzle,
            promotion,
            OUT_OF_BOUNDS_ZERO,
        )
    };
    driver.check(status)?;
    descriptor[1] &= !CONTIGUOUS_PREFIX;
    Ok(*descriptor)
}
