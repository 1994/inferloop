//! Prefix-cache keys for media prompts.
//!
//! A media position's key has the top bit set, which no accepted token id has, and its other 31
//! bits mix the item's whole content digest with the position's offset inside the item. Keys only
//! need to agree within one process: the prefix cache never outlives it.

use crate::TokenBuffer;
use infer_core::{Error, Result};

/// Set on every media key and on no accepted prompt token.
const MEDIA_KEY_TAG: u32 = 1 << 31;
/// Bits of a media key that carry the mixed digest and offset.
const MEDIA_KEY_BITS: u32 = 31;
/// FNV-1a 64-bit offset basis.
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
/// FNV-1a 64-bit prime.
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
/// Weyl increment of `SplitMix64`; also spreads offsets before mixing.
const GOLDEN_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
/// First `SplitMix64` finalizer multiplier.
const MIX_FIRST: u64 = 0xbf58_476d_1ce4_e5b9;
/// Second `SplitMix64` finalizer multiplier.
const MIX_SECOND: u64 = 0x94d0_49bb_1331_11eb;
/// `SplitMix64` finalizer shifts.
const MIX_SHIFTS: [u32; 3] = [30, 27, 31];

/// Copy the prompt's token ids as the keys of its text positions.
pub(super) fn text_keys(prompt: &TokenBuffer) -> Result<Vec<u32>> {
    if prompt.iter().any(|&token| token >= MEDIA_KEY_TAG) {
        return Err(Error::invalid(
            "prompt token ids must stay below the media key range",
        ));
    }
    Ok(prompt.to_vec())
}

/// Overwrite one item's span with keys derived from its content digest.
pub(super) fn fill_media(keys: &mut [u32], digest: &str) {
    let seed = mix(fnv(digest.as_bytes()));
    for (offset, key) in (0u64..).zip(keys) {
        let mixed = mix(seed ^ offset.wrapping_mul(GOLDEN_GAMMA));
        let high = mixed >> (u64::BITS - MEDIA_KEY_BITS);
        // The shift leaves exactly `MEDIA_KEY_BITS` bits, so the value fits below the tag.
        *key = MEDIA_KEY_TAG | u32::try_from(high).unwrap_or(0);
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// `SplitMix64` finalizer: a bijective avalanche over 64 bits.
const fn mix(value: u64) -> u64 {
    let mut z = value.wrapping_add(GOLDEN_GAMMA);
    z = (z ^ (z >> MIX_SHIFTS[0])).wrapping_mul(MIX_FIRST);
    z = (z ^ (z >> MIX_SHIFTS[1])).wrapping_mul(MIX_SECOND);
    z ^ (z >> MIX_SHIFTS[2])
}
