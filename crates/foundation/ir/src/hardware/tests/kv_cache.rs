use super::super::kv_cache::{KvCacheEncoding, StorageUnit};

#[test]
fn every_encoding_parses_back_from_its_label() {
    for encoding in [
        KvCacheEncoding::F32,
        KvCacheEncoding::F16,
        KvCacheEncoding::Bf16,
        KvCacheEncoding::Fp8E4m3,
        KvCacheEncoding::NvFp4,
    ] {
        assert_eq!(
            encoding.label().parse::<KvCacheEncoding>().ok(),
            Some(encoding)
        );
    }
    assert_eq!(KvCacheEncoding::Bf16.label(), "bf16");
    assert_eq!(
        "fp8_e4m3".parse::<KvCacheEncoding>().ok(),
        Some(KvCacheEncoding::Fp8E4m3)
    );
}

#[test]
fn an_unknown_dtype_is_rejected() {
    assert!("q4_0".parse::<KvCacheEncoding>().is_err());
}

#[test]
fn scalar_encodings_store_one_element_per_unit() {
    assert_eq!(KvCacheEncoding::F32.storage_unit(), StorageUnit::scalar(4));
    assert_eq!(KvCacheEncoding::F16.storage_unit(), StorageUnit::scalar(2));
    assert_eq!(KvCacheEncoding::Bf16.storage_unit(), StorageUnit::scalar(2));
    assert_eq!(
        KvCacheEncoding::Fp8E4m3.storage_unit(),
        StorageUnit::scalar(1)
    );
}

#[test]
fn nvfp4_prices_codes_and_block_scales_exactly() {
    let unit = KvCacheEncoding::NvFp4.storage_unit();
    // A 256-wide head row: 128 bytes of E2M1 pairs and 16 UE4M3 scales.
    assert_eq!(unit.bytes_of(256), Some(144));
    assert_eq!(unit.bytes_of(128), Some(72));
    // A row that splits a scale block has no exact size.
    assert_eq!(unit.bytes_of(24), None);
    assert_eq!(unit.units(0), Some(0));
}
