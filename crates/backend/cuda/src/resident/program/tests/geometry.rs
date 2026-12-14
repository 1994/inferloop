use super::super::geometry::optimal_chunk_len;

#[test]
fn optimal_chunk_len_splits_wasteful_ladder_tails_and_keeps_tight_fits() {
    let rungs = [128, 512, 1024, 2048];
    assert_eq!(optimal_chunk_len(&rungs, 0), 0);
    assert_eq!(optimal_chunk_len(&rungs, 12), 12);
    assert_eq!(optimal_chunk_len(&rungs, 128), 128);
    assert_eq!(optimal_chunk_len(&rungs, 520), 512);
    assert_eq!(optimal_chunk_len(&rungs, 1024), 1024);
    assert_eq!(optimal_chunk_len(&rungs, 1036), 1024);
    assert_eq!(optimal_chunk_len(&rungs, 1536), 1024);
    assert_eq!(optimal_chunk_len(&rungs, 1900), 1900);
    assert_eq!(optimal_chunk_len(&rungs, 2048), 2048);
    assert_eq!(optimal_chunk_len(&rungs, 4108), 2048);
    assert_eq!(optimal_chunk_len(&[], 100), 100);
}
