use super::super::super::execution::draft_ingest_skip;

#[test]
fn draft_ingest_skip_only_ingests_sliding_window_tail() {
    const RING_CAPACITY: usize = 2112;
    const PROMPT_LEN: usize = 21_000;
    const CHUNK: usize = 2048;

    let ingest_from = PROMPT_LEN.saturating_sub(RING_CAPACITY);
    let mut ingested = 0usize;
    let mut position = 0usize;
    while position < PROMPT_LEN {
        let count = CHUNK.min(PROMPT_LEN - position);
        let skip = draft_ingest_skip(position, count, ingest_from);
        assert!(skip <= count);
        ingested += count - skip;
        position += count;
    }
    assert_eq!(ingested, RING_CAPACITY);
    // Short prompts (< ring_capacity) ingest every token cleanly without skipping.
    assert_eq!(draft_ingest_skip(0, 512, 0), 0);
    // Straddling chunk skips only the prefix before `ingest_from`.
    assert_eq!(draft_ingest_skip(18_432, 2048, 18_888), 456);
    // Chunk strictly past `ingest_from` skips nothing.
    assert_eq!(draft_ingest_skip(20_480, 520, 18_888), 0);
}
