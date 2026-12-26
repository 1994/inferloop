use super::super::super::execution::{draft_ingest_skip, draft_window_end};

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

/// Every row of the ring window before a snapshot boundary and before the prompt's end reaches
/// the ring, wherever the chunks fall.
#[test]
fn chunks_before_a_snapshot_boundary_fill_the_window_it_copies() {
    const RING: usize = 600;
    const TOTAL: usize = 1500;
    for boundary in [100, 700, 1024, 1100, 1488] {
        let mut ingested = [false; TOTAL];
        for (position, count) in [(0, 512), (512, 512), (1024, TOTAL - 1024)] {
            let end = position + count;
            let mut ingest = |rows_end: usize, window_end: usize| {
                let from = window_end.saturating_sub(RING);
                let skip = draft_ingest_skip(position, rows_end - position, from);
                ingested[position + skip..rows_end].fill(true);
            };
            if (position + 1..=end).contains(&boundary) {
                ingest(boundary, boundary);
            }
            ingest(end, draft_window_end(Some(boundary), end, TOTAL, None));
            if (position + 1..=end).contains(&boundary) {
                let window = boundary.saturating_sub(RING)..boundary;
                assert!(
                    ingested[window].iter().all(|&row| row),
                    "boundary {boundary}"
                );
            }
        }
        assert!(ingested[TOTAL - RING..].iter().all(|&row| row));
    }
}

#[test]
fn prefill_span_exposes_full_prompt_end_for_sliding_window_skip() {
    use infer_ir::{ExecutionInput, OutputReadout, TokenBuffer};
    let full = TokenBuffer::from(vec![42u32; 21_000]);
    let chunk0 = ExecutionInput::Prefill {
        span: full.span(0..2048).expect("valid chunk"),
        readout: OutputReadout::None,
    };
    let chunk_mid = ExecutionInput::Prefill {
        span: full.span(8192..10240).expect("valid mid chunk"),
        readout: OutputReadout::None,
    };
    assert_eq!(chunk0.prompt_end(2048), 21_000);
    assert_eq!(chunk_mid.prompt_end(10240), 21_000);
    assert_eq!(
        draft_ingest_skip(0, 2048, chunk0.prompt_end(2048).saturating_sub(2056)),
        2048
    );
    assert_eq!(
        draft_ingest_skip(8192, 2048, chunk_mid.prompt_end(10240).saturating_sub(2056)),
        2048
    );
    let decode = ExecutionInput::Decode {
        position: 21_000,
        token: 7,
    };
    assert_eq!(decode.prompt_end(21_001), 21_001);
}

#[test]
fn intermediate_granularity_fills_checkpoint_windows_and_skips_gaps() {
    const RING: usize = 2080;
    const GRANULARITY: usize = 4096;
    const PROMPT_LEN: usize = 10_000;
    const CHUNK: usize = 1024;

    let mut ingested = vec![false; PROMPT_LEN];
    let mut position = 0usize;
    while position < PROMPT_LEN {
        let count = CHUNK.min(PROMPT_LEN - position);
        let end = position + count;
        let target = draft_window_end(None, end, PROMPT_LEN, Some(GRANULARITY));
        let from = target.saturating_sub(RING);
        let skip = draft_ingest_skip(position, count, from);
        ingested[position + skip..end].fill(true);
        position = end;
    }
    // Pre-window prefixes before 4096 and 8192 stay skipped.
    assert!(ingested[..2016].iter().all(|&row| !row));
    assert!(ingested[4096..6112].iter().all(|&row| !row));
    // Every checkpoint window and the prompt tail are fully covered.
    for covered in [4096usize, 8192, PROMPT_LEN] {
        assert!(
            ingested[covered - RING..covered].iter().all(|&row| row),
            "checkpoint {covered} missing ring rows"
        );
    }
    // Without intermediate caching, only the final ring window is ingested.
    let mut tail_only = vec![false; PROMPT_LEN];
    let mut pos = 0usize;
    while pos < PROMPT_LEN {
        let count = CHUNK.min(PROMPT_LEN - pos);
        let end = pos + count;
        let target = draft_window_end(None, end, PROMPT_LEN, None);
        let skip = draft_ingest_skip(pos, count, target.saturating_sub(RING));
        tail_only[pos + skip..end].fill(true);
        pos = end;
    }
    assert!(tail_only[..PROMPT_LEN - RING].iter().all(|&row| !row));
    assert!(tail_only[PROMPT_LEN - RING..].iter().all(|&row| row));
}
