use super::super::geometry::{ProgramGeometry, optimal_chunk_len};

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

#[test]
fn a_wide_prompt_graph_is_stepped_so_long_prompts_pad_little() {
    let widths =
        |wide, narrow| ProgramGeometry::from_flags(1, wide, narrow, false, true).prompt_widths();
    let ladder = widths(2048, 128);
    for rows in 1025..=2048_usize {
        let width = ladder.iter().copied().filter(|&width| width >= rows).min();
        assert!(width.is_some_and(|width| width - rows < 128), "{rows} rows");
    }
    assert!(ladder.array_windows().all(|&[a, b]| a > b));
    assert_eq!(ladder.last(), Some(&128));
    // A narrow ladder only halves, and a lone graph keeps its width.
    assert_eq!(widths(512, 128), [512, 256, 128]);
    assert_eq!(widths(2048, 0), [2048]);
    // No step falls to or below the narrow graph, on or off the step grid.
    assert_eq!(widths(1024, 768), [1024, 960, 896, 832, 768]);
    assert_eq!(
        widths(2048, 1216),
        [2048, 1920, 1792, 1664, 1536, 1408, 1280, 1216]
    );
    let geometry = ProgramGeometry::from_flags(1, 2048, 128, false, true);
    assert_eq!(geometry.stepped_graphs(), 7);
    assert!(!geometry.stepped(2048) && !geometry.stepped(1024));
}

#[test]
fn prompt_ladder_above_2048_steps_coarsely_and_splits_every_tail_cleanly() {
    let widths =
        |wide, narrow| ProgramGeometry::from_flags(1, wide, narrow, false, true).prompt_widths();
    let ladder = widths(4096, 64);
    assert_eq!(
        ladder,
        [
            4096, 3072, 2048, 1920, 1792, 1664, 1536, 1408, 1280, 1152, 1024, 512, 256, 128, 64
        ]
    );
    assert!(ladder.array_windows().all(|&[a, b]| a > b));

    // Only one coarse intermediate rung (3072) is added between 2048 and 4096, while every
    // <= 2048 stepped rung stays intact.
    let geometry = ProgramGeometry::from_flags(1, 4096, 64, false, true);
    assert_eq!(geometry.stepped_graphs(), 8);
    assert!(geometry.stepped(3072));
    assert!(geometry.stepped(1920) && geometry.stepped(1152));
    assert!(!geometry.stepped(4096) && !geometry.stepped(2048) && !geometry.stepped(1024));
    assert!(!geometry.stepped(512) && !geometry.stepped(64));

    // Boundary narrow widths above 1024 truncate cleanly without duplicates.
    assert_eq!(widths(4096, 2048), [4096, 3072, 2048]);
    assert_eq!(widths(4096, 3584), [4096, 3584]);
    assert_eq!(widths(4096, 0), [4096]);

    // Verify ascending rungs split wasteful tails cleanly and cover every prompt length.
    let mut ascending = ladder;
    ascending.reverse();
    assert_eq!(optimal_chunk_len(&ascending, 2100), 2048);
    assert_eq!(optimal_chunk_len(&ascending, 2500), 2048);
    assert_eq!(optimal_chunk_len(&ascending, 2800), 2800);
    assert_eq!(optimal_chunk_len(&ascending, 3100), 3072);
    assert_eq!(optimal_chunk_len(&ascending, 3500), 3072);
    assert_eq!(optimal_chunk_len(&ascending, 3800), 3800);
    assert_eq!(optimal_chunk_len(&ascending, 8192), 4096);
    for prompt_len in [1, 65, 1800, 2100, 3072, 3308, 4096, 6500, 16_384, 21_000] {
        let mut remaining = prompt_len;
        let mut total = 0usize;
        while remaining > 0 {
            let chunk = optimal_chunk_len(&ascending, remaining);
            assert!(chunk > 0 && chunk <= 4096 && chunk <= remaining);
            assert!(ascending.iter().any(|&rung| rung >= chunk));
            total += chunk;
            remaining -= chunk;
        }
        assert_eq!(total, prompt_len);
    }
}
