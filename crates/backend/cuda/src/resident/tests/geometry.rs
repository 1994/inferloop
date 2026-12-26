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
    assert!(ladder.windows(2).all(|pair| pair[0] > pair[1]));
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
