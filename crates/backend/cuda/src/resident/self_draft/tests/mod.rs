use super::*;
use crate::resident::planning::draft_quote::DraftQuote;
use infer_models::LiteTreeConfig;

fn sample_config() -> LiteTreeConfig {
    LiteTreeConfig {
        candidates: 20,
        embed_dim: 5120,
        hidden_input_dim: 5120,
        depth: 31,
        mlp_hidden: 512,
        hidden_features: 32,
        proj_rank: 512,
        drop: 0.5,
        drop_h: 0.1,
    }
}

#[test]
fn scratch_bytes_matches_exact_official_geometry() {
    let cfg = sample_config();
    let d = 31_u64;
    let k = 20_u64;
    let ns = 21_u64;
    let budget = 32_u64;
    let lattice = d * ns * k; // 13_020
    let f32_elems = d * 5120 + d + 3 * d * 512 + d * 32 + 2 * lattice;
    let i32_elems = lattice + 3 * budget;
    let want = (f32_elems + i32_elems) * 4;
    let got = TreeScorerScratch::scratch_bytes(cfg).expect("scratch bytes");
    assert_eq!(got, want);
}

#[test]
fn pooled_quote_covers_scratch_tree_meta_and_adapter_intermediate() {
    let cfg = sample_config();
    let slots = 4_u64;
    let budget = 32_u64;
    let rank = 128_u64;
    let want = TreeScorerScratch::scratch_bytes(cfg).expect("scratch")
        + slots * budget * 4 * 4
        + slots * budget * rank * 2;
    let got =
        weights::pooled_quote_bytes(Some(cfg), budget as usize, rank as usize, slots as usize)
            .expect("quote bytes");
    assert_eq!(got, want);
    assert!(
        DraftQuote::fixed_bytes(
            &weights::QuoteOnly {
                cfg: Some(cfg),
                budget: 32,
                rank: 128,
            },
            16
        )
        .expect("fixed")
            == 0
    );
}
