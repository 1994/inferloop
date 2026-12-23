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
    let slots = 4_usize;
    let budget = 32_usize;
    let rank = 128_usize;
    let want = TreeScorerScratch::scratch_bytes(cfg).expect("scratch")
        + (slots as u64) * (budget as u64) * 4 * 4
        + (slots as u64) * (budget as u64) * (rank as u64) * 2;
    let got = weights::pooled_quote_bytes(Some(cfg), budget, rank, slots).expect("quote bytes");
    assert_eq!(got, want);
    assert_eq!(
        DraftQuote::fixed_bytes(
            &weights::QuoteOnly {
                cfg: Some(cfg),
                budget,
                rank,
            },
            16
        )
        .expect("fixed"),
        0
    );
}

#[test]
fn scale_and_pack_bf16_folds_lora_scale_exactly() {
    let vals = [1.5_f32, -0.25, 3.0, 0.0];
    let raw: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let packed = weights::scale_and_pack_bf16(&raw, infer_models::TensorDtype::F32, 2.0)
        .expect("pack scaled");
    let got: Vec<f32> = packed.iter().map(|h| h.to_f32()).collect();
    assert_eq!(got, vec![3.0, -0.5, 6.0, 0.0]);
}

#[test]
fn scratch_bytes_rejects_overflow() {
    let mut cfg = sample_config();
    cfg.depth = usize::MAX;
    assert!(TreeScorerScratch::scratch_bytes(cfg).is_err());
}
