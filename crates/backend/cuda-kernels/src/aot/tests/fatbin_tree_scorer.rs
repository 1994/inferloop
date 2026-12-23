use crate::aot::kernels;
use crate::aot::runtime::{Allocation, Device};
use crate::contract::draft::{
    DraftTreeBuildBestFirst, DraftTreeLayerNorm, DraftTreeLogSoftmaxTopK, DraftTreePrepareVerify,
    DraftTreeRmsTail, DraftTreeScoreLattice, DraftTreeSortLattice,
};
use crate::contract::recording::Recording;
use infer_core::Result;
use infer_speculation::{
    DraftTree, LatticeShape, LatticeWeights, build_best_first_tree, score_lattice_reference,
};

const TOL: f32 = 1e-4;
const NORM_EPS: f32 = 1e-5;
const DEPTH: usize = 3;
const CANDS: usize = 4;
const SLOTS: usize = CANDS + 1;
const HIDDEN_IN: usize = 8;
const PROJ_RANK: usize = 4;
const MLP_HIDDEN: usize = 8;
const HIDDEN_FEATS: usize = 4;
const VOCAB: usize = 12;
const BUDGET: usize = 8;

fn run_graph(device: &Device, record: impl FnOnce(&Recording<'_>) -> Result<()>) -> Result<()> {
    let graph = device.capture(record)?;
    device.submit(&graph)?;
    device.synchronize()
}

fn matvec(weight: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            weight[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(&a, &b)| a * b)
                .sum()
        })
        .collect()
}

fn norm_rows_ref(input: &[f32], rows: usize, dim: usize, layer_norm: bool) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    for r in 0..rows {
        let src = &input[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let count = f32::from(u16::try_from(dim).expect("dim fits u16"));
        let mean = if layer_norm {
            src.iter().sum::<f32>() / count
        } else {
            0.0
        };
        let var = src.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / count;
        let inv = 1.0 / (var + NORM_EPS).sqrt();
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = (s - mean) * inv;
        }
    }
    out
}

fn assert_close(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label} length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && (g - w).abs() <= TOL,
            "{label}[{i}]: got {g}, want {w}"
        );
    }
}

fn wave(len: usize, salt: f32) -> Vec<f32> {
    (0..len)
        .map(|i| {
            let bucket = f32::from(u16::try_from((i * 37 + 13) % 97).expect("bucket"));
            (bucket - 48.0) / 160.0 + salt
        })
        .collect()
}

struct ScorerFixture {
    hidden: Vec<f32>,
    lp: Vec<f32>,
    ids_u32: Vec<u32>,
    root_u32: u32,
    unary: Vec<f32>,
    child: Vec<f32>,
    parent: Vec<f32>,
    w_hidden: Vec<f32>,
    m_weight: Vec<f32>,
    w_mix: Vec<f32>,
    mlp0_w: Vec<f32>,
    mlp0_b: Vec<f32>,
    mlp2_w: Vec<f32>,
    mlp2_b: Vec<f32>,
    q_rank: Vec<f32>,
    log_a: Vec<f32>,
    t_bias: Vec<f32>,
    eq: Vec<f32>,
    bn: Vec<f32>,
    g: Vec<f32>,
    gh: Vec<f32>,
}

fn build_fixture(shape: LatticeShape) -> ScorerFixture {
    let lp = (0..DEPTH * CANDS)
        .map(|i| 0.3_f32.mul_add(-f32::from(u16::try_from(i % CANDS).expect("cand")), -0.4))
        .collect();
    let ids_u32 = (0..DEPTH * CANDS)
        .map(|i| u32::try_from((i * 3 + 1) % VOCAB).expect("id"))
        .collect();
    ScorerFixture {
        hidden: wave(DEPTH * HIDDEN_IN, 0.05),
        lp,
        ids_u32,
        root_u32: 2,
        unary: wave(VOCAB, 0.01),
        child: wave(VOCAB * PROJ_RANK, 0.02),
        parent: wave(VOCAB * PROJ_RANK, -0.01),
        w_hidden: wave(PROJ_RANK * HIDDEN_IN, 0.0),
        m_weight: wave(PROJ_RANK * PROJ_RANK, 0.0),
        w_mix: wave(HIDDEN_FEATS * PROJ_RANK, 0.0),
        mlp0_w: wave(MLP_HIDDEN * shape.mlp_input_dim(), 0.0),
        mlp0_b: wave(MLP_HIDDEN, 0.01),
        mlp2_w: wave(shape.mlp_output_dim() * MLP_HIDDEN, 0.0),
        mlp2_b: wave(shape.mlp_output_dim(), -0.01),
        q_rank: wave(2 * SLOTS, 0.02),
        log_a: wave(DEPTH, 0.0),
        t_bias: wave(DEPTH * SLOTS * CANDS, 0.0),
        eq: wave(DEPTH, 0.05),
        bn: wave(DEPTH, 0.0),
        g: wave(DEPTH * PROJ_RANK, 0.1),
        gh: wave(DEPTH * PROJ_RANK, -0.05),
    }
}

struct NormOutputs {
    d_lp: Allocation<f32>,
    d_none: Allocation<f32>,
    d_proj_hidden: Allocation<f32>,
    mixed_cpu: Vec<f32>,
    feats_cpu: Vec<f32>,
}

fn check_norms_and_project(device: &Device, f: &ScorerFixture) -> NormOutputs {
    let draft = kernels(0).draft;
    let norm_ref = norm_rows_ref(&f.hidden, DEPTH, HIDDEN_IN, false);
    let mut raw_cpu = Vec::with_capacity(DEPTH * PROJ_RANK);
    for j in 0..DEPTH {
        raw_cpu.extend(matvec(
            &f.w_hidden,
            PROJ_RANK,
            HIDDEN_IN,
            &norm_ref[j * HIDDEN_IN..(j + 1) * HIDDEN_IN],
        ));
    }
    let hp_ref = norm_rows_ref(&raw_cpu, DEPTH, PROJ_RANK, true);
    let mut mixed_cpu = Vec::with_capacity(DEPTH * PROJ_RANK);
    let mut feats_cpu = Vec::with_capacity(DEPTH * HIDDEN_FEATS);
    for j in 0..DEPTH {
        let hp_j = &hp_ref[j * PROJ_RANK..(j + 1) * PROJ_RANK];
        mixed_cpu.extend(matvec(&f.m_weight, PROJ_RANK, PROJ_RANK, hp_j));
        feats_cpu.extend(matvec(&f.w_mix, HIDDEN_FEATS, PROJ_RANK, hp_j));
    }
    let d_hidden = device.upload(f.hidden.clone()).expect("hidden");
    let d_lp = device.upload(f.lp.clone()).expect("lp");
    let d_norm = device.zeros::<f32>(DEPTH * HIDDEN_IN).expect("norm");
    let d_none = device.zeros::<f32>(DEPTH).expect("none");
    let d_raw = device.upload(raw_cpu).expect("raw");
    let d_proj_hidden = device.zeros::<f32>(DEPTH * PROJ_RANK).expect("hp");
    run_graph(device, |rec| {
        draft.tree_rms_tail(
            rec,
            DraftTreeRmsTail {
                norm_out: d_norm.buffer(),
                none_out: d_none.buffer(),
                hidden: d_hidden.buffer(),
                log_probs: d_lp.buffer(),
                depth: DEPTH,
                hidden_dim: HIDDEN_IN,
                candidates: CANDS,
            },
        )?;
        draft.tree_layer_norm(
            rec,
            DraftTreeLayerNorm {
                out: d_proj_hidden.buffer(),
                input: d_raw.buffer(),
                depth: DEPTH,
                dim: PROJ_RANK,
            },
        )
    })
    .expect("norm graph");
    assert_close(&device.read(&d_norm).expect("read norm"), &norm_ref, "rms");
    assert_close(
        &device.read(&d_proj_hidden).expect("read hp"),
        &hp_ref,
        "ln",
    );
    NormOutputs {
        d_lp,
        d_none,
        d_proj_hidden,
        mixed_cpu,
        feats_cpu,
    }
}

struct DeviceLatticeWeights {
    unary: Allocation<f32>,
    child: Allocation<f32>,
    parent: Allocation<f32>,
    m0w: Allocation<f32>,
    m0b: Allocation<f32>,
    m2w: Allocation<f32>,
    m2b: Allocation<f32>,
    q: Allocation<f32>,
    log_a: Allocation<f32>,
    tb: Allocation<f32>,
    eq: Allocation<f32>,
    bn: Allocation<f32>,
    g: Allocation<f32>,
    gh: Allocation<f32>,
}

fn upload_lattice_weights(device: &Device, f: &ScorerFixture) -> DeviceLatticeWeights {
    DeviceLatticeWeights {
        unary: device.upload(f.unary.clone()).expect("unary"),
        child: device.upload(f.child.clone()).expect("child"),
        parent: device.upload(f.parent.clone()).expect("parent"),
        m0w: device.upload(f.mlp0_w.clone()).expect("m0w"),
        m0b: device.upload(f.mlp0_b.clone()).expect("m0b"),
        m2w: device.upload(f.mlp2_w.clone()).expect("m2w"),
        m2b: device.upload(f.mlp2_b.clone()).expect("m2b"),
        q: device.upload(f.q_rank.clone()).expect("q"),
        log_a: device.upload(f.log_a.clone()).expect("log_a"),
        tb: device.upload(f.t_bias.clone()).expect("t_bias"),
        eq: device.upload(f.eq.clone()).expect("eq"),
        bn: device.upload(f.bn.clone()).expect("bn"),
        g: device.upload(f.g.clone()).expect("g"),
        gh: device.upload(f.gh.clone()).expect("gh"),
    }
}

fn assert_tree_outputs(
    device: &Device,
    d_out: &Allocation<f32>,
    d_toks: &Allocation<i32>,
    d_pars: &Allocation<i32>,
    d_deps: &Allocation<i32>,
    want_scores: &[f32],
    want_tree: &DraftTree,
) {
    assert_close(
        &device.read(d_out).expect("read out"),
        want_scores,
        "lattice",
    );
    let got_toks: Vec<u32> = device
        .read(d_toks)
        .expect("toks")
        .into_iter()
        .map(|v| u32::try_from(v).expect("u32 tok"))
        .collect();
    let got_pars = device.read(d_pars).expect("pars");
    let got_deps: Vec<u32> = device
        .read(d_deps)
        .expect("deps")
        .into_iter()
        .map(|v| u32::try_from(v).expect("u32 depth"))
        .collect();
    assert_eq!(got_toks, want_tree.tokens);
    assert_eq!(got_pars, want_tree.parents);
    assert_eq!(got_deps, want_tree.depths);
}

fn check_lattice_and_tree(
    device: &Device,
    f: &ScorerFixture,
    norms: NormOutputs,
    want_scores: &[f32],
    want_tree: &DraftTree,
) {
    let draft = kernels(0).draft;
    let lattice = DEPTH * SLOTS * CANDS;
    let ids_signed: Vec<i32> = f
        .ids_u32
        .iter()
        .map(|&v| i32::try_from(v).expect("i32 id"))
        .collect();
    let d_out = device.zeros::<f32>(lattice).expect("out");
    let d_ids = device.upload(ids_signed).expect("ids");
    let d_root = device
        .upload(vec![i32::try_from(f.root_u32).expect("root")])
        .expect("root");
    let d_mixed = device.upload(norms.mixed_cpu).expect("mixed");
    let d_feats = device.upload(norms.feats_cpu).expect("feats");
    let w = upload_lattice_weights(device, f);
    let d_srank = device.zeros::<i32>(lattice).expect("srank");
    let d_sscore = device.zeros::<f32>(lattice).expect("sscore");
    let d_toks = device.zeros::<i32>(BUDGET).expect("toks");
    let d_pars = device.zeros::<i32>(BUDGET).expect("pars");
    let d_deps = device.zeros::<i32>(BUDGET).expect("deps");

    run_graph(device, |rec| {
        draft.tree_score_lattice(
            rec,
            DraftTreeScoreLattice {
                out: d_out.buffer(),
                ids: d_ids.buffer(),
                log_probs: norms.d_lp.buffer(),
                root: d_root.buffer(),
                none_log: norms.d_none.buffer(),
                hp: norms.d_proj_hidden.buffer(),
                mixed: d_mixed.buffer(),
                hidden_feats: d_feats.buffer(),
                unary: w.unary.buffer(),
                child_emb: w.child.buffer(),
                parent_emb: w.parent.buffer(),
                mlp0_w: w.m0w.buffer(),
                mlp0_b: w.m0b.buffer(),
                mlp2_w: w.m2w.buffer(),
                mlp2_b: w.m2b.buffer(),
                q_rank: w.q.buffer(),
                log_a: w.log_a.buffer(),
                t_bias: w.tb.buffer(),
                eq_w: w.eq.buffer(),
                bn_w: w.bn.buffer(),
                g_w: w.g.buffer(),
                gh_w: w.gh.buffer(),
                depth: DEPTH,
                candidates: CANDS,
                proj_rank: PROJ_RANK,
                mlp_hidden: MLP_HIDDEN,
                hidden_feats_dim: HIDDEN_FEATS,
            },
        )?;
        draft.tree_sort_lattice(
            rec,
            DraftTreeSortLattice {
                out_ranks: d_srank.buffer(),
                out_scores: d_sscore.buffer(),
                scores: d_out.buffer(),
                depth: DEPTH,
                candidates: CANDS,
            },
        )?;
        draft.tree_build_best_first(
            rec,
            DraftTreeBuildBestFirst {
                out_tokens: d_toks.buffer(),
                out_parents: d_pars.buffer(),
                out_depths: d_deps.buffer(),
                srank: d_srank.buffer(),
                sscore: d_sscore.buffer(),
                ids: d_ids.buffer(),
                seed: d_root.buffer(),
                rows: DEPTH,
                candidates: CANDS,
                budget: BUDGET,
            },
        )
    })
    .expect("lattice graph");

    assert_tree_outputs(
        device,
        &d_out,
        &d_toks,
        &d_pars,
        &d_deps,
        want_scores,
        want_tree,
    );
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn fatbin_tree_scorer_matches_cpu_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let shape = LatticeShape {
        depth: DEPTH,
        candidates: CANDS,
        hidden_input_dim: HIDDEN_IN,
        proj_rank: PROJ_RANK,
        mlp_hidden: MLP_HIDDEN,
        hidden_features: HIDDEN_FEATS,
    };
    let f = build_fixture(shape);
    let ref_weights = LatticeWeights {
        shape,
        unary: &f.unary,
        child: &f.child,
        parent: &f.parent,
        w_hidden: &f.w_hidden,
        m_weight: &f.m_weight,
        w_mix: &f.w_mix,
        mlp0_weight: &f.mlp0_w,
        mlp0_bias: &f.mlp0_b,
        mlp2_weight: &f.mlp2_w,
        mlp2_bias: &f.mlp2_b,
        q_rank: &f.q_rank,
        log_a: &f.log_a,
        t_bias: &f.t_bias,
        eq: &f.eq,
        bn: &f.bn,
        g: &f.g,
        gh: &f.gh,
    };
    let want_scores =
        score_lattice_reference(&ref_weights, &f.ids_u32, &f.lp, f.root_u32, &f.hidden)
            .expect("ref");
    let want_tree =
        build_best_first_tree(&want_scores, &f.ids_u32, f.root_u32, DEPTH, CANDS, BUDGET)
            .expect("tree");

    let norms = check_norms_and_project(&device, &f);
    check_lattice_and_tree(&device, &f, norms, &want_scores, &want_tree);
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn fatbin_tree_log_softmax_topk_matches_scalar_reference() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = kernels(0).draft;
    let slots = 2_usize;
    let depth = 2_usize;
    let budget = depth + 1;
    let vocab = 300_usize;
    let k = 8_usize;
    let mask_id = 7_usize;
    let mut logits = vec![0.0_f32; slots * budget * vocab];
    for (i, slot) in logits.iter_mut().enumerate() {
        let bucket = f32::from(u16::try_from((i * 73 + 19) % 101).expect("bucket"));
        *slot = (bucket - 50.0) * 0.08;
    }
    // Put a massive logit on the masked token to confirm suppression before softmax.
    logits[vocab + mask_id] = 50.0;
    // Create an exact tie to verify deterministic smaller-ID tie breaking.
    logits[2 * vocab + 40] = 6.0;
    logits[2 * vocab + 12] = 6.0;
    let prefix_lens = vec![5_i32, -1];
    let d_logits = device.upload(logits.clone()).expect("logits");
    let d_prefix = device.upload(prefix_lens).expect("prefix");
    let d_ids = device.zeros::<i32>(slots * depth * k).expect("ids");
    let d_lp = device.zeros::<f32>(slots * depth * k).expect("lp");
    run_graph(&device, |rec| {
        draft.tree_log_softmax_topk(
            rec,
            DraftTreeLogSoftmaxTopK {
                out_ids: d_ids.buffer(),
                out_log_probs: d_lp.buffer(),
                logits: d_logits.buffer(),
                prefix_lens: d_prefix.buffer(),
                slots,
                depth,
                budget,
                vocab,
                candidates: k,
                mask_token_id: i32::try_from(mask_id).expect("mask id"),
            },
        )
    })
    .expect("topk graph");
    let got_ids = device.read(&d_ids).expect("ids");
    let got_lp = device.read(&d_lp).expect("lp");
    for pos in 0..depth {
        let row = &logits[(pos + 1) * vocab..(pos + 2) * vocab];
        let mut pairs: Vec<(usize, f32)> = row
            .iter()
            .enumerate()
            .filter(|&(col, _)| col != mask_id)
            .map(|(col, &v)| (col, v))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_v = pairs[0].1;
        let lse = max_v
            + pairs
                .iter()
                .map(|&(_, v)| (v - max_v).exp())
                .sum::<f32>()
                .ln();
        for c in 0..k {
            let want_id = i32::try_from(pairs[c].0).expect("tok");
            let want_lp = pairs[c].1 - lse;
            assert_eq!(got_ids[pos * k + c], want_id, "pos {pos} c {c}");
            assert!(
                (got_lp[pos * k + c] - want_lp).abs() <= TOL,
                "pos {pos} c {c}: got {}, want {want_lp}",
                got_lp[pos * k + c]
            );
        }
    }
    assert!(
        got_ids[depth * k..].iter().all(|&v| v == 0),
        "inactive slot ids must stay untouched"
    );
}

#[test]
#[ignore = "cuda-device: requires CUDA hardware; run under safe-run"]
fn fatbin_tree_prepare_verify_builds_masks_and_metadata() {
    let (device, _) = Device::open(0).expect("open CUDA device 0");
    let draft = kernels(0).draft;
    let slots = 2_usize;
    let budget = 5_usize;
    let tree_tokens = vec![10_i32, 11, 12, 13, 14, 20, 21, 22, 23, 24];
    let tree_parents = vec![-1_i32, 0, 0, 1, 2, -1, 0, 0, 1, 2];
    let tree_depths = vec![0_i32, 1, 1, 2, 2, 0, 1, 1, 2, 2];
    let prefix_lens = vec![12_i32, -1];
    let rotary_bases = vec![40_i32, 99];
    let d_toks = device.upload(tree_tokens.clone()).expect("toks");
    let d_pars = device.upload(tree_parents).expect("pars");
    let d_deps = device.upload(tree_depths.clone()).expect("deps");
    let d_pref = device.upload(prefix_lens).expect("pref");
    let d_rope = device.upload(rotary_bases).expect("rope");
    let d_masks = device.zeros::<i32>(slots * budget).expect("masks");
    let d_meta = device.zeros::<i32>(slots * budget * 4).expect("meta");
    run_graph(&device, |rec| {
        draft.tree_prepare_verify(
            rec,
            DraftTreePrepareVerify {
                out_ancestor_masks: d_masks.buffer(),
                out_verify_metadata: d_meta.buffer(),
                tree_tokens: d_toks.buffer(),
                tree_parents: d_pars.buffer(),
                tree_depths: d_deps.buffer(),
                prefix_lens: d_pref.buffer(),
                rotary_bases: d_rope.buffer(),
                slots,
                budget,
            },
        )
    })
    .expect("prepare graph");
    let got_masks = device.read(&d_masks).expect("masks");
    let got_meta = device.read(&d_meta).expect("meta");
    assert_eq!(
        &got_masks[..budget],
        &[0b00001, 0b00011, 0b00101, 0b01011, 0b10101]
    );
    assert!(got_masks[budget..].iter().all(|&m| m == 0));
    for n in 0..budget {
        assert_eq!(
            &got_meta[n * 4..(n + 1) * 4],
            &[
                40 + tree_depths[n],
                tree_tokens[n],
                12 + i32::try_from(n).expect("n"),
                0
            ]
        );
        let off = (budget + n) * 4;
        assert_eq!(&got_meta[off..off + 4], &[0, 0, -1, 0]);
    }
}
