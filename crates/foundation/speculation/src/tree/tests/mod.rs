use super::*;

#[test]
fn validates_tree_invariants_and_ancestor_masks() {
    let tree = DraftTree::new(
        vec![10, 11, 12, 13, 14],
        vec![-1, 0, 0, 1, 2],
        vec![0, 1, 1, 2, 2],
    )
    .expect("valid tree");
    assert_eq!(tree.ancestor_mask(0).expect("mask 0"), 0b00001);
    assert_eq!(tree.ancestor_mask(1).expect("mask 1"), 0b00011);
    assert_eq!(tree.ancestor_mask(2).expect("mask 2"), 0b00101);
    assert_eq!(tree.ancestor_mask(3).expect("mask 3"), 0b01011);
    assert_eq!(tree.ancestor_mask(4).expect("mask 4"), 0b10101);
    assert!(tree.ancestor_mask(5).is_err());

    assert!(DraftTree::new(vec![], vec![], vec![]).is_err());
    assert!(DraftTree::new(vec![1, 2], vec![0, 0], vec![0, 1]).is_err());
    assert!(DraftTree::new(vec![1, 2], vec![-1, 1], vec![0, 1]).is_err());
    assert!(DraftTree::new(vec![1, 2], vec![-1, 0], vec![0, 2]).is_err());
}

#[test]
fn walks_greedy_branches_correctly() {
    // Root 10 -> {1: 11 -> {3: 13}, 2: 12 -> {4: 14}}
    let tree = DraftTree::new(
        vec![10, 11, 12, 13, 14],
        vec![-1, 0, 0, 1, 2],
        vec![0, 1, 1, 2, 2],
    )
    .expect("valid tree");
    // Immediate reject at root
    assert_eq!(
        tree.walk_greedy(&[99, 13, 14, 15, 16]).expect("walk"),
        (vec![0], 99)
    );
    // Select branch 0 -> 2 -> 4, bonus 77
    assert_eq!(
        tree.walk_greedy(&[12, 13, 14, 15, 77]).expect("walk"),
        (vec![0, 2, 4], 77)
    );
    // Partial branch 0 -> 1, reject 13
    assert_eq!(
        tree.walk_greedy(&[11, 88, 14, 15, 77]).expect("walk"),
        (vec![0, 1], 88)
    );
}

#[test]
fn best_first_tree_handles_branching_and_tie_breaking() {
    // rows = 2, k = 2, slots = 3, budget = 4
    let idx = |row: usize, slot: usize, cand: usize| (row * 3 + slot) * 2 + cand;
    let mut scores = vec![-10.0_f32; 2 * 3 * 2];
    // Root slot (row 0, slot 2): candidates 0 and 1 tie at -0.5; smaller rank (0) wins first.
    scores[idx(0, 2, 0)] = -0.5;
    scores[idx(0, 2, 1)] = -0.5;
    // Child of rank 0 at row 1 (slot 0): candidate 0 has -0.1 (cum -0.6).
    scores[idx(1, 0, 0)] = -0.1;
    // Child of rank 1 at row 1 (slot 1): candidate 1 has -2.0 (cum -2.5).
    scores[idx(1, 1, 1)] = -2.0;
    let ids = vec![101, 102, 201, 202];
    let tree = build_best_first_tree(&scores, &ids, 99, 2, 2, 4).expect("tree");
    // node 0: seed 99
    // node 1: row 0 rank 0 (101), cum -0.5, parent 0
    // node 2: row 0 rank 1 (102), cum -0.5, parent 0 (beats -0.6!)
    // node 3: row 1 slot 0 rank 0 (201), cum -0.6, parent 1
    assert_eq!(tree.tokens, vec![99, 101, 102, 201]);
    assert_eq!(tree.parents, vec![-1, 0, 0, 1]);
    assert_eq!(tree.depths, vec![0, 1, 1, 2]);
}

#[test]
fn scalar_lattice_scorer_outputs_finite_normalized_log_probs() {
    let shape = LatticeShape {
        depth: 2,
        candidates: 2,
        hidden_input_dim: 4,
        proj_rank: 2,
        mlp_hidden: 4,
        hidden_features: 2,
    };
    let ns = shape.slots();
    let vocab = 6;
    let unary = vec![0.1; vocab];
    let child = vec![0.2; vocab * shape.proj_rank];
    let parent = vec![0.3; vocab * shape.proj_rank];
    let w_hidden = vec![0.1; shape.proj_rank * shape.hidden_input_dim];
    let m_weight = vec![0.05; shape.proj_rank * shape.proj_rank];
    let w_mix = vec![0.05; shape.hidden_features * shape.proj_rank];
    let mlp0_weight = vec![0.01; shape.mlp_hidden * shape.mlp_input_dim()];
    let mlp0_bias = vec![0.0; shape.mlp_hidden];
    let mlp2_weight = vec![0.01; shape.mlp_output_dim() * shape.mlp_hidden];
    let mlp2_bias = vec![0.0; shape.mlp_output_dim()];
    let q_rank = vec![0.05; 2 * ns];
    let log_a = vec![0.0; shape.depth];
    let t_bias = vec![0.0; shape.depth * ns * shape.candidates];
    let eq = vec![0.1; shape.depth];
    let bn = vec![0.0; shape.depth];
    let g = vec![0.5; shape.depth * shape.proj_rank];
    let gh = vec![0.1; shape.depth * shape.proj_rank];
    let weights = LatticeWeights {
        shape,
        unary: &unary,
        child: &child,
        parent: &parent,
        w_hidden: &w_hidden,
        m_weight: &m_weight,
        w_mix: &w_mix,
        mlp0_weight: &mlp0_weight,
        mlp0_bias: &mlp0_bias,
        mlp2_weight: &mlp2_weight,
        mlp2_bias: &mlp2_bias,
        q_rank: &q_rank,
        log_a: &log_a,
        t_bias: &t_bias,
        eq: &eq,
        bn: &bn,
        g: &g,
        gh: &gh,
    };
    let ids = vec![1, 2, 2, 3];
    let lp = vec![-0.3, -1.5, -0.5, -1.2];
    let hidden = vec![1.0, -0.5, 0.25, 0.75, -0.2, 0.8, 0.4, -0.6];
    let out = score_lattice_reference(&weights, &ids, &lp, 0, &hidden).expect("scores");
    assert_eq!(out.len(), shape.depth * ns * shape.candidates);
    for row in out.chunks_exact(shape.candidates) {
        assert!(row.iter().all(|v| v.is_finite() && *v <= 0.0));
        let mass: f32 = row.iter().map(|v| v.exp()).sum();
        assert!(mass > 0.0 && mass < 1.0, "mass={mass}");
    }
    let tree =
        build_best_first_tree(&out, &ids, 0, shape.depth, shape.candidates, 3).expect("build tree");
    assert_eq!(tree.len(), 3);
}
