//! Block-residual topology: the executed layer applications and what a valid one requires.
use infer_ir::{Application, BlockResidual, GateUpRows, LogScale, Loop, MessageQueries};

const fn published() -> BlockResidual {
    BlockResidual {
        layers: 24,
        layers_per_block: 6,
        looped: Some(Loop {
            start: 6,
            end: 18,
            passes: 3,
            gate_rank: 64,
        }),
        conv_kernel: 4,
        relative_rank: 16,
        head_clip: 22.6,
        relative_clip: 8.0,
        log_scale: LogScale {
            alpha: 0.1,
            floor: 8192.0,
        },
        expert_softcaps: [4.0, 25.0],
        logit_softcap: 30.0,
        route_scale: 8.0,
        gate_up_rows: GateUpRows::Interleaved,
        message_queries: MessageQueries::Stacked,
    }
}

#[test]
fn the_loop_repeats_its_layers_between_the_leading_and_trailing_ones() {
    let applications: Vec<Application> = published().applications().collect();
    assert_eq!(applications.len(), 48);
    assert_eq!(applications[5], Application { layer: 5, pass: 0 });
    assert_eq!(applications[6], Application { layer: 6, pass: 0 });
    assert_eq!(applications[18], Application { layer: 6, pass: 1 });
    assert_eq!(applications[41], Application { layer: 17, pass: 2 });
    assert_eq!(applications[42], Application { layer: 18, pass: 0 });
    assert_eq!(applications[47], Application { layer: 23, pass: 0 });
}

#[test]
fn a_topology_must_match_the_mixers_and_close_blocks_at_the_loop_bounds() {
    let topology = published();
    assert!(topology.validate(48).is_ok());
    assert!(topology.validate(24).is_err());
    let mut off_block = published();
    off_block.looped = Some(Loop {
        start: 5,
        end: 18,
        passes: 3,
        gate_rank: 64,
    });
    assert!(off_block.validate(49).is_err());
    let mut uncapped = published();
    uncapped.logit_softcap = 0.0;
    assert!(uncapped.validate(48).is_err());
    let mut plain = published();
    plain.looped = None;
    assert_eq!(plain.applications().count(), 24);
    assert!(plain.validate(24).is_ok());
}
