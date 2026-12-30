//! When a pass drafted before its step was scheduled serves the requests that arrive.
use super::super::{Ahead, BlockRequest, BlockSampling};

fn requests(slots: usize) -> Vec<BlockRequest> {
    (0..slots).map(|slot| request(slot, 7, 100)).collect()
}

const fn request(slot: usize, anchor: u32, position: usize) -> BlockRequest {
    BlockRequest {
        slot,
        ring: slot,
        anchor,
        position,
        sampling: None,
    }
}

fn ahead(requests: Vec<BlockRequest>) -> Ahead {
    Ahead {
        slots: requests.len(),
        requests,
    }
}

#[test]
fn finished_sequences_do_not_spoil_the_pass() {
    let pass = ahead(requests(8));
    assert!(pass.serves(&requests(3)));
}

#[test]
fn one_new_sequence_among_many_waits_a_step_and_among_few_does_not() {
    let pass = ahead(requests(9));
    assert!(pass.serves(&requests(10)));
    assert!(!pass.drafted(&requests(10)[9]));
    let pass = ahead(requests(1));
    assert!(!pass.serves(&requests(2)));
}

#[test]
fn a_block_from_another_token_or_position_is_drafted_anew() {
    let pass = ahead(requests(1));
    assert!(!pass.serves(&[request(0, 8, 100)]));
    assert!(!pass.serves(&[request(0, 7, 101)]));
}

#[test]
fn a_greedy_block_does_not_serve_a_sampled_request() {
    let pass = ahead(requests(1));
    let sampled = BlockRequest {
        sampling: Some(BlockSampling {
            temperature: 1.0,
            top_p: 1.0,
            seed: 0,
            request: 1,
        }),
        ..request(0, 7, 100)
    };
    assert!(!pass.serves(&[sampled]));
}

#[test]
fn a_ring_filled_by_another_prompt_loses_its_block() {
    // The new prompt may end at the same position and token as the old one.
    let mut pass = ahead(requests(2));
    pass.forget(1);
    assert!(pass.drafted(&requests(2)[0]));
    assert!(!pass.drafted(&requests(2)[1]));
}
