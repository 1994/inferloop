use super::super::hazards::{Access, Hazards};
use infer_core::TensorId;

const A: Access = Access::Buffer(0x1000);
const B: Access = Access::Buffer(0x2000);
const C: Access = Access::Buffer(0x3000);

#[test]
fn independent_launches_share_a_barrier_interval() {
    let mut hazards = Hazards::default();
    // Two projections of one input write different outputs.
    assert!(!hazards.admit(&[A], &[B]));
    assert!(!hazards.admit(&[A], &[C]));
}

#[test]
fn reading_a_pending_write_waits() {
    let mut hazards = Hazards::default();
    assert!(!hazards.admit(&[A], &[B]));
    assert!(hazards.admit(&[B], &[C]));
    // The barrier ordered the first launch; only the second is pending now, so rewriting the
    // first one's output waits again only because the second still reads it.
    assert!(!hazards.admit(&[A], &[A]));
    assert!(hazards.admit(&[C], &[B]));
}

#[test]
fn overwriting_a_pending_read_or_write_waits() {
    let mut hazards = Hazards::default();
    assert!(!hazards.admit(&[A], &[B]));
    // A slot reused by the lifetime plan: writing what a running launch still reads.
    assert!(hazards.admit(&[C], &[A]));
    let mut hazards = Hazards::default();
    assert!(!hazards.admit(&[A], &[B]));
    assert!(hazards.admit(&[C], &[B]));
}

#[test]
fn launches_of_one_state_are_ordered() -> infer_core::Result<()> {
    let state = Access::State(TensorId::new(7)?);
    let mut hazards = Hazards::default();
    // A KV append then the attention that reads the appended page.
    assert!(!hazards.admit(&[A, state], &[state]));
    assert!(hazards.admit(&[A, state], &[B, state]));
    Ok(())
}

#[test]
fn a_reset_pass_starts_unordered() {
    let mut hazards = Hazards::default();
    assert!(!hazards.admit(&[A], &[B]));
    hazards.reset();
    assert!(!hazards.admit(&[B], &[C]));
}
