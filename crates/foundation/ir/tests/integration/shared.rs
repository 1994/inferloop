//! Shared program parts compare by value, and by identity where that is enough.
use infer_ir::Shared;
use std::cell::Cell;

/// Counts how often its value is looked at.
#[derive(Clone)]
struct Costly<'a>(u32, &'a Cell<u32>);

impl PartialEq for Costly<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.1.set(self.1.get() + 1);
        self.0 == other.0
    }
}

#[test]
fn clones_compare_without_reading_the_value() {
    let reads = Cell::new(0);
    let first = Shared::from(Costly(7, &reads));
    let mut equal = Shared::from(Costly(7, &reads));
    let mut other = Shared::from(Costly(8, &reads));
    assert!(first == first.clone());
    assert_eq!(reads.get(), 0);
    assert!(first == equal && first != other);
    assert_eq!(reads.get(), 2);
    equal.unify(&first);
    other.unify(&first);
    reads.set(0);
    assert!(first == equal);
    assert_eq!(reads.get(), 0);
    assert!(first != other, "unequal values stay apart");
}

#[test]
fn mutation_detaches_a_clone() {
    let first = Shared::from(vec![1, 2]);
    let mut changed = first.clone();
    changed.push(3);
    assert_eq!(*first, [1, 2]);
    assert_eq!(*changed, [1, 2, 3]);
    assert!(!first.same(&changed));
}
