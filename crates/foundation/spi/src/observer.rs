//! Observer extension contract.
use crate::event::SemanticEvent;

pub trait Observer {
    fn observe(&mut self, events: &[SemanticEvent]);
}
