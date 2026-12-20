//! State extension contract.
use infer_core::{Error, Result, StableId, StateId};
use infer_ir::{ModelIr, StateRequirement};
use serde::{Deserialize, Serialize};
use std::fmt;
use std::num::NonZeroU64;

/// Opaque handle to a device-storage reservation issued by [`StateStorageProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AllocationId(NonZeroU64);

impl AllocationId {
    pub const ONE: Self = Self(NonZeroU64::MIN);

    /// # Errors
    /// Returns an invalid-input error when `raw` is zero.
    pub fn new(raw: u64) -> Result<Self> {
        Self::from_raw(raw)
    }

    #[must_use]
    pub const fn from_nonzero(raw: NonZeroU64) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u64 {
        self.0.get()
    }
}

impl StableId for AllocationId {
    fn from_raw(raw: u64) -> Result<Self> {
        NonZeroU64::new(raw)
            .map(Self)
            .ok_or_else(|| Error::invalid("IDs must be nonzero"))
    }

    fn raw(self) -> u64 {
        self.get()
    }
}

impl fmt::Display for AllocationId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}

pub trait SequenceStateProvider {
    /// # Errors
    /// Returns an invalid-input or unsupported error if the model has no valid state layout.
    fn requirements(&self, model: &ModelIr) -> Result<Vec<StateRequirement>>;
}
pub trait StateStorageProvider {
    /// # Errors
    /// Returns an invalid-input or capacity error if device storage cannot be reserved.
    fn reserve(&mut self, bytes: u64) -> Result<AllocationId>;
    /// # Errors
    /// Returns a not-found or invariant error for unknown allocations or inconsistent ownership.
    fn release(&mut self, allocation: AllocationId) -> Result<()>;
}
#[derive(Debug, Clone)]
pub struct TransferTicket {
    pub state: StateId,
    pub endpoint: String,
    pub opaque: Vec<u8>,
}
pub trait StateTransferProvider {
    /// # Errors
    /// Returns an unsupported, not-found, or backend error if the state cannot be exported to this endpoint.
    fn export(&self, state: StateId, endpoint: &str) -> Result<TransferTicket>;
    /// # Errors
    /// Returns an unsupported, invalid-input, or backend error if the transfer ticket cannot be imported.
    fn import(&self, ticket: &TransferTicket) -> Result<StateId>;
}
pub struct LocalOnlyTransfer;
impl StateTransferProvider for LocalOnlyTransfer {
    fn export(&self, state: StateId, endpoint: &str) -> Result<TransferTicket> {
        if endpoint != "local" {
            return Err(Error::unsupported("remote state transfer is not installed"));
        }
        Ok(TransferTicket {
            state,
            endpoint: endpoint.into(),
            opaque: Vec::new(),
        })
    }
    fn import(&self, ticket: &TransferTicket) -> Result<StateId> {
        if ticket.endpoint != "local" || !ticket.opaque.is_empty() {
            return Err(Error::unsupported("not a local state ticket"));
        }
        Ok(ticket.state)
    }
}
