//! Dense F32 tensors decoded into host memory.
use infer_core::{Error, Result};
use serde::{Deserialize, Serialize};

/// Row-major F32 tensor held in host memory, as decoded from any container format.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostTensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}
impl HostTensor {
    /// Checks that the payload holds exactly the shape's element count, all of them finite.
    /// # Errors
    /// Returns an invalid-input or invariant error if dimensions, identities, ranges, or ownership are inconsistent.
    pub fn validate(&self) -> Result<()> {
        let n = self
            .shape
            .iter()
            .try_fold(1usize, |n, d| n.checked_mul(*d))
            .ok_or_else(|| Error::invalid("tensor shape overflow"))?;
        if n != self.data.len() || self.data.iter().any(|v| !v.is_finite()) {
            return Err(Error::invalid("tensor payload shape/numerics mismatch"));
        }
        Ok(())
    }
}
