//! Encoding of a projection weight, the only property lowering reads of it.
use crate::mlp::ProjectionWeight;

/// The encoding of a projection weight, which is all the lowering reads of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::resident) enum Format {
    Dense,
    Fp8,
    Fp8Block,
    Fp4,
    GroupedInt,
}

impl Format {
    pub(in crate::resident) const fn of(weight: &ProjectionWeight) -> Self {
        match weight {
            ProjectionWeight::Dense(_) => Self::Dense,
            ProjectionWeight::Fp8(..) => Self::Fp8,
            ProjectionWeight::Fp8Block(..) => Self::Fp8Block,
            ProjectionWeight::Fp4(..) => Self::Fp4,
            ProjectionWeight::GroupedInt { .. } => Self::GroupedInt,
        }
    }
}
