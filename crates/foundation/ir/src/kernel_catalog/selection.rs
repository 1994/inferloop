//! What a compiled operation selects among: a family of interchangeable cells, the phases it
//! runs in and the constraints the operation itself fixes.
use super::cell::{CellFamily, NumericProfile, Phase, Phases};
use super::evaluate::{AttentionGeometry, CellScenario};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::num::NonZeroUsize;

/// Attention facts an operation fixes when it is compiled. Rows per launch and the KV page size
/// are chosen when the model loads, so they are not part of it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttentionConstraints {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Sliding-window width in tokens; full attention is `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<NonZeroUsize>,
}

impl AttentionConstraints {
    /// The geometry these constraints present before launch geometry is chosen.
    #[must_use]
    pub const fn geometry(self) -> AttentionGeometry {
        AttentionGeometry {
            query_heads: self.query_heads,
            kv_heads: self.kv_heads,
            head_dim: self.head_dim,
            lanes: None,
            page_tokens: None,
            window: self.window,
        }
    }
}

/// The cells one compiled operation selects among.
///
/// The numeric contract is not part of it: weights bind their encodings when the model loads,
/// and load-time resolution narrows the group to one cell per phase under that contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SelectionGroup {
    family: CellFamily,
    phases: Phases,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    attention: Option<AttentionConstraints>,
}

impl SelectionGroup {
    /// Cells of `family` serving every phase in `phases` under `attention`, when the operation
    /// attends. A group needs at least one phase; [`KernelCatalog::prove`] rejects one without.
    ///
    /// [`KernelCatalog::prove`]: super::KernelCatalog::prove
    #[must_use]
    pub const fn new(
        family: CellFamily,
        phases: Phases,
        attention: Option<AttentionConstraints>,
    ) -> Self {
        Self {
            family,
            phases,
            attention,
        }
    }

    /// The family whose cells are interchangeable for this operation.
    #[must_use]
    pub const fn family(&self) -> CellFamily {
        self.family
    }

    /// Phases the operation runs in; each needs an eligible cell.
    #[must_use]
    pub const fn phases(&self) -> Phases {
        self.phases
    }

    /// The attention facts the operation fixes, when it attends.
    #[must_use]
    pub const fn attention(&self) -> Option<AttentionConstraints> {
        self.attention
    }

    /// Base scenario for resolving this selection group at `phase` under `profile`, carrying any
    /// compile-time attention constraints so load-time lowering only adds launch geometry and KV.
    #[must_use]
    pub const fn scenario(&self, phase: Phase, profile: NumericProfile) -> CellScenario {
        let mut scenario = CellScenario::new(self.family, phase, profile);
        if let Some(constraints) = self.attention {
            scenario = scenario.with_attention(constraints.geometry());
        }
        scenario
    }
}

impl Serialize for Phases {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> Deserialize<'de> for Phases {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let listed = Vec::<Phase>::deserialize(deserializer)?;
        let phases = Self::of(&listed);
        if phases.is_empty() {
            return Err(D::Error::custom("a selection runs in at least one phase"));
        }
        Ok(phases)
    }
}
