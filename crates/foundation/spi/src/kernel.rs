//! Kernel extension contract.
use infer_core::{KernelId, Result};
use infer_ir::kernel_catalog::KernelCatalog;
use infer_ir::{BackendKind, CapabilityRequirements, Operation, PrecisionPlan};

pub trait KernelProvider {
    fn kernels(&self) -> Vec<KernelRegistration>;

    /// The cells this provider's backend chooses among, when it declares them. Compiled
    /// operations of a declared family bind a selection group proven against this catalog.
    ///
    /// # Errors
    /// Returns the catalog's validation error for a malformed declaration.
    fn catalog(&self) -> Result<Option<KernelCatalog>> {
        Ok(None)
    }
}
/// Backend operation registration binding an [`Operation`] to its capability, shape, and
/// workspace contract.
///
/// Competing implementations within an operator family are declared as [`KernelCell`]s in
/// [`KernelProvider::catalog`] and selected via compiler-bound [`SelectionGroup`]s rather than
/// numeric priority or placeholder cost scores here.
///
/// [`KernelCell`]: infer_ir::kernel_catalog::KernelCell
/// [`SelectionGroup`]: infer_ir::kernel_catalog::SelectionGroup
#[derive(Debug, Clone)]
pub struct KernelRegistration {
    pub backend: BackendKind,
    pub id: KernelId,
    pub operation: Operation,
    pub precision: PrecisionPlan,
    pub requirements: CapabilityRequirements,
    pub max_shape_elements: usize,
    pub workspace_bytes: u64,
    pub source: SourceLocation,
}
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SourceLocation {
    pub crate_name: String,
    pub file: String,
    pub function: String,
}
