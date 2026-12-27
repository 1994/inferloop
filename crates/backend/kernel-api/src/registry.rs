use infer_core::{Error, ErrorCode, KernelId, Result};
use infer_ir::kernel_catalog::{
    CellRequirements, CellScenario, CellTarget, KernelCatalog, MeasuredEvidence, Resolution,
    SelectionGroup,
};
use infer_ir::{BackendKind, DeviceCapabilities, OperationIr, PrecisionPlan};
use infer_spi::{KernelProvider, KernelRegistration};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub struct KernelRegistry {
    kernels: BTreeMap<KernelId, KernelRegistration>,
    /// Declaration order across registered kernels; tie-breaking never relies on placeholder scores.
    order: Vec<KernelId>,
    /// Each backend's declared cells, at most one catalog per backend.
    catalogs: Vec<(BackendKind, KernelCatalog)>,
}
impl KernelRegistry {
    /// Registration is transactional: an invalid provider cannot partially install.
    ///
    /// # Errors
    /// Returns an invalid-input or conflict error for incompatible provider metadata, duplicate
    /// registrations, a malformed catalog, a catalog whose cells target another backend, a catalog
    /// whose kernels do not name exactly one backend, or a second catalog for a backend.
    pub fn register(&mut self, provider: &impl KernelProvider) -> Result<()> {
        let candidates = provider.kernels();
        let catalog = match provider.catalog()? {
            Some(catalog) => {
                let backend = candidates
                    .first()
                    .map(|kernel| kernel.backend)
                    .filter(|backend| candidates.iter().all(|kernel| kernel.backend == *backend))
                    .ok_or_else(|| {
                        Error::invalid("a kernel catalog needs kernels of exactly one backend")
                    })?;
                if self.catalog(backend).is_some() {
                    return Err(Error::new(ErrorCode::Conflict, "duplicate kernel catalog"));
                }
                if !catalog
                    .cells()
                    .iter()
                    .all(|cell| cell_matches_backend(cell.requirements(), backend))
                {
                    return Err(Error::invalid(
                        "kernel catalog cells must target the provider's backend",
                    ));
                }
                Some((backend, catalog))
            }
            None => None,
        };
        let mut seen = BTreeSet::new();
        for kernel in &candidates {
            if self.kernels.contains_key(&kernel.id) || !seen.insert(kernel.id) {
                return Err(Error::new(ErrorCode::Conflict, "duplicate kernel ID"));
            }
            if kernel.max_shape_elements == 0 || kernel.source.file.is_empty() {
                return Err(Error::invalid("invalid kernel descriptor"));
            }
        }
        for candidate in candidates {
            self.order.push(candidate.id);
            self.kernels.insert(candidate.id, candidate);
        }
        self.catalogs.extend(catalog);
        Ok(())
    }
    /// The cells `backend` declared, if its provider registered a catalog.
    #[must_use]
    pub fn catalog(&self, backend: BackendKind) -> Option<&KernelCatalog> {
        self.catalogs
            .iter()
            .find_map(|(owner, catalog)| (*owner == backend).then_some(catalog))
    }
    #[must_use]
    pub fn get(&self, id: KernelId) -> Option<&KernelRegistration> {
        self.kernels.get(&id)
    }
    /// Select the first compatible operation registration in declaration order.
    ///
    /// Competing implementations within a catalog-declared operator family are resolved through
    /// [`Self::resolve_selection`] and the backend's [`KernelCatalog`].
    ///
    /// # Errors
    /// Returns an unsupported error if no registered kernel satisfies the operation, precision,
    /// backend, and workspace requirements.
    pub fn select(
        &self,
        operation: &OperationIr,
        precision: &PrecisionPlan,
        caps: &DeviceCapabilities,
        workspace: u64,
    ) -> Result<&KernelRegistration> {
        let elements = operation
            .shape
            .iter()
            .try_fold(1usize, |v, d| v.checked_mul(*d))
            .ok_or_else(|| Error::invalid("op shape overflow"))?;
        if elements == 0 {
            return Err(Error::invalid("empty op shape"));
        }
        self.order
            .iter()
            .filter_map(|id| self.kernels.get(id))
            .find(|k| {
                k.operation == operation.operation
                    && k.backend == caps.backend_kind()
                    && k.precision == *precision
                    && caps.require(&k.requirements).is_ok()
                    && caps.require(&operation.requirements).is_ok()
                    && elements <= k.max_shape_elements
                    && k.workspace_bytes <= workspace
            })
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "no compatible kernel for {:?} with {:?}",
                    operation.operation, precision.compute
                ))
            })
    }

    /// Prove that `group` has a runnable cell in every phase it names in `backend`'s catalog.
    ///
    /// # Errors
    /// Returns an unsupported error when `backend` registered no catalog or any phase lacks an
    /// eligible cell, or an invalid-input error for an empty phase set.
    pub fn prove_selection(
        &self,
        backend: BackendKind,
        group: &SelectionGroup,
        target: &CellTarget,
    ) -> Result<()> {
        let catalog = self.catalog(backend).ok_or_else(|| {
            Error::unsupported(format!("backend {backend:?} has no kernel catalog"))
        })?;
        catalog.prove(group, target)
    }

    /// Resolve a compiler-bound [`SelectionGroup`] against `backend`'s [`KernelCatalog`] on
    /// `target`, preferring fresh measured `evidence` after hard constraints and before
    /// declaration order.
    ///
    /// # Errors
    /// Returns an unsupported error when `backend` has no catalog or no cell is eligible, or an
    /// invalid-input error when `scenario` disagrees with `group`.
    pub fn resolve_selection(
        &self,
        backend: BackendKind,
        group: &SelectionGroup,
        scenario: &CellScenario,
        target: &CellTarget,
        evidence: &[MeasuredEvidence],
    ) -> Result<Resolution> {
        let catalog = self.catalog(backend).ok_or_else(|| {
            Error::unsupported(format!("backend {backend:?} has no kernel catalog"))
        })?;
        catalog.resolve_group(group, scenario, target, evidence)
    }
}

const fn cell_matches_backend(requirements: CellRequirements, backend: BackendKind) -> bool {
    matches!(
        (requirements, backend),
        (CellRequirements::Cuda(_), BackendKind::Cuda)
            | (CellRequirements::Metal(_), BackendKind::Metal)
    )
}
