use infer_core::{Error, ErrorCode, KernelId, Result};
use infer_ir::kernel_catalog::KernelCatalog;
use infer_ir::{BackendKind, DeviceCapabilities, OperationIr, PrecisionPlan};
use infer_spi::{KernelProvider, KernelRegistration};
use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::collections::BTreeSet;

#[derive(Default)]
pub struct KernelRegistry {
    kernels: BTreeMap<KernelId, KernelRegistration>,
    /// Each backend's declared cells, at most one catalog per backend.
    catalogs: Vec<(BackendKind, KernelCatalog)>,
}
impl KernelRegistry {
    /// Registration is transactional: an invalid provider cannot partially install.
    ///
    /// # Errors
    /// Returns an invalid-input or conflict error for incompatible provider metadata, duplicate
    /// registrations, a malformed catalog, a catalog whose kernels do not name exactly one
    /// backend, or a second catalog for a backend.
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
                Some((backend, catalog))
            }
            None => None,
        };
        let mut seen = BTreeSet::new();
        for kernel in &candidates {
            if self.kernels.contains_key(&kernel.id) || !seen.insert(kernel.id) {
                return Err(Error::new(ErrorCode::Conflict, "duplicate kernel ID"));
            }
            if kernel.max_shape_elements == 0
                || kernel.estimated_ns == 0
                || kernel.source.file.is_empty()
            {
                return Err(Error::invalid("invalid kernel descriptor"));
            }
        }
        for candidate in candidates {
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
    /// # Errors
    /// Returns an unsupported error if no registered kernel satisfies the operation, precision, backend, and workspace requirements.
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
        self.kernels
            .values()
            .filter(|k| {
                k.operation == operation.operation
                    && k.backend == caps.backend_kind()
                    && k.precision == *precision
                    && caps.require(&k.requirements).is_ok()
                    && caps.require(&operation.requirements).is_ok()
                    && elements <= k.max_shape_elements
                    && k.workspace_bytes <= workspace
            })
            .min_by_key(|k| (Reverse(k.priority), k.estimated_ns, k.id))
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "no compatible kernel for {:?} with {:?}",
                    operation.operation, precision.compute
                ))
            })
    }
}
