//! Attaching a speculative draft package to its target.
use infer_core::Result;
use infer_model_recipes::features::attach_tap_projection;
use infer_models::{ModelRegistry, QuantizedPackage};
use std::path::Path;

/// Attach the `DFlash2` or `DSpine` block draft at `root` to `package`: the package binds the
/// draft weights and the model recipe appends the tap feature the draft reads to the target
/// graph.
///
/// # Errors
/// Rejects a duplicate attachment, an unknown draft architecture, incompatible geometry,
/// unsupported quantization, or a target whose tapped layers lack residual ends.
pub fn attach_draft(
    registry: &ModelRegistry,
    package: &mut QuantizedPackage,
    root: &Path,
) -> Result<()> {
    package.attach_draft(registry, root, attach_tap_projection)
}
