//! HF/GGUF/MLX packages, metadata preflight, bounded weight loading, and the model registry
//! contract: the weight and package vocabulary backends read.
//!
//! The concrete model families and their built-in registry live in `infer-model-providers`;
//! runtime input preparation lives in `infer-model-input`.
mod constants;
mod providers;
mod storage;
mod workload;

pub use constants::CONFIG_MAX_BYTES;

pub use providers::dflash2::{
    ARCHITECTURE as DFLASH2_ARCHITECTURE, DFlash2Config, DFlash2DraftConfig, DraftGeometry,
    DraftQuote, check_declared_architecture,
};
pub use providers::dspine::{
    ARCHITECTURES as DSPINE_ARCHITECTURES, DSpineBridgeConfig, MappedBridgeWeight, declares_dspine,
    parse_dspine,
};
pub use providers::family::{FormatSupport, ModelFamily};
pub use providers::gguf::GgufAdapters;
pub use providers::mlx::MlxAdapters;
pub use providers::registry::ModelRegistry;
pub use providers::support::{AdapterKind, AdapterOwner, AdapterSupport, SupportMatrixEntry};
pub use storage::gguf;
pub use storage::index::SafetensorsIndex;
pub use storage::loader::{
    LoadOptions, LoadedWeights, TensorLoadPlan, WeightLoadPlan, WeightStorage, WeightTarget,
    load_weights,
};
pub use storage::memory::{MemoryEstimate, memory_estimate};
pub use storage::mlx::MlxLayout;
pub use storage::package::{ModelPackage, PackageManifest, WeightBinding, package_path};
pub use storage::ple::{PleDeviceFormat, PleHostTable, PleShardSlice};
pub use storage::quantized::{
    DFlash2Package, DeviceWeight, FeatureLowering, QuantizedPackage, WeightEncoding, WeightSource,
    WeightView,
};
pub use storage::safetensors::{
    SafetensorsFile, TensorDtype, TensorHeader, convert_float_bytes, validate_float_bytes,
    write_safetensors,
};
pub use storage::source::{
    PackageProbe, PackageSource, READOUTS_FILE, TensorFile, TensorFiles, TensorSet,
};
pub use storage::transform::ValueTransform;
pub use workload::{ProjectionCatalog, ProjectionWorkload};
