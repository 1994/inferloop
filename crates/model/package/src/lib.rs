//! HF/GGUF/MLX packages, metadata preflight, bounded weight loading, and model provider registry.
//!
//! Runtime input preparation (tokenization, chat templates, tool parsing, constraints, and media
//! preprocessors) lives in `infer-model-input`.
mod assets;
mod constants;
mod generation;
mod providers;
mod storage;
mod workload;

pub use assets::{
    generation_defaults_from_source, multimodal_assets_from_source, open_generation_defaults,
    open_generation_defaults_with, open_multimodal_assets, open_text_assets, open_text_assets_with,
    text_assets_from_source,
};
pub use providers::dflash2::{
    ARCHITECTURE as DFLASH2_ARCHITECTURE, DFlash2Config, DFlash2DraftConfig, DraftGeometry,
    DraftQuote, check_declared_architecture,
};
pub use providers::dspine::{
    ARCHITECTURES as DSPINE_ARCHITECTURES, DSpineBridgeConfig, MappedBridgeWeight, declares_dspine,
    parse_dspine,
};
pub use providers::family::ModelFamily;
pub use providers::gguf::GgufAdapters;
pub use providers::mlx::MlxAdapters;
pub use providers::qwen::omni::QwenOmniProvider;
pub use providers::qwen::{QwenProvider, VisionConfig};
pub use providers::registry::{ModelRegistry, default_registry};
pub use providers::spec::{BackboneGeometry, ModelSpec, derive_decoder_state};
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
    DFlash2Package, DeviceWeight, QuantizedPackage, WeightEncoding, WeightSource, WeightView,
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
