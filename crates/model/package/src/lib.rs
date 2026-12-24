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
pub use providers::solospec::{
    ADAPTER_CONFIG_FILE as SOLOSPEC_ADAPTER_CONFIG_FILE,
    ADAPTER_WEIGHTS_FILE as SOLOSPEC_ADAPTER_WEIGHTS_FILE,
    LITETREE_CONFIG_FILE as SOLOSPEC_LITETREE_CONFIG_FILE, LITETREE_DIR as SOLOSPEC_LITETREE_DIR,
    LITETREE_TENSOR_COUNT as SOLOSPEC_LITETREE_TENSOR_COUNT,
    LITETREE_WEIGHTS_FILE as SOLOSPEC_LITETREE_WEIGHTS_FILE, LiteTreeConfig,
    MASK_TOKEN as SOLOSPEC_MASK_TOKEN, ParsedLoraKey, SoloSpecAdapterConfig, SoloSpecTargetModule,
    expected_lora_shape, is_solospec_dir, lora_key, parse_adapter_config, parse_litetree_config,
    parse_lora_key, resolve_token_id as resolve_solospec_token_id,
};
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
pub use storage::ple::{PleDeviceFormat, PleFileRange, PleHostTable, PleShardSlice};
pub use storage::quantized::{
    BlockDraftSpec, DFlash2Package, DeviceWeight, FeatureLowering, QuantizedPackage,
    SoloSpecLoraPair, SoloSpecPackage, WeightEncoding, WeightSource, WeightView,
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
