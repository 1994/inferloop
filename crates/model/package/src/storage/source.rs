//! One bounded read of the metadata and tensor headers a package exposes.
//!
//! A package's format is an implementation detail of this module: callers ask the source for
//! bytes or typed assets and never join metadata names themselves. Adding a non-HF container
//! means adding a [`TensorFile`] variant and constructing a source for it, not editing every
//! reader.
use crate::constants::{CONFIG_MAX_BYTES, F32_BYTES_U64, MIB_U64};
use crate::storage::gguf::GgufPackage;
use crate::storage::gguf::GgufVisionPackage;
use crate::storage::package::read_bounded;
use crate::{ModelRegistry, default_registry, package_path};
use crate::{SafetensorsFile, SafetensorsIndex, TensorHeader};
use infer_core::{Error, ErrorCode, ModelId, Result};
use infer_format::HostTensor;
use infer_spi::{ImportedModel, ModelProvider};
use std::collections::BTreeMap;
use std::fmt;
use std::fs::read_dir;
use std::iter::once;
use std::path::{Path, PathBuf};
use std::result::Result as StdResult;
use std::str;
use std::sync::{Arc, OnceLock};

/// Maximum accepted tokenizer JSON size in mebibytes.
const TOKENIZER_JSON_MAX_MIB: u64 = 64;
/// Maximum accepted tokenizer JSON size in bytes.
const TOKENIZER_JSON_MAX_BYTES: u64 = TOKENIZER_JSON_MAX_MIB * MIB_U64;
/// Maximum accepted tokenizer-config, chat-template, or card size in bytes.
const TEXT_ASSET_MAX_BYTES: u64 = 2 * MIB_U64;
/// Maximum accepted multimodal preprocessor metadata size in mebibytes.
const PREPROCESSOR_MAX_MIB: u64 = 16;
/// Maximum accepted multimodal preprocessor metadata size in bytes.
const PREPROCESSOR_MAX_BYTES: u64 = PREPROCESSOR_MAX_MIB * MIB_U64;
/// Maximum accepted `model.safetensors.index.json` size.
const INDEX_MAX_BYTES: u64 = 16 * MIB_U64;

/// Read an optional package asset within its size bound.
///
/// Absence is reported as `None`; an inaccessible or oversized file is still an error. The
/// canonicalized root is rechecked by [`package_path`], so symlink escape rejection is identical
/// to a required asset.
fn read_optional(root: &Path, name: &str, max: u64) -> Result<Option<Vec<u8>>> {
    if !root.join(name).exists() {
        return Ok(None);
    }
    read_bounded(&package_path(root, name)?, max).map(Some)
}

/// One opened tensor-bearing file in its container format.
pub enum TensorFile {
    /// A Hugging Face safetensors shard.
    Safetensors(SafetensorsFile),
}

impl TensorFile {
    /// # Errors
    /// Returns an I/O or invalid-input error for a missing, malformed, or oversized shard.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        SafetensorsFile::open(path).map(Self::Safetensors)
    }

    /// Validated tensor headers, keyed by their stored name.
    #[must_use]
    pub const fn tensors(&self) -> &BTreeMap<String, TensorHeader> {
        match self {
            Self::Safetensors(file) => &file.tensors,
        }
    }

    /// Underlying file path on disk.
    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            Self::Safetensors(file) => &file.path,
        }
    }

    /// Bytes preceding the validated, contiguous tensor payload.
    #[must_use]
    pub const fn header_bytes(&self) -> u64 {
        match self {
            Self::Safetensors(file) => file.header_bytes(),
        }
    }

    /// Borrow stored tensor bytes without allocating a host staging buffer.
    /// # Errors
    /// Rejects missing tensors, invalid bounds or an exceeded byte budget.
    pub fn bytes(&self, name: &str, budget_bytes: u64) -> Result<&[u8]> {
        match self {
            Self::Safetensors(file) => file.bytes(name, budget_bytes),
        }
    }

    /// # Errors
    /// Returns an I/O, not-found, unsupported, or capacity error if the tensor cannot be read and
    /// converted within the byte budget.
    pub fn read_f32(&mut self, name: &str, budget_bytes: u64) -> Result<HostTensor> {
        match self {
            Self::Safetensors(file) => file.read_f32(name, budget_bytes),
        }
    }

    /// # Errors
    /// Returns an I/O, invalid-input, unsupported, or capacity error for invalid rows, tensor
    /// formats, or an insufficient byte budget.
    pub fn read_row_f32(&mut self, name: &str, row: usize, budget: u64) -> Result<Vec<f32>> {
        match self {
            Self::Safetensors(file) => file.read_row_f32(name, row, budget),
        }
    }

    /// # Errors
    /// Returns I/O, format, numeric, or callback errors. Earlier chunks may already be consumed.
    pub fn visit_float_chunks(
        &mut self,
        name: &str,
        chunk_bytes: usize,
        consume: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<()> {
        match self {
            Self::Safetensors(file) => file.visit_float_chunks(name, chunk_bytes, consume),
        }
    }
}

/// A package's shard files and the stored-name to shard map they imply.
pub struct TensorFiles {
    pub shards: BTreeMap<String, TensorFile>,
    pub tensor_map: BTreeMap<String, String>,
}

/// Open every shard an HF index names, or the single `model.safetensors` shard.
///
/// # Errors
/// Rejects an unreadable index, duplicate tensor names, a shard set that disagrees with the
/// index, and a declared `total_size` that matches no payload convention (all payloads, payloads
/// with headers, or the root shards' payloads only).
pub fn load_tensor_files(root: &Path) -> Result<TensorFiles> {
    let index_path = root.join("model.safetensors.index.json");
    let index = if index_path.exists() {
        Some(SafetensorsIndex::parse(&read_bounded(
            &package_path(root, "model.safetensors.index.json")?,
            INDEX_MAX_BYTES,
        )?)?)
    } else {
        None
    };
    let names = index.as_ref().map_or_else(
        || vec!["model.safetensors".into()],
        SafetensorsIndex::shards,
    );
    let mut shards = BTreeMap::new();
    let mut tensor_map = BTreeMap::new();
    for name in names {
        let file = TensorFile::open(package_path(root, &name)?)?;
        for tensor in file.tensors().keys() {
            if tensor_map.insert(tensor.clone(), name.clone()).is_some() {
                return Err(Error::invalid(format!(
                    "tensor {tensor} duplicated across shards"
                )));
            }
        }
        shards.insert(name, file);
    }
    if let Some(index) = &index {
        if index.weight_map != tensor_map {
            return Err(Error::invalid(
                "shard contents disagree with HF weight index",
            ));
        }
        let bytes = shards
            .values()
            .flat_map(|s| s.tensors().values())
            .try_fold(0u64, |sum, h| sum.checked_add(h.byte_len()))
            .ok_or_else(|| Error::invalid("package size overflow"))?;
        // Some compressed-tensors exporters include safetensors headers in
        // total_size. Accept either exact convention; tensor maps, offsets and
        // complete payload coverage have already been independently validated.
        let file_bytes = shards
            .values()
            .try_fold(bytes, |sum, shard| sum.checked_add(shard.header_bytes()))
            .ok_or_else(|| Error::invalid("package file size overflow"))?;
        // Some exporters index an auxiliary shard kept in a subdirectory (a vision tower beside
        // a text checkpoint) but count only the root shards in total_size.
        let root_bytes = shards
            .iter()
            .filter(|(name, _)| !name.contains('/'))
            .flat_map(|(_, shard)| shard.tensors().values())
            .try_fold(0u64, |sum, h| sum.checked_add(h.byte_len()))
            .ok_or_else(|| Error::invalid("package size overflow"))?;
        if let Some(declared) = index.declared_weight_bytes()?
            && bytes != declared
            && file_bytes != declared
            && root_bytes != declared
        {
            return Err(Error::invalid(
                "HF index total_size disagrees with shard payload",
            ));
        }
    }
    Ok(TensorFiles { shards, tensor_map })
}

/// Package-root file holding the optional embedding, rank and decision readout projections.
pub const READOUTS_FILE: &str = "readouts.safetensors";

/// Bounded reader for a standalone tensor file at the package root.
pub struct TensorSet {
    file: TensorFile,
}

impl TensorSet {
    /// Open a required tensor file such as `readouts.safetensors`.
    /// # Errors
    /// Returns an invalid-input or I/O error when the file is missing or malformed.
    pub fn open(root: &Path, name: &str) -> Result<Self> {
        Ok(Self {
            file: TensorFile::open(package_path(root, name)?)?,
        })
    }

    /// Open a tensor file only when it exists.
    /// # Errors
    /// Returns an I/O or invalid-input error when a present file is malformed.
    pub fn open_optional(root: &Path, name: &str) -> Result<Option<Self>> {
        if !root.join(name).exists() {
            return Ok(None);
        }
        Self::open(root, name).map(Some)
    }

    /// Stored tensor names, sorted.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.file.tensors().keys().map(String::as_str)
    }

    /// # Errors
    /// Returns an I/O, not-found, unsupported, or capacity error for a missing tensor or an
    /// exceeded budget.
    pub fn read_f32(&mut self, name: &str, budget: u64) -> Result<HostTensor> {
        self.file.read_f32(name, budget)
    }

    /// Read every stored tensor as F32 when the file holds only `allowed` names and the decoded
    /// tensors together fit in `budget` bytes.
    ///
    /// Both conditions are checked from the headers before any payload is read. Each tensor is
    /// then decoded within its own conversion peak: its F32 output plus its stored bytes.
    /// # Errors
    /// Returns an invalid-input error naming the first stored tensor outside `allowed`, a capacity
    /// error when the decoded tensors exceed `budget`, or an I/O or unsupported error when a
    /// tensor cannot be decoded.
    pub fn read_all_f32(
        &mut self,
        allowed: &[&str],
        budget: u64,
    ) -> Result<BTreeMap<String, HostTensor>> {
        let mut reads = Vec::with_capacity(self.file.tensors().len());
        let mut decoded = 0u64;
        for (name, header) in self.file.tensors() {
            if !allowed.contains(&name.as_str()) {
                return Err(Error::invalid(format!("unknown tensor {name}")));
            }
            let output = u64::try_from(header.elements()?)
                .ok()
                .and_then(|elements| elements.checked_mul(F32_BYTES_U64))
                .ok_or_else(|| Error::invalid("tensor size overflow"))?;
            decoded = decoded
                .checked_add(output)
                .ok_or_else(|| Error::invalid("tensor size overflow"))?;
            let peak = output
                .checked_add(header.byte_len())
                .ok_or_else(|| Error::invalid("tensor size overflow"))?;
            reads.push((name.clone(), peak));
        }
        if decoded > budget {
            return Err(Error::new(
                ErrorCode::Capacity,
                format!("decoded tensors need {decoded} bytes, over the {budget}-byte budget"),
            ));
        }
        let mut tensors = BTreeMap::new();
        for (name, peak) in reads {
            let tensor = self.file.read_f32(&name, peak)?;
            tensors.insert(name, tensor);
        }
        Ok(tensors)
    }
}

/// One resolved optional asset: absent, read, or the error that prevented the read.
type Asset = StdResult<Option<Vec<u8>>, Error>;

/// One bounded read of a package's metadata.
///
/// Optional assets stay unread until a consumer asks for them, so a weight-only open does not
/// load a tokenizer or model card. The first accessor call reads its asset once and every later
/// call reuses that result; an absent asset is `None`, while an inaccessible or oversized one is
/// the recorded error.
pub struct PackageSource {
    root: PathBuf,
    /// Directory holding `config.json`, the quantization metadata and the shards: the root
    /// itself, or the model component of a component-directory package.
    weights: PathBuf,
    config: Option<Vec<u8>>,
    /// Sibling component configurations keyed by subdirectory name in a component-directory package.
    components: BTreeMap<String, Vec<u8>>,
    generation_config: OnceLock<Asset>,
    readme: OnceLock<Asset>,
    preprocessor_config: OnceLock<Asset>,
    video_preprocessor_config: OnceLock<Asset>,
    tokenizer_json: OnceLock<Asset>,
    tokenizer_config: OnceLock<Asset>,
    chat_template_jinja: OnceLock<Asset>,
    gguf: Option<GgufPackage>,
    gguf_preprocessor: Option<Vec<u8>>,
    gguf_video_preprocessor: Option<Vec<u8>>,
}

impl fmt::Debug for PackageSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PackageSource")
            .field("root", &self.root)
            .field("has_config", &self.config.is_some())
            .finish_non_exhaustive()
    }
}

impl PackageSource {
    /// Canonicalize the package root and read its configuration, resolving a component
    /// directory against the default provider registry.
    ///
    /// Every other metadata asset is validated on first use, so opening a package for weights
    /// does not pay for text or multimodal assets it will never read.
    ///
    /// # Errors
    /// Returns an I/O, invalid-input, or capacity error for an inaccessible or oversized
    /// configuration, a root that cannot be canonicalized, or a component-directory package
    /// with more than one registered model component.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        Self::open_with(default_registry(), root)
    }

    /// Open with an explicit provider registry.
    ///
    /// A root without `config.json` whose subdirectories each carry one is a component-directory
    /// package: the model is the one component whose configuration a registered provider claims,
    /// and the other components belong to it. Text and preprocessor assets are read from the
    /// root first and from that component second.
    ///
    /// # Errors
    /// See [`Self::open`].
    pub fn open_with(registry: &ModelRegistry, root: impl AsRef<Path>) -> Result<Self> {
        let given = root.as_ref();
        let root = given
            .canonicalize()
            .map_err(|e| Error::invalid(e.to_string()))?;
        if root
            .extension()
            .is_some_and(|extension| extension == "gguf")
        {
            // The mmproj sibling is found beside the path as given, as the loader finds it: a
            // linked `.gguf` canonicalizes into another directory, which would leave the
            // deployment text-only while the loader binds a vision tower.
            let package = GgufPackage::open_auto(given)?;
            let preprocessor = package
                .vision()
                .map(GgufVisionPackage::preprocessor_config)
                .transpose()?;
            let config = Some(package.config().to_vec());
            let video_preprocessor = preprocessor.clone();
            return Ok(Self {
                config,
                components: BTreeMap::new(),
                generation_config: OnceLock::new(),
                readme: OnceLock::new(),
                preprocessor_config: OnceLock::new(),
                video_preprocessor_config: OnceLock::new(),
                tokenizer_json: OnceLock::new(),
                tokenizer_config: OnceLock::new(),
                chat_template_jinja: OnceLock::new(),
                gguf: Some(package),
                gguf_preprocessor: preprocessor,
                gguf_video_preprocessor: video_preprocessor,
                weights: root.clone(),
                root,
            });
        }
        let (weights, config, components) =
            match read_optional(&root, "config.json", PREPROCESSOR_MAX_BYTES)? {
                Some(config) => (root.clone(), Some(config), BTreeMap::new()),
                None => model_component(registry, &root)?.map_or_else(
                    || (root.clone(), None, BTreeMap::new()),
                    |found| (found.weights, Some(found.config), found.siblings),
                ),
            };
        Ok(Self {
            weights,
            config,
            components,
            generation_config: OnceLock::new(),
            readme: OnceLock::new(),
            preprocessor_config: OnceLock::new(),
            video_preprocessor_config: OnceLock::new(),
            tokenizer_json: OnceLock::new(),
            tokenizer_config: OnceLock::new(),
            chat_template_jinja: OnceLock::new(),
            gguf: None,
            gguf_preprocessor: None,
            gguf_video_preprocessor: None,
            root,
        })
    }

    /// `hf_quant_config.json`, which a NVIDIA Model Optimizer package stores beside its config.
    /// # Errors
    /// Returns an I/O or capacity error for an unreadable or oversized file.
    pub fn hf_quant_config(&self) -> Result<Option<Vec<u8>>> {
        read_optional(&self.weights, "hf_quant_config.json", CONFIG_MAX_BYTES)
    }

    /// Canonicalized package root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The path-resolution error a missing required asset reported before this seam existed.
    pub(crate) fn missing_asset_error(&self, name: &str) -> Error {
        match package_path(&self.root, name) {
            Err(error) => error,
            Ok(_) => Error::invalid(format!("{name}: missing")),
        }
    }

    /// Resolve an optional asset once, returning a borrow valid for the source's lifetime.
    fn asset<'a>(
        &'a self,
        cell: &'a OnceLock<Asset>,
        name: &str,
        max: u64,
    ) -> Result<Option<&'a [u8]>> {
        match cell.get_or_init(|| self.read_asset(name, max)) {
            Ok(Some(bytes)) => Ok(Some(bytes)),
            Ok(None) => Ok(None),
            Err(error) => Err(error.clone()),
        }
    }

    /// Raw `config.json` bytes, when the package has one.
    #[must_use]
    pub fn config(&self) -> Option<&[u8]> {
        self.config.as_deref()
    }

    /// Sibling component `config.json` bytes keyed by subdirectory name for split-directory
    /// packages; empty for single-directory or GGUF packages.
    #[must_use]
    pub const fn component_configs(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.components
    }

    /// Canonicalized subdirectory for one named component of a split-directory package.
    ///
    /// # Errors
    /// Returns an invalid-input or I/O error if `name` escapes the package root or is not a
    /// directory.
    pub fn component_dir(&self, name: &str) -> Result<PathBuf> {
        let dir = package_path(&self.root, name)?;
        if !dir.is_dir() {
            return Err(Error::invalid(format!(
                "package component {name} is not a directory"
            )));
        }
        Ok(dir)
    }

    /// Shard files and stored-name map for one named component subdirectory.
    ///
    /// # Errors
    /// Returns an I/O or invalid-input error for missing, escaping, malformed, or inconsistent
    /// shards.
    pub fn component_tensor_files(&self, name: &str) -> Result<TensorFiles> {
        if self.gguf.is_some() {
            return Err(Error::unsupported(
                "GGUF tensors are read through GgufPackage",
            ));
        }
        load_tensor_files(&self.component_dir(name)?)
    }

    /// `config.json` bytes, which every executable package must provide.
    /// # Errors
    /// Returns an invalid-input error when the package has no configuration.
    pub fn require_config(&self) -> Result<&[u8]> {
        self.config
            .as_deref()
            .ok_or_else(|| Error::invalid("package has no config.json"))
    }

    /// `config.json` bytes within a caller's tighter budget.
    ///
    /// Readers that historically capped the configuration at the package metadata budget
    /// keep that limit even though the source accepts the larger multimodal ceiling.
    /// # Errors
    /// Returns an invalid-input error when absent, or a capacity error above `max`.
    pub fn require_config_bounded(&self, max: u64) -> Result<&[u8]> {
        let config = self.require_config()?;
        if config.len() as u64 > max {
            return Err(Error::new(
                ErrorCode::Capacity,
                "package metadata exceeds budget",
            ));
        }
        Ok(config)
    }

    /// Parsed optional `generation_config.json`; absent means an empty object.
    /// # Errors
    /// Returns an invalid-input error for malformed JSON.
    pub fn generation_config(&self) -> Result<serde_json::Value> {
        if self.gguf.is_some() {
            return Ok(serde_json::Value::Object(serde_json::Map::new()));
        }
        let bytes = self.asset(
            &self.generation_config,
            "generation_config.json",
            CONFIG_MAX_BYTES,
        )?;
        bytes.map_or_else(
            || Ok(serde_json::json!({})),
            |bytes| serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string())),
        )
    }

    /// Optional model card UTF-8 text.
    /// # Errors
    /// Returns an invalid-input error when the card is not UTF-8.
    pub fn readme(&self) -> Result<Option<&str>> {
        if self.gguf.is_some() {
            return Ok(None);
        }
        self.asset(&self.readme, "README.md", TEXT_ASSET_MAX_BYTES)?
            .map(|bytes| str::from_utf8(bytes).map_err(|e| Error::invalid(e.to_string())))
            .transpose()
    }

    /// Required `preprocessor_config.json` bytes.
    /// # Errors
    /// Returns an invalid-input error when the package has no preprocessor configuration.
    pub fn preprocessor_config(&self) -> Result<&[u8]> {
        if let Some(bytes) = &self.gguf_preprocessor {
            return Ok(bytes);
        }
        self.asset(
            &self.preprocessor_config,
            "preprocessor_config.json",
            PREPROCESSOR_MAX_BYTES,
        )?
        .ok_or_else(|| self.missing_asset_error("preprocessor_config.json"))
    }

    /// Required `video_preprocessor_config.json` bytes.
    /// # Errors
    /// Returns an invalid-input error when the package has no video preprocessor configuration.
    pub fn video_preprocessor_config(&self) -> Result<&[u8]> {
        if let Some(bytes) = &self.gguf_video_preprocessor {
            return Ok(bytes);
        }
        self.asset(
            &self.video_preprocessor_config,
            "video_preprocessor_config.json",
            PREPROCESSOR_MAX_BYTES,
        )?
        .ok_or_else(|| self.missing_asset_error("video_preprocessor_config.json"))
    }

    const TOKENIZER_COMPAT_DIR: &'static str = "tokenizer-compat";

    fn uses_tokenizer_compat(&self) -> bool {
        !self.has_asset("tokenizer.json")
            && self.has_asset(&format!("{}/tokenizer.json", Self::TOKENIZER_COMPAT_DIR))
    }

    /// Asset directories in lookup order: the root, then a distinct model component.
    fn asset_dirs(&self) -> impl Iterator<Item = &Path> {
        let component = (self.weights != self.root).then_some(self.weights.as_path());
        once(self.root.as_path()).chain(component)
    }

    fn has_asset(&self, name: &str) -> bool {
        self.asset_dirs().any(|dir| dir.join(name).exists())
    }

    fn read_asset(&self, name: &str, max: u64) -> Result<Option<Vec<u8>>> {
        for dir in self.asset_dirs() {
            if let Some(bytes) = read_optional(dir, name, max)? {
                return Ok(Some(bytes));
            }
        }
        Ok(None)
    }

    fn asset_fallback<'a>(
        &self,
        cell: &'a OnceLock<Asset>,
        primary: &str,
        fallback: &str,
        max: u64,
    ) -> Result<Option<&'a [u8]>> {
        let resolved = cell.get_or_init(|| {
            self.read_asset(primary, max)?
                .map_or_else(|| self.read_asset(fallback, max), |bytes| Ok(Some(bytes)))
        });
        match resolved {
            Ok(Some(bytes)) => Ok(Some(bytes)),
            Ok(None) => Ok(None),
            Err(error) => Err(error.clone()),
        }
    }

    /// Raw `tokenizer.json` bytes, when the package has a tokenizer.
    /// # Errors
    /// Returns an I/O, invalid-input, or capacity error for an unreadable or oversized tokenizer.
    pub fn tokenizer_json(&self) -> Result<Option<&[u8]>> {
        if let Some(package) = &self.gguf {
            return Ok(Some(package.tokenizer()));
        }
        let name = if self.uses_tokenizer_compat() {
            "tokenizer-compat/tokenizer.json"
        } else {
            "tokenizer.json"
        };
        self.asset(&self.tokenizer_json, name, TOKENIZER_JSON_MAX_BYTES)
    }

    /// Raw `tokenizer_config.json` bytes, when the package has one.
    /// # Errors
    /// Returns an I/O, invalid-input, or capacity error for an unreadable or oversized asset.
    pub fn tokenizer_config(&self) -> Result<Option<&[u8]>> {
        if let Some(package) = &self.gguf {
            return Ok(Some(package.tokenizer_config()));
        }
        if self.uses_tokenizer_compat() {
            return self.asset_fallback(
                &self.tokenizer_config,
                "tokenizer-compat/tokenizer_config.json",
                "tokenizer_config.json",
                TEXT_ASSET_MAX_BYTES,
            );
        }
        self.asset(
            &self.tokenizer_config,
            "tokenizer_config.json",
            TEXT_ASSET_MAX_BYTES,
        )
    }

    /// Raw `chat_template.jinja` bytes, when the package has one.
    /// # Errors
    /// Returns an I/O, invalid-input, or capacity error for an unreadable or oversized asset.
    pub fn chat_template_jinja(&self) -> Result<Option<&[u8]>> {
        if self.gguf.is_some() {
            return Ok(None);
        }
        if self.uses_tokenizer_compat() {
            return self.asset_fallback(
                &self.chat_template_jinja,
                "tokenizer-compat/chat_template.jinja",
                "chat_template.jinja",
                TEXT_ASSET_MAX_BYTES,
            );
        }
        self.asset(
            &self.chat_template_jinja,
            "chat_template.jinja",
            TEXT_ASSET_MAX_BYTES,
        )
    }

    /// Whether this package carries the text assets a server needs.
    ///
    /// This only stats the tokenizer file, so deciding whether to serve text does not read it.
    #[must_use]
    pub fn has_text_assets(&self) -> bool {
        if self.gguf.is_some() {
            return true;
        }
        self.has_asset("tokenizer.json") || self.uses_tokenizer_compat()
    }

    /// Resolve the chat template with the package's existing precedence: a
    /// `chat_template.jinja` file overrides a template embedded in `tokenizer_config.json`.
    /// # Errors
    /// Returns an unsupported error for named templates without a default, and an invalid-input
    /// error for a malformed template field.
    pub fn chat_template(&self) -> Result<Option<String>> {
        let template = match self.tokenizer_config()? {
            Some(bytes) => embedded_template(bytes)?,
            None => None,
        };
        if let Some(bytes) = self.chat_template_jinja()? {
            return Ok(Some(
                str::from_utf8(bytes)
                    .map_err(|e| Error::invalid(e.to_string()))?
                    .to_owned(),
            ));
        }
        Ok(template)
    }

    /// Shard files and their stored-name map.
    /// # Errors
    /// Returns an I/O or invalid-input error for missing, malformed, duplicate, or inconsistent
    /// shards.
    pub fn tensor_files(&self) -> Result<TensorFiles> {
        if self.gguf.is_some() {
            return Err(Error::unsupported(
                "GGUF tensors are read through GgufPackage",
            ));
        }
        load_tensor_files(&self.weights)
    }
}

struct DiscoveredComponents {
    weights: PathBuf,
    config: Vec<u8>,
    siblings: BTreeMap<String, Vec<u8>>,
}

/// The registered model component of a component-directory package, its configuration, and
/// sibling component configurations keyed by subdirectory name.
///
/// `None` when no subdirectory carries a configuration a registered provider claims, which
/// leaves the package without a configuration exactly as a bare asset directory.
fn model_component(registry: &ModelRegistry, root: &Path) -> Result<Option<DiscoveredComponents>> {
    let entries = read_dir(root).map_err(|e| Error::invalid(e.to_string()))?;
    let mut claimed = Vec::new();
    let mut siblings = BTreeMap::new();
    for entry in entries {
        let dir = entry.map_err(|e| Error::invalid(e.to_string()))?.path();
        if !dir.is_dir() {
            continue;
        }
        let Some(name) = dir
            .file_name()
            .and_then(|name| name.to_str())
            .map(str::to_owned)
        else {
            continue;
        };
        let Some(config) = read_optional(root, &format!("{name}/config.json"), CONFIG_MAX_BYTES)?
        else {
            continue;
        };
        if registry.resolve(&config).is_ok() {
            claimed.push((name, dir, config));
        } else {
            siblings.insert(name, config);
        }
    }
    if claimed.len() > 1 {
        let mut names: Vec<_> = claimed.iter().map(|(name, ..)| name.as_str()).collect();
        names.sort_unstable();
        return Err(Error::invalid(format!(
            "package has several model components {names:?}; open one of them directly"
        )));
    }
    Ok(claimed.pop().map(|(name, _, config)| DiscoveredComponents {
        weights: root.join(name),
        config,
        siblings,
    }))
}

/// The `chat_template` field of `tokenizer_config.json`, if present.
fn embedded_template(bytes: &[u8]) -> Result<Option<String>> {
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| Error::invalid(e.to_string()))?;
    let Some(template) = value.get("chat_template") else {
        return Ok(None);
    };
    if let Some(text) = template.as_str() {
        return Ok(Some(text.to_owned()));
    }
    if let Some(list) = template.as_array() {
        return list
            .iter()
            .find(|entry| entry.get("name").and_then(|v| v.as_str()) == Some("default"))
            .and_then(|entry| entry.get("template"))
            .and_then(|v| v.as_str())
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| Error::unsupported("named chat templates require a default template"));
    }
    if template.is_null() {
        return Ok(None);
    }
    Err(Error::invalid("invalid chat template asset"))
}

/// A package identified by its provider before any weight is bound.
pub struct PackageProbe {
    source: PackageSource,
    provider: Arc<dyn ModelProvider>,
    imported: ImportedModel,
}

impl PackageProbe {
    /// Probe with the default provider registry.
    /// # Errors
    /// Returns an I/O, invalid-input, or unsupported error for a missing configuration or an
    /// unregistered architecture.
    pub fn open(root: impl AsRef<Path>, id: ModelId) -> Result<Self> {
        Self::open_with(default_registry(), root, id)
    }

    /// Probe with an explicit provider registry.
    /// # Errors
    /// Returns an I/O, invalid-input, or unsupported error for a missing configuration or an
    /// unregistered architecture.
    pub fn open_with(
        registry: &ModelRegistry,
        root: impl AsRef<Path>,
        id: ModelId,
    ) -> Result<Self> {
        let source = PackageSource::open_with(registry, root)?;
        let config = source.require_config()?;
        let provider = registry.resolve(config)?;
        let imported = provider.import_components(id, config, source.component_configs())?;
        Ok(Self {
            source,
            provider,
            imported,
        })
    }

    /// The metadata source this probe opened.
    #[must_use]
    pub const fn source(&self) -> &PackageSource {
        &self.source
    }

    /// The provider that owns the detected architecture.
    #[must_use]
    pub fn provider(&self) -> &dyn ModelProvider {
        &*self.provider
    }

    /// The imported model and its declared capability plans.
    #[must_use]
    pub const fn imported(&self) -> &ImportedModel {
        &self.imported
    }

    /// Whether the detected package also carries text assets.
    #[must_use]
    pub fn has_text_assets(&self) -> bool {
        self.source.has_text_assets()
    }
}
