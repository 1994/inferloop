//! Bind a `DFlash2` draft package against the target package it speculates for.
use super::{DeviceWeight, QuantizedPackage, WeightSource, WeightView};
use crate::providers::dflash2::DFlash2Config;
use crate::providers::dflash2::gguf::ARCH as DFLASH2_GGUF;
use crate::providers::dspine::{
    self, DSpineBridgeConfig, EXPECTED_METADATA_VERSION, MappedBridgeWeight, VERSION_METADATA_KEYS,
    clamp_window_to_target, declares_dspine, declares_dspine2, is_native_config, parse_dspine,
};
use crate::providers::solospec::is_solospec_dir;
use crate::storage::gguf::{GgufPackage, GgufSlot};
use crate::storage::source::TensorFiles;
use crate::{ModelRegistry, PackageSource, TensorDtype};
use infer_core::{Error, Result};
use infer_ir::{DataflowGraph, tap_projection_slot};
use std::collections::BTreeMap;
use std::path::Path;

/// Appends the draft's tap feature to a target graph: the tapped layers, ascending, and the
/// target's hidden width. Model recipes own the target topology, so they supply it.
pub type FeatureLowering = fn(&mut DataflowGraph, &[usize], usize) -> Result<()>;

/// Shard-key prefix that keeps draft shards apart from the target's own.
const SHARD_PREFIX: &str = "draft/";
/// Weight block a vLLM `fp8` draft declares when its configuration omits `weight_block_size`.
const DEFAULT_FP8_BLOCK: [usize; 2] = [128, 128];
/// Read budget for validating the terminal-disabled zero projection tensor.
const TERMINAL_PROJECTION_MAX_BYTES: u64 = 64 * 1024 * 1024;
/// Byte width of one scalar `I64` metadata version marker.
const METADATA_VERSION_BYTES: u64 = 8;
/// Byte width of one `F32` element.
const F32_BYTE_WIDTH: usize = size_of::<f32>();
/// Magnitude mask ignoring the sign bit in IEEE-754 `F16`/`BF16` encodings.
const FLOAT16_MAGNITUDE_MASK: u16 = 0x7fff;

/// Tensor-name suffixes that carry scales or calibration, never weights of their own.
const SCALE_SUFFIXES: [&str; 5] = [
    ".weight_scale",
    ".weight_scale_inv",
    ".input_scale",
    ".k_scale",
    ".v_scale",
];

/// A `DFlash2` or `DSpine` block draft bound to its target: configuration, optional bridge
/// specification, and every normalized draft weight by canonical tensor name.
pub struct DFlash2Package {
    pub config: DFlash2Config,
    pub dspine: Option<DSpineBridgeConfig>,
    pub weights: BTreeMap<String, DeviceWeight>,
}

/// Model-neutral view of an attached block draft for backends that bind weights directly.
pub struct BlockDraftSpec {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub layers: usize,
    pub block_size: usize,
    pub sliding_window: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub conv_group_size: usize,
    pub mask_token_id: usize,
    pub norm_epsilon: f64,
    pub rope_theta: f64,
    pub is_causal: bool,
    pub has_bridge: bool,
    pub weights: BTreeMap<String, DeviceWeight>,
}

impl DFlash2Package {
    /// Whether this attached draft uses `DSpine` causal adjacent injection instead of convolutions.
    #[must_use]
    pub const fn is_dspine(&self) -> bool {
        self.dspine.is_some()
    }
}

impl QuantizedPackage {
    /// Returns a model-neutral snapshot of the attached block draft, if any.
    ///
    /// # Errors
    /// Rejects a draft that does not declare a mask token id.
    pub fn block_draft_spec(&self) -> Result<Option<BlockDraftSpec>> {
        let Some(draft) = &self.dflash2 else {
            return Ok(None);
        };
        let config = &draft.config;
        let dc = &config.dflash_config;
        let mask_token_id = dc
            .mask_token_id
            .ok_or_else(|| Error::invalid("draft has no mask token"))?;
        Ok(Some(BlockDraftSpec {
            hidden_size: config.hidden_size,
            intermediate_size: config.intermediate_size,
            heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            vocab_size: config.vocab_size,
            layers: config.num_hidden_layers,
            block_size: dc.block_size,
            sliding_window: config.sliding_window,
            selector_rank: dc.selector_rank,
            selector_top_k: dc.selector_top_k,
            conv_group_size: dc.conv_group_size,
            mask_token_id,
            norm_epsilon: config.rms_norm_eps,
            rope_theta: config.rope_theta(),
            is_causal: config.is_causal,
            has_bridge: draft.is_dspine(),
            weights: draft.weights.clone(),
        }))
    }

    /// Attach either a `DFlash2` or `DSpine` block draft stored at `root`, opened with
    /// `registry`.
    ///
    /// The draft's shards join this package under their own keys, so one [`Self::read`] serves
    /// target and draft weights. The draft's `fc` is split into one `[hidden, hidden]` column
    /// block per tapped target layer and bound as [`tap_projection_slot`] weights, and
    /// `lower_features` appends the projection that reads them to the target graph: the target's
    /// topology belongs to its model recipe, not to the package.
    ///
    /// # Errors
    /// Rejects a duplicate attachment, unknown draft architecture, incompatible geometry,
    /// unsupported quantization, or a target whose tapped layers lack residual ends.
    pub fn attach_draft(
        &mut self,
        registry: &ModelRegistry,
        root: impl AsRef<Path>,
        lower_features: FeatureLowering,
    ) -> Result<()> {
        if self.dflash2.is_some() || self.solospec.is_some() {
            return Err(Error::invalid("a speculative draft is already attached"));
        }
        let root = root.as_ref();
        if is_solospec_dir(root) {
            return self.attach_solospec_package(root);
        }
        if root
            .extension()
            .is_some_and(|extension| extension == "gguf")
        {
            return self.attach_dflash2_gguf(registry, root, lower_features);
        }
        let source = PackageSource::open_with(registry, root)?;
        let raw = source.require_config()?;
        let value: serde_json::Value =
            serde_json::from_slice(raw).map_err(|e| Error::invalid(e.to_string()))?;
        if declares_dspine2(&value) {
            return Err(Error::unsupported(
                "DSpine2 (Qwen4DSpine2DraftModel) shared-target-state drafting is not yet implemented",
            ));
        }
        if declares_dspine(&value) {
            return self.attach_dspine_source(&source, raw, &value, lower_features);
        }
        self.attach_dflash2_source(&source, raw, &value, lower_features)
    }

    fn read_draft_sources(
        &mut self,
        source: &PackageSource,
    ) -> Result<BTreeMap<String, WeightSource>> {
        let TensorFiles { shards, tensor_map } = source.tensor_files()?;
        let mut sources = BTreeMap::new();
        for (name, shard) in &tensor_map {
            let header = &shards[shard].tensors()[name];
            sources.insert(
                name.clone(),
                WeightSource {
                    name: name.clone(),
                    shard: format!("{SHARD_PREFIX}{shard}"),
                    dtype: header.dtype,
                    shape: header.shape.clone(),
                    bytes: header.byte_len(),
                    view: None,
                },
            );
        }
        for (shard, file) in shards {
            self.shards.insert(format!("{SHARD_PREFIX}{shard}"), file);
        }
        Ok(sources)
    }

    fn attach_dflash2_source(
        &mut self,
        source: &PackageSource,
        raw: &[u8],
        value: &serde_json::Value,
        lower_features: FeatureLowering,
    ) -> Result<()> {
        let config = DFlash2Config::parse(raw)?;
        self.check_draft(&config)?;
        let block = fp8_block(&value["quantization_config"])?;
        let sources = self.read_draft_sources(source)?;
        let speculators = value
            .get("speculators_model_type")
            .and_then(serde_json::Value::as_str)
            == Some("dflash2");
        let mut weights = BTreeMap::new();
        for (name, weight_source) in &sources {
            if SCALE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
                continue;
            }
            if speculators && matches!(name.as_str(), "embed_tokens.weight" | "lm_head.weight") {
                continue;
            }
            weights.insert(name.clone(), bind(name, weight_source, &sources, block)?);
        }
        let fc = weights
            .get("fc.weight")
            .ok_or_else(|| Error::invalid("draft package is missing fc.weight"))?;
        let taps = column_blocks(fc, config.hidden_size, config.geometry().target_taps.len())?;
        self.bind_draft(config, None, weights, taps, lower_features)
    }

    fn attach_dspine_source(
        &mut self,
        source: &PackageSource,
        raw: &[u8],
        value: &serde_json::Value,
        lower_features: FeatureLowering,
    ) -> Result<()> {
        let (mut config, bridge) = parse_dspine(raw)?;
        clamp_window_to_target(&mut config, self.imported.model.max_sequence);
        self.check_draft(&config)?;
        let block = fp8_block(&value["quantization_config"])?;
        let sources = self.read_draft_sources(source)?;
        if is_native_config(value) {
            self.validate_dspine_metadata(&sources, &bridge)?;
        }
        let weights = map_dspine_weights(&sources, block, config.num_hidden_layers, &bridge)?;
        let fc = weights
            .get("fc.weight")
            .ok_or_else(|| Error::invalid("DSpine package is missing fc.weight"))?;
        let taps = column_blocks(fc, config.hidden_size, config.geometry().target_taps.len())?;
        self.bind_draft(config, Some(bridge), weights, taps, lower_features)
    }

    fn validate_dspine_metadata(
        &mut self,
        sources: &BTreeMap<String, WeightSource>,
        bridge: &DSpineBridgeConfig,
    ) -> Result<()> {
        for key in VERSION_METADATA_KEYS {
            let meta = sources
                .get(key)
                .ok_or_else(|| Error::invalid(format!("DSpine package is missing {key}")))?;
            if meta.dtype != TensorDtype::I64
                || !meta.shape.is_empty()
                || meta.bytes != METADATA_VERSION_BYTES
            {
                return Err(Error::invalid(format!(
                    "DSpine metadata tensor {key} must be a scalar I64"
                )));
            }
            let bytes = self.read(meta, METADATA_VERSION_BYTES)?;
            let raw: [u8; size_of::<i64>()] = bytes
                .as_slice()
                .try_into()
                .map_err(|_| Error::invalid(format!("DSpine metadata tensor {key} truncated")))?;
            let version = i64::from_le_bytes(raw);
            if version != EXPECTED_METADATA_VERSION {
                return Err(Error::invalid(format!(
                    "unsupported DSpine {key}: expected {EXPECTED_METADATA_VERSION}, got {version}"
                )));
            }
        }
        let out_key = "selected_prefix_bridge.out.weight";
        let out = sources
            .get(out_key)
            .ok_or_else(|| Error::invalid(format!("DSpine package is missing {out_key}")))?;
        if out.shape != [bridge.transfer_dim, bridge.message_dim] || !out.dtype.is_host_float() {
            return Err(Error::invalid("DSpine terminal projection shape mismatch"));
        }
        let bytes = self.read(out, TERMINAL_PROJECTION_MAX_BYTES)?;
        if !all_float_elements_zero(out.dtype, &bytes) {
            return Err(Error::invalid(
                "terminal-disabled DSpine checkpoint contains a nonzero terminal projection",
            ));
        }
        Ok(())
    }

    /// Check that `config` is a `DFlash2` draft this target can carry.
    fn check_draft(&self, config: &DFlash2Config) -> Result<()> {
        config.check_block_semantics()?;
        config.check_special_tokens()?;
        let geometry = config.geometry();
        geometry.validate()?;
        geometry.check_target(&self.imported.model)?;
        if config.vocab_size != self.imported.model.vocab_size {
            return Err(Error::invalid(format!(
                "draft vocabulary {} does not match the target's {}",
                config.vocab_size, self.imported.model.vocab_size
            )));
        }
        Ok(())
    }

    /// Check the draft inventory, bind one `fc` column block per tap into the target graph and
    /// keep the draft.
    fn bind_draft(
        &mut self,
        config: DFlash2Config,
        dspine: Option<DSpineBridgeConfig>,
        weights: BTreeMap<String, DeviceWeight>,
        taps: Vec<DeviceWeight>,
        lower_features: FeatureLowering,
    ) -> Result<()> {
        let inventory = weights
            .iter()
            .map(|(name, weight)| (name.clone(), weight.shape()))
            .collect();
        if let Some(bridge) = &dspine {
            dspine::check_weight_inventory(&config, bridge, &inventory)?;
        } else {
            config.check_weight_inventory(&inventory)?;
        }
        let geometry = config.geometry();
        for (index, slice) in taps.into_iter().enumerate() {
            self.weights.insert(tap_projection_slot(index), slice);
        }
        lower_features(&mut self.graph, &geometry.target_taps, config.hidden_size)?;
        self.dflash2 = Some(DFlash2Package {
            config,
            dspine,
            weights,
        });
        Ok(())
    }

    /// Attach a `DFlash2` draft stored as a `dflash` GGUF file.
    ///
    /// The file does not record the target's depth, so the target being attached supplies
    /// `num_target_layers`. Its float tensors stay in host memory as the GGUF target's do, and
    /// each `fc` tap block is cut out once here, since GGUF bytes have no gathered views.
    fn attach_dflash2_gguf(
        &mut self,
        registry: &ModelRegistry,
        path: &Path,
        lower_features: FeatureLowering,
    ) -> Result<()> {
        let draft = GgufPackage::open_in(registry, path)?;
        if draft.architecture() != DFLASH2_GGUF {
            return Err(Error::invalid(format!(
                "{} is a {} GGUF, not a DFlash2 draft",
                path.display(),
                draft.architecture()
            )));
        }
        let mut value: serde_json::Value = serde_json::from_slice(draft.config())
            .map_err(|error| Error::invalid(error.to_string()))?;
        value["num_target_layers"] = self.imported.model.mixers.len().into();
        let config = DFlash2Config::parse(
            &serde_json::to_vec(&value).map_err(|error| Error::invalid(error.to_string()))?,
        )?;
        self.check_draft(&config)?;
        let mut weights = BTreeMap::new();
        for slot in draft.slots().values() {
            let data = dense_source(&format!("{SHARD_PREFIX}{}", slot.slot), slot)?;
            self.gguf_dense
                .insert(data.name.clone(), draft.float_bytes(&slot.slot, u64::MAX)?);
            weights.insert(slot.slot.clone(), DeviceWeight::Float { data });
        }
        let hidden = config.hidden_size;
        let fc = weights
            .get("fc.weight")
            .ok_or_else(|| Error::invalid("draft package is missing fc.weight"))?
            .data()
            .clone();
        let parts = config.geometry().target_taps.len();
        let blocks = self.cut_columns(&fc, hidden, parts)?;
        self.bind_draft(config, None, weights, blocks, lower_features)
    }

    /// Cut `[rows, parts * hidden]` dense GGUF bytes into `parts` cached `[rows, hidden]` blocks.
    fn cut_columns(
        &mut self,
        fc: &WeightSource,
        hidden: usize,
        parts: usize,
    ) -> Result<Vec<DeviceWeight>> {
        let [rows, columns] = fc.shape.as_slice() else {
            return Err(Error::invalid("draft fc rank"));
        };
        if Some(*columns) != parts.checked_mul(hidden) {
            return Err(Error::invalid("draft fc shape"));
        }
        let element =
            usize::try_from(fc.dtype.bytes()).map_err(|e| Error::invalid(e.to_string()))?;
        let stored = self
            .gguf_dense
            .get(&fc.name)
            .ok_or_else(|| Error::invariant("draft fc is not cached"))?;
        let (row_bytes, kept) = (columns * element, hidden * element);
        let mut cut = Vec::with_capacity(parts);
        for part in 0..parts {
            let mut bytes = Vec::with_capacity(rows * kept);
            for row in stored.chunks_exact(row_bytes) {
                bytes.extend_from_slice(&row[part * kept..(part + 1) * kept]);
            }
            let data = WeightSource {
                name: format!("{}#{part}", fc.name),
                shape: vec![*rows, hidden],
                bytes: bytes.len() as u64,
                ..fc.clone()
            };
            cut.push((data, bytes));
        }
        Ok(cut
            .into_iter()
            .map(|(data, bytes)| {
                self.gguf_dense.insert(data.name.clone(), bytes);
                DeviceWeight::Float { data }
            })
            .collect())
    }
}

/// A cached dense GGUF float tensor named `name`; quantized draft weights are rejected, as the
/// draft's CUDA projections take float or FP8 weights.
fn dense_source(name: &str, slot: &GgufSlot) -> Result<WeightSource> {
    let dtype = match slot.float_type() {
        infer_format::GgufType::F32 => TensorDtype::F32,
        infer_format::GgufType::F16 => TensorDtype::F16,
        infer_format::GgufType::Bf16 => TensorDtype::BF16,
        other => {
            return Err(Error::unsupported(format!(
                "DFlash2 GGUF draft weight {} is {}; the draft takes float weights",
                slot.slot,
                other.name()
            )));
        }
    };
    let elements = slot
        .shape
        .iter()
        .try_fold(1u64, |count, dimension| {
            count.checked_mul(*dimension as u64)
        })
        .ok_or_else(|| Error::invalid("GGUF draft shape overflow"))?;
    Ok(WeightSource {
        name: name.to_owned(),
        // Dense GGUF bytes are served from the cache the `gguf` shard reads.
        shard: "gguf".to_owned(),
        dtype,
        shape: slot.shape.clone(),
        bytes: elements
            .checked_mul(dtype.bytes())
            .ok_or_else(|| Error::invalid("GGUF draft size overflow"))?,
        view: None,
    })
}

fn all_float_elements_zero(dtype: TensorDtype, bytes: &[u8]) -> bool {
    match dtype {
        TensorDtype::F32 => bytes
            .as_chunks::<F32_BYTE_WIDTH>()
            .0
            .iter()
            .all(|chunk| f32::from_le_bytes(*chunk) == 0.0),
        TensorDtype::BF16 | TensorDtype::F16 => bytes
            .as_chunks::<{ size_of::<u16>() }>()
            .0
            .iter()
            .all(|chunk| (u16::from_le_bytes(*chunk) & FLOAT16_MAGNITUDE_MASK) == 0),
        _ => false,
    }
}

fn slice_bridge_stack(
    source: &WeightSource,
    prefix: &str,
    count: usize,
    suffix: &str,
) -> Result<Vec<(String, DeviceWeight)>> {
    let [stack, rows, cols] = source.shape.as_slice() else {
        return Err(Error::invalid(format!(
            "{}: stacked DSpine tensor must be rank 3",
            source.name
        )));
    };
    if *stack != count || !source.dtype.is_host_float() {
        return Err(Error::invalid(format!(
            "{}: expected [{count}, rows, cols] float stack",
            source.name
        )));
    }
    let slice_elems = (*rows as u64)
        .checked_mul(*cols as u64)
        .ok_or_else(|| Error::invalid("DSpine slice elements overflow"))?;
    let slice_bytes = slice_elems
        .checked_mul(source.dtype.bytes())
        .ok_or_else(|| Error::invalid("DSpine slice bytes overflow"))?;
    let mut entries = Vec::with_capacity(count);
    for idx in 0..count {
        let offset = (idx as u64)
            .checked_mul(slice_elems)
            .ok_or_else(|| Error::invalid("DSpine slice offset overflow"))?;
        let slot = format!("{prefix}.{idx}.{suffix}");
        let layer_source = WeightSource {
            shape: vec![*rows, *cols],
            bytes: slice_bytes,
            view: Some(WeightView {
                stored_shape: source.shape.clone(),
                element_offset: offset,
                rows: Vec::new(),
                columns: None,
            }),
            ..source.clone()
        };
        entries.push((slot, DeviceWeight::Float { data: layer_source }));
    }
    Ok(entries)
}

pub(super) fn map_dspine_weights(
    sources: &BTreeMap<String, WeightSource>,
    block: Option<[usize; 2]>,
    num_layers: usize,
    bridge: &DSpineBridgeConfig,
) -> Result<BTreeMap<String, DeviceWeight>> {
    let mut weights = BTreeMap::new();
    for (name, weight_source) in sources {
        if SCALE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
            continue;
        }
        match dspine::map_weight_name(name, num_layers) {
            MappedBridgeWeight::Metadata {
                terminal_projection,
            } => {
                if terminal_projection
                    && weight_source.shape != [bridge.transfer_dim, bridge.message_dim]
                {
                    return Err(Error::invalid("DSpine terminal projection shape mismatch"));
                }
            }
            MappedBridgeWeight::Stacked {
                prefix,
                count,
                suffix,
            } => {
                for (slot, sliced) in slice_bridge_stack(weight_source, prefix, count, suffix)? {
                    weights.insert(slot, sliced);
                }
            }
            MappedBridgeWeight::Direct(canonical) => {
                weights.insert(canonical, bind(name, weight_source, sources, block)?);
            }
        }
    }
    Ok(weights)
}

/// Block geometry a block-scaled FP8 draft declares, if any.
fn fp8_block(quant: &serde_json::Value) -> Result<Option<[usize; 2]>> {
    if quant.is_null() {
        return Ok(None);
    }
    match quant["quant_method"].as_str() {
        Some("fp8") => {
            let Some(sizes) = quant["weight_block_size"].as_array() else {
                return Ok(Some(DEFAULT_FP8_BLOCK));
            };
            let sizes: Vec<_> = sizes
                .iter()
                .filter_map(|size| size.as_u64().and_then(|n| usize::try_from(n).ok()))
                .collect();
            match sizes.as_slice() {
                [rows, columns] if *rows > 0 && *columns > 0 => Ok(Some([*rows, *columns])),
                _ => Err(Error::invalid(
                    "draft FP8 weight block must be two-dimensional",
                )),
            }
        }
        Some("compressed-tensors") => Ok(None),
        _ => Err(Error::unsupported(
            "DFlash2 drafts support BF16, compressed-tensors FP8 or block FP8 weights",
        )),
    }
}

fn bind(
    name: &str,
    data: &WeightSource,
    sources: &BTreeMap<String, WeightSource>,
    block: Option<[usize; 2]>,
) -> Result<DeviceWeight> {
    if data.dtype != TensorDtype::F8E4m3 {
        if !data.dtype.is_host_float() {
            return Err(Error::unsupported(format!("{name}: draft weight dtype")));
        }
        return Ok(DeviceWeight::Float { data: data.clone() });
    }
    let base = name.strip_suffix(".weight").unwrap_or(name);
    let [rows, columns] = data.shape.as_slice() else {
        return Err(Error::invalid(format!("{name}: FP8 draft weight rank")));
    };
    if let Some(scale) = sources.get(&format!("{base}.weight_scale")) {
        if scale.shape != [*rows, 1] || !scale.dtype.is_host_float() {
            return Err(Error::invalid(format!("{base}: per-channel FP8 scale")));
        }
        return Ok(DeviceWeight::Fp8Channel {
            data: data.clone(),
            scale: scale.clone(),
            // The draft's projections are dynamically token-quantized in the reference.
            token_input: true,
        });
    }
    if let Some(scale) = sources.get(&format!("{base}.weight_scale_inv")) {
        let block = block.unwrap_or(DEFAULT_FP8_BLOCK);
        let [block_rows, block_columns] = block;
        if !rows.is_multiple_of(block_rows)
            || !columns.is_multiple_of(block_columns)
            || scale.shape != [rows / block_rows, columns / block_columns]
            || !scale.dtype.is_host_float()
        {
            return Err(Error::invalid(format!("{base}: block FP8 scale")));
        }
        return Ok(DeviceWeight::Fp8Block {
            data: data.clone(),
            scale: scale.clone(),
            block,
            token_input: true,
        });
    }
    Err(Error::invalid(format!(
        "{base}: FP8 draft weight has no scale"
    )))
}

/// Split `[hidden, parts * hidden]` into `parts` column blocks of `[hidden, hidden]`.
fn column_blocks(weight: &DeviceWeight, hidden: usize, parts: usize) -> Result<Vec<DeviceWeight>> {
    if weight.shape() != [hidden, parts * hidden] {
        return Err(Error::invalid("draft fc shape"));
    }
    let view = |source: &WeightSource, first: usize, count: usize| -> Result<WeightSource> {
        let [rows, _] = source.shape.as_slice() else {
            return Err(Error::invalid("draft fc rank"));
        };
        let bytes = (*rows as u64)
            .checked_mul(count as u64)
            .and_then(|n| n.checked_mul(source.dtype.bytes()))
            .ok_or_else(|| Error::invalid("draft fc slice overflow"))?;
        Ok(WeightSource {
            shape: vec![*rows, count],
            bytes,
            view: Some(WeightView {
                stored_shape: source.shape.clone(),
                element_offset: 0,
                rows: Vec::new(),
                columns: Some([first, count]),
            }),
            ..source.clone()
        })
    };
    (0..parts)
        .map(|part| match weight {
            DeviceWeight::Float { data } => Ok(DeviceWeight::Float {
                data: view(data, part * hidden, hidden)?,
            }),
            DeviceWeight::Fp8Channel {
                data,
                scale,
                token_input,
            } => Ok(DeviceWeight::Fp8Channel {
                data: view(data, part * hidden, hidden)?,
                // A per-channel scale has one column, so a column slice leaves it unchanged.
                scale: scale.clone(),
                token_input: *token_input,
            }),
            DeviceWeight::Fp8Block {
                data,
                scale,
                block,
                token_input,
            } => {
                let [_, block_columns] = *block;
                if !hidden.is_multiple_of(block_columns) {
                    return Err(Error::invalid("draft fc FP8 block columns"));
                }
                let blocks = hidden / block_columns;
                Ok(DeviceWeight::Fp8Block {
                    data: view(data, part * hidden, hidden)?,
                    scale: view(scale, part * blocks, blocks)?,
                    block: *block,
                    token_input: *token_input,
                })
            }
            DeviceWeight::Nvfp4 { .. }
            | DeviceWeight::Nvfp4Amax { .. }
            | DeviceWeight::Mxfp8 { .. } => Err(Error::unsupported("draft fc encoding")),
            DeviceWeight::GroupedInt { .. } => Err(Error::unsupported("grouped-int draft weight")),
            DeviceWeight::MlxAffine { .. } => Err(Error::unsupported("MLX affine draft weight")),
        })
        .collect()
}
