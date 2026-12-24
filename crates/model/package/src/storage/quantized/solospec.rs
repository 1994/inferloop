//! Bind a `SoloSpec` two-pass `LoRA` draft adapter and optional `LiteTree` scorer head to a
//! [`QuantizedPackage`].
use super::{QuantizedPackage, WeightSource};
use crate::TensorDtype;
use crate::TensorFile;
use crate::providers::solospec::{
    ADAPTER_CONFIG_FILE, ADAPTER_WEIGHTS_FILE, LITETREE_CONFIG_FILE, LITETREE_DIR,
    LITETREE_WEIGHTS_FILE, LiteTreeConfig, SoloSpecAdapterConfig, SoloSpecTargetModule,
    expected_lora_shape, parse_adapter_config, parse_litetree_config, parse_lora_key,
};
use infer_core::{Error, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

/// Shard key for `SoloSpec` `LoRA` adapter weights inside [`QuantizedPackage::shards`].
const ADAPTER_SHARD_KEY: &str = "solospec/adapter_model.safetensors";
/// Shard key for `SoloSpec` `LiteTree` head weights inside [`QuantizedPackage::shards`].
const LITETREE_SHARD_KEY: &str = "solospec/litetree/head.safetensors";

/// One layer's validated `LoRA` `(A, B)` tensor pair attached to a target projection.
#[derive(Debug, Clone)]
pub struct SoloSpecLoraPair {
    pub layer: usize,
    pub module: SoloSpecTargetModule,
    pub target_key: String,
    pub a: WeightSource,
    pub b: WeightSource,
}

/// Validated `SoloSpec` two-pass `LoRA` draft adapter and optional `LiteTree` scorer head bound to
/// a target [`QuantizedPackage`].
#[derive(Debug, Clone)]
pub struct SoloSpecPackage {
    pub adapter: SoloSpecAdapterConfig,
    pub litetree: Option<LiteTreeConfig>,
    /// Mask token ID (`<|fim_pad|>`) resolved by the caller's tokenizer, when supplied.
    pub mask_token_id: Option<u32>,
    /// Validated `LoRA` `(A, B)` pairs indexed by `(layer, module)`.
    pub lora: BTreeMap<(usize, SoloSpecTargetModule), SoloSpecLoraPair>,
    /// Validated `LiteTree` head tensors keyed by safetensors name.
    pub head_weights: BTreeMap<String, WeightSource>,
}

impl SoloSpecPackage {
    /// Draft tree node budget (`depth + 1`) when a `LiteTree` head is attached.
    #[must_use]
    pub fn tree_budget(&self) -> Option<usize> {
        self.litetree.map(LiteTreeConfig::tree_budget)
    }
}

fn check_float_dtype(name: &str, dtype: TensorDtype) -> Result<()> {
    match dtype {
        TensorDtype::F32 | TensorDtype::BF16 => Ok(()),
        other => Err(Error::unsupported(format!(
            "SoloSpec tensor '{name}' has unsupported dtype {other:?}; expected F32 or BF16"
        ))),
    }
}

fn find_target_weight(
    package: &QuantizedPackage,
    layer: usize,
    module: SoloSpecTargetModule,
) -> Result<(String, [usize; 2])> {
    let suffix = format!("layers.{layer}.{}.weight", module.layer_path());
    let found = package
        .weights
        .iter()
        .find(|(key, _)| key.ends_with(&suffix));
    let Some((key, weight)) = found else {
        return Err(Error::invalid(format!(
            "SoloSpec LoRA target weight ending with '{suffix}' not found in target package"
        )));
    };
    let shape = weight.shape();
    if shape.len() != 2 {
        return Err(Error::invalid(format!(
            "SoloSpec LoRA target weight '{key}' must be rank 2, got {shape:?}"
        )));
    }
    Ok((key.clone(), [shape[0], shape[1]]))
}

fn bind_lora_pairs(
    package: &QuantizedPackage,
    adapter: &SoloSpecAdapterConfig,
    file: &TensorFile,
) -> Result<BTreeMap<(usize, SoloSpecTargetModule), SoloSpecLoraPair>> {
    let mut a_map: BTreeMap<(usize, SoloSpecTargetModule), WeightSource> = BTreeMap::new();
    let mut b_map: BTreeMap<(usize, SoloSpecTargetModule), WeightSource> = BTreeMap::new();
    for (name, header) in file.tensors() {
        check_float_dtype(name, header.dtype)?;
        let parsed = parse_lora_key(name)?;
        if !adapter.target_modules.contains(&parsed.module) {
            return Err(Error::invalid(format!(
                "SoloSpec LoRA tensor '{name}' targets module '{}' absent from adapter_config.json",
                parsed.module.leaf_name()
            )));
        }
        let source = WeightSource {
            name: name.to_owned(),
            shard: ADAPTER_SHARD_KEY.to_owned(),
            dtype: header.dtype,
            shape: header.shape.clone(),
            bytes: header.byte_len(),
            view: None,
        };
        let slot = (parsed.layer, parsed.module);
        let dst = if parsed.is_b { &mut b_map } else { &mut a_map };
        if dst.insert(slot, source).is_some() {
            return Err(Error::invalid(format!(
                "duplicate SoloSpec LoRA tensor '{name}'"
            )));
        }
    }
    if a_map.len() != b_map.len() {
        return Err(Error::invalid(format!(
            "SoloSpec adapter LoRA A/B count mismatch: {} A vs {} B",
            a_map.len(),
            b_map.len()
        )));
    }
    if a_map.is_empty() {
        return Err(Error::invalid("SoloSpec adapter contains no LoRA tensors"));
    }
    let mut pairs = BTreeMap::new();
    for ((layer, module), a) in a_map {
        let b = b_map.remove(&(layer, module)).ok_or_else(|| {
            Error::invalid(format!(
                "SoloSpec layer {layer} {} missing lora_B.weight",
                module.layer_path()
            ))
        })?;
        let (target_key, [out_dim, in_dim]) = find_target_weight(package, layer, module)?;
        let want_a = expected_lora_shape(adapter.rank, in_dim, out_dim, false);
        let want_b = expected_lora_shape(adapter.rank, in_dim, out_dim, true);
        if a.shape != want_a {
            return Err(Error::invalid(format!(
                "SoloSpec '{}' shape {:?} != expected {want_a:?}",
                a.name, a.shape
            )));
        }
        if b.shape != want_b {
            return Err(Error::invalid(format!(
                "SoloSpec '{}' shape {:?} != expected {want_b:?}",
                b.name, b.shape
            )));
        }
        pairs.insert(
            (layer, module),
            SoloSpecLoraPair {
                layer,
                module,
                target_key,
                a,
                b,
            },
        );
    }
    Ok(pairs)
}

fn bind_litetree_head(
    config: LiteTreeConfig,
    file: &TensorFile,
) -> Result<BTreeMap<String, WeightSource>> {
    let expected = config.expected_shapes();
    let tensors = file.tensors();
    if tensors.len() != expected.len() {
        return Err(Error::invalid(format!(
            "LiteTree head has {} tensors; expected {}",
            tensors.len(),
            expected.len()
        )));
    }
    let mut out = BTreeMap::new();
    for (name, want_shape) in expected {
        let header = tensors
            .get(name)
            .ok_or_else(|| Error::invalid(format!("LiteTree head missing tensor '{name}'")))?;
        check_float_dtype(name, header.dtype)?;
        if header.shape != want_shape {
            return Err(Error::invalid(format!(
                "LiteTree tensor '{name}' shape {:?} != expected {want_shape:?}",
                header.shape
            )));
        }
        out.insert(
            name.to_owned(),
            WeightSource {
                name: name.to_owned(),
                shard: LITETREE_SHARD_KEY.to_owned(),
                dtype: header.dtype,
                shape: header.shape.clone(),
                bytes: header.byte_len(),
                view: None,
            },
        );
    }
    Ok(out)
}

impl QuantizedPackage {
    /// Attach a `SoloSpec` two-pass `LoRA` draft adapter (and optional `LiteTree` scorer head)
    /// stored at `root`.
    ///
    /// # Errors
    /// Rejects duplicate draft attachments, malformed metadata, unsupported dtypes or `LoRA`
    /// modes, missing target weights, or tensor shape mismatches.
    pub fn attach_solospec_package(&mut self, root: impl AsRef<Path>) -> Result<()> {
        if self.dflash2.is_some() || self.solospec.is_some() {
            return Err(Error::invalid("a speculative draft is already attached"));
        }
        let root = root.as_ref();
        let adapter_raw = fs::read(root.join(ADAPTER_CONFIG_FILE)).map_err(|err| {
            Error::invalid(format!("failed to read {ADAPTER_CONFIG_FILE}: {err}"))
        })?;
        let adapter = parse_adapter_config(&adapter_raw)?;
        let adapter_file = TensorFile::open(root.join(ADAPTER_WEIGHTS_FILE))?;
        let lora = bind_lora_pairs(self, &adapter, &adapter_file)?;

        let lt_dir = root.join(LITETREE_DIR);
        let (litetree, head_weights, head_file) = if lt_dir.is_dir() {
            let lt_raw = fs::read(lt_dir.join(LITETREE_CONFIG_FILE)).map_err(|err| {
                Error::invalid(format!("failed to read {LITETREE_CONFIG_FILE}: {err}"))
            })?;
            let lt_cfg = parse_litetree_config(&lt_raw)?;
            let hidden = self.imported.model.hidden_size;
            if lt_cfg.embed_dim != hidden || lt_cfg.hidden_input_dim != hidden {
                return Err(Error::invalid(format!(
                    "LiteTree hidden dims ({}, {}) do not match target hidden_size {hidden}",
                    lt_cfg.embed_dim, lt_cfg.hidden_input_dim
                )));
            }
            let file = TensorFile::open(lt_dir.join(LITETREE_WEIGHTS_FILE))?;
            let weights = bind_litetree_head(lt_cfg, &file)?;
            (Some(lt_cfg), weights, Some(file))
        } else {
            (None, BTreeMap::new(), None)
        };

        self.shards
            .insert(ADAPTER_SHARD_KEY.to_owned(), adapter_file);
        if let Some(file) = head_file {
            self.shards.insert(LITETREE_SHARD_KEY.to_owned(), file);
        }
        self.solospec = Some(SoloSpecPackage {
            adapter,
            litetree,
            mask_token_id: None,
            lora,
            head_weights,
        });
        Ok(())
    }
}
