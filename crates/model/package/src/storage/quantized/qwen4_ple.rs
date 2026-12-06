//! Qwen4 Safetensors hyper-connection tensor aliases and multi-shard PLE metadata/table binding.
use crate::storage::ple::{PleHostTable, PleShardSlice};
use crate::storage::safetensors::{TensorDtype, convert_float_bytes};
use crate::storage::source::TensorFile;
use infer_core::{Error, Result};
use infer_ir::{MAX_PLE_NGRAM, ModelIr, PleNgram, Topology};
use serde_json::Value;
use std::collections::BTreeMap;

/// Maximum byte budget for tiny PLE metadata tensors (`layer_multipliers`, `offsets`, `vocab_sizes`).
const PLE_METADATA_BUDGET_BYTES: u64 = 4096;
/// Maximum byte budget for the optional scalar PLE `weight_scale` tensor.
const PLE_SCALE_BUDGET_BYTES: u64 = 16;

/// Hydrate `Topology::HyperConnection::ple` from HF `config.json` + Safetensors PLE metadata
/// tensors when `config.json` declares `ple_layer_ids` without inline hash arrays.
/// # Errors
/// Rejects malformed PLE metadata fields, unsupported layer counts, or missing/invalid tensors.
pub(super) fn hydrate_safetensors_ple(
    config: &Value,
    model: &mut ModelIr,
    prefixes: &[&str],
    anchor: &str,
    shards: &BTreeMap<String, TensorFile>,
    tensor_map: &BTreeMap<String, String>,
) -> Result<()> {
    let Some(Topology::HyperConnection(hc)) = &mut model.topology else {
        return Ok(());
    };
    if hc.ple.is_some() {
        return Ok(());
    }
    let text = config.get("text_config").unwrap_or(config);
    let Some(ids) = text.get("ple_layer_ids").and_then(Value::as_array) else {
        return Ok(());
    };
    if ids.is_empty() {
        return Ok(());
    }
    if ids.len() != 1 {
        return Err(Error::unsupported(format!(
            "ple_layer_ids lists {} layers, only one PLE layer is supported",
            ids.len()
        )));
    }
    let raw_id = usize::try_from(
        ids[0]
            .as_u64()
            .ok_or_else(|| Error::invalid("ple_layer_ids entry must be a non-negative integer"))?,
    )
    .map_err(|_| Error::invalid("ple_layer_ids entry exceeds usize"))?;
    let prefix = prefixes
        .iter()
        .copied()
        .find(|prefix| tensor_map.contains_key(&format!("{prefix}{anchor}")))
        .ok_or_else(|| Error::invalid(format!("missing {anchor} tensor")))?;
    let layer = resolve_ple_layer(prefix, raw_id, tensor_map)?;
    let ngram_size = required_usize(text, "ngram_size")?;
    let heads_per_ngram = required_usize(text, "heads_per_ngram")?;
    let ple_embed_dim = required_usize(text, "ple_embed_dim")?;
    let conv_kernel = required_usize(text, "ple_conv_kernel_size")?;
    if !(2..=MAX_PLE_NGRAM).contains(&ngram_size) || heads_per_ngram == 0 {
        return Err(Error::invalid("invalid PLE ngram configuration"));
    }
    let n_heads = (ngram_size - 1)
        .checked_mul(heads_per_ngram)
        .filter(|&n| n > 0 && ple_embed_dim.is_multiple_of(n))
        .ok_or_else(|| Error::invalid("ple_embed_dim must divide by total PLE heads"))?;
    let head_dim = ple_embed_dim / n_heads;
    let eos_token_id = required_u32(text, "eos_token_id")?;
    let image_token_id = config
        .get("image_token_id")
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(eos_token_id);
    let ple_prefix = format!("{prefix}layers.{layer}.ple.ple_embedding.");
    let layer_multipliers = read_i64_as_u64(
        shards,
        tensor_map,
        &format!("{ple_prefix}layer_multipliers"),
    )?;
    let head_offsets = read_i64_as_u32(
        shards,
        tensor_map,
        &format!("{ple_prefix}ngram_heads_offsets"),
    )?;
    let head_vocab_sizes = read_i64_as_u32(
        shards,
        tensor_map,
        &format!("{ple_prefix}ngram_heads_vocab_sizes"),
    )?;
    let ple = PleNgram {
        layer,
        ngram_size,
        heads_per_ngram,
        head_dim,
        conv_kernel,
        eos_token_id,
        image_token_id,
        layer_multipliers,
        head_offsets,
        head_vocab_sizes,
    };
    ple.validate(model.mixers.len())?;
    hc.ple = Some(ple);
    Ok(())
}

/// Bind a Safetensors PLE n-gram embedding table (sharded `shard_0..shard_N` or monolithic)
/// as a memory-mapped [`PleHostTable`].
/// # Errors
/// Rejects missing shards, mismatched dtypes/head widths, invalid scales, or mmap failures.
pub(super) fn bind_safetensors_ple(
    ple: &PleNgram,
    prefix: &str,
    shards: &BTreeMap<String, TensorFile>,
    tensor_map: &BTreeMap<String, String>,
) -> Result<PleHostTable> {
    let base = format!(
        "{prefix}layers.{}.ple.ple_embedding.ngram_embedding",
        ple.layer
    );
    let mut names = Vec::new();
    let mut shard_idx = 0usize;
    loop {
        let candidate = format!("{base}.shard_{shard_idx}.weight");
        if tensor_map.contains_key(&candidate) {
            names.push(candidate);
            shard_idx += 1;
        } else {
            break;
        }
    }
    if names.is_empty() {
        let monolithic = format!("{base}.weight");
        if tensor_map.contains_key(&monolithic) {
            names.push(monolithic);
        } else {
            return Err(Error::invalid(format!(
                "missing Safetensors PLE embedding table under {base}"
            )));
        }
    }
    let mut table_dtype: Option<TensorDtype> = None;
    let mut slices = Vec::with_capacity(names.len());
    for name in &names {
        let shard_file = tensor_map
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing PLE shard {name}")))?;
        let file = shards
            .get(shard_file)
            .ok_or_else(|| Error::invalid(format!("missing PLE shard file {shard_file}")))?;
        let header = file
            .tensors()
            .get(name)
            .ok_or_else(|| Error::invalid(format!("missing PLE shard header {name}")))?;
        let [rows, head_dim] = header.shape.as_slice() else {
            return Err(Error::invalid(format!(
                "PLE shard {name} must be 2-D, got {:?}",
                header.shape
            )));
        };
        if *head_dim != ple.head_dim {
            return Err(Error::invalid(format!(
                "PLE shard {name} head_dim {head_dim} != expected {}",
                ple.head_dim
            )));
        }
        if let Some(prev) = table_dtype {
            if prev != header.dtype {
                return Err(Error::invalid(format!(
                    "PLE shard {name} dtype {:?} != {:?}",
                    header.dtype, prev
                )));
            }
        } else {
            table_dtype = Some(header.dtype);
        }
        let offset_u64 = file
            .header_bytes()
            .checked_add(header.data_offsets[0])
            .ok_or_else(|| Error::invalid("PLE shard offset overflow"))?;
        let offset = usize::try_from(offset_u64)
            .map_err(|_| Error::invalid("PLE shard offset exceeds usize"))?;
        let byte_len = usize::try_from(header.byte_len())
            .map_err(|_| Error::invalid("PLE shard length exceeds usize"))?;
        slices.push(PleShardSlice {
            path: file.path().to_path_buf(),
            offset,
            byte_len,
            rows: *rows,
        });
    }
    let dtype = table_dtype.ok_or_else(|| Error::invalid("empty PLE shard list"))?;
    let scale_name = format!("{base}.weight_scale");
    let scale = if let Some(shard_file) = tensor_map.get(&scale_name) {
        let file = shards
            .get(shard_file)
            .ok_or_else(|| Error::invalid("missing PLE weight_scale shard"))?;
        let header = file
            .tensors()
            .get(&scale_name)
            .ok_or_else(|| Error::invalid("missing PLE weight_scale header"))?;
        let raw = file.bytes(&scale_name, PLE_SCALE_BUDGET_BYTES)?;
        let bytes = convert_float_bytes(raw, header.dtype)?;
        if bytes.len() != size_of::<f32>() {
            return Err(Error::invalid("invalid PLE weight_scale tensor"));
        }
        let value = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if !value.is_finite() {
            return Err(Error::invalid("invalid PLE weight_scale tensor"));
        }
        value
    } else {
        1.0
    };
    PleHostTable::from_safetensors_shards(&slices, ple.head_dim, dtype, scale, ple)
}

/// Canonical layer-suffix to Hugging Face Safetensors Qwen4 hyper-connection / PLE aliases.
const LAYER_ALIASES: [(&str, &str); 10] = [
    (
        ".hc_attn.norm.weight",
        ".attn_hyper_connection.hc_norm.weight",
    ),
    (
        ".hc_attn.down.weight",
        ".attn_hyper_connection.input_mix_weight_down.weight",
    ),
    (
        ".hc_attn.inject.weight",
        ".attn_hyper_connection.block_inject_weight.weight",
    ),
    (
        ".hc_attn.up.weight",
        ".attn_hyper_connection.input_mix_weight_up.weight",
    ),
    (
        ".hc_ffn.norm.weight",
        ".mlp_hyper_connection.hc_norm.weight",
    ),
    (
        ".hc_ffn.down.weight",
        ".mlp_hyper_connection.input_mix_weight_down.weight",
    ),
    (
        ".hc_ffn.inject.weight",
        ".mlp_hyper_connection.block_inject_weight.weight",
    ),
    (
        ".hc_ffn.up.weight",
        ".mlp_hyper_connection.input_mix_weight_up.weight",
    ),
    (".ple.key.weight", ".ple.key_proj.weight"),
    (".ple.value.weight", ".ple.value_proj.weight"),
];

/// Map a canonical hyper-connection / PLE slot name to its Hugging Face Safetensors tensor name.
pub(super) fn hf_hyper_connection_alias(name: &str) -> Option<String> {
    if let Some(prefix) = name.strip_suffix("output_hc.norm.weight") {
        return Some(format!("{prefix}hyper_connection_mixer.hc_norm.weight"));
    }
    if let Some(prefix) = name.strip_suffix("output_hc.down.weight") {
        return Some(format!(
            "{prefix}hyper_connection_mixer.input_mix_weight_down.weight"
        ));
    }
    if let Some(prefix) = name.strip_suffix("output_hc.up.weight") {
        return Some(format!(
            "{prefix}hyper_connection_mixer.input_mix_weight_up.weight"
        ));
    }
    for (canonical, hf) in LAYER_ALIASES {
        if let Some(prefix) = name.strip_suffix(canonical) {
            return Some(format!("{prefix}{hf}"));
        }
    }
    None
}

fn resolve_ple_layer(
    prefix: &str,
    raw_id: usize,
    tensor_map: &BTreeMap<String, String>,
) -> Result<usize> {
    let probe = |layer: usize| {
        tensor_map.contains_key(&format!(
            "{prefix}layers.{layer}.ple.ple_embedding.layer_multipliers"
        ))
    };
    if probe(raw_id) {
        return Ok(raw_id);
    }
    if let Some(zero_based) = raw_id.checked_sub(1)
        && probe(zero_based)
    {
        return Ok(zero_based);
    }
    Err(Error::invalid(format!(
        "PLE metadata tensors not found for ple_layer_ids=[{raw_id}]"
    )))
}

fn required_usize(obj: &Value, key: &str) -> Result<usize> {
    let val = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::invalid(format!("missing integer {key} in PLE config")))?;
    usize::try_from(val).map_err(|_| Error::invalid(format!("{key} exceeds usize")))
}

fn required_u32(obj: &Value, key: &str) -> Result<u32> {
    let val = obj
        .get(key)
        .and_then(Value::as_u64)
        .ok_or_else(|| Error::invalid(format!("missing integer {key} in PLE config")))?;
    u32::try_from(val).map_err(|_| Error::invalid(format!("{key} exceeds u32")))
}

fn read_i64_vec(
    shards: &BTreeMap<String, TensorFile>,
    tensor_map: &BTreeMap<String, String>,
    name: &str,
) -> Result<Vec<i64>> {
    let shard = tensor_map
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing PLE tensor {name}")))?;
    let file = shards
        .get(shard)
        .ok_or_else(|| Error::invalid(format!("missing PLE shard {shard}")))?;
    let header = file
        .tensors()
        .get(name)
        .ok_or_else(|| Error::invalid(format!("missing PLE header {name}")))?;
    if header.dtype != TensorDtype::I64 {
        return Err(Error::invalid(format!(
            "PLE metadata tensor {name} must be I64, got {:?}",
            header.dtype
        )));
    }
    let raw = file.bytes(name, PLE_METADATA_BUDGET_BYTES)?;
    if !raw.len().is_multiple_of(size_of::<i64>()) {
        return Err(Error::invalid(format!(
            "PLE metadata tensor {name} has misaligned byte length"
        )));
    }
    Ok(raw
        .as_chunks::<{ size_of::<i64>() }>()
        .0
        .iter()
        .map(|chunk| i64::from_le_bytes(*chunk))
        .collect())
}

fn read_i64_as_u64(
    shards: &BTreeMap<String, TensorFile>,
    tensor_map: &BTreeMap<String, String>,
    name: &str,
) -> Result<Vec<u64>> {
    read_i64_vec(shards, tensor_map, name)?
        .into_iter()
        .map(|v| u64::try_from(v).map_err(|_| Error::invalid(format!("negative {name} entry"))))
        .collect()
}

fn read_i64_as_u32(
    shards: &BTreeMap<String, TensorFile>,
    tensor_map: &BTreeMap<String, String>,
    name: &str,
) -> Result<Vec<u32>> {
    read_i64_vec(shards, tensor_map, name)?
        .into_iter()
        .map(|v| {
            u32::try_from(v).map_err(|_| Error::invalid(format!("{name} entry out of u32 range")))
        })
        .collect()
}
