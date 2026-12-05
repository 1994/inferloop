//! Build the `tokenizer.json` and `tokenizer_config.json` assets from GGUF metadata.
//!
//! The byte-level BPE layout is shared by every GPT-2-style GGUF tokenizer; what varies is the
//! pre-tokenization split, which llama.cpp names in `tokenizer.ggml.pre`.
use infer_core::{Error, Result};
use infer_format::{Metadata, MetadataValue};
use serde_json::{Map, Value, json};

/// Qwen2's pre-tokenizer split pattern, as stored by the HF tokenizer.
const QWEN2_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
/// Qwen3.5's split: letters keep their combining marks.
const QWEN35_SPLIT: &str = "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// The GPT-4o split (llama.cpp `gpt-4o`), as Inkling 2's HF tokenizer stores it: cased words
/// keep a trailing contraction and digits group by three.
const GPT4O_SPLIT: &str = "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

/// What `tokenizer.ggml.pre` names: the split, and the HF tokenizer settings that go with it.
struct Pretokenizer {
    split: &'static str,
    /// Text is NFC-normalized before splitting.
    nfc: bool,
    /// A piece already in the vocabulary is one token without applying merges.
    ignore_merges: bool,
}

/// The pre-tokenizer `tokenizer.ggml.pre` names. An unknown name is an error, not Qwen2: a wrong
/// split tokenizes text differently without failing.
fn pretokenizer(metadata: &Metadata) -> Result<Pretokenizer> {
    let qwen = |split| Pretokenizer {
        split,
        nfc: true,
        ignore_merges: false,
    };
    match metadata.require_str("tokenizer.ggml.pre")? {
        "qwen2" => Ok(qwen(QWEN2_SPLIT)),
        "qwen35" => Ok(qwen(QWEN35_SPLIT)),
        "qwen4" => Ok(Pretokenizer {
            split: QWEN35_SPLIT,
            nfc: false,
            ignore_merges: true,
        }),
        "inkling2" => Ok(Pretokenizer {
            split: GPT4O_SPLIT,
            nfc: false,
            ignore_merges: true,
        }),
        other => Err(Error::unsupported(format!(
            "GGUF pre-tokenizer {other} has no split pattern"
        ))),
    }
}
/// GGUF token types that are normal vocabulary entries rather than added tokens.
const TOKEN_TYPE_NORMAL: u64 = 1;
/// GGUF token type for raw byte fallbacks; they stay in the vocab, not the added-token list.
const TOKEN_TYPE_BYTE: u64 = 6;
/// `SentencePiece` word-boundary marker used by Gemma4 tokenizers.
const SPIECE_UNDERLINE: &str = "\u{2581}";

/// Build a `tokenizer.json` matching the model's GGUF tokenizer family (byte-level BPE or Gemma4
/// `SentencePiece`-over-BPE).
/// # Errors
/// Rejects missing token/merge arrays, a malformed merge, or a token id that does not fit.
pub fn tokenizer_json(metadata: &Metadata) -> Result<Vec<u8>> {
    let tokens = metadata.require_strings("tokenizer.ggml.tokens")?;
    let merges = metadata.require_strings("tokenizer.ggml.merges")?;
    let token_types = u64_array(metadata, "tokenizer.ggml.token_type")?;
    if tokens.len() != token_types.len() {
        return Err(Error::invalid("GGUF tokenizer token/type length mismatch"));
    }
    let vocab = build_vocab(&tokens);
    let split_merges = build_merges(&merges)?;
    let added = build_added_tokens(&tokens, &token_types);
    let model_kind = metadata
        .get("tokenizer.ggml.model")
        .and_then(MetadataValue::as_str);
    let value = if model_kind == Some("gemma4") {
        gemma4_tokenizer_value(metadata, &tokens, &vocab, &split_merges, &added)?
    } else {
        gpt2_tokenizer_value(metadata, &vocab, &split_merges, &added)?
    };
    serde_json::to_vec(&value).map_err(|error| Error::invalid(error.to_string()))
}

fn build_vocab(tokens: &[&str]) -> Map<String, Value> {
    let mut vocab = Map::with_capacity(tokens.len());
    for (id, token) in tokens.iter().enumerate() {
        vocab.insert((*token).to_owned(), Value::from(id as u64));
    }
    vocab
}

fn build_merges(merges: &[&str]) -> Result<Vec<Value>> {
    let mut split_merges = Vec::with_capacity(merges.len());
    for merge in merges {
        let (left, right) = merge
            .split_once(' ')
            .ok_or_else(|| Error::invalid("GGUF merge is not a pair"))?;
        split_merges.push(Value::String(format!("{left} {right}")));
    }
    Ok(split_merges)
}

fn build_added_tokens(tokens: &[&str], token_types: &[u64]) -> Vec<Value> {
    tokens
        .iter()
        .zip(token_types)
        .enumerate()
        .filter(|(_, (_, ty))| **ty != TOKEN_TYPE_NORMAL && **ty != TOKEN_TYPE_BYTE)
        .map(|(id, (token, _))| {
            json!({
                "id": id as u64,
                "content": token,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true,
            })
        })
        .collect()
}

fn gpt2_tokenizer_value(
    metadata: &Metadata,
    vocab: &Map<String, Value>,
    merges: &[Value],
    added: &[Value],
) -> Result<Value> {
    let pretokenizer = pretokenizer(metadata)?;
    let split = pretokenizer.split;
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": pretokenizer.nfc.then(|| json!({"type": "NFC"})),
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false}
            ]
        },
        "post_processor": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": false,
            "byte_fallback": false,
            "ignore_merges": pretokenizer.ignore_merges,
            "vocab": vocab,
            "merges": merges,
        }
    }))
}

fn gemma4_post_processor(metadata: &Metadata, tokens: &[&str]) -> Result<Value> {
    let prepend_bos = metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(MetadataValue::as_bool)
        .unwrap_or(false);
    let append_eos = metadata
        .get("tokenizer.ggml.add_eos_token")
        .and_then(MetadataValue::as_bool)
        .unwrap_or(false);
    if !prepend_bos && !append_eos {
        return Ok(Value::Null);
    }
    let mut single = Vec::new();
    let mut special = Map::new();
    if prepend_bos {
        let bos_id = metadata.require_u64("tokenizer.ggml.bos_token_id")?;
        let bos = token(metadata, "tokenizer.ggml.bos_token_id", tokens)?;
        single.push(json!({"SpecialToken": {"id": bos, "type_id": 0}}));
        special.insert(
            bos.clone(),
            json!({"id": bos, "ids": [bos_id], "tokens": [bos]}),
        );
    }
    single.push(json!({"Sequence": {"id": "A", "type_id": 0}}));
    if append_eos {
        let eos_id = metadata.require_u64("tokenizer.ggml.eos_token_id")?;
        let eos = token(metadata, "tokenizer.ggml.eos_token_id", tokens)?;
        single.push(json!({"SpecialToken": {"id": eos, "type_id": 0}}));
        special.insert(
            eos.clone(),
            json!({"id": eos, "ids": [eos_id], "tokens": [eos]}),
        );
    }
    let mut pair = single.clone();
    pair.push(json!({"Sequence": {"id": "B", "type_id": 1}}));
    Ok(json!({
        "type": "TemplateProcessing",
        "single": single,
        "pair": pair,
        "special_tokens": special,
    }))
}

fn gemma4_tokenizer_value(
    metadata: &Metadata,
    tokens: &[&str],
    vocab: &Map<String, Value>,
    merges: &[Value],
    added: &[Value],
) -> Result<Value> {
    let unk = metadata
        .get("tokenizer.ggml.unknown_token_id")
        .is_some()
        .then(|| token(metadata, "tokenizer.ggml.unknown_token_id", tokens))
        .transpose()?;
    let post_processor = gemma4_post_processor(metadata, tokens)?;
    Ok(json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": {
            "type": "Replace",
            "pattern": {"String": " "},
            "content": SPIECE_UNDERLINE,
        },
        "pre_tokenizer": {
            "type": "Split",
            "pattern": {"String": " "},
            "behavior": "MergedWithPrevious",
            "invert": false,
        },
        "post_processor": post_processor,
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": SPIECE_UNDERLINE}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ]
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": unk,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": true,
            "byte_fallback": true,
            "ignore_merges": false,
            "vocab": vocab,
            "merges": merges,
        }
    }))
}

/// Build `tokenizer_config.json` with the special tokens and chat template.
/// # Errors
/// Rejects a missing token id or chat template.
pub fn tokenizer_config(metadata: &Metadata) -> Result<Vec<u8>> {
    let tokens = metadata.require_strings("tokenizer.ggml.tokens")?;
    // Families such as Qwen3.5 prepend no BOS and their files store none.
    let bos = metadata
        .get("tokenizer.ggml.bos_token_id")
        .is_some()
        .then(|| token(metadata, "tokenizer.ggml.bos_token_id", &tokens))
        .transpose()?;
    let eos = token(metadata, "tokenizer.ggml.eos_token_id", &tokens)?;
    let pad = token(metadata, "tokenizer.ggml.padding_token_id", &tokens)?;
    let template = metadata.require_str("tokenizer.chat_template")?;
    let prepend_bos = metadata
        .get("tokenizer.ggml.add_bos_token")
        .and_then(MetadataValue::as_bool)
        .unwrap_or(false);
    let append_eos = metadata
        .get("tokenizer.ggml.add_eos_token")
        .and_then(MetadataValue::as_bool)
        .unwrap_or(false);
    let value = json!({
        "add_bos_token": prepend_bos,
        "add_eos_token": append_eos,
        "bos_token": bos,
        "eos_token": eos,
        "pad_token": pad,
        "chat_template": template,
        "clean_up_tokenization_spaces": false,
        "model_max_length": metadata.require_u64(&format!(
            "{}.context_length",
            metadata.require_str("general.architecture")?
        ))?,
    });
    serde_json::to_vec(&value).map_err(|error| Error::invalid(error.to_string()))
}

fn token(metadata: &Metadata, key: &str, tokens: &[&str]) -> Result<String> {
    let id = usize::try_from(metadata.require_u64(key)?)
        .map_err(|_| Error::invalid(format!("{key} exceeds usize")))?;
    tokens
        .get(id)
        .map(|token| (*token).to_owned())
        .ok_or_else(|| Error::invalid(format!("{key} is outside the vocabulary")))
}

fn u64_array(metadata: &Metadata, key: &str) -> Result<Vec<u64>> {
    metadata
        .get(key)
        .and_then(MetadataValue::as_array)
        .ok_or_else(|| Error::invalid(format!("GGUF metadata {key} is not an array")))?
        .iter()
        .map(|value| {
            value.as_u64().ok_or_else(|| {
                Error::invalid(format!("GGUF metadata {key} is not an integer array"))
            })
        })
        .collect()
}
