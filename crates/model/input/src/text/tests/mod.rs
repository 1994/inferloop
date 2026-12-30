mod tojson;

use super::{RawTextAssets, TextAssets, generation_blocks};
use crate::GenerationDefaults;
use infer_core::Result;
use infer_ir::Sampling;
use infer_spi::GenerationPolicy;
use serde_json::json;
use std::collections::BTreeMap;

#[test]
fn generation_blocks_render_their_body_and_keep_whitespace_control() {
    let template = "{%- if a -%}{%- generation -%}{{ x }}{%- endgeneration -%}{%- endif -%}{% generation %}y{% endgeneration %}";
    assert_eq!(
        generation_blocks(template),
        "{%- if a -%}{%- if true -%}{{ x }}{%- endif -%}{%- endif -%}{% if true %}y{% endif %}"
    );
    // Other statements, and the words inside expressions, are left alone.
    let other = "{% set generation = 1 %}{{ 'generation' }}";
    assert_eq!(generation_blocks(other), other);
}

/// A byte-level tokenizer of a few letters whose tags carry the special flag `special`.
fn assets(special: bool) -> Result<TextAssets> {
    let tag = |id: u32, content: &str, special: bool| {
        json!({
            "id": id, "content": content, "special": special,
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": false,
        })
    };
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "post_processor": null,
        "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false, "use_regex": false},
        "added_tokens": [
            tag(3, "<|im_end|>", true),
            tag(4, "<think>", special),
            tag(5, "</think>", special),
            tag(6, "<tool_call>", special),
            tag(7, "</tool_call>", special),
        ],
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "c": 2}, "merges": []},
    });
    TextAssets::from_raw(RawTextAssets {
        tokenizer_json: tokenizer.to_string().as_bytes(),
        tokenizer_config: None,
        chat_template_jinja: None,
        chat_template: Some("<tool_call><function=".to_owned()),
        generation: GenerationDefaults::new(
            Sampling::default(),
            GenerationPolicy::default(),
            BTreeMap::new(),
        ),
        max_tokens: 64,
    })
}

#[test]
fn a_reply_keeps_its_tags_whether_or_not_the_tokenizer_calls_them_special() -> Result<()> {
    let reply = [4, 0, 5, 1, 6, 2, 7, 3];
    let text = "<think>a</think>b<tool_call>c</tool_call>";
    for special in [false, true] {
        let assets = assets(special)?;
        assert_eq!(assets.decode_reply(&reply)?, text);
        let mut stream = assets.reply_stream_decoder();
        let mut streamed = String::new();
        for token in reply {
            streamed.push_str(&stream.push(token)?);
        }
        streamed.push_str(&stream.finish()?);
        assert_eq!(streamed, text);
        assert_eq!(assets.encode(text, false)?, reply[..7]);
    }
    Ok(())
}
