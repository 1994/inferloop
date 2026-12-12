//! Expected strings are Python 3's `json.dumps` of the same value with the same arguments.
use super::super::tojson::tojson;
use minijinja::Environment;
use minijinja::value::Serde;
use serde_json::json;

fn render(arguments: &str) -> String {
    let mut env = Environment::new();
    env.add_filter("tojson", tojson);
    let source = format!("{{{{ value | tojson({arguments}) }}}}");
    let value = json!({"a": {}, "b": [1, {"a": "é\n\"<x>", "z": null}], "c": [], "d": true, "e": 1.5, "f": "😀"});
    env.render_str(&source, Serde(json!({ "value": value })))
        .unwrap()
}

#[test]
fn defaults_match_transformers_inline_separators_without_html_escapes() {
    assert_eq!(
        render(""),
        "{\"a\": {}, \"b\": [1, {\"a\": \"é\\n\\\"<x>\", \"z\": null}], \"c\": [], \"d\": true, \"e\": 1.5, \"f\": \"😀\"}"
    );
}

#[test]
fn compact_separators_with_sorted_ascii_keys() {
    assert_eq!(
        render("sort_keys=true, separators=(\",\", \":\"), ensure_ascii=true"),
        "{\"a\":{},\"b\":[1,{\"a\":\"\\u00e9\\n\\\"<x>\",\"z\":null}],\"c\":[],\"d\":true,\"e\":1.5,\"f\":\"\\ud83d\\ude00\"}"
    );
}

#[test]
fn numeric_and_text_indents_break_lines_and_keep_empty_containers_inline() {
    assert_eq!(
        render("indent=2, sort_keys=true, ensure_ascii=true"),
        "{\n  \"a\": {},\n  \"b\": [\n    1,\n    {\n      \"a\": \"\\u00e9\\n\\\"<x>\",\n      \"z\": null\n    }\n  ],\n  \"c\": [],\n  \"d\": true,\n  \"e\": 1.5,\n  \"f\": \"\\ud83d\\ude00\"\n}"
    );
    assert_eq!(
        render("indent=\"\\t\", sort_keys=true"),
        "{\n\t\"a\": {},\n\t\"b\": [\n\t\t1,\n\t\t{\n\t\t\t\"a\": \"é\\n\\\"<x>\",\n\t\t\t\"z\": null\n\t\t}\n\t],\n\t\"c\": [],\n\t\"d\": true,\n\t\"e\": 1.5,\n\t\"f\": \"😀\"\n}"
    );
}

#[test]
fn unknown_keywords_and_bad_separators_are_errors() {
    let mut env = Environment::new();
    env.add_filter("tojson", tojson);
    assert!(env.render_str("{{ 1 | tojson(colour=1) }}", ()).is_err());
    assert!(
        env.render_str("{{ 1 | tojson(separators=(\",\",)) }}", ())
            .is_err()
    );
}
