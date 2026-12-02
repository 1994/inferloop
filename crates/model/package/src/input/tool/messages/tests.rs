use crate::input::tool::{OutputStreamParser, ParsedOutput, ToolDialect, assemble};

const REPLY: &str = "<|message_model|><|content_thinking|>The user wants colors.<|end_message|>\
<|message_model|><|content_text|>Red, blue and yellow.<|end_message|>\
<|content_model_end_sampling|>";

fn parse_in_chunks(text: &str, split: usize) -> ParsedOutput {
    let mut parser = OutputStreamParser::new(ToolDialect::InklingMessages, None);
    let mut events = Vec::new();
    let mut at = 0;
    while at < text.len() {
        let mut end = (at + split).min(text.len());
        while !text.is_char_boundary(end) {
            end += 1;
        }
        events.extend(parser.feed(&text[at..end]).unwrap());
        at = end;
    }
    events.extend(parser.finish().unwrap());
    assemble(events, parser.truncated())
}

#[test]
fn thinking_and_text_messages_split_into_reasoning_and_content_at_every_chunking() {
    for split in 1..=REPLY.len() {
        let parsed = parse_in_chunks(REPLY, split);
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("The user wants colors."),
            "split {split}"
        );
        assert_eq!(parsed.content, "Red, blue and yellow.", "split {split}");
        assert!(parsed.calls.is_empty() && !parsed.truncated);
    }
}

#[test]
fn a_tool_message_becomes_one_call_with_its_arguments() {
    let reply = "<|message_model|><|content_thinking|>Check it.<|end_message|>\
<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>\
<|content_model_end_sampling|>";
    for split in [1, 7, reply.len()] {
        let parsed = parse_in_chunks(reply, split);
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Paris"}"#);
        assert_eq!(parsed.reasoning.as_deref(), Some("Check it."));
        assert_eq!(parsed.content, "");
    }
}

#[test]
fn a_reply_cut_by_the_length_cap_keeps_its_text_and_withholds_an_open_call() {
    let thinking = parse_in_chunks("<|message_model|><|content_thinking|>Still thin", 3);
    assert_eq!(thinking.reasoning.as_deref(), Some("Still thin"));
    let call = parse_in_chunks(
        "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"ar",
        4,
    );
    assert!(call.calls.is_empty() && call.truncated);
}

#[test]
fn a_tool_body_that_is_not_an_invocation_is_rejected() {
    let mut parser = OutputStreamParser::new(ToolDialect::InklingMessages, None);
    let result = parser.feed("<|message_model|>f<|content_invoke_tool_json|>nope<|end_message|>");
    assert!(result.is_err());
}

#[test]
fn text_after_the_end_of_sampling_is_ignored_and_the_template_selects_the_dialect() {
    let parsed = parse_in_chunks(&format!("{REPLY}<|content_text|>junk<|end_message|>"), 5);
    assert_eq!(parsed.content, "Red, blue and yellow.");
    let template = "{{- \"<|message_model|>\" ~ fn.name ~ \"<|content_invoke_tool_json|>\" -}}";
    assert_eq!(ToolDialect::detect(template), ToolDialect::InklingMessages);
    assert_eq!(
        ToolDialect::from_template(template),
        Some(ToolDialect::InklingMessages)
    );
    assert!(ToolDialect::InklingMessages.keeps_special_tokens());
}
