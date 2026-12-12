use super::encode_base64;
use super::request::{EmbeddingRequest, EncodingFormat, PreparedInputs};
use crate::http::openai::error::{ParameterProblem, RequestError};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use infer_ir::Pooling;

#[test]
fn request_accepts_single_and_batch_text_and_tokens() {
    let single: EmbeddingRequest = serde_json::from_str(
        r#"{"model":"embeddinggemma-2","input":"hello world","dimensions":256,"encoding_format":"base64"}"#,
    )
    .expect("valid single request");
    let (validated, inputs) = single.validate(Pooling::Mean).expect("validates");
    assert_eq!(validated.model, "embeddinggemma-2");
    assert_eq!(validated.dimensions, Some(256));
    assert_eq!(validated.encoding_format, EncodingFormat::Base64);
    assert!(validated.normalize);
    assert_eq!(validated.pooling, Pooling::Mean);
    assert!(matches!(inputs, PreparedInputs::Texts(v) if v == vec!["hello world"]));

    let causal_default: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"qwen3-embedding","input":"hello world"}"#)
            .expect("valid causal embedding request");
    let (causal_validated, _) = causal_default.validate(Pooling::Last).expect("validates");
    assert_eq!(causal_validated.pooling, Pooling::Last);

    let batch: EmbeddingRequest = serde_json::from_str(
        r#"{"model":"embeddinggemma-2","input":["a","b"],"pooling":"last","normalize":false}"#,
    )
    .expect("valid batch request");
    let (validated, inputs) = batch.validate(Pooling::Mean).expect("validates");
    assert_eq!(validated.pooling, Pooling::Last);
    assert!(!validated.normalize);
    assert!(matches!(inputs, PreparedInputs::Texts(v) if v == vec!["a", "b"]));

    let tokens: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"embeddinggemma-2","input":[[2,10,1],[2,20,30,1]]}"#)
            .expect("valid token batch request");
    let (_, inputs) = tokens.validate(Pooling::Mean).expect("validates");
    assert!(matches!(inputs, PreparedInputs::Tokens(v) if v.len() == 2));

    let multimodal: EmbeddingRequest = serde_json::from_str(
        r#"{"model":"embeddinggemma-2","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"text","text":"caption"}]}]}"#,
    )
    .expect("valid multimodal messages request");
    let (_, inputs) = multimodal.validate(Pooling::Mean).expect("validates");
    assert!(matches!(inputs, PreparedInputs::Messages(v) if v.len() == 1));
}

fn rejected(error: RequestError) -> super::super::error::InvalidParameter {
    match error {
        RequestError::Parameter(error) => error,
        RequestError::Other(error) => panic!("expected a parameter error, got {error:?}"),
    }
}

#[test]
fn request_rejects_empty_and_zero_dimensions() {
    let zero_dim: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"m","input":"hi","dimensions":0}"#).expect("parses");
    let error = rejected(
        zero_dim
            .validate(Pooling::Mean)
            .err()
            .expect("validation must fail"),
    );
    assert_eq!(error.param, "dimensions");
    assert_eq!(error.problem, ParameterProblem::InvalidValue);

    let empty_batch: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"m","input":[]}"#).expect("parses");
    let error = rejected(
        empty_batch
            .validate(Pooling::Mean)
            .err()
            .expect("validation must fail"),
    );
    assert_eq!(error.param, "input");
    assert_eq!(error.problem, ParameterProblem::InvalidValue);

    let both: EmbeddingRequest = serde_json::from_str(
        r#"{"model":"m","input":"hi","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .expect("parses");
    let error = rejected(
        both.validate(Pooling::Mean)
            .err()
            .expect("validation must fail"),
    );
    assert_eq!(error.param, "messages");
    assert_eq!(error.problem, ParameterProblem::InvalidValue);

    let neither: EmbeddingRequest = serde_json::from_str(r#"{"model":"m"}"#).expect("parses");
    let error = rejected(
        neither
            .validate(Pooling::Mean)
            .err()
            .expect("validation must fail"),
    );
    assert_eq!(error.param, "input");
    assert_eq!(error.problem, ParameterProblem::Missing);

    let empty_sequence: EmbeddingRequest =
        serde_json::from_str(r#"{"model":"m","input":[[1,2],[]]}"#).expect("parses");
    let error = rejected(
        empty_sequence
            .validate(Pooling::Mean)
            .err()
            .expect("validation must fail"),
    );
    assert_eq!(error.param, "input[1]");
    assert_eq!(error.problem, ParameterProblem::Missing);

    assert!(
        serde_json::from_str::<EmbeddingRequest>(
            r#"{"model":"m","input":"hi","encoding_format":"int8"}"#
        )
        .is_err()
    );
    // Unknown parameters are refused instead of silently ignored.
    assert!(
        serde_json::from_str::<EmbeddingRequest>(r#"{"model":"m","input":"hi","bogus":1}"#)
            .is_err()
    );
    assert!(
        serde_json::from_str::<EmbeddingRequest>(
            r#"{"model":"m","messages":[{"role":"user","content":"hi","bogus":1}]}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<EmbeddingRequest>(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi","bogus":1}]}]}"#
        )
        .is_err()
    );
    assert!(
        serde_json::from_str::<EmbeddingRequest>(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA","bogus":1}}]}]}"#
        )
        .is_err()
    );
}

#[test]
fn base64_encoder_matches_standard_rfc4648_across_padding_cases() {
    for len in 0..=19 {
        let bytes: Vec<u8> = (0..len)
            .map(|i| u8::try_from((i * 37 + 13) % 256).expect("byte"))
            .collect();
        assert_eq!(encode_base64(&bytes), STANDARD.encode(&bytes));
    }
}
