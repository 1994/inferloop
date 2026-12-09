//! Operator fields added after graphs were first serialized default to the earlier meaning.
use infer_ir::{RouteScoring, TensorOp};
use std::error::Error;

#[test]
fn attention_serialized_before_bias_and_sinks_reads_as_plain_attention()
-> Result<(), Box<dyn Error>> {
    let stored = r#"{"Attention":{"query_heads":24,"kv_heads":4,"head_dim":256,"window":null}}"#;
    let op: TensorOp = serde_json::from_str(stored)?;
    assert_eq!(
        op,
        TensorOp::Attention {
            query_heads: 24,
            kv_heads: 4,
            head_dim: 256,
            window: None,
            bias: None,
            sinks: false,
            bidirectional: false,
            scale: None,
            sparse: None,
        }
    );
    Ok(())
}

#[test]
fn routing_serialized_before_scoring_reads_as_softmax() -> Result<(), Box<dyn Error>> {
    let stored = r#"{"MoeRoute":{"experts":256,"active":8,"normalize":true}}"#;
    let op: TensorOp = serde_json::from_str(stored)?;
    let TensorOp::MoeRoute { scoring, .. } = op else {
        return Err("a routing operator".into());
    };
    assert_eq!(scoring, RouteScoring::Softmax);
    Ok(())
}
