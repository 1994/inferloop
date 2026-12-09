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

#[test]
fn operator_labels_name_each_operator_once() {
    // Profiles and censuses group by these names; products and scales stay distinct.
    assert_eq!(TensorOp::Linear.label(), "linear");
    assert_eq!(TensorOp::Multiply.label(), "multiply");
    assert_eq!(TensorOp::Scale.label(), "scale");
    assert_eq!(
        TensorOp::GatedNorm {
            head_dim: 1,
            epsilon: 0.0
        }
        .label(),
        "gated_norm"
    );
    assert_eq!(
        TensorOp::Split {
            widths: vec![],
            heads: 0
        }
        .label(),
        "split"
    );
}
