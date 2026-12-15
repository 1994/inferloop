use super::super::staging::visit_source_bytes;
use infer_core::{ErrorCode, ModelId, Result};
use infer_model_providers::default_registry;
use infer_models::QuantizedPackage;
use std::path::Path;

/// A budget smaller than every fixture tensor: only a host copy can exceed it.
const ONE_BYTE: u64 = 1;

fn example(name: &str) -> Result<QuantizedPackage> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../examples");
    QuantizedPackage::open_with(default_registry()?, root.join(name), ModelId::ONE)
}

#[test]
fn contiguous_tensors_stream_past_the_host_budget() -> Result<()> {
    let mut package = example("qwen-moe-tiny")?;
    let source = package.weights["layers.0.mlp.experts.1.gate_proj.weight"]
        .data()
        .clone();
    assert!(source.bytes > ONE_BYTE);
    let expected = package.read(&source, source.bytes)?;
    let streamed = visit_source_bytes(&mut package, &source, ONE_BYTE, |bytes| Ok(bytes.to_vec()))?;
    assert_eq!(streamed, expected);
    Ok(())
}

#[test]
fn gathered_host_copies_stay_under_the_budget_and_name_the_tensor() -> Result<()> {
    let mut package = example("qwen-next-moe-tiny")?;
    let source = package.weights["layers.0.linear_attn.in_proj_z.weight"]
        .data()
        .clone();
    let error = visit_source_bytes(&mut package, &source, ONE_BYTE, |_| Ok(()))
        .expect_err("a gathered view is copied to the host");
    assert_eq!(error.code, ErrorCode::Capacity);
    assert!(error.message.contains(&source.name), "{}", error.message);
    let copied = visit_source_bytes(&mut package, &source, source.bytes, |bytes| Ok(bytes.len()))?;
    assert_eq!(u64::try_from(copied).ok(), Some(source.bytes));
    Ok(())
}
