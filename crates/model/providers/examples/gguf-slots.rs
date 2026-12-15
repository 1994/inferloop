//! Write a GGUF package's synthesized config and tokenizer, its graph and where each canonical slot is stored,
//! for checks that read the file outside Rust.
use infer_core::ModelId;
use infer_model_providers::default_registry;
use infer_models::ValueTransform;
use infer_models::gguf::GgufPackage;
use serde_json::{Map, Value, json};
use std::env::args;
use std::error::Error;
use std::fs::write;
use std::path::Path;

fn transform(transform: ValueTransform) -> Value {
    match transform {
        ValueTransform::Identity => json!(null),
        ValueTransform::PlusOne => json!({"kind": "plus_one"}),
        ValueTransform::NegatedExp => json!({"kind": "negated_exp"}),
        ValueTransform::Transposed { rows, columns } => {
            json!({"kind": "transposed", "rows": rows, "columns": columns})
        }
        ValueTransform::FlippedTransposed { rows, columns } => {
            json!({"kind": "flipped_transposed", "rows": rows, "columns": columns})
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = args().skip(1);
    let (path, out) = arguments
        .next()
        .zip(arguments.next())
        .ok_or("usage: gguf-slots <model.gguf> <out-dir>")?;
    let out = Path::new(&out);
    let package = GgufPackage::open_auto_in(default_registry()?, &path)?;
    let provider = default_registry()?.resolve(package.config())?;
    let imported = provider.import(ModelId::ONE, package.config())?;
    let graph = provider.graph(&imported.model)?;
    let mut slots = Map::new();
    for (name, slot) in package.slots() {
        slots.insert(
            name.clone(),
            json!({
                "source": slot.source,
                "shape": slot.shape,
                "transform": transform(slot.transform),
            }),
        );
    }
    write(out.join("config.json"), package.config())?;
    write(out.join("tokenizer.json"), package.tokenizer())?;
    write(out.join("graph.json"), serde_json::to_vec(&graph)?)?;
    write(out.join("slots.json"), serde_json::to_vec(&slots)?)?;
    Ok(())
}
