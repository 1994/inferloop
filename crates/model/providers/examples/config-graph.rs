//! Print the dataflow graph a configuration lowers to, as JSON, for checks outside Rust.
use infer_core::ModelId;
use infer_model_providers::default_registry;
use std::env::args;
use std::error::Error;
use std::fs::read;

fn main() -> Result<(), Box<dyn Error>> {
    let path = args().nth(1).ok_or("usage: config-graph <config.json>")?;
    let config = read(path)?;
    let provider = default_registry()?.resolve(&config)?;
    let imported = provider.import(ModelId::ONE, &config)?;
    let graph = provider.graph(&imported.model)?;
    println!("{}", serde_json::to_string(&graph)?);
    Ok(())
}
