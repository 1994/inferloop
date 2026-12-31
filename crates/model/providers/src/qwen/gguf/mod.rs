//! Qwen GGUF adapters: the `qwen3vl`, `qwen35`, `qwen35moe`, and `qwen4exp` text architectures and the
//! `qwen3vl_merger` mmproj projector.
mod qwen35;
mod qwen3vl;
mod qwen4;
mod vision;

use infer_models::gguf::MappedTensor;

pub use qwen3vl::QWEN3VL;
pub use qwen4::QWEN4;
pub use qwen35::{QWEN35, QWEN35_MOE};
pub use vision::QWEN3VL_MERGER;

/// Where a routed feed-forward tensor of a block goes under the layer's `mlp` prefix.
fn expert_field(mlp: &str, field: &str, shape: &[usize]) -> Option<MappedTensor> {
    let slot = match field {
        "ffn_gate_inp.weight" => "gate.weight",
        "ffn_gate_exps.weight" => "experts.gate_proj.weight",
        "ffn_up_exps.weight" => "experts.up_proj.weight",
        "ffn_down_exps.weight" => "experts.down_proj.weight",
        "ffn_gate_shexp.weight" => "shared_expert.gate_proj.weight",
        "ffn_up_shexp.weight" => "shared_expert.up_proj.weight",
        "ffn_down_shexp.weight" => "shared_expert.down_proj.weight",
        // Stored as a vector; HF keeps the one-output projection.
        "ffn_gate_inp_shexp.weight" => {
            let [hidden] = *shape else {
                return None;
            };
            return Some(
                MappedTensor::named(format!("{mlp}shared_expert_gate.weight"))
                    .reshaped(vec![1, hidden]),
            );
        }
        _ => return None,
    };
    Some(MappedTensor::named(format!("{mlp}{slot}")))
}
