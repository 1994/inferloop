use super::super::draft::map_dspine_weights;
use super::super::{TensorDtype, WeightSource};
use crate::providers::dspine::DSpineBridgeConfig;
use crate::storage::safetensors::SafetensorsFile;
use infer_core::Result;
use std::collections::BTreeMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn dspine_stacked_bridge_slices_preserve_stored_tensor_names_and_read_distinct_bytes() -> Result<()>
{
    let early_name = "selected_prefix_bridge.early_read_weights";
    let write_name = "selected_prefix_bridge.feature_write_weights";
    let early_vals: Vec<f32> = (0..12).map(|v| v as f32).collect();
    let write_vals: Vec<f32> = (100..118).map(|v| v as f32).collect();
    let mut payload = Vec::with_capacity((early_vals.len() + write_vals.len()) * 4);
    for v in early_vals.iter().chain(&write_vals) {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let early_bytes = early_vals.len() * 4;
    let total_bytes = payload.len();
    let header = serde_json::json!({
        early_name: {
            "dtype": "F32",
            "shape": [2, 2, 3],
            "data_offsets": [0, early_bytes]
        },
        write_name: {
            "dtype": "F32",
            "shape": [3, 2, 3],
            "data_offsets": [early_bytes, total_bytes]
        }
    })
    .to_string();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let path = std::env::temp_dir().join(format!("infer-dspine-stack-test-{stamp}.safetensors"));
    let mut file_bytes = Vec::with_capacity(8 + header.len() + payload.len());
    file_bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(header.as_bytes());
    file_bytes.extend_from_slice(&payload);
    fs::write(&path, file_bytes).map_err(|e| infer_core::Error::invalid(e.to_string()))?;

    let result = (|| -> Result<()> {
        let shard = SafetensorsFile::open(&path)?;
        let mut sources = BTreeMap::new();
        for (name, meta) in &shard.tensors {
            sources.insert(
                name.clone(),
                WeightSource {
                    name: name.clone(),
                    shard: "model.safetensors".to_owned(),
                    dtype: meta.dtype,
                    shape: meta.shape.clone(),
                    bytes: meta.byte_len(),
                    view: None,
                },
            );
        }
        let bridge = DSpineBridgeConfig {
            transfer_dim: 2,
            message_dim: 3,
            transition_top_k: 4,
            transfer_space_eps: 1e-6,
            block_size: 4,
            num_layers: 3,
        };
        let mapped = map_dspine_weights(&sources, None, 3, &bridge)?;

        let read_slice = |slot: &str, expected_name: &str| -> Result<Vec<f32>> {
            let src = mapped
                .get(slot)
                .ok_or_else(|| infer_core::Error::invalid(format!("missing slot {slot}")))?
                .data();
            assert_eq!(src.name, expected_name);
            assert_eq!(src.dtype, TensorDtype::F32);
            assert_eq!(src.shape, [2, 3]);
            let view = src
                .view
                .as_ref()
                .ok_or_else(|| infer_core::Error::invalid("missing slice view"))?;
            let meta = shard
                .tensors
                .get(&src.name)
                .ok_or_else(|| infer_core::Error::invalid("stored tensor lookup failed"))?;
            assert_eq!(meta.shape, view.stored_shape);
            let start = usize::try_from(view.element_offset * src.dtype.bytes())
                .map_err(|e| infer_core::Error::invalid(e.to_string()))?;
            let end = start
                + usize::try_from(src.bytes)
                    .map_err(|e| infer_core::Error::invalid(e.to_string()))?;
            let raw = shard.bytes(&src.name, u64::MAX)?;
            Ok(raw[start..end]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect())
        };

        assert_eq!(
            read_slice("injection.readouts.0.weight", early_name)?,
            vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        );
        assert_eq!(
            read_slice("injection.readouts.1.weight", early_name)?,
            vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0]
        );
        assert_eq!(
            read_slice("injection.writes.0.weight", write_name)?,
            vec![100.0, 101.0, 102.0, 103.0, 104.0, 105.0]
        );
        assert_eq!(
            read_slice("injection.writes.2.weight", write_name)?,
            vec![112.0, 113.0, 114.0, 115.0, 116.0, 117.0]
        );
        Ok(())
    })();
    let _ = fs::remove_file(&path);
    result
}
