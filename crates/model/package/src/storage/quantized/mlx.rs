//! Binding an MLX checkpoint's tensors through its family adapter.
use super::{DeviceWeight, QuantizedPackage, WeightSource, WeightView};
use crate::storage::mlx::{MlxArchitecture, MlxQuantization};
use crate::storage::transform::ValueTransform;
use crate::{TensorDtype, convert_float_bytes};
use infer_core::{Error, Result};
use infer_ir::TensorStorage;
use std::collections::BTreeMap;

/// Shard name of tensors decoded and transformed on the host at bind time.
pub(super) const DECODED_SHARD: &str = "decoded";

impl QuantizedPackage {
    /// Bind every graph weight from its MLX-stored tensor.
    pub(super) fn bind_mlx(
        &mut self,
        adapter: &dyn MlxArchitecture,
        quantization: &MlxQuantization,
    ) -> Result<()> {
        let anchor = self.provider.anchor_slot();
        let prefix = self
            .provider
            .weight_prefixes()
            .iter()
            .copied()
            .find(|prefix| {
                self.tensor_map
                    .contains_key(&adapter.stored_name(&format!("{prefix}{anchor}")))
            })
            .ok_or_else(|| Error::invalid(format!("missing MLX tensor for {anchor}")))?;
        let mut weights = BTreeMap::new();
        let slots: Vec<_> = self
            .graph
            .tensors
            .iter()
            .filter_map(|spec| match &spec.storage {
                TensorStorage::Weight { slot } => Some((slot.clone(), spec.shape.clone())),
                _ => None,
            })
            .collect();
        for (slot, shape) in slots {
            let stored = adapter.stored_name(&self.provider.weight_source(&slot, prefix));
            let weight = self.bind_mlx_tensor(adapter, quantization, &stored, &shape)?;
            weights.insert(slot, weight);
        }
        self.weights = weights;
        Ok(())
    }

    fn bind_mlx_tensor(
        &mut self,
        adapter: &dyn MlxArchitecture,
        quantization: &MlxQuantization,
        stored: &str,
        shape: &[usize],
    ) -> Result<DeviceWeight> {
        let module = stored.strip_suffix(".weight").unwrap_or(stored);
        let scales_name = format!("{module}.scales");
        if self.tensor_map.contains_key(&scales_name) {
            return self.bind_mlx_affine(quantization, module, stored, shape);
        }
        let mut data = self.source(stored)?;
        let stored_rank = data.shape.len();
        if !data.dtype.is_host_float() || !same_layout(&data.shape, shape) {
            return Err(Error::invalid(format!(
                "{stored}: floating weight dtype/shape mismatch"
            )));
        }
        if data.shape != shape {
            // Row-major tensors whose shapes differ only by unit dimensions share their bytes.
            data.view = Some(WeightView {
                stored_shape: data.shape.clone(),
                element_offset: 0,
                rows: vec![],
                columns: None,
            });
            data.shape = shape.to_vec();
        }
        let transform = adapter.transform(stored, stored_rank);
        if transform == ValueTransform::Identity {
            return Ok(DeviceWeight::Float { data });
        }
        let bytes = convert_float_bytes(self.read_view(&data, u64::MAX)?, data.dtype)?;
        let mut values: Vec<f32> = bytes
            .as_chunks::<{ size_of::<f32>() }>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        transform.undo(&mut values)?;
        let decoded: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let source = WeightSource {
            name: stored.into(),
            shard: DECODED_SHARD.into(),
            dtype: TensorDtype::F32,
            shape: shape.to_vec(),
            bytes: decoded.len() as u64,
            view: None,
        };
        self.decoded.insert(stored.into(), decoded);
        Ok(DeviceWeight::Float { data: source })
    }

    fn bind_mlx_affine(
        &self,
        quantization: &MlxQuantization,
        module: &str,
        stored: &str,
        shape: &[usize],
    ) -> Result<DeviceWeight> {
        let format = quantization.format(module);
        let data = self.source(stored)?;
        let scales = self.source(&format!("{module}.scales"))?;
        let biases = self.source(&format!("{module}.biases"))?;
        let [rows, columns] = shape else {
            return Err(Error::invalid(format!(
                "{module}: MLX quantized weight must be a matrix"
            )));
        };
        let per_word = format.codes_per_word() as usize;
        let group = format.group() as usize;
        let groups = [*rows, columns / group];
        if !columns.is_multiple_of(group)
            || data.dtype != TensorDtype::U32
            || data.shape != [*rows, columns / per_word]
            || !scales.dtype.is_host_float()
            || scales.dtype != biases.dtype
            || scales.shape != groups
            || biases.shape != groups
        {
            return Err(Error::invalid(format!(
                "{module}: MLX {} binding does not match the graph shape {shape:?}",
                format.label()
            )));
        }
        Ok(DeviceWeight::MlxAffine {
            data,
            scales,
            biases,
            format,
        })
    }
}

/// Whether two row-major shapes describe the same bytes: equal once unit dimensions are dropped.
fn same_layout(stored: &[usize], expected: &[usize]) -> bool {
    let significant = |shape: &[usize]| {
        shape
            .iter()
            .copied()
            .filter(|d| *d != 1)
            .collect::<Vec<_>>()
    };
    significant(stored) == significant(expected)
}
