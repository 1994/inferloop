//! Binding an MLX checkpoint's tensors through its family adapter.
use super::{DeviceWeight, QuantizedPackage, WeightSource, WeightView};
use crate::storage::mlx::{MlxLayout, MlxQuantization};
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
        adapter: &MlxLayout,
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
            let canonical = self.provider.weight_source(&slot, prefix);
            let stored = adapter.stored_name(&canonical);
            let weight = match adapter.expert_bank(&canonical) {
                Some((bank, expert)) if !self.tensor_map.contains_key(&stored) => {
                    self.bind_mlx_expert(quantization, &adapter.stored_name(&bank), expert, &shape)?
                }
                _ => self.bind_mlx_tensor(adapter, quantization, &stored, &shape)?,
            };
            weights.insert(slot, weight);
        }
        self.weights = weights;
        Ok(())
    }

    fn bind_mlx_tensor(
        &mut self,
        adapter: &MlxLayout,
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

impl QuantizedPackage {
    /// Expert `expert` of a stacked `[experts, rows, ...]` bank `stored`, as views of its codes,
    /// scales and biases when the bank is quantized, or of its values when it is not. The
    /// converter applies no value change to expert projections.
    fn bind_mlx_expert(
        &self,
        quantization: &MlxQuantization,
        stored: &str,
        expert: usize,
        shape: &[usize],
    ) -> Result<DeviceWeight> {
        let [rows, columns] = shape else {
            return Err(Error::invalid(format!(
                "{stored}: MLX expert weight must be a matrix"
            )));
        };
        let module = stored.strip_suffix(".weight").unwrap_or(stored);
        let data = self.source(stored)?;
        if !self.tensor_map.contains_key(&format!("{module}.scales")) {
            if !data.dtype.is_host_float() {
                return Err(Error::invalid(format!(
                    "{stored}: MLX expert bank dtype {:?}",
                    data.dtype
                )));
            }
            return Ok(DeviceWeight::Float {
                data: Self::expert_view(data, expert, 0, *rows, *rows, *columns)?,
            });
        }
        let format = quantization.format(module);
        let group = format.group() as usize;
        let per_word = format.codes_per_word() as usize;
        if !columns.is_multiple_of(group) || data.dtype != TensorDtype::U32 {
            return Err(Error::invalid(format!(
                "{module}: MLX {} expert bank does not match the graph shape {shape:?}",
                format.label()
            )));
        }
        let scales = self.source(&format!("{module}.scales"))?;
        let biases = self.source(&format!("{module}.biases"))?;
        if !scales.dtype.is_host_float() || scales.dtype != biases.dtype {
            return Err(Error::invalid(format!(
                "{module}: MLX expert scales and biases must share a float dtype"
            )));
        }
        let groups = columns / group;
        Ok(DeviceWeight::MlxAffine {
            data: Self::expert_view(data, expert, 0, *rows, *rows, columns / per_word)?,
            scales: Self::expert_view(scales, expert, 0, *rows, *rows, groups)?,
            biases: Self::expert_view(biases, expert, 0, *rows, *rows, groups)?,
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
