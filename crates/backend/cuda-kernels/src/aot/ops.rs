//! Device work outside the kernel families: eager projections and probes, parameter packing, and
//! metadata writes before a graph's replay.
//!
//! Under `--features fatbin` on Linux, each operation executes directly on the CUDA driver via the
//! embedded multi-arch fatbins; without `fatbin`, each reports unsupported except where an AOT
//! manifest provides it.
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use super::projection::{
    dense_matvec_direct, fp8_matvec_direct, initialize_fp4_probe_direct, load_rotary_direct,
    nvfp4_matvec_direct, update_metadata_direct, update_rotary_direct,
};
#[cfg(all(feature = "fatbin", target_os = "linux"))]
use super::recurrent::pack_parameters_direct;
use super::runtime::{Allocation, DType, Device, Graph, f4e2m1fnx2, f8e4m3fn};
use crate::contract::{Buffer, MatvecGeometry, ProbeGeometry};
#[cfg(not(all(feature = "fatbin", target_os = "linux")))]
use infer_core::Error;
use infer_core::Result;

/// Fields of one control-metadata row, as the cuTile build writes it.
const METADATA_FIELDS: usize = 4;
/// Axes of a rotary position: time, height and width.
const ROTARY_AXES: usize = 3;

#[cfg(not(all(feature = "fatbin", target_os = "linux")))]
fn unsupported<T>(operation: &str) -> Result<T> {
    Err(Error::unsupported(format!(
        "{operation} is not provided by this kernel source"
    )))
}

/// `w · x` for a row-major `[rows, columns]` weight, as a fresh allocation.
/// # Errors
/// Fails when buffer extents disagree, `T` is unsupported, or the launch fails.
pub fn dense_matvec<T: DType>(
    device: &Device,
    x: Buffer<'_, f32>,
    w: Buffer<'_, T>,
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        dense_matvec_direct(device, x, w, geometry)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, x, w, geometry);
        unsupported("dense_matvec")
    }
}

/// FP8 channel-scaled weights with F32 activations and accumulation.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn fp8_matvec(
    device: &Device,
    x: Buffer<'_, f32>,
    weights: (Buffer<'_, f8e4m3fn>, Buffer<'_, f32>),
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        fp8_matvec_direct(device, x, weights, geometry)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, x, weights, geometry);
        unsupported("fp8_matvec")
    }
}

/// Packed NVFP4 weights with F32 activations and accumulation; `group` columns share a scale.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn nvfp4_matvec(
    device: &Device,
    x: Buffer<'_, f32>,
    weights: (Buffer<'_, f4e2m1fnx2>, Buffer<'_, f8e4m3fn>),
    scaling: (f32, usize),
    geometry: MatvecGeometry,
) -> Result<Allocation<f32>> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        nvfp4_matvec_direct(device, x, weights, scaling, geometry)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, x, weights, scaling, geometry);
        unsupported("nvfp4_matvec")
    }
}

/// Fill a probe input and quantize it into FP4 codes and scales.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn initialize_fp4_probe(
    device: &Device,
    input: Buffer<'_, f32>,
    quantized: (Buffer<'_, f4e2m1fnx2>, Buffer<'_, f8e4m3fn>),
    scale: f32,
    geometry: ProbeGeometry,
) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        initialize_fp4_probe_direct(device, input, quantized, scale, geometry)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, input, quantized, scale, geometry);
        unsupported("initialize_fp4_probe")
    }
}

/// Pack the immutable decay rate and bias of a delta node into one tensor.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn pack_parameters(
    device: &Device,
    parameters: Buffer<'_, f32>,
    rate: Buffer<'_, f32>,
    bias: Buffer<'_, f32>,
) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        pack_parameters_direct(device, parameters, rate, bias)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, parameters, rate, bias);
        unsupported("pack_parameters")
    }
}

/// Write control metadata before the graph's next replay, on the graph's stream.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn update_metadata(
    graph: &Graph,
    output: Buffer<'_, i32>,
    values: [i32; METADATA_FIELDS],
) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        update_metadata_direct(graph, output, values)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (graph, output, values);
        unsupported("update_metadata")
    }
}

/// Write control metadata and independent rotary coordinates on the graph's stream.
/// # Errors
/// Fails when buffer extents disagree, coordinates overflow, or the launch fails.
pub fn update_rotary(
    graph: &Graph,
    output: Buffer<'_, i32>,
    values: [i32; METADATA_FIELDS],
    position: [usize; ROTARY_AXES],
) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        update_rotary_direct(graph, output, values, position)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (graph, output, values, position);
        unsupported("update_rotary")
    }
}

/// Load the rotary metadata write before any submission.
/// # Errors
/// Fails when buffer extents disagree or the launch fails.
pub fn load_rotary(device: &Device, output: Buffer<'_, i32>) -> Result<()> {
    #[cfg(all(feature = "fatbin", target_os = "linux"))]
    {
        load_rotary_direct(device, output)
    }
    #[cfg(not(all(feature = "fatbin", target_os = "linux")))]
    {
        let _ = (device, output);
        unsupported("load_rotary")
    }
}
