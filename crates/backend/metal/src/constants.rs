//! Metal launch geometry and byte-budget constants.
//!
//! Binding slots and parameter layouts come from the generated kernel ABI header; the tile
//! geometry here matches the `linear_prefill` threadgroup arrays in `kernels.metal`.

/// Bytes per F32 element on device and in host readbacks.
pub const F32_BYTES: usize = size_of::<f32>();
/// [`F32_BYTES`] widened for byte-budget arithmetic performed in `u64`.
pub const F32_BYTES_U64: u64 = F32_BYTES as u64;
/// One MiB in bytes, for readable device-budget expressions.
pub const MIB: usize = 1024 * 1024;
/// One MiB in bytes widened for budgets stored as `u64`.
pub const MIB_U64: u64 = MIB as u64;
/// SIMD execution width the tiled prefill kernel is compiled for.
pub const TILED_PREFILL_SIMD_WIDTH: u64 = 32;
/// Threads per threadgroup of the tiled prefill GEMM dispatch.
pub const TILED_PREFILL_THREADGROUP: u64 = 128;
/// Token rows one tiled prefill threadgroup computes.
pub const TILED_PREFILL_TILE_ROWS: u64 = 4;
/// Output columns one tiled prefill threadgroup computes.
pub const TILED_PREFILL_TILE_COLUMNS: u64 = 4;
/// Largest threadgroup requested for an untiled decode dispatch.
pub const MAX_DECODE_THREADGROUP: u64 = 64;
/// Nanoseconds per second, for Metal command-buffer timestamp conversion.
pub const NANOS_PER_SECOND: f64 = 1e9;
/// Nanoseconds per microsecond, for integer duration conversion.
pub const NANOS_PER_MICROSECOND: u64 = 1000;
/// Nanoseconds per microsecond as `f64`, for trace timestamp scaling.
pub const NANOS_PER_MICROSECOND_F64: f64 = 1000.0;
/// Task metadata a single in-flight ticket can hold.
pub const MAX_TICKET_TASKS: usize = 64;
/// Reusable task-output vectors kept in the completion pool.
pub const COMPLETION_POOL_SIZE: usize = 4;
/// Prefix entries the KV prefix cache retains at once.
pub const MAX_PREFIX_ENTRIES: usize = 4096;
