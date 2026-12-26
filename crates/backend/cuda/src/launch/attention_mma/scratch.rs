//! One reusable 16-bit staging allocation per program, shared across layers and widths.
use super::{Arithmetic, catalog};
use crate::device::CudaDevice;
use crate::kernel_source::runtime::{Allocation, DType, bf16, f16};
use infer_core::Result;
use infer_cuda_kernels::contract::Owner;
use infer_cuda_kernels::contract::catalog::{ATTENTION_PREFILL_FA3_BF16, FLASHINFER_HEADER_WORDS};

/// 16-bit Q/K/V/O staging plus the metadata words and optional Hopper per-row LSE buffer.
pub(super) struct Buffers<T: DType> {
    pub query: Allocation<T>,
    pub keys: Allocation<T>,
    pub values: Allocation<T>,
    pub output: Allocation<T>,
    pub used: Allocation<i32>,
    pub lse: Option<Allocation<f32>>,
}

impl<T: DType> Buffers<T> {
    fn new(
        device: &CudaDevice,
        capacity: usize,
        lanes: usize,
        q_width: usize,
        kv_width: usize,
        lse_elems: usize,
    ) -> Result<Self> {
        let q = lanes * q_width;
        let kv = capacity * kv_width;
        let runtime = device.runtime();
        let lse = if lse_elems > 0 {
            Some(runtime.zeros(lse_elems)?)
        } else {
            None
        };
        Ok(Self {
            query: runtime.zeros(q)?,
            keys: runtime.zeros(kv)?,
            values: runtime.zeros(kv)?,
            output: runtime.zeros(q)?,
            used: runtime.zeros(FLASHINFER_HEADER_WORDS)?,
            lse,
        })
    }

    fn pointers(&self) -> [u64; catalog::OPERANDS] {
        [
            self.query.buffer().address(),
            self.keys.buffer().address(),
            self.values.buffer().address(),
            self.output.buffer().address(),
            self.used.buffer().address(),
        ]
    }

    fn lse_ptr(&self) -> u64 {
        self.lse.as_ref().map_or(0, |buf| buf.buffer().address())
    }

    fn owners(&self) -> Vec<Owner> {
        [
            self.query.buffer().owner(),
            self.keys.buffer().owner(),
            self.values.buffer().owner(),
            self.output.buffer().owner(),
            self.used.buffer().owner(),
            self.lse.as_ref().and_then(|buf| buf.buffer().owner()),
        ]
        .into_iter()
        .flatten()
        .cloned()
        .collect()
    }
}

pub(super) enum Scratch {
    Bf16(Buffers<bf16>),
    F16(Buffers<f16>),
}

impl Scratch {
    pub(super) fn new(
        device: &CudaDevice,
        capacity: usize,
        lanes: usize,
        q_width: usize,
        kv_width: usize,
        arithmetic: Arithmetic,
    ) -> Result<Self> {
        let lse_elems = if arithmetic == Arithmetic::Bf16
            && device.target().admits(&ATTENTION_PREFILL_FA3_BF16)
        {
            lanes.saturating_mul(q_width / catalog::HEAD_DIM_64)
        } else {
            0
        };
        Ok(match arithmetic {
            Arithmetic::Bf16 => Self::Bf16(Buffers::new(
                device, capacity, lanes, q_width, kv_width, lse_elems,
            )?),
            Arithmetic::F16 => {
                Self::F16(Buffers::new(device, capacity, lanes, q_width, kv_width, 0)?)
            }
        })
    }

    pub(super) fn pointers(&self) -> [u64; catalog::OPERANDS] {
        match self {
            Self::Bf16(buffers) => buffers.pointers(),
            Self::F16(buffers) => buffers.pointers(),
        }
    }

    pub(super) fn lse_ptr(&self) -> u64 {
        match self {
            Self::Bf16(buffers) => buffers.lse_ptr(),
            Self::F16(buffers) => buffers.lse_ptr(),
        }
    }

    /// What a graph recording over this scratch must keep alive.
    pub(super) fn owners(&self) -> Vec<Owner> {
        match self {
            Self::Bf16(buffers) => buffers.owners(),
            Self::F16(buffers) => buffers.owners(),
        }
    }
}
