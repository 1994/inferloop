//! Checks and times the block-128 FP8 projection kernels of a Hopper `sm_90` card.
//!
//! Every tile kernel must match the native kernel on a small product and `cublasLt` on each prompt
//! product of a dense 27B model; the table then shows which kernel the loader would pick.

#[cfg(cuda_backend)]
mod check {
    use infer_backend_cuda::benchmark::block_fp8_products;
    use infer_backend_cuda::device::CudaDevice;
    use infer_core::{Error, Result};

    /// Rows of a full prompt chunk, of the graph below it and of the standard one.
    const ROWS: [usize; 3] = [4_096, 3_072, 2_048];
    /// Outputs and columns: MLP up and gate, MLP down, then the attention query and the
    /// recurrent `q k v`, gate, output and attention key projections.
    const PROJECTIONS: [[usize; 2]; 7] = [
        [17_408, 5_120],
        [5_120, 17_408],
        [12_288, 5_120],
        [10_240, 5_120],
        [6_144, 5_120],
        [5_120, 6_144],
        [1_024, 5_120],
    ];
    /// FLOPs of one multiply-accumulate, and milliseconds times teraflops in one FLOP.
    const FLOPS_PER_PRODUCT: f64 = 2.0;
    const FLOPS_PER_TERA_MS: f64 = 1.0e9;

    pub fn run() -> Result<()> {
        let device = CudaDevice::new(0)?;
        println!(
            "DEVICE {} target={}",
            device.tile().name()?,
            device.target().name()
        );
        let shapes: Vec<_> = ROWS
            .iter()
            .flat_map(|&m| PROJECTIONS.map(|[n, k]| [m, n, k]))
            .collect();
        for row in block_fp8_products(&device, &shapes)? {
            let flops = row
                .extents
                .iter()
                .try_fold(FLOPS_PER_PRODUCT, |flops, &extent| {
                    u32::try_from(extent).map(|extent| flops * f64::from(extent))
                })
                .map_err(|error| Error::invalid(error.to_string()))?;
            let teraflops = |ms: f32| flops / f64::from(ms) / FLOPS_PER_TERA_MS;
            let [m, n, k] = row.extents;
            println!(
                "BLOCK_FP8 {m}x{n}x{k} cublaslt={:.4}ms ({:.0} TFLOPS)",
                row.library_ms,
                teraflops(row.library_ms)
            );
            for time in &row.tiles {
                let [rows, outputs] = time.tile;
                println!(
                    "  tile {rows}x{outputs}: {:.4}ms ({:.0} TFLOPS) speedup={:.3}x",
                    time.ms,
                    teraflops(time.ms),
                    time.speedup
                );
            }
        }
        println!("HOPPER_PROJECTION_CHECK_COMPLETE PASS");
        Ok(())
    }
}

#[cfg(cuda_backend)]
use std::error::Error as StdError;

#[cfg(cuda_backend)]
fn main() -> Result<(), Box<dyn StdError>> {
    check::run()?;
    Ok(())
}

#[cfg(not(cuda_backend))]
fn main() {
    eprintln!("This verification binary requires Linux or Windows and the cuda-aot feature.");
}
