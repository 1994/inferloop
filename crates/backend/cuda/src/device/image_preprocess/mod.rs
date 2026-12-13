//! CUDA image preprocessing plans and device execution.
mod axis;
mod capability;
mod direct;
mod geometry;
mod launch;
mod nvjpeg;
mod source;
mod staging;
mod tables;
mod worker;

use self::direct::Direct;
use self::geometry::{Geometry, PATCH_WIDTH};
use self::launch::Kernels;
use self::nvjpeg::LazyDecoder;
use self::source::Source;
use self::staging::UploadPool;
use self::tables::TableCache;
use crate::device::toolkit_paths::LibraryProbeStatus;
use crate::device::{CudaDevice, device_error};
use crate::kernel_source::runtime::{Allocation, Function, Module, image_preprocess_image};
use infer_core::{Error, ErrorCode, Result};
use infer_cuda_kernels::contract::target::ImageKernel;
use infer_ir::{EncodedImageInput, ImageTransform};
use infer_spi::ImagePreprocessing;
use std::sync::Arc;

pub use capability::Capability;

/// Probe outcome for the optional runtime-loaded `nvjpeg` shared library.
pub fn nvjpeg_probe_status() -> LibraryProbeStatus {
    nvjpeg::probe_status()
}

const PORTABLE_PTX: &str = include_str!(
    "../../../../cuda-kernels/kernels/image-preprocess-portable/preprocess-batch-strict-sm70.ptx"
);

/// An equal-geometry batch of packed RGB8 images accepted by this CUDA processor.
pub struct ImageBatch {
    pixels: Arc<Vec<u8>>,
    geometry: Geometry,
}

impl ImageBatch {
    /// Validate the image transformation and move the shared RGB8 owner into a batch.
    ///
    /// Images are consecutive in row-major RGB order and all use `transform`. The processor
    /// retains the shared owner until the device copy has completed.
    /// # Errors
    /// Rejects unsupported transforms, zero/overflowing batch dimensions or a wrong byte count.
    pub fn new(pixels: Arc<Vec<u8>>, count: usize, transform: ImageTransform) -> Result<Self> {
        if !Capability.supports(&transform) {
            return Err(Error::unsupported(
                "CUDA image processor cannot execute this transform",
            ));
        }
        let geometry = Geometry::new(count, transform.source(), transform.target())?;
        if pixels.len() != geometry.input_elements {
            return Err(Error::invalid(
                "RGB image batch does not match its dimensions",
            ));
        }
        Ok(Self { pixels, geometry })
    }
}

/// CUDA image processor for its explicitly qualified RGB8 and patch-layout contract.
///
/// A processor is bound to the supplied device stream. Callers must account for input, temporary
/// and output allocations and retain its result until all consuming device work completes.
pub struct Processor {
    horizontal: Arc<Function>,
    vertical: Arc<Function>,
    direct: Arc<Function>,
    stream: usize,
    pixels: UploadPool<u8>,
    coefficients: Arc<UploadPool<i32>>,
    tables: Arc<TableCache>,
    decoder: Arc<LazyDecoder>,
    capability: Arc<dyn ImagePreprocessing>,
}

impl Processor {
    /// Advertise the image transformations supported by this loaded device processor.
    #[must_use]
    pub fn capability(&self) -> Arc<dyn ImagePreprocessing> {
        Arc::clone(&self.capability)
    }

    /// Load the best available implementation selected from the CUDA compute capability.
    /// # Errors
    /// Returns an error when a qualified device cannot load its embedded CUDA kernel.
    pub fn load(device: &CudaDevice) -> Result<Option<Self>> {
        let driver = CudaDevice::driver_version()?;
        let Some(selected) = device.target().image_kernel(driver)? else {
            return Ok(None);
        };
        match (selected, image_preprocess_image()) {
            (ImageKernel::Fatbin, Some(fatbin)) => Self::load_image(device, fatbin).map(Some),
            (ImageKernel::Fatbin | ImageKernel::Portable, _) => {
                Self::load_kernel(device, PORTABLE_PTX).map(Some)
            }
        }
    }

    fn load_image(device: &CudaDevice, image: &[u8]) -> Result<Self> {
        let module = device.tile().load_image(image).map_err(|error| {
            Error::new(
                ErrorCode::Backend,
                format!(
                    "failed to load CUDA image preprocessing fatbin on {:?}: {error}",
                    device.target()
                ),
            )
        })?;
        Self::from_module(device, &module)
    }

    fn load_kernel(device: &CudaDevice, ptx: &str) -> Result<Self> {
        let module = device.tile().load_ptx(ptx).map_err(|error| {
            Error::new(
                ErrorCode::Backend,
                format!(
                    "failed to load CUDA image preprocessing on {:?}: {error}",
                    device.target()
                ),
            )
        })?;
        Self::from_module(device, &module)
    }

    fn from_module(device: &CudaDevice, module: &Module) -> Result<Self> {
        let context = device.runtime();
        let decoder = Arc::new(LazyDecoder::new(context.clone(), device.target()));
        let capability = Arc::new(capability::DeviceCapability::new(Arc::clone(&decoder)));
        Ok(Self {
            horizontal: Arc::new(
                module
                    .function("mm_horizontal_batch")
                    .map_err(device_error)?,
            ),
            vertical: Arc::new(
                module
                    .function("mm_vertical_patch_batch")
                    .map_err(device_error)?,
            ),
            direct: Arc::new(
                module
                    .function("mm_direct_patch_batch")
                    .map_err(device_error)?,
            ),
            stream: device.tile().stream_id(),
            pixels: UploadPool::new(context.clone()),
            coefficients: Arc::new(UploadPool::new(context)),
            tables: Arc::new(TableCache::default()),
            decoder,
            capability,
        })
    }

    /// Produce padded patch vectors on the device from equal-sized RGB8 images.
    ///
    /// Every source, table, intermediate, output and kernel module is retained by the device
    /// operation until its completion fence. The future resolves without a host readback.
    /// The output holds `[count × padded_patches, 1536]` row-major; padded rows are zero.
    /// The input owner is retained through the device fence. The caller must keep the result
    /// alive until all later device consumers finish and invoke this on the device-owner thread.
    /// # Errors
    /// Returns an error for a different stream, allocation failure, or failed CUDA operation.
    pub async fn process(
        &self,
        device: &CudaDevice,
        batch: &ImageBatch,
    ) -> Result<Allocation<f32>> {
        let source = Source::Rgb(self.pixels.stage(&batch.pixels)?);
        self.process_source(device, batch.geometry, source).await
    }

    /// Decode a supported compressed image on the owning device and produce its patch vectors.
    ///
    /// The bytes, decoder state and device buffers remain live until the stream fence completes.
    /// # Errors
    /// Rejects a missing decoder, mismatched metadata, unsupported geometry or CUDA failure.
    pub async fn process_encoded(
        &self,
        device: &CudaDevice,
        image: &EncodedImageInput,
    ) -> Result<Allocation<f32>> {
        let transform = image.transform();
        if !Capability.supports(&transform) {
            return Err(Error::unsupported(
                "CUDA image processor cannot execute this transform",
            ));
        }
        let decoder = self
            .decoder
            .get()?
            .ok_or_else(|| Error::unsupported("nvJPEG hardware decoder is unavailable"))?;
        if self.stream != device.tile().stream_id() {
            return Err(Error::invalid(
                "image processor belongs to a different CUDA stream",
            ));
        }
        let executor = self.decoder.host_executor()?;
        let geometry = Geometry::new(1, transform.source(), transform.target())?;
        let bytes = image.shared_bytes();
        let info = image.info().clone();
        let width = transform.source()[1];
        let runtime = device.runtime();
        let stream = self.stream;
        let direct = Arc::clone(&self.direct);
        let horizontal = Arc::clone(&self.horizontal);
        let vertical = Arc::clone(&self.vertical);
        let coefficients = Arc::clone(&self.coefficients);
        let tables = Arc::clone(&self.tables);
        let submission = worker::submit(executor.as_ref(), move || {
            let lease = decoder.prepare(&bytes, &info)?;
            let source = Source::Jpeg {
                lease,
                bytes,
                width,
            };
            if geometry.is_identity() {
                let direct = Direct {
                    source,
                    geometry,
                    kernel: direct,
                    stream,
                };
                worker::kickoff(runtime.operation(move |operation| direct.enqueue(operation)))
            } else {
                let tables = tables.get(&geometry)?;
                let kernels = Kernels {
                    source,
                    coefficients: coefficients.stage(&tables.values)?,
                    geometry,
                    tables,
                    horizontal,
                    vertical,
                    stream,
                };
                worker::kickoff(runtime.operation(move |operation| kernels.enqueue(operation)))
            }
        })
        .await?;
        Self::finish_output(geometry, submission.finish().await?)
    }

    async fn process_source(
        &self,
        device: &CudaDevice,
        geometry: Geometry,
        source: Source,
    ) -> Result<Allocation<f32>> {
        if self.stream != device.tile().stream_id() {
            return Err(Error::invalid(
                "image processor belongs to a different CUDA stream",
            ));
        }
        let runtime = device.runtime();
        let output = if geometry.is_identity() {
            let direct = Direct {
                source,
                geometry,
                kernel: Arc::clone(&self.direct),
                stream: self.stream,
            };
            runtime
                .operation(move |operation| direct.enqueue(operation))
                .await?
        } else {
            let tables = self.tables.get(&geometry)?;
            let kernels = Kernels {
                source,
                coefficients: self.coefficients.stage(&tables.values)?,
                geometry,
                tables,
                horizontal: Arc::clone(&self.horizontal),
                vertical: Arc::clone(&self.vertical),
                stream: self.stream,
            };
            runtime
                .operation(move |operation| kernels.enqueue(operation))
                .await?
        };
        Self::finish_output(geometry, output)
    }

    /// The output holds `[count × padded_patches, PATCH_WIDTH]` patch rows.
    fn finish_output(geometry: Geometry, output: Allocation<f32>) -> Result<Allocation<f32>> {
        let elements = usize::try_from(geometry.batch)
            .ok()
            .and_then(|count| count.checked_mul(usize::try_from(geometry.padded_patches).ok()?))
            .and_then(|rows| rows.checked_mul(PATCH_WIDTH))
            .ok_or_else(|| Error::invalid("image patch rows overflow"))?;
        if output.len() != elements {
            return Err(Error::invariant("image patch output extent"));
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests;
