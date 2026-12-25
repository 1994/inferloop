//! Reusable media source and codec input operations.
mod audio;
mod data;
mod image;
mod source;
mod video;

pub use audio::{DecodedAudio, decode_wav, resample_mono};
pub use data::{data_uri_reader, decode_data_uri};
pub use image::{DecodedImage, decode_rgb8};
pub use source::{HttpDownload, HttpSource};
pub use video::{SampledVideo, VideoMetadata, probe_video};

#[cfg(test)]
mod tests;
