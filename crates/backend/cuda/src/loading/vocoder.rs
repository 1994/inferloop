//! Loading streaming vocoder weights from standalone or combined safetensors directories.
use crate::device::CudaDevice;
use crate::resident::vocoder::VocoderProgram;
use infer_core::{Error, Result};
use infer_ir::StreamingVocoder;
use infer_models::{QwenOmniProvider, SafetensorsFile};
use std::collections::BTreeMap;
use std::fs::{read, read_dir};
use std::path::Path;

const STAGING_BYTES: u64 = 512 * 1024 * 1024;
const CONFIG_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Loader entry points for standalone streaming vocoder checkpoints.
pub struct LoadedVocoder;

impl LoadedVocoder {
    /// Load a `code2wav` directory (`config.json` + `*.safetensors`) or combined Omni root into
    /// a bound [`VocoderProgram`], measuring default step chunk size on `device`.
    ///
    /// # Errors
    /// Rejects missing configs or safetensors, unsupported tensor dtypes, or failed CUDA binding.
    pub fn open(device: &CudaDevice, root: impl AsRef<Path>) -> Result<VocoderProgram> {
        let root = root.as_ref();
        let config_bytes = read(root.join("config.json"))
            .map_err(|e| Error::invalid(format!("failed to read vocoder config.json: {e}")))?;
        if config_bytes.len() > CONFIG_MAX_BYTES {
            return Err(Error::invalid("vocoder config.json exceeds size bound"));
        }
        let vocoder = QwenOmniProvider.code2wav_vocoder(&config_bytes)?;
        Self::open_with_descriptor(device, root, vocoder)
    }

    /// Bind an explicit [`StreamingVocoder`] against `*.safetensors` shards inside `root`.
    ///
    /// # Errors
    /// Rejects unreadable shards, missing or mismatched tensors, or failed CUDA binding.
    pub fn open_with_descriptor(
        device: &CudaDevice,
        root: impl AsRef<Path>,
        vocoder: StreamingVocoder,
    ) -> Result<VocoderProgram> {
        let mut shards = open_shards(root.as_ref())?;
        VocoderProgram::new(device, vocoder, |slot, shape| {
            read_tensor(&mut shards, slot, shape)
        })
    }

    /// Bind an explicit [`StreamingVocoder`] with a fixed chunk frame size without autotuning.
    ///
    /// # Errors
    /// Rejects unreadable shards, missing or mismatched tensors, or failed CUDA binding.
    pub fn open_with_chunk(
        device: &CudaDevice,
        root: impl AsRef<Path>,
        vocoder: StreamingVocoder,
        chunk_frames: usize,
    ) -> Result<VocoderProgram> {
        let mut shards = open_shards(root.as_ref())?;
        VocoderProgram::new_with_chunk(
            device,
            vocoder,
            |slot, shape| read_tensor(&mut shards, slot, shape),
            chunk_frames,
        )
    }
}

struct OpenedShards {
    files: Vec<SafetensorsFile>,
    by_tensor: BTreeMap<String, usize>,
}

fn open_shards(root: &Path) -> Result<OpenedShards> {
    let entries = read_dir(root).map_err(|e| {
        Error::invalid(format!(
            "failed to read vocoder dir {}: {e}",
            root.display()
        ))
    })?;
    let mut paths = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| Error::invalid(e.to_string()))?;
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        return Err(Error::invalid(format!(
            "no safetensors files found in {}",
            root.display()
        )));
    }
    let mut files = Vec::with_capacity(paths.len());
    let mut by_tensor = BTreeMap::new();
    for (shard_idx, path) in paths.into_iter().enumerate() {
        let file = SafetensorsFile::open(path)?;
        for name in file.tensors.keys() {
            if by_tensor.insert(name.clone(), shard_idx).is_some() {
                return Err(Error::invalid(format!("duplicate vocoder tensor {name}")));
            }
        }
        files.push(file);
    }
    Ok(OpenedShards { files, by_tensor })
}

fn read_tensor(
    shards: &mut OpenedShards,
    slot: &str,
    expected_shape: &[usize],
) -> Result<Vec<f32>> {
    let &shard_idx = shards
        .by_tensor
        .get(slot)
        .ok_or_else(|| Error::invalid(format!("missing vocoder tensor {slot}")))?;
    let host = shards.files[shard_idx].read_f32(slot, STAGING_BYTES)?;
    if host.shape != expected_shape {
        return Err(Error::invalid(format!(
            "vocoder tensor {slot} shape {:?} != expected {expected_shape:?}",
            host.shape
        )));
    }
    Ok(host.data)
}
