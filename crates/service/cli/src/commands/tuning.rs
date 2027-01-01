//! Inspect hardware kernel-tier readiness and persisted tuning tables.
use crate::{backend, commands::TuningOptions, support::print};
#[cfg(cuda_backend)]
use infer_backend_cuda::tuning::TilingTable;
use infer_core::Result;
use infer_ir::HardwareKernelMatrix;
use serde::Serialize;
use std::collections::BTreeMap;

#[derive(Serialize)]
struct DeviceSummary {
    ordinal: usize,
    name: String,
    architecture: String,
    multiprocessors: u32,
    total_memory_bytes: u64,
}

#[derive(Serialize)]
struct TuningTableSummary {
    source: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    path: Option<String>,
    exists: bool,
    legacy_device_entries: usize,
    families: BTreeMap<String, usize>,
    total_records: usize,
    report_lines: Vec<String>,
}

#[derive(Serialize)]
struct TuningInspection {
    backend: &'static str,
    device: Option<DeviceSummary>,
    kernel_matrix: Option<HardwareKernelMatrix>,
    table: Option<TuningTableSummary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    note: Option<String>,
}

/// Inspect active GPU capabilities and measured tuning records.
/// # Errors
/// Rejects unreadable or malformed tuning table files.
pub fn tuning(options: &TuningOptions, selection: &backend::Selection) -> Result<()> {
    let report = inspect(options, selection)?;
    print(&report)
}

#[cfg(cuda_backend)]
fn inspect(options: &TuningOptions, selection: &backend::Selection) -> Result<TuningInspection> {
    use infer_backend_cuda::device::CudaDevice;
    use infer_backend_cuda::tuning::{TilingTable, search, shipped_table, table_path_from};
    use std::env::var_os;

    let (device, kernel_matrix, device_note) = match CudaDevice::new(selection.device) {
        Ok(cuda) => {
            let profile = cuda.profile()?;
            (
                Some(DeviceSummary {
                    ordinal: selection.device,
                    name: profile.name.clone(),
                    architecture: profile.architecture.clone(),
                    multiprocessors: profile.multiprocessors,
                    total_memory_bytes: profile.total_memory_bytes,
                }),
                Some(cuda.kernel_matrix()),
                None,
            )
        }
        Err(error) => (
            None,
            None,
            Some(format!(
                "CUDA device {} unavailable: {error}",
                selection.device
            )),
        ),
    };

    let table = if options.shipped {
        summarize_table("shipped", None, true, shipped_table()?, search::report)
    } else {
        let path = options.table.clone().or_else(|| table_path_from(var_os));
        match path {
            Some(path) if path.exists() => {
                let loaded = TilingTable::load(&path)?;
                summarize_table(
                    "local",
                    Some(path.display().to_string()),
                    true,
                    &loaded,
                    search::report,
                )
            }
            Some(path) => TuningTableSummary {
                source: "local",
                path: Some(path.display().to_string()),
                exists: false,
                legacy_device_entries: 0,
                families: BTreeMap::new(),
                total_records: 0,
                report_lines: Vec::new(),
            },
            None => TuningTableSummary {
                source: "local",
                path: None,
                exists: false,
                legacy_device_entries: 0,
                families: BTreeMap::new(),
                total_records: 0,
                report_lines: Vec::new(),
            },
        }
    };

    Ok(TuningInspection {
        backend: "cuda",
        device,
        kernel_matrix,
        table: Some(table),
        note: device_note,
    })
}

#[cfg(cuda_backend)]
fn summarize_table(
    source: &'static str,
    path: Option<String>,
    exists: bool,
    table: &TilingTable,
    render: fn(&TilingTable) -> String,
) -> TuningTableSummary {
    let legacy_device_entries = table.devices.values().map(Vec::len).sum();
    let families: BTreeMap<String, usize> = table
        .records
        .iter()
        .map(|(family, records)| (family.clone(), records.len()))
        .collect();
    let total_records = families.values().sum();
    let report_lines = if total_records > 0 {
        render(table).lines().map(str::to_owned).collect()
    } else {
        Vec::new()
    };
    TuningTableSummary {
        source,
        path,
        exists,
        legacy_device_entries,
        families,
        total_records,
        report_lines,
    }
}

#[cfg(all(metal_backend, not(cuda_backend)))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible signature shared with CUDA tuning table loading"
)]
fn inspect(_options: &TuningOptions, _selection: &backend::Selection) -> Result<TuningInspection> {
    use infer_ir::{KernelTierCapability, KernelTierStatus};

    let tier = |name: &str, status: KernelTierStatus| KernelTierCapability {
        tier: name.to_owned(),
        status,
    };
    let kernel_matrix = HardwareKernelMatrix {
        architecture: "metal".into(),
        tiers: vec![
            tier("metal_shaders", KernelTierStatus::Active),
            tier("simdgroup_matrix", KernelTierStatus::Active),
            tier("unified_memory_kv", KernelTierStatus::Active),
            tier("speculation", KernelTierStatus::Unsupported),
            tier("multimodal", KernelTierStatus::Unsupported),
        ],
    };
    Ok(TuningInspection {
        backend: "metal",
        device: None,
        kernel_matrix: Some(kernel_matrix),
        table: None,
        note: Some(
            "Metal compiles shaders on demand for the active Apple GPU without a separate tuning table."
                .into(),
        ),
    })
}

#[cfg(not(native_backend))]
#[expect(
    clippy::unnecessary_wraps,
    reason = "matches the fallible signature shared with CUDA tuning table loading"
)]
fn inspect(_options: &TuningOptions, _selection: &backend::Selection) -> Result<TuningInspection> {
    Ok(TuningInspection {
        backend: "none",
        device: None,
        kernel_matrix: None,
        table: None,
        note: Some(
            "No native GPU backend enabled in this build (build with --features cuda on Linux or Windows, or metal on macOS)."
                .into(),
        ),
    })
}
