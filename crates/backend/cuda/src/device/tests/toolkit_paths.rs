use super::super::toolkit_paths::{
    LibraryProbeStatus, VERSIONED_DIR_PREFIX, open_toolkit_library, open_toolkit_library_in_dirs,
    versioned_cuda_roots,
};
use std::collections::BTreeSet;
use std::env::temp_dir;
use std::fs::{create_dir_all, remove_dir_all, write};
use std::path::PathBuf;
use std::process::id as process_id;
use std::slice::from_ref;
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let path = temp_dir().join(format!(
            "infer_toolkit_test_{prefix}_{}_{nanos}",
            process_id()
        ));
        let _ = create_dir_all(&path);
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = remove_dir_all(&self.0);
    }
}

#[test]
fn versioned_cuda_roots_sort_descending_by_numeric_version() {
    let tmp = TempDir::new("versions");
    for version in ["12.4", "12.10", "13.0"] {
        let _ = create_dir_all(tmp.0.join(format!("{VERSIONED_DIR_PREFIX}{version}")));
    }
    let _ = create_dir_all(tmp.0.join("other-dir"));

    let ordered: Vec<String> = versioned_cuda_roots(&tmp.0)
        .into_iter()
        .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    let expected = ["13.0", "12.10", "12.4"].map(|v| format!("{VERSIONED_DIR_PREFIX}{v}"));
    assert_eq!(ordered, expected);
}

#[test]
fn bare_soname_takes_precedence_over_discovered_paths() {
    let mut attempts = Vec::new();
    let (lib, probe): (Option<String>, LibraryProbeStatus) = open_toolkit_library(
        "cublasLt",
        &["libcublasLt.so.13", "libcublasLt.so.12"],
        |candidate| {
            let text = candidate.to_string_lossy().into_owned();
            attempts.push(text.clone());
            if text == "libcublasLt.so.12" {
                Ok(text)
            } else {
                Err("not in ld cache")
            }
        },
    );
    assert_eq!(lib.as_deref(), Some("libcublasLt.so.12"));
    assert!(probe.available);
    assert_eq!(probe.resolved_path.as_deref(), Some("libcublasLt.so.12"));
    assert!(probe.error.is_none());
    assert_eq!(
        attempts,
        vec![
            "libcublasLt.so.13".to_owned(),
            "libcublasLt.so.12".to_owned()
        ]
    );
}

#[test]
fn failure_records_searched_dirs_and_error_detail() {
    let mut seen = BTreeSet::new();
    let (lib, probe): (Option<()>, LibraryProbeStatus) = open_toolkit_library(
        "cublasLt",
        &["libcublasLt.so.missing_unit_test"],
        |candidate| {
            seen.insert(candidate.to_string_lossy().into_owned());
            Err("cannot open shared object file: No such file or directory")
        },
    );
    assert!(lib.is_none());
    assert!(!probe.available);
    assert!(probe.resolved_path.is_none());
    let err = probe.error.as_deref().unwrap_or("");
    assert!(err.contains("libcublasLt.so.missing_unit_test"));
    assert!(err.contains("No such file or directory"));
    assert!(seen.contains("libcublasLt.so.missing_unit_test"));
}

#[test]
fn fallback_to_discovered_directory_when_bare_soname_fails() {
    let tmp = TempDir::new("dir_fallback");
    let lib_dir = tmp.0.join("lib");
    let _ = create_dir_all(&lib_dir);
    let lib_file = lib_dir.join("libcublas.so.13");
    let _ = write(&lib_file, b"fake");

    let (lib, probe): (Option<String>, LibraryProbeStatus) = open_toolkit_library_in_dirs(
        "cublas",
        &["libcublas.so.13"],
        from_ref(&lib_dir),
        |candidate| {
            let text = candidate.to_string_lossy().into_owned();
            if text == "libcublas.so.13" {
                Err("bare soname missing")
            } else {
                Ok(text)
            }
        },
    );
    assert!(probe.available);
    assert_eq!(lib, Some(lib_file.display().to_string()));
    assert_eq!(probe.resolved_path, Some(lib_file.display().to_string()));
    assert_eq!(probe.searched_dirs, vec![lib_dir.display().to_string()]);
    assert!(probe.error.is_none());
}

#[test]
fn existing_file_on_disk_reports_real_open_failure() {
    let tmp = TempDir::new("disk_open");
    let lib_dir = tmp.0.join("lib");
    let _ = create_dir_all(&lib_dir);
    let dummy_so = lib_dir.join("libdummy.so.13");
    let _ = write(&dummy_so, b"not an elf");
    assert!(dummy_so.exists());

    let (_lib, probe): (Option<()>, LibraryProbeStatus) = open_toolkit_library_in_dirs(
        "dummy",
        &["libdummy.so.13"],
        from_ref(&lib_dir),
        |candidate| {
            Err(format!(
                "invalid ELF header in {}",
                candidate.to_string_lossy()
            ))
        },
    );
    assert!(!probe.available);
    assert!(
        probe
            .error
            .as_deref()
            .is_some_and(|e| e.contains("invalid ELF header") && e.contains("libdummy.so.13"))
    );
}
