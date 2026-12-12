use super::super::toolchain::{
    TILEIRAS_BIN, check_tileiras, check_tileiras_in, parse_cuda_dir_version,
};
use infer_core::{ErrorCode, Fault};
use std::env::{join_paths, temp_dir};
use std::fs::{File, create_dir_all, metadata, remove_dir_all, set_permissions};
#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::process::id;
use std::slice;

fn make_executable_file(path: &Path) {
    File::create(path).unwrap();
    #[cfg(unix)]
    {
        let mut perms = metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        set_permissions(path, perms).unwrap();
    }
}

#[test]
fn finds_executable_tileiras_in_path() {
    let root = temp_dir().join(format!("infer-tileiras-path-{}", id()));
    let bin = root.join("bin");
    create_dir_all(&bin).unwrap();
    make_executable_file(&bin.join(TILEIRAS_BIN));

    let path_env = join_paths([&bin]).unwrap();
    assert!(check_tileiras_in(Some(&path_env), &[]).is_ok());

    remove_dir_all(root).unwrap();
}

#[test]
fn reports_discovered_candidate_when_missing_from_path() {
    let root = temp_dir().join(format!("infer-tileiras-cand-{}", id()));
    let empty_dir = root.join("empty");
    let cuda_bin = root.join("cuda-13.4/bin");
    create_dir_all(&empty_dir).unwrap();
    create_dir_all(&cuda_bin).unwrap();
    let candidate = cuda_bin.join(TILEIRAS_BIN);
    make_executable_file(&candidate);

    let path_env = join_paths([&empty_dir]).unwrap();
    let err = check_tileiras_in(Some(&path_env), slice::from_ref(&candidate)).unwrap_err();
    assert_eq!(err.code, ErrorCode::Backend);
    assert_eq!(
        err.fault(),
        Some(&Fault::ToolMissing {
            tool: TILEIRAS_BIN.to_owned(),
            found_at: Some(candidate.display().to_string()),
        })
    );

    remove_dir_all(root).unwrap();
}

#[test]
fn reports_install_instructions_when_missing_everywhere() {
    let err = check_tileiras_in(None, &[]).unwrap_err();
    assert_eq!(err.code, ErrorCode::Backend);
    assert_eq!(
        err.fault(),
        Some(&Fault::ToolMissing {
            tool: TILEIRAS_BIN.to_owned(),
            found_at: None,
        })
    );

    if let Err(err) = check_tileiras() {
        assert_eq!(err.code, ErrorCode::Backend);
    }
}

#[test]
fn parses_versioned_cuda_directory_names_for_discovery() {
    assert_eq!(parse_cuda_dir_version("cuda-13.2"), Some((13, 2)));
    assert_eq!(parse_cuda_dir_version("cuda-14.0"), Some((14, 0)));
    assert!(parse_cuda_dir_version("cuda-14.0") > parse_cuda_dir_version("cuda-13.5"));
    assert_eq!(parse_cuda_dir_version("cuda"), None);
    assert_eq!(parse_cuda_dir_version("cuda-latest"), None);
}
