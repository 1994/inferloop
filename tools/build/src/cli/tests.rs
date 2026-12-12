use super::*;

#[test]
fn parses_local_build_with_profile_jobs_dry_run_and_passthrough() {
    let cmd = parse([
        "local-build",
        "--profile",
        "hosted-test",
        "-j",
        "4",
        "--dry-run",
        "--",
        "--offline",
        "-v",
    ])
    .expect("parse local-build");
    assert_eq!(
        cmd,
        Command::LocalBuild {
            profile: BuildProfile::Custom("hosted-test".to_owned()),
            jobs: Some(4),
            dry_run: true,
            extra_args: vec!["--offline".to_owned(), "-v".to_owned()],
        }
    );
}

#[test]
fn parses_build_check_env_and_plan() {
    let build = parse([
        "build",
        "--platform",
        "linux-cuda",
        "--target",
        "aarch64-unknown-linux-gnu.2.28",
    ])
    .expect("parse build");
    assert_eq!(
        build,
        Command::Build {
            platform: "linux-cuda".to_owned(),
            target: "aarch64-unknown-linux-gnu.2.28".to_owned(),
            profile: BuildProfile::Release,
            jobs: None,
            dry_run: false,
            extra_args: Vec::new(),
        }
    );

    assert_eq!(
        parse(["check-env", "--target", "x86_64-apple-darwin"]).expect("parse check-env"),
        Command::CheckEnv {
            platform: "auto".to_owned(),
            target: "x86_64-apple-darwin".to_owned(),
        }
    );
    assert_eq!(
        parse(["plan"]).expect("parse plan"),
        Command::Plan {
            platform: "auto".to_owned(),
            target: String::new(),
        }
    );
}

#[test]
fn rejects_unknown_flags_and_zero_jobs() {
    assert!(parse(["unknown"]).is_err());
    assert!(parse(["local-build", "--bogus"]).is_err());
    assert!(parse(["local-build", "--jobs", "0"]).is_err());
    assert!(parse(["build", "--target"]).is_err());
}
