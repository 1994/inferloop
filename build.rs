//! Shared build contract: Cargo build script and standalone packaging planner.
//! Never recursively invokes Cargo: archive assembly runs after compilation.
#[path = "tools/build/backend_cfg.rs"]
mod backend_cfg;
#[path = "tools/build/src/plan/mod.rs"]
mod plan;

use plan::{BACKEND_CUDA, Plan};
use std::result::Result as StdResult;
use std::{env, error::Error, fs, path::PathBuf};

type Result<T> = StdResult<T, Box<dyn Error>>;

fn cargo_build() -> Result<()> {
    println!("cargo:rerun-if-changed=../../../build.rs");
    println!("cargo:rerun-if-changed=../../../tools/build/backend_cfg.rs");
    println!("cargo:rerun-if-changed=../../../tools/build/src/plan/mod.rs");
    for name in [
        "INFER_PACKAGE_TARGET",
        "INFER_PACKAGE_BUILD",
        "SDKROOT",
        "CARGO_FEATURE_CUDA",
        "CARGO_FEATURE_TEST_BACKENDS",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let target = env::var("TARGET")?;
    let requested = env::var("INFER_PACKAGE_TARGET").unwrap_or_else(|_| target.clone());
    let plan = Plan::new(&requested, "auto")?;
    if plan.target != target {
        return Err("packaging target differs from Cargo TARGET".into());
    }
    if env::var_os("INFER_PACKAGE_BUILD").is_some() {
        if env::var_os("CARGO_FEATURE_TEST_BACKENDS").is_some()
            || (env::var_os("CARGO_FEATURE_CUDA").is_some() != (plan.backend == BACKEND_CUDA))
        {
            return Err("production package backend/features mismatch".into());
        }
        plan.preflight(&env::var("HOST")?)?;
    }
    backend_cfg::emit(
        &env::var("CARGO_CFG_TARGET_OS")?,
        env::var_os("CARGO_FEATURE_CUDA").is_some(),
    );
    let output = PathBuf::from(env::var("OUT_DIR")?).join("infer-build.json");
    fs::write(output, plan.json())?;
    println!("cargo:rustc-env=INFER_BUILD_TARGET={target}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [] => cargo_build(),
        [mode, target, platform] if mode == "--plan" => {
            println!("{}", Plan::new(target, platform)?.json());
            Ok(())
        }
        [mode, target, host] if mode == "--preflight" => Plan::new(target, "auto")?
            .preflight(host)
            .map_err(Into::into),
        _ => Err("usage: build-contract --plan TARGET PLATFORM | --preflight TARGET HOST".into()),
    }
}
