//! Entry point for the `infer-build` workspace build driver binary.

use infer_build::cli;
use std::env;
use std::process::ExitCode;

fn main() -> ExitCode {
    match cli::run(env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
