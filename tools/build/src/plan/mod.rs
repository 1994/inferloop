//! Shared target, backend, feature, and SDK contract for `build.rs`, `infer-build`, and packaging.

use std::env;
use std::path::{Path, PathBuf};

/// Backend identifier for Linux and Windows CUDA builds.
pub const BACKEND_CUDA: &str = "cuda";
/// Backend identifier for macOS Metal builds.
pub const BACKEND_METAL: &str = "metal";
/// Comma-separated list of supported production Rust target triples.
pub const SUPPORTED_TARGETS_HINT: &str = "x86_64-unknown-linux-gnu, aarch64-unknown-linux-gnu, x86_64-apple-darwin, aarch64-apple-darwin, x86_64-pc-windows-msvc";

const DEFAULT_GLIBC_BASELINE: &str = "2.28";
const CUDA_FEATURES: &[&str] = &[BACKEND_CUDA];
const METAL_FEATURES: &[&str] = &[];

/// Resolved target, ABI, platform, backend, and feature contract for a build.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Plan<'a> {
    /// Rust target triple without glibc suffix.
    pub target: &'a str,
    /// Zig target triple (with `.glibc` suffix on Linux CUDA).
    pub zig_target: String,
    /// Platform alias (`linux-cuda`, `windows-cuda` or `macos-metal`).
    pub platform: &'static str,
    /// Backend identifier (`cuda` or `metal`).
    pub backend: &'static str,
    /// CPU architecture (`x86_64` or `aarch64`).
    pub arch: &'static str,
}

impl<'a> Plan<'a> {
    /// Resolves a target triple (optionally with `.glibc`) and platform selector into a [`Plan`].
    ///
    /// # Errors
    ///
    /// Returns an error when the target is unsupported, the platform selector conflicts with the
    /// target, or an unknown Linux glibc baseline is requested.
    pub fn new(requested: &'a str, platform: &str) -> Result<Self, String> {
        let (target, glibc) = requested
            .split_once('.')
            .map_or((requested, None), |(triple, ver)| (triple, Some(ver)));
        let (selected, backend, arch) = match target {
            "x86_64-unknown-linux-gnu" => ("linux-cuda", BACKEND_CUDA, "x86_64"),
            "aarch64-unknown-linux-gnu" => ("linux-cuda", BACKEND_CUDA, "aarch64"),
            "x86_64-apple-darwin" => ("macos-metal", BACKEND_METAL, "x86_64"),
            "aarch64-apple-darwin" => ("macos-metal", BACKEND_METAL, "aarch64"),
            "x86_64-pc-windows-msvc" => ("windows-cuda", BACKEND_CUDA, "x86_64"),
            _ => {
                return Err(format!(
                    "unsupported production target '{target}' (supported: {SUPPORTED_TARGETS_HINT}). \
                     For host-only checks without packaging, run: \
                     cargo build --locked --release -p infer-cli --no-default-features"
                ));
            }
        };
        if platform != "auto" && platform != selected {
            return Err(format!(
                "{platform} conflicts with {target}; set TARGET explicitly"
            ));
        }
        let has_glibc = target.ends_with("-linux-gnu");
        if let Some(version) = glibc
            && (!has_glibc
                || !matches!(
                    version,
                    "2.17" | "2.28" | "2.31" | "2.34" | "2.35" | "2.36" | "2.39" | "2.41"
                ))
        {
            return Err(format!(
                "unsupported glibc baseline '{version}' for {target}; \
                 use one of 2.17, 2.28, 2.31, 2.34, 2.35, 2.36, 2.39, 2.41"
            ));
        }
        Ok(Self {
            target,
            platform: selected,
            backend,
            arch,
            zig_target: if has_glibc {
                format!("{target}.{}", glibc.unwrap_or(DEFAULT_GLIBC_BASELINE))
            } else {
                target.to_owned()
            },
        })
    }

    /// Whether this plan targets Windows, which builds natively with MSVC and never through Zig.
    #[must_use]
    pub fn is_windows(&self) -> bool {
        self.target.ends_with("-windows-msvc")
    }

    /// Returns the Cargo features required for this plan's backend.
    #[must_use]
    pub const fn features(&self) -> &'static [&'static str] {
        if matches!(self.backend.as_bytes(), b"cuda") {
            CUDA_FEATURES
        } else {
            METAL_FEATURES
        }
    }

    /// Serializes this plan to schema-2 JSON matching `OUT_DIR/infer-build.json`.
    #[must_use]
    pub fn json(&self) -> String {
        let mut features = String::new();
        for (index, feature) in self.features().iter().enumerate() {
            if index > 0 {
                features.push(',');
            }
            features.push('"');
            features.push_str(feature);
            features.push('"');
        }
        format!(
            "{{\"schema\":2,\"target\":\"{}\",\"zig_target\":\"{}\",\"platform\":\"{}\",\"backend\":\"{}\",\"arch\":\"{}\",\"features\":[{features}]}}",
            self.target, self.zig_target, self.platform, self.backend, self.arch
        )
    }

    /// Validates that `sdk` contains `Metal.framework` and `Foundation.framework` using `is_dir`.
    ///
    /// # Errors
    ///
    /// Returns an error if either required framework directory is missing under `sdk`.
    pub fn validate_macos_sdk_with<F>(sdk: &Path, mut is_dir: F) -> Result<(), String>
    where
        F: FnMut(&Path) -> bool,
    {
        let frameworks = sdk.join("System/Library/Frameworks");
        for name in ["Metal.framework", "Foundation.framework"] {
            let framework = frameworks.join(name);
            if !is_dir(&framework) {
                return Err(format!(
                    "SDKROOT has no {name} (checked {})",
                    framework.display()
                ));
            }
        }
        Ok(())
    }

    /// Validates that `sdk` points to a macOS SDK containing `Metal.framework` and
    /// `Foundation.framework`.
    ///
    /// # Errors
    ///
    /// Returns an error if either required framework directory is missing under `sdk`.
    pub fn validate_macos_sdk(sdk: &Path) -> Result<(), String> {
        Self::validate_macos_sdk_with(sdk, Path::is_dir)
    }

    /// Validates target/host SDK prerequisites before invoking Cargo.
    ///
    /// # Errors
    ///
    /// Returns an error when cross-building Metal from a non-macOS host without a valid `SDKROOT`,
    /// or when building for Windows from another system.
    pub fn preflight(&self, host: &str) -> Result<(), String> {
        if self.is_windows() && host != self.target {
            return Err(format!(
                "{} builds need the MSVC linker and run on a {} host only",
                self.target, self.target
            ));
        }
        if self.backend == BACKEND_METAL && !host.ends_with("apple-darwin") {
            let sdk = PathBuf::from(env::var("SDKROOT").map_err(|_| {
                "cross-building Metal requires SDKROOT pointing to a macOS SDK".to_owned()
            })?);
            Self::validate_macos_sdk(&sdk)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
