//! loom-core: the module contract of the 3DGS pipeline repo (docs/MODULES.md) in Rust.
//!
//! Reads `module.toml` manifests, pipelines and presets, resolves the selected platform and
//! profile, merges params, plans a pipeline run, runs entries in their own process groups and
//! writes the `status.json` / `run.json` files (docs/MODULES.md).
//! Nothing here depends on a GUI; `loom-cli` and `loom-studio` are thin layers on top.

pub mod context;
pub mod control;
pub mod doctor;
pub mod exec;
pub mod forecast;
pub mod kinds;
pub mod machine;
pub mod manifest;
pub mod params;
pub mod plan;
pub mod problem;
pub mod runs;
pub mod sensors;
pub mod share;
pub mod sys;
pub mod util;

pub use context::Context;
pub use manifest::{Module, Modules, Pipeline};
pub use params::PVal;

/// A configuration problem: nothing was started (exit code 2 in the CLI).
#[derive(Debug)]
pub struct ConfigError(pub String);

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ConfigError {}

/// Return early with a [`ConfigError`].
#[macro_export]
macro_rules! bail_cfg {
    ($($t:tt)*) => { return Err($crate::ConfigError(format!($($t)*)).into()) };
}

pub type Result<T> = std::result::Result<T, ConfigError>;
