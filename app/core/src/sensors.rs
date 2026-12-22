//! Sensor models: what is the same for every unit of a sensor (a LiDAR's useful range, an IMU's
//! unit, a camera's lens type and axes). One small file each, `rigs/sensors/*.toml` (shipped) and
//! `local/sensors/*.toml` (yours). The Rigs wizard copies the values into the rig file, so a rig
//! file never depends on them. Format: docs/RIGS.md, "Sensor models".
use crate::manifest::load_toml;
use crate::{bail_cfg, ConfigError, Result};
use std::path::{Path, PathBuf};
use toml::{Table, Value};

pub const OWN_DIR: &str = "local/sensors";
pub const SHIPPED_DIR: &str = "rigs/sensors";
pub const LENSES: [&str; 3] = ["pinhole", "fisheye", "equirect"];
pub const AXES: [&str; 2] = ["optical", "ros"];

#[derive(Debug, Clone, PartialEq)]
pub enum Spec {
    /// useful range in metres
    Lidar { min_range: f64, max_range: f64 },
    /// factor to m/s² (1 = already m/s², about 9.81 = reports g)
    Imu { accel_scale: f64 },
    /// lens: pinhole | fisheye | equirect; axes: optical | ros
    Camera { lens: String, axes: String },
}

impl Spec {
    pub fn kind(&self) -> &'static str {
        match self {
            Spec::Lidar { .. } => "lidar",
            Spec::Imu { .. } => "imu",
            Spec::Camera { .. } => "camera",
        }
    }

    /// The values in a few words.
    pub fn text(&self) -> String {
        match self {
            Spec::Lidar { min_range, max_range } => format!("{min_range} to {max_range} m"),
            Spec::Imu { accel_scale } if (accel_scale - 1.0).abs() < 1e-9 => "reports m/s²".into(),
            Spec::Imu { accel_scale } => format!("reports g (x {accel_scale})"),
            Spec::Camera { lens, axes } => {
                format!("{}, {}", if lens == "equirect" { "360" } else { lens }, if axes == "ros" { "x forward, z up" } else { "z forward, y down" })
            }
        }
    }

    fn check(&self) -> Result<()> {
        match self {
            Spec::Lidar { min_range, max_range } => {
                if !(min_range.is_finite() && max_range.is_finite() && *min_range >= 0.0 && max_range > min_range) {
                    bail_cfg!("the range needs two distances in metres, the second larger");
                }
            }
            Spec::Imu { accel_scale } => {
                if !(accel_scale.is_finite() && *accel_scale > 0.0) {
                    bail_cfg!("accel_scale must be a positive number");
                }
            }
            Spec::Camera { lens, axes } => {
                if !LENSES.contains(&lens.as_str()) {
                    bail_cfg!("model must be one of {}", LENSES.join(", "));
                }
                if !AXES.contains(&axes.as_str()) {
                    bail_cfg!("axes must be one of {}", AXES.join(", "));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct SensorModel {
    pub name: String,
    pub spec: Spec,
    /// where the values come from
    pub source: String,
    pub path: PathBuf,
    /// from local/sensors
    pub own: bool,
}

/// File name for a rig or sensor name: lower case, digits and single dashes.
pub fn slug(x: &str) -> String {
    let t: String = x.trim().to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    t.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-")
}

fn parse(t: &Table) -> Result<(String, Spec, String)> {
    let Some(m) = t.get("sensor_model").and_then(Value::as_table) else { bail_cfg!("no [sensor_model] table") };
    let text = |k: &str| m.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let num = |k: &str| m.get(k).and_then(|v| v.as_float().or(v.as_integer().map(|i| i as f64))).ok_or_else(|| ConfigError(format!("{k} must be a number")));
    let name = text("name");
    if name.trim().is_empty() {
        bail_cfg!("missing name");
    }
    let or = |v: String, d: &str| if v.is_empty() { d.to_string() } else { v };
    let spec = match text("type").as_str() {
        "lidar" => Spec::Lidar { min_range: num("min_range")?, max_range: num("max_range")? },
        "imu" => Spec::Imu { accel_scale: num("accel_scale")? },
        "camera" => Spec::Camera { lens: or(text("model"), "pinhole"), axes: or(text("axes"), "optical") },
        x => bail_cfg!("type must be lidar, imu or camera (got '{x}')"),
    };
    spec.check()?;
    Ok((name, spec, text("source")))
}

/// Every sensor model, yours first, and the files that could not be read.
pub fn load(root: &Path) -> (Vec<SensorModel>, Vec<String>) {
    let (mut out, mut errors) = (Vec::new(), Vec::new());
    for (dir, own) in [(OWN_DIR, true), (SHIPPED_DIR, false)] {
        let mut files: Vec<PathBuf> = std::fs::read_dir(root.join(dir))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "toml"))
            .collect();
        files.sort();
        for path in files {
            match load_toml(&path).and_then(|t| parse(&t).map_err(|e| ConfigError(format!("{}: {}", path.display(), e.0)))) {
                Ok((name, spec, source)) => out.push(SensorModel { name, spec, source, path, own }),
                Err(e) => errors.push(e.0),
            }
        }
    }
    (out, errors)
}

/// Write a new model to local/sensors. An existing file is never replaced.
pub fn save(root: &Path, name: &str, spec: &Spec, source: &str) -> Result<PathBuf> {
    let file = slug(name);
    if file.is_empty() {
        bail_cfg!("give the sensor a name");
    }
    spec.check()?;
    if load(root).0.iter().any(|m| m.name.eq_ignore_ascii_case(name.trim())) {
        bail_cfg!("there is already a sensor called {}", name.trim());
    }
    let q = |x: &str| Value::String(x.trim().to_string()).to_string();
    let mut t = format!("# Your sensor model (docs/RIGS.md, \"Sensor models\").\n[sensor_model]\nname = {}\ntype = {}\n", q(name), q(spec.kind()));
    t += &match spec {
        Spec::Lidar { min_range, max_range } => format!("min_range = {min_range:?}\nmax_range = {max_range:?}\n"),
        Spec::Imu { accel_scale } => format!("accel_scale = {accel_scale:?}\n"),
        Spec::Camera { lens, axes } => format!("model = {}\naxes = {}\n", q(lens), q(axes)),
    };
    if !source.trim().is_empty() {
        t += &format!("source = {}\n", q(source));
    }
    let dir = root.join(OWN_DIR);
    std::fs::create_dir_all(&dir).map_err(|e| ConfigError(format!("{}: {e}", dir.display())))?;
    let path = dir.join(format!("{file}.toml"));
    let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).map_err(|e| ConfigError(format!("{}: {e}", path.display())))?;
    std::io::Write::write_all(&mut f, t.as_bytes()).map_err(|e| ConfigError(format!("{}: {e}", path.display())))?;
    Ok(path)
}
