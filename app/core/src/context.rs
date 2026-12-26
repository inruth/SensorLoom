//! The selected platform + profile: merged environment and Python runtimes.
use crate::manifest::{load_toml, value_str, Module, Modules};
use crate::util::{expand, gpu_query, shlex_quote, GpuInfo};
use crate::{bail_cfg, Result};
use indexmap::IndexMap;
use std::path::Path;
use toml::{Table, Value};

#[derive(Debug, Clone, Default)]
pub struct Runtime {
    pub python: String,
    pub activate: Option<String>,
    pub source: Vec<String>,
}

impl Runtime {
    /// Files the shell sources before a program of this runtime (a ROS install, a venv's activate).
    fn sourced(&self) -> impl Iterator<Item = &String> {
        self.source.iter().chain(&self.activate)
    }

    /// Puts the programs installed next to this runtime's Python on PATH (ninja, which gsplat compiles
    /// its CUDA code with), after everything already there.
    pub fn add_tools(&self, env: &mut IndexMap<String, String>) {
        let Some(bin) = std::path::Path::new(&self.python).parent().filter(|d| d.is_absolute()) else { return };
        let path = env.get("PATH").cloned().unwrap_or_default();
        let mut dirs: Vec<_> = std::env::split_paths(&path).filter(|d| !d.as_os_str().is_empty()).collect();
        if dirs.iter().any(|d| d == bin) {
            return;
        }
        dirs.push(bin.to_path_buf());
        if let Ok(p) = std::env::join_paths(dirs) {
            env.insert("PATH".into(), p.to_string_lossy().into_owned());
        }
    }

    /// The shell command line that runs `program args`; also what a plan shows.
    pub fn shell_line(&self, program: &str, args: &[String]) -> String {
        let mut line: String = self.sourced().map(|x| format!("source {}; ", shlex_quote(x))).collect();
        line += "exec";
        for a in std::iter::once(program).chain(args.iter().map(String::as_str)) {
            line += " ";
            line += &shlex_quote(a);
        }
        line
    }

    /// `program args` in this runtime: through bash where files are sourced first, else directly.
    pub fn command(&self, program: &str, args: &[String]) -> std::process::Command {
        if self.sourced().next().is_some() {
            let mut c = crate::sys::quiet("bash");
            c.arg("-c").arg(self.shell_line(program, args));
            return c;
        }
        let mut c = crate::sys::quiet(program);
        c.args(args);
        c
    }
}

#[derive(Debug, Clone)]
pub struct Context {
    pub platform: Module,
    pub profile: Module,
    /// process env + [env] of platform, profile, config/local.toml (each value expanded in turn)
    pub env: IndexMap<String, String>,
    pub runtimes: IndexMap<String, Runtime>,
    pub preset: Option<Table>,
    /// set when the profile was picked by `auto`: `GPU "<name>" (<MiB>) -> <profile> (<how>)`
    pub auto_note: Option<String>,
}

/// Pick the profile: by name, or `auto` = a profile whose `[gpu].match` is in the GPU name (and
/// whose `vram_mib` is within 15 % of the GPU's); else the largest `[gpu].vram_mib` that fits the
/// GPU (2 % slack); a GPU smaller than every profile gets the smallest one (fit scripts then lower
/// settings to its memory). Returns how it was chosen ("chosen", "by name", "by VRAM",
/// "smallest profile"). `gpu` (a `util::gpu_query` line) is only called for `auto`.
pub fn pick_profile<'a>(mods: &'a Modules, want: &str, gpu: &dyn Fn() -> String) -> Result<(&'a Module, &'static str)> {
    if want != "auto" {
        return Ok((mods.get(want, Some("profiles"))?, "chosen"));
    }
    let g = GpuInfo::parse(&gpu());
    let profs: Vec<(&String, &Module)> = mods.map.iter().filter(|(id, _)| id.starts_with("profiles.")).collect();
    for (_, m) in &profs {
        if let Some(mt) = m.gpu_match.as_deref().filter(|mt| !mt.is_empty()) {
            let size_ok = match (g.vram_mib, m.gpu_vram) {
                (Some(v), Some(pv)) => (v as f64 - pv as f64).abs() <= 0.15 * pv as f64,
                _ => true,
            };
            if g.name.contains(mt) && size_ok {
                return Ok((m, "by name"));
            }
        }
    }
    let mut sized: Vec<(u64, &Module)> = profs.iter().filter_map(|(_, m)| m.gpu_vram.map(|v| (v, *m))).collect();
    sized.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
    if g.name.is_empty() {
        bail_cfg!("no NVIDIA GPU found (nvidia-smi); pass --profile")
    }
    let (Some(v), false) = (g.vram_mib, sized.is_empty()) else { bail_cfg!("no GPU profile matches \"{}\"; pass --profile", g.name) };
    match sized.iter().rev().find(|(pv, _)| *pv as f64 <= v as f64 * 1.02) {
        Some((_, m)) => Ok((m, "by VRAM")),
        None => Ok((sized[0].1, "smallest profile")),
    }
}

/// Pick the platform: by name, or `auto` = the GPU's if nvidia-smi finds one that CUDA 13 supports, else the CPU's.
pub fn pick_platform<'a>(mods: &'a Modules, want: &str, gpu: &dyn Fn() -> String) -> Result<&'a Module> {
    if want != "auto" {
        return mods.get(want, Some("platform"));
    }
    // [defaults] platform in config/local.toml: this machine's choice, e.g. the CPU although it has a GPU
    let local = std::fs::read_to_string(mods.root.join("config/local.toml")).ok().and_then(|t| t.parse::<toml::Table>().ok());
    if let Some(p) = local.as_ref().and_then(|t| t.get("defaults")?.get("platform")?.as_str()) {
        if p != "auto" {
            return mods.get(p, Some("platform"));
        }
    }
    let line = gpu();
    let device = if line.trim().is_empty() || GpuInfo::parse(&line).too_old() { "cpu" } else { "cuda" };
    match mods.in_category("platform").find(|m| m.device.as_deref() == Some(device)) {
        Some(m) => Ok(m),
        None => bail_cfg!("no platform module for device {device}"),
    }
}

/// `pick_profile` on a platform: on the CPU `auto` is the profile made for it.
pub fn pick_profile_on<'a>(mods: &'a Modules, device: &str, want: &str, gpu: &dyn Fn() -> String) -> Result<(&'a Module, &'static str)> {
    if want == "auto" && device == "cpu" {
        return match mods.in_category("profiles").find(|m| m.device.as_deref() == Some("cpu")) {
            Some(m) => Ok((m, "no GPU used")),
            None => bail_cfg!("no profile for the CPU; pass --profile"),
        };
    }
    let (m, how) = pick_profile(mods, want, gpu)?;
    if (device == "cpu") != (m.device.as_deref() == Some("cpu")) {
        bail_cfg!("profile {} does not fit the {device} platform; use --profile auto", m.id);
    }
    Ok((m, how))
}

impl Context {
    /// "cuda" or "cpu"
    pub fn device(&self) -> &str {
        self.platform.device.as_deref().unwrap_or("cuda")
    }

    pub fn new(mods: &Modules, platform: &str, profile: &str) -> Result<Context> {
        Self::with_gpu(mods, platform, profile, &gpu_query)
    }

    pub fn with_gpu(mods: &Modules, platform: &str, profile: &str, gpu: &dyn Fn() -> String) -> Result<Context> {
        let root = &mods.root;
        // the GPU is asked once, and only if needed: for `auto`, or for TORCH_CUDA_ARCH_LIST below
        let cache: std::cell::OnceCell<String> = std::cell::OnceCell::new();
        let line = || cache.get_or_init(gpu).clone();
        let platform = pick_platform(mods, platform, &line)?.clone();
        if let Some(why) = platform.os.as_ref().and_then(|_| platform.unusable(platform.device.as_deref().unwrap_or("cuda"))) {
            bail_cfg!("{why}");
        }
        let device = platform.device.clone().unwrap_or_else(|| "cuda".into());
        let auto = profile == "auto";
        let (profile, how) = pick_profile_on(mods, &device, profile, &line)?;
        let profile = profile.clone();
        let auto_note = auto.then(|| {
            if device == "cpu" {
                let g = GpuInfo::parse(&line());
                if g.too_old() {
                    return format!("GPU \"{}\" is too old for CUDA 13 -> {}, {}", g.name, platform.id, profile.id);
                }
                return format!("no GPU -> {}, {}", platform.id, profile.id);
            }
            let g = GpuInfo::parse(&line());
            let mib = g.vram_mib.map(|v| format!(" ({v} MiB)")).unwrap_or_default();
            format!("GPU \"{}\"{mib} -> {} ({how})", g.name, profile.id)
        });
        let local_path = root.join("config/local.toml");
        let local = if local_path.exists() { load_toml(&local_path)? } else { Table::new() };
        let mut env: IndexMap<String, String> = crate::sys::env();
        let local_env: IndexMap<String, String> =
            local.get("env").and_then(Value::as_table).map(|t| t.iter().map(|(k, v)| (k.clone(), value_str(v))).collect()).unwrap_or_default();
        // what setup.sh downloaded (scripts/tools.sh): COLMAP and ffmpeg, and the CUDA compiler
        let tools = root.join("tools");
        if tools.join("bin").is_dir() {
            let path = env.get("PATH").cloned().unwrap_or_default();
            if let Ok(p) = std::env::join_paths(std::iter::once(tools.join("bin")).chain(std::env::split_paths(&path))) {
                env.insert("PATH".into(), p.to_string_lossy().into_owned());
            }
        }
        // known before the platform's PATH is made from it
        let cuda = tools.join("cuda");
        let cuda_home = match local_env.get("CUDA_HOME") {
            Some(v) => Some(expand(v, &env)),
            None => cuda.join("sensorloom.txt").is_file().then(|| cuda.to_string_lossy().into_owned()),
        };
        for table in [&platform.env, &profile.env, &local_env] {
            for (k, v) in table {
                let x = match &cuda_home {
                    Some(c) if k == "CUDA_HOME" => c.clone(),
                    _ => expand(v, &env),
                };
                env.insert(k.clone(), x);
            }
        }
        if device == "cuda" && !env.contains_key("TORCH_CUDA_ARCH_LIST") {
            // CUDA extensions are built for the GPU in this machine
            if let Some(arch) = GpuInfo::parse(&line()).arch {
                env.insert("TORCH_CUDA_ARCH_LIST".into(), arch);
            }
        }
        if let Some(g) = crate::util::chosen_gpu().filter(|g| device == "cuda" && g.several && !line().is_empty()) {
            // the one its settings, its memory and its compiled code are for: CUDA by itself takes the fastest
            env.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
            env.insert("CUDA_VISIBLE_DEVICES".into(), g.uuid.clone());
        }
        let mut merged: IndexMap<String, Table> = IndexMap::new();
        let base = load_runtimes_file(root)?;
        let local_rt = local.get("runtimes").and_then(Value::as_table).cloned().unwrap_or_default();
        for src in [&base, &platform.runtimes, &local_rt] {
            for (k, v) in src {
                let e = merged.entry(k.clone()).or_default();
                for (kk, vv) in v.as_table().cloned().unwrap_or_default() {
                    e.insert(kk, vv);
                }
            }
        }
        let mut runtimes = IndexMap::new();
        for (k, t) in merged {
            let get = |key: &str| t.get(key).and_then(Value::as_str).map(|s| expand(s, &env));
            let Some(python) = get("python").map(|p| crate::sys::venv_python(&p)) else { bail_cfg!("runtime {k:?} has no python") };
            let source = t.get("source").and_then(Value::as_array).map(|a| a.iter().map(|v| expand(&value_str(v), &env)).collect()).unwrap_or_default();
            runtimes.insert(k, Runtime { python, activate: get("activate"), source });
        }
        Ok(Context { platform, profile, env, runtimes, preset: None, auto_note })
    }

    pub fn set_preset(&mut self, root: &Path, name: Option<&str>) -> Result<()> {
        self.preset = match name {
            Some(n) if !n.is_empty() => Some(crate::manifest::load_preset(root, n)?),
            _ => None,
        };
        Ok(())
    }
}

fn load_runtimes_file(root: &Path) -> Result<Table> {
    let p = root.join("config/runtimes.toml");
    Ok(load_toml(&p)?.get("runtimes").and_then(Value::as_table).cloned().unwrap_or_default())
}
