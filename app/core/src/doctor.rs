//! `doctor`: what every module declares in `[check]` (tools on PATH, Python imports per runtime),
//! checked on this machine (`bin/loom doctor`)
//! (docs/MODULES.md, "Checking a machine").
use crate::context::Context;
use crate::manifest::Modules;
use crate::sys;
use crate::util::{gpu_query, GpuInfo};
use crate::Result;
use indexmap::IndexMap;
use std::path::Path;
use std::process::Stdio;
use toml::Value;

/// Run inside each runtime: try every import, print one marked JSON line (ROS setup may print too).
pub const PROBE: &str = "import importlib, json, os, sys
r = {}
for n in sys.argv[1:]:
    try:
        m = importlib.import_module(n)
        r[n] = None if n != 'torch' or os.environ.get('LOOM_DEVICE') == 'cpu' or m.cuda.is_available() else 'installed, but sees no CUDA GPU'
    except BaseException as e:
        r[n] = (type(e).__name__ + ': ' + str(e))[:200]
print('@@loom-doctor ' + json.dumps(r))
";
const MARK: &str = "@@loom-doctor ";

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct RuntimeCheck {
    pub python: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct ModuleCheck {
    pub ok: bool,
    pub missing: Vec<String>,
    pub hint: String,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Report {
    pub gpu: Option<String>,
    pub vram_mib: Option<u64>,
    pub arch: Option<String>,
    pub profile: Option<String>,
    /// how `auto` chose it: by name, by VRAM, smallest profile (or "chosen")
    pub profile_how: Option<String>,
    pub profile_error: Option<String>,
    pub runtimes: IndexMap<String, RuntimeCheck>,
    pub modules: IndexMap<String, ModuleCheck>,
    /// modules this machine has no use for (e.g. GPU trainers without a GPU) and why
    pub not_used: IndexMap<String, String>,
}

impl Report {
    pub fn ready(&self) -> usize {
        self.modules.values().filter(|m| m.ok).count()
    }
    pub fn all_ok(&self) -> bool {
        self.profile_error.is_none() && self.modules.values().all(|m| m.ok)
    }

    /// The text `loom doctor` prints.
    pub fn text(&self) -> String {
        let mut gpu = self.gpu.clone().unwrap_or_else(|| "none".into());
        if let Some(v) = self.vram_mib {
            gpu += &format!(" ({v} MiB, compute {})", self.arch.as_deref().unwrap_or("?"));
        }
        let prof = match &self.profile {
            Some(p) => format!("{p} ({})", self.profile_how.as_deref().unwrap_or("")),
            None => format!("NOT OK: {}", self.profile_error.as_deref().unwrap_or("")),
        };
        let mut o = format!("GPU      {gpu}  ->  {prof}\n");
        for (rt, i) in &self.runtimes {
            o += &format!("runtime  {rt:<6} {}", i.python.as_deref().unwrap_or("-"));
            if let Some(e) = &i.error {
                o += &format!("  NOT OK: {e}");
            }
            o += "\n";
        }
        for (id, m) in &self.modules {
            o += &format!("{}  {id}", if m.ok { "ok     " } else { "MISSING" });
            if !m.ok {
                o += &format!("  {}", m.missing.join("; "));
            }
            o += "\n";
            if !m.ok && !m.hint.is_empty() {
                o += &format!("         fix: {}\n", m.hint);
            }
        }
        for why in self.not_used.values() {
            o += &format!("-        {why}\n");
        }
        o += &format!("{} of {} modules ready.\n", self.ready(), self.modules.len());
        o
    }
}

/// `shutil.which(cmd, path=path)`: a name is searched on `path`, a path must be an executable file.
pub fn which(cmd: &str, path: &str) -> bool {
    if cmd.contains(['/', '\\']) {
        return sys::is_executable(Path::new(cmd));
    }
    std::env::split_paths(path).filter(|d| !d.as_os_str().is_empty()).any(|d| sys::is_executable(&d.join(cmd)))
}

fn strs(v: Option<&Value>) -> Vec<String> {
    v.and_then(Value::as_array).map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default()
}

/// Check this machine. `profile` is a profile name or `auto`; without a usable GPU the first
/// profile is used for the environment and `profile_error` says why. `gpu` gives a
/// `util::gpu_query` line.
pub fn check(mods: &Modules, platform: &str, profile: &str) -> Result<Report> {
    check_with_gpu(mods, platform, profile, &gpu_query)
}

pub fn check_with_gpu(mods: &Modules, platform: &str, profile: &str, gpu: &dyn Fn() -> String) -> Result<Report> {
    let line = gpu();
    let g = GpuInfo::parse(&line);
    let mut res = Report { gpu: Some(g.name.clone()).filter(|n| !n.is_empty()), vram_mib: g.vram_mib, arch: g.arch.clone(), ..Default::default() };
    let profiles: Vec<&String> = mods.in_category("profiles").filter(|m| m.device.as_deref() != Some("cpu")).map(|m| &m.id).collect();
    let platform = crate::context::pick_platform(mods, platform, &|| line.clone())?;
    let device = platform.device.clone().unwrap_or_else(|| "cuda".into());
    res.not_used = mods.map.values().filter_map(|m| Some((m.id.clone(), m.unusable(&device)?))).collect();
    match crate::context::pick_profile_on(mods, &device, profile, &|| line.clone()) {
        Ok((m, how)) => {
            res.profile = Some(m.id.clone());
            res.profile_how = Some(how.into());
        }
        // without the runner's "; pass --profile"
        Err(e) => res.profile_error = Some(e.0.trim_end_matches("; pass --profile").to_string()),
    }
    let use_profile = res.profile.clone().or_else(|| profiles.first().map(|s| s.to_string())).unwrap_or_default();
    let ctx = Context::with_gpu(mods, &platform.id, &use_profile, &|| line.clone())?;
    let path = ctx.env.get("PATH").cloned().unwrap_or_default();

    let checks: Vec<(&String, Option<&toml::Table>)> = mods
        .map
        .iter()
        .filter(|(id, _)| !res.not_used.contains_key(*id))
        .map(|(id, m)| (id, m.raw.get(&format!("check_{}", std::env::consts::OS)).or_else(|| m.raw.get("check")).and_then(Value::as_table)))
        .collect();
    let mut want: IndexMap<String, Vec<String>> = IndexMap::new();
    for (_, c) in &checks {
        if let Some(imp) = c.and_then(|c| c.get("imports")).and_then(Value::as_table) {
            for (rt, names) in imp {
                let w = want.entry(rt.clone()).or_default();
                for n in strs(Some(names)) {
                    if !w.contains(&n) {
                        w.push(n);
                    }
                }
            }
        }
    }

    let mut found: IndexMap<String, IndexMap<String, Option<String>>> = IndexMap::new();
    for (rt, names) in &want {
        let r = ctx.runtimes.get(rt);
        let mut info = RuntimeCheck { python: r.map(|r| r.python.clone()), error: None };
        match r {
            None => info.error = Some(format!("runtime '{rt}' is not defined (config/runtimes.toml, platform module, config/local.toml)")),
            Some(r) if !which(&r.python, &path) => info.error = Some(format!("{} not found", r.python)),
            Some(r) => {
                let mut env = ctx.env.clone();
                let lib = mods.root.join("lib").to_string_lossy().into_owned();
                let pp = match env.get("PYTHONPATH") {
                    Some(p) if !p.is_empty() => format!("{lib}{}{p}", sys::PATH_SEP),
                    _ => lib,
                };
                env.insert("PYTHONPATH".into(), pp);
                r.add_tools(&mut env);
                let mut args = vec!["-c".to_string(), PROBE.to_string()];
                args.extend(names.iter().cloned());
                let out = r.command(&r.python, &args).env_clear().envs(&env).stdin(Stdio::null()).stderr(Stdio::null()).output();
                let stdout = out.map(|o| String::from_utf8_lossy(&o.stdout).into_owned()).unwrap_or_default();
                match stdout.lines().find_map(|l| l.strip_prefix(MARK)) {
                    Some(j) => {
                        let v: serde_json::Value = serde_json::from_str(j).unwrap_or_default();
                        let m = names.iter().map(|n| (n.clone(), v.get(n).and_then(|x| x.as_str()).map(String::from))).collect();
                        found.insert(rt.clone(), m);
                    }
                    None => {
                        let last = stdout.trim().lines().last().unwrap_or("no output");
                        info.error = Some(format!("python did not start (see: {})", last.chars().take(160).collect::<String>()));
                    }
                }
            }
        }
        res.runtimes.insert(rt.clone(), info);
    }

    for (id, c) in checks {
        let mut missing: Vec<String> = strs(c.and_then(|c| c.get("tools"))).into_iter().filter(|t| !which(t, &path)).map(|t| format!("tool {t}")).collect();
        if let Some(imp) = c.and_then(|c| c.get("imports")).and_then(Value::as_table) {
            for (rt, names) in imp {
                if let Some(e) = &res.runtimes[rt].error {
                    missing.push(format!("{rt} runtime: {e}"));
                    continue;
                }
                for n in strs(Some(names)) {
                    if let Some(Some(err)) = found[rt].get(&n) {
                        missing.push(format!("{rt}: {n} ({err})"));
                    }
                }
            }
        }
        let hint = c.and_then(|c| c.get("hint")).and_then(Value::as_str).map(sys::setup_hint).unwrap_or_default();
        res.modules.insert(id.clone(), ModuleCheck { ok: missing.is_empty(), missing, hint });
    }
    Ok(res)
}
