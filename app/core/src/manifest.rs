//! module.toml, pipelines/*.toml and presets.
use crate::{bail_cfg, ConfigError, Result};
use indexmap::IndexMap;
use std::path::{Path, PathBuf};
use toml::{Table, Value};

pub fn load_toml(p: &Path) -> Result<Table> {
    let s = std::fs::read_to_string(p).map_err(|e| ConfigError(format!("{}: {e}", p.display())))?;
    s.parse::<Table>().map_err(|e| ConfigError(format!("{}: {e}", p.display())))
}

fn s(t: &Table, k: &str) -> Option<String> {
    t.get(k).and_then(Value::as_str).map(str::to_string)
}

fn tbl<'a>(t: &'a Table, k: &str) -> Option<&'a Table> {
    t.get(k).and_then(Value::as_table)
}

#[derive(Debug, Clone)]
pub struct ParamSpec {
    pub kind: String, // int | float | bool | str | enum | list
    pub default: Option<Value>,
    pub help: String,
    pub choices: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Output {
    pub kind: String,
    pub path: String,
    pub optional: bool,
}

#[derive(Debug, Clone)]
pub struct ProgressPattern {
    pub regex: String,
    pub stage: Option<String>,
}

#[derive(Debug, Clone)]
pub struct Entry {
    pub name: String,
    pub run: String,
    pub runtime: String,
    /// name -> type; a type ending in `?` is optional
    pub inputs: IndexMap<String, String>,
    pub outputs: IndexMap<String, Output>,
    pub progress: Vec<ProgressPattern>,
    pub stop_grace: f64,
    /// script run before each attempt to fit params to the memory budget (docs "Memory")
    pub fit: Option<String>,
    /// extra attempts after an out-of-memory failure (default 2 with `fit`, else 0)
    pub retries: u32,
}

#[derive(Debug, Clone)]
pub struct Module {
    pub id: String,
    pub name: String,
    pub category: String,
    pub select: String,
    pub description: String,
    pub requires: Vec<String>,
    /// "cuda" or "cpu": only usable on such a platform (platform modules: what they provide)
    pub device: Option<String>,
    /// only usable on this system ("linux")
    pub os: Option<String>,
    pub dir: PathBuf,
    pub env: IndexMap<String, String>,
    pub entries: IndexMap<String, Entry>,
    pub params: IndexMap<String, ParamSpec>,
    /// choices in plain words over the params, and the params of a quick preview (control.rs)
    pub controls: Vec<crate::control::Control>,
    pub preview: Table,
    /// profile modules: module id -> param -> value
    pub overrides: IndexMap<String, Table>,
    /// profile modules: substring of the nvidia-smi GPU name
    pub gpu_match: Option<String>,
    /// profile modules: the GPU memory (MiB) the profile is sized for
    pub gpu_vram: Option<u64>,
    /// platform modules: runtime name -> table (python, activate, source)
    pub runtimes: Table,
    pub raw: Table,
}

impl Module {
    /// Why this module cannot run on a platform for `device` on this system, if so.
    pub fn unusable(&self, device: &str) -> Option<String> {
        if let Some(os) = self.os.as_deref().filter(|os| *os != std::env::consts::OS) {
            return Some(format!("{} only runs on {os}", self.name));
        }
        match self.device.as_deref() {
            Some("cuda") if device != "cuda" => Some(format!("{} needs an NVIDIA GPU", self.name)),
            Some(d) if d != device => Some(format!("{} is for the {d} platform", self.name)),
            _ => None,
        }
    }

    fn parse(path: &Path) -> Result<Module> {
        let t = load_toml(path)?;
        let dir = path.parent().unwrap().to_path_buf();
        let m = tbl(&t, "module").ok_or_else(|| ConfigError(format!("{}: no [module]", path.display())))?;
        let id = s(m, "id").unwrap_or_default();
        let folder = format!("{}.{}", dir.parent().unwrap().file_name().unwrap().to_string_lossy(), dir.file_name().unwrap().to_string_lossy());
        if id != folder {
            bail_cfg!("{}: id {id:?} must be <category>.<folder>", path.display());
        }
        let mut entries = IndexMap::new();
        for (name, e) in tbl(&t, "entries").cloned().unwrap_or_default() {
            let e = e.as_table().cloned().unwrap_or_default();
            let inputs = tbl(&e, "inputs").map(|i| i.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect()).unwrap_or_default();
            let outputs = tbl(&e, "outputs")
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| {
                            let v = v.as_table().cloned().unwrap_or_default();
                            let out = Output {
                                kind: s(&v, "type").unwrap_or_default(),
                                path: s(&v, "path").unwrap_or_default(),
                                optional: v.get("optional").and_then(Value::as_bool).unwrap_or(false),
                            };
                            (k.clone(), out)
                        })
                        .collect()
                })
                .unwrap_or_default();
            let progress = e
                .get("progress")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter().filter_map(Value::as_table).map(|p| ProgressPattern { regex: s(p, "regex").unwrap_or_default(), stage: s(p, "stage") }).collect()
                })
                .unwrap_or_default();
            let stop_grace = match e.get("stop_grace") {
                Some(Value::Integer(i)) => *i as f64,
                Some(Value::Float(f)) => *f,
                _ => 15.0,
            };
            entries.insert(
                name.clone(),
                Entry {
                    name: name.clone(),
                    run: s(&e, "run").unwrap_or_default(),
                    runtime: s(&e, "runtime").unwrap_or_else(|| "system".into()),
                    inputs,
                    outputs,
                    progress,
                    stop_grace,
                    fit: s(&e, "fit"),
                    retries: e.get("retries").and_then(Value::as_integer).map(|i| i.clamp(0, 5) as u32).unwrap_or(if e.contains_key("fit") { 2 } else { 0 }),
                },
            );
        }
        let mut params = IndexMap::new();
        for (name, p) in tbl(&t, "params").cloned().unwrap_or_default() {
            let p = p.as_table().cloned().unwrap_or_default();
            params.insert(
                name,
                ParamSpec {
                    kind: s(&p, "type").unwrap_or_else(|| "str".into()),
                    default: p.get("default").cloned(),
                    help: s(&p, "help").unwrap_or_default(),
                    choices: p
                        .get("choices")
                        .and_then(Value::as_array)
                        .map(|a| a.iter().map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).collect())
                        .unwrap_or_default(),
                },
            );
        }
        // [env_windows] / [env_linux] stands in for [env] on that system
        let env = tbl(&t, &format!("env_{}", std::env::consts::OS))
            .or_else(|| tbl(&t, "env"))
            .map(|e| e.iter().map(|(k, v)| (k.clone(), value_str(v))).collect())
            .unwrap_or_default();
        let overrides =
            tbl(&t, "overrides").map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_table().cloned().unwrap_or_default())).collect()).unwrap_or_default();
        Ok(Module {
            name: s(m, "name").unwrap_or_else(|| id.clone()),
            category: s(m, "category").unwrap_or_default(),
            select: s(m, "select").unwrap_or_else(|| "one".into()),
            description: s(m, "description").unwrap_or_default(),
            requires: m.get("requires").and_then(Value::as_array).map(|a| a.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default(),
            device: s(m, "device"),
            os: s(m, "os"),
            gpu_match: tbl(&t, "gpu").and_then(|g| s(g, "match")),
            gpu_vram: tbl(&t, "gpu").and_then(|g| g.get("vram_mib")).and_then(Value::as_integer).map(|v| v as u64),
            runtimes: tbl(&t, "runtimes").cloned().unwrap_or_default(),
            controls: crate::control::parse(&id, &t)?,
            preview: tbl(&t, "preview").cloned().unwrap_or_default(),
            id,
            dir,
            env,
            entries,
            params,
            overrides,
            raw: t,
        })
    }
}

/// `str(v)` for TOML scalars as Python would print them (used for [env] values).
pub fn value_str(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Integer(i) => i.to_string(),
        Value::Float(f) => crate::util::py_float(*f),
        Value::Boolean(b) => {
            if *b {
                "True".into()
            } else {
                "False".into()
            }
        }
        other => other.to_string(),
    }
}

/// `<base>/*/*/module.toml`, sorted by path; empty if `base` is missing.
fn module_tomls(base: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for c in std::fs::read_dir(base).into_iter().flatten().flatten() {
        for m in std::fs::read_dir(c.path()).into_iter().flatten().flatten() {
            let mt = m.path().join("module.toml");
            if mt.is_file() {
                paths.push(mt);
            }
        }
    }
    paths.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
    paths
}

/// Preset folders: the repo's, then the local overlay's.
fn preset_dirs(root: &Path) -> [PathBuf; 2] {
    [root.join("pipelines/presets"), root.join("local/pipelines/presets")]
}

/// All modules of the repo (then of local/), in path order (as `sorted(glob('modules/*/*/module.toml'))`).
#[derive(Debug, Clone, Default)]
pub struct Modules {
    pub root: PathBuf,
    pub map: IndexMap<String, Module>,
}

impl Modules {
    pub fn load(root: &Path) -> Result<Modules> {
        let base = root.join("modules");
        if !base.is_dir() {
            bail_cfg!("{}: not a directory", base.display());
        }
        // modules/ first, then the git-ignored local/modules/ overlay (docs/MODULES.md, "Local overlay")
        let mut paths = module_tomls(&base);
        paths.extend(module_tomls(&root.join("local/modules")));
        let mut map: IndexMap<String, Module> = IndexMap::new();
        for p in paths {
            let m = Module::parse(&p)?;
            if let Some(prev) = map.get(&m.id) {
                bail_cfg!("{}: module {:?} already defined in {}", p.display(), m.id, prev.dir.display());
            }
            map.insert(m.id.clone(), m);
        }
        Ok(Modules { root: root.to_path_buf(), map })
    }

    /// `trainers.3dgut`, or with a category just `3dgut`.
    pub fn get(&self, ident: &str, category: Option<&str>) -> Result<&Module> {
        if let Some(m) = self.map.get(ident) {
            return Ok(m);
        }
        if let Some(c) = category {
            if let Some(m) = self.map.get(&format!("{c}.{ident}")) {
                return Ok(m);
            }
        }
        bail_cfg!("unknown module {ident:?}{}", category.map(|c| format!(" in {c}/")).unwrap_or_default())
    }

    /// Categories in pipeline order (setup, inputs, poses, training, after training), then any others.
    pub fn categories(&self) -> Vec<String> {
        const ORDER: [&str; 10] = ["platform", "profiles", "ingest", "fusion", "slam", "sfm", "dataset", "trainers", "optimize", "eval"];
        let mut out: Vec<String> = Vec::new();
        for m in self.map.values() {
            if !out.contains(&m.category) {
                out.push(m.category.clone());
            }
        }
        out.sort_by_key(|c| ORDER.iter().position(|o| o == c).unwrap_or(ORDER.len()));
        out
    }

    pub fn in_category<'a>(&'a self, cat: &'a str) -> impl Iterator<Item = &'a Module> + 'a {
        self.map.values().filter(move |m| m.category == cat)
    }
}

#[derive(Debug, Clone)]
pub struct PipelineInput {
    pub kind: String,
    pub help: String,
    pub optional: bool,
}

#[derive(Debug, Clone)]
pub struct Node {
    pub id: String,
    pub module: Option<String>,
    pub slot: Option<String>,
    pub entry: String,
    /// input name -> candidate refs (first available wins)
    pub inputs: IndexMap<String, Vec<String>>,
    pub params: Table,
    pub optional: bool,
    pub enabled: bool,
}

/// A named switch over the pipeline (`[[option]]`): turns optional nodes on and sets node params.
/// Only a convenience for the GUI; it expands to plain `--enable` / `--set`.
#[derive(Debug, Clone, Default)]
pub struct PipeOption {
    pub id: String,
    pub label: String,
    pub help: String,
    /// what it makes, e.g. "Mesh (.glb)": offered under To instead of as a checkbox
    pub output: Option<String>,
    pub enable: Vec<String>,
    /// (node, param, value as text)
    pub set: Vec<(String, String, String)>,
}

/// Where a pipeline (or a preset) sits in Sensorloom Studio's New run pickers (`[menu]`):
/// From (the kind of recording) -> To (what it makes) -> Setup (the camera / rig).
#[derive(Debug, Clone, Default)]
pub struct Menu {
    pub from: String,
    /// the output the pipeline always makes
    pub to: String,
    pub setup: String,
    pub help: String,
    /// sort key of `from` groups (lowest first)
    pub order: i64,
    /// presets only: the pipeline (file stem) the preset is a setup of
    pub pipeline: String,
}

impl Menu {
    pub fn from_table(t: &Table) -> Menu {
        let m = tbl(t, "menu").cloned().unwrap_or_default();
        Menu {
            from: s(&m, "from").unwrap_or_default(),
            to: s(&m, "to").unwrap_or_default(),
            setup: s(&m, "setup").unwrap_or_default(),
            help: s(&m, "help").unwrap_or_default(),
            order: m.get("order").and_then(Value::as_integer).unwrap_or(100),
            pipeline: s(&m, "pipeline").unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Pipeline {
    pub path: PathBuf,
    pub name: String,
    pub description: String,
    pub menu: Menu,
    pub inputs: IndexMap<String, PipelineInput>,
    pub select: IndexMap<String, String>,
    pub nodes: Vec<Node>,
    pub options: Vec<PipeOption>,
}

impl Pipeline {
    pub fn load(path: &Path) -> Result<Pipeline> {
        let t = load_toml(path)?;
        let inputs = tbl(&t, "inputs")
            .map(|i| {
                i.iter()
                    .map(|(k, v)| {
                        let v = v.as_table().cloned().unwrap_or_default();
                        let pi = PipelineInput {
                            kind: s(&v, "type").unwrap_or_default(),
                            help: s(&v, "help").unwrap_or_default(),
                            optional: v.get("optional").and_then(Value::as_bool).unwrap_or(false),
                        };
                        (k.clone(), pi)
                    })
                    .collect()
            })
            .unwrap_or_default();
        let select = tbl(&t, "select").map(|i| i.iter().map(|(k, v)| (k.clone(), value_str(v))).collect()).unwrap_or_default();
        let mut nodes = Vec::new();
        for n in t.get("node").and_then(Value::as_array).cloned().unwrap_or_default() {
            let n = n.as_table().cloned().unwrap_or_default();
            let inputs = tbl(&n, "inputs")
                .map(|i| {
                    i.iter()
                        .map(|(k, v)| {
                            let refs = match v {
                                Value::Array(a) => a.iter().map(value_str).collect(),
                                other => vec![value_str(other)],
                            };
                            (k.clone(), refs)
                        })
                        .collect()
                })
                .unwrap_or_default();
            nodes.push(Node {
                id: s(&n, "id").unwrap_or_default(),
                module: s(&n, "module"),
                slot: s(&n, "slot"),
                entry: s(&n, "entry").unwrap_or_else(|| "main".into()),
                inputs,
                params: tbl(&n, "params").cloned().unwrap_or_default(),
                optional: n.get("optional").and_then(Value::as_bool).unwrap_or(false),
                enabled: n.get("enabled").and_then(Value::as_bool).unwrap_or(false),
            });
        }
        let mut options = Vec::new();
        for o in t.get("option").and_then(Value::as_array).cloned().unwrap_or_default() {
            let o = o.as_table().cloned().unwrap_or_default();
            let mut set = Vec::new();
            for (node, ps) in tbl(&o, "set").cloned().unwrap_or_default() {
                for (k, v) in ps.as_table().cloned().unwrap_or_default() {
                    set.push((node.clone(), k, value_str(&v)));
                }
            }
            let id = s(&o, "id").unwrap_or_default();
            options.push(PipeOption {
                label: s(&o, "label").unwrap_or_else(|| id.clone()),
                id,
                help: s(&o, "help").unwrap_or_default(),
                output: s(&o, "output"),
                enable: o.get("enable").and_then(Value::as_array).map(|a| a.iter().map(value_str).collect()).unwrap_or_default(),
                set,
            });
        }
        for (i, o) in options.iter().enumerate() {
            if let Some(out) = &o.output {
                if o.enable.is_empty() {
                    bail_cfg!("option {}: output {out:?} needs a step to enable", o.id);
                }
                if options[..i].iter().any(|p| p.output == o.output) {
                    bail_cfg!("option {}: output {out:?} is there twice", o.id);
                }
            }
            for e in &o.enable {
                if !nodes.iter().any(|n| &n.id == e && n.optional) {
                    bail_cfg!("option {}: enable {e:?} is not an optional node", o.id);
                }
            }
            for (n, _, _) in &o.set {
                if !nodes.iter().any(|x| &x.id == n) {
                    bail_cfg!("option {}: no node {n:?}", o.id);
                }
            }
        }
        Ok(Pipeline {
            options,
            menu: Menu::from_table(&t),
            path: path.to_path_buf(),
            name: s(&t, "name").unwrap_or_else(|| path.file_stem().unwrap().to_string_lossy().into_owned()),
            description: s(&t, "description").unwrap_or_default(),
            inputs,
            select,
            nodes,
        })
    }

    /// The output it always makes; None when all of them are a choice (converters of a splat).
    /// "Splat" is the older name of "Splat (.ply)", and what a pipeline without `[menu]` makes.
    pub fn always(&self) -> Option<String> {
        match self.menu.to.as_str() {
            "" if self.options.iter().any(|o| o.output.is_some()) => None,
            "" | "Splat" => Some("Splat (.ply)".into()),
            to => Some(to.into()),
        }
    }

    /// Everything it can make: what it always makes, then the outputs of its options.
    pub fn outputs(&self) -> Vec<String> {
        let mut v: Vec<String> = self.always().into_iter().collect();
        for o in self.options.iter().filter_map(|o| o.output.as_ref()) {
            if !v.contains(o) {
                v.push(o.clone());
            }
        }
        v
    }

    /// Has a training step, the only thing a quick preview shortens.
    pub fn trains(&self) -> bool {
        self.nodes.iter().any(|n| n.slot.as_deref() == Some("trainers") || n.module.as_deref().is_some_and(|m| m.starts_with("trainers.")))
    }

    pub fn stem(&self) -> String {
        self.path.file_stem().unwrap().to_string_lossy().into_owned()
    }

    /// pipelines/*.toml, then local/pipelines/*.toml, each sorted by file name.
    pub fn list(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for dir in [root.join("pipelines"), root.join("local/pipelines")] {
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
                .map(|d| d.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "toml")).collect())
                .unwrap_or_default();
            v.sort();
            out.extend(v);
        }
        out
    }
}

/// pipelines/presets/*.toml and local/pipelines/presets/*.toml stems, sorted, without duplicates.
pub fn list_presets(root: &Path) -> Vec<String> {
    let mut v: Vec<String> = preset_dirs(root)
        .iter()
        .flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "toml"))
        .map(|p| p.file_stem().unwrap().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v.dedup();
    v
}

/// The repo's preset wins over a local one of the same name.
pub fn load_preset(root: &Path, name: &str) -> Result<Table> {
    let Some(f) = preset_dirs(root).into_iter().map(|d| d.join(format!("{name}.toml"))).find(|f| f.exists()) else {
        bail_cfg!("no preset {name:?}: {}", list_presets(root).join(" "));
    };
    load_toml(&f)
}
