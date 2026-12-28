//! Planning a pipeline run (every node resolved before anything starts) and running it with a
//! `run.json` record (`loom pipeline`).
use crate::context::Context;
use crate::exec::{execute, prepare_entry, Job, Stopped};
use crate::manifest::{Modules, Pipeline};
use crate::params::{self, PVal, Resolved};
use crate::util::{expand, gpu_name, hostname, now_iso, resolve, write_json};
use crate::{bail_cfg, Result};
use indexmap::IndexMap;
use serde_json::{json, Map, Value as J};
use sha2::Digest;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

/// What the user asked for; the same fields as the `loom pipeline` flags.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub pipeline: PathBuf,
    /// external inputs: name -> path
    pub inputs: IndexMap<String, String>,
    pub platform: Option<String>,
    pub profile: Option<String>,
    /// category -> module (fills slots, overrides the pipeline's [select])
    pub select: IndexMap<String, String>,
    /// `node.param=value`
    pub sets: Vec<String>,
    pub enable: Vec<String>,
    /// optional nodes the pipeline has on by default, switched off
    pub disable: Vec<String>,
    pub preset: Option<String>,
    pub name: Option<String>,
    pub from: Option<String>,
    /// run every step, also those an earlier run finished with the same settings (share.rs)
    pub fresh: bool,
    /// simple controls: control id -> choice (control.rs)
    pub controls: IndexMap<String, String>,
    /// train briefly on small pictures, to see whether the recording works
    pub preview: bool,
}

impl Request {
    /// The equivalent command line (used for `run.json` and to start a run from the GUI).
    pub fn to_args(&self) -> Vec<String> {
        let mut a = vec!["pipeline".to_string(), self.pipeline.to_string_lossy().into_owned()];
        let mut push = |flag: &str, v: String| {
            a.push(flag.into());
            a.push(v);
        };
        for (k, v) in &self.inputs {
            push("--input", format!("{k}={v}"));
        }
        if let Some(p) = &self.platform {
            push("--platform", p.clone());
        }
        if let Some(p) = &self.profile {
            push("--profile", p.clone());
        }
        for (k, v) in &self.select {
            push("--select", format!("{k}={v}"));
        }
        for s in &self.sets {
            push("--set", s.clone());
        }
        for e in &self.enable {
            push("--enable", e.clone());
        }
        for d in &self.disable {
            push("--disable", d.clone());
        }
        for (k, v) in &self.controls {
            push("--control", format!("{k}={v}"));
        }
        if let Some(p) = &self.preset {
            push("--preset", p.clone());
        }
        if let Some(n) = &self.name {
            push("--name", n.clone());
        }
        if let Some(f) = &self.from {
            push("--from", f.clone());
        }
        if self.fresh {
            a.push("--fresh".into());
        }
        if self.preview {
            a.push("--preview".into());
        }
        a
    }
}

pub fn kv(pairs: &[String]) -> Result<IndexMap<String, String>> {
    let mut out = IndexMap::new();
    for p in pairs {
        let Some((k, v)) = p.split_once('=') else { bail_cfg!("expected key=value, got '{p}'") };
        out.insert(k.to_string(), v.to_string());
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct PlannedNode {
    pub id: String,
    pub module: String,
    pub entry: String,
    /// pending | disabled | reused
    pub state: String,
    pub optional: bool,
    pub job: Option<Job>,
    /// params with the layer each value came from (for display)
    pub resolved: Option<Resolved>,
    /// what decides this step's result (share.rs); None = always runs
    pub key: Option<String>,
    /// linked from an earlier run instead of run again
    pub shared: Option<Shared>,
}

#[derive(Debug, Clone)]
pub struct Shared {
    pub run: String,
    pub dir: PathBuf,
    /// the job it stands for (its inputs and params go into run.json)
    pub job: Box<Job>,
}

impl PlannedNode {
    /// "<node>: <state>" of a node that does not run, with the run its files come from.
    pub fn skipped(&self) -> String {
        match &self.shared {
            Some(s) => format!("{}: reused from {}", self.id, s.run),
            None => format!("{}: {}", self.id, self.state),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Plan {
    pub request: Request,
    pub pipeline: Pipeline,
    pub name: String,
    pub run_dir: PathBuf,
    pub ctx: Context,
    pub select: IndexMap<String, String>,
    pub nodes: Vec<PlannedNode>,
}

pub fn plan(mods: &Modules, req: &Request) -> Result<Plan> {
    plan_with_gpu(mods, req, &crate::util::gpu_query)
}

pub fn plan_with_gpu(mods: &Modules, req: &Request, gpu: &dyn Fn() -> String) -> Result<Plan> {
    let root = &mods.root;
    let pl = Pipeline::load(&req.pipeline)?;
    let mut sel = pl.select.clone();
    sel.extend(req.select.clone());
    if let Some(p) = &req.platform {
        sel.insert("platform".into(), p.clone());
    }
    if let Some(p) = &req.profile {
        sel.insert("profiles".into(), p.clone());
    }
    let mut ctx =
        Context::with_gpu(mods, sel.get("platform").map(String::as_str).unwrap_or("auto"), sel.get("profiles").map(String::as_str).unwrap_or("auto"), gpu)?;
    ctx.set_preset(root, req.preset.as_deref())?;
    sel.insert("platform".into(), short(&ctx.platform.id));
    // a module the pipeline suggests may need a GPU: without one, take the first of its kind that does not
    for (slot, choice) in sel.iter_mut().filter(|(k, _)| *k != "platform" && *k != "profiles") {
        let Ok(m) = mods.get(choice, Some(slot)) else { continue };
        let Some(why) = m.unusable(ctx.device()) else { continue };
        match mods.in_category(slot).find(|x| x.unusable(ctx.device()).is_none()) {
            Some(other) if !req.select.contains_key(slot) => *choice = short(&other.id),
            Some(other) => bail_cfg!("{why}; use --select {slot}={}", short(&other.id)),
            None => bail_cfg!("{why}"),
        }
    }
    let ext = &req.inputs;
    for (name, spec) in &pl.inputs {
        if !ext.contains_key(name) && !spec.optional {
            bail_cfg!("pipeline needs --input {name}=<{}>  ({})", spec.kind, spec.help);
        }
    }
    for (name, path) in ext {
        if let Some(spec) = pl.inputs.get(name) {
            if let Some(why) = crate::kinds::check(spec.kind.trim_end_matches('?'), path) {
                bail_cfg!("input {name}: {path}: {why}");
            }
        }
    }
    let name = req.name.clone().filter(|n| !n.is_empty()).unwrap_or_else(|| format!("{}_{}", pl.stem(), chrono::Local::now().format("%Y%m%d_%H%M%S")));
    let run_dir = root.join("data/out").join(&name);
    let ids: Vec<&str> = pl.nodes.iter().map(|n| n.id.as_str()).collect();
    if let Some(f) = &req.from {
        if !ids.contains(&f.as_str()) {
            bail_cfg!("no node '{f}'");
        }
    }
    let module_of = |n: &crate::manifest::Node| match &n.slot {
        Some(slot) => sel.get(slot).and_then(|c| mods.get(c, Some(slot)).ok()),
        None => mods.get(n.module.as_deref().unwrap_or(""), None).ok(),
    };
    for c in req.controls.keys() {
        if !pl.nodes.iter().filter_map(module_of).any(|m| m.controls.iter().any(|x| x.id == *c)) {
            bail_cfg!("no step of this pipeline has a control '{c}' with these modules");
        }
    }
    let mut skipping = req.from.is_some();
    let mut outputs: IndexMap<String, PathBuf> = IndexMap::new();
    let mut nodes = Vec::new();
    for n in &pl.nodes {
        let m = if let Some(slot) = &n.slot {
            let Some(choice) = sel.get(slot) else { bail_cfg!("node {}: choose a module for slot '{slot}' (--select {slot}=<name>)", n.id) };
            mods.get(choice, Some(slot))?
        } else {
            mods.get(n.module.as_deref().unwrap_or(""), None)?
        };
        let Some(entry) = m.entries.get(&n.entry) else { bail_cfg!("node {}: {} has no entry '{}'", n.id, m.id, n.entry) };
        let out_dir = run_dir.join(&n.id);
        let mut pn = PlannedNode {
            id: n.id.clone(),
            module: m.id.clone(),
            entry: n.entry.clone(),
            state: "pending".into(),
            optional: n.optional,
            job: None,
            resolved: None,
            key: None,
            shared: None,
        };
        // a step that is on by default goes with the steps it needs: switching those off is enough
        // (a run recorded before the step existed names only them)
        let there = |r: &String| match r.strip_prefix('$') {
            Some(x) => ext.contains_key(x),
            None => outputs.contains_key(r) || !ids.contains(&r.split('.').next().unwrap()),
        };
        let without = n.enabled && n.inputs.iter().any(|(k, refs)| entry.inputs.get(k).is_some_and(|i| !i.ends_with('?')) && !refs.iter().any(there));
        if n.optional && (without || req.disable.contains(&n.id) || (!req.enable.contains(&n.id) && !n.enabled)) {
            pn.state = "disabled".into();
            nodes.push(pn);
            continue;
        }
        // outputs of every enabled node, also those skipped by --from (their files are reused)
        for (oname, o) in &entry.outputs {
            outputs.insert(format!("{}.{oname}", n.id), out_dir.join(&o.path));
        }
        if let Some(why) = m.unusable(ctx.device()) {
            bail_cfg!("node {}: {why}", n.id);
        }
        let cli = kv(&req.sets.iter().filter_map(|s| s.strip_prefix(&format!("{}.", n.id)).map(str::to_string)).collect::<Vec<_>>())?;
        let mut resolved = params::resolve(m, &ctx.profile, ctx.preset.as_ref(), Some(&n.params), &cli)?;
        crate::control::adjust(m, &mut resolved, &req.controls, req.preview)?;
        if skipping && Some(&n.id) != req.from.as_ref() {
            pn.state = "reused".into();
            pn.resolved = Some(resolved);
            nodes.push(pn);
            continue;
        }
        skipping = false;
        let mut inputs: IndexMap<String, String> = IndexMap::new();
        for (k, refs) in &n.inputs {
            // a list means "first one available", e.g. ["split.train", "sfm.dataset"]
            for r in refs {
                if let Some(x) = r.strip_prefix('$') {
                    if let Some(p) = ext.get(x) {
                        inputs.insert(k.clone(), p.clone());
                        break;
                    }
                } else if let Some(p) = outputs.get(r) {
                    inputs.insert(k.clone(), p.to_string_lossy().into_owned());
                    break;
                } else if r.contains('.') && ids.contains(&r.split('.').next().unwrap()) {
                    continue; // output of an optional node that is not enabled
                } else {
                    inputs.insert(k.clone(), expand(r, &ctx.env));
                    break;
                }
            }
        }
        let mut job = prepare_entry(&ctx, root, m, &n.entry, &inputs, &out_dir, params::values(&resolved), Some(&n.id))?;
        job.env.insert("LOOM_PINNED".into(), params::pinned(&resolved));
        pn.job = Some(job);
        pn.resolved = Some(resolved);
        nodes.push(pn);
    }
    if !nodes.is_empty() && nodes.iter().all(|n| n.state == "disabled") {
        let steps: Vec<String> = pl.nodes.iter().map(|n| format!("--enable {}", n.id)).collect();
        bail_cfg!("every step is switched off, so nothing would be made; use {}", steps.join(" or "));
    }
    Ok(Plan { request: req.clone(), pipeline: pl, name, run_dir, ctx, select: sel, nodes })
}

/// `trainers.gsplat` -> `gsplat`
fn short(id: &str) -> String {
    id.split_once('.').map_or(id, |x| x.1).to_string()
}

fn git_info(root: &Path) -> J {
    let g = |args: &[&str]| -> String {
        crate::sys::quiet("git").arg("-C").arg(root).args(args).output().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
    };
    let opt = |s: String| if s.is_empty() { J::Null } else { json!(s) };
    json!({
        "commit": opt(g(&["rev-parse", "HEAD"])),
        "branch": opt(g(&["rev-parse", "--abbrev-ref", "HEAD"])),
        "dirty": !g(&["status", "--porcelain", "--untracked-files=no"]).is_empty(),
    })
}

pub fn print_job(job: &Job) {
    println!("\n=== {}:{} -> {}", job.mid, job.name, job.out.display());
    let mut keys: Vec<&String> = job.env.keys().filter(|k| k.starts_with("LOOM_IN_") || k.starts_with("LOOM_P_")).collect();
    keys.sort();
    for k in keys {
        println!("    {k}={}", job.env[k]);
    }
}

/// Result of [`run`]: "ok" | "failed" | "cancelled" and the message of the entry that stopped it.
pub struct Outcome {
    pub state: &'static str,
    pub msg: Option<String>,
}

/// Write the run record and execute the planned nodes in order.
pub fn run(plan: &Plan, root: &Path, cancel: &AtomicBool, echo: bool, command: Vec<String>) -> std::io::Result<Outcome> {
    let run_dir = &plan.run_dir;
    std::fs::create_dir_all(run_dir)?;
    let rj = run_dir.join("run.json");
    if rj.exists() {
        // e.g. a --from rerun: keep the previous record
        let started = std::fs::read_to_string(&rj)
            .ok()
            .and_then(|s| serde_json::from_str::<J>(&s).ok())
            .and_then(|v| v.get("started").and_then(J::as_str).map(str::to_string))
            .unwrap_or_default();
        let digits: String = started.chars().filter(char::is_ascii_digit).take(14).collect();
        let to = if digits.is_empty() { "prev".to_string() } else { digits };
        std::fs::rename(&rj, run_dir.join(format!("run.{to}.json")))?;
    }
    let ptext = std::fs::read(&plan.request.pipeline)?;
    std::fs::write(run_dir.join("pipeline.toml"), &ptext)?;
    let presolved = resolve(&plan.request.pipeline);
    let ppath = presolved.strip_prefix(root).map(Path::to_path_buf).unwrap_or(presolved.clone());
    let mut recs: Vec<Map<String, J>> = plan
        .nodes
        .iter()
        .map(|n| {
            let mut r = Map::new();
            r.insert("id".into(), json!(n.id));
            r.insert("module".into(), json!(n.module));
            r.insert("entry".into(), json!(n.entry));
            r.insert("out".into(), json!(n.id));
            r.insert("status".into(), json!(format!("{}/{}.status.json", n.id, n.entry)));
            r.insert("state".into(), json!(n.state));
            if let Some(k) = &n.key {
                r.insert("key".into(), json!(k));
            }
            if let Some(sh) = &n.shared {
                r.insert("reused_from".into(), json!(sh.run));
            }
            if let Some(j) = n.job.as_ref().or(n.shared.as_ref().map(|s| &*s.job)) {
                r.insert("inputs".into(), json!(j.inputs));
                r.insert("params".into(), json!(j.params));
            }
            r
        })
        .collect();
    let mut record = Map::new();
    for (k, v) in [
        ("schema", json!(1)),
        ("name", json!(plan.name)),
        ("state", json!("running")),
        ("started", json!(now_iso())),
        ("finished", J::Null),
        ("host", json!(hostname())),
        ("gpu", {
            let g = gpu_name();
            if g.is_empty() {
                J::Null
            } else {
                json!(g)
            }
        }),
        ("pid", json!(std::process::id())),
        ("runner", json!(format!("loom-cli {}", env!("CARGO_PKG_VERSION")))),
        ("command", json!(command)),
        ("pipeline", json!({"path": ppath.to_string_lossy(), "sha256": hex(&sha2::Sha256::digest(&ptext)), "copy": "pipeline.toml"})),
        ("git", git_info(root)),
        ("platform", json!(plan.ctx.platform.id)),
        ("profile", json!(plan.ctx.profile.id)),
        ("select", json!(plan.select)),
        ("preset", json!(plan.request.preset)),
        ("enable", json!(plan.request.enable)),
        ("disable", json!(plan.request.disable)),
        ("from", json!(plan.request.from)),
        ("inputs", json!(plan.request.inputs.iter().map(|(k, v)| (k.clone(), resolve(v).to_string_lossy().into_owned())).collect::<IndexMap<_, _>>())),
        ("set", json!(plan.request.sets)),
        ("control", json!(plan.request.controls)),
        ("preview", json!(plan.request.preview)),
    ] {
        record.insert(k.into(), v);
    }
    let save = |record: &mut Map<String, J>, recs: &[Map<String, J>]| {
        record.insert("nodes".into(), J::Array(recs.iter().cloned().map(J::Object).collect()));
        write_json(&rj, &J::Object(record.clone()))
    };
    save(&mut record, &recs)?;

    for n in &plan.nodes {
        // a link left from sharing: replaced below, never written through
        let here = run_dir.join(&n.id);
        if (n.job.is_some() || n.shared.is_some()) && here.is_symlink() {
            crate::sys::unlink_dir(&here)?;
        }
        if let Some(sh) = &n.shared {
            let all = resolve(run_dir.parent().unwrap_or(run_dir));
            let to = sh.dir.strip_prefix(&all).map(|p| Path::new("..").join(p)).unwrap_or(sh.dir.clone());
            crate::sys::link_dir(&to, &here)?;
        }
    }
    let mut outcome = Outcome { state: "ok", msg: None };
    for (i, n) in plan.nodes.iter().enumerate() {
        let Some(job) = &n.job else {
            if echo {
                println!("--- {}", n.skipped());
            }
            continue;
        };
        recs[i].insert("state".into(), json!("running"));
        save(&mut record, &recs)?;
        if echo {
            print_job(job);
        }
        match execute(job, cancel, echo) {
            Ok(()) => {
                recs[i].insert("state".into(), json!("ok"));
            }
            Err(Stopped { state, msg }) => {
                recs[i].insert("state".into(), json!(state));
                for r in recs.iter_mut() {
                    if r.get("state") == Some(&json!("pending")) {
                        r.insert("state".into(), json!("not_run"));
                    }
                }
                outcome = Outcome { state, msg: Some(msg) };
                save(&mut record, &recs)?;
                break;
            }
        }
        save(&mut record, &recs)?;
    }
    record.insert("state".into(), json!(outcome.state));
    record.insert("finished".into(), json!(now_iso()));
    save(&mut record, &recs)?;
    Ok(outcome)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// For PVal maps in JSON (used by the GUI to show a plan).
pub fn params_json(p: &IndexMap<String, PVal>) -> J {
    json!(p)
}
