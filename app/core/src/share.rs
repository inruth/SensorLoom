//! Sharing finished steps between runs. A step gets a key from everything that decides its result:
//! module and entry, params, the code in the module's folder and `lib/`, its external inputs and
//! the keys of the steps before it. A new run links a finished step with the same key instead of
//! running it again, so runs that differ only in the trainer share poses, map, views and hold-out
//! split, and are scored on the very same photos. Training and scoring always run.
use crate::manifest::{load_toml, Modules};
use crate::plan::{Plan, Shared};
use crate::runs;
use crate::util::resolve;
use crate::{bail_cfg, Result};
use indexmap::IndexMap;
use serde_json::{json, Value as J};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

/// Module categories that run every time, with everything after them.
const ALWAYS_RUN: [&str; 2] = ["trainers", "eval"];
/// Files up to this size are compared by content, larger ones by size and time.
const READ_MAX: u64 = 4 << 20;

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    v.sort();
    for p in v {
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n != "__pycache__") {
                files(&p, out);
            }
        } else {
            out.push(p);
        }
    }
}

fn file_mark(p: &Path) -> String {
    let Ok(m) = p.metadata() else { return "missing".into() };
    if m.len() <= READ_MAX {
        if let Ok(b) = std::fs::read(p) {
            return format!("{:x?}", Sha256::digest(&b).as_slice());
        }
    }
    let t = m.modified().ok().and_then(|t| t.duration_since(UNIX_EPOCH).ok()).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{} bytes at {t}", m.len())
}

/// Content of the code files in a folder.
fn code_mark(dir: &Path) -> J {
    let mut v = Vec::new();
    files(dir, &mut v);
    json!(v.iter().map(|p| (p.strip_prefix(dir).unwrap_or(p).display().to_string(), file_mark(p))).collect::<Vec<_>>())
}

/// An external input: its path and what is there now. A rig file also counts its mask pictures.
fn input_mark(path: &Path) -> J {
    let mut v = vec![path.to_path_buf()];
    if path.is_dir() {
        v.clear();
        files(path, &mut v);
    } else if path.extension().is_some_and(|x| x == "toml") {
        let sensors = load_toml(path).ok().and_then(|t| t.get("sensor").and_then(|s| s.as_array()).cloned()).unwrap_or_default();
        for m in sensors.iter().filter_map(|s| s.get("mask")).filter_map(|m| m.as_str()) {
            v.push(path.parent().unwrap_or(path).join(m));
        }
    }
    json!([path.display().to_string(), v.iter().map(|p| (p.display().to_string(), file_mark(p))).collect::<Vec<_>>()])
}

/// The key of every node; `None` for steps that always run and for everything after them.
fn keys(plan: &Plan, mods: &Modules) -> IndexMap<String, String> {
    let base = resolve(&plan.run_dir);
    let before = runs::detail(&plan.run_dir);
    let lib = code_mark(&mods.root.join("lib"));
    let (mut marks, mut out): (IndexMap<String, J>, IndexMap<String, String>) = Default::default();
    'node: for n in &plan.nodes {
        let Some(job) = &n.job else {
            // skipped by --from: its files, and so its key, are the ones already in the folder
            let old = before.as_ref().and_then(|d| d.nodes.iter().find(|(r, _)| r["id"] == json!(n.id))).and_then(|(r, _)| r["key"].as_str());
            if let (Some(k), true) = (old, n.state == "reused") {
                out.insert(n.id.clone(), k.to_string());
            }
            continue;
        };
        let Some(m) = mods.map.get(&n.module) else { continue };
        if ALWAYS_RUN.contains(&m.category.as_str()) {
            continue;
        }
        let mut inputs = IndexMap::new();
        for (name, p) in &job.inputs {
            let p = Path::new(p);
            let mark = match p.strip_prefix(&base) {
                Ok(inside) => {
                    let id = inside.components().next().map(|c| c.as_os_str().to_string_lossy().into_owned()).unwrap_or_default();
                    let Some(k) = out.get(&id) else { continue 'node };
                    json!([k, inside.display().to_string()])
                }
                Err(_) => marks.entry(p.display().to_string()).or_insert_with(|| input_mark(p)).clone(),
            };
            inputs.insert(name.clone(), mark);
        }
        let k = json!({
            "module": n.module, "entry": n.entry, "params": job.params, "cmd": job.cmd, "code": code_mark(&m.dir), "lib": lib,
            "platform": plan.ctx.platform.id, "profile": plan.ctx.profile.id, "inputs": inputs,
        });
        out.insert(n.id.clone(), Sha256::digest(k.to_string().as_bytes()).iter().map(|b| format!("{b:02x}")).collect());
    }
    out
}

/// Runs whose folder links to `<run_dir>/<node>`.
fn users(plan: &Plan, node: &str) -> Vec<String> {
    let me = resolve(plan.run_dir.join(node));
    let Some(all) = plan.run_dir.parent() else { return vec![] };
    let dirs = std::fs::read_dir(all).into_iter().flatten().flatten().map(|e| e.path()).filter(|d| *d != plan.run_dir);
    dirs.filter(|d| d.join(node).is_symlink() && resolve(d.join(node)) == me)
        .map(|d| d.file_name().unwrap_or_default().to_string_lossy().into_owned())
        .collect()
}

/// Give every step its key and, unless `fresh` or a `--from` rerun, link finished steps of earlier runs.
pub fn share(plan: &mut Plan, mods: &Modules) -> Result<()> {
    let keys = keys(plan, mods);
    for n in &mut plan.nodes {
        n.key = keys.get(&n.id).cloned();
    }
    // rerunning a step in place would change the files under runs that link to it
    for n in plan.nodes.iter().filter(|n| n.job.is_some()) {
        let dir = plan.run_dir.join(&n.id);
        if dir.is_dir() && !dir.is_symlink() {
            let u = users(plan, &n.id);
            if !u.is_empty() {
                bail_cfg!("step {} of this run is also used by {}: start a run with a new name instead", n.id, u.join(", "));
            }
        }
    }
    if plan.request.fresh || plan.request.from.is_some() {
        return Ok(());
    }
    let mut done: IndexMap<String, (String, PathBuf)> = IndexMap::new();
    for r in runs::list(&mods.root).into_iter().filter(|r| r.dir != plan.run_dir) {
        let Some(d) = runs::detail(&r.dir) else { continue };
        for (n, st) in &d.nodes {
            let finished = matches!(n["state"].as_str(), Some("ok" | "reused")) && st.as_ref().is_some_and(|s| s["state"] == json!("ok"));
            if let (true, Some(k), Some(id)) = (finished, n["key"].as_str(), n["id"].as_str()) {
                done.entry(k.to_string()).or_insert_with(|| (r.name.clone(), resolve(r.dir.join(id))));
            }
        }
    }
    for n in &mut plan.nodes {
        let Some((run, dir)) = n.key.as_ref().and_then(|k| done.get(k)) else { continue };
        let here = plan.run_dir.join(&n.id);
        let Some(job) = &n.job else { continue };
        let whole = job.entry.outputs.values().all(|o| o.optional || dir.join(&o.path).exists());
        if whole && (here.is_symlink() || !here.exists()) {
            n.shared = Some(Shared { run: run.clone(), dir: dir.clone(), job: Box::new(job.clone()) });
            n.job = None;
            n.state = "reused".into();
        }
    }
    Ok(())
}
