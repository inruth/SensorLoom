//! Reading runs back from disk: `data/out/*/run.json` + each node's status file.
use crate::util::{hostname, pid_alive};
use serde_json::Value as J;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::SystemTime;

#[derive(Debug, Clone)]
pub struct RunSummary {
    pub dir: PathBuf,
    pub name: String,
    /// run.json state, or "interrupted" if it says running but the runner is gone
    pub state: String,
    pub started: String,
    pub pipeline: String,
    pub mtime: SystemTime,
}

#[derive(Debug, Clone)]
pub struct RunDetail {
    pub dir: PathBuf,
    pub record: J,
    pub state: String,
    /// per node: (record entry, status.json if present)
    pub nodes: Vec<(J, Option<J>)>,
}

fn read_json(p: &Path) -> Option<J> {
    serde_json::from_str(&std::fs::read_to_string(p).ok()?).ok()
}

/// `running` in the file but the runner process is gone (on this host) -> `interrupted`.
pub fn effective_state(record: &J) -> String {
    let state = record.get("state").and_then(J::as_str).unwrap_or("?").to_string();
    if state == "running" && record.get("host").and_then(J::as_str) == Some(hostname().as_str()) {
        if let Some(pid) = record.get("pid").and_then(J::as_i64) {
            if !pid_alive(pid) {
                return "interrupted".into();
            }
        }
    }
    state
}

/// All runs with a run.json, newest first.
pub fn list(root: &Path) -> Vec<RunSummary> {
    let mut v = Vec::new();
    let Ok(d) = std::fs::read_dir(root.join("data/out")) else { return v };
    for e in d.flatten() {
        let rj = e.path().join("run.json");
        let Ok(meta) = std::fs::metadata(&rj) else { continue };
        let Some(rec) = read_json(&rj) else { continue };
        v.push(RunSummary {
            dir: e.path(),
            name: rec.get("name").and_then(J::as_str).unwrap_or_default().to_string(),
            state: effective_state(&rec),
            started: rec.get("started").and_then(J::as_str).unwrap_or_default().to_string(),
            pipeline: rec.pointer("/pipeline/path").and_then(J::as_str).unwrap_or_default().to_string(),
            mtime: meta.modified().unwrap_or(SystemTime::UNIX_EPOCH),
        });
    }
    v.sort_by(|a, b| b.started.cmp(&a.started).then(b.mtime.cmp(&a.mtime)));
    v
}

pub fn detail(dir: &Path) -> Option<RunDetail> {
    let record = read_json(&dir.join("run.json"))?;
    let nodes = record
        .get("nodes")
        .and_then(J::as_array)
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|n| {
            let st = n.get("status").and_then(J::as_str).and_then(|s| read_json(&dir.join(s)));
            (n, st)
        })
        .collect();
    Some(RunDetail { dir: dir.to_path_buf(), state: effective_state(&record), record, nodes })
}

/// Last `max_bytes` of a text file, starting at a line boundary.
pub fn tail(path: &Path, max_bytes: u64) -> String {
    let Ok(mut f) = std::fs::File::open(path) else { return String::new() };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let start = len.saturating_sub(max_bytes);
    let _ = f.seek(SeekFrom::Start(start));
    let mut buf = Vec::new();
    let _ = f.read_to_end(&mut buf);
    let s = String::from_utf8_lossy(&buf).into_owned();
    if start > 0 {
        s.split_once('\n').map(|(_, r)| r.to_string()).unwrap_or(s)
    } else {
        s
    }
}

/// Names and sizes of the files at `p`.
fn contents(p: &Path) -> Vec<(PathBuf, u64)> {
    fn walk(base: &Path, p: &Path, out: &mut Vec<(PathBuf, u64)>) {
        if p.is_dir() {
            for e in std::fs::read_dir(p).into_iter().flatten().flatten() {
                walk(base, &e.path(), out);
            }
        } else if let Ok(m) = p.metadata() {
            out.push((p.strip_prefix(base).unwrap_or(p).to_path_buf(), m.len()));
        }
    }
    let mut v = Vec::new();
    walk(p, p, &mut v);
    v.sort();
    v
}

/// Where a file an old run used is in this folder now, when this folder was moved or the recording
/// was copied into `data/in` since; `None` when the recorded path is still the one to use, or
/// nothing like it is here. The flag is false when only the name is the same: it can be another
/// recording, so the user has to look first.
pub fn moved(root: &Path, old: &str) -> Option<(PathBuf, bool)> {
    let p = Path::new(old);
    if old.is_empty() || !p.is_absolute() && !old.contains('\\') && root.join(p).exists() || p.starts_with(root) && p.exists() {
        return None;
    }
    // the same place inside this folder: .../data/in/x, .../local/rigs/x (either kind of slash:
    // runs can come from the other system)
    let parts: Vec<&str> = old.split(['/', '\\']).filter(|x| !x.is_empty()).collect();
    let inside = (0..parts.len())
        .rev()
        .filter(|i| matches!(parts[*i], "data" | "local" | "rigs" | "pipelines") && i + 1 < parts.len())
        .map(|i| parts[i..].iter().collect::<PathBuf>())
        .map(|x| (root.join(x), true));
    let name = parts.last()?;
    let beside = ["data/in", "local/rigs", "local/pipelines"].map(|d| (root.join(d).join(name), false));
    let (found, sure) = inside.chain(beside).find(|x| x.0.exists())?;
    // still where it was: only the very same recording in this folder is used instead
    if p.exists() {
        return (contents(p) == contents(&found)).then_some((found, true));
    }
    Some((found, sure))
}

/// Stop a run: SIGTERM to its runner (which stops the entry group cleanly). If the runner is
/// gone but an entry still runs, SIGTERM that entry's process group directly.
pub fn stop(detail: &RunDetail) -> Result<String, String> {
    let pid = detail.record.get("pid").and_then(J::as_i64).unwrap_or(0);
    if detail.state == "running" && pid_alive(pid) {
        crate::sys::stop_runner(pid, &detail.dir);
        return Ok(format!("asked runner {pid} to stop"));
    }
    for (_, st) in &detail.nodes {
        if let Some(st) = st {
            if st.get("state").and_then(J::as_str) == Some("running") {
                if let Some(epid) = st.get("pid").and_then(J::as_i64) {
                    if pid_alive(epid) {
                        crate::sys::stop_group(epid);
                        return Ok(format!("runner gone; asked step {epid} to stop"));
                    }
                }
            }
        }
    }
    Err("nothing running".into())
}

/// What a step said about its own result although it went on (`@loom warn`).
pub fn warnings(status: &J) -> Vec<&str> {
    status.get("warnings").and_then(J::as_array).map(|a| a.iter().filter_map(J::as_str).collect()).unwrap_or_default()
}

/// Every numeric metric of a run, keyed `node.metric`, in node order (from the nodes' status files).
pub fn metrics(d: &RunDetail) -> indexmap::IndexMap<String, f64> {
    let mut m = indexmap::IndexMap::new();
    for (n, st) in &d.nodes {
        let id = n.get("id").and_then(J::as_str).unwrap_or("?");
        if let Some(o) = st.as_ref().and_then(|s| s.get("metrics")).and_then(J::as_object) {
            for (k, v) in o {
                if let Some(x) = v.as_f64() {
                    m.insert(format!("{id}.{k}"), x);
                }
            }
        }
    }
    m
}

/// A finished scoring step's own files: (test photos folder, renders folder, per-view PSNR by image name).
#[derive(Debug, Clone, Default)]
pub struct HeldOut {
    pub photos: PathBuf,
    pub renders: PathBuf,
    /// image name relative to `photos` -> PSNR
    pub views: indexmap::IndexMap<String, f64>,
}

impl HeldOut {
    pub fn photo(&self, name: &str) -> PathBuf {
        self.photos.join(name)
    }
    pub fn render(&self, name: &str) -> PathBuf {
        self.renders.join(name).with_extension("png")
    }
}

/// What the run's `eval` node scored; None without one.
pub fn held_out(d: &RunDetail) -> Option<HeldOut> {
    let (n, _) = d.nodes.iter().find(|(n, st)| n["id"] == "eval" && st.as_ref().is_some_and(|s| s["state"] == "ok"))?;
    let rows = read_json(&d.dir.join("eval/per_view.json"))?;
    let views = rows.as_array()?.iter().filter_map(|r| Some((r["image"].as_str()?.to_string(), r["psnr"].as_f64()?))).collect();
    // recorded as absolute paths; a run folder that was moved still has them at the same place inside
    let inside = |k: &str| {
        let p = PathBuf::from(n["inputs"][k].as_str().unwrap_or(""));
        let mark = format!("/data/out/{}/", d.record["name"].as_str().unwrap_or(""));
        match p.to_string_lossy().split_once(&mark) {
            Some((_, rest)) if !p.exists() => d.dir.join(rest),
            _ => p,
        }
    };
    Some(HeldOut { photos: inside("test").join("images"), renders: inside("renders"), views })
}

fn eval_metric(d: &RunDetail, k: &str) -> Option<J> {
    let st = d.nodes.iter().find(|(n, _)| n["id"] == "eval")?.1.as_ref()?;
    st.get("metrics")?.get(k).cloned()
}

/// Why runs cannot be compared by their scores.
#[derive(Debug, Default, PartialEq)]
pub struct Mismatch {
    pub notes: Vec<String>,
    /// the held-out photos differ: no run is "best"
    pub scores: bool,
}

pub fn mismatch(runs: &[&RunDetail]) -> Mismatch {
    let mut out = Mismatch::default();
    if runs.len() < 2 {
        return out;
    }
    let name = |d: &RunDetail| d.record["name"].as_str().unwrap_or("?").to_string();
    let mut inputs: Vec<&String> = vec![];
    for k in runs.iter().filter_map(|d| d.record["inputs"].as_object()).flat_map(|m| m.keys()) {
        if !inputs.contains(&k) {
            inputs.push(k);
        }
    }
    for k in inputs {
        // by file name: the same recording may have been moved between runs
        let mut v: Vec<String> =
            runs.iter().map(|d| d.record["inputs"][k.as_str()].as_str().map_or("none", |p| p.rsplit('/').next().unwrap_or(p)).to_string()).collect();
        v.sort();
        v.dedup();
        if v.len() > 1 {
            out.notes.push(format!("Different {k}: {}.", v.join(", ")));
        }
    }
    let (scored, unscored): (Vec<&RunDetail>, Vec<&RunDetail>) = runs.iter().partition(|d| eval_metric(d, "psnr").is_some());
    if !unscored.is_empty() {
        let names: Vec<String> = unscored.iter().map(|d| name(d)).collect();
        out.notes.push(format!("No held-out scores: {}. Scoring was off or did not finish.", names.join(", ")));
    }
    let sets: Vec<Option<J>> = scored.iter().map(|d| eval_metric(d, "test_set")).collect();
    let differ = if sets.iter().all(Option::is_some) {
        sets.windows(2).any(|w| w[0] != w[1])
    } else {
        // runs from before the id was recorded: the names have to do
        let names: Vec<Vec<String>> = scored
            .iter()
            .map(|d| {
                let mut v: Vec<String> = held_out(d).map(|h| h.views.into_keys().collect()).unwrap_or_default();
                v.sort();
                v
            })
            .collect();
        names.windows(2).any(|w| w[0] != w[1])
    };
    if differ {
        out.scores = true;
        out.notes.push("These runs were scored on different held-out photos or masks, so their scores cannot be compared.".into());
    }
    let mut widths: Vec<i64> = scored.iter().filter_map(|d| eval_metric(d, "width")?.as_i64()).collect();
    widths.sort();
    widths.dedup();
    if widths.len() > 1 {
        let w: Vec<String> = widths.iter().map(|w| format!("{w} px")).collect();
        out.notes.push(format!("Scored at different image widths ({}): smaller pictures usually score higher.", w.join(", ")));
    }
    out
}

/// Which way a metric is better, for highlighting the best run.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Better {
    Higher,
    Lower,
    /// informational (counts, fractions to read, not to rank)
    Neither,
}

/// Rows of the run comparison: (group, label, `node.metric`, better). Rows no compared run has
/// are hidden, so this fits every pipeline that names its nodes eval / train / ...
pub const HEADLINE: &[(&str, &str, &str, Better)] = &[
    ("Held-out views", "photos", "eval.n", Better::Neither),
    ("Held-out views", "scored width (px)", "eval.width", Better::Neither),
    ("Held-out views", "PSNR", "eval.psnr", Better::Higher),
    ("Held-out views", "PSNR colour-corrected", "eval.psnr_cc", Better::Higher),
    ("Held-out views", "PSNR worst 5 %", "eval.psnr_p5", Better::Higher),
    ("Held-out views", "SSIM", "eval.ssim", Better::Higher),
    ("Held-out views", "LPIPS", "eval.lpips", Better::Lower),
    ("Fog beside the path", "picture hidden, one step aside", "fog.off", Better::Lower),
    ("Fog beside the path", "picture hidden, on the path", "fog.on", Better::Lower),
    ("Fog beside the path", "foggy positions", "fog.foggy", Better::Lower),
    ("Training views (Diagnostics)", "PSNR", "fiteval.psnr", Better::Higher),
    ("Training views (Diagnostics)", "PSNR colour-corrected", "fiteval.psnr_cc", Better::Higher),
    ("Beside the path (Diagnostics)", "PSNR colour-corrected", "offpath.off_psnr_cc", Better::Higher),
    ("Beside the path (Diagnostics)", "ghost share", "offpath.off_ghost", Better::Lower),
    ("Beside the path (Diagnostics)", "sharpness vs photo", "offpath.off_sharp", Better::Higher),
    ("Beside the path (Diagnostics)", "after cleanup: PSNR cc", "offpath.clean_off_psnr_cc", Better::Higher),
    ("Beside the path (Diagnostics)", "after cleanup: ghost share", "offpath.clean_off_ghost", Better::Lower),
    ("Beside the path (Diagnostics)", "on path, after cleanup: PSNR cc", "offpath.clean_on_psnr_cc", Better::Higher),
    ("Model", "Gaussians", "train.gaussians", Better::Neither),
    ("Model", "cleanup removed", "cleanup.removed_frac", Better::Neither),
    ("Data", "SfM images registered", "rigsfm.registered_frac", Better::Higher),
    ("Data", "map: moving voxels removed", "map.moving_frac", Better::Neither),
    ("Data", "views: moving-object mask", "export.moving_mask_frac", Better::Neither),
    ("Data", "panorama: rig mask", "rigmask.masked_frac", Better::Neither),
];

/// Plain-language reading of a run's diagnostics; empty without them.
/// - training-view PSNR vs held-out PSNR: a small gap with a low training score means the photos /
///   poses cap quality (data-limited); a large gap means too few viewpoints (coverage-limited).
/// - off-path score before / after cleanup: what the cleanup bought and cost.
pub fn diagnosis(m: &indexmap::IndexMap<String, f64>) -> Vec<String> {
    let mut out = vec![];
    if let (Some(fit), Some(held)) = (m.get("fiteval.psnr"), m.get("eval.psnr")) {
        let gap = fit - held;
        out.push(if gap >= 3.0 {
            format!("coverage-limited: training views {fit:.1} dB vs held-out {held:.1} dB (gap {gap:.1}); more viewpoints along and beside the path would help")
        } else if *fit < 30.0 {
            format!("data-limited: even its own training views only reach {fit:.1} dB (held-out {held:.1}, gap {gap:.1}); the photos or poses cap quality (blur, glare, things that move, rig parts in view)")
        } else {
            format!("fits its training views ({fit:.1} dB) and generalises (held-out {held:.1}, gap {gap:.1})")
        });
    }
    if let (Some(g0), Some(g1), Some(p0), Some(p1)) =
        (m.get("offpath.off_ghost"), m.get("offpath.clean_off_ghost"), m.get("offpath.off_psnr_cc"), m.get("offpath.clean_off_psnr_cc"))
    {
        let on = match (m.get("offpath.on_psnr_cc"), m.get("offpath.clean_on_psnr_cc")) {
            (Some(a), Some(b)) => format!(", on-path {:+.2} dB", b - a),
            _ => String::new(),
        };
        out.push(format!("cleanup: ghosts {:+.0} %, beside-path PSNR cc {:+.2} dB{on}", if *g0 > 0.0 { (g1 / g0 - 1.0) * 100.0 } else { 0.0 }, p1 - p0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(kv: &[(&str, f64)]) -> indexmap::IndexMap<String, f64> {
        kv.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    fn run(name: &str, bag: &str, metrics: J) -> RunDetail {
        let record = serde_json::json!({"name": name, "inputs": {"bag": bag}});
        let nodes = vec![(serde_json::json!({"id": "eval"}), Some(serde_json::json!({"state": "ok", "metrics": metrics})))];
        RunDetail { dir: PathBuf::from("/nonexistent"), record, state: "ok".into(), nodes }
    }

    #[test]
    fn mismatched_runs_are_named() {
        let ok = |set: &str, w: i64| serde_json::json!({"psnr": 25.0, "test_set": set, "width": w});
        let (a, b) = (run("a", "/x/walk", ok("set-1", 960)), run("b", "/moved/walk", ok("set-1", 960)));
        assert_eq!(mismatch(&[&a, &b]), Mismatch::default());
        assert_eq!(mismatch(&[&a]), Mismatch::default());
        let other = mismatch(&[&a, &run("c", "/x/stairs", ok("set-2", 1200))]);
        assert!(other.scores && other.notes.len() == 3, "{other:?}");
        assert!(other.notes[0].contains("stairs, walk") && other.notes[2].contains("960 px, 1200 px"), "{other:?}");
        let unscored = mismatch(&[&a, &run("d", "/x/walk", serde_json::json!({}))]);
        assert!(!unscored.scores && unscored.notes.len() == 1 && unscored.notes[0].contains(": d."), "{unscored:?}");
    }

    #[test]
    fn diagnosis_reads_the_gap() {
        assert!(diagnosis(&m(&[("fiteval.psnr", 28.4), ("eval.psnr", 27.0)]))[0].starts_with("data-limited"));
        assert!(diagnosis(&m(&[("fiteval.psnr", 33.0), ("eval.psnr", 27.0)]))[0].starts_with("coverage-limited"));
        assert!(diagnosis(&m(&[("fiteval.psnr", 31.0), ("eval.psnr", 30.0)]))[0].starts_with("fits"));
        assert!(diagnosis(&m(&[("eval.psnr", 27.0)])).is_empty());
        let c =
            diagnosis(&m(&[("offpath.off_ghost", 0.5), ("offpath.clean_off_ghost", 0.35), ("offpath.off_psnr_cc", 20.6), ("offpath.clean_off_psnr_cc", 20.4)]));
        assert_eq!(c, vec!["cleanup: ghosts -30 %, beside-path PSNR cc -0.20 dB".to_string()]);
    }

    #[test]
    fn finds_what_moved_with_the_folder() {
        let base = std::env::temp_dir().join(format!("loom-moved-{}", std::process::id()));
        let (root, other) = (base.join("new"), base.join("elsewhere"));
        let put = |p: PathBuf, text: &str| {
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        put(root.join("data/in/vr/a.zip"), "a");
        put(root.join("data/in/bag1/x.db3"), "same");
        put(root.join("local/rigs/r.toml"), "r");
        put(other.join("bag1/x.db3"), "same");
        let sure = |s: &str| moved(&root, s).map(|p| p.1);
        let at = |s: &str| moved(&root, s).map(|p| p.0.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/"));
        assert_eq!(at("/gone/app/data/in/vr/a.zip").as_deref(), Some("data/in/vr/a.zip"));
        assert_eq!(at(r"C:\Users\x\app\data\in\vr\a.zip").as_deref(), Some("data/in/vr/a.zip"));
        assert_eq!(at("/gone/app/local/rigs/r.toml").as_deref(), Some("local/rigs/r.toml"));
        assert_eq!(at("/gone/recordings/bag1").as_deref(), Some("data/in/bag1"), "copied into data/in");
        assert_eq!((sure("/gone/recordings/bag1"), sure("/gone/app/data/in/vr/a.zip")), (Some(false), Some(true)), "only the name, the same place");
        assert_eq!(at("/gone/data/in/other.zip"), None);
        assert_eq!(at("data/in/vr/a.zip"), None, "nothing to do");
        assert_eq!(at(&root.join("data/in/vr/a.zip").to_string_lossy()), None);
        let old = other.join("bag1").to_string_lossy().into_owned();
        assert_eq!(at(&old).as_deref(), Some("data/in/bag1"), "the same recording, here too");
        assert_eq!(sure(&old), Some(true));
        put(other.join("bag1/x.db3"), "another one");
        assert_eq!(at(&old), None, "only the name is the same");
        std::fs::remove_dir_all(&base).unwrap();
    }
}
