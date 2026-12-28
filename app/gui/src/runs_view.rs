//! "Runs": every run in data/out, live node states/progress/metrics, logs, stop, resume.
use crate::style::{self, state_text, GRAY, GREEN, ORANGE, RED};
use crate::{rel, Shared};
use eframe::egui::{self, RichText};
use indexmap::IndexMap;
use loom_core::plan::Request;
use loom_core::problem::{self, Problem};
use loom_core::runs::{self, RunDetail, RunSummary};
use serde_json::Value as J;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime};

pub struct RunsView {
    runs: Vec<RunSummary>,
    last_list: Option<Instant>,
    selected: Option<PathBuf>,
    detail: Option<RunDetail>,
    last_detail: Option<Instant>,
    /// why the selected run failed, if it did; read again with the detail
    problem: Option<Problem>,
    /// "node/entry" or "runner"
    log_sel: Option<String>,
    /// follow the running node until the user picks a log
    log_auto: bool,
    log_text: String,
    last_log: Option<Instant>,
    /// size and modification time of the log file last read: re-read only when they change
    log_stamp: Option<(PathBuf, u64, SystemTime)>,
    /// the selected run's splats and meshes, rebuilt with the detail
    results: Vec<Made>,
    results_dirty: bool,
    confirm_stop: bool,
    filter: String,
    /// runners started from here (resume); handed to NewRun for exit reporting
    pub started: Vec<(String, std::process::Child, PathBuf)>,
    /// Compare mode: runs ticked in the list, side by side in the main panel
    compare_mode: bool,
    compare: Vec<PathBuf>,
    compare_cache: Vec<(RunDetail, IndexMap<String, f64>)>,
    last_compare: Option<Instant>,
    pictures: Pictures,
}

/// A splat or mesh a run made.
#[derive(Clone)]
struct Made {
    node: String,
    /// type of the output: splat_ply, splat_sog or mesh_glb
    kind: String,
    path: PathBuf,
    mb: f64,
}

/// What the viewer gets for `m`: the file itself first, then what it was converted from, then its counterpart in the same run,
/// so the page can show them together. The counterpart of a splat is the mesh, of a mesh the small .sog or else the last .ply.
fn with_counterpart(m: &Made, all: &[Made]) -> Vec<PathBuf> {
    let last = |kind: &str| all.iter().rfind(|o| o.kind == kind);
    let other = if m.kind == "mesh_glb" { last("splat_sog").or_else(|| last("splat_ply")) } else { last("mesh_glb") };
    std::iter::once(m.path.clone()).chain(crate::viewer::source(&m.path)).chain(other.map(|o| o.path.clone())).collect()
}

impl Default for RunsView {
    fn default() -> Self {
        RunsView {
            runs: vec![],
            last_list: None,
            selected: None,
            detail: None,
            last_detail: None,
            problem: None,
            log_sel: None,
            log_auto: true,
            log_text: String::new(),
            last_log: None,
            log_stamp: None,
            results: vec![],
            results_dirty: true,
            confirm_stop: false,
            filter: String::new(),
            started: vec![],
            compare_mode: false,
            compare: vec![],
            compare_cache: vec![],
            last_compare: None,
            pictures: Pictures::default(),
        }
    }
}

/// How often to look again: quickly while something runs, slowly otherwise (a run started from a
/// terminal still shows up within a few seconds).
const LIVE: Duration = Duration::from_millis(500);
const IDLE: Duration = Duration::from_secs(5);

fn due(t: &Option<Instant>, every: Duration) -> bool {
    t.map(|t| t.elapsed() >= every).unwrap_or(true)
}

fn s<'a>(v: &'a J, k: &str) -> &'a str {
    v.get(k).and_then(J::as_str).unwrap_or("")
}

fn short(id: &str) -> &str {
    id.split_once('.').map(|x| x.1).unwrap_or(id)
}

fn fmt_secs(x: f64) -> String {
    let x = x.max(0.0) as u64;
    if x >= 3600 {
        format!("{}h{:02}m", x / 3600, (x % 3600) / 60)
    } else if x >= 60 {
        format!("{}m{:02}s", x / 60, x % 60)
    } else {
        format!("{x}s")
    }
}

fn elapsed_since(iso: &str) -> Option<f64> {
    let t = chrono::DateTime::parse_from_rfc3339(iso).ok()?;
    Some((chrono::Local::now().fixed_offset() - t).num_milliseconds() as f64 / 1000.0)
}

/// Compare: one held-out photo next to every run's render of it.
#[derive(Default)]
struct Pictures {
    pick: usize,
    /// what is shown or being read: the files, and their textures once there
    files: Vec<PathBuf>,
    textures: Vec<Option<egui::TextureHandle>>,
    reading: Option<std::sync::mpsc::Receiver<Vec<Option<egui::ColorImage>>>>,
}

/// Longest side of the pictures in Compare.
const PICTURE_MAX: u32 = 1200;

impl Pictures {
    fn ui(&mut self, ui: &mut egui::Ui, runs: &[(RunDetail, IndexMap<String, f64>)]) {
        let sets: Vec<(&str, runs::HeldOut)> = runs.iter().filter_map(|(d, _)| Some((s(&d.record, "name"), runs::held_out(d)?))).collect();
        let Some((_, first)) = sets.first() else { return };
        // photos every run has, in the first run's order
        let names: Vec<&String> = first.views.keys().filter(|n| sets.iter().all(|(_, h)| h.views.contains_key(*n))).collect();
        ui.label(RichText::new("Held-out pictures").strong());
        if names.is_empty() {
            ui.label(RichText::new("These runs share no held-out photo.").weak());
            return;
        }
        self.pick = self.pick.min(names.len() - 1);
        ui.horizontal(|ui| {
            if ui.button("◀").clicked() {
                self.pick = (self.pick + names.len() - 1) % names.len();
            }
            if ui.button("▶").clicked() {
                self.pick = (self.pick + 1) % names.len();
            }
            // the photo the runs disagree on most
            let spread = |n: &str| {
                let v: Vec<f64> = sets.iter().map(|(_, h)| h.views[n]).collect();
                v.iter().copied().fold(f64::MIN, f64::max) - v.iter().copied().fold(f64::MAX, f64::min)
            };
            if sets.len() > 1 && ui.button("Biggest difference").on_hover_text("The photo whose PSNR differs most between these runs").clicked() {
                self.pick = (0..names.len()).max_by(|a, b| spread(names[*a]).total_cmp(&spread(names[*b]))).unwrap_or(0);
            }
            ui.label(format!("{} of {}", self.pick + 1, names.len()));
            ui.label(RichText::new(names[self.pick]).monospace().weak());
        });
        let name = names[self.pick].as_str();
        let mut files = vec![first.photo(name)];
        files.extend(sets.iter().map(|(_, h)| h.render(name)));
        if files != self.files {
            self.files = files.clone();
            self.textures.clear();
            let (tx, rx) = std::sync::mpsc::channel();
            let ctx = ui.ctx().clone();
            std::thread::spawn(move || {
                let read = |p: &PathBuf| {
                    let i = image::open(p).ok()?;
                    let i = if i.width().max(i.height()) > PICTURE_MAX { i.thumbnail(PICTURE_MAX, PICTURE_MAX) } else { i }.to_rgb8();
                    Some(egui::ColorImage::from_rgb([i.width() as usize, i.height() as usize], i.as_raw()))
                };
                let _ = tx.send(files.iter().map(read).collect());
                ctx.request_repaint();
            });
            self.reading = Some(rx);
        }
        if let Some(images) = self.reading.as_ref().and_then(|rx| rx.try_recv().ok()) {
            self.reading = None;
            self.textures = images.into_iter().map(|i| i.map(|i| ui.ctx().load_texture("held-out", i, Default::default()))).collect();
        }
        let labels: Vec<(String, Option<f64>)> =
            std::iter::once(("photo".to_string(), None)).chain(sets.iter().map(|(n, h)| (n.to_string(), Some(h.views[name])))).collect();
        let per_row = labels.len().min(3);
        let w = (ui.available_width() / per_row as f32 - 12.0).clamp(220.0, 600.0);
        for (r, row) in labels.chunks(per_row).enumerate() {
            ui.horizontal_top(|ui| {
                for (c, (label, psnr)) in row.iter().enumerate() {
                    let k = r * per_row + c;
                    ui.vertical(|ui| {
                        ui.set_width(w);
                        ui.label(RichText::new(psnr.map_or(label.clone(), |p| format!("{label}   {p:.2} dB"))).strong());
                        match self.textures.get(k) {
                            Some(Some(t)) => {
                                let size = t.size_vec2();
                                ui.add(egui::Image::new(t).fit_to_exact_size(egui::vec2(w, w * size.y / size.x)));
                            }
                            Some(None) => {
                                ui.label(RichText::new("file not found").color(ORANGE)).on_hover_text(self.files[k].display().to_string());
                            }
                            None => {
                                ui.label(RichText::new("reading…").weak());
                            }
                        }
                    });
                }
            });
        }
    }
}

/// "quality=draft  size=small  quick preview": the simple controls a run was made with.
fn controls_text(rec: &J) -> String {
    let chosen = rec.get("control").and_then(J::as_object).into_iter().flatten().map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or("")));
    let preview = (rec.get("preview") == Some(&J::Bool(true))).then(|| "quick preview".to_string());
    chosen.chain(preview).collect::<Vec<_>>().join("  ")
}

/// Point a request made from an old run at this folder's files (runs::moved), and say what changed.
/// The second text names files found by their name only, which can be other recordings.
pub fn follow_moved(root: &Path, req: &mut Request) -> (Option<String>, Option<String>) {
    let (mut changed, mut unsure) = (vec![], vec![]);
    let mut follow = |old: &str| {
        let (p, sure) = runs::moved(root, old)?;
        let new = rel(root, &p);
        changed.push(new.clone());
        if !sure {
            unsure.push(format!("{old} is gone. {new} has the same name, but may be another recording"));
        }
        Some((p, new))
    };
    if !req.pipeline.exists() {
        if let Some((p, _)) = follow(&req.pipeline.to_string_lossy()) {
            req.pipeline = p;
        }
    }
    for v in req.inputs.values_mut() {
        if let Some((_, new)) = follow(v) {
            *v = new;
        }
    }
    (
        (!changed.is_empty()).then(|| format!("moved since that run, now using {}", changed.join(", "))),
        (!unsure.is_empty()).then(|| format!("{}: press Load into New run and check it there", unsure.join("; "))),
    )
}

/// Rebuild the request of a recorded run (for resume / load into the form).
pub fn request_from_record(root: &Path, rec: &J, exact_profile: bool) -> Request {
    let p = s(rec.get("pipeline").unwrap_or(&J::Null), "path");
    let pipeline = if Path::new(p).is_absolute() { PathBuf::from(p) } else { root.join(p) };
    let map = |k: &str| -> indexmap::IndexMap<String, String> {
        rec.get(k).and_then(J::as_object).map(|m| m.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or("").to_string())).collect()).unwrap_or_default()
    };
    let list =
        |k: &str| -> Vec<String> { rec.get(k).and_then(J::as_array).map(|a| a.iter().filter_map(J::as_str).map(str::to_string).collect()).unwrap_or_default() };
    let sel = map("select");
    Request {
        pipeline,
        inputs: map("inputs"),
        platform: Some(short(s(rec, "platform")).to_string()).filter(|x| !x.is_empty()),
        profile: Some(short(if exact_profile { s(rec, "profile") } else { sel.get("profiles").map(String::as_str).unwrap_or(s(rec, "profile")) }).to_string()),
        select: sel.iter().filter(|(k, _)| *k != "platform" && *k != "profiles").map(|(k, v)| (k.clone(), short(v).to_string())).collect(),
        sets: list("set"),
        enable: list("enable"),
        // records from before `disable`: what did not run then stays off
        disable: match rec.get("disable") {
            Some(_) => list("disable"),
            None => rec
                .get("nodes")
                .and_then(J::as_array)
                .map(|a| a.iter().filter(|n| s(n, "state") == "disabled").map(|n| s(n, "id").to_string()).collect())
                .unwrap_or_default(),
        },
        preset: rec.get("preset").and_then(J::as_str).map(str::to_string),
        name: Some(s(rec, "name").to_string()),
        from: None,
        fresh: false,
        controls: map("control"),
        preview: rec.get("preview") == Some(&J::Bool(true)),
    }
}

impl RunsView {
    pub fn select(&mut self, dir: PathBuf) {
        self.selected = Some(dir);
        self.detail = None;
        self.problem = None;
        self.last_detail = None;
        self.last_list = None;
        self.log_sel = None;
        self.log_auto = true;
        self.log_text.clear();
        self.log_stamp = None;
        self.results_dirty = true;
        self.confirm_stop = false;
    }

    /// Is any listed run still running? Then the tab refreshes (and repaints) often.
    pub fn live(&self) -> bool {
        self.runs.iter().any(|r| r.state == "running") || self.detail.as_ref().is_some_and(|d| d.state == "running")
    }

    /// Open Compare with these run folders ticked (loom-studio --compare ...).
    pub fn start_compare(&mut self, dirs: Vec<PathBuf>) {
        self.compare_mode = true;
        self.compare = dirs;
        self.last_compare = None;
    }

    fn refresh(&mut self, root: &Path, mods: &loom_core::Modules) {
        let every = if self.live() { LIVE } else { IDLE };
        if due(&self.last_list, every.max(Duration::from_secs(1))) {
            self.runs = runs::list(root);
            self.last_list = Some(Instant::now());
            if self.selected.is_none() {
                self.selected = self.runs.first().map(|r| r.dir.clone());
            }
        }
        if due(&self.last_detail, every) {
            self.detail = self.selected.as_ref().and_then(|d| runs::detail(d));
            self.last_detail = Some(Instant::now());
            self.results_dirty = true;
            self.problem = self.detail.as_ref().and_then(|d| problem::explain(mods, d));
            // default log: the running node, else the one that failed, else the last node that ran
            if self.log_sel.is_none() || self.log_auto {
                if let Some(d) = &self.detail {
                    let pick = d
                        .nodes
                        .iter()
                        .find(|(n, _)| s(n, "state") == "running")
                        .or_else(|| d.nodes.iter().find(|(n, _)| s(n, "state") == "failed"))
                        .or_else(|| d.nodes.iter().rev().find(|(_, st)| st.is_some()));
                    let new = pick.map(|(n, _)| format!("{}/{}", s(n, "out"), s(n, "entry")));
                    if new != self.log_sel {
                        self.log_sel = new;
                        self.last_log = None;
                    }
                }
            }
        }
        if self.compare_mode && due(&self.last_compare, every.max(Duration::from_secs(2))) {
            self.last_compare = Some(Instant::now());
            self.compare_cache = self
                .compare
                .iter()
                .filter_map(|d| runs::detail(d))
                .map(|d| {
                    let m = runs::metrics(&d);
                    (d, m)
                })
                .collect();
        }
        if due(&self.last_log, LIVE) {
            self.last_log = Some(Instant::now());
            let path = match (&self.selected, &self.log_sel) {
                (Some(dir), Some(sel)) => Some(if sel == "runner" { dir.join("runner.log") } else { dir.join(format!("{sel}.log")) }),
                _ => None,
            };
            // a stat is cheap; reading 256 KB and laying it out again is not
            let stamp = path.as_ref().and_then(|p| {
                let m = p.metadata().ok()?;
                Some((p.clone(), m.len(), m.modified().ok()?))
            });
            if stamp.is_none() || stamp != self.log_stamp {
                self.log_text = path.as_ref().map(|p| runs::tail(p, 256 * 1024)).unwrap_or_default();
                self.log_stamp = stamp;
            }
        }
    }

    /// Returns a request when the user wants to load a run's settings into the New run form.
    pub fn ui(&mut self, root_ui: &mut egui::Ui, sh: &mut Shared) -> Option<Request> {
        self.refresh(&sh.root, &sh.mods);
        let mut load = None;
        egui::Panel::left("runlist").resizable(true).default_size(330.0).show(root_ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Runs");
                ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("filter").desired_width(110.0));
                if ui.selectable_label(self.compare_mode, "⇆ Compare").on_hover_text("Tick runs to see their scores side by side").clicked() {
                    self.compare_mode = !self.compare_mode;
                    if self.compare_mode && self.compare.is_empty() {
                        self.compare.extend(self.selected.clone());
                    }
                    self.last_compare = None;
                }
            });
            ui.separator();
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                if self.runs.is_empty() {
                    ui.label(RichText::new("No runs yet (data/out/*/run.json).").weak());
                }
                let mut clicked = None;
                for r in &self.runs {
                    if !self.filter.is_empty() && !r.name.contains(&self.filter) {
                        continue;
                    }
                    let sel = self.selected.as_ref() == Some(&r.dir);
                    let resp = ui
                        .horizontal(|ui| {
                            if self.compare_mode {
                                let mut on = self.compare.contains(&r.dir);
                                if ui.checkbox(&mut on, "").changed() {
                                    if on {
                                        self.compare.push(r.dir.clone())
                                    } else {
                                        self.compare.retain(|d| d != &r.dir)
                                    }
                                    self.last_compare = None;
                                }
                            }
                            ui.selectable_label(sel, RichText::new(&r.name).color(style::state_color(&r.state)))
                        })
                        .inner;
                    let stem = Path::new(&r.pipeline).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
                    ui.label(
                        RichText::new(format!("   {}  ·  {}  ·  {}", r.state, stem, r.started.get(..16).unwrap_or(&r.started).replace('T', " ")))
                            .small()
                            .weak(),
                    );
                    if resp.clicked() {
                        clicked = Some(r.dir.clone());
                    }
                }
                if let Some(d) = clicked {
                    self.select(d);
                }
            });
        });
        egui::CentralPanel::default().show(root_ui, |ui| {
            if self.compare_mode {
                self.compare_ui(ui);
                return;
            }
            let Some(d) = self.detail.clone() else {
                ui.label(RichText::new("Select a run.").weak());
                return;
            };
            load = self.detail_ui(ui, sh, &d);
        });
        load
    }

    /// Compare mode: the ticked runs' settings and headline scores side by side (best in green),
    /// a plain-language reading of their diagnostics, and every other metric folded away.
    fn compare_ui(&mut self, ui: &mut egui::Ui) {
        ui.heading("Compare runs").on_hover_text("Tick runs in the list; switch on Diagnostics in New run for the training-view and beside-the-path rows");
        if self.compare_cache.is_empty() {
            ui.label(RichText::new("No runs ticked. Tick runs in the list.").weak());
            return;
        }
        let runs = &self.compare_cache;
        let names: Vec<&str> = runs.iter().map(|(d, _)| s(&d.record, "name")).collect();
        let mismatch = runs::mismatch(&runs.iter().map(|(d, _)| d).collect::<Vec<_>>());
        for n in &mismatch.notes {
            ui.colored_label(ORANGE, format!("⚠ {n}"));
        }
        egui::ScrollArea::both().auto_shrink([false, false]).show(ui, |ui| {
            egui::Grid::new("compare").num_columns(runs.len() + 1).striped(true).spacing([18.0, 4.0]).show(ui, |ui| {
                ui.label("");
                for (d, _) in runs {
                    ui.label(RichText::new(s(&d.record, "name")).strong().color(style::state_color(&d.state)));
                }
                ui.end_row();
                let setting = |ui: &mut egui::Ui, label: &str, f: &dyn Fn(&J) -> String| {
                    ui.label(RichText::new(label).weak());
                    for (d, _) in runs {
                        ui.label(f(&d.record));
                    }
                    ui.end_row();
                };
                setting(ui, "pipeline", &|r| {
                    Path::new(s(r.get("pipeline").unwrap_or(&J::Null), "path")).file_stem().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default()
                });
                setting(ui, "trainer", &|r| short(r.pointer("/select/trainers").and_then(J::as_str).unwrap_or("")).to_string());
                setting(ui, "steps on / off", &|r| {
                    let list = |k: &str, sign: &str| {
                        r.get(k).and_then(J::as_array).into_iter().flatten().filter_map(J::as_str).map(|x| format!("{sign}{x}")).collect::<Vec<_>>()
                    };
                    [list("enable", "+"), list("disable", "−")].concat().join(" ")
                });
                setting(ui, "result", &controls_text);
                setting(ui, "set", &|r| {
                    r.get("set").and_then(J::as_array).map(|a| a.iter().filter_map(J::as_str).collect::<Vec<_>>().join(" ")).unwrap_or_default()
                });
                setting(ui, "started", &|r| s(r, "started").get(..16).unwrap_or("").replace('T', " "));
                let mut keys: Vec<&String> = vec![];
                for k in runs.iter().filter_map(|(d, _)| d.record.get("inputs")?.as_object()).flat_map(|m| m.keys()) {
                    if !keys.contains(&k) {
                        keys.push(k);
                    }
                }
                for k in keys {
                    setting(ui, k, &|r| r["inputs"][k.as_str()].as_str().and_then(|p| p.rsplit('/').next()).unwrap_or("–").to_string());
                }
                let mut group = "";
                for (g, label, key, better) in runs::HEADLINE {
                    let vals: Vec<Option<f64>> = runs.iter().map(|(_, m)| m.get(*key).copied()).collect();
                    if vals.iter().all(Option::is_none) {
                        continue;
                    }
                    if *g != group {
                        group = g;
                        ui.label(RichText::new(*g).strong());
                        ui.end_row();
                    }
                    let best = match better {
                        runs::Better::Higher => vals.iter().flatten().copied().reduce(f64::max),
                        runs::Better::Lower => vals.iter().flatten().copied().reduce(f64::min),
                        runs::Better::Neither => None,
                    }
                    .filter(|_| vals.iter().flatten().count() > 1 && !(mismatch.scores && key.starts_with("eval.")));
                    ui.label(format!("   {label}")).on_hover_text(*key);
                    for v in &vals {
                        match v {
                            Some(x) => {
                                let t = RichText::new(fmt_metric(key, *x)).monospace();
                                ui.label(if Some(*x) == best { t.color(GREEN).strong() } else { t });
                            }
                            None => {
                                ui.label(RichText::new("–").color(GRAY));
                            }
                        }
                    }
                    ui.end_row();
                }
            });
            ui.add_space(8.0);
            let notes: Vec<(&str, Vec<String>)> = runs.iter().zip(&names).map(|((_, m), n)| (*n, runs::diagnosis(m))).filter(|(_, d)| !d.is_empty()).collect();
            if !notes.is_empty() {
                ui.label(RichText::new("Reading").strong());
                for (n, ds) in notes {
                    for d in ds {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new(n).strong());
                            ui.label(d);
                        });
                    }
                }
            }
            ui.add_space(8.0);
            self.pictures.ui(ui, runs);
            ui.add_space(8.0);
            egui::CollapsingHeader::new("All metrics").default_open(false).show(ui, |ui| {
                let mut keys: Vec<&String> = vec![];
                for (_, m) in runs {
                    for k in m.keys() {
                        if !keys.contains(&k) {
                            keys.push(k);
                        }
                    }
                }
                egui::Grid::new("allmetrics").num_columns(runs.len() + 1).striped(true).spacing([18.0, 2.0]).show(ui, |ui| {
                    ui.label("");
                    for n in &names {
                        ui.label(RichText::new(*n).strong());
                    }
                    ui.end_row();
                    for k in keys {
                        ui.label(RichText::new(k.as_str()).monospace().weak());
                        for (_, m) in runs {
                            ui.label(m.get(k).map(|x| fmt_metric(k, *x)).unwrap_or_else(|| "–".into()));
                        }
                        ui.end_row();
                    }
                });
            });
        });
    }

    /// Run again from `node` in the same run folder.
    fn resume(&mut self, sh: &mut Shared, d: &RunDetail, node: &str) {
        let name = s(&d.record, "name");
        let mut req = request_from_record(&sh.root, &d.record, true);
        req.from = Some(node.to_string());
        let (moved, unsure) = follow_moved(&sh.root, &mut req);
        if let Some(e) = unsure {
            return sh.error(e);
        }
        let moved = moved.map(|m| format!("; {m}")).unwrap_or_default();
        match crate::new_run::spawn_runner(&sh.root, &req, &d.dir) {
            Ok(child) => {
                sh.note(format!("resuming {name} from {node}{moved}"));
                self.started.push((name.to_string(), child, d.dir.join("runner.log")));
                self.last_detail = None;
                self.problem = None;
                self.log_sel = None;
                self.log_auto = true;
            }
            Err(e) => sh.error(e),
        }
    }

    /// The run a quick preview was for, with the same settings.
    fn full_version(&mut self, sh: &mut Shared, d: &RunDetail) {
        let mut req = request_from_record(&sh.root, &d.record, true);
        let name = s(&d.record, "name");
        let (name, dir) = crate::new_run::free_name(&sh.root, name.split(crate::new_run::PREVIEW).next().filter(|n| !n.is_empty()).unwrap_or(name));
        req.name = Some(name.clone());
        req.preview = false;
        let (moved, unsure) = follow_moved(&sh.root, &mut req);
        if let Some(e) = unsure {
            return sh.error(e);
        }
        let moved = moved.map(|m| format!("; {m}")).unwrap_or_default();
        match crate::new_run::spawn_runner(&sh.root, &req, &dir) {
            Ok(child) => {
                sh.note(format!("started {name}{moved}"));
                self.started.push((name, child, dir.join("runner.log")));
                self.select(dir);
            }
            Err(e) => sh.error(e),
        }
    }

    /// What went wrong, what to try, and the buttons for it.
    fn problem_ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared, d: &RunDetail, p: &Problem) {
        egui::Frame::group(ui.style()).stroke(egui::Stroke::new(1.0, style::state_color(&d.state))).show(ui, |ui| {
            // what is in view: a long row above can make the panel wider than the window
            let seen = ui.clip_rect().right() - ui.cursor().left() - 14.0;
            ui.set_width(ui.available_width().min(seen).max(200.0));
            ui.label(RichText::new(&p.title).size(17.0).strong());
            ui.label(&p.why);
            if !p.error.is_empty() {
                let short: String = p.error.chars().take(300).collect();
                ui.label(RichText::new(short).monospace().color(GRAY)).on_hover_text("The program's own message; the full log is below");
            }
            for f in &p.fixes {
                ui.label(format!("  •  {f}"));
            }
            ui.horizontal(|ui| {
                if let Some(n) = &p.node {
                    if ui.button("↻ Try again").on_hover_text(format!("Continues this run from {n}; the finished steps are kept")).clicked() {
                        self.resume(sh, d, n);
                    }
                }
                if p.setup && ui.button("Open Setup").clicked() {
                    sh.want_setup = true;
                }
                if ui.button("Send report…").on_hover_text("Shows you the report first").clicked() {
                    sh.report = Some(crate::report::Dialog::for_problem(p));
                }
            });
        });
    }

    fn detail_ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared, d: &RunDetail) -> Option<Request> {
        let rec = &d.record;
        let mut load = None;
        ui.horizontal(|ui| {
            ui.heading(s(rec, "name"));
            ui.label(state_text(&d.state).size(18.0));
            if d.state == "interrupted" {
                ui.label(RichText::new("(runner process is gone)").color(ORANGE));
            }
        });
        let started = s(rec, "started");
        let finished = rec.get("finished").and_then(J::as_str);
        let dur = match finished {
            Some(f) => match (chrono::DateTime::parse_from_rfc3339(started), chrono::DateTime::parse_from_rfc3339(f)) {
                (Ok(a), Ok(b)) => fmt_secs((b - a).num_seconds() as f64),
                _ => String::new(),
            },
            None => elapsed_since(started).map(fmt_secs).unwrap_or_default(),
        };
        let git = rec.get("git").cloned().unwrap_or(J::Null);
        let commit = s(&git, "commit");
        egui::Grid::new("runinfo").num_columns(2).spacing([12.0, 2.0]).show(ui, |ui| {
            let mut row = |k: &str, v: String| {
                ui.label(RichText::new(k).weak());
                ui.label(v);
                ui.end_row();
            };
            row("pipeline", s(rec.get("pipeline").unwrap_or(&J::Null), "path").to_string());
            row("platform / profile", format!("{} / {}   {}", short(s(rec, "platform")), short(s(rec, "profile")), s(rec, "gpu")));
            let sel: Vec<String> = rec
                .get("select")
                .and_then(J::as_object)
                .map(|m| m.iter().filter(|(k, _)| *k != "platform" && *k != "profiles").map(|(k, v)| format!("{k}={}", v.as_str().unwrap_or(""))).collect())
                .unwrap_or_default();
            if !sel.is_empty() {
                row("modules", sel.join("  "));
            }
            let inputs: Vec<String> = rec
                .get("inputs")
                .and_then(J::as_object)
                .map(|m| m.iter().map(|(k, v)| format!("{k}={}", rel(&sh.root, Path::new(v.as_str().unwrap_or(""))))).collect())
                .unwrap_or_default();
            row("inputs", inputs.join("\n"));
            if let Some(p) = rec.get("preset").and_then(J::as_str) {
                row("preset", p.to_string());
            }
            let sets: Vec<&str> = rec.get("set").and_then(J::as_array).map(|a| a.iter().filter_map(J::as_str).collect()).unwrap_or_default();
            if !sets.is_empty() {
                row("set", sets.join("  "));
            }
            let controls = controls_text(rec);
            if !controls.is_empty() {
                row("result", controls);
            }
            if let Some(f) = rec.get("from").and_then(J::as_str) {
                row("resumed from", f.to_string());
            }
            row(
                "git",
                format!(
                    "{} {}{}",
                    s(&git, "branch"),
                    commit.get(..8).unwrap_or(commit),
                    if git.get("dirty") == Some(&J::Bool(true)) { " (uncommitted changes)" } else { "" }
                ),
            );
            row("time", format!("{}  to  {}   ({dur})", started.replace('T', " "), finished.unwrap_or("…").replace('T', " ")));
            row(
                "runner",
                format!("{} pid {} on {}", s(rec, "runner").if_empty("loom"), rec.get("pid").map(|p| p.to_string()).unwrap_or_default(), s(rec, "host")),
            );
        });
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let live = d.state == "running"
                || d.nodes.iter().any(|(_, st)| st.as_ref().map(|st| s(st, "state") == "running").unwrap_or(false) && d.state != "cancelled");
            if live {
                if !self.confirm_stop {
                    if ui.button(RichText::new("■ Stop").color(RED)).on_hover_text("SIGTERM to the runner; it stops the running step's process group").clicked()
                    {
                        self.confirm_stop = true;
                    }
                } else {
                    ui.label(RichText::new("Stop this run? The running step loses its partial output.").color(ORANGE));
                    if ui.button(RichText::new("Yes, stop").color(RED)).clicked() {
                        match runs::stop(d) {
                            Ok(m) => sh.note(m),
                            Err(m) => sh.error(m),
                        }
                        self.confirm_stop = false;
                    }
                    if ui.button("No").clicked() {
                        self.confirm_stop = false;
                    }
                }
            }
            if !live {
                ui.menu_button("↻ Resume from…", |ui| {
                    for (n, _) in &d.nodes {
                        let st = s(n, "state");
                        if st == "disabled" {
                            continue;
                        }
                        if ui.button(format!("{}  ({st})", s(n, "id"))).clicked() {
                            self.resume(sh, d, s(n, "id"));
                            ui.close();
                        }
                    }
                })
                .response
                .on_hover_text("Rerun from the chosen node in the same run folder; earlier nodes' files are reused.");
            }
            if ui.button("⎘ Load into New run").on_hover_text("Same pipeline, inputs, modules, preset and edits, new run name").clicked() {
                let mut req = request_from_record(&sh.root, rec, false);
                req.name = None;
                load = Some(req);
            }
            if ui.button("📂 Open folder").clicked() {
                let _ = loom_core::sys::open(&d.dir);
            }
        });

        if let Some(p) = self.problem.clone() {
            ui.add_space(4.0);
            self.problem_ui(ui, sh, d, &p);
            if sh.report.is_none() && std::env::var_os("LOOM_STUDIO_REPORT").is_some() {
                sh.report = Some(crate::report::Dialog::for_problem(&p));
            }
        }

        if rec.get("preview") == Some(&J::Bool(true)) && matches!(d.state.as_str(), "ok" | "running") {
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Quick preview").strong().color(style::BLUE))
                    .on_hover_text("Trained only briefly on small pictures: look at the shape and what is missing, not at sharpness.");
                if d.state == "ok"
                    && ui
                        .button(RichText::new("▶ Make the full version").strong())
                        .on_hover_text("Starts a run with the same settings and full training. It uses this run's files for the steps before training, so keep this run's folder.")
                        .clicked()
                {
                    self.full_version(sh, d);
                }
            });
        }

        // the splats and meshes this run made (outputs of type splat_ply, splat_sog and mesh_glb), newest step last;
        // looked up again only when the detail was re-read
        if self.results_dirty {
            self.results_dirty = false;
            self.results = d
                .nodes
                .iter()
                .filter(|(n, _)| matches!(s(n, "state"), "ok" | "reused"))
                .flat_map(|(n, _)| {
                    let out = d.dir.join(s(n, "out"));
                    sh.mods
                        .map
                        .get(s(n, "module"))
                        .and_then(|m| m.entries.get(s(n, "entry")))
                        .map(|e| {
                            e.outputs
                                .values()
                                .filter(|o| matches!(o.kind.as_str(), "splat_ply" | "splat_sog" | "mesh_glb"))
                                .map(|o| (o.kind.clone(), out.join(&o.path)))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default()
                        .into_iter()
                        .filter(|(_, p)| p.is_file())
                        .map(|(kind, path)| {
                            let mb = path.metadata().map(|m| m.len() as f64 / 1e6).unwrap_or(0.0);
                            Made { node: s(n, "id").to_string(), kind, path, mb }
                        })
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        let results = self.results.clone();
        if !results.is_empty() {
            ui.add_space(4.0);
            egui::Grid::new("results").num_columns(5).spacing([10.0, 4.0]).show(ui, |ui| {
                for m in &results {
                    let p = &m.path;
                    let what = match m.kind.as_str() {
                        "splat_sog" => "web splat (.sog)",
                        "mesh_glb" => "mesh (.glb)",
                        _ => "splat (.ply)",
                    };
                    ui.label(RichText::new(format!("{what} from {}", m.node)).strong());
                    ui.label(RichText::new(format!("{}  ({:.0} MB)", rel(&sh.root, p), m.mb)).monospace().weak());
                    if ui
                        .button("Open in viewer")
                        .on_hover_text("Shows this file in your browser with the app's own viewer. Works without internet; nothing leaves this computer. The page can also show the mesh or splat of the same run with it, and the file it was converted from.")
                        .clicked()
                    {
                        match crate::viewer::open_viewer(&with_counterpart(m, &results)) {
                            Ok(()) => sh.note(format!("opening {} in your browser", rel(&sh.root, p))),
                            Err(e) => sh.error(e),
                        }
                    }
                    if m.kind == "mesh_glb" {
                        ui.label(""); // SuperSplat shows no meshes
                    } else if ui
                        .button("Open in SuperSplat")
                        .on_hover_text("Opens the SuperSplat web viewer and editor in your browser with this file (served from this computer only). If the browser blocks it, use Show file and drag the file into the page.")
                        .clicked()
                    {
                        match crate::viewer::open_in_supersplat(p) {
                            Ok(()) => sh.note(format!("opening {} in SuperSplat ({})", rel(&sh.root, p), crate::viewer::EDITOR)),
                            Err(e) => sh.error(e),
                        }
                    }
                    ui.horizontal(|ui| {
                        if ui.button("Show file").clicked() {
                            crate::viewer::show_in_folder(p);
                        }
                        if ui.small_button("copy path").clicked() {
                            ui.ctx().copy_text(p.display().to_string());
                            sh.note("path copied");
                        }
                    });
                    ui.end_row();
                }
            });
        }
        ui.separator();

        // nodes
        egui::Grid::new("nodes").num_columns(7).striped(true).spacing([12.0, 6.0]).show(ui, |ui| {
            for h in ["", "node", "module", "stage", "progress", "time", "results"] {
                ui.label(RichText::new(h).weak());
            }
            ui.end_row();
            for (n, st) in &d.nodes {
                let state = s(n, "state");
                let key = format!("{}/{}", s(n, "out"), s(n, "entry"));
                let from = s(n, "reused_from");
                if from.is_empty() {
                    ui.label(state_text(state));
                } else {
                    ui.label(state_text(state)).on_hover_text(format!("Same settings and inputs as in {from}, so its files are used. Keep that run's folder."));
                }
                let sel = self.log_sel.as_deref() == Some(key.as_str());
                if ui.selectable_label(sel, RichText::new(s(n, "id")).strong()).on_hover_text("show its log").clicked() {
                    self.log_sel = Some(key.clone());
                    self.log_auto = false;
                    self.last_log = None;
                }
                ui.label(RichText::new(format!("{}:{}", s(n, "module"), s(n, "entry"))).monospace());
                let st = st.as_ref().filter(|_| state != "disabled");
                match st {
                    Some(st) => {
                        ui.label(s(st, "stage"));
                        let p = st.get("progress").filter(|p| !p.is_null());
                        let frac = p.and_then(|p| p.get("fraction")).and_then(J::as_f64);
                        if state == "running" || frac.is_some() {
                            let mut bar = match frac {
                                Some(f) => egui::ProgressBar::new(f as f32).show_percentage(),
                                None => egui::ProgressBar::new(0.0).animate(state == "running"),
                            };
                            if let Some(p) = p {
                                let label = p.get("label").and_then(J::as_str).map(|l| format!(" {l}")).unwrap_or_default();
                                bar = bar.text(format!("{}/{}{label}  {:.0}%", p["done"], p["total"], frac.unwrap_or(0.0) * 100.0));
                            }
                            ui.add(bar.desired_width(220.0));
                        } else {
                            ui.label("");
                        }
                        let secs = st.get("seconds").and_then(J::as_f64).or_else(|| (state == "running").then(|| elapsed_since(s(st, "started"))).flatten());
                        ui.label(secs.map(fmt_secs).unwrap_or_default());
                        let mut res: Vec<String> =
                            st.get("metrics").and_then(J::as_object).map(|m| m.iter().map(|(k, v)| format!("{k}={v}")).collect()).unwrap_or_default();
                        if let Some(e) = st.get("error").and_then(J::as_str) {
                            res.push(format!("[{e}]"));
                        }
                        ui.label(RichText::new(res.join("  ")).color(if st.get("error").is_some_and(|e| !e.is_null()) {
                            RED
                        } else {
                            ui.visuals().text_color()
                        }));
                    }
                    None => {
                        for _ in 0..4 {
                            ui.label("");
                        }
                    }
                }
                ui.end_row();
            }
        });
        for (n, st) in &d.nodes {
            for w in st.iter().flat_map(|s| runs::warnings(s)).filter(|_| s(n, "state") != "disabled") {
                ui.add_space(4.0);
                // the table above can be wider than the window: wrap at what is visible
                let width = (ui.clip_rect().right() - ui.cursor().left() - 12.0).max(200.0);
                ui.scope(|ui| {
                    ui.set_max_width(width);
                    ui.add(egui::Label::new(RichText::new(format!("⚠ {}: {w}", s(n, "id"))).color(ORANGE)).wrap());
                });
            }
        }

        // log
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new("Log").strong());
            if let Some(sel) = &self.log_sel {
                ui.label(RichText::new(if sel == "runner" { "runner.log".to_string() } else { format!("{sel}.log") }).monospace().weak());
            }
            if d.dir.join("runner.log").exists() && ui.small_button("runner.log").on_hover_text("output of the runner itself (GUI-started runs)").clicked() {
                self.log_sel = Some("runner".into());
                self.log_auto = false;
                self.last_log = None;
            }
        });
        let text = self.log_text.as_str();
        egui::ScrollArea::vertical().id_salt(("log", &self.log_sel)).stick_to_bottom(true).auto_shrink([false, false]).show(ui, |ui| {
            if text.is_empty() {
                ui.label(RichText::new("(empty)").color(GRAY));
            } else {
                ui.add(egui::TextEdit::multiline(&mut &*text).code_editor().desired_width(f32::INFINITY));
            }
        });
        load
    }
}

/// Metric value for display: shares as %, counts with thousands separators, scores to 2-3 decimals.
fn fmt_metric(key: &str, x: f64) -> String {
    let k = key.rsplit('.').next().unwrap_or(key);
    if k.ends_with("_frac") || k.ends_with("ghost") || k.ends_with("ratio") {
        format!("{:.1} %", x * 100.0)
    } else if x.fract() == 0.0 && x.abs() >= 1000.0 {
        let s = format!("{}", x as i64);
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i) % 3 == 0 && c != '-' {
                out.push(',');
            }
            out.push(c);
        }
        out
    } else if k.contains("ssim") || k.contains("lpips") || k.ends_with("sharp") {
        format!("{x:.3}")
    } else if x.fract() == 0.0 {
        format!("{x}")
    } else {
        format!("{x:.2}")
    }
}

trait IfEmpty {
    fn if_empty<'a>(&'a self, d: &'a str) -> &'a str;
}

impl IfEmpty for str {
    fn if_empty<'a>(&'a self, d: &'a str) -> &'a str {
        if self.is_empty() {
            d
        } else {
            self
        }
    }
}
