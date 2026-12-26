//! Sensorloom Studio: desktop front end for the module tree (docs/MODULES.md).
//!
//! - New run: pick From (recording) -> To (splat) -> Setup (camera / rig: a pipeline, maybe with a
//!   preset), inputs, platform/profile, trainer and other slots, reconstruction options,
//!   optional nodes and param overrides; the plan is resolved live (same code as the runner).
//! - Runs: every run in data/out with live stage/progress/metrics per node, logs, stop,
//!   resume from a node, load settings back into the form.
//! - A run that failed says why in plain words and offers a report of it (report.rs).
//! - Modules: browse categories, entries, params and the profile overrides that touch them.
//!
//! Runs are executed by `loom-cli` started as a detached process, so closing this window never
//! stops a run; this app only reads run.json / status.json and signals the runner to stop.
#![cfg_attr(windows, windows_subsystem = "windows")] // no console window next to the app

mod memory_view;
mod modules_view;
mod new_run;
mod pick;
mod report;
mod rigs_view;
mod runs_view;
mod setup_view;
mod style;
mod task;
mod update;
mod viewer;

use loom_core::{manifest, util, Modules};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

fn main() -> eframe::Result {
    report::catch_crashes();
    // loom-studio [--compare RUN_DIR...]: open Runs > Compare with these runs ticked
    let args: Vec<String> = std::env::args().skip(1).collect();
    let compare: Vec<PathBuf> = match args.first().map(String::as_str) {
        Some("--compare") => args[1..].iter().map(|a| util::resolve(a)).collect(),
        Some(a) => {
            eprintln!("usage: loom-studio [--compare RUN_DIR...]   (unknown argument {a})");
            std::process::exit(2);
        }
        None => vec![],
    };
    let cwd = std::env::current_dir().unwrap_or_default();
    let root = util::find_root(&cwd).or_else(|| std::env::current_exe().ok().and_then(|e| util::find_root(&e)));
    let opts = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Sensorloom Studio")
            .with_app_id("loom-studio")
            .with_inner_size([1400.0, 900.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Sensorloom Studio",
        opts,
        Box::new(move |cc| {
            style::apply(&cc.egui_ctx);
            let mut st = Studio::new(root);
            if let Some(sh) = &st.shared {
                let mut u = update::Updater::new(&sh.root);
                u.startup(&cc.egui_ctx);
                st.updater = Some(u);
            }
            if !compare.is_empty() {
                st.runs.start_compare(compare);
                st.tab = Tab::Runs;
            }
            match std::env::var("LOOM_STUDIO_TAB").as_deref() {
                Ok("new") => st.tab = Tab::NewRun,
                Ok("setup") => st.tab = Tab::Setup,
                Ok("runs") => st.tab = Tab::Runs,
                Ok("rigs") => st.tab = Tab::Rigs,
                Ok("addrig") => {
                    st.rigs.open_wizard();
                    st.tab = Tab::Rigs;
                }
                _ => {}
            }
            if let Ok(d) = std::env::var("LOOM_STUDIO_RUN") {
                st.runs.select(PathBuf::from(d));
                st.tab = Tab::Runs;
            }
            if let (Ok(b), Some(sh)) = (std::env::var("LOOM_STUDIO_RIG_BAG"), st.shared.as_ref()) {
                // the New custom rig wizard on this recording, already reading it
                st.rigs.start_with(&cc.egui_ctx, &sh.root, &b);
                st.tab = Tab::Rigs;
            }
            if let (Ok(d), Some(sh)) = (std::env::var("LOOM_STUDIO_LOAD"), st.shared.as_mut()) {
                // the New run form filled with a past run's settings, as "Load into New run" does
                let rec = std::fs::read_to_string(PathBuf::from(&d).join("run.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
                if let Some(rec) = rec {
                    let mut req = runs_view::request_from_record(&sh.root, &rec, false);
                    req.name = None;
                    st.new_run.load_request(sh, req);
                    st.tab = Tab::NewRun;
                }
            }
            Ok(Box::new(st))
        }),
    )
}

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    NewRun,
    Runs,
    Rigs,
    Modules,
    Setup,
}

pub struct Shared {
    pub root: PathBuf,
    pub mods: Modules,
    pub load_error: Option<String>,
    /// nvidia-smi line "<name>, <MiB>, <compute cap>" (util::gpu_query), filled by a background
    /// thread at startup
    pub gpu: Arc<Mutex<Option<String>>>,
    /// last choice of "Run on" in New run ("cuda" or "cpu"), kept between starts
    pub run_on: Option<String>,
    /// machine check (Setup tab), run in the background at startup
    pub doctor: setup_view::Doctor,
    /// the Send report window, while open
    pub report: Option<report::Dialog>,
    /// a view asks for the Setup tab
    pub want_setup: bool,
    /// one-line feedback shown in the top bar
    pub message: Option<(String, bool)>,
}

fn app_settings() -> PathBuf {
    loom_core::sys::config_dir().join("sensorloom/app.json")
}

fn load_run_on() -> Option<String> {
    let j: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(app_settings()).ok()?).ok()?;
    j.get("run_on")?.as_str().map(str::to_string)
}

impl Shared {
    pub fn remember_run_on(&mut self, device: &str) {
        self.run_on = Some(device.to_string());
        let p = app_settings();
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        if let Err(e) = util::write_json(&p, &serde_json::json!({ "run_on": device })) {
            self.error(format!("could not save the choice: {e}"));
        }
    }
    /// nvidia-smi has answered (or is not there)
    pub fn gpu_known(&self) -> bool {
        self.gpu.lock().unwrap().is_some()
    }
    /// There is a GPU, and CUDA 13 supports it.
    pub fn gpu_usable(&self) -> bool {
        let line = self.gpu_line();
        !line.is_empty() && !util::GpuInfo::parse(&line).too_old()
    }

    pub fn gpu_line(&self) -> String {
        self.gpu.lock().unwrap().clone().unwrap_or_default()
    }
    pub fn gpu_name(&self) -> String {
        util::GpuInfo::parse(&self.gpu_line()).name
    }
    pub fn note(&mut self, msg: impl Into<String>) {
        self.message = Some((msg.into(), false));
    }
    pub fn error(&mut self, msg: impl Into<String>) {
        self.message = Some((msg.into(), true));
    }
}

struct Studio {
    shared: Option<Shared>,
    tab: Tab,
    new_run: new_run::NewRun,
    runs: runs_view::RunsView,
    rigs: rigs_view::RigsView,
    updater: Option<update::Updater>,
    modules: modules_view::ModulesView,
    frames: u32,
    /// the first finished check may open Setup (once, only for a fresh repo)
    setup_shown: bool,
    /// the last start crashed (until reported or dismissed)
    crash: Option<report::Crash>,
}

impl Studio {
    /// LOOM_STUDIO_SCREENSHOT=<file.ppm>: write the window to a PPM after LOOM_STUDIO_SCREENSHOT_FRAME
    /// frames (default 20) and quit; LOOM_STUDIO_TAB=new|setup|runs|rigs|addrig picks the tab, LOOM_STUDIO_RUN=<run dir>
    /// opens that run, LOOM_STUDIO_LOAD=<run dir> fills New run with its settings,
    /// LOOM_STUDIO_RIG_BAG=<recording> opens New custom rig on it
    /// (LOOM_STUDIO_RIG_TEST: then save and test; LOOM_STUDIO_RIG_SHOW=<rig_check run>: show that test;
    /// LOOM_STUDIO_RIG_OPEN=guide,model: with the position guide / the sensor model form open;
    /// LOOM_STUDIO_RIG_SCROLL=<points>: scrolled down)
    /// LOOM_STUDIO_REPORT=1 opens Send report for the run shown, LOOM_STUDIO_CRASH=1 crashes the app
    /// (docs and checks without a desktop screenshot tool).
    fn screenshot(&mut self, ctx: &eframe::egui::Context) {
        use eframe::egui;
        let Ok(path) = std::env::var("LOOM_STUDIO_SCREENSHOT") else { return };
        self.frames += 1;
        if self.frames == std::env::var("LOOM_STUDIO_SCREENSHOT_FRAME").ok().and_then(|f| f.parse().ok()).unwrap_or(20) {
            ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot(Default::default()));
        }
        let shot = ctx.input(|i| i.events.iter().find_map(|e| if let egui::Event::Screenshot { image, .. } = e { Some(image.clone()) } else { None }));
        if let Some(img) = shot {
            let [w, h] = img.size;
            let mut buf = format!("P6\n{w} {h}\n255\n").into_bytes();
            for p in &img.pixels {
                buf.extend_from_slice(&[p.r(), p.g(), p.b()]);
            }
            let _ = std::fs::write(&path, buf);
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        } else {
            ctx.request_repaint();
        }
    }

    fn new(root: Option<PathBuf>) -> Studio {
        let shared = root.map(|root| {
            let _ = std::env::set_current_dir(&root); // relative paths behave as in the runner
            let (mods, load_error) = match Modules::load(&root) {
                Ok(m) => (m, None),
                Err(e) => (Modules { root: root.clone(), ..Default::default() }, Some(e.0)),
            };
            let gpu = Arc::new(Mutex::new(None));
            let g = gpu.clone();
            std::thread::spawn(move || *g.lock().unwrap() = Some(util::gpu_query()));
            Shared { root, mods, load_error, gpu, run_on: load_run_on(), doctor: Default::default(), report: None, want_setup: false, message: None }
        });
        let mut s = Studio {
            new_run: new_run::NewRun::default(),
            runs: runs_view::RunsView::default(),
            modules: modules_view::ModulesView::default(),
            rigs: rigs_view::RigsView::default(),
            updater: None,
            frames: 0,
            setup_shown: false,
            crash: report::Crash::load(),
            tab: Tab::NewRun,
            shared,
        };
        if let Some(sh) = &s.shared {
            setup_view::start(sh);
            s.new_run.init(sh);
            if !loom_core::runs::list(&sh.root).is_empty() {
                s.tab = Tab::Runs;
            }
        }
        s
    }

    fn reload(&mut self) {
        let Some(sh) = &mut self.shared else { return };
        match Modules::load(&sh.root) {
            Ok(m) => {
                sh.mods = m;
                sh.load_error = None;
                sh.note("modules and pipelines reloaded");
            }
            Err(e) => sh.load_error = Some(e.0),
        }
        self.new_run.init(sh);
        setup_view::start(sh);
    }
}

impl eframe::App for Studio {
    fn ui(&mut self, ui: &mut eframe::egui::Ui, _frame: &mut eframe::Frame) {
        use eframe::egui;
        let Some(_) = &self.shared else {
            egui::CentralPanel::default().show(ui, |ui| {
                ui.heading("Repo root not found");
                ui.label("Start loom-studio inside the Sensorloom folder, or set LOOM_ROOT.");
            });
            return;
        };
        assert!(std::env::var_os("LOOM_STUDIO_CRASH").is_none(), "crash asked for with LOOM_STUDIO_CRASH");
        let mut reload = false;
        egui::Panel::top("top").show(ui, |ui| {
            let sh = self.shared.as_mut().unwrap();
            ui.horizontal(|ui| {
                ui.heading("Sensorloom Studio");
                ui.separator();
                for (t, label) in [(Tab::NewRun, "New run"), (Tab::Runs, "Runs"), (Tab::Rigs, "Rigs"), (Tab::Modules, "Modules")] {
                    if ui.selectable_label(self.tab == t, egui::RichText::new(label).size(15.0)).clicked() {
                        self.tab = t;
                    }
                }
                if ui
                    .selectable_label(self.tab == Tab::Setup, setup_view::tab_label(sh).size(15.0))
                    .on_hover_text("What this machine has of what each step needs")
                    .clicked()
                {
                    self.tab = Tab::Setup;
                }
                ui.separator();
                if ui.button("⟳ Reload").on_hover_text("Re-read module.toml files, pipelines and presets").clicked() {
                    reload = true;
                }
                if let Some((m, is_err)) = sh.message.clone() {
                    ui.separator();
                    // as much as fits before the GPU's name on the right; all of it on hover
                    let color = if is_err { style::RED } else { style::GREEN };
                    let room = (ui.available_width() - 360.0).max(160.0);
                    let text = egui::WidgetText::from(egui::RichText::new(&m).color(color));
                    let width = text.clone().into_galley(ui, Some(egui::TextWrapMode::Extend), f32::INFINITY, egui::TextStyle::Body).size().x;
                    ui.add_sized([width.min(room), 18.0], egui::Label::new(text).truncate()).on_hover_text(&m);
                    if ui.small_button("dismiss").clicked() {
                        sh.message = None;
                    }
                }
                if let Some(u) = self.updater.as_mut() {
                    u.poll();
                    ui.separator();
                    u.top_bar(ui);
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let gpu = sh.gpu.lock().unwrap().clone().map(|l| util::GpuInfo::parse(&l).name);
                    let root = sh.root.display().to_string();
                    ui.label(
                        egui::RichText::new(format!(
                            "GPU: {}",
                            gpu.as_deref().map_or("detecting…", |g| if g.is_empty() { "none (runs on the CPU)" } else { g })
                        ))
                        .weak(),
                    )
                    .on_hover_ui(move |ui| {
                        // read on hover only: the runner updates the learned headroom
                        let m = loom_core::machine::Machine::load();
                        let (bram, bvram) = m.budget();
                        ui.label(egui::RichText::new("Machine profile").strong());
                        ui.label(format!("RAM {:.1} GB, swap {:.1} GB, OOM killer: {}", m.ram_mib as f64 / 1024.0, m.swap_mib as f64 / 1024.0, m.oom_killer));
                        ui.label(format!("VRAM {:.1} GB ({})", m.vram_mib as f64 / 1024.0, m.gpu));
                        ui.label(format!(
                            "Headroom kept free: RAM {:.0} %, VRAM {:.0} % (learned: {} RAM / {} VRAM failures)",
                            m.headroom_ram, m.headroom_vram, m.failures_ram, m.failures_vram
                        ));
                        ui.label(format!("A trainer may use now: RAM {:.1} GB, VRAM {:.1} GB", bram as f64 / 1024.0, bvram as f64 / 1024.0));
                        ui.label(egui::RichText::new(format!("{}  ·  repo {root}", m.path.display())).weak().small());
                    });
                });
            });
            if let Some(e) = &sh.load_error {
                ui.colored_label(style::RED, format!("Module tree error: {e}"));
            }
            if self.crash.as_ref().is_some_and(|c| !c.ui(ui, sh)) {
                self.crash = None;
            }
        });
        if reload {
            self.reload();
        }
        let sh = self.shared.as_mut().unwrap();
        if !self.setup_shown {
            let d = sh.doctor.lock().unwrap();
            if let Some(r) = &d.report {
                self.setup_shown = true;
                let fresh = loom_core::runs::list(&sh.root).is_empty();
                if fresh && setup_view::incomplete(r) && self.tab == Tab::NewRun && std::env::var("LOOM_STUDIO_TAB").is_err() {
                    self.tab = Tab::Setup;
                }
            }
        }
        match self.tab {
            Tab::NewRun => {
                if let Some(started) = self.new_run.ui(ui, sh) {
                    self.runs.select(started);
                    self.tab = Tab::Runs;
                }
            }
            Tab::Runs => {
                if let Some(req) = self.runs.ui(ui, sh) {
                    self.new_run.load_request(sh, req);
                    self.tab = Tab::NewRun;
                }
            }
            Tab::Rigs => {
                if let Some(req) = self.rigs.ui(ui, sh) {
                    self.new_run.load_request(sh, req);
                    self.tab = Tab::NewRun;
                }
            }
            Tab::Modules => self.modules.ui(ui, sh),
            Tab::Setup => {
                if let Some(u) = self.updater.as_mut() {
                    egui::Frame::new().inner_margin(egui::Margin { left: 8, right: 8, top: 6, bottom: 0 }).show(ui, |ui| u.section(ui));
                    ui.separator();
                }
                setup_view::ui(ui, sh);
            }
        }
        if let Some(bag) = self.new_run.want_add_rig.take() {
            self.rigs.open_wizard_for(&bag);
            self.tab = Tab::Rigs;
        }
        if std::mem::take(&mut sh.want_setup) {
            self.tab = Tab::Setup;
        }
        if let Some(mut r) = sh.report.take() {
            if r.ui(ui.ctx(), sh) {
                sh.report = Some(r);
            }
        }
        for (name, child, log) in self.runs.started.drain(..) {
            self.new_run.adopt(name, child, log);
        }
        self.new_run.reap(sh);
        let checking = sh.doctor.lock().unwrap().running;
        self.screenshot(ui.ctx());
        let busy = (self.tab == Tab::Runs && self.runs.live())
            || self.new_run.has_children()
            || checking
            || setup_view::installing()
            || self.rigs.busy()
            || self.updater.as_ref().is_some_and(|u| u.busy());
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(if busy { 500 } else { 2000 }));
    }
}

/// Repo-relative display of a path.
pub fn rel(root: &std::path::Path, p: &std::path::Path) -> String {
    p.strip_prefix(root).map(|x| x.display().to_string()).unwrap_or_else(|_| p.display().to_string())
}

pub fn presets(root: &std::path::Path) -> Vec<String> {
    manifest::list_presets(root)
}
