//! "Setup": what this machine has of what each module needs (loom_core::doctor, same as
//! `loom-cli doctor`), with the fix for whatever is missing.
use crate::style::{GRAY, GREEN, ORANGE, RED};
use crate::Shared;
use eframe::egui::{self, RichText};
use loom_core::doctor::Report;
use std::sync::{Arc, Mutex};

#[derive(Default)]
pub struct DoctorState {
    pub running: bool,
    pub report: Option<Report>,
    pub error: Option<String>,
}

pub type Doctor = Arc<Mutex<DoctorState>>;

/// Check in the background (imports in each runtime take a few seconds).
pub fn start(sh: &Shared) {
    let d = sh.doctor.clone();
    {
        let mut s = d.lock().unwrap();
        if s.running {
            return;
        }
        s.running = true;
    }
    let mods = sh.mods.clone();
    std::thread::spawn(move || {
        let r = loom_core::doctor::check(&mods, "auto", "auto");
        let mut s = d.lock().unwrap();
        s.running = false;
        match r {
            Ok(r) => {
                s.report = Some(r);
                s.error = None;
            }
            Err(e) => s.error = Some(e.0),
        }
    });
}

/// Label of the Setup tab: a count of modules not ready, ✓, or … while checking.
pub fn tab_label(sh: &Shared) -> RichText {
    let s = sh.doctor.lock().unwrap();
    match (&s.report, s.running) {
        (_, true) => RichText::new("Setup …"),
        (Some(r), _) if r.all_ok() => RichText::new("Setup ✔"),
        (Some(r), _) => RichText::new(format!("Setup ⚠ {}", r.modules.len() - r.ready() + usize::from(r.profile_error.is_some()))).color(ORANGE),
        (None, _) => RichText::new("Setup"),
    }
}

pub fn ui(ui: &mut egui::Ui, sh: &mut Shared) {
    let (running, report, error) = {
        let s = sh.doctor.lock().unwrap();
        (s.running, s.report.clone(), s.error.clone())
    };
    egui::CentralPanel::default().show(ui, |ui| {
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Setup");
                if ui.add_enabled(!running, egui::Button::new("⟳ Check again")).clicked() {
                    start(sh);
                }
                if running {
                    ui.spinner();
                    ui.label(RichText::new("checking tools and Python packages…").color(GRAY));
                }
            });
            ui.label("What each step needs on this machine. A step that is not ready can still be picked, but its run will fail.");
            ui.horizontal(|ui| {
                ui.label("First time? In a terminal, in the repo:");
                let (setup, more) = if cfg!(windows) {
                    ("powershell -ExecutionPolicy Bypass -File setup.ps1", "(add -Rig for sensor rigs)")
                } else {
                    ("./setup.sh", "(then ./setup.sh --3dgut and --ros for those parts)")
                };
                ui.code(setup);
                if ui.small_button("copy").clicked() {
                    ui.ctx().copy_text(setup.into());
                }
                ui.label(RichText::new(more).color(GRAY));
            });
            ui.add_space(6.0);
            if let Some(e) = error {
                ui.colored_label(RED, format!("Check failed: {e}"));
            }
            let Some(r) = report else {
                if !running {
                    ui.label("Not checked yet.");
                }
                return;
            };

            ui.label(RichText::new("GPU").strong());
            match (&r.profile, &r.profile_error) {
                (Some(p), _) => {
                    let mib = r.vram_mib.map(|v| format!(" ({:.0} GB, compute {})", v as f64 / 1024.0, r.arch.as_deref().unwrap_or("?"))).unwrap_or_default();
                    ui.label(
                        RichText::new(format!(
                            "✔ {}{mib}  ->  {p} ({})",
                            r.gpu.as_deref().filter(|g| !g.is_empty()).unwrap_or("CPU"),
                            r.profile_how.as_deref().unwrap_or("")
                        ))
                        .color(GREEN),
                    )
                }
                (_, Some(e)) => {
                    ui.label(RichText::new(format!("✖ {e}. Pick a GPU profile by hand in New run, or add one in modules/profiles/.")).color(ORANGE))
                }
                _ => ui.label(""),
            };
            ui.add_space(6.0);

            ui.label(RichText::new("Python environments").strong());
            egui::Grid::new("rt").striped(true).show(ui, |ui| {
                for (rt, i) in &r.runtimes {
                    ui.label(if i.error.is_some() { RichText::new("✖").color(RED) } else { RichText::new("✔").color(GREEN) });
                    ui.label(RichText::new(rt).strong());
                    ui.label(RichText::new(i.python.as_deref().unwrap_or("-")).monospace());
                    ui.label(i.error.clone().map(|e| RichText::new(e).color(RED)).unwrap_or_default());
                    ui.end_row();
                }
            });
            ui.label(RichText::new("Paths come from config/runtimes.toml and the platform module; set yours in config/local.toml.").color(GRAY).small());
            ui.add_space(6.0);

            ui.label(RichText::new(format!("Steps: {} of {} ready", r.ready(), r.modules.len())).strong());
            let mut cat = String::new();
            for (id, m) in &r.modules {
                let c = id.split('.').next().unwrap_or_default();
                if c != cat {
                    cat = c.to_string();
                    ui.add_space(4.0);
                    ui.label(RichText::new(format!("{cat}/")).color(GRAY));
                }
                let name = sh.mods.map.get(id).map(|m| m.name.clone()).unwrap_or_default();
                ui.horizontal(|ui| {
                    if m.ok {
                        ui.label(RichText::new("✔").color(GREEN));
                    } else {
                        ui.label(RichText::new("✖").color(RED));
                    }
                    ui.label(RichText::new(id).strong());
                    ui.label(RichText::new(name).color(GRAY));
                });
                if !m.ok {
                    ui.indent(id, |ui| {
                        for x in &m.missing {
                            ui.label(RichText::new(format!("missing: {x}")).color(ORANGE));
                        }
                        if !m.hint.is_empty() {
                            ui.label(format!("fix: {}", m.hint));
                        }
                    });
                }
            }
        });
    });
}
