//! "Setup": what this machine has of what each module needs (loom_core::doctor, same as
//! `loom-cli doctor`), with the fix for whatever is missing.
use crate::style::{self, GRAY, GREEN, ORANGE, RED};
use crate::task::{self, Task};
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

/// "Install" in this tab: the setup script, running or finished, and which parts are ticked.
#[derive(Default)]
struct Install {
    task: Option<Task>,
    /// the last one: whether it succeeded, and its log
    done: Option<(bool, std::path::PathBuf)>,
    /// (option, ticked), made from what is installed when the first check is done
    parts: Vec<(&'static str, bool)>,
}

static INSTALL: Mutex<Install> = Mutex::new(Install { task: None, done: None, parts: vec![] });

/// Something that every installation needs is missing.
pub fn incomplete(r: &Report) -> bool {
    problems(r) > 0
}

pub fn installing() -> bool {
    INSTALL.lock().unwrap().task.is_some()
}

/// The parts of the setup script that are a choice: option, name, what it is for, its runtime, what
/// installing it costs.
fn parts() -> Vec<(&'static str, &'static str, &'static str, &'static str, &'static str)> {
    if cfg!(windows) {
        return vec![("-Rig", "Sensor rigs", "ROS recordings: LiDAR + cameras, or only a camera; ROS itself is not needed", "rig", "")];
    }
    vec![
        ("--rig", "Sensor rigs", "ROS recordings: LiDAR + cameras, or only a camera; ROS itself is not needed", "rig", ""),
        ("--3dgut", "NVIDIA 3DGUT", "a third trainer, for wide-angle lenses; NVIDIA GPU only", "grut", "some GB more, takes a while to install"),
    ]
}

/// ROS 2 itself: only people's own modules use it, and `setup.sh --ros` in a terminal adds it.
const ROS: &str = "ros";

/// A runtime that not every installation has.
fn optional(rt: &str) -> bool {
    rt == ROS || parts().iter().any(|p| p.3 == rt)
}

/// The optional runtime that this line of a check says is not there.
fn absent(missing: &str) -> Option<&str> {
    missing.split_once(" runtime: ").filter(|(rt, e)| optional(rt) && e.ends_with(" not found")).map(|x| x.0)
}

/// A step that only lacks a part nobody asked for: not a problem to report.
fn left_out(m: &loom_core::doctor::ModuleCheck) -> bool {
    !m.ok && !m.missing.is_empty() && m.missing.iter().all(|x| absent(x).is_some())
}

/// How many steps lack something that belongs to every installation.
fn problems(r: &Report) -> usize {
    r.modules.values().filter(|m| !m.ok && !left_out(m)).count() + usize::from(r.profile_error.is_some())
}

/// The command that installs what is missing and the ticked parts.
fn setup_command(root: &std::path::Path, ticked: &[&str]) -> std::process::Command {
    // the choice of the processor on a computer with a GPU stays; a remembered --ros, setup.sh keeps by itself
    let before = std::fs::read_to_string(root.join("config/setup-options")).unwrap_or_default();
    let keep = |o: &str| before.split_whitespace().any(|x| x == o);
    let mut c;
    if cfg!(windows) {
        c = loom_core::sys::quiet("powershell");
        c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(root.join("setup.ps1"));
        c.args(["-Cpu", "-SelfContained"].into_iter().filter(|o| keep(o)));
    } else {
        c = std::process::Command::new("bash");
        c.arg(root.join("setup.sh")).args(["--yes", "--no-desktop"]);
        c.args(["--cpu"].into_iter().filter(|o| keep(o)));
    }
    c.args(ticked).current_dir(root);
    c
}

fn install_ui(ui: &mut egui::Ui, sh: &mut Shared, report: Option<&Report>, checking: bool) {
    let mut s = INSTALL.lock().unwrap();
    if let Some(ok) = s.task.as_mut().and_then(|t| t.poll()) {
        let log = s.task.take().unwrap().log;
        s.done = Some((ok, log));
        s.parts.clear();
        start(sh);
    }
    let missing = report.is_some_and(|r| problems(r) > 0);
    if let Some(t) = &s.task {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new(task::step(&t.log).unwrap_or_else(|| "Starting…".into())).strong());
        });
        for l in task::tail(&t.log, 6) {
            ui.add(egui::Label::new(RichText::new(l).monospace().small().color(GRAY)).truncate());
        }
        ui.label(RichText::new("You can use the rest of the app meanwhile; keep it open until this is done.").color(GRAY));
        return;
    }
    let Some(r) = report else { return };
    let ready = |rt: &str| r.runtimes.get(rt).is_some_and(|i| i.error.is_none());
    if s.parts.is_empty() && !checking {
        s.parts = parts().iter().map(|p| (p.0, ready(p.3))).collect();
    }
    ui.label(RichText::new("Install").strong());
    for (option, name, help, rt, cost) in parts() {
        let usable = option != "--3dgut" || r.gpu.is_some();
        if let Some(p) = s.parts.iter_mut().find(|p| p.0 == option) {
            ui.horizontal(|ui| {
                let there = ready(rt);
                let r = ui.add_enabled(usable && !there, egui::Checkbox::new(&mut p.1, name));
                style::hover(r, help);
                let state = match (there, usable) {
                    (true, _) => "installed",
                    (_, false) => "needs an NVIDIA GPU",
                    _ => cost,
                };
                ui.label(RichText::new(state).color(GRAY));
            });
        }
    }
    let add = s.parts.iter().any(|p| p.1 && !parts().iter().any(|q| q.0 == p.0 && ready(q.3)));
    ui.horizontal(|ui| {
        let label = if missing || add { "Install what is missing" } else { "Repair" };
        let b = ui.add_enabled(!checking, egui::Button::new(RichText::new(label).strong()));
        let b = b.on_hover_text("Downloads and sets up everything the steps below need. Nothing that works is removed, and no administrator rights are used.");
        if b.clicked() {
            if loom_core::runs::list(&sh.root).iter().any(|r| r.state == "running") {
                sh.error("a run is running: install after it has finished");
                return;
            }
            let ticked: Vec<&str> = s.parts.iter().filter(|p| p.1).map(|p| p.0).collect();
            match Task::start(setup_command(&sh.root, &ticked), &loom_core::sys::config_dir().join("sensorloom/setup.log")) {
                Ok(t) => (s.task, s.done) = (Some(t), None),
                Err(e) => sh.error(format!("could not start the setup: {e}")),
            }
        }
        if !(missing || add) {
            ui.label(RichText::new("everything you chose is installed").color(GREEN));
        }
    });
    if let Some((ok, log)) = &s.done {
        if *ok {
            ui.label(RichText::new("Setup finished.").color(GREEN));
        } else {
            ui.colored_label(RED, format!("Setup stopped (log: {}):", log.display()));
            ui.label(RichText::new(task::tail(log, 6).join("\n")).monospace().small());
        }
    }
}

/// Label of the Setup tab: a count of modules not ready, ✓, or … while checking.
pub fn tab_label(sh: &Shared) -> RichText {
    let s = sh.doctor.lock().unwrap();
    match (&s.report, s.running) {
        _ if installing() => RichText::new("Setup: installing…").color(ORANGE),
        (_, true) => RichText::new("Setup …"),
        (Some(r), _) if problems(r) == 0 => RichText::new("Setup ✔"),
        (Some(r), _) => RichText::new(format!("Setup ⚠ {}", problems(r))).color(ORANGE),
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
                ui.heading("Setup").on_hover_text("What each step needs on this machine. A step that is not ready can still be picked, but its run will fail.");
                if ui.add_enabled(!running, egui::Button::new("⟳ Check again")).clicked() {
                    start(sh);
                }
                if running {
                    ui.spinner();
                    ui.label(RichText::new("checking tools and Python packages…").color(GRAY));
                }
            });
            ui.add_space(4.0);
            install_ui(ui, sh, report.as_ref(), running);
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

            ui.label(RichText::new("Python environments").strong())
                .on_hover_text("Paths come from config/runtimes.toml and the platform module; set yours in config/local.toml.");
            egui::Grid::new("rt").striped(true).show(ui, |ui| {
                // a part that was not chosen is no error
                for (rt, i) in r.runtimes.iter().filter(|(rt, i)| !(i.error.as_ref().is_some_and(|e| e.ends_with(" not found")) && optional(rt))) {
                    ui.label(if i.error.is_some() { RichText::new("✖").color(RED) } else { RichText::new("✔").color(GREEN) });
                    ui.label(RichText::new(rt).strong());
                    ui.label(RichText::new(i.python.as_deref().unwrap_or("-")).monospace());
                    ui.label(i.error.clone().map(|e| RichText::new(e).color(RED)).unwrap_or_default());
                    ui.end_row();
                }
            });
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
                    } else if left_out(m) {
                        ui.label(RichText::new("-").color(GRAY));
                    } else {
                        ui.label(RichText::new("✖").color(RED));
                    }
                    ui.label(RichText::new(id).strong());
                    ui.label(RichText::new(name).color(GRAY));
                });
                if left_out(m) {
                    let how = if m.missing.iter().any(|x| absent(x) == Some(ROS)) {
                        "needs ROS 2 itself (Linux): install it, then run ./setup.sh --ros in a terminal"
                    } else {
                        "not installed; tick its part above to add it"
                    };
                    ui.indent(id, |ui| ui.label(RichText::new(how).color(GRAY)));
                } else if !m.ok {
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

#[cfg(test)]
mod tests {
    #[test]
    fn install_runs_setup_without_questions() {
        let c = super::setup_command(std::path::Path::new("/nowhere"), &[super::parts()[0].0]);
        let args: Vec<_> = c.get_args().map(|a| a.to_string_lossy().into_owned()).collect();
        if cfg!(windows) {
            assert!(args.ends_with(&["-Rig".to_string()]));
        } else {
            assert_eq!(args, ["/nowhere/setup.sh", "--yes", "--no-desktop", "--rig"]);
        }
    }

    #[test]
    fn a_module_without_its_optional_runtime_is_no_problem() {
        let check = |missing: &str| loom_core::doctor::ModuleCheck { missing: vec![missing.into()], ..Default::default() };
        assert!(super::left_out(&check("rig runtime: /v/rig/bin/python not found")));
        assert!(super::left_out(&check("ros runtime: /v/ros/bin/python not found")));
        assert!(!super::left_out(&check("gs runtime: /v/3dgs/bin/python not found")));
        assert!(!super::left_out(&check("rig: av (ModuleNotFoundError)")));
        assert!(!super::parts().iter().any(|p| p.3 == super::ROS), "no built-in step needs ROS 2");
    }
}
