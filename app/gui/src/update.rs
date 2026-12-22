//! Updates: is there a newer release on GitHub, and installing it (scripts/install.sh, on Windows
//! scripts/install.ps1).
//!
//! Only for an installed release (a folder with VERSION and no .git); a git checkout is updated
//! with `git pull`. The check runs in the background at startup, at most every few hours. The
//! update itself never starts while a pipeline run is running, and needs a restart of the app.
//! Settings live in sensorloom/update.json in the user's settings folder.
use eframe::egui::{self, RichText};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};

pub const REPO: &str = "inruth/SensorLoom";
const CHECK_EVERY_S: u64 = 6 * 3600;

/// This app's version (LOOM_STUDIO_VERSION overrides it, to try the updater).
pub fn current() -> String {
    std::env::var("LOOM_STUDIO_VERSION").unwrap_or_else(|_| env!("CARGO_PKG_VERSION").to_string())
}

/// "1.10.0" > "1.9.2"
pub fn newer(a: &str, b: &str) -> bool {
    // a pre-release (1.2.0-rc1) comes before its release (1.2.0)
    let p = |v: &str| {
        let (n, pre) = v.trim_start_matches('v').split_once('-').unwrap_or((v.trim_start_matches('v'), "~"));
        (n.split('.').map(|x| x.parse::<u64>().unwrap_or(0)).collect::<Vec<_>>(), pre.to_string())
    };
    p(a) > p(b)
}

fn settings_path() -> PathBuf {
    loom_core::sys::config_dir().join("sensorloom/update.json")
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

#[derive(Clone)]
pub struct Release {
    pub version: String,
    pub url: String,
    pub notes: String,
}

pub enum State {
    Idle,
    Checking(Receiver<Result<Option<Release>, String>>),
    Installing(Child, PathBuf),
    /// installed: restart to use it
    Done(String),
    Failed(String),
}

pub struct Updater {
    pub root: PathBuf,
    /// an installed release (VERSION, no .git): updates are possible here
    pub installable: bool,
    pub auto: bool,
    pub available: Option<Release>,
    pub state: State,
    pub last_check: u64,
    pub last_error: Option<String>,
}

impl Updater {
    pub fn new(root: &Path) -> Updater {
        let s: J = std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        Updater {
            root: root.to_path_buf(),
            installable: root.join("VERSION").is_file() && !root.join(".git").exists() && root.join("scripts/install.sh").is_file(),
            auto: s.get("auto").and_then(J::as_bool).unwrap_or(false),
            available: None,
            state: State::Idle,
            last_check: s.get("last_check").and_then(J::as_u64).unwrap_or(0),
            last_error: None,
        }
    }

    fn save(&self) {
        let p = settings_path();
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, serde_json::to_string_pretty(&json!({ "auto": self.auto, "last_check": self.last_check })).unwrap_or_default());
    }

    pub fn set_auto(&mut self, on: bool) {
        self.auto = on;
        self.save();
    }

    /// At startup: check unless done recently (LOOM_STUDIO_NO_UPDATE_CHECK=1 turns it off).
    pub fn startup(&mut self, ctx: &egui::Context) {
        if std::env::var_os("LOOM_STUDIO_NO_UPDATE_CHECK").is_none() && now().saturating_sub(self.last_check) >= CHECK_EVERY_S {
            self.check(ctx);
        }
    }

    pub fn check(&mut self, ctx: &egui::Context) {
        if matches!(self.state, State::Checking(_) | State::Installing(..)) {
            return;
        }
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let _ = tx.send(latest());
            ctx.request_repaint();
        });
        self.state = State::Checking(rx);
    }

    /// Install the available release now (scripts/install.sh --update).
    pub fn install(&mut self) {
        if running_runs(&self.root) {
            self.last_error = Some("a pipeline run is running: update after it has finished".into());
            return;
        }
        let log = settings_path().with_file_name("update.log");
        let out = match std::fs::File::create(&log) {
            Ok(f) => f,
            Err(e) => {
                self.state = State::Failed(e.to_string());
                return;
            }
        };
        let err = out.try_clone().ok();
        let mut c = if cfg!(windows) {
            let mut c = loom_core::sys::quiet("powershell");
            c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(self.root.join("scripts/install.ps1")).arg("-Update").arg("-Dir");
            c
        } else {
            let mut c = Command::new("bash");
            c.arg(self.root.join("scripts/install.sh")).arg("--update").arg("--dir");
            c
        };
        c.arg(&self.root).stdin(Stdio::null()).stdout(out);
        if let Some(e) = err {
            c.stderr(e);
        }
        match c.spawn() {
            Ok(child) => self.state = State::Installing(child, log),
            Err(e) => self.state = State::Failed(format!("could not start the update: {e}")),
        }
    }

    /// Advance checks and installs; call every frame.
    pub fn poll(&mut self) {
        match &mut self.state {
            State::Checking(rx) => {
                if let Ok(r) = rx.try_recv() {
                    self.state = State::Idle;
                    self.last_check = now();
                    self.save();
                    match r {
                        Ok(Some(rel)) if newer(&rel.version, &current()) => {
                            self.available = Some(rel);
                            self.last_error = None;
                            if self.auto && self.installable && !running_runs(&self.root) {
                                self.install();
                            }
                        }
                        Ok(_) => {
                            self.available = None;
                            self.last_error = None;
                        }
                        Err(e) => self.last_error = Some(e),
                    }
                }
            }
            State::Installing(child, log) => {
                if let Ok(Some(st)) = child.try_wait() {
                    let tail = std::fs::read_to_string(&*log).unwrap_or_default();
                    let tail: Vec<&str> = tail.lines().rev().filter(|l| !l.trim().is_empty()).take(4).collect();
                    let tail = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
                    self.state = if st.success() {
                        State::Done(self.available.as_ref().map(|r| r.version.clone()).unwrap_or_default())
                    } else {
                        State::Failed(format!("the update stopped (log: {}):\n{tail}", log.display()))
                    };
                }
            }
            _ => {}
        }
    }

    pub fn busy(&self) -> bool {
        matches!(self.state, State::Checking(_) | State::Installing(..))
    }

    /// Start the installed (new) app and quit this one.
    pub fn restart(&self, ctx: &egui::Context) {
        let launch = self.root.join(if cfg!(windows) { "bin/loom-studio.exe" } else { "app/desktop/loom-studio-launch" });
        let ok = Command::new(&launch).current_dir(&self.root).spawn().is_ok();
        if ok {
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
    }

    /// The top bar: an Update button when there is one, progress while installing.
    pub fn top_bar(&mut self, ui: &mut egui::Ui) {
        match &self.state {
            State::Installing(..) => {
                ui.label(RichText::new("updating…").color(crate::style::ORANGE));
            }
            State::Done(v) => {
                let v = v.clone();
                if ui.button(RichText::new(format!("Updated to {v}: restart")).color(crate::style::GREEN)).clicked() {
                    self.restart(ui.ctx());
                }
            }
            _ => {
                if let Some(rel) = self.available.clone() {
                    let label = format!("Update to {}", rel.version);
                    let b = if self.installable {
                        ui.button(RichText::new(label).color(crate::style::ORANGE)).on_hover_text(format!(
                            "Sensorloom {} is out (you have {}). Downloads it, keeps your data, local/ and settings, sets up any new packages; the current version stays as a backup.\n\n{}",
                            rel.version,
                            current(),
                            rel.notes.lines().take(12).collect::<Vec<_>>().join("\n")
                        ))
                    } else {
                        ui.label(RichText::new(label).color(crate::style::ORANGE)).on_hover_text("This is a git checkout: update it with git pull")
                    };
                    if b.clicked() && self.installable {
                        self.install();
                    }
                }
            }
        }
    }

    /// The Setup tab's Updates section.
    pub fn section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Updates");
        ui.label(format!("Sensorloom {} {}", current(), if self.installable { "(installed release)" } else { "(git checkout: update with git pull)" }));
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.busy(), egui::Button::new("Check now")).clicked() {
                self.check(ui.ctx());
            }
            match &self.state {
                State::Checking(_) => {
                    ui.label("checking…");
                }
                _ if self.available.is_some() => {
                    ui.label(RichText::new(format!("{} is available", self.available.as_ref().unwrap().version)).color(crate::style::ORANGE));
                }
                _ if self.last_check > 0 && self.last_error.is_none() => {
                    ui.label(RichText::new("up to date").color(crate::style::GREEN));
                }
                _ => {}
            }
        });
        if self.installable {
            let mut auto = self.auto;
            if ui
                .checkbox(&mut auto, "Install updates automatically")
                .on_hover_text("When a new release is out, install it at the next start of the app (never during a run). Restart to use it.")
                .changed()
            {
                self.set_auto(auto);
            }
            if let Some(rel) = self.available.clone() {
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.busy(), egui::Button::new(format!("Install {}", rel.version))).clicked() {
                        self.install();
                    }
                    if !rel.url.is_empty() && ui.button("What's new").clicked() {
                        let _ = loom_core::sys::open(&rel.url);
                    }
                });
            }
            if PathBuf::from(format!("{}.previous", self.root.display())).is_dir() {
                ui.label(
                    RichText::new(format!(
                        "The version before the last update is kept; to go back: bash {}/scripts/install.sh --rollback",
                        self.root.display()
                    ))
                    .weak(),
                );
            }
        }
        if let Some(e) = &self.last_error {
            ui.colored_label(crate::style::RED, e);
        }
        if let State::Failed(e) = &self.state {
            ui.colored_label(crate::style::RED, e);
        }
    }
}

fn running_runs(root: &Path) -> bool {
    loom_core::runs::list(root).iter().any(|r| r.state == "running")
}

/// The newest release on GitHub (curl, as the installer does).
fn latest() -> Result<Option<Release>, String> {
    let url = format!("https://api.github.com/repos/{REPO}/releases/latest");
    let o = loom_core::sys::quiet("curl")
        .args(["-fsSL", "--max-time", "15", "-H", "Accept: application/vnd.github+json", &url])
        .output()
        .map_err(|e| format!("update check: curl not found ({e})"))?;
    if !o.status.success() {
        return Err("update check: GitHub could not be reached".into());
    }
    let j: J = serde_json::from_slice(&o.stdout).map_err(|e| format!("update check: {e}"))?;
    let tag = j.get("tag_name").and_then(J::as_str).unwrap_or_default();
    if tag.is_empty() {
        return Ok(None);
    }
    Ok(Some(Release {
        version: tag.trim_start_matches('v').to_string(),
        url: j.get("html_url").and_then(J::as_str).unwrap_or_default().to_string(),
        notes: j.get("body").and_then(J::as_str).unwrap_or_default().to_string(),
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    fn versions_compare_as_numbers() {
        assert!(super::newer("0.10.0", "0.9.3"));
        assert!(super::newer("v1.0.0", "0.99.0"));
        assert!(!super::newer("0.8.0", "0.8.0"));
        assert!(!super::newer("0.7.9", "0.8.0"));
        assert!(super::newer("0.11.0", "0.11.0-rc1") && super::newer("v0.11.0-rc2", "0.11.0-rc1"));
        assert!(!super::newer("0.10.0", "0.11.0-rc1"));
    }
}
