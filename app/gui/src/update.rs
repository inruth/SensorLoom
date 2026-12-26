//! Updates: is there a newer release on GitHub, and installing it (scripts/install.sh, on Windows
//! scripts/install.ps1).
//!
//! For an installed release (a folder with VERSION and no .git) that is the newest release; for a git
//! checkout (Linux) the new commits of its branch, after which setup runs and the app is built again.
//! The check runs in the background at startup. The update itself never starts while a pipeline run is running, and needs a restart of the app.
//! Settings live in sensorloom/update.json in the user's settings folder.
use crate::task::{self, Task};
use eframe::egui::{self, RichText};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc::{channel, Receiver};

pub const REPO: &str = "inruth/SensorLoom";
const CHECK_EVERY_S: u64 = 600; // what was found is not kept, so nearly every start looks
const UNFINISHED: &str = "Finish the update";
const UNFINISHED_WHY: &str =
    "The last update stopped half way: the new files are here, but setting them up or building the app did not finish. This sets up and builds the rest.";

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
    /// "0.12.0"; of a git checkout "3 new changes"
    pub version: String,
    pub url: String,
    pub notes: String,
    /// nothing new, but the last update of this git checkout stopped half way
    pub unfinished: bool,
}

pub enum State {
    Idle,
    Checking(Receiver<Result<Option<Release>, String>>),
    Installing(Task),
    /// installed: restart to use it
    Done(String),
    Failed(String),
}

pub struct Updater {
    pub root: PathBuf,
    /// an installed release (VERSION, no .git) or a git checkout: updates are possible here
    pub installable: bool,
    pub git: bool,
    pub auto: bool,
    pub available: Option<Release>,
    pub state: State,
    pub last_check: u64,
    pub last_error: Option<String>,
}

impl Updater {
    pub fn new(root: &Path) -> Updater {
        let s: J = std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
        let git = root.join(".git").exists();
        let installable = root.join("scripts/install.sh").is_file() && if git { cfg!(target_os = "linux") } else { root.join("VERSION").is_file() };
        Updater {
            root: root.to_path_buf(),
            installable,
            git,
            auto: s.get("auto").and_then(J::as_bool).unwrap_or(false),
            // needs no network, so it is there from the start and without a check
            available: if git && installable && unfinished(root) { offered(root).ok().flatten() } else { None },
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
        let checkout = (self.git && self.installable).then(|| self.root.clone());
        std::thread::spawn(move || {
            let _ = tx.send(match checkout {
                Some(root) => new_commits(&root),
                None => latest().map(|r| r.filter(|r| newer(&r.version, &current()))),
            });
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
        if crate::setup_view::installing() {
            self.last_error = Some("Setup is installing something: update after it has finished".into());
            return;
        }
        let log = settings_path().with_file_name("update.log");
        let mut c = if cfg!(windows) {
            let mut c = loom_core::sys::quiet("powershell");
            c.args(["-NoProfile", "-ExecutionPolicy", "Bypass", "-File"]).arg(self.root.join("scripts/install.ps1")).arg("-Update").arg("-Dir");
            c
        } else {
            let mut c = Command::new("bash");
            c.arg(self.root.join("scripts/install.sh")).arg("--update").arg("--dir");
            c
        };
        c.arg(&self.root);
        self.last_error = None;
        self.state = match Task::start(c, &log) {
            Ok(t) => State::Installing(t),
            Err(e) => State::Failed(format!("could not start the update: {e}")),
        };
    }

    /// Advance checks and installs; call every frame.
    pub fn poll(&mut self) {
        match &mut self.state {
            State::Checking(rx) => {
                if let Ok(r) = rx.try_recv() {
                    self.state = State::Idle;
                    self.last_check = now();
                    self.save();
                    self.checked(r);
                }
            }
            State::Installing(task) => {
                if let Some(ok) = task.poll() {
                    let tail = task::tail(&task.log, 5).join("\n");
                    // the new version is in place, but a part of it is not
                    if ok && tail.contains(" did not finish: run it again") {
                        self.last_error = Some(format!("updated, but setup did not finish (log: {}): press Install below", task.log.display()));
                    }
                    self.state = if ok {
                        State::Done(self.available.take().map(|r| r.version).unwrap_or_default())
                    } else {
                        State::Failed(format!("the update stopped (log: {}):\n{tail}", task.log.display()))
                    };
                    if !ok && self.git {
                        // the new commits may be in by now: then what is left is to finish
                        if let Ok(Some(rel)) = offered(&self.root) {
                            self.available = Some(rel);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Take over what a check found; a failed one leaves what was on offer.
    fn checked(&mut self, r: Result<Option<Release>, String>) {
        match r {
            Ok(Some(rel)) => {
                self.available = Some(rel);
                self.last_error = None;
                if self.auto && self.installable && !self.git && !running_runs(&self.root) {
                    self.install();
                }
            }
            Ok(None) => {
                self.available = None;
                self.last_error = None;
            }
            Err(e) => self.last_error = Some(e),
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
            State::Installing(task) => {
                ui.spinner();
                ui.label(RichText::new("updating…").color(crate::style::ORANGE)).on_hover_text(task::step(&task.log).unwrap_or_default());
            }
            State::Done(v) => {
                let label = if self.git { "Updated: restart".to_string() } else { format!("Updated to {v}: restart") };
                if ui.button(RichText::new(label).color(crate::style::GREEN)).clicked() {
                    self.restart(ui.ctx());
                }
            }
            _ => {
                if let Some(rel) = self.available.clone() {
                    let label = if rel.unfinished {
                        UNFINISHED.to_string()
                    } else if self.git {
                        format!("Update ({})", rel.version)
                    } else {
                        format!("Update to {}", rel.version)
                    };
                    let notes = rel.notes.lines().take(12).collect::<Vec<_>>().join("\n");
                    let about = if rel.unfinished {
                        UNFINISHED_WHY.to_string()
                    } else if self.git {
                        format!(
                            "Gets the {} of this branch, sets up what they need and builds the app again. Files you changed stay as they are.\n\n{notes}",
                            rel.version
                        )
                    } else {
                        format!(
                            "Sensorloom {} is out (you have {}). Downloads it, keeps your data, local/ and settings, sets up any new packages; the current version stays as a backup.\n\n{notes}",
                            rel.version,
                            current()
                        )
                    };
                    if ui.add_enabled(self.installable, egui::Button::new(RichText::new(label).color(crate::style::ORANGE))).on_hover_text(about).clicked() {
                        self.install();
                    }
                }
            }
        }
    }

    /// The Setup tab's Updates section.
    pub fn section(&mut self, ui: &mut egui::Ui) {
        ui.heading("Updates");
        ui.label(format!(
            "Sensorloom {} {}",
            current(),
            if self.git {
                "(git checkout)"
            } else if self.installable {
                "(installed release)"
            } else {
                ""
            }
        ));
        ui.horizontal(|ui| {
            if ui.add_enabled(!self.busy(), egui::Button::new("Check now")).clicked() {
                self.check(ui.ctx());
            }
            match &self.state {
                State::Checking(_) => {
                    ui.label("checking…");
                }
                State::Installing(task) => {
                    ui.spinner();
                    ui.label(task::step(&task.log).unwrap_or_else(|| "updating…".into()));
                }
                State::Done(_) => {
                    if ui.button(RichText::new("Restart to use the new version").color(crate::style::GREEN)).clicked() {
                        self.restart(ui.ctx());
                    }
                }
                _ if self.available.is_some() => {
                    let rel = self.available.as_ref().unwrap();
                    let text = if rel.unfinished { rel.version.clone() } else { format!("{} available", rel.version) };
                    ui.label(RichText::new(text).color(crate::style::ORANGE));
                }
                _ if self.last_check > 0 && self.last_error.is_none() => {
                    ui.label(RichText::new("up to date").color(crate::style::GREEN));
                }
                _ => {}
            }
        });
        if self.installable {
            let mut auto = self.auto;
            if !self.git
                && ui
                    .checkbox(&mut auto, "Install updates automatically")
                    .on_hover_text("When a new release is out, install it at the next start of the app (never during a run). Restart to use it.")
                    .changed()
            {
                self.set_auto(auto);
            }
            if let Some(rel) = self.available.clone() {
                if rel.unfinished {
                    ui.label(UNFINISHED_WHY);
                }
                ui.horizontal(|ui| {
                    let label = if rel.unfinished {
                        UNFINISHED.to_string()
                    } else if self.git {
                        "Update".to_string()
                    } else {
                        format!("Install {}", rel.version)
                    };
                    if ui.add_enabled(!self.busy(), egui::Button::new(label)).clicked() {
                        self.install();
                    }
                    if !rel.url.is_empty() && ui.button("What's new").clicked() {
                        let _ = loom_core::sys::open(&rel.url);
                    }
                });
            }
            if PathBuf::from(format!("{}.previous", self.root.display())).is_dir() {
                let back = format!("bash {}/scripts/install.sh --rollback", self.root.display());
                ui.horizontal(|ui| {
                    ui.label(RichText::new("previous version kept").weak())
                        .on_hover_text(format!("The version before the last update is kept; to go back, close the app and run in a terminal: {back}"));
                    if ui.button("Copy command to go back").on_hover_text(&back).clicked() {
                        ui.ctx().copy_text(back.clone());
                    }
                });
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

/// git in this checkout, never asking for a password: what it printed, or its error.
fn git(root: &Path, args: &[&str]) -> Result<String, String> {
    let o = loom_core::sys::quiet("git").arg("-C").arg(root).args(args).env("GIT_TERMINAL_PROMPT", "0").env("GIT_SSH_COMMAND", "ssh -oBatchMode=yes").output();
    let o = o.map_err(|e| format!("update check: git not found ({e})"))?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string()).ok_or_else(|| String::from_utf8_lossy(&o.stderr).trim().to_string())
}

/// scripts/install.sh leaves this file in the git folder from the merge until the app is built.
fn unfinished(root: &Path) -> bool {
    git(root, &["rev-parse", "--git-path", "sensorloom-update"]).is_ok_and(|p| root.join(p).exists())
}

/// The commits that the branch of this checkout has on GitHub and not here.
fn new_commits(root: &Path) -> Result<Option<Release>, String> {
    if git(root, &["rev-parse", "-q", "--verify", "@{u}"]).is_err() {
        return Err("update check: this branch follows none on GitHub".into());
    }
    git(root, &["fetch", "-q"]).map_err(|_| "update check: GitHub could not be reached".to_string())?;
    offered(root)
}

/// What there is to update from the last fetch: new commits, or the rest of an update that stopped.
fn offered(root: &Path) -> Result<Option<Release>, String> {
    let log = git(root, &["log", "--format=- %s", "HEAD..@{u}"])?;
    let n = log.lines().count();
    let unfinished = n == 0 && unfinished(root);
    let version = match n {
        0 => "the last update did not finish".to_string(),
        1 => "1 new change".to_string(),
        _ => format!("{n} new changes"),
    };
    Ok((n > 0 || unfinished).then(|| Release { version, url: String::new(), notes: log, unfinished }))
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
        unfinished: false,
    }))
}

#[cfg(test)]
mod tests {
    #[test]
    #[cfg(target_os = "linux")]
    fn a_checkout_sees_the_new_commits_of_its_branch() {
        let t = std::env::temp_dir().join(format!("loom_update_{}", std::process::id()));
        let sh = |cmd: &str| assert!(std::process::Command::new("sh").arg("-ec").arg(cmd).current_dir(&t).status().unwrap().success());
        std::fs::create_dir_all(&t).unwrap();
        sh("git init -q -b dev a; cd a; git config user.name t; git config user.email t@t; git commit -q --allow-empty -m one; cd ..; git clone -q a b");
        assert!(super::new_commits(&t.join("b")).unwrap().is_none());
        sh("cd a; git commit -q --allow-empty -m two; git commit -q --allow-empty -m three");
        let r = super::new_commits(&t.join("b")).unwrap().unwrap();
        assert_eq!((r.version.as_str(), r.notes.as_str()), ("2 new changes", "- three\n- two"));
        assert!(super::new_commits(&t.join("a")).is_err()); // follows no branch
        std::fs::remove_dir_all(&t).unwrap();
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn an_unfinished_update_stays_on_offer() {
        let t = std::env::temp_dir().join(format!("loom_unfinished_{}", std::process::id()));
        let sh = |cmd: &str| assert!(std::process::Command::new("sh").arg("-ec").arg(cmd).current_dir(&t).status().unwrap().success());
        std::fs::create_dir_all(&t).unwrap();
        sh("git init -q -b dev a; cd a; git config user.name t; git config user.email t@t; mkdir scripts; touch scripts/install.sh; git add .; git commit -q -m one; \
            cd ..; git clone -q a b; git -C b worktree add -q --track -b w ../w origin/dev");
        for (dir, marker) in [("b", "b/.git/sensorloom-update"), ("w", "b/.git/worktrees/w/sensorloom-update")] {
            let (root, marker) = (t.join(dir), t.join(marker));
            assert!(super::Updater::new(&root).available.is_none());
            std::fs::write(&marker, "").unwrap();
            assert!(super::new_commits(&root).unwrap().unwrap().unfinished);
            // offline: there from the start, and still there after a failed check
            sh("mv a away");
            let mut u = super::Updater::new(&root);
            assert!(u.available.as_ref().unwrap().unfinished);
            u.checked(super::new_commits(&root));
            assert!(u.available.as_ref().unwrap().unfinished && u.last_error.is_some());
            sh("mv away a");
            std::fs::remove_file(&marker).unwrap();
            assert!(super::new_commits(&root).unwrap().is_none());
            u.checked(super::new_commits(&root));
            assert!(u.available.is_none() && u.last_error.is_none());
        }
        // with new commits it is the normal update, which finishes both
        std::fs::write(t.join("b/.git/sensorloom-update"), "").unwrap();
        sh("cd a; git commit -q --allow-empty -m two");
        let r = super::new_commits(&t.join("b")).unwrap().unwrap();
        assert_eq!((r.version.as_str(), r.unfinished), ("1 new change", false));
        std::fs::remove_dir_all(&t).unwrap();
    }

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
