//! Problem reports: the window that shows a report before anything leaves this computer, and the
//! note a crash of this app leaves for its next start.
//!
//! "Continue on GitHub" opens the repo's bug form in the browser with the text filled in; it is
//! posted only when the user submits it there. The app itself sends nothing.
use crate::style::{GRAY, ORANGE};
use crate::Shared;
use eframe::egui::{self, RichText};
use loom_core::problem::{self, Problem, Scrub};
use serde_json::{json, Value as J};
use std::path::{Path, PathBuf};
use std::sync::Once;

/// Longest link that arrives whole: Windows cuts links at about 2,080 characters, GitHub at about 8,000.
const LINK_MAX: usize = if cfg!(windows) { 2000 } else { 6000 };

pub struct Dialog {
    title: String,
    code: String,
    text: String,
    /// the text did not fit in the link and is on the clipboard
    copied: bool,
}

pub fn machine() -> problem::Machine {
    let m = loom_core::machine::Machine::load();
    problem::Machine { version: crate::update::current(), gpu: m.gpu, vram_mib: m.vram_mib, ram_mib: m.ram_mib }
}

impl Dialog {
    pub fn for_problem(p: &Problem) -> Dialog {
        Dialog { title: p.report_title(), code: p.code(), text: p.report(&machine()), copied: false }
    }

    fn for_crash(c: &J) -> Dialog {
        let s = |k: &str| c.get(k).and_then(J::as_str).unwrap_or("");
        let scrub = Scrub::default();
        let place = scrub.line(s("place"));
        let message = scrub.line(s("message"));
        // without the line number: it moves with every version
        let code = problem::code("app", place.split(':').next().unwrap_or(""), &message);
        let mut lines = vec![format!("{message}  ({place})")];
        lines.extend(c.get("trace").and_then(J::as_array).into_iter().flatten().filter_map(J::as_str).map(|l| scrub.line(l)));
        let mut m = machine();
        m.version = s("version").to_string();
        Dialog {
            title: format!("Sensorloom Studio closed unexpectedly [{code}]"),
            text: problem::report_text("Sensorloom Studio closed unexpectedly", "the app", &code, &lines, &m),
            code,
            copied: false,
        }
    }

    /// Returns false once the window is closed.
    pub fn ui(&mut self, ctx: &egui::Context, sh: &mut Shared) -> bool {
        let mut open = true;
        let mut close = false;
        egui::Window::new("Send report").open(&mut open).collapsible(false).default_width(640.0).anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0]).show(ctx, |ui| {
            ui.label("This is everything the report contains. You can change or remove anything.");
            ui.label(RichText::new("No pictures, recordings, splats or full logs. Folder, file and user names are taken out where Sensorloom finds them, so please read it through.").color(GRAY));
            ui.add_space(4.0);
            ui.label(RichText::new(&self.title).strong());
            egui::ScrollArea::vertical().max_height(340.0).show(ui, |ui| {
                ui.add(egui::TextEdit::multiline(&mut self.text).code_editor().desired_width(f32::INFINITY).desired_rows(16));
            });
            ui.add_space(4.0);
            ui.label(RichText::new("Opens GitHub in your browser with this text filled in. It is public once you submit it there. You need a free GitHub account.").color(ORANGE));
            if self.copied {
                ui.label(RichText::new("The text was too long for the link, so the form has only part of it. All of it is copied: paste it over the text in the form.").color(ORANGE));
            }
            ui.horizontal(|ui| {
                if ui.button(RichText::new("Continue on GitHub").strong()).clicked() {
                    let (url, whole) = form_url(&self.title, &self.text, &crate::update::current());
                    if !whole {
                        ui.ctx().copy_text(self.text.clone());
                    }
                    match loom_core::sys::open(url) {
                        Ok(()) if whole => close = true,
                        Ok(()) => self.copied = true,
                        Err(e) => sh.error(format!("cannot open the browser: {e}")),
                    }
                }
                if ui.button("Was it reported before?").on_hover_text("Looks on GitHub for reports with the same code. If there is one, add a 👍 or a comment there instead.").clicked() {
                    if let Err(e) = loom_core::sys::open(search_url(&self.code)) {
                        sh.error(format!("cannot open the browser: {e}"));
                    }
                }
                if ui.button("Copy text").clicked() {
                    ui.ctx().copy_text(format!("{}\n\n{}", self.title, self.text));
                    sh.note("report copied");
                }
                if ui.button("Cancel").clicked() {
                    close = true;
                }
            });
        });
        open && !close
    }
}

fn encode(s: &str) -> String {
    s.bytes().map(|b| if b.is_ascii_alphanumeric() || b"-_.~".contains(&b) { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

fn search_url(code: &str) -> String {
    format!("https://github.com/{}/issues?q={}", crate::update::REPO, encode(&format!("is:issue {code}")))
}

/// The bug form (.github/ISSUE_TEMPLATE/bug.yml, fields by id) filled in, and whether all of `text` fits.
fn form_url(title: &str, text: &str, version: &str) -> (String, bool) {
    let mut url = format!("https://github.com/{}/issues/new?template=bug.yml", crate::update::REPO);
    for (k, v) in [("title", title), ("version", version), ("os", &problem::system()), ("doctor", "see the report above")] {
        url += &format!("&{k}={}", encode(v));
    }
    url += "&what=";
    let room = LINK_MAX.saturating_sub(url.len());
    let all = encode(text);
    if all.len() <= room {
        return (url + &all, true);
    }
    const CUT: &str = "\n(shortened)\n```\n";
    let room = room.saturating_sub(encode(CUT).len());
    let mut used = 0;
    let part: String = text
        .chars()
        .take_while(|c| {
            used += encode(c.encode_utf8(&mut [0; 4])).len();
            used <= room
        })
        .collect();
    (url + &encode(&(part + CUT)), false)
}

fn crash_file() -> PathBuf {
    loom_core::sys::config_dir().join("sensorloom/crash.json")
}

/// Keep what a crash of this app says for its next start. Only the first one: later ones follow from it.
pub fn catch_crashes() {
    static FIRST: Once = Once::new();
    let print = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        FIRST.call_once(|| {
            let message = info.payload().downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| info.payload().downcast_ref::<String>().cloned());
            let place = info.location().map(|l| format!("{}:{}", l.file(), l.line())).unwrap_or_default();
            save_crash(&crash_file(), &message.unwrap_or_default(), &place, &std::backtrace::Backtrace::force_capture().to_string());
        });
        print(info);
    }));
}

fn save_crash(file: &Path, message: &str, place: &str, trace: &str) {
    // this app's own functions
    let trace: Vec<&str> =
        trace.lines().map(str::trim).filter(|l| (l.contains("loom_studio::") || l.contains("loom_core::")) && !l.contains("report::")).take(8).collect();
    if let Some(d) = file.parent() {
        let _ = std::fs::create_dir_all(d);
    }
    let _ = loom_core::util::write_json(
        file,
        &json!({ "version": crate::update::current(), "time": loom_core::util::now_iso(), "message": message, "place": place, "trace": trace }),
    );
}

/// The last start of this app crashed: what it left.
pub struct Crash(J);

impl Crash {
    pub fn load() -> Option<Crash> {
        serde_json::from_str(&std::fs::read_to_string(crash_file()).ok()?).ok().map(Crash)
    }

    /// A line under the top bar; returns false once answered.
    pub fn ui(&self, ui: &mut egui::Ui, sh: &mut Shared) -> bool {
        let mut keep = true;
        ui.horizontal(|ui| {
            ui.colored_label(ORANGE, "⚠ Sensorloom Studio closed unexpectedly last time. Your runs and files are not affected.");
            if ui.button("Send report…").clicked() {
                sh.report = Some(Dialog::for_crash(&self.0));
                keep = false;
            }
            if ui.button("Dismiss").clicked() {
                keep = false;
            }
        });
        if !keep {
            let _ = std::fs::remove_file(crash_file());
        }
        keep
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn link_fits_and_says_when_cut() {
        let (u, whole) = form_url("A title [SL-1]", "a & b\n#1 100%", "1.0");
        assert!(whole && u.contains("template=bug.yml") && u.ends_with("&what=a%20%26%20b%0A%231%20100%25"), "{u}");
        let (u, whole) = form_url("t", &"ü ".repeat(5000), "1.0");
        assert!(!whole && u.len() <= LINK_MAX && u.contains("shortened"), "{}", u.len());
        assert!(!u.trim_end_matches(char::is_alphanumeric).ends_with("%C3%"), "a character cut in half");
    }

    #[test]
    fn the_form_has_these_fields() {
        let form = include_str!("../../../.github/ISSUE_TEMPLATE/bug.yml");
        for id in ["what", "doctor", "version", "os"] {
            assert!(form.contains(&format!("id: {id}\n")), "{id}");
        }
    }

    #[test]
    fn crash_report() {
        let f = std::env::temp_dir().join(format!("loom-crash-{}/crash.json", std::process::id()));
        let trace = "   3: loom_studio::runs_view::RunsView::ui\n   at /home/jane/x.rs\n   4: std::rt::main\n   5: loom_studio::report::catch";
        save_crash(&f, "cannot read /home/jane/a b", "app/gui/src/runs_view.rs:12", trace);
        let c: J = serde_json::from_str(&std::fs::read_to_string(&f).unwrap()).unwrap();
        let d = Dialog::for_crash(&c);
        assert!(d.text.contains("runs_view.rs:12") && d.text.contains("RunsView::ui") && d.text.contains(&d.code), "{}", d.text);
        assert!(!d.text.contains("jane") && !d.text.contains("std::rt") && !d.text.contains("catch"), "{}", d.text);
        std::fs::remove_dir_all(f.parent().unwrap()).unwrap();
    }
}
