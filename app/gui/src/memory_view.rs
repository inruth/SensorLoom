//! "Memory" in New run: whether the memory free now is enough for the run in the form, what
//! happens if it is not, and what to close. Looks again every few seconds, so it follows as
//! programs are closed (loom_core::forecast does the work, on a background thread).
use crate::style::{BLUE, GRAY, GREEN, ORANGE, RED};
use eframe::egui::{self, RichText};
use loom_core::forecast::{self, Forecast, Memory, Pictures, Question};
use loom_core::plan::Plan;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How often to look while the form is shown.
const EVERY: Duration = Duration::from_millis(2500);

#[derive(Default, Clone)]
struct Seen {
    ram: Memory,
    vram: Option<Memory>,
    forecast: Option<Forecast>,
    programs: Vec<(String, u64)>,
    /// a run that is going on takes part of the memory
    running: Option<String>,
}

#[derive(Default)]
struct State {
    busy: bool,
    /// the question `seen` answers
    key: String,
    seen: Option<Seen>,
    /// the pictures of the recording last asked about (looked up once)
    pictures: Option<(String, Option<Pictures>)>,
}

#[derive(Default)]
pub struct MemoryView {
    state: Arc<Mutex<State>>,
    last: Option<Instant>,
    /// there was too little memory for this form a moment ago
    was_low: bool,
}

fn gb(mib: i64) -> String {
    format!("{:.1} GB", mib as f64 / 1024.0)
}

impl MemoryView {
    fn look(&mut self, ctx: &egui::Context, plan: Option<&Plan>, root: &Path) {
        let q = plan.and_then(Question::new);
        let key = q.as_ref().map(Question::key).unwrap_or_default();
        let mut st = self.state.lock().unwrap();
        if st.busy || (st.key == key && self.last.is_some_and(|t| t.elapsed() < EVERY)) {
            return;
        }
        if st.key != key {
            self.was_low = false;
        }
        st.busy = true;
        self.last = Some(Instant::now());
        let known = st.pictures.clone().filter(|(k, _)| *k == key);
        drop(st);
        let (state, ctx, root) = (self.state.clone(), ctx.clone(), root.to_path_buf());
        std::thread::spawn(move || {
            let pictures = known.map(|(_, p)| p).unwrap_or_else(|| q.as_ref().and_then(Question::pictures));
            let (ram, vram) = forecast::memory();
            let forecast = q.as_ref().zip(pictures.as_ref()).and_then(|(q, p)| q.answer(p, ram, vram));
            let running = loom_core::runs::list(&root).into_iter().find(|r| r.state == "running").map(|r| r.name);
            let seen = Seen { ram, vram, forecast, programs: forecast::largest_programs(4), running };
            let mut st = state.lock().unwrap();
            *st = State { busy: false, key: key.clone(), seen: Some(seen), pictures: Some((key, pictures)) };
            ctx.request_repaint();
        });
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, plan: Option<&Plan>, root: &Path) {
        self.look(ui.ctx(), plan, root);
        ui.ctx().request_repaint_after(EVERY);
        let Some(seen) = self.state.lock().unwrap().seen.clone() else { return };
        ui.horizontal(|ui| {
            ui.label(RichText::new("Memory").strong());
            meter(ui, "RAM", &seen.ram);
            if let Some(v) = &seen.vram {
                meter(ui, "Graphics", v);
            }
            ui.label(RichText::new("updates by itself").weak().small());
        });
        let low = match &seen.forecast {
            Some(f) => {
                let (color, text) = verdict(f, self.was_low);
                ui.label(RichText::new(text).color(color)).on_hover_text(
                    "Worked out from this recording and the memory free now. The size is chosen when training starts, so closing programs still helps until then.",
                );
                if !f.enough() {
                    // how close it is, filling up as programs are closed
                    let (need, short) = if f.short_vram > 0 { (f.need_vram, f.short_vram) } else { (f.need_ram, f.short_ram) };
                    if need > 0 && short > 0 {
                        let has = (need - short).max(0);
                        ui.add(egui::ProgressBar::new(has as f32 / need as f32).desired_width(420.0).fill(ORANGE.gamma_multiply(0.6)).text(format!(
                            "{} of the {} it needs are free",
                            gb(has),
                            gb(need)
                        )));
                    }
                }
                !f.enough()
            }
            None => {
                let low = seen.ram.budget < 3500;
                if low {
                    ui.label(RichText::new("Little memory is free: training may use smaller pictures or stop. Close other programs first.").color(ORANGE));
                }
                low
            }
        };
        if low {
            if let Some(r) = &seen.running {
                ui.label(RichText::new(format!("The run {r} is using memory now: wait for it to finish, then start this one.")).color(BLUE));
            }
            if seen.forecast.as_ref().is_some_and(|f| f.short_vram > 0) {
                if seen.running.is_none() {
                    ui.label(RichText::new("Games, browsers, video players and 3D programs use graphics memory: close those first.").color(GRAY));
                }
            } else {
                // the Python of a run that is going on is not something to close
                let own = |n: &str| seen.running.is_some() && n.starts_with("python");
                let p: Vec<String> = seen.programs.iter().filter(|(n, _)| !own(n)).take(3).map(|(n, m)| format!("{n} {}", gb(*m as i64))).collect();
                if !p.is_empty() {
                    ui.label(RichText::new(format!("Using the most: {}", p.join("  ·  "))).color(GRAY));
                }
            }
            self.was_low = true;
        }
    }
}

/// "RAM [====  ] 9.1 GB free"
fn meter(ui: &mut egui::Ui, name: &str, m: &Memory) {
    if m.total <= 0 {
        return;
    }
    let used = 1.0 - m.free as f32 / m.total as f32;
    let color = if used > 0.85 { ORANGE } else { BLUE };
    ui.label(name);
    ui.add(egui::ProgressBar::new(used).desired_width(130.0).fill(color.gamma_multiply(0.6)).text(format!("{} free", gb(m.free)))).on_hover_text(format!(
        "{} of {} free; a run may use {}, the rest is kept for the system",
        gb(m.free),
        gb(m.total),
        gb(m.budget.max(0))
    ));
}

fn verdict(f: &Forecast, was_low: bool) -> (egui::Color32, String) {
    if f.enough() {
        let thanks = if was_low { "Enough memory now" } else { "Enough memory" };
        return (GREEN, format!("✔ {thanks}: pictures at their full {} px.", f.full));
    }
    let kind = if f.short_vram > 0 { "graphics memory" } else { "memory" };
    let more = gb(f.short_vram.max(f.short_ram).max(103)); // never "0.0 GB"
    if f.width < f.full {
        let but = if f.still_short { ", and it may still stop" } else { "" };
        (
            ORANGE,
            format!(
                "⚠ Low {kind}: pictures will be {} px wide instead of {}, so the splat will be less sharp{but}. Free about {more} more for full size.",
                f.width, f.full
            ),
        )
    } else if f.short_vram > 0 {
        let (need, has) = (f.need_vram, (f.need_vram - f.short_vram).max(0));
        let color = if has * 2 < need { RED } else { ORANGE };
        (color, format!("⚠ Low {kind}: a detailed scene needs about {} and this run may use {}. It may stop, or come out less detailed. Close other programs, or choose Draft or Small.", gb(need), gb(has)))
    } else {
        (RED, format!("⚠ Low {kind}: this run may stop for lack of memory. Free about {more} more, or choose a smaller Quality or File size."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_it_says() {
        let good = Forecast { width: 960, full: 960, ..Default::default() };
        assert!(verdict(&good, false).1.contains("Enough memory:") && verdict(&good, true).1.contains("Enough memory now"));
        let small = Forecast { width: 480, full: 960, short_ram: 2355, ..Default::default() };
        let t = verdict(&small, false).1;
        assert!(t.contains("480 px wide instead of 960") && t.contains("2.3 GB more"), "{t}");
        let gpu = Forecast { width: 960, full: 960, need_vram: 5120, short_vram: 2150, still_short: true, ..Default::default() };
        let t = verdict(&gpu, false).1;
        assert!(t.contains("graphics memory") && t.contains("may stop") && t.contains("needs about 5.0 GB and this run may use 2.9 GB"), "{t}");
    }
}
