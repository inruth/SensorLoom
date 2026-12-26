//! "Modules": the module tree as the app sees it (manifests only).
use crate::style::{self, BLUE, GRAY};
use crate::{rel, Shared};
use eframe::egui::{self, RichText};

#[derive(Default)]
pub struct ModulesView {
    selected: Option<String>,
}

impl ModulesView {
    pub fn ui(&mut self, root_ui: &mut egui::Ui, sh: &mut Shared) {
        egui::Panel::left("modlist").resizable(true).default_size(300.0).show(root_ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                for cat in sh.mods.categories() {
                    let sel = sh.mods.in_category(&cat).next().map(|m| m.select.clone()).unwrap_or_default();
                    ui.label(RichText::new(format!("{cat}/")).strong()).on_hover_text(if sel == "many" { "select many" } else { "select one" });
                    for m in sh.mods.in_category(&cat) {
                        let is = self.selected.as_deref() == Some(m.id.as_str());
                        if style::hover(ui.selectable_label(is, format!("   {}", m.name)), &m.description).clicked() {
                            self.selected = Some(m.id.clone());
                        }
                    }
                    ui.add_space(4.0);
                }
            });
        });
        egui::CentralPanel::default().show(root_ui, |ui| {
            let Some(m) = self.selected.as_ref().and_then(|id| sh.mods.map.get(id)) else {
                ui.label(RichText::new("Select a module.").weak())
                    .on_hover_text("Every pipeline step is one folder modules/<category>/<name>/ with a module.toml.");
                return;
            };
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
                style::hover(ui.heading(&m.name), &m.description);
                ui.label(RichText::new(format!("{}   ·   {}   ·   select {}", m.id, rel(&sh.root, &m.dir), m.select)).monospace().weak());
                if let Some(g) = &m.gpu_match {
                    ui.label(format!("GPU match: \"{g}\""));
                }
                if !m.env.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Environment").strong());
                    for (k, v) in &m.env {
                        ui.label(RichText::new(format!("{k}={v}")).monospace());
                    }
                }
                if !m.runtimes.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Runtimes").strong());
                    for (k, v) in &m.runtimes {
                        ui.label(RichText::new(format!("{k}: {v}")).monospace());
                    }
                }
                if !m.overrides.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Overrides other modules' params").strong());
                    for (mid, t) in &m.overrides {
                        let kv: Vec<String> = t.iter().map(|(k, v)| format!("{k}={v}")).collect();
                        ui.label(RichText::new(format!("{mid}: {}", kv.join("  "))).monospace());
                    }
                }
                for (en, e) in &m.entries {
                    ui.add_space(6.0);
                    ui.label(RichText::new(format!("entry {en}")).strong());
                    ui.label(RichText::new(format!("run {}  (runtime {}, stop_grace {} s)", e.run, e.runtime, e.stop_grace)).monospace());
                    for (k, t) in &e.inputs {
                        ui.label(RichText::new(format!("  in  {k}: {t}")).monospace());
                    }
                    for (k, o) in &e.outputs {
                        ui.label(RichText::new(format!("  out {k}: {} -> {}{}", o.kind, o.path, if o.optional { " (optional)" } else { "" })).monospace());
                    }
                    for p in &e.progress {
                        ui.label(
                            RichText::new(format!("  progress /{}/{}", p.regex, p.stage.as_ref().map(|s| format!(" stage {s}")).unwrap_or_default()))
                                .monospace()
                                .color(GRAY),
                        );
                    }
                }
                if !m.params.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("Params").strong());
                    egui::Grid::new("mparams").num_columns(3).striped(true).spacing([12.0, 4.0]).show(ui, |ui| {
                        for h in ["name", "type", "default"] {
                            ui.label(RichText::new(h).weak());
                        }
                        ui.end_row();
                        for (k, p) in &m.params {
                            style::hover(ui.label(RichText::new(k).monospace()), &p.help);
                            ui.label(if p.kind == "enum" { format!("enum {}", p.choices.join("|")) } else { p.kind.clone() });
                            ui.label(p.default.as_ref().map(|d| d.to_string()).unwrap_or_default());
                            ui.end_row();
                        }
                    });
                    let ovs: Vec<String> = sh
                        .mods
                        .in_category("profiles")
                        .filter_map(|pm| {
                            pm.overrides
                                .get(&m.id)
                                .map(|t| format!("{}: {}", pm.name, t.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join("  ")))
                        })
                        .collect();
                    if !ovs.is_empty() {
                        ui.add_space(4.0);
                        ui.label(RichText::new("Profile overrides").color(BLUE));
                        for o in ovs {
                            ui.label(RichText::new(o).monospace());
                        }
                    }
                }
            });
        });
    }
}
