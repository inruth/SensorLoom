//! "New run": a form over the pipeline file whose plan is resolved live with the runner's own
//! code, then started as a detached `loom-cli pipeline ...` process.
use crate::style::{self, GRAY, ORANGE, RED};
use crate::{rel, Shared};
use eframe::egui::{self, RichText};
use indexmap::IndexMap;
use loom_core::control;
use loom_core::manifest::{PipeOption, Pipeline};
use loom_core::params::Source;
use loom_core::plan::{plan_with_gpu, Plan, Request};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

/// One entry of the Setup picker: a pipeline, optionally with a camera preset.
#[derive(Clone, Default)]
struct Setup {
    from: String,
    /// what the pipeline always makes ("" = nothing: every output is a choice)
    to: String,
    /// everything it can make
    outputs: Vec<String>,
    label: String,
    help: String,
    order: i64,
    pipe: usize,
    preset: String,
}

#[derive(Default)]
pub struct NewRun {
    pipelines: Vec<PathBuf>,
    /// From -> To -> Setup entries, from the pipelines' and presets' `[menu]` tables
    setups: Vec<Setup>,
    pipe_idx: usize,
    pipeline: Option<Pipeline>,
    pipe_error: Option<String>,
    inputs: IndexMap<String, String>,
    platform: String,
    profile: String,
    /// slot category -> module (short name)
    slots: IndexMap<String, String>,
    preset: String,
    enable: Vec<String>,
    /// steps of the pipeline as last read: Reload turns on by default only those new in the file
    known: Vec<String>,
    /// the outputs listed under To; those of an option follow from `enable`, so only whether the
    /// one that is always made is listed is a choice of its own
    outputs: Vec<String>,
    /// run every step, also those an earlier run finished with the same settings
    fresh: bool,
    /// node -> param -> text (only overridden params)
    sets: Sets,
    /// simple controls: id -> choice, only those not on their default
    controls: IndexMap<String, String>,
    name: String,
    name_auto: bool,
    plan: Option<Result<Plan, String>>,
    /// nodes of the last plan that resolved, so params stay editable while an edit is invalid
    last_good: Option<Vec<loom_core::plan::PlannedNode>>,
    dirty: bool,
    seen_gpu: String,
    /// the profile is the one the GPU gets (not picked by hand), so follow the GPU when it is detected
    profile_from_gpu: bool,
    data_in: Vec<String>,
    /// rig files in local/rigs and rigs/examples (repo-relative)
    rig_files: Vec<String>,
    /// "New custom rig…" clicked: the app opens the Rigs tab's wizard on this recording (may be empty)
    pub want_add_rig: Option<String>,
    /// an open file or folder dialog for one input
    picking: Option<crate::pick::Picking>,
    children: Vec<(String, Child, PathBuf)>,
    /// what the free memory means for this run, kept up to date while the form is open
    memory: crate::memory_view::MemoryView,
}

/// node -> param -> text
type Sets = IndexMap<String, IndexMap<String, String>>;

/// Are the option's steps on and its params set?
fn option_on(o: &PipeOption, enable: &[String], sets: &Sets) -> bool {
    let norm = |v: &str| match v.to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => "true".to_string(),
        "0" | "false" | "no" | "off" => "false".to_string(),
        x => x.to_string(),
    };
    o.enable.iter().all(|e| enable.contains(e)) && o.set.iter().all(|(n, k, v)| sets.get(n).and_then(|m| m.get(k)).is_some_and(|x| norm(x) == norm(v)))
}

fn set_option(pl: &Pipeline, i: usize, on: bool, enable: &mut Vec<String>, sets: &mut Sets) {
    let o = &pl.options[i];
    // two options can share a step (sky, people and vehicles): it stays while one needs it
    let others: Vec<&PipeOption> = pl.options.iter().enumerate().filter(|(j, p)| *j != i && option_on(p, enable, sets)).map(|(_, p)| p).collect();
    for e in &o.enable {
        enable.retain(|x| x != e);
        if on || others.iter().any(|p| p.enable.contains(e)) {
            enable.push(e.clone());
        }
    }
    for (n, k, v) in &o.set {
        let ov = sets.entry(n.clone()).or_default();
        if on {
            ov.insert(k.clone(), v.clone());
        } else {
            ov.shift_remove(k);
        }
    }
    sets.retain(|_, v| !v.is_empty());
}

/// Steps that are on by default go on, but not again when the form knew them before: then their
/// state is the user's choice. Steps the pipeline no longer has are dropped.
fn default_steps(pl: &Pipeline, known: &mut Vec<String>, enable: &mut Vec<String>) {
    enable.retain(|e| pl.nodes.iter().any(|n| n.id == *e));
    for n in pl.nodes.iter().filter(|n| n.enabled) {
        if !known.contains(&n.id) && !enable.contains(&n.id) {
            enable.push(n.id.clone());
        }
    }
    *known = pl.nodes.iter().map(|n| n.id.clone()).collect();
}

/// Make the rows under To fit the steps that are on; there is always at least one.
fn sync_outputs(pl: &Pipeline, enable: &mut Vec<String>, sets: &mut Sets, rows: &mut Vec<String>) {
    let always = pl.always();
    let on: Vec<&String> = pl.options.iter().filter(|o| option_on(o, enable, sets)).filter_map(|o| o.output.as_ref()).collect();
    rows.retain(|r| Some(r) == always.as_ref() || on.contains(&r));
    if rows.is_empty() {
        rows.extend(always);
    }
    for o in on {
        if !rows.contains(o) {
            rows.push(o.clone());
        }
    }
    if rows.is_empty() {
        if let Some(i) = pl.options.iter().position(|o| o.output.is_some()) {
            set_option(pl, i, true, enable, sets);
            rows.extend(pl.options[i].output.clone());
        }
    }
}

/// List exactly these outputs, those the pipeline has; with none of them nothing changes.
fn choose_outputs(pl: &Pipeline, want: &[String], enable: &mut Vec<String>, sets: &mut Sets, rows: &mut Vec<String>) {
    let offered = pl.outputs();
    let want: Vec<String> = want.iter().filter(|w| offered.contains(w)).cloned().collect();
    if want.is_empty() {
        return;
    }
    for (i, o) in pl.options.iter().enumerate() {
        let Some(out) = &o.output else { continue };
        let on = want.contains(out);
        if option_on(o, enable, sets) != on {
            set_option(pl, i, on, enable, sets);
        }
    }
    *rows = want;
}

/// Outputs only another kind of pipeline for the same From makes (output, its first setup), e.g.
/// a dataset instead of a splat: choosing one switches the pipeline.
fn instead(setups: &[Setup], cur: &Setup) -> Vec<(String, usize)> {
    let mut v: Vec<(String, usize)> = Vec::new();
    for (i, s) in setups.iter().enumerate().filter(|(_, s)| s.from == cur.from && s.to != cur.to) {
        for o in &s.outputs {
            if !cur.outputs.contains(o) && !v.iter().any(|(x, _)| x == o) {
                v.push((o.clone(), i));
            }
        }
    }
    v
}

fn short(id: &str) -> &str {
    id.split_once('.').map(|x| x.1).unwrap_or(id)
}

impl NewRun {
    pub fn init(&mut self, sh: &Shared) {
        let current = self.pipelines.get(self.pipe_idx).cloned();
        self.pipelines = Pipeline::list(&sh.root);
        self.load_setups(sh);
        let same = current.and_then(|c| self.pipelines.iter().position(|p| *p == c));
        if same.is_none() {
            self.known.clear();
        }
        self.pipe_idx = same.or_else(|| self.setups.first().map(|s| s.pipe)).unwrap_or(0);
        if self.profile.is_empty() || self.profile == "auto" {
            self.profile = default_profile(sh, "cuda");
            self.profile_from_gpu = true;
        }
        self.load_pipeline(sh, false);
    }

    /// Every pipeline is a Setup (its `[menu]`; without one: From "Other", its own name), and
    /// every preset whose `[menu]` names a pipeline is a Setup of that pipeline's From / To.
    fn load_setups(&mut self, sh: &Shared) {
        self.setups.clear();
        for (i, p) in self.pipelines.iter().enumerate() {
            let Ok(pl) = Pipeline::load(p) else { continue };
            let m = &pl.menu;
            self.setups.push(Setup {
                from: if m.from.is_empty() { "Other".into() } else { m.from.clone() },
                to: pl.always().unwrap_or_default(),
                outputs: pl.outputs(),
                label: if m.setup.is_empty() { pl.name.clone() } else { m.setup.clone() },
                help: if m.help.is_empty() { pl.description.clone() } else { m.help.clone() },
                order: m.order,
                pipe: i,
                preset: String::new(),
            });
        }
        for name in crate::presets(&sh.root) {
            let Ok(t) = loom_core::manifest::load_preset(&sh.root, &name) else { continue };
            let m = loom_core::manifest::Menu::from_table(&t);
            let Some(base) = self
                .setups
                .iter()
                .find(|s| s.preset.is_empty() && self.pipelines[s.pipe].file_stem().is_some_and(|x| x.to_string_lossy() == m.pipeline))
                .cloned()
            else {
                continue;
            };
            self.setups.push(Setup {
                label: if m.setup.is_empty() { name.clone() } else { m.setup.clone() },
                help: format!("preset {name} on {}", base.label),
                preset: name,
                ..base
            });
        }
        // From groups by order, then their first appearance; setups keep file order, generic first
        let order: Vec<(String, i64)> = self.setups.iter().map(|s| (s.from.clone(), s.order)).collect();
        let rank = |f: &str| order.iter().filter(|(x, _)| x == f).map(|(_, o)| *o).min().unwrap_or(100);
        self.setups.sort_by_key(|s| (rank(&s.from), s.from.clone(), s.order, s.to.clone(), !s.preset.is_empty()));
    }

    /// The Setup the form is on: this pipeline with this preset, else this pipeline alone.
    fn current_setup(&self) -> Option<usize> {
        self.setups
            .iter()
            .position(|s| s.pipe == self.pipe_idx && s.preset == self.preset)
            .or_else(|| self.setups.iter().position(|s| s.pipe == self.pipe_idx && s.preset.is_empty()))
    }

    fn load_pipeline(&mut self, sh: &Shared, reset: bool) {
        self.pipeline = None;
        self.pipe_error = None;
        self.last_good = None;
        if let Some(p) = self.pipelines.get(self.pipe_idx) {
            match Pipeline::load(p) {
                Ok(pl) => {
                    if reset || self.platform.is_empty() {
                        self.platform = pl
                            .select
                            .get("platform")
                            .cloned()
                            .unwrap_or_else(|| sh.mods.in_category("platform").next().map(|m| short(&m.id).to_string()).unwrap_or_default());
                    }
                    if reset {
                        self.inputs.clear();
                        self.slots.clear();
                        self.enable.clear();
                        self.known.clear();
                        self.sets.clear();
                        self.controls.clear();
                        self.preset.clear();
                        self.outputs.clear();
                    }
                    for k in pl.inputs.keys() {
                        self.inputs.entry(k.clone()).or_default();
                    }
                    self.inputs.retain(|k, _| pl.inputs.contains_key(k));
                    for n in &pl.nodes {
                        if let Some(slot) = &n.slot {
                            if !self.slots.contains_key(slot) {
                                let d = pl
                                    .select
                                    .get(slot)
                                    .cloned()
                                    .unwrap_or_else(|| sh.mods.in_category(slot).next().map(|m| short(&m.id).to_string()).unwrap_or_default());
                                self.slots.insert(slot.clone(), d);
                            }
                        }
                    }
                    default_steps(&pl, &mut self.known, &mut self.enable);
                    sync_outputs(&pl, &mut self.enable, &mut self.sets, &mut self.outputs);
                    if reset || self.name.is_empty() || self.name_auto {
                        self.name = auto_name(&pl);
                        self.name_auto = true;
                    }
                    self.pipeline = Some(pl);
                }
                Err(e) => self.pipe_error = Some(e.0),
            }
        }
        self.data_in = list_data_in(&sh.root);
        self.rig_files = list_rig_files(&sh.root);
        self.dirty = true;
    }

    pub fn request(&self) -> Option<Request> {
        let p = self.pipelines.get(self.pipe_idx)?;
        Some(Request {
            pipeline: p.clone(),
            inputs: self.inputs.iter().filter(|(_, v)| !v.trim().is_empty()).map(|(k, v)| (k.clone(), v.trim().to_string())).collect(),
            platform: Some(self.platform.clone()).filter(|x| !x.is_empty()),
            profile: Some(self.profile.clone()).filter(|x| !x.is_empty()),
            select: self.slots.clone(),
            sets: self.sets.iter().flat_map(|(n, ps)| ps.iter().map(move |(k, v)| format!("{n}.{k}={v}"))).collect(),
            enable: self.enable.clone(),
            disable: self
                .pipeline
                .iter()
                .flat_map(|p| &p.nodes)
                .filter(|n| n.optional && n.enabled && !self.enable.contains(&n.id))
                .map(|n| n.id.clone())
                .collect(),
            preset: Some(self.preset.clone()).filter(|x| !x.is_empty()),
            name: Some(self.name.trim().to_string()).filter(|x| !x.is_empty()),
            from: None,
            fresh: self.fresh,
            controls: self.controls.clone(),
            preview: false,
        })
    }

    /// Fill the form from an earlier run (Runs → "Load into New run").
    pub fn load_request(&mut self, sh: &mut Shared, mut req: Request) {
        let (moved, unsure) = crate::runs_view::follow_moved(&sh.root, &mut req);
        self.pipelines = Pipeline::list(&sh.root);
        self.load_setups(sh);
        let want = loom_core::util::resolve(&req.pipeline);
        let Some(i) = self.pipelines.iter().position(|p| loom_core::util::resolve(p) == want) else {
            return sh.error(format!("the pipeline of that run is not here any more: {}", rel(&sh.root, &req.pipeline)));
        };
        self.pipe_idx = i;
        self.load_pipeline(sh, true);
        self.inputs.extend(req.inputs);
        if let Some(p) = req.platform {
            self.platform = short(&p).to_string();
        }
        if let Some(p) = req.profile {
            self.profile = short(&p).to_string();
        }
        self.profile_from_gpu = self.profile == "auto";
        if self.profile == "auto" {
            self.profile = default_profile(sh, &self.device(sh));
        }
        for (k, v) in req.select {
            if k != "platform" && k != "profiles" {
                self.slots.insert(k, short(&v).to_string());
            }
        }
        // steps the pipeline has on by default stay on unless the request switched them off
        self.enable.retain(|id| !req.disable.contains(id));
        for id in req.enable {
            if !self.enable.contains(&id) {
                self.enable.push(id);
            }
        }
        self.fresh = req.fresh;
        self.controls = req.controls;
        self.preset = req.preset.unwrap_or_default();
        for s in req.sets {
            if let Some((node, rest)) = s.split_once('.') {
                if let Some((k, v)) = rest.split_once('=') {
                    self.sets.entry(node.into()).or_default().insert(k.into(), v.into());
                }
            }
        }
        if let Some(pl) = &self.pipeline {
            self.outputs.clear();
            sync_outputs(pl, &mut self.enable, &mut self.sets, &mut self.outputs);
        }
        self.dirty = true;
        if unsure.is_some() {
            return sh.error(format!("settings loaded; {}. Check that this is the right recording", moved.unwrap_or_default()));
        }
        sh.note(moved.map_or("settings loaded from the run, with a new run name".to_string(), |m| format!("settings loaded; {m}")));
    }

    pub fn has_children(&self) -> bool {
        !self.children.is_empty()
    }

    /// Notice runners that exited (config errors show their message).
    pub fn reap(&mut self, sh: &mut Shared) {
        let mut i = 0;
        while i < self.children.len() {
            let (name, child, log) = &mut self.children[i];
            match child.try_wait() {
                Ok(Some(st)) => {
                    let code = st.code().unwrap_or(-1);
                    match code {
                        0 => sh.note(format!("run {name} finished")),
                        130 => sh.note(format!("run {name} cancelled")),
                        2 => {
                            let t = loom_core::runs::tail(log, 2000);
                            sh.error(format!("run {name} did not start: {}", t.lines().last().unwrap_or("").trim()))
                        }
                        _ => sh.error(format!("run {name} failed: Runs shows why")),
                    }
                    self.children.remove(i);
                }
                _ => i += 1,
            }
        }
    }

    /// "cuda" or "cpu", as the chosen platform says.
    fn device(&self, sh: &Shared) -> String {
        sh.mods.get(&self.platform, Some("platform")).ok().and_then(|m| m.device.clone()).unwrap_or_else(|| "cuda".into())
    }

    /// Replace `auto` by this machine's platform and profile, once the GPU query has answered.
    fn hardware(&mut self, sh: &Shared) {
        if self.platform == "auto" && sh.gpu_known() {
            // the last choice of "Run on" holds; a GPU that is gone since then does not
            let kept = sh.run_on.as_deref().filter(|d| *d == "cpu" || sh.gpu_usable());
            let kept = kept.and_then(|d| sh.mods.in_category("platform").find(|m| m.device.as_deref() == Some(d)));
            if let Some(m) = kept.or_else(|| loom_core::context::pick_platform(&sh.mods, "auto", &|| sh.gpu_line()).ok()) {
                self.platform = short(&m.id).to_string();
                self.fit_device(sh);
            }
        }
        if self.profile_from_gpu && self.platform != "auto" {
            self.profile = default_profile(sh, &self.device(sh));
        }
    }

    /// Modules that cannot run on the chosen platform give way to the first of their kind that can.
    fn fit_device(&mut self, sh: &Shared) {
        let device = self.device(sh);
        for (slot, choice) in self.slots.iter_mut() {
            if sh.mods.get(choice, Some(slot)).is_ok_and(|m| m.unusable(&device).is_some()) {
                if let Some(m) = sh.mods.in_category(slot).find(|m| m.unusable(&device).is_none()) {
                    *choice = short(&m.id).to_string();
                    for n in self.pipeline.iter().flat_map(|p| &p.nodes).filter(|n| n.slot.as_ref() == Some(slot)) {
                        if let Some(ov) = self.sets.get_mut(&n.id) {
                            ov.retain(|k, _| m.params.contains_key(k));
                        }
                    }
                }
            }
        }
    }

    fn replan(&mut self, sh: &Shared) {
        self.seen_gpu = sh.gpu_line();
        self.plan = self.request().map(|req| {
            let gpu = sh.gpu_line();
            plan_with_gpu(&sh.mods, &req, &move || gpu.clone()).map_err(|e| e.0)
        });
        if let Some(Ok(p)) = &self.plan {
            self.last_good = Some(p.nodes.clone());
        }
        self.dirty = false;
    }

    /// Returns the run directory when a run was started.
    pub fn ui(&mut self, root_ui: &mut egui::Ui, sh: &mut Shared) -> Option<PathBuf> {
        if (self.platform == "auto" && sh.gpu_known()) || (self.profile_from_gpu && self.seen_gpu != sh.gpu_line()) {
            // the GPU was detected after the form opened: switch to what fits it unless something was picked
            self.hardware(sh);
            self.dirty = true;
        }
        if self.dirty || (self.profile == "auto" && self.seen_gpu != sh.gpu_line()) {
            self.replan(sh);
        }
        let mut started = None;
        let trains = self.pipeline.as_ref().is_some_and(|p| p.trains());
        egui::Panel::bottom("start").show(root_ui, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.label("Run name");
                let r = ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(320.0));
                if r.changed() {
                    self.name_auto = false;
                    self.dirty = true;
                }
                if ui.small_button("new name").clicked() {
                    if let Some(pl) = &self.pipeline {
                        self.name = auto_name(pl);
                        self.name_auto = true;
                        self.dirty = true;
                    }
                }
                let exists = sh.root.join("data/out").join(self.name.trim()).join("run.json").exists();
                let ok = matches!(self.plan, Some(Ok(_))) && !exists;
                let b = ui.add_enabled(ok, egui::Button::new(RichText::new("▶  Start run").strong().size(16.0)));
                if b.clicked() {
                    match self.launch(sh, false) {
                        Ok(dir) => started = Some(dir),
                        Err(e) => sh.error(e),
                    }
                }
                if trains {
                    let b = ui.add_enabled(ok, egui::Button::new(RichText::new("⏩  Quick preview").size(16.0)));
                    let b = b.on_hover_text(
                        "Trains only briefly on small pictures, to see whether the recording works before the long run. \
                         The full version made from it keeps the steps before training, so they are not done twice.",
                    );
                    if b.clicked() {
                        match self.launch(sh, true) {
                            Ok(dir) => started = Some(dir),
                            Err(e) => sh.error(e),
                        }
                    }
                }
                if exists {
                    ui.colored_label(ORANGE, "a run with this name exists; pick another name (resume it from the Runs tab)");
                }
            });
            match &self.plan {
                Some(Err(e)) => {
                    ui.colored_label(RED, format!("✖ {e}"));
                }
                Some(Ok(p)) => {
                    let n = p.nodes.iter().filter(|n| n.job.is_some()).count();
                    ui.label(
                        RichText::new(format!(
                            "✔ plan resolved: {n} node(s) will run with {} / {}, output: {}",
                            short(&p.ctx.platform.id),
                            short(&p.ctx.profile.id),
                            rel(&sh.root, &p.run_dir)
                        ))
                        .color(style::GREEN),
                    );
                    // steps of this plan that the machine check found not ready (Setup tab)
                    let d = sh.doctor.lock().unwrap();
                    if let Some(r) = &d.report {
                        let mut bad: Vec<String> = vec![];
                        for n in p.nodes.iter().filter(|n| n.job.is_some()) {
                            if let Some(m) = r.modules.get(&n.module).filter(|m| !m.ok) {
                                let x = format!("{} ({})", n.module, m.missing.first().cloned().unwrap_or_default());
                                if !bad.contains(&x) {
                                    bad.push(x);
                                }
                            }
                        }
                        if !bad.is_empty() {
                            ui.colored_label(ORANGE, format!("⚠ not set up on this machine: {}. See the Setup tab.", bad.join(", ")));
                        }
                    }
                }
                None => {}
            }
            let plan = self.plan.as_ref().and_then(|p| p.as_ref().ok());
            if trains {
                self.memory.ui(ui, plan, &sh.root);
            }
            ui.add_space(4.0);
        });
        egui::CentralPanel::default().show(root_ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| self.form(ui, sh));
        });
        started
    }

    fn form(&mut self, ui: &mut egui::Ui, sh: &mut Shared) {
        let mut changed = false;
        let mut pipe_changed = false;
        ui.heading("What to make");
        let cur = self.current_setup();
        let cur_s = cur.and_then(|i| self.setups.get(i).cloned()).unwrap_or_default();
        let uniq = |v: Vec<String>| {
            let mut out: Vec<String> = Vec::new();
            for x in v {
                if !out.contains(&x) {
                    out.push(x);
                }
            }
            out
        };
        let froms = uniq(self.setups.iter().map(|s| s.from.clone()).collect());
        let others = instead(&self.setups, &cur_s);
        let mut pick: Option<usize> = None;
        // the outputs to list from now on; kept when the pipeline changes, where the new one has them
        let mut want = self.outputs.clone();
        egui::Grid::new("what").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("From").on_hover_text("the kind of recording, or a splat or mesh to convert");
            let r = egui::ComboBox::from_id_salt("from").width(300.0).selected_text(&cur_s.from).show_ui(ui, |ui| {
                for f in &froms {
                    if ui.selectable_label(*f == cur_s.from, f).clicked() && *f != cur_s.from {
                        pick = self.setups.iter().position(|s| &s.from == f);
                    }
                }
            });
            // with one setup there is no Setup row to say it
            let one = self.setups.iter().filter(|s| s.from == cur_s.from && s.to == cur_s.to).count() == 1 && cur_s.preset == self.preset;
            if one {
                style::hover(r.response, &cur_s.help);
            }
            ui.end_row();
            let options = self.pipeline.iter().flat_map(|p| &p.options);
            let help: IndexMap<&String, &String> = options.filter_map(|o| Some((o.output.as_ref()?, &o.help))).collect();
            let help = |o: &String| help.get(o).map_or("", |h| h.as_str());
            for (i, name) in self.outputs.iter().enumerate() {
                if i == 0 {
                    ui.label("To").on_hover_text("what the run makes");
                } else {
                    ui.label("");
                }
                ui.horizontal(|ui| {
                    let r = egui::ComboBox::from_id_salt(("to", i)).width(300.0).selected_text(name).show_ui(ui, |ui| {
                        for o in cur_s.outputs.iter().filter(|o| *o == name || !self.outputs.contains(o)) {
                            if style::hover(ui.selectable_label(o == name, o), help(o)).clicked() {
                                want[i] = o.clone();
                            }
                        }
                        if i == 0 && !others.is_empty() {
                            ui.separator();
                            for (o, setup) in &others {
                                if ui.selectable_label(false, o).on_hover_text("instead, not together with the ones above").clicked() {
                                    want = vec![o.clone()];
                                    pick = Some(*setup);
                                }
                            }
                        }
                    });
                    style::hover(r.response, help(name));
                    if self.outputs.len() > 1 && ui.button("✖").on_hover_text("do not make this one").clicked() {
                        want.remove(i);
                    }
                    if i + 1 == self.outputs.len() {
                        if let Some(next) = cur_s.outputs.iter().find(|o| !self.outputs.contains(o)) {
                            if ui.button(RichText::new("+").strong()).on_hover_text("make one more output").clicked() {
                                want.push(next.clone());
                            }
                        }
                    }
                });
                ui.end_row();
            }
            if !cur_s.to.is_empty() && !self.outputs.is_empty() && !self.outputs.contains(&cur_s.to) {
                let mut c = cur_s.to.chars();
                let to: String = c.next().into_iter().flat_map(char::to_lowercase).chain(c).collect();
                ui.label("");
                ui.label(RichText::new(format!("the {to} is made on the way and kept")).weak());
                ui.end_row();
            }
            if one {
                return;
            }
            ui.label("Setup").on_hover_text("the camera or sensor rig the recording comes from");
            let shown = if cur.is_some() && cur_s.preset != self.preset && !self.preset.is_empty() {
                format!("{}  + preset {}", cur_s.label, self.preset)
            } else {
                cur_s.label.clone()
            };
            let pipeline = self.pipeline.as_ref().map(|pl| format!("pipeline {}: {}", pl.stem(), pl.description)).unwrap_or_default();
            let r = egui::ComboBox::from_id_salt("setup").width(300.0).selected_text(shown).show_ui(ui, |ui| {
                for (i, s) in self.setups.iter().enumerate() {
                    if s.from == cur_s.from && s.to == cur_s.to {
                        let r = style::hover(ui.selectable_label(Some(i) == cur, &s.label), &s.help);
                        if r.clicked() && Some(i) != cur {
                            pick = Some(i);
                        }
                    }
                }
            });
            style::hover(r.response, &style::paragraphs(&[&cur_s.help, &pipeline]));
            ui.end_row();
        });
        if let Some(i) = pick {
            let s = self.setups[i].clone();
            if s.pipe != self.pipe_idx {
                self.pipe_idx = s.pipe;
                pipe_changed = true;
            }
            self.preset = s.preset.clone();
            changed = true;
        }
        if pipe_changed {
            // keep inputs both pipelines have (e.g. the bag when switching setup); the preset
            // comes with the setup
            let keep = self.inputs.clone();
            let preset = self.preset.clone();
            self.load_pipeline(sh, true);
            self.preset = preset;
            for (k, v) in keep {
                if let Some(slot) = self.inputs.get_mut(&k) {
                    *slot = v;
                }
            }
            if let Some(pl) = &self.pipeline {
                choose_outputs(pl, &want, &mut self.enable, &mut self.sets, &mut self.outputs);
            }
            return;
        }
        if let (true, Some(pl)) = (want != self.outputs, &self.pipeline) {
            choose_outputs(pl, &want, &mut self.enable, &mut self.sets, &mut self.outputs);
            changed = true;
        }
        if changed {
            self.dirty = true;
        }
        if let Some(e) = &self.pipe_error {
            ui.colored_label(RED, e);
            return;
        }
        let Some(pl) = self.pipeline.clone() else { return };

        ui.add_space(8.0);
        ui.heading("Inputs");
        if let Some(r) = self.picking.as_ref().and_then(|p| p.poll()) {
            let key = self.picking.take().map(|p| p.key).unwrap_or_default();
            if let Some(path) = r {
                self.inputs.insert(key, rel(&sh.root, &path));
                changed = true;
            }
        }
        let mut want_pick: Option<(String, bool, String)> = None;
        let picking = self.picking.as_ref().map(|p| p.key.clone());
        let bag = self.inputs.get("bag").map(|v| v.trim().to_string()).unwrap_or_default();
        egui::Grid::new("inputs").num_columns(4).spacing([10.0, 6.0]).show(ui, |ui| {
            for (name, spec) in &pl.inputs {
                style::hover(ui.label(RichText::new(name).strong()), &spec.help);
                ui.label(RichText::new(format!("{}{}", spec.kind, if spec.optional { " (optional)" } else { "" })).weak());
                let v = self.inputs.entry(name.clone()).or_default();
                ui.horizontal(|ui| {
                    let is_rig = spec.kind.trim_end_matches('?') == "rig_file";
                    if is_rig {
                        // a saved rig, or a new one
                        let shown = if v.trim().is_empty() { "Choose a rig" } else { v.as_str() }.to_string();
                        let r = egui::ComboBox::from_id_salt(("rig", name)).width(512.0).selected_text(shown).show_ui(ui, |ui| {
                            if ui
                                .selectable_label(false, RichText::new("New custom rig…").strong())
                                .on_hover_text("Describe a rig, starting from one of its recordings")
                                .clicked()
                            {
                                self.want_add_rig = Some(bag.clone());
                            }
                            ui.separator();
                            for f in &self.rig_files {
                                let label = if f.starts_with("local/") { f.clone() } else { format!("{f}  (example)") };
                                if ui.selectable_label(v == f, label).clicked() {
                                    *v = f.clone();
                                    changed = true;
                                }
                            }
                        });
                        style::hover(r.response, &spec.help);
                    } else if style::hover(ui.add(egui::TextEdit::singleline(v).desired_width(520.0).hint_text(&spec.help)), &spec.help).changed() {
                        changed = true;
                    }
                    if crate::pick::tool().is_some() {
                        let folder = crate::pick::is_folder_kind(&spec.kind);
                        let open = picking.as_deref() == Some(name.as_str());
                        let b = ui.add_enabled(
                            picking.is_none(),
                            egui::Button::new(if open {
                                "choosing…"
                            } else if folder {
                                "Choose folder…"
                            } else {
                                "Choose file…"
                            }),
                        );
                        if style::hover(b, &spec.help).clicked() {
                            want_pick = Some((name.clone(), folder, format!("{name}: {}", spec.help)));
                        }
                    }
                    if !is_rig {
                        ui.menu_button("data/in", |ui| {
                            if self.data_in.is_empty() {
                                ui.label("data/in is empty");
                            }
                            for f in &self.data_in {
                                if ui.button(f).clicked() {
                                    *v = format!("data/in/{f}");
                                    changed = true;
                                    ui.close();
                                }
                            }
                        });
                    }
                });
                let t = v.trim();
                if t.is_empty() {
                    ui.label(RichText::new(if spec.optional { "—" } else { "required" }).color(if spec.optional { GRAY } else { ORANGE }));
                } else if let Some(why) = loom_core::kinds::check(spec.kind.trim_end_matches('?'), t) {
                    ui.label(RichText::new(why).color(RED));
                } else {
                    ui.label(RichText::new("✔").color(style::GREEN));
                }
                ui.end_row();
            }
        });
        if let Some((key, folder, title)) = want_pick {
            let cur = self.inputs.get(&key).map(|v| v.trim()).filter(|v| !v.is_empty()).map(|v| sh.root.join(loom_core::util::expand_user(v)));
            let rig = pl.inputs.get(&key).is_some_and(|s| s.kind.trim_end_matches('?') == "rig_file");
            let fallback = if !rig {
                sh.root.join("data/in")
            } else if sh.root.join("local/rigs").is_dir() {
                sh.root.join("local/rigs")
            } else {
                sh.root.join("rigs/examples")
            };
            let start = cur.and_then(|p| if p.is_dir() { Some(p) } else { p.parent().map(Path::to_path_buf) }).filter(|p| p.is_dir()).unwrap_or(fallback);
            self.picking = crate::pick::start(ui.ctx(), &key, folder, &title, &start);
        }

        changed |= self.controls_ui(ui, sh, &pl);

        ui.add_space(8.0);
        ui.heading("Run on");
        egui::Grid::new("hw").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            ui.label("Device");
            ui.horizontal(|ui| {
                let no_gpu = sh.gpu_known() && !sh.gpu_usable();
                let mut switched = false;
                let mut ps: Vec<_> = sh.mods.in_category("platform").cloned().collect();
                ps.sort_by_key(|m| m.device.as_deref() == Some("cpu"));
                for m in &ps {
                    let cpu = m.device.as_deref() == Some("cpu");
                    let usable = cpu || !no_gpu;
                    let alone = ps.iter().filter(|o| o.device == m.device).count() == 1;
                    let label = match (cpu, alone) {
                        (true, true) => "CPU".to_string(),
                        (false, true) => "GPU".to_string(),
                        (_, false) => m.name.clone(),
                    };
                    let r = ui.add_enabled(usable, egui::RadioButton::new(self.platform == short(&m.id), label));
                    let slow = match (cpu, pl.trains()) {
                        (true, true) => "Much slower than the GPU, with smaller pictures and a lighter splat.",
                        (true, false) => "Slower than the GPU.",
                        _ => "",
                    };
                    let r = r.on_hover_text(style::paragraphs(&[&m.description, slow])).on_disabled_hover_text(if sh.gpu_line().is_empty() {
                        "no NVIDIA GPU found (nvidia-smi)"
                    } else {
                        "this GPU is too old for CUDA 13"
                    });
                    if r.clicked() && self.platform != short(&m.id) {
                        self.platform = short(&m.id).to_string();
                        sh.remember_run_on(m.device.as_deref().unwrap_or("cuda"));
                        switched = true;
                    }
                }
                let gpu = sh.gpu_name();
                let found = match (self.device(sh) == "cpu", gpu.is_empty()) {
                    (true, true) => "no NVIDIA GPU found".to_string(),
                    (true, false) if no_gpu => format!("{gpu} is too old (GTX 16 / RTX 20 series or newer)"),
                    (true, false) => String::new(),
                    (false, _) => gpu,
                };
                if !found.is_empty() {
                    ui.label(RichText::new(found).weak());
                }
                if switched {
                    self.profile_from_gpu = true;
                    self.hardware(sh);
                    self.fit_device(sh);
                    changed = true;
                }
            });
            ui.end_row();
            ui.label("Profile");
            ui.horizontal(|ui| {
                let mut ps: Vec<_> = sh.mods.in_category("profiles").collect();
                ps.sort_by_key(|m| (m.gpu_vram.unwrap_or(u64::MAX), m.id.clone()));
                let device = self.device(sh);
                ps.retain(|m| m.unusable(&device).is_none());
                let names: Vec<&str> = ps.iter().map(|m| m.name.as_str()).collect();
                for m in &ps {
                    let r = ui.radio_value(&mut self.profile, short(&m.id).to_string(), brief(&m.name, &names));
                    if style::hover(r, &style::paragraphs(&[&m.name, &m.description])).changed() {
                        self.profile_from_gpu = false;
                        changed = true;
                    }
                }
                let line = sh.gpu_line();
                if !line.is_empty() && device == "cuda" {
                    match loom_core::context::pick_profile(&sh.mods, "auto", &|| line.clone()) {
                        Ok((m, how)) => ui
                            .label(RichText::new(format!("this GPU: {}", brief(&m.name, &names))).weak())
                            .on_hover_text(style::paragraphs(&[&format!("{} ({how})", m.name), &m.description])),
                        Err(_) => ui.label(RichText::new("no profile fits this GPU; pick one").color(ORANGE)),
                    };
                    let has = loom_core::util::GpuInfo::parse(&line).vram_mib;
                    let made_for = sh.mods.get(&self.profile, Some("profiles")).ok().and_then(|m| m.gpu_vram);
                    if let Some((has, made_for)) = has.zip(made_for).filter(|(h, p)| *p as f64 > *h as f64 * 1.15) {
                        let g = |mib: u64| (mib as f64 / 1024.0).round();
                        ui.label(RichText::new(format!("⚠ made for a {} GB card, yours has {} GB", g(made_for), g(has))).color(ORANGE));
                    }
                }
            });
            ui.end_row();
        });

        if self.slots.keys().any(|k| k != "fusion") {
            ui.add_space(8.0);
            ui.heading("Modules");
            egui::Grid::new("slots").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                let mut switched: Vec<(String, String)> = Vec::new();
                let device = self.device(sh);
                for (slot, choice) in self.slots.iter_mut() {
                    if slot == "fusion" {
                        continue;
                    }
                    ui.label(slot.as_str());
                    ui.horizontal(|ui| {
                        for m in sh.mods.in_category(slot) {
                            let why = m.unusable(&device);
                            let r = ui.add_enabled(why.is_none(), egui::RadioButton::new(choice.as_str() == short(&m.id), &m.name));
                            let r = style::hover(r, &style::paragraphs(&[&m.description, &why.unwrap_or_default()]));
                            if r.clicked() && choice.as_str() != short(&m.id) {
                                *choice = short(&m.id).to_string();
                                changed = true;
                                switched.push((slot.clone(), m.id.clone()));
                            }
                        }
                    });
                    ui.end_row();
                }
                // edits of params the newly selected module does not have would block the plan
                for (slot, mid) in switched {
                    let Some(m) = sh.mods.map.get(&mid) else { continue };
                    let mut dropped = Vec::new();
                    for n in pl.nodes.iter().filter(|n| n.slot.as_deref() == Some(slot.as_str())) {
                        if let Some(ov) = self.sets.get_mut(&n.id) {
                            ov.retain(|k, _| {
                                let keep = m.params.contains_key(k);
                                if !keep {
                                    dropped.push(format!("{}.{k}", n.id));
                                }
                                keep
                            });
                        }
                    }
                    self.sets.retain(|_, v| !v.is_empty());
                    if !dropped.is_empty() {
                        sh.note(format!("{} has no {}; those edits were removed", m.name, dropped.join(", ")));
                    }
                }
            });
        }

        // options with an output are under To
        if pl.options.iter().any(|o| o.output.is_none()) {
            ui.add_space(8.0);
            ui.heading("Reconstruction options");
            // module a node runs: its own, or the module chosen for its slot
            let module_of = |id: &str| -> Option<String> {
                let n = pl.nodes.iter().find(|n| n.id == id)?;
                n.module.clone().or_else(|| n.slot.as_ref().and_then(|s| self.slots.get(s).map(|c| format!("{s}.{c}"))))
            };
            let mut toggles: Vec<(usize, bool)> = Vec::new();
            egui::Grid::new("options").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                for (i, o) in pl.options.iter().enumerate().filter(|(_, o)| o.output.is_none()) {
                    // every param it sets must exist in the module that node runs now
                    let missing: Vec<String> = o
                        .set
                        .iter()
                        .filter(|(n, k, _)| module_of(n).and_then(|m| sh.mods.map.get(&m)).map(|m| !m.params.contains_key(k)).unwrap_or(true))
                        .map(|(n, _, _)| module_of(n).unwrap_or_default())
                        .collect();
                    let mut b = option_on(o, &self.enable, &self.sets);
                    let ok = missing.is_empty();
                    if !ok && o.enable.iter().any(|e| self.enable.contains(e)) {
                        toggles.push((i, false)); // its steps only feed params this trainer lacks
                    }
                    let r = ui.add_enabled(ok, egui::Checkbox::new(&mut b, RichText::new(&o.label).strong()));
                    let why = if ok { String::new() } else { format!("not supported by {}", missing.join(", ")) };
                    let r = style::hover(r, &style::paragraphs(&[&o.help, &why]));
                    if r.changed() {
                        toggles.push((i, b));
                    }
                    ui.label(RichText::new(why).weak());
                    ui.end_row();
                }
            });
            for (i, b) in toggles {
                set_option(&pl, i, b, &mut self.enable, &mut self.sets);
                changed = true;
            }
        }

        ui.add_space(8.0);
        let nedits: usize = self.sets.values().map(|m| m.len()).sum();
        let title = if nedits > 0 {
            format!("Advanced: every step and its parameters   ({nedits} edited)")
        } else {
            "Advanced: every step and its parameters".to_string()
        };
        let advanced = egui::CollapsingHeader::new(RichText::new(title).heading()).id_salt("advanced").default_open(nedits > 0).show(ui, |ui| {
        ui.checkbox(&mut self.fresh, "Run every step again")
            .on_hover_text("Normally steps an earlier run finished with the same settings and inputs are reused, so another trainer starts right away on the same images. Training and scoring always run.");
        let plan_nodes = match &self.plan {
            Some(Ok(p)) => Some(p.nodes.clone()),
            _ => self.last_good.clone(),
        };
        for n in &pl.nodes {
            let pn = plan_nodes.as_ref().and_then(|v| v.iter().find(|x| x.id == n.id).cloned());
            let module = pn.as_ref().map(|p| p.module.clone()).unwrap_or_else(|| {
                n.module.clone().or_else(|| n.slot.as_ref().and_then(|s| self.slots.get(s)).map(|c| format!("{}.{c}", n.slot.as_ref().unwrap()))).unwrap_or_default()
            });
            ui.horizontal(|ui| {
                if n.optional {
                    let mut on = self.enable.contains(&n.id);
                    if ui.checkbox(&mut on, "").on_hover_text("optional node: run it").changed() {
                        if on { self.enable.push(n.id.clone()) } else { self.enable.retain(|x| x != &n.id) }
                        changed = true;
                    }
                } else {
                    ui.add_space(24.0);
                }
                let active = pn.as_ref().map(|p| p.state != "disabled").unwrap_or(!n.optional || self.enable.contains(&n.id));
                let nsets = self.sets.get(&n.id).map(|m| m.len()).unwrap_or(0);
                let edited = if nsets > 0 { format!("   ({nsets} edited)") } else { String::new() };
                let title = RichText::new(format!("{}   {}:{}{edited}", n.id, module, n.entry)).strong().color(if active { ui.visuals().text_color() } else { GRAY });
                egui::CollapsingHeader::new(title).id_salt(("node", &n.id)).default_open(false).show(ui, |ui| {
                    let Some(pn) = &pn else {
                        ui.label(RichText::new("resolve the errors above to see params").weak());
                        return;
                    };
                    let Some(resolved) = &pn.resolved else {
                        ui.label(RichText::new("disabled").weak());
                        return;
                    };
                    let Some(m) = sh.mods.map.get(&pn.module) else { return };
                    if let Some(job) = &pn.job {
                        for (k, v) in &job.inputs {
                            ui.label(RichText::new(format!("in {k} = {}", rel(&sh.root, Path::new(v)))).monospace().weak());
                        }
                    }
                    egui::Grid::new(("params", &n.id)).num_columns(4).striped(true).spacing([10.0, 4.0]).show(ui, |ui| {
                        for (pname, (val, src)) in resolved {
                            let spec = &m.params[pname];
                            let help = format!("{} ({})", spec.help, spec.kind);
                            let help = help.trim();
                            ui.label(pname).on_hover_text(help);
                            let ov = self.sets.entry(n.id.clone()).or_default();
                            let mut text = ov.get(pname).cloned().unwrap_or_else(|| val.edit_str());
                            let before = text.clone();
                            match spec.kind.as_str() {
                                "bool" => {
                                    let mut b = matches!(text.to_lowercase().as_str(), "1" | "true" | "yes" | "on");
                                    if ui.checkbox(&mut b, "").on_hover_text(help).changed() {
                                        text = if b { "true".into() } else { "false".into() };
                                    }
                                }
                                "enum" => {
                                    egui::ComboBox::from_id_salt(("enum", &n.id, pname)).selected_text(text.clone()).show_ui(ui, |ui| {
                                        for c in &spec.choices {
                                            ui.selectable_value(&mut text, c.clone(), c);
                                        }
                                    }).response.on_hover_text(help);
                                }
                                _ => {
                                    ui.add(egui::TextEdit::singleline(&mut text).desired_width(220.0)).on_hover_text(help);
                                }
                            }
                            if text != before {
                                ov.insert(pname.clone(), text);
                                changed = true;
                            }
                            let srcl = RichText::new(src.label()).small();
                            ui.label(match src {
                                Source::Set => srcl.color(ORANGE),
                                Source::Default => srcl.weak(),
                                _ => srcl.color(style::BLUE),
                            });
                            if ov.contains_key(pname) {
                                if ui.small_button("reset").clicked() {
                                    ov.shift_remove(pname);
                                    changed = true;
                                }
                            } else {
                                ui.label("");
                            }
                            ui.end_row();
                        }
                    });
                    self.sets.retain(|_, v| !v.is_empty());
                });
            });
        }
        });
        advanced.header_response.on_hover_text(
            "Not needed for a first run: the choices above set these. Values show where they come from: default < profile < pipeline < preset < set (your edit).",
        );
        if changed {
            // a step switched on or off under Advanced can be an output
            sync_outputs(&pl, &mut self.enable, &mut self.sets, &mut self.outputs);
            self.dirty = true;
        }
    }

    /// The simple controls the chosen modules offer; returns true when one was changed.
    fn controls_ui(&mut self, ui: &mut egui::Ui, sh: &Shared, pl: &Pipeline) -> bool {
        let offered = control::offered(&sh.mods, pl, &self.slots, &self.profile);
        // a trainer without a control must not get the choice made for another one
        let n = self.controls.len();
        self.controls.retain(|k, v| offered.iter().any(|(c, _)| c.id == *k && c.choices.iter().any(|x| x.id == *v)));
        let mut changed = self.controls.len() != n;
        if offered.is_empty() {
            return changed;
        }
        ui.add_space(8.0);
        ui.heading("Result");
        egui::Grid::new("controls").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
            for (c, differs) in &offered {
                style::hover(ui.label(&c.label), &c.help);
                let now = self.controls.get(&c.id).cloned().unwrap_or_else(|| c.default().id.clone());
                ui.horizontal(|ui| {
                    for (x, differs) in c.choices.iter().zip(differs) {
                        let r = ui.add_enabled(*differs, egui::RadioButton::new(now == x.id, &x.label));
                        let why = if *differs { "" } else { "no difference on this machine: its profile is there already" };
                        let r = style::hover(r, &style::paragraphs(&[&x.help, why]));
                        if r.clicked() && now != x.id {
                            if x.set.is_empty() {
                                self.controls.shift_remove(&c.id);
                            } else {
                                self.controls.insert(c.id.clone(), x.id.clone());
                            }
                            changed = true;
                        }
                    }
                });
                ui.end_row();
            }
        });
        changed
    }

    fn launch(&mut self, sh: &mut Shared, preview: bool) -> Result<PathBuf, String> {
        if self.name_auto {
            if let Some(pl) = &self.pipeline {
                self.name = auto_name(pl);
            }
        }
        self.replan(sh);
        let mut req = self.request().ok_or("no pipeline")?;
        let plan = match &self.plan {
            Some(Ok(p)) => p.clone(),
            Some(Err(e)) => return Err(e.clone()),
            None => return Err("no plan".into()),
        };
        let (mut name, mut dir) = (plan.name.clone(), plan.run_dir.clone());
        if preview {
            (name, dir) = free_name(&sh.root, &format!("{name}{PREVIEW}"));
            req.name = Some(name.clone());
            req.preview = true;
        }
        if dir.join("run.json").exists() {
            return Err(format!("{} already exists", rel(&sh.root, &dir)));
        }
        let child = spawn_runner(&sh.root, &req, &dir)?;
        sh.note(format!("started {name} (runner pid {})", child.id()));
        self.children.push((name, child, dir.join("runner.log")));
        if self.name_auto {
            self.name = auto_name(&plan.pipeline);
        }
        self.dirty = true;
        Ok(dir)
    }
}

/// A profile's name up to the examples in brackets ("24 GB (RTX 4090)" -> "24 GB"), unless another
/// one would then read the same.
fn brief<'a>(name: &'a str, all: &[&str]) -> &'a str {
    let short = name.split(" (").next().unwrap_or(name);
    if all.iter().filter(|n| n.split(" (").next() == Some(short)).count() > 1 {
        name
    } else {
        short
    }
}

/// The profile `auto` gives this GPU (by name or VRAM); before the GPU is known, or without one,
/// the smallest profile.
fn default_profile(sh: &Shared, device: &str) -> String {
    let line = sh.gpu_line();
    if let Ok((m, _)) = loom_core::context::pick_profile_on(&sh.mods, device, "auto", &|| line.clone()) {
        return short(&m.id).to_string();
    }
    let mut ps: Vec<_> = sh.mods.in_category("profiles").collect();
    ps.sort_by_key(|m| m.gpu_vram.unwrap_or(u64::MAX));
    ps.first().map(|m| short(&m.id).to_string()).unwrap_or_else(|| "rtx4060".into())
}

/// Ending of the run names of quick previews.
pub const PREVIEW: &str = "_preview";

/// `name`, or `name_2`, ... if there is a run of that name.
pub fn free_name(root: &Path, name: &str) -> (String, PathBuf) {
    let dir = |n: &str| root.join("data/out").join(n);
    let n = (1..).map(|i| if i == 1 { name.to_string() } else { format!("{name}_{i}") }).find(|n| !dir(n).exists()).unwrap();
    let d = dir(&n);
    (n, d)
}

fn auto_name(pl: &Pipeline) -> String {
    format!("{}_{}", pl.stem(), chrono::Local::now().format("%Y%m%d_%H%M%S"))
}

/// Entries of data/in, plus recordings one folder down (data/in/<dataset>/<recording>).
fn list_data_in(root: &Path) -> Vec<String> {
    let names = |d: &Path| -> Vec<String> {
        std::fs::read_dir(d)
            .map(|d| d.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).filter(|n| !n.starts_with('.')).collect())
            .unwrap_or_default()
    };
    let base = root.join("data/in");
    let mut v = Vec::new();
    for n in names(&base) {
        let p = base.join(&n);
        if p.is_dir() && !p.join("metadata.yaml").exists() {
            v.extend(names(&p).into_iter().filter(|c| loom_core::kinds::check("ros2bag", &p.join(c).to_string_lossy()).is_none()).map(|c| format!("{n}/{c}")));
        }
        v.push(n);
    }
    v.sort();
    v
}

/// Rig files: local/rigs/**.toml first (yours), then rigs/examples/*.toml.
fn list_rig_files(root: &Path) -> Vec<String> {
    let mut v = Vec::new();
    for d in ["local/rigs", "rigs/examples"] {
        let mut found: Vec<String> = walk_toml(&root.join(d)).into_iter().filter_map(|p| p.strip_prefix(root).ok().map(|r| r.display().to_string())).collect();
        found.sort();
        v.extend(found);
    }
    v
}

fn walk_toml(d: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
        let p = e.path();
        if p.is_dir() {
            out.extend(walk_toml(&p));
        } else if p.extension().is_some_and(|x| x == "toml") && loom_core::kinds::check("rig_file", &p.to_string_lossy()).is_none() {
            out.push(p);
        }
    }
    out
}

/// Start `loom-cli` with `req` as a detached process (own session) logging to `<run>/runner.log`.
pub fn spawn_runner(root: &Path, req: &Request, dir: &Path) -> Result<Child, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?.with_file_name(loom_core::sys::exe("loom-cli"));
    if !exe.exists() {
        return Err(format!("{} not found (build the whole workspace: cargo build --release)", exe.display()));
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let log = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("runner.log")).map_err(|e| e.to_string())?;
    let log2 = log.try_clone().map_err(|e| e.to_string())?;
    let mut cmd = Command::new(&exe);
    cmd.args(req.to_args()).current_dir(root).stdin(Stdio::null()).stdout(log).stderr(log2);
    // detached: own session, so closing the app (or its terminal) never stops the run
    loom_core::sys::spawn_detached(&mut cmd).map_err(|e| format!("start {}: {e}", exe.display()))
}

impl NewRun {
    /// Keep track of a runner started elsewhere (Resume), so its exit is reported.
    pub fn adopt(&mut self, name: String, child: Child, log: PathBuf) {
        self.children.push((name, child, log));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLY: &str = "Splat (.ply)";
    const GLB: &str = "Mesh (.glb)";
    const SOG: &str = "Web splat (.sog)";

    /// The part of the form that To works on.
    struct Form {
        pl: Pipeline,
        enable: Vec<String>,
        sets: Sets,
        rows: Vec<String>,
    }

    impl Form {
        /// A pipeline of the repo with its defaults, then these steps on, as a loaded run has them.
        fn new(stem: &str, enable: &[&str]) -> Form {
            let f = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pipelines").join(format!("{stem}.toml"));
            let pl = Pipeline::load(&f).unwrap();
            let mut on: Vec<String> = pl.nodes.iter().filter(|n| n.enabled).map(|n| n.id.clone()).collect();
            on.extend(enable.iter().map(|s| s.to_string()));
            let mut f = Form { pl, enable: on, sets: Sets::new(), rows: vec![] };
            f.sync();
            f
        }
        fn sync(&mut self) {
            sync_outputs(&self.pl, &mut self.enable, &mut self.sets, &mut self.rows);
        }
        fn choose(&mut self, want: &[&str]) {
            let want: Vec<String> = want.iter().map(|s| s.to_string()).collect();
            choose_outputs(&self.pl, &want, &mut self.enable, &mut self.sets, &mut self.rows);
        }
        fn on(&self, id: &str) -> bool {
            self.enable.iter().any(|e| e == id)
        }
    }

    #[test]
    fn rows_follow_the_steps_of_a_loaded_run() {
        assert_eq!(Form::new("video_to_splat", &[]).rows, [PLY]);
        assert_eq!(Form::new("video_to_splat", &["sog", "mesh"]).rows, [PLY, GLB, SOG]);
        assert_eq!(Form::new("convert_ply", &[]).rows, [SOG]);
        assert_eq!(Form::new("rig_check", &[]).rows, ["Calibration check (30 s)"]);
    }

    #[test]
    fn choosing_outputs_switches_their_steps() {
        let mut f = Form::new("video_to_splat", &[]);
        f.choose(&[SOG]);
        assert_eq!((f.rows.clone(), f.on("sog"), f.on("mesh"), f.on("upright")), (vec![SOG.to_string()], true, false, true));
        f.sync(); // the splat stays off the list
        assert_eq!(f.rows, [SOG]);
        f.choose(&[GLB, PLY]);
        assert_eq!((f.rows.clone(), f.on("sog"), f.on("mesh")), (vec![GLB.to_string(), PLY.to_string()], false, true));
        // what another pipeline has and this one does not
        f.choose(&["Dataset (train later)"]);
        assert_eq!(f.rows, [GLB, PLY]);
        let mut f = Form::new("convert_ply", &[]);
        f.choose(&[PLY, GLB]);
        assert_eq!((f.rows.clone(), f.on("sog"), f.on("mesh")), (vec![GLB.to_string()], false, true));
    }

    #[test]
    fn one_output_is_always_left() {
        // the last one switched off under Advanced
        let mut f = Form::new("video_to_splat", &[]);
        f.choose(&[SOG]);
        f.enable.retain(|e| e != "sog");
        f.sync();
        assert_eq!(f.rows, [PLY]);
        let mut f = Form::new("convert_ply", &[]);
        f.enable.clear();
        f.sync();
        assert_eq!((f.rows.clone(), f.on("sog")), (vec![SOG.to_string()], true));
    }

    #[test]
    fn reload_keeps_what_was_switched_off() {
        let mut f = Form::new("convert_ply", &[]);
        let (mut known, mut enable) = (vec![], vec![]);
        default_steps(&f.pl, &mut known, &mut enable); // first load
        assert_eq!(enable, ["sog"]);
        enable = vec!["mesh".into(), "gone".into()];
        default_steps(&f.pl, &mut known, &mut enable);
        assert_eq!(enable, ["mesh"]);
        f.enable = enable.clone();
        f.sync();
        assert_eq!(f.rows, [GLB]);
        // a step that is new in the file
        known.retain(|k| k != "sog");
        default_steps(&f.pl, &mut known, &mut enable);
        assert_eq!(enable, ["mesh", "sog"]);
    }

    #[test]
    fn options_share_a_step() {
        let mut f = Form::new("video_to_splat", &[]);
        let at = |f: &Form, id: &str| f.pl.options.iter().position(|o| o.id == id).unwrap();
        let (sky, movers) = (at(&f, "sky"), at(&f, "movers"));
        for (i, on, clean) in [(sky, true, true), (movers, true, true), (sky, false, true), (movers, false, false)] {
            set_option(&f.pl, i, on, &mut f.enable, &mut f.sets);
            assert_eq!((option_on(&f.pl.options[i], &f.enable, &f.sets), f.on("clean")), (on, clean));
        }
        assert!(f.sets.is_empty());
    }

    #[test]
    fn other_kinds_of_pipeline_are_offered_instead() {
        let setup = |stem: &str| {
            let pl = Form::new(stem, &[]).pl;
            Setup { from: pl.menu.from.clone(), to: pl.always().unwrap_or_default(), outputs: pl.outputs(), ..Default::default() }
        };
        let all = ["video_to_splat", "rig_to_splat", "ros2bag_to_splat", "rig_check", "rig_to_dataset"].map(setup);
        let names = |i: usize| instead(&all, &all[i]).into_iter().collect::<Vec<_>>();
        assert!(names(0).is_empty());
        assert_eq!(names(1), [("Calibration check (30 s)".to_string(), 3), ("Dataset (train later)".to_string(), 4)]);
        assert_eq!(names(4).iter().map(|(o, i)| (o.as_str(), *i)).collect::<Vec<_>>(), [(PLY, 1), (GLB, 1), (SOG, 1), ("Calibration check (30 s)", 3)]);
    }

    #[test]
    fn profiles_show_their_size_only() {
        let all = ["8 GB (RTX 4060)", "12 GB", "32 GB (RTX 5090), more detail"];
        assert_eq!(all.map(|n| super::brief(n, &all)), ["8 GB", "12 GB", "32 GB"]);
        let twice = ["8 GB (RTX 4060)", "8 GB (mine)"];
        assert_eq!(twice.map(|n| super::brief(n, &twice)), twice);
    }
}
