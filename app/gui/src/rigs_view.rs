//! "Rigs": the rig files there are, and the Add rig wizard that writes a new one.
//!
//! 1. Recording: pick a recording of the rig; `fusion.rig:scan` lists its topics and suggests
//!    the sensors (point clouds = LiDAR, Imu = IMU, colour images = cameras).
//! 2. Sensors: tick, name and describe them; calibration comes from the recording's /tf_static
//!    and camera_info where it has them, else it is typed in.
//! 3. Save to local/rigs/<name>.toml, then test it on the first 30 s (pipelines/rig_check.toml)
//!    and look at the calibration check picture.
use crate::style::{GRAY, GREEN, ORANGE, RED};
use crate::{rel, Shared};
use eframe::egui::{self, RichText};
use loom_core::plan::Request;
use serde_json::Value as J;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{channel, Receiver};

const MODELS: [&str; 3] = ["pinhole", "fisheye", "equirect"];
const LIDAR: &str = "sensor_msgs/msg/PointCloud2";
const IMU: &str = "sensor_msgs/msg/Imu";
const IMAGES: [&str; 3] = ["sensor_msgs/msg/Image", "sensor_msgs/msg/CompressedImage", "foxglove_msgs/msg/CompressedVideo"];

#[derive(Clone)]
struct Sensor {
    on: bool,
    id: String,
    kind: String,
    topic: String,
    frame: String,
    model: String,
    camera_info: Option<String>,
    size: (u64, u64),
    /// typed-in intrinsics (fx, fy, cx, cy) and extrinsic (x, y, z, roll, pitch, yaw)
    k: [String; 4],
    xyz_rpy: [String; 6],
    /// use the typed extrinsic even if /tf_static has one
    manual: bool,
    /// IMU: acceleration reported in g (Livox and others), scaled by 9.80665
    accel_g: bool,
    /// camera frame axes: optical (x right, y down, z forward) or ros (x forward, y left, z up)
    axes: String,
}

#[derive(Default)]
struct Scan {
    seconds: f64,
    topics: Vec<J>,
    edges: Vec<(String, String)>,
    /// the scan's first guess at the sensors
    suggested: Vec<J>,
}

#[derive(Default)]
pub struct RigsView {
    pub wizard: bool,
    bag: String,
    name: String,
    scanning: Option<Receiver<Result<Scan, String>>>,
    scan: Option<Scan>,
    sensors: Vec<Sensor>,
    error: Option<String>,
    saved: Option<PathBuf>,
    /// the rig_check run: folder, runner process
    test: Option<(PathBuf, Option<Child>)>,
    test_state: String,
    check: Option<(PathBuf, egui::TextureHandle)>,
    picking: Option<crate::pick::Picking>,
    /// LOOM_STUDIO_RIG_TEST: save and test as soon as the recording is read (screenshots, checks)
    auto_test: bool,
    rigs: Vec<String>,
    last_list: Option<std::time::Instant>,
}

fn s<'a>(v: &'a J, k: &str) -> &'a str {
    v.get(k).and_then(J::as_str).unwrap_or("")
}

fn slug(x: &str) -> String {
    let t: String = x.trim().to_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '-' }).collect();
    t.split('-').filter(|p| !p.is_empty()).collect::<Vec<_>>().join("-")
}

fn q(x: &str) -> String {
    format!("\"{}\"", x.replace('\\', "\\\\").replace('"', "\\\""))
}

/// Frames connected to `from` through the static transforms (either direction).
fn reachable(edges: &[(String, String)], from: &str) -> HashSet<String> {
    let mut nb: HashMap<&str, Vec<&str>> = HashMap::new();
    for (a, b) in edges {
        nb.entry(a).or_default().push(b);
        nb.entry(b).or_default().push(a);
    }
    let mut seen = HashSet::from([from.to_string()]);
    let mut todo = VecDeque::from([from.to_string()]);
    while let Some(f) = todo.pop_front() {
        for g in nb.get(f.as_str()).cloned().unwrap_or_default() {
            if seen.insert(g.to_string()) {
                todo.push_back(g.to_string());
            }
        }
    }
    seen
}

fn list_rigs(root: &Path) -> Vec<String> {
    let mut v = Vec::new();
    for d in ["local/rigs", "rigs/examples"] {
        let mut f: Vec<String> = std::fs::read_dir(root.join(d))
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "toml"))
            .map(|p| rel(root, &p))
            .collect();
        f.sort();
        v.extend(f);
    }
    v
}

fn loom_cli() -> PathBuf {
    std::env::current_exe().map(|e| e.with_file_name("loom-cli")).unwrap_or_else(|_| PathBuf::from("loom-cli"))
}

/// Run `fusion.rig:scan` on a recording (in a thread) and read its scan.json.
fn start_scan(ctx: &egui::Context, root: &Path, bag: &Path) -> Receiver<Result<Scan, String>> {
    let (tx, rx) = channel();
    let out = root.join("data/out/.rig-scan").join(chrono::Local::now().format("%Y%m%d_%H%M%S").to_string());
    let (root, bag, ctx) = (root.to_path_buf(), bag.to_path_buf(), ctx.clone());
    std::thread::spawn(move || {
        let r = Command::new(loom_cli())
            .args(["run", "fusion.rig:scan", "--in"])
            .arg(format!("bag={}", bag.display()))
            .arg("--out")
            .arg(&out)
            .current_dir(&root)
            .stdin(Stdio::null())
            .output();
        let res = match r {
            Err(e) => Err(format!("could not start loom-cli: {e}")),
            Ok(o) if !o.status.success() => {
                let tail: Vec<String> =
                    String::from_utf8_lossy(&o.stderr).lines().chain(String::from_utf8_lossy(&o.stdout).lines()).map(str::to_string).collect();
                let tail = tail.iter().rev().filter(|l| !l.trim().is_empty() && !l.starts_with("    LOOM_")).take(6).cloned().collect::<Vec<_>>();
                Err(format!("reading the recording failed:\n{}", tail.into_iter().rev().collect::<Vec<_>>().join("\n")))
            }
            Ok(_) => std::fs::read_to_string(out.join("scan.json"))
                .map_err(|e| e.to_string())
                .and_then(|t| serde_json::from_str::<J>(&t).map_err(|e| e.to_string()))
                .map(|j| Scan {
                    seconds: j.get("seconds").and_then(J::as_f64).unwrap_or(0.0),
                    topics: j.get("topics").and_then(J::as_array).cloned().unwrap_or_default(),
                    edges: j
                        .get("tf_edges")
                        .and_then(J::as_array)
                        .map(|a| a.iter().filter_map(|e| Some((e.get(0)?.as_str()?.to_string(), e.get(1)?.as_str()?.to_string()))).collect())
                        .unwrap_or_default(),
                    suggested: j.get("sensors").and_then(J::as_array).cloned().unwrap_or_default(),
                }),
        };
        let _ = tx.send(res);
        ctx.request_repaint();
    });
    rx
}

impl Scan {
    fn topic(&self, name: &str) -> Option<&J> {
        self.topics.iter().find(|t| s(t, "topic") == name)
    }
}

fn sensor_from(v: &J, on: bool) -> Sensor {
    Sensor {
        on,
        id: s(v, "id").to_string(),
        kind: s(v, "type").to_string(),
        topic: s(v, "topic").to_string(),
        frame: s(v, "frame").to_string(),
        model: v.get("model").and_then(J::as_str).unwrap_or("pinhole").to_string(),
        camera_info: v.get("camera_info_topic").and_then(J::as_str).map(str::to_string),
        size: (v.get("width").and_then(J::as_u64).unwrap_or(0), v.get("height").and_then(J::as_u64).unwrap_or(0)),
        k: Default::default(),
        xyz_rpy: ["0", "0", "0", "0", "0", "0"].map(String::from),
        manual: false,
        accel_g: false,
        axes: "optical".into(),
    }
}

impl RigsView {
    pub fn open_wizard(&mut self) {
        *self = RigsView { wizard: true, rigs: std::mem::take(&mut self.rigs), ..Default::default() };
    }

    /// Reading a recording or testing a rig: the app redraws often.
    pub fn busy(&self) -> bool {
        self.scanning.is_some() || (self.test.is_some() && self.check.is_none() && !matches!(self.test_state.as_str(), "failed" | "interrupted" | "cancelled"))
    }

    /// Open the wizard on this recording and start reading it (LOOM_STUDIO_RIG_BAG).
    pub fn start_with(&mut self, ctx: &egui::Context, root: &Path, bag: &str) {
        self.open_wizard();
        self.bag = bag.to_string();
        self.scanning = Some(start_scan(ctx, root, &root.join(bag)));
    }

    /// Returns a request when the user wants to use a rig in New run.
    pub fn ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared) -> Option<Request> {
        if self.last_list.is_none_or(|t| t.elapsed().as_secs() >= 3) {
            self.rigs = list_rigs(&sh.root);
            self.last_list = Some(std::time::Instant::now());
        }
        let mut out = None;
        egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            egui::Frame::new().inner_margin(8.0).show(ui, |ui| {
                if !self.wizard {
                    out = self.list_ui(ui, sh);
                } else {
                    out = self.wizard_ui(ui, sh);
                }
            });
        });
        out
    }

    fn list_ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared) -> Option<Request> {
        let mut out = None;
        ui.heading("Rigs");
        ui.label(
            "A rig file describes a sensor rig: its LiDAR, cameras and IMU, their topics and where each sits on the rig. Runs from a rig recording use one.",
        );
        ui.add_space(6.0);
        if ui.button(RichText::new("Add rig").size(16.0)).on_hover_text("Describe a new rig, starting from one of its recordings").clicked() {
            self.open_wizard();
            return None;
        }
        ui.add_space(10.0);
        egui::Grid::new("rigs").num_columns(3).spacing([16.0, 6.0]).show(ui, |ui| {
            for r in self.rigs.clone() {
                ui.label(RichText::new(&r).monospace());
                ui.label(RichText::new(if r.starts_with("local/") { "yours" } else { "example" }).weak());
                if ui.button("Use in New run").clicked() {
                    out = Some(self.request(sh, "pipelines/rig_to_splat.toml", &r, ""));
                }
                ui.end_row();
            }
        });
        if self.rigs.is_empty() {
            ui.label(RichText::new("No rig files yet.").color(GRAY));
        }
        out
    }

    fn request(&self, sh: &Shared, pipeline: &str, rig: &str, bag: &str) -> Request {
        let mut inputs = indexmap::IndexMap::new();
        if !bag.is_empty() {
            inputs.insert("bag".to_string(), bag.to_string());
        }
        inputs.insert("rig".to_string(), rig.to_string());
        Request { pipeline: sh.root.join(pipeline), inputs, ..Default::default() }
    }

    fn wizard_ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared) -> Option<Request> {
        let mut out = None;
        ui.horizontal(|ui| {
            if ui.button("Back to rigs").clicked() {
                self.wizard = false;
            }
            ui.heading("Add rig");
        });
        ui.add_space(6.0);

        // ---- 1. recording
        ui.label(RichText::new("1. A recording of the rig").strong());
        ui.label(RichText::new("Any recording (rosbag2 folder) with the sensors running; the next step reads its topics.").weak());
        if let Some(r) = self.picking.as_ref().and_then(|p| p.poll()) {
            self.picking = None;
            if let Some(p) = r {
                self.bag = rel(&sh.root, &p);
            }
        }
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.bag).desired_width(520.0).hint_text("data/in/<recording>"));
            if crate::pick::tool().is_some() && ui.add_enabled(self.picking.is_none(), egui::Button::new("Choose folder…")).clicked() {
                self.picking = crate::pick::start(ui.ctx(), "bag", true, "A recording of the rig", &sh.root.join("data/in"));
            }
            let path = sh.root.join(loom_core::util::expand_user(self.bag.trim()));
            let ok = !self.bag.trim().is_empty() && loom_core::kinds::check("ros2bag", &path.to_string_lossy()).is_none();
            if ui.add_enabled(ok && self.scanning.is_none(), egui::Button::new("Read recording")).clicked() {
                self.scanning = Some(start_scan(ui.ctx(), &sh.root, &path));
                self.error = None;
            }
        });
        if let Some(rx) = &self.scanning {
            match rx.try_recv() {
                Ok(Ok(scan)) => {
                    self.sensors = {
                        let mut seen_imu = false;
                        let mut seen_lidar = false;
                        scan.suggested
                            .iter()
                            .map(|v| {
                                // one LiDAR and one IMU ticked by default (the scan lists the LiDAR's own IMU first)
                                let on = match s(v, "type") {
                                    "lidar" => !std::mem::replace(&mut seen_lidar, true),
                                    "imu" => !std::mem::replace(&mut seen_imu, true),
                                    _ => true,
                                };
                                sensor_from(v, on)
                            })
                            .collect()
                    };
                    if self.name.is_empty() {
                        self.name = Path::new(self.bag.trim()).file_name().map(|f| format!("rig from {}", f.to_string_lossy())).unwrap_or_default();
                    }
                    self.scan = Some(scan);
                    self.scanning = None;
                    self.auto_test = std::env::var("LOOM_STUDIO_RIG_TEST").is_ok();
                    if let Ok(run) = std::env::var("LOOM_STUDIO_RIG_SHOW") {
                        // a finished rig_check run, as if just tested here (screenshots)
                        self.test = Some((sh.root.join(run), None));
                        self.saved = std::env::var("LOOM_STUDIO_RIG_SHOW_FILE").ok().map(|f| sh.root.join(f));
                    }
                }
                Ok(Err(e)) => {
                    self.error = Some(e);
                    self.scanning = None;
                }
                Err(_) => {
                    ui.label(RichText::new("reading the recording…").color(ORANGE));
                }
            }
        }
        if let Some(e) = &self.error {
            ui.colored_label(RED, e);
        }
        let scan = self.scan.take()?;

        // ---- 2. sensors
        ui.add_space(10.0);
        ui.label(RichText::new("2. Sensors").strong());
        ui.label(
            RichText::new(format!(
                "{:.0} s recorded, {} topics, {} static transforms. Tick the sensors to use; positions and lens data come from the recording where it has them.",
                scan.seconds,
                scan.topics.len(),
                scan.edges.len()
            ))
            .weak(),
        );
        let base_frame = self.sensors.iter().find(|x| x.on && x.kind == "lidar").map(|x| x.frame.clone()).unwrap_or_default();
        let linked = reachable(&scan.edges, &base_frame);
        egui::Grid::new("sensors").num_columns(6).spacing([12.0, 6.0]).striped(true).show(ui, |ui| {
            for h in ["use", "name", "type", "topic", "lens", "position on the rig"] {
                ui.label(RichText::new(h).weak());
            }
            ui.end_row();
            for x in &mut self.sensors {
                ui.checkbox(&mut x.on, "");
                ui.add_sized([120.0, 20.0], egui::TextEdit::singleline(&mut x.id));
                ui.label(&x.kind);
                ui.label(RichText::new(&x.topic).monospace()).on_hover_text(format!("frame {}", x.frame));
                ui.vertical(|ui| {
                    if x.kind == "camera" {
                        egui::ComboBox::from_id_salt(format!("model-{}", x.topic)).width(100.0).selected_text(&x.model).show_ui(ui, |ui| {
                            for m in MODELS {
                                ui.selectable_value(&mut x.model, m.to_string(), m);
                            }
                        });
                        if x.model == "equirect" {
                            ui.label(RichText::new(format!("360, {} x {}", x.size.0, x.size.1)).weak());
                        } else if let Some(ci) = &x.camera_info {
                            ui.label(RichText::new("✔ camera_info").color(GREEN)).on_hover_text(format!("intrinsics and distortion from {ci}"));
                        } else {
                            ui.label(RichText::new("no camera_info: enter fx fy cx cy").color(ORANGE));
                            ui.horizontal(|ui| {
                                for (v, h) in x.k.iter_mut().zip(["fx", "fy", "cx", "cy"]) {
                                    ui.add(egui::TextEdit::singleline(v).desired_width(52.0).hint_text(h));
                                }
                            });
                        }
                    } else if x.kind == "imu" {
                        ui.checkbox(&mut x.accel_g, "reports g")
                            .on_hover_text("Tick if the IMU's acceleration is in g, not m/s² (Livox and some others): it is scaled by 9.80665");
                    } else {
                        ui.label("—");
                    }
                });
                ui.vertical(|ui| {
                    if x.frame == base_frame && x.kind == "lidar" {
                        ui.label(RichText::new("reference (all positions are relative to it)").weak());
                    } else {
                        let in_tf = linked.contains(&x.frame);
                        if in_tf && !x.manual {
                            ui.horizontal(|ui| {
                                if x.frame == base_frame {
                                    ui.label(RichText::new("same frame as the LiDAR (no offset)").color(GREEN))
                                        .on_hover_text("The recording says this sensor sits in the LiDAR's frame. If its axes are turned (e.g. an IMU mounted differently), type the rotation in.");
                                } else {
                                    ui.label(RichText::new("✔ from /tf_static").color(GREEN));
                                }
                                if ui.small_button("type it in").clicked() {
                                    x.manual = true;
                                }
                            });
                        } else {
                            if !in_tf {
                                ui.label(RichText::new(format!("not in /tf_static (from {} to {})", base_frame, x.frame)).color(ORANGE));
                            }
                            if x.kind == "camera" {
                                egui::ComboBox::from_id_salt(format!("axes-{}", x.topic))
                                    .width(170.0)
                                    .selected_text(if x.axes == "ros" { "axes: x forward, z up" } else { "axes: z forward, y down" })
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut x.axes, "optical".to_string(), "axes: z forward, y down (camera optical frame)");
                                        ui.selectable_value(&mut x.axes, "ros".to_string(), "axes: x forward, y left, z up (ROS body frame)");
                                    });
                            }
                            ui.horizontal(|ui| {
                                for (v, h) in x.xyz_rpy.iter_mut().zip(["x m", "y m", "z m", "roll°", "pitch°", "yaw°"]) {
                                    ui.add(egui::TextEdit::singleline(v).desired_width(46.0).hint_text(h));
                                }
                                if in_tf && ui.small_button("use /tf_static").clicked() {
                                    x.manual = false;
                                }
                            });
                        }
                    }
                });
                ui.end_row();
            }
        });
        // other topics a sensor could come from
        let used: HashSet<String> = self.sensors.iter().map(|x| x.topic.clone()).collect();
        let extra: Vec<J> = scan
            .topics
            .iter()
            .filter(|t| {
                let ty = s(t, "type");
                (ty == LIDAR || ty == IMU || IMAGES.contains(&ty)) && !used.contains(s(t, "topic"))
            })
            .cloned()
            .collect();
        if !extra.is_empty() {
            ui.menu_button("Add another topic as a sensor", |ui| {
                for t in &extra {
                    if ui.button(format!("{}  ({})", s(t, "topic"), s(t, "type").rsplit('/').next().unwrap_or(""))).clicked() {
                        let ty = s(t, "type");
                        let kind = if ty == LIDAR {
                            "lidar"
                        } else if ty == IMU {
                            "imu"
                        } else {
                            "camera"
                        };
                        let id = s(t, "topic").trim_matches('/').replace('/', "_");
                        let mut v = t.clone();
                        v["id"] = J::from(id);
                        v["type"] = J::from(kind);
                        self.sensors.push(sensor_from(&v, true));
                        ui.close();
                    }
                }
            });
        }

        // ---- 3. save and test
        ui.add_space(10.0);
        ui.label(RichText::new("3. Save and test").strong());
        ui.horizontal(|ui| {
            ui.label("Rig name");
            ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(260.0));
            ui.label(RichText::new(format!("saved as local/rigs/{}.toml", slug(&self.name))).weak());
        });
        let problems = self.problems(&scan, &linked, &base_frame);
        for p in &problems {
            ui.colored_label(ORANGE, format!("• {p}"));
        }
        let running = self.test.as_mut().is_some_and(|(_, c)| c.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None))));
        if std::mem::take(&mut self.auto_test) && problems.is_empty() {
            match self.save(sh, &scan) {
                Ok(p) => self.start_test(sh, &p),
                Err(e) => self.error = Some(e),
            }
        }
        ui.horizontal(|ui| {
            if ui
                .add_enabled(problems.is_empty() && !running, egui::Button::new("Save and test on the first 30 s"))
                .on_hover_text("Writes the rig file, then works out the trajectory, a LiDAR map and posed views of the first 30 s, and draws the map over a few frames of every camera (about a minute)")
                .clicked()
            {
                match self.save(sh, &scan) {
                    Ok(p) => self.start_test(sh, &p),
                    Err(e) => self.error = Some(e),
                }
            }
            if ui.add_enabled(problems.is_empty() && !running, egui::Button::new("Save only")).clicked() {
                match self.save(sh, &scan) {
                    Ok(p) => sh.note(format!("saved {}", rel(&sh.root, &p))),
                    Err(e) => self.error = Some(e),
                }
            }
        });
        if let Some(p) = &self.saved {
            ui.label(RichText::new(format!("saved {}", rel(&sh.root, p))).color(GREEN));
        }
        out = out.or(self.test_ui(ui, sh));
        self.scan = Some(scan);
        out
    }

    fn problems(&self, scan: &Scan, linked: &HashSet<String>, base: &str) -> Vec<String> {
        let on: Vec<&Sensor> = self.sensors.iter().filter(|x| x.on).collect();
        let mut p = Vec::new();
        if slug(&self.name).is_empty() {
            p.push("give the rig a name".into());
        }
        match on.iter().filter(|x| x.kind == "lidar").count() {
            0 => p.push("tick a LiDAR (the trajectory and map come from it)".into()),
            1 => {}
            _ => p.push("tick one LiDAR (several are not supported yet)".into()),
        }
        if !on.iter().any(|x| x.kind == "camera") {
            p.push("tick at least one camera".into());
        }
        let mut ids = HashSet::new();
        for x in &on {
            if x.id.trim().is_empty() || !x.id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                p.push(format!("{}: name may only have letters, digits, _ and -", x.topic));
            } else if !ids.insert(x.id.trim().to_string()) {
                p.push(format!("{}: name used twice", x.id));
            }
            let num = |v: &String| v.trim().parse::<f64>().is_ok();
            if x.kind == "camera" && x.model != "equirect" && x.camera_info.is_none() && !x.k.iter().all(num) {
                p.push(format!("{}: enter fx, fy, cx, cy", x.id));
            }
            let needs_pose = !(x.kind == "lidar" && x.frame == base) && (x.manual || !linked.contains(&x.frame));
            if needs_pose && !x.xyz_rpy.iter().all(num) {
                p.push(format!("{}: enter its position on the rig (x, y, z in metres; roll, pitch, yaw in degrees)", x.id));
            }
            if x.kind == "camera" && scan.topic(&x.topic).and_then(|t| t.get("problem")).is_some() {
                p.push(format!("{}: its images cannot be read ({})", x.id, scan.topic(&x.topic).map(|t| s(t, "problem")).unwrap_or("")));
            }
        }
        p
    }

    fn toml(&self, linked: &HashSet<String>, base_frame: &str) -> String {
        let on: Vec<&Sensor> = self.sensors.iter().filter(|x| x.on).collect();
        let base = on.iter().find(|x| x.kind == "lidar").map(|x| x.id.trim().to_string()).unwrap_or_default();
        let mut t = format!(
            "# Written by Sensorloom Studio (Rigs > Add rig) from {}.\n# Format: docs/RIGS.md. Edit freely; the app reads it again on every run.\n\n[rig]\nname = {}\nbase = {}\n",
            self.bag.trim(),
            q(self.name.trim()),
            q(&base)
        );
        for x in on {
            t += &format!("\n[[sensor]]\nid = {}\ntype = {}\ntopic = {}\n", q(x.id.trim()), q(&x.kind), q(&x.topic));
            if x.kind == "lidar" {
                t += "min_range = 0.5\nmax_range = 80.0\n";
            }
            if x.kind == "imu" && x.accel_g {
                t += "accel_scale = 9.80665                  # the IMU reports g\n";
            }
            if x.kind == "camera" {
                t += &format!("model = {}\n", q(&x.model));
                if x.model != "equirect" {
                    match &x.camera_info {
                        Some(ci) => t += &format!("intrinsics = \"camera_info\"\ncamera_info_topic = {}\n", q(ci)),
                        None => {
                            t += &format!("intrinsics = {{ fx = {}, fy = {}, cx = {}, cy = {} }}\n", x.k[0].trim(), x.k[1].trim(), x.k[2].trim(), x.k[3].trim())
                        }
                    }
                }
            }
            if !(x.kind == "lidar" && x.frame == base_frame) {
                if x.manual || !linked.contains(&x.frame) {
                    if x.kind == "camera" && x.axes == "ros" {
                        t += "axes = \"ros\"                           # x forward, y left, z up\n";
                    }
                    let v: Vec<&str> = x.xyz_rpy.iter().map(|v| v.trim()).collect();
                    t += &format!("extrinsic = {{ xyz = [{}, {}, {}], rpy_deg = [{}, {}, {}] }}\n", v[0], v[1], v[2], v[3], v[4], v[5]);
                } else {
                    t += "extrinsic = { from = \"tf_static\" }\n";
                }
            }
        }
        t
    }

    fn save(&mut self, sh: &Shared, scan: &Scan) -> Result<PathBuf, String> {
        let base_frame = self.sensors.iter().find(|x| x.on && x.kind == "lidar").map(|x| x.frame.clone()).unwrap_or_default();
        let linked = reachable(&scan.edges, &base_frame);
        let dir = sh.root.join("local/rigs");
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let p = dir.join(format!("{}.toml", slug(&self.name)));
        std::fs::write(&p, self.toml(&linked, &base_frame)).map_err(|e| format!("write {}: {e}", p.display()))?;
        self.saved = Some(p.clone());
        self.last_list = None;
        Ok(p)
    }

    fn start_test(&mut self, sh: &mut Shared, rig: &Path) {
        let mut req = self.request(sh, "pipelines/rig_check.toml", &rel(&sh.root, rig), self.bag.trim());
        let name = format!("rigcheck_{}_{}", slug(&self.name).replace('-', "_"), chrono::Local::now().format("%Y%m%d_%H%M%S"));
        req.name = Some(name.clone());
        let dir = sh.root.join("data/out").join(&name);
        match crate::new_run::spawn_runner(&sh.root, &req, &dir) {
            Ok(child) => {
                self.test = Some((dir, Some(child)));
                self.check = None;
                self.test_state = "starting".into();
            }
            Err(e) => self.error = Some(e),
        }
    }

    fn test_ui(&mut self, ui: &mut egui::Ui, sh: &mut Shared) -> Option<Request> {
        let mut out = None;
        let Some((dir, child)) = &mut self.test else { return None };
        let dir = dir.clone();
        let finished = child.as_mut().is_none_or(|c| matches!(c.try_wait(), Ok(Some(_))));
        if let Some(d) = loom_core::runs::detail(&dir) {
            let running = d.nodes.iter().find(|(n, _)| s(n, "state") == "running").map(|(n, _)| s(n, "id").to_string());
            self.test_state = running.map(|n| format!("running {n}")).unwrap_or(d.state.clone());
        }
        ui.add_space(8.0);
        ui.horizontal(|ui| {
            let colour = match self.test_state.as_str() {
                "ok" => GREEN,
                "failed" | "interrupted" | "cancelled" => RED,
                _ => ORANGE,
            };
            ui.label(RichText::new(format!("Test: {}", self.test_state)).color(colour));
            ui.label(RichText::new(rel(&sh.root, &dir)).weak().monospace());
        });
        if finished && self.test_state == "ok" && self.check.is_none() {
            let p = dir.join("rig_check/check.jpg");
            if let Ok(img) = image::open(&p) {
                let rgb = img.to_rgb8();
                let ci = egui::ColorImage::from_rgb([rgb.width() as usize, rgb.height() as usize], rgb.as_raw());
                self.check = Some((p, ui.ctx().load_texture("rig-check", ci, Default::default())));
            }
        }
        if finished && self.test_state != "ok" {
            ui.colored_label(RED, "The test stopped. Its log is in the Runs tab; the message usually says what to change.");
            let log = loom_core::runs::tail(&dir.join("runner.log"), 2000);
            ui.label(RichText::new(log.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")).monospace().weak());
        }
        if let Some((p, tex)) = &self.check {
            ui.label(
                "The LiDAR map drawn over a few frames of every camera (blue near, red far). With the right calibration the colour changes sit on the edges in the photos. \
                 If a camera's dots are shifted or turned, change its position on the rig above and test again.",
            );
            let w = ui.available_width().min(1200.0);
            let size = tex.size_vec2();
            ui.add(egui::Image::new(tex).fit_to_exact_size(egui::vec2(w, w * size.y / size.x)));
            ui.horizontal(|ui| {
                if ui.button("📂 Open picture").clicked() {
                    let _ = std::process::Command::new("xdg-open").arg(p).spawn();
                }
                if let Some(rig) = &self.saved {
                    if ui.button(RichText::new("Use this rig in New run").strong()).clicked() {
                        out = Some(self.request(sh, "pipelines/rig_to_splat.toml", &rel(&sh.root, rig), self.bag.trim()));
                    }
                }
            });
        }
        if finished && self.test_state != "running" {
            ui.ctx().request_repaint_after(std::time::Duration::from_secs(2));
        } else {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(500));
        }
        out
    }
}
