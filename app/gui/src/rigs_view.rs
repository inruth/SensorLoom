//! "Rigs": the rig files there are, and the New custom rig wizard that writes a new one,
//! and the sensor models it picks from (loom_core::sensors).
//!
//! 1. Recording: pick a recording of the rig; `fusion.rig:scan` lists its topics and suggests
//!    the sensors (point clouds = LiDAR, Imu = IMU, colour images = cameras).
//! 2. Sensors: tick and name them, and pick each one's model (or Generic, or add your own).
//! 3. Positions: from the recording's /tf_static where it has them, else measured and typed in.
//! 4. Save to local/rigs/<name>.toml, then test it on the first 30 s (pipelines/rig_check.toml)
//!    and look at the calibration check picture.
use crate::style::{BLUE, GRAY, GREEN, ORANGE, RED};
use crate::{rel, Shared};
use eframe::egui::{self, RichText};
use loom_core::plan::Request;
use loom_core::sensors::{self, slug, SensorModel, Spec, LENSES};
use serde_json::Value as J;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::mpsc::{channel, Receiver};

const GENERIC: &str = "Generic";
/// where a camera looks from the LiDAR, and the yaw of its optical / ros axes then
const LOOKS: [(&str, &str, &str); 4] = [("forward (x)", "-90", "0"), ("left (y)", "0", "90"), ("back (-x)", "90", "180"), ("right (-y)", "180", "-90")];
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
    /// IMU: factor to m/s² (1 = reports m/s²), and the size of its first readings in the recording
    accel_scale: f64,
    accel_size: f64,
    /// LiDAR: useful range in metres
    range: [String; 2],
    /// the sensor model picked from the library, "" = generic
    product: String,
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
    /// the sensor model library (local/sensors, rigs/sensors) and the files that could not be read
    models: Vec<SensorModel>,
    model_errors: Vec<String>,
    /// the "Add my own" form, while it is open
    own: Option<OwnModel>,
    last_list: Option<std::time::Instant>,
}

fn s<'a>(v: &'a J, k: &str) -> &'a str {
    v.get(k).and_then(J::as_str).unwrap_or("")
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
    std::env::current_exe().map(|e| e.with_file_name(loom_core::sys::exe("loom-cli"))).unwrap_or_else(|_| PathBuf::from("loom-cli"))
}

/// Run `fusion.rig:scan` on a recording (in a thread) and read its scan.json.
fn start_scan(ctx: &egui::Context, root: &Path, bag: &Path) -> Receiver<Result<Scan, String>> {
    let (tx, rx) = channel();
    let out = root.join("data/out/.rig-scan").join(chrono::Local::now().format("%Y%m%d_%H%M%S").to_string());
    let (root, bag, ctx) = (root.to_path_buf(), bag.to_path_buf(), ctx.clone());
    std::thread::spawn(move || {
        let r = loom_core::sys::quiet(loom_cli())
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
    let size = v.get("accel_size").and_then(J::as_f64).unwrap_or(0.0);
    let camera = s(v, "type") == "camera";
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
        // a camera starts out looking forward, everything else turned like the LiDAR
        xyz_rpy: if camera { ["0", "0", "0", "-90", "0", "-90"] } else { ["0"; 6] }.map(String::from),
        manual: false,
        accel_scale: if reports_g(size) { G } else { 1.0 },
        accel_size: size,
        range: ["0.5", "80"].map(String::from),
        product: String::new(),
        axes: "optical".into(),
    }
}

/// Standard gravity: the factor for an IMU that reports g.
const G: f64 = 9.80665;

/// Does an IMU whose readings have this size report g (about 1) rather than m/s² (about 9.8)?
fn reports_g(size: f64) -> bool {
    (0.5..2.0).contains(&size)
}

impl Sensor {
    /// Fill in a sensor model's values. The unit measured in the recording wins over the model's.
    fn apply(&mut self, m: &SensorModel) {
        self.product = m.name.clone();
        match &m.spec {
            Spec::Lidar { min_range, max_range } => self.range = [min_range, max_range].map(|v| v.to_string()),
            Spec::Imu { accel_scale } => {
                let g = if self.accel_size > 0.0 { reports_g(self.accel_size) } else { reports_g(G / accel_scale) };
                self.accel_scale = match (g, reports_g(G / accel_scale)) {
                    (true, true) => *accel_scale,
                    (true, false) => G,
                    (false, _) => 1.0,
                };
            }
            Spec::Camera { lens, axes } => {
                self.model = lens.clone();
                self.set_axes(axes);
            }
        }
    }

    /// Change the camera axes and keep it looking the same way if it looks along one of LOOKS.
    fn set_axes(&mut self, axes: &str) {
        if self.axes != axes {
            if let Some(k) = (0..LOOKS.len()).find(|k| self.xyz_rpy[3..] == look(*k, &self.axes)) {
                self.xyz_rpy[3..].clone_from_slice(&look(k, axes));
            }
            self.axes = axes.to_string();
        }
    }
}

/// roll, pitch, yaw of a camera looking along LOOKS[k].
fn look(k: usize, axes: &str) -> [String; 3] {
    let (_, optical, ros) = LOOKS[k];
    if axes == "ros" { ["0", "0", ros] } else { ["-90", "0", optical] }.map(String::from)
}

fn lens_name(m: &str) -> &str {
    if m == "equirect" {
        "360 (equirect)"
    } else {
        m
    }
}

fn axes_name(a: &str) -> &'static str {
    if a == "ros" {
        "x forward, y left, z up"
    } else {
        "z forward, x right, y down"
    }
}

/// The sensor model drop-down of one sensor. True when "Add my own" was picked.
fn model_picker(ui: &mut egui::Ui, x: &mut Sensor, models: &[SensorModel]) -> bool {
    let mut add = false;
    let kind = x.kind.clone();
    let shown = if x.product.is_empty() { GENERIC } else { &x.product }.to_string();
    egui::ComboBox::from_id_salt(format!("product-{}", x.topic)).width(190.0).selected_text(shown).show_ui(ui, |ui| {
        if ui.selectable_label(x.product.is_empty(), GENERIC).on_hover_text("safe settings for any sensor of this type").clicked() {
            x.product.clear();
            x.range = ["0.5", "80"].map(String::from);
            x.accel_scale = if reports_g(x.accel_size) { G } else { 1.0 };
        }
        for m in models.iter().filter(|m| m.spec.kind() == kind) {
            let label = if m.own { format!("{}  (yours)", m.name) } else { m.name.clone() };
            if ui.selectable_label(x.product == m.name, label).on_hover_text(format!("{}\n{}", m.spec.text(), m.source)).clicked() {
                x.apply(m);
            }
        }
        ui.separator();
        add = ui.selectable_label(false, "Add my own…").clicked();
    });
    add
}

/// What a sensor model fills in, still editable.
fn settings_ui(ui: &mut egui::Ui, x: &mut Sensor) {
    if x.kind == "lidar" {
        ui.horizontal(|ui| {
            ui.label("use points from");
            ui.add(egui::TextEdit::singleline(&mut x.range[0]).desired_width(40.0));
            ui.label("to");
            ui.add(egui::TextEdit::singleline(&mut x.range[1]).desired_width(40.0));
            ui.label("m");
        })
        .response
        .on_hover_text("Closer points are the rig or whoever carries it; farther ones are noisy");
    } else if x.kind == "imu" {
        let mut g = x.accel_scale != 1.0;
        if ui.checkbox(&mut g, "reports g").on_hover_text("Tick if the acceleration is in g, not m/s²").changed() {
            x.accel_scale = if g { G } else { 1.0 };
        }
        if x.accel_size > 0.0 {
            let fits = reports_g(x.accel_size) == g;
            ui.label(RichText::new(format!("recording reads {:.2}", x.accel_size)).color(if fits { GREEN } else { ORANGE }))
                .on_hover_text("Size of the first accelerations: about 9.8 means m/s², about 1 means g");
        }
    } else {
        egui::ComboBox::from_id_salt(format!("lens-{}", x.topic)).width(120.0).selected_text(lens_name(&x.model)).show_ui(ui, |ui| {
            for m in LENSES {
                ui.selectable_value(&mut x.model, m.to_string(), lens_name(m));
            }
        });
        if x.model == "equirect" {
            ui.label(RichText::new(format!("{} x {}", x.size.0, x.size.1)).weak());
        } else if let Some(ci) = &x.camera_info {
            ui.label(RichText::new("✔ camera_info").color(GREEN)).on_hover_text(format!("intrinsics and distortion from {ci}"));
        } else {
            ui.label(RichText::new("no camera_info: enter fx fy cx cy").color(ORANGE))
                .on_hover_text("In pixels, from a calibration of this very camera; they differ from unit to unit");
            ui.horizontal(|ui| {
                for (v, h) in x.k.iter_mut().zip(["fx", "fy", "cx", "cy"]) {
                    ui.add(egui::TextEdit::singleline(v).desired_width(52.0).hint_text(h));
                }
            });
        }
    }
}

/// Where one sensor sits: the reference, from /tf_static, or typed in.
fn position_ui(ui: &mut egui::Ui, x: &mut Sensor, base_frame: &str, linked: &HashSet<String>) {
    if x.frame == base_frame && x.kind == "lidar" {
        ui.label(RichText::new("reference (all positions are relative to it)").weak());
        return;
    }
    let in_tf = linked.contains(&x.frame);
    if in_tf && !x.manual {
        ui.horizontal(|ui| {
            if x.frame == base_frame {
                ui.label(RichText::new("same frame as the LiDAR (no offset)").color(GREEN)).on_hover_text(
                    "The recording says this sensor sits in the LiDAR's frame. If its axes are turned (e.g. an IMU mounted differently), type the rotation in.",
                );
            } else {
                ui.label(RichText::new("✔ from the recording (/tf_static)").color(GREEN));
            }
            if ui.small_button("type it in").clicked() {
                x.manual = true;
            }
        });
        return;
    }
    if !in_tf {
        ui.label(RichText::new("not in the recording: measure it").color(ORANGE)).on_hover_text(format!("no /tf_static from {} to {}", base_frame, x.frame));
    }
    ui.horizontal(|ui| {
        for (v, h) in x.xyz_rpy.iter_mut().zip(["x", "y", "z", "roll", "pitch", "yaw"]) {
            ui.label(RichText::new(h).weak());
            ui.add(egui::TextEdit::singleline(v).desired_width(46.0));
            if h == "z" {
                ui.label(RichText::new("m").weak());
            }
        }
        ui.label(RichText::new("°").weak());
        if x.kind == "camera" {
            ui.menu_button("looks…", |ui| {
                for (k, (name, _, _)) in LOOKS.iter().enumerate() {
                    if ui.button(*name).clicked() {
                        x.xyz_rpy[3..].clone_from_slice(&look(k, &x.axes));
                        ui.close();
                    }
                }
            })
            .response
            .on_hover_text("Fill in the angles for a level camera looking this way from the LiDAR");
        }
        if in_tf && ui.small_button("use /tf_static").clicked() {
            x.manual = false;
        }
    });
    if x.kind == "camera" {
        let mut axes = x.axes.clone();
        egui::ComboBox::from_id_salt(format!("axes-{}", x.topic)).width(230.0).selected_text(format!("axes: {}", axes_name(&axes))).show_ui(ui, |ui| {
            for a in sensors::AXES {
                ui.selectable_value(&mut axes, a.to_string(), axes_name(a));
            }
        });
        x.set_axes(&axes);
    }
}

/// Three arrows with their axis names. `away` is drawn slanted up: it points into the picture,
/// which keeps both systems right-handed.
fn axes_picture(ui: &mut egui::Ui, title: &str, right: (&str, egui::Color32), vertical: (&str, egui::Color32, f32), away: (&str, egui::Color32)) {
    ui.vertical(|ui| {
        let (rect, _) = ui.allocate_exact_size(egui::vec2(220.0, 125.0), egui::Sense::hover());
        let p = ui.painter_at(rect);
        let o = egui::pos2(rect.left() + 70.0, rect.center().y + if vertical.2 > 0.0 { -15.0 } else { 25.0 });
        let (above, below, side) = (egui::Align2::CENTER_BOTTOM, egui::Align2::CENTER_TOP, egui::Align2::LEFT_CENTER);
        for (d, (name, c), align) in [
            (egui::vec2(60.0, 0.0), right, side),
            (egui::vec2(0.0, 55.0 * vertical.2), (vertical.0, vertical.1), if vertical.2 > 0.0 { below } else { above }),
            (egui::vec2(38.0, -30.0), away, side),
        ] {
            p.arrow(o, d, egui::Stroke::new(2.5, c));
            p.text(o + d + d.normalized() * 5.0, align, name, egui::FontId::proportional(12.0), c);
        }
        ui.label(RichText::new(title).weak());
    });
}

fn position_guide(ui: &mut egui::Ui) {
    for t in [
        "1. Find the LiDAR's own centre and axes. The drawing in its datasheet shows both; the centre is usually inside the housing, not at its base.",
        "2. Measure from that centre to the camera lens or the IMU, in metres, along the LiDAR's axes: x, y, z. Behind, right of or below the LiDAR is negative. A ruler is enough to start; CAD is better.",
        "3. Turn: for a camera press \"looks…\" and pick the way it faces, then add its tilt by hand. For an IMU inside the LiDAR use the datasheet's angles.",
        "4. Press \"Save and test\" below. The LiDAR points are drawn over the photos: if they are shifted, change x, y, z; if they are turned, change the angles. Test again until edges line up.",
    ] {
        ui.label(t);
    }
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        axes_picture(ui, "Camera, optical (most cameras)", ("x right", RED), ("y down", GREEN, 1.0), ("z forward", BLUE));
        axes_picture(ui, "LiDAR, IMU, many 360 cameras", ("x forward", RED), ("z up", BLUE, -1.0), ("y left", GREEN));
    });
    ui.label(RichText::new("The slanted arrow points away from you, into the picture.").weak());
    ui.label(RichText::new("If the recording was made with a robot description or a calibration tool, its /tf_static already holds the positions and there is nothing to measure.").weak());
    ui.add_space(6.0);
}

/// The "Add my own" form.
struct OwnModel {
    /// topic of the sensor it was opened for; the new model is applied to it
    topic: Option<String>,
    kind: String,
    name: String,
    range: [String; 2],
    accel_g: bool,
    lens: String,
    axes: String,
    source: String,
    error: Option<String>,
}

impl OwnModel {
    fn new(kind: &str) -> OwnModel {
        OwnModel {
            topic: None,
            kind: kind.into(),
            name: String::new(),
            range: ["0.5", "80"].map(String::from),
            accel_g: false,
            lens: "pinhole".into(),
            axes: "optical".into(),
            source: String::new(),
            error: None,
        }
    }

    /// Starting from what the sensor's row says now.
    fn for_sensor(x: &Sensor) -> OwnModel {
        OwnModel {
            topic: Some(x.topic.clone()),
            range: x.range.clone(),
            accel_g: x.accel_scale != 1.0,
            lens: x.model.clone(),
            axes: x.axes.clone(),
            ..OwnModel::new(&x.kind)
        }
    }

    fn spec(&self) -> Result<Spec, String> {
        Ok(match self.kind.as_str() {
            "lidar" => {
                let n = |v: &str| v.trim().parse::<f64>().map_err(|_| "the range needs two distances in metres".to_string());
                Spec::Lidar { min_range: n(&self.range[0])?, max_range: n(&self.range[1])? }
            }
            "imu" => Spec::Imu { accel_scale: if self.accel_g { G } else { 1.0 } },
            _ => Spec::Camera { lens: self.lens.clone(), axes: self.axes.clone() },
        })
    }

    fn form(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("own-model").num_columns(2).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Type");
            if self.topic.is_some() {
                ui.label(&self.kind);
            } else {
                ui.horizontal(|ui| {
                    for (k, n) in [("lidar", "LiDAR"), ("imu", "IMU"), ("camera", "Camera")] {
                        ui.selectable_value(&mut self.kind, k.to_string(), n);
                    }
                });
            }
            ui.end_row();
            ui.label("Name");
            ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(260.0).hint_text("maker and model"));
            ui.end_row();
            match self.kind.as_str() {
                "lidar" => {
                    ui.label("Useful range (m)");
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(&mut self.range[0]).desired_width(50.0));
                        ui.label("to");
                        ui.add(egui::TextEdit::singleline(&mut self.range[1]).desired_width(50.0));
                    });
                }
                "imu" => {
                    ui.label("Acceleration");
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.accel_g, false, "m/s²");
                        ui.radio_value(&mut self.accel_g, true, "g");
                    });
                }
                _ => {
                    ui.label("Lens");
                    ui.horizontal(|ui| {
                        for m in LENSES {
                            ui.radio_value(&mut self.lens, m.to_string(), lens_name(m));
                        }
                    });
                    ui.end_row();
                    ui.label("Axes");
                    ui.vertical(|ui| {
                        for a in sensors::AXES {
                            ui.radio_value(&mut self.axes, a.to_string(), axes_name(a));
                        }
                    });
                }
            }
            ui.end_row();
            ui.label("Source");
            ui.add(egui::TextEdit::singleline(&mut self.source).desired_width(260.0).hint_text("optional: datasheet, measurement"));
            ui.end_row();
        });
        ui.add_space(4.0);
        ui.label(RichText::new("Where to find it").strong());
        for t in match self.kind.as_str() {
            "lidar" => [
                "Farthest: the datasheet's range at 10 % reflectivity, not the larger maximum.",
                "Nearest: far enough to leave out the rig and whoever carries it, about 0.5 m; more if the datasheet's minimum is more.",
            ],
            "imu" => ["Read a recording that starts with the rig standing still: the wizard shows the reading.", "About 9.8 means m/s², about 1 means g."],
            _ => [
                "Lens: pinhole for normal lenses, fisheye for very wide ones, 360 for stitched panoramas twice as wide as high.",
                "Axes: camera drivers normally use z forward; many 360 cameras use x forward. The test picture shows if it is wrong.",
            ],
        } {
            ui.label(format!("• {t}"));
        }
        if self.kind == "camera" {
            ui.label(RichText::new("Lens numbers (fx, fy, cx, cy) belong to one camera, so they stay in the rig file.").weak());
        }
    }
}

impl RigsView {
    /// The "Add my own" window: saves to local/sensors and picks the new model for its sensor.
    fn own_model_window(&mut self, ctx: &egui::Context, sh: &mut Shared) {
        let Some(mut own) = self.own.take() else { return };
        let (mut open, mut save, mut cancel) = (true, false, false);
        egui::Window::new("Add a sensor model").open(&mut open).collapsible(false).resizable(false).default_width(460.0).show(ctx, |ui| {
            own.form(ui);
            ui.add_space(6.0);
            if let Some(e) = &own.error {
                ui.colored_label(RED, e);
            }
            ui.horizontal(|ui| {
                save = ui.add_enabled(!slug(&own.name).is_empty(), egui::Button::new(RichText::new("Save").strong())).clicked();
                cancel = ui.button("Cancel").clicked();
                ui.label(RichText::new("saved in local/sensors").weak());
            });
        });
        if save {
            match own.spec().and_then(|spec| sensors::save(&sh.root, &own.name, &spec, &own.source).map_err(|e| e.0)) {
                Ok(p) => {
                    (self.models, self.model_errors) = sensors::load(&sh.root);
                    let m = self.models.iter().find(|m| m.path == p);
                    if let (Some(m), Some(x)) = (m, self.sensors.iter_mut().find(|x| Some(&x.topic) == own.topic.as_ref())) {
                        x.apply(m);
                    }
                    sh.note(format!("saved {}", rel(&sh.root, &p)));
                    return;
                }
                Err(e) => own.error = Some(e),
            }
        }
        if open && !cancel {
            self.own = Some(own);
        }
    }

    pub fn open_wizard(&mut self) {
        *self = RigsView { wizard: true, rigs: std::mem::take(&mut self.rigs), ..Default::default() };
    }

    /// Open the wizard with the recording already filled in (New run > New custom rig).
    pub fn open_wizard_for(&mut self, bag: &str) {
        self.open_wizard();
        self.bag = bag.to_string();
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
            (self.models, self.model_errors) = sensors::load(&sh.root);
            self.last_list = Some(std::time::Instant::now());
        }
        let mut out = None;
        let mut area = egui::ScrollArea::vertical().auto_shrink([false, false]);
        if let Some(y) = std::env::var("LOOM_STUDIO_RIG_SCROLL").ok().and_then(|v| v.parse().ok()) {
            area = area.vertical_scroll_offset(y);
        }
        area.show(ui, |ui| {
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
        if ui.button(RichText::new("New custom rig").size(16.0)).on_hover_text("Describe a new rig, starting from one of its recordings").clicked() {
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
        ui.add_space(16.0);
        ui.heading("Sensor models");
        ui.label("What is the same for every unit of a sensor. Pick one per sensor in a custom rig and its settings are filled in.");
        ui.add_space(6.0);
        if ui.button("Add my own…").clicked() {
            self.own = Some(OwnModel::new("lidar"));
        }
        ui.add_space(6.0);
        egui::Grid::new("models").num_columns(4).spacing([16.0, 6.0]).striped(true).show(ui, |ui| {
            for m in &self.models {
                ui.label(&m.name).on_hover_text(rel(&sh.root, &m.path));
                ui.label(RichText::new(m.spec.kind()).weak());
                ui.label(m.spec.text()).on_hover_text(if m.source.is_empty() { "no source given" } else { &m.source });
                ui.label(RichText::new(if m.own { "yours" } else { "built in" }).weak());
                ui.end_row();
            }
        });
        for e in &self.model_errors {
            ui.colored_label(ORANGE, format!("skipped: {e}"));
        }
        self.own_model_window(ui.ctx(), sh);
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
            ui.heading("New custom rig");
        });
        ui.add_space(6.0);

        // ---- 1. recording
        ui.label(RichText::new("1. A recording of the rig").strong());
        ui.label(
            RichText::new("Any recording (the folder with its .mcap, .db3 or .bag file) with the sensors running; the next step reads its topics.").weak(),
        );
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
                    if std::env::var("LOOM_STUDIO_RIG_OPEN").is_ok_and(|v| v.contains("model")) {
                        self.own = self.sensors.iter().find(|x| x.kind == "lidar").map(OwnModel::for_sensor);
                    }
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
        ui.label(RichText::new("2. Sensors and their models").strong());
        ui.label(
            RichText::new(format!(
                "{:.0} s recorded, {} topics, {} static transforms. Tick the ones to use and pick each one's model; Generic works for any sensor.",
                scan.seconds,
                scan.topics.len(),
                scan.edges.len()
            ))
            .weak(),
        );
        let base_frame = self.sensors.iter().find(|x| x.on && x.kind == "lidar").map(|x| x.frame.clone()).unwrap_or_default();
        let linked = reachable(&scan.edges, &base_frame);
        let mut own_for: Option<usize> = None;
        egui::Grid::new("sensors").num_columns(6).spacing([12.0, 6.0]).striped(true).show(ui, |ui| {
            for h in ["use", "name", "type", "topic", "sensor model", "settings"] {
                ui.label(RichText::new(h).weak());
            }
            ui.end_row();
            for (i, x) in self.sensors.iter_mut().enumerate() {
                ui.checkbox(&mut x.on, "");
                ui.add_sized([120.0, 20.0], egui::TextEdit::singleline(&mut x.id));
                ui.label(&x.kind);
                ui.label(RichText::new(&x.topic).monospace()).on_hover_text(format!("frame {}", x.frame));
                if model_picker(ui, x, &self.models) {
                    own_for = Some(i);
                }
                ui.vertical(|ui| settings_ui(ui, x));
                ui.end_row();
            }
        });
        if let Some(i) = own_for {
            self.own = Some(OwnModel::for_sensor(&self.sensors[i]));
        }
        for e in &self.model_errors {
            ui.colored_label(ORANGE, format!("sensor model skipped: {e}"));
        }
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

        // ---- 3. positions
        ui.add_space(10.0);
        ui.label(RichText::new("3. Positions on the rig").strong());
        ui.label(
            RichText::new("Where each sensor sits, seen from the LiDAR. A sensor model cannot know this: it comes from the recording, or you measure it.")
                .weak(),
        );
        let open = std::env::var("LOOM_STUDIO_RIG_OPEN").is_ok_and(|v| v.contains("guide"));
        egui::CollapsingHeader::new("How to find a position").id_salt("position-guide").default_open(open).show(ui, position_guide);
        egui::Grid::new("positions").num_columns(2).spacing([12.0, 6.0]).striped(true).show(ui, |ui| {
            for x in self.sensors.iter_mut().filter(|x| x.on) {
                ui.label(&x.id);
                ui.vertical(|ui| position_ui(ui, x, &base_frame, &linked));
                ui.end_row();
            }
        });

        // ---- 4. save and test
        ui.add_space(10.0);
        ui.label(RichText::new("4. Test and save").strong());
        ui.horizontal(|ui| {
            ui.label("Rig name");
            ui.add(egui::TextEdit::singleline(&mut self.name).desired_width(260.0));
            ui.label(RichText::new(format!("saved as local/rigs/{}.toml", slug(&self.name))).weak());
        });
        let has_imu = self.sensors.iter().any(|x| x.on && x.kind == "imu");
        ui.label(
            RichText::new(if has_imu {
                "Trajectory: worked out from the LiDAR and the IMU, because this rig has both."
            } else {
                "Trajectory: worked out from the LiDAR alone, because no IMU is ticked."
            })
            .weak(),
        )
        .on_hover_text("Chosen for you. To force one: New run > Advanced > rig_odometry > method");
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
        self.own_model_window(ui.ctx(), sh);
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
            if x.kind == "lidar" {
                let r = x.range.each_ref().map(|v| v.trim().parse::<f64>().ok().filter(|v| v.is_finite()));
                if !matches!(r, [Some(a), Some(b)] if a >= 0.0 && b > a) {
                    p.push(format!("{}: the range needs two distances in metres, the second larger", x.id));
                }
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
            "# Written by Sensorloom Studio (Rigs > New custom rig) from {}.\n# Format: docs/RIGS.md. Edit freely; the app reads it again on every run.\n\n[rig]\nname = {}\nbase = {}\n",
            self.bag.trim(),
            q(self.name.trim()),
            q(&base)
        );
        for x in on {
            t += &format!("\n[[sensor]]\nid = {}\ntype = {}\ntopic = {}\n", q(x.id.trim()), q(&x.kind), q(&x.topic));
            if !x.product.is_empty() {
                t += &format!("product = {}\n", q(&x.product));
            }
            if x.kind == "lidar" {
                t += &format!("min_range = {}\nmax_range = {}\n", x.range[0].trim(), x.range[1].trim());
            }
            if x.kind == "imu" && x.accel_scale != 1.0 {
                t += &format!("accel_scale = {:?}                  # the IMU reports g\n", x.accel_scale);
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
                    let _ = loom_core::sys::open(p);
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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn model(spec: Spec) -> SensorModel {
        SensorModel { name: "X".into(), spec, source: String::new(), path: PathBuf::new(), own: false }
    }

    #[test]
    fn imu_unit_comes_from_the_recording() {
        let imu = |size: f64| sensor_from(&json!({"type": "imu", "topic": "/imu", "accel_size": size}), true);
        assert_eq!((imu(9.81).accel_scale, imu(0.99).accel_scale, imu(0.0).accel_scale), (1.0, G, 1.0));
        let (ms2, g) = (model(Spec::Imu { accel_scale: 1.0 }), model(Spec::Imu { accel_scale: 9.81 }));
        for (size, m, want) in [(9.81, &g, 1.0), (0.99, &ms2, G), (0.99, &g, 9.81), (0.0, &g, 9.81), (0.0, &ms2, 1.0)] {
            let mut x = imu(size);
            x.apply(m);
            assert_eq!(x.accel_scale, want, "reading {size}");
        }
    }

    #[test]
    fn the_rig_file_gets_the_model_values() {
        let mut lidar = sensor_from(&json!({"id": "lidar", "type": "lidar", "topic": "/points", "frame": "l"}), true);
        lidar.apply(&model(Spec::Lidar { min_range: 0.9, max_range: 100.0 }));
        let mut imu = sensor_from(&json!({"id": "imu", "type": "imu", "topic": "/imu", "frame": "i", "accel_size": 0.99}), true);
        imu.apply(&model(Spec::Imu { accel_scale: 9.81 }));
        let cam = sensor_from(&json!({"id": "cam", "type": "camera", "topic": "/cam", "frame": "c", "model": "equirect"}), true);
        let v = RigsView { sensors: vec![lidar, imu, cam], name: "R".into(), ..Default::default() };
        let t = v.toml(&reachable(&[], "l"), "l");
        for want in ["product = \"X\"\nmin_range = 0.9\nmax_range = 100\n", "accel_scale = 9.81 ", "rpy_deg = [-90, 0, -90]"] {
            assert!(t.contains(want), "{want}\n{t}");
        }
    }

    #[test]
    fn changing_axes_keeps_the_look() {
        let mut x = sensor_from(&json!({"type": "camera", "topic": "/cam"}), true);
        assert_eq!(x.xyz_rpy[3..], look(0, "optical"));
        x.apply(&model(Spec::Camera { lens: "equirect".into(), axes: "ros".into() }));
        assert_eq!((x.model.as_str(), &x.xyz_rpy[3..]), ("equirect", &look(0, "ros")[..]));
        x.xyz_rpy[5] = "12".into(); // typed by hand: left alone
        x.set_axes("optical");
        assert_eq!(x.xyz_rpy[3..], ["0", "0", "12"]);
    }
}
