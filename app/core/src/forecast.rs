//! What the memory that is free now means for a run, before it starts: the `fit` script of the
//! training step answers (docs/MODULES.md, "Memory"), so this says what the runner will do. The
//! script runs twice: with the memory free now, and as if there were plenty.
//!
//! How many pictures there are and how large is known for a COLMAP folder and a video file; for
//! other recordings only the free memory is told.
use crate::exec::Job;
use crate::machine::Machine;
use crate::params::PVal;
use crate::plan::Plan;
use crate::util::{expand_user, strip_ansi};
use regex::Regex;
use std::path::{Path, PathBuf};
use std::process::Stdio;

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Memory {
    pub total: i64,
    pub free: i64,
    /// what a step may use: free, less what is kept for the rest of the system
    pub budget: i64,
}

/// MiB of RAM and, with an NVIDIA GPU, of graphics memory.
pub fn memory() -> (Memory, Option<Memory>) {
    let m = Machine::load();
    let (total, free, _) = crate::sys::meminfo();
    let less = |total: u64, free: u64, pct: f64| Memory { total: total as i64, free: free as i64, budget: free as i64 - (total as f64 * pct / 100.0) as i64 };
    (less(total, free, m.headroom_ram), crate::machine::gpu().map(|(_, t, _, f)| less(t, f, m.headroom_vram)))
}

/// The pictures a run trains on.
#[derive(Debug, Clone, PartialEq)]
pub enum Pictures {
    /// a colmap_dataset that is there already
    Dataset(PathBuf),
    /// count, width, height
    Size(u64, u64, u64),
}

/// What to ask: the training step, and where its pictures come from. Made from a plan, then used
/// on another thread.
#[derive(Debug, Clone)]
pub struct Question {
    job: Job,
    dataset: Option<PathBuf>,
    /// video file and the frames per second taken from it
    video: Option<(PathBuf, f64)>,
    /// 360 video: param `panorama` (auto, yes, no) and `view_size` of ingest.video
    pano: (String, u64),
}

impl Question {
    /// None when nothing is trained.
    pub fn new(plan: &Plan) -> Option<Question> {
        // other steps fit themselves to the memory too, but not by the size of the pictures
        let job = plan.nodes.iter().filter_map(|n| n.job.as_ref()).find(|j| j.fit.is_some() && j.mid.starts_with("trainers."))?.clone();
        let input = |kind: &str| {
            let name = plan.pipeline.inputs.iter().find(|(_, s)| s.kind.trim_end_matches('?') == kind)?.0;
            plan.request.inputs.get(name).map(|v| PathBuf::from(expand_user(v)))
        };
        let fps = plan.nodes.iter().filter_map(|n| n.job.as_ref()).find(|j| j.mid == "ingest.video").and_then(|j| match j.params.get("fps") {
            Some(PVal::Float(f)) => Some(*f),
            Some(PVal::Int(i)) => Some(*i as f64),
            _ => None,
        });
        let ingest = |k: &str| {
            let j = plan.nodes.iter().filter_map(|n| n.job.as_ref()).find(|j| j.mid == "ingest.video")?;
            j.params.get(k).map(|v| v.env_str())
        };
        let pano = (ingest("panorama").unwrap_or_default(), ingest("view_size").and_then(|v| v.parse().ok()).unwrap_or(0));
        Some(Question { dataset: input("colmap_dataset"), video: input("video").zip(fps), pano, job })
    }

    /// Changes when the answer could.
    pub fn key(&self) -> String {
        let p: Vec<String> = self.job.params.iter().map(|(k, v)| format!("{k}={}", v.env_str())).collect();
        format!("{} {:?} {:?} {:?} {}", self.job.mid, self.dataset, self.video, self.pano, p.join(" "))
    }

    /// Looks into the recording; slow enough to do once.
    pub fn pictures(&self) -> Option<Pictures> {
        if let Some(d) = &self.dataset {
            return Some(Pictures::Dataset(crate::util::resolve(d)));
        }
        let (video, fps) = self.video.as_ref()?;
        let mut c = crate::sys::quiet("ffmpeg");
        if let Some(p) = self.job.env.get("PATH") {
            c.env("PATH", p);
        }
        let o = c.args(["-nostdin", "-hide_banner", "-i"]).arg(video).stdin(Stdio::null()).output().ok()?;
        let text = String::from_utf8_lossy(&o.stderr);
        Some(flat_views(video_pictures(&text, *fps)?, &text, &self.pano.0, self.pano.1))
    }

    fn ask(&self, pictures: &Pictures, ram: i64, vram: i64) -> Option<Fit> {
        let mut c = self.job.fit.as_ref()?.command();
        c.env_clear().envs(&self.job.env).stdin(Stdio::null());
        crate::sys::hide_window(&mut c);
        for (k, v) in
            [("LOOM_MEM_RAM_MB", ram.to_string()), ("LOOM_MEM_VRAM_MB", vram.to_string()), ("LOOM_ATTEMPT", "1".into()), ("LOOM_RETRY_REASON", String::new())]
        {
            c.env(k, v);
        }
        match pictures {
            Pictures::Dataset(d) => c.env("LOOM_IN_DATASET", d),
            Pictures::Size(n, w, h) => c.env("LOOM_FIT_IMAGES", format!("{n} {w} {h}")),
        };
        let o = c.output().ok().filter(|o| o.status.success())?;
        Some(Fit::parse(&String::from_utf8_lossy(&o.stdout)))
    }

    pub fn answer(&self, pictures: &Pictures, ram: Memory, vram: Option<Memory>) -> Option<Forecast> {
        const PLENTY: i64 = 1 << 30;
        let gpu = self.job.env.get("LOOM_DEVICE").map(String::as_str) != Some("cpu");
        let v = vram.filter(|_| gpu).map_or(0, |v| v.budget);
        let (now, full) = (self.ask(pictures, ram.budget, v)?, self.ask(pictures, PLENTY, PLENTY)?);
        let short = |need: i64, have: i64| (need - have).max(0);
        // a trainer moves its pictures out of a full graphics card by itself: only what is still too much counts
        let short_vram = if gpu { short(now.vram, v) } else { 0 };
        Some(Forecast {
            width: now.width,
            full: full.width,
            need_ram: full.ram,
            short_ram: short(full.ram, ram.budget),
            need_vram: now.vram,
            short_vram,
            still_short: now.ram > ram.budget || short_vram > 0,
        })
    }
}

#[derive(Debug, Default, PartialEq)]
struct Fit {
    /// training picture width (px)
    width: i64,
    ram: i64,
    vram: i64,
}

impl Fit {
    fn parse(out: &str) -> Fit {
        let mut f = Fit::default();
        let mut picture = i64::MAX;
        let size = Regex::new(r"^\d+ images (\d+)x\d+").unwrap();
        for l in out.lines() {
            let l = strip_ansi(l);
            let w: Vec<&str> = l.split_whitespace().collect();
            let n = |i: usize| w.get(i).and_then(|x| x.parse::<i64>().ok());
            match w.as_slice() {
                ["@loom", "need", "ram", ..] => f.ram = n(3).unwrap_or(0),
                ["@loom", "need", "vram", ..] => f.vram = n(3).unwrap_or(0),
                ["@loom", "set", "max_width", ..] => f.width = n(3).unwrap_or(0),
                _ => {}
            }
            if let Some(c) = size.captures(&l) {
                picture = c[1].parse().unwrap_or(i64::MAX);
            }
        }
        // 0 = full size
        f.width = if f.width == 0 && picture != i64::MAX { picture } else { f.width.min(picture) };
        f
    }
}

/// A 360 video is cut into 8 square views per frame (lib/loom_pano.py). One that lost its note is only
/// recognised by the step itself, from its pictures.
fn flat_views(p: Pictures, text: &str, panorama: &str, view_size: u64) -> Pictures {
    let says = Regex::new(r"(?i)spherical:\s*equirectangular").unwrap().is_match(text);
    match p {
        Pictures::Size(n, w, _) if panorama == "yes" || (panorama == "auto" && says) => {
            let side = if view_size > 0 { view_size } else { (w / 4).min(1600) / 8 * 8 };
            Pictures::Size(n * 8, side, side)
        }
        p => p,
    }
}

/// Frames taken from a video, from what `ffmpeg -i` says about it.
fn video_pictures(text: &str, fps: f64) -> Option<Pictures> {
    let d = Regex::new(r"Duration: (\d+):(\d+):([\d.]+)").unwrap().captures(text)?;
    let n = |i: usize| d[i].parse::<f64>().unwrap_or(0.0);
    let frames = ((n(1) * 3600.0 + n(2) * 60.0 + n(3)) * fps).round().max(1.0) as u64;
    let s = Regex::new(r"Video: .*?[ ,](\d{2,5})x(\d{2,5})[ ,]").unwrap().captures(text)?;
    let (w, h) = (s[1].parse().ok()?, s[2].parse().ok()?);
    // a phone held upright: ffmpeg turns the frames
    let turned = Regex::new(r"rotation of -?(90|270)\.").unwrap().is_match(text);
    Some(if turned { Pictures::Size(frames, h, w) } else { Pictures::Size(frames, w, h) })
}

/// What a run started now would do. MiB, px.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Forecast {
    pub width: i64,
    /// width with enough memory
    pub full: i64,
    pub need_ram: i64,
    /// how much more has to be free for the full width
    pub short_ram: i64,
    pub need_vram: i64,
    pub short_vram: i64,
    /// even the smaller pictures may not fit
    pub still_short: bool,
}

impl Forecast {
    pub fn enough(&self) -> bool {
        self.width >= self.full && !self.still_short
    }
}

/// Part of the system or of Sensorloom: nothing to suggest closing.
fn system_program(name: &str) -> bool {
    const PARTS: &[&str] = &[
        "loom-",
        "systemd",
        "gnome-shell",
        "xwayland",
        "xorg",
        "kwin",
        "plasmashell",
        "dbus",
        "pipewire",
        "svchost",
        "explorer",
        "dwm",
        "csrss",
        "msmpeng",
        "memory compression",
        "memcompression",
        "registry",
        "system",
        "searchhost",
        "searchindexer",
        "lsass",
        "winlogon",
        "services",
    ];
    let n = name.to_lowercase();
    let n = n.trim_end_matches(".exe");
    PARTS.iter().any(|p| if p.len() > 7 || p.ends_with('-') { n.starts_with(p) } else { n == *p || n.starts_with(&format!("{p}-")) })
}

/// Programs using the most memory (name, MiB), largest first, without parts of the system.
pub fn largest_programs(max: usize) -> Vec<(String, u64)> {
    let mut by: indexmap::IndexMap<String, u64> = Default::default();
    for (name, mib) in crate::sys::programs() {
        let name = Path::new(&name).file_name().map_or(name.clone(), |n| n.to_string_lossy().into_owned());
        *by.entry(name).or_default() += mib;
    }
    let mut v: Vec<(String, u64)> = by.into_iter().filter(|(n, m)| *m >= 300 && !system_program(n)).collect();
    v.sort_by_key(|(_, m)| std::cmp::Reverse(*m));
    v.truncate(max);
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_text() {
        let t = "  Duration: 00:01:30.50, start: 0.0, bitrate: 1 kb/s\n  Stream #0:0[0x1](eng): Video: hevc (Main) (hvc1 / 0x31637668), yuv420p(tv, bt709), 3840x2160, 45 kb/s, 30 fps\n";
        assert_eq!(video_pictures(t, 2.0), Some(Pictures::Size(181, 3840, 2160)));
        let t = format!("{t}    Side data:\n      displaymatrix: rotation of -90.00 degrees\n");
        assert_eq!(video_pictures(&t, 2.0), Some(Pictures::Size(181, 2160, 3840)));
        assert_eq!(video_pictures("Invalid data found", 2.0), None);
        let (whole, note) = (Pictures::Size(100, 7680, 3840), "      spherical: equirectangular \n");
        assert_eq!(flat_views(whole.clone(), note, "auto", 0), Pictures::Size(800, 1600, 1600));
        assert_eq!(flat_views(whole.clone(), "", "yes", 960), Pictures::Size(800, 960, 960));
        assert_eq!(flat_views(whole.clone(), "", "auto", 0), whole);
        assert_eq!(flat_views(whole.clone(), note, "no", 0), whole);
    }

    #[test]
    fn fit_text() {
        let f = Fit::parse(
            "160 images 1738x1102 -> width 960, cpu\n@loom need ram 3412\n@loom need vram 1221\n@loom set max_width 960\n@loom set data_device cpu\n",
        );
        assert_eq!(f, Fit { width: 960, ram: 3412, vram: 1221 });
        assert_eq!(Fit::parse("5 images 700x500 -> width 700\n@loom set max_width 960\n").width, 700, "small pictures stay as they are");
        assert_eq!(Fit::parse("5 images 700x500 -> width 700\n@loom set max_width 0\n").width, 700);
    }

    #[test]
    fn programs_on_this_computer() {
        assert!(!crate::sys::programs().is_empty());
        assert!(system_program("systemd-oomd") && system_program("svchost.exe") && system_program("loom-studio") && !system_program("firefox"));
    }
}
