//! What went wrong with a run, in plain words, and a report of it that is safe to make public.
//!
//! [`explain`] turns a failed run (status files and the end of the step's log) into a [`Problem`]:
//! a title, the likely reason and what to try. [`Problem::report`] writes the text for a bug
//! report: the step, the error lines and the machine, never the whole log, with [`Scrub`] taking
//! out paths, names of recordings, the user and the computer. Equal problems get the same
//! [`Problem::code`] on every machine, so reports of one problem can be found by it.
use crate::runs::{tail, RunDetail};
use crate::util::strip_ansi;
use crate::Modules;
use regex::Regex;
use serde_json::Value as J;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq)]
pub struct Problem {
    /// short id of the kind of problem ("vram", "disk", ...; "other" when not recognised)
    pub kind: &'static str,
    pub title: String,
    pub why: String,
    pub fixes: Vec<String>,
    /// the node that failed, to try again from
    pub node: Option<String>,
    /// "<module>:<entry>"; modules in local/ are "custom module"
    pub step: String,
    /// the program's own error line, as it is in the log
    pub error: String,
    /// the Setup tab helps with this one
    pub setup: bool,
    /// error lines for the report, scrubbed
    lines: Vec<String>,
}

struct Rule {
    kind: &'static str,
    pattern: &'static str,
    title: &'static str,
    why: &'static str,
    fixes: &'static [&'static str],
    setup: bool,
}

const VRAM: Rule = Rule {
    kind: "vram",
    pattern: r"(?i)cuda.{0,60}out of memory|OutOfMemoryError|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED",
    title: "The graphics card ran out of memory",
    why: "This step needs more graphics memory than was free.",
    fixes: &[
        "Close games, browsers and other programs that use the graphics card, then try again.",
        "If it happens again, choose a smaller picture size or fewer Gaussians in New run.",
    ],
    setup: false,
};

const RAM: Rule = Rule {
    kind: "ram",
    pattern: r"MemoryError|Cannot allocate memory|std::bad_alloc|not enough memory: you tried to allocate",
    title: "The computer ran out of memory",
    why: "This step needs more memory (RAM) than was free.",
    fixes: &["Close other programs, then try again.", "If it happens again, use fewer or smaller pictures."],
    setup: false,
};

/// Looked for in the log, last line first; on one line the first rule wins.
const RULES: &[Rule] = &[
    VRAM,
    RAM,
    Rule {
        kind: "disk",
        pattern: r"(?i)No space left on device|not enough space on the disk|\[Errno 28\]|os error (28|112)\b|disk quota exceeded",
        title: "The disk is full",
        why: "There was no room left to save this step's files.",
        fixes: &["Free some space (old runs in data/out are often the largest), then try again."],
        setup: false,
    },
    Rule {
        kind: "gpu",
        pattern: r"(?i)no CUDA GPUs are available|not compiled with CUDA|no kernel image is available|NVIDIA driver on your system is too old|Found no NVIDIA driver|CUDA driver initialization failed|CUDA driver version is insufficient",
        title: "The graphics card could not be used",
        why: "The NVIDIA driver, or the installed version of PyTorch, does not work with this graphics card.",
        fixes: &["Update the NVIDIA driver and restart the computer.", "Run the setup again.", "Or choose Run on: CPU in New run (slower)."],
        setup: true,
    },
    Rule {
        kind: "package",
        pattern: r"ModuleNotFoundError|No module named|ImportError|error while loading shared libraries|DLL load failed|Ninja is required to load C\+\+ extensions",
        title: "A part Sensorloom needs is missing",
        why: "The setup did not finish, or something was removed since.",
        fixes: &["Open Setup to see what is missing, and run the setup again."],
        setup: true,
    },
    Rule {
        kind: "program",
        pattern: r"(?i)\b(ffmpeg|colmap|ros2|rko_lio) not found|command not found|THREEDGRUT_DIR=.* not found",
        title: "A program Sensorloom needs is missing",
        why: "This step uses a program that is not installed, or cannot be found.",
        fixes: &["Open Setup to see what is missing, and run the setup again."],
        setup: true,
    },
    Rule {
        kind: "align",
        pattern: r"COLMAP produced no model|only \d+ images registered|the dataset has no posed images",
        title: "The pictures could not be lined up",
        why: "Too few pictures share enough detail to work out where each was taken from.",
        fixes: &[
            "Record again: move slowly, keep the pictures sharp, and let each one overlap the last by more than half.",
            "Walk around the subject. Turning on the spot does not work.",
            "Blank walls, glass and mirrors are hard. Keep something with texture in view.",
        ],
        setup: false,
    },
    Rule {
        kind: "recording",
        pattern: r"(?i)Invalid data found when processing input|moov atom not found|cannot identify image file|UnidentifiedImageError|image file is truncated|no image topic in this bag",
        title: "The recording could not be read",
        why: "The file is damaged, incomplete, or of a kind this step cannot read.",
        fixes: &["Check that the file opens in another program.", "Copy it from the camera again, or try another recording."],
        setup: false,
    },
    Rule {
        kind: "network",
        pattern: r"(?i)URLError|Temporary failure in name resolution|getaddrinfo failed|Could not resolve host|Connection (refused|reset|timed out)|Max retries exceeded|CERTIFICATE_VERIFY_FAILED",
        title: "A download did not work",
        why: "This step had to download something and could not reach the internet.",
        fixes: &["Check the internet connection, then try again."],
        setup: false,
    },
];

/// Looked for only when nothing above is in the log.
const GENERAL: &[Rule] = &[
    Rule {
        kind: "permission",
        pattern: r"(?i)PermissionError|Permission denied|Access is denied",
        title: "A file could not be opened or saved",
        why: "This account may not use the file or folder, or another program has it open.",
        fixes: &["Close programs that may have the file open.", "Check that you may write to the Sensorloom folder, then try again."],
        setup: false,
    },
    Rule {
        kind: "file",
        pattern: r"FileNotFoundError|No such file or directory|The system cannot find the (file|path)",
        title: "A file is missing",
        why: "The recording, or a file made by an earlier step, was moved or deleted.",
        fixes: &["Check that the recording is still where it was.", "Then start the run again, with Load into New run."],
        setup: false,
    },
];

const CRASHED: Rule = Rule {
    kind: "crash",
    pattern: "",
    title: "A program Sensorloom uses crashed",
    why: "It stopped suddenly, without saying why.",
    fixes: &["Try again: sometimes it works the second time.", "If it stops again, send a report so that it can be fixed."],
    setup: false,
};

const START: Rule = Rule {
    kind: "start",
    pattern: "",
    title: "A step could not be started",
    why: "The Python or program it runs with is missing or does not work.",
    fixes: &["Open Setup to see what is missing, and run the setup again."],
    setup: true,
};

const NO_OUTPUT: Rule = Rule {
    kind: "output",
    pattern: "",
    title: "A step finished without a result",
    why: "It ended normally but did not write the file the next step needs.",
    fixes: &["Look at the log below for a hint.", "If you cannot tell why, send a report."],
    setup: false,
};

const INTERRUPTED: Rule = Rule {
    kind: "interrupted",
    pattern: "",
    title: "The run was cut off",
    why: "The computer was shut down or restarted, or the program running the steps stopped.",
    fixes: &["Try again: the steps that were finished are kept."],
    setup: false,
};

const OTHER: Rule = Rule {
    kind: "other",
    pattern: "",
    title: "A step stopped with an error",
    why: "This is not one of the problems Sensorloom knows.",
    fixes: &["The message above may say what to change.", "If it does not, send a report so that it can be fixed or explained better."],
    setup: false,
};

fn compiled(rules: &'static [Rule], cell: &'static OnceLock<Vec<Regex>>) -> impl Iterator<Item = (&'static Rule, &'static Regex)> {
    rules.iter().zip(cell.get_or_init(|| rules.iter().map(|r| Regex::new(r.pattern).unwrap()).collect()))
}

/// The rule that explains this log, and the line it was found on.
fn find(lines: &[&str]) -> Option<(&'static Rule, String)> {
    static A: OnceLock<Vec<Regex>> = OnceLock::new();
    static B: OnceLock<Vec<Regex>> = OnceLock::new();
    for (rules, cell) in [(RULES, &A), (GENERAL, &B)] {
        for l in lines.iter().rev() {
            if let Some((r, _)) = compiled(rules, cell).find(|(_, rx)| rx.is_match(l)) {
                return Some((r, l.trim().to_string()));
            }
        }
    }
    None
}

fn is_error(l: &str) -> bool {
    static RX: OnceLock<Regex> = OnceLock::new();
    RX.get_or_init(|| Regex::new(r"^\s*(\w+\.)*\w*(Error|Exception|Interrupt|Exit)\b(:|$)|(?i)\b(error|fatal|failed|panicked|abort(ed)?|not found)\b|\bSIG(SEGV|FPE|ILL|ABRT|BUS|KILL|TERM)\b").unwrap())
        .is_match(l)
}

/// The log of the last attempt, without colours, `@loom` lines and progress bars.
fn last_attempt(log: &str) -> Vec<String> {
    let v: Vec<String> = log
        .lines()
        .map(|l| strip_ansi(l.rsplit('\r').find(|x| !x.trim().is_empty()).unwrap_or("")).trim_end().to_string())
        .filter(|l| !l.trim().is_empty() && !l.trim_start().starts_with("@loom "))
        .collect();
    let from = v.iter().rposition(|l| l.starts_with("loom: ") && l.contains("retrying (attempt")).map_or(0, |i| i + 1);
    v[from..].to_vec()
}

fn s<'a>(v: &'a J, k: &str) -> &'a str {
    v.get(k).and_then(J::as_str).unwrap_or("")
}

/// Module id for a report; one of the user's own (in local/, or not known) is not named.
fn public_module(mods: &Modules, id: &str) -> String {
    match mods.map.get(id) {
        Some(m) if !m.dir.starts_with(mods.root.join("local")) => id.to_string(),
        _ => "custom module".into(),
    }
}

/// Why this run failed or was cut off; `None` for any other run.
pub fn explain(mods: &Modules, d: &RunDetail) -> Option<Problem> {
    if !matches!(d.state.as_str(), "failed" | "interrupted") {
        return None;
    }
    let none = J::Null;
    let node = d
        .nodes
        .iter()
        .find(|(n, st)| s(n, "state") == "failed" || st.as_ref().is_some_and(|st| s(st, "state") == "failed" && s(n, "state") != "reused"))
        .or_else(|| d.nodes.iter().find(|(n, _)| s(n, "state") == "running"));
    let st = node.and_then(|(_, st)| st.as_ref()).unwrap_or(&none);
    let log = match node {
        Some((n, _)) => last_attempt(&tail(&d.dir.join(s(n, "out")).join(format!("{}.log", s(n, "entry"))), 64 * 1024)),
        None => vec![],
    };
    let runner = last_attempt(&tail(&d.dir.join("runner.log"), 16 * 1024));
    let end: Vec<&str> = log[log.len().saturating_sub(80)..].iter().map(String::as_str).collect();
    let status = s(st, "error").to_string();
    let rc = st.get("exit_code").and_then(J::as_i64).unwrap_or(0);
    // Windows: 0xC0000005 and the like; Unix: a signal
    let crashed = rc < 0 || matches!(rc, 134 | 136 | 139);
    let last_error = || end.iter().rev().find(|l| is_error(l)).or(end.last()).map(|l| l.trim().to_string());

    let (rule, error) = if d.state == "interrupted" {
        let p = runner.iter().find(|l| l.contains("panicked at")).cloned().unwrap_or_default();
        (&INTERRUPTED, p)
    } else if status.contains("out of VRAM") || status.contains("out of RAM") {
        let r = if status.contains("VRAM") { &VRAM } else { &RAM };
        let rx = Regex::new(r.pattern).unwrap();
        (r, end.iter().rev().find(|l| rx.is_match(l)).map(|l| l.trim().to_string()).unwrap_or(status))
    } else if status.starts_with("spawn:") {
        (&START, status)
    } else if status.starts_with("missing output") {
        (&NO_OUTPUT, status)
    } else if let Some(f) = find(&end) {
        f
    } else if crashed {
        (&CRASHED, last_error().unwrap_or(status))
    } else {
        let from_runner = || runner.iter().rev().find(|l| is_error(l)).map(|l| l.trim().to_string());
        (&OTHER, last_error().or_else(from_runner).unwrap_or(status))
    };

    let step = node.map(|(n, _)| format!("{}:{}", public_module(mods, s(n, "module")), s(n, "entry"))).unwrap_or_else(|| "the run".into());
    let scrub = Scrub::for_run(mods, d);
    // the error itself and where in the code it was; not the rest of the log
    let mut lines: Vec<String> = end.iter().filter(|l| l.trim_start().starts_with("File \"") || is_error(l)).map(|l| scrub.line(l)).collect();
    lines.drain(..lines.len().saturating_sub(12));
    let own = scrub.line(&error);
    if !own.is_empty() && !lines.contains(&own) {
        lines.push(own);
    }
    Some(Problem {
        kind: rule.kind,
        title: rule.title.into(),
        why: rule.why.into(),
        fixes: rule.fixes.iter().map(|x| x.to_string()).collect(),
        node: node.map(|(n, _)| s(n, "id").to_string()),
        step,
        error,
        setup: rule.setup,
        lines,
    })
}

/// What the report says about the machine.
#[derive(Debug, Clone, Default)]
pub struct Machine {
    pub version: String,
    pub gpu: String,
    pub vram_mib: u64,
    pub ram_mib: u64,
}

impl Machine {
    pub fn text(&self) -> String {
        let gb = |m: u64| format!("{:.0} GB", m as f64 / 1024.0);
        let gpu = if self.gpu.is_empty() { "none".into() } else { format!("{} ({})", self.gpu, gb(self.vram_mib)) };
        format!("Sensorloom {} on {} ({})\nGPU: {gpu}\nMemory: {}", self.version, system(), std::env::consts::ARCH, gb(self.ram_mib))
    }
}

/// "Ubuntu 24.04 LTS", "Windows"
pub fn system() -> String {
    let named = std::fs::read_to_string("/etc/os-release")
        .ok()
        .and_then(|t| t.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=").map(|x| x.trim_matches('"').to_string())));
    named.unwrap_or_else(|| if cfg!(windows) { "Windows".into() } else { std::env::consts::OS.into() })
}

/// Short code of a problem: the same for the same problem, whatever the numbers in its message.
pub fn code(kind: &str, step: &str, error: &str) -> String {
    let error = Regex::new(r"0x[0-9a-fA-F]+|\d+").unwrap().replace_all(error, "#");
    let h = Sha256::digest(format!("{kind}|{step}|{error}"));
    format!("SL-{:02X}{:02X}{:02X}{:02X}", h[0], h[1], h[2], h[3])
}

impl Problem {
    pub fn code(&self) -> String {
        // a recognised problem is one problem, however its message reads
        let known = !matches!(self.kind, "other" | "crash" | "package" | "output" | "interrupted");
        code(self.kind, &self.step, if known { "" } else { self.lines.last().map_or("", String::as_str) })
    }

    pub fn report_title(&self) -> String {
        format!("{} ({}) [{}]", self.title, self.step, self.code())
    }

    /// The text of a public report.
    pub fn report(&self, m: &Machine) -> String {
        report_text(&self.title, &self.step, &self.code(), &self.lines, m)
    }
}

pub fn report_text(title: &str, step: &str, code: &str, lines: &[String], m: &Machine) -> String {
    let error = if lines.is_empty() { "(no message)".to_string() } else { lines.join("\n") };
    format!("What I was doing: \n\n**{title}**\nStep: {step}\nCode: {code}\n\n{}\n\n```text\n{}\n```\n", m.text(), error.replace("```", "'''"))
}

/// Takes private details out of a line: known names (folders, recordings, the run, the user, the
/// computer) and anything that looks like a path, a recording, an address or an e-mail.
pub struct Scrub {
    /// whole paths, taken out before anything else: they may have spaces
    paths: Vec<Regex>,
    known: Vec<(Regex, &'static str)>,
}

const CODE: &[&str] = &["py", "rs", "sh", "ps1", "cpp", "cc", "cxx", "c", "h", "hpp", "cu", "cuh", "so", "dll", "toml"];

/// A path in a report: the file name of code, nothing of anything else.
fn path_name(p: &str) -> String {
    let name = p.rsplit(['/', '\\']).next().unwrap_or("");
    let code = name.split('.').skip(1).any(|x| CODE.contains(&x));
    if code {
        name.to_string()
    } else {
        "<path>".into()
    }
}

impl Default for Scrub {
    fn default() -> Self {
        Self::new(vec![])
    }
}

impl Scrub {
    /// `known`: (text, what to put there), on top of the user, the home folder and the computer.
    pub fn new(mut known: Vec<(String, &'static str)>) -> Scrub {
        for k in ["USER", "USERNAME", "LOGNAME"] {
            known.push((std::env::var(k).unwrap_or_default(), "<user>"));
        }
        let home = crate::sys::home();
        known.push((home.file_name().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default(), "<user>"));
        known.push((home.to_string_lossy().into_owned(), "<path>"));
        known.push((crate::util::hostname(), "<computer>"));
        known.retain(|(t, _)| t.chars().count() >= 3 && t != "root");
        known.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        known.dedup();
        let rx = |t: &str| {
            // whole words only: the user "tor" is not in "torch"
            let edge = |c: Option<char>| if c.is_some_and(|c| c.is_alphanumeric() || c == '_') { r"\b" } else { "" };
            Regex::new(&format!("(?i){}{}{}", edge(t.chars().next()), regex::escape(t), edge(t.chars().last()))).unwrap()
        };
        Scrub { paths: vec![], known: known.iter().map(|(t, with)| (rx(t), *with)).collect() }
    }

    fn for_run(mods: &Modules, d: &RunDetail) -> Scrub {
        let mut known = vec![(s(&d.record, "name").to_string(), "<run>")];
        let mut paths = vec![];
        for v in d.record.get("inputs").and_then(J::as_object).into_iter().flat_map(|m| m.values()).filter_map(J::as_str) {
            let p = Path::new(v);
            paths.push(v.to_string());
            paths.extend(p.canonicalize().map(|p| crate::sys::plain(p).to_string_lossy().into_owned()));
            for t in [p.file_name(), p.file_stem()].into_iter().flatten() {
                known.push((t.to_string_lossy().into_owned(), "<recording>"));
            }
        }
        for m in mods.map.values().filter(|m| m.dir.starts_with(mods.root.join("local"))) {
            known.push((m.id.clone(), "<module>"));
            known.push((m.id.rsplit('.').next().unwrap_or("").to_string(), "<module>"));
        }
        paths.retain(|p| p.len() > 3);
        paths.sort_by_key(|p| std::cmp::Reverse(p.len()));
        Scrub { paths: paths.iter().map(|p| Regex::new(&regex::escape(p)).unwrap()).collect(), ..Scrub::new(known) }
    }

    pub fn line(&self, l: &str) -> String {
        static RX: OnceLock<[Regex; 6]> = OnceLock::new();
        let [quoted, spaced, path, media, mail, ip] = RX.get_or_init(|| {
            [
                // quoted: may have spaces
                Regex::new(r#"(["'`])((?:~|\.{1,2})?[/\\]|[A-Za-z]:[/\\]|data[/\\](?:in|out)[/\\])([^"'`]*)(["'`])"#).unwrap(),
                // not quoted, with spaces: up to the ending of a recording
                Regex::new(r#"(?i)(^|[\s=:(\[,<])(?:(?:file://)?(?:~|\.{1,2})?/|[a-z]:[/\\]|\\\\|data[/\\](?:in|out)[/\\])[^"'`]*\.(?:mp4|mov|mkv|avi|insv|360|jpe?g|png|heic|dng|webp|tiff?|bag|mcap|db3|ply|zip)\b"#).unwrap(),
                Regex::new(r#"(^|[\s=:(\[,<])((?:file://)?(?:~|\.{1,2})?/[^\s"'`:,;)\]>]+|[A-Za-z]:[/\\][^\s"'`:,;)\]>]+|\\\\[^\s"'`:,;)\]>]+|data[/\\](?:in|out)[/\\][^\s"'`:,;)\]>]+)"#).unwrap(),
                Regex::new(r"(?i)[^\s/\\:=(\[,'\x22`]+\.(mp4|mov|mkv|avi|insv|360|jpe?g|png|heic|dng|webp|tiff?|bag|mcap|db3|ply|zip)\b").unwrap(),
                Regex::new(r"[\w.+-]+@[\w-]+\.[\w.-]+").unwrap(),
                Regex::new(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b").unwrap(),
            ]
        });
        let mut l = strip_ansi(l).to_string();
        for rx in &self.paths {
            l = rx.replace_all(&l, regex::NoExpand("<path>")).into_owned();
        }
        // paths first: a name replaced inside one would hide where it ends
        let l = quoted.replace_all(&l, |c: &regex::Captures| format!("{}{}{}", &c[1], path_name(&format!("{}{}", &c[2], &c[3])), &c[4]));
        let l = spaced.replace_all(&l, "${1}<path>");
        let l = path.replace_all(&l, |c: &regex::Captures| format!("{}{}", &c[1], path_name(&c[2])));
        let l = mail.replace_all(&l, "<e-mail>");
        let l = ip.replace_all(&l, "<address>");
        let mut l = l.into_owned();
        for (rx, with) in &self.known {
            l = rx.replace_all(&l, regex::NoExpand(with)).into_owned();
        }
        let l = media.replace_all(&l, "<file>").into_owned();
        let l = l.trim();
        if l.chars().count() > 240 {
            format!("{}…", l.chars().take(240).collect::<String>())
        } else {
            l.to_string()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn run(name: &str, state: &str, status: J, log: &str) -> (Modules, RunDetail) {
        let root = std::env::temp_dir().join(format!("loom-problem-{}-{name}", std::process::id()));
        let dir = root.join("data/out/secretrun");
        std::fs::create_dir_all(dir.join("train")).unwrap();
        std::fs::write(dir.join("train/main.log"), log).unwrap();
        let mut mods = Modules { root: root.clone(), ..Default::default() };
        for (id, at) in [("trainers.gsplat", "modules/trainers/gsplat"), ("fusion.privaterig", "local/modules/fusion/privaterig")] {
            let text = format!("[module]\nid = \"{id}\"\nname = \"x\"\ncategory = \"{}\"\n[entries.main]\nrun = \"x.py\"\n", id.split('.').next().unwrap());
            let at = root.join(at);
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join("module.toml"), text).unwrap();
        }
        std::fs::create_dir_all(root.join("pipelines")).unwrap();
        if let Ok(m) = Modules::load(&root) {
            mods = m;
        }
        let node =
            json!({"id": "train", "module": "trainers.gsplat", "entry": "main", "out": "train", "state": if state == "failed" { "failed" } else { "running" }});
        let record = json!({"name": "secretrun", "inputs": {"video": "/data/clients/BigCorp Studio.MP4"}});
        (mods, RunDetail { dir, record, state: state.into(), nodes: vec![(node, Some(status))] })
    }

    fn kind(name: &str, status: J, log: &str) -> Problem {
        let (m, d) = run(name, "failed", status, log);
        let p = explain(&m, &d).unwrap();
        std::fs::remove_dir_all(&m.root).unwrap();
        p
    }

    #[test]
    fn known_problems() {
        let st = json!({"state": "failed", "error": "exit 1", "exit_code": 1});
        for (i, (want, log)) in [
            ("vram", "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB"),
            ("ram", "numpy.core._exceptions._ArrayMemoryError: Unable to allocate 9 GiB"),
            ("disk", "OSError: [Errno 28] No space left on device: '/x/y'"),
            ("gpu", "RuntimeError: No CUDA GPUs are available"),
            ("package", "ModuleNotFoundError: No module named 'utils'"),
            ("package", "RuntimeError: Ninja is required to load C++ extensions (pip install ninja to get it)"),
            ("program", "ffmpeg not found"),
            ("align", "only 2 images registered"),
            ("recording", "[mov,mp4] moov atom not found\nTraceback (most recent call last):\nsubprocess.CalledProcessError: Command returned 1"),
            ("network", "urllib.error.URLError: <urlopen error [Errno -3] Temporary failure in name resolution>"),
            ("permission", "PermissionError: [Errno 13] Permission denied: 'x'"),
            ("file", "FileNotFoundError: [Errno 2] No such file or directory: 'x'"),
            ("other", "ValueError: shapes do not match"),
        ]
        .into_iter()
        .enumerate()
        {
            let p = kind(&format!("known{i}"), st.clone(), &format!("step 1\n{log}\n"));
            assert_eq!(p.kind, want, "{log}");
            assert!(!p.title.is_empty() && !p.fixes.is_empty());
        }
    }

    #[test]
    fn from_the_status() {
        let k = |n: &str, e: &str, rc: i64| kind(n, json!({"state": "failed", "error": e, "exit_code": rc}), "iteration 12\n").kind;
        assert_eq!(k("s1", "exit 1 (out of VRAM, after 3 attempt(s))", 1), "vram");
        assert_eq!(k("s2", "exit 137 (out of RAM, after 1 attempt(s))", 137), "ram");
        assert_eq!(k("s3", "spawn: No such file or directory (os error 2)", 0), "start");
        assert_eq!(k("s4", "missing output 'splat' (splat.ply)", 0), "output");
        assert_eq!(k("s5", "exit -11", -11), "crash");
        assert_eq!(k("s6", "exit -1073741819", -1073741819), "crash");
    }

    #[test]
    fn an_earlier_attempt_does_not_explain_the_last_one() {
        let log = "CUDA out of memory\nloom: trainers.gsplat:main ran out of VRAM (exit 1); retrying (attempt 2/3)\nOSError: No space left on device\n";
        assert_eq!(kind("attempts", json!({"state": "failed", "error": "exit 1", "exit_code": 1}), log).kind, "disk");
    }

    #[test]
    fn other_runs_have_no_problem() {
        for state in ["ok", "running", "cancelled"] {
            let (m, mut d) = run(state, "failed", J::Null, "");
            d.state = state.into();
            assert_eq!(explain(&m, &d), None);
            std::fs::remove_dir_all(&m.root).unwrap();
        }
        let (m, d) = run("cut", "interrupted", json!({"state": "running"}), "");
        let p = explain(&m, &d).unwrap();
        assert_eq!((p.kind, p.node.as_deref()), ("interrupted", Some("train")));
        std::fs::remove_dir_all(&m.root).unwrap();
    }

    #[test]
    fn a_report_has_nothing_private() {
        let log = "loading /data/clients/BigCorp Studio.MP4 for jane\nError opening input file /data/clients/BigCorp Studio.MP4.\nframe 12 of secret stuff\nTraceback (most recent call last):\n  File \"/home/jane/Sensorloom/modules/trainers/gsplat/train.py\", line 41, in main\n    secret_source_line()\nValueError: cannot use '/data/clients/BigCorp Studio.MP4' of secretrun, privaterig, BigCorp Studio, mail jane@bigcorp.com 10.0.0.7\n";
        let p = kind("private", json!({"state": "failed", "error": "exit 1", "exit_code": 1}), log);
        let m = Machine { version: "1.2.3".into(), gpu: "NVIDIA X".into(), vram_mib: 8188, ram_mib: 16000 };
        let r = format!("{}\n{}", p.report_title(), p.report(&m));
        for bad in ["jane", "BigCorp", "bigcorp", "secret", "clients", "privaterig", "/home", "10.0.0.7", "frame 12"] {
            assert!(!r.contains(bad), "{bad} in {r}");
        }
        for good in ["ValueError: cannot use", "File \"train.py\", line 41", "trainers.gsplat:main", "1.2.3", "NVIDIA X (8 GB)", &p.code()] {
            assert!(r.contains(good), "{good} not in {r}");
        }
    }

    #[test]
    fn scrub_paths() {
        let s = Scrub::new(vec![("tor".into(), "<user>")]);
        for (l, want) in [
            (r"cannot open C:\Users\Jane\clip.mov now", "cannot open <path> now"),
            (r#"File "C:\Users\Jane Doe\app\train.py", line 3"#, r#"File "train.py", line 3"#),
            ("Error opening input file /tmp/My Secret Studio.mp4.", "Error opening input file <path>."),
            (r"Error opening D:\Client X\day 1\a b.MOV: bad", "Error opening <path>: bad"),
            ("missing data/in/big studio/a.jpg now", "missing <path> now"),
            ("missing data/in/studio/a.jpg", "missing <path>"),
            ("cannot read IMG_office_01.JPG", "cannot read <file>"),
            ("tor uses torch at 3/4 and/or 1.5", "<user> uses torch at 3/4 and/or 1.5"),
            ("app/gui/src/main.rs:12 panicked", "app/gui/src/main.rs:12 panicked"),
            ("input=/srv/x/y.bin: bad", "input=<path>: bad"),
        ] {
            assert_eq!(s.line(l), want);
        }
    }

    #[test]
    fn same_problem_same_code() {
        assert_eq!(code("other", "a:b", "bad value 12 at 0x7f"), code("other", "a:b", "bad value 9 at 0x12"));
        assert_ne!(code("other", "a:b", "bad value"), code("other", "a:c", "bad value"));
    }
}
