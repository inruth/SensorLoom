//! Small helpers: path and variable expansion, number formatting, repo root.
use indexmap::IndexMap;
use std::path::{Component, Path, PathBuf};

pub use crate::sys::{hostname, pid_alive};

/// `${VAR}` from `env` (missing = empty), then `~` -> home.
pub fn expand(s: &str, env: &IndexMap<String, String>) -> String {
    let re = regex::Regex::new(r"\$\{(\w+)\}").unwrap();
    let s = re.replace_all(s, |c: &regex::Captures| env.get(&c[1]).cloned().unwrap_or_default());
    expand_user(&s)
}

pub fn expand_user(s: &str) -> String {
    if s == "~" || s.starts_with("~/") {
        return format!("{}{}", crate::sys::home().to_string_lossy(), &s[1..]);
    }
    s.to_string()
}

/// Python `shlex.quote`.
pub fn shlex_quote(s: &str) -> String {
    if s.is_empty() {
        return "''".into();
    }
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "@%+=:,./-_".contains(c)) {
        return s.into();
    }
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

/// Python `repr(float)`, so float params reach (Python) entries as Python would print them.
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "nan".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf".into() } else { "-inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // shortest round-trip digits, then Python's choice between fixed and exponent notation
    let e = format!("{:e}", x); // e.g. "1.5e-5", "3e4"
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    if (-4..16).contains(&exp) {
        let s = format!("{}", x);
        if s.contains('.') {
            s
        } else {
            format!("{s}.0")
        }
    } else {
        format!("{mant}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Python `Path(p).resolve()` (non-strict): absolute, symlinks of the existing part followed,
/// `.`/`..` normalised, a missing tail kept as is.
pub fn resolve(p: impl AsRef<Path>) -> PathBuf {
    let p = p.as_ref();
    let abs = if p.is_absolute() { p.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(p) };
    let mut out = PathBuf::new();
    let mut existing = true;
    for c in abs.components() {
        match c {
            Component::RootDir | Component::Prefix(_) => out.push(c.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(n) => {
                out.push(n);
                if existing {
                    match std::fs::canonicalize(&out) {
                        Ok(c) => out = crate::sys::plain(c),
                        Err(_) => existing = false,
                    }
                }
            }
        }
    }
    out
}

pub fn now_iso() -> String {
    chrono::Local::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, false)
}

/// JSON with 1-space indent (as `json.dumps(indent=1)`), written atomically (temp + rename).
pub fn write_json(path: &Path, v: &serde_json::Value) -> std::io::Result<()> {
    let mut buf = Vec::new();
    let fmt = serde_json::ser::PrettyFormatter::with_indent(b" ");
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, fmt);
    serde::Serialize::serialize(v, &mut ser).map_err(std::io::Error::other)?;
    buf.push(b'\n');
    let tmp = path.with_file_name(format!("{}.tmp", path.file_name().unwrap().to_string_lossy()));
    std::fs::write(&tmp, buf)?;
    std::fs::rename(&tmp, path)
}

/// Name of the GPU that is used, from nvidia-smi ("" if none).
pub fn gpu_name() -> String {
    GpuInfo::parse(&gpu_query()).name
}

/// `<name>, <memory MiB>, <compute cap>` of the GPU that is used (`LOOM_GPU` overrides), "" if none.
/// Queried once per process.
pub fn gpu_query() -> String {
    std::env::var("LOOM_GPU").unwrap_or_else(|_| chosen_gpu().map(|g| g.line.clone()).unwrap_or_default())
}

/// The GPU that is used, of all that nvidia-smi lists.
#[derive(Debug, Clone, PartialEq)]
pub struct ChosenGpu {
    pub uuid: String,
    /// name, memory, compute capability as in `gpu_query`
    pub line: String,
    /// there are others: a step has to be told which one
    pub several: bool,
}

pub fn chosen_gpu() -> Option<&'static ChosenGpu> {
    static Q: std::sync::OnceLock<Option<ChosenGpu>> = std::sync::OnceLock::new();
    Q.get_or_init(|| {
        let o = crate::sys::quiet("nvidia-smi")
            .args(["--query-gpu=uuid,name,memory.total,compute_cap", "--format=csv,noheader,nounits"])
            .output()
            .ok()
            .filter(|o| o.status.success())?;
        let visible = visible_in_local_toml().or_else(|| std::env::var("CUDA_VISIBLE_DEVICES").ok());
        choose_gpu(&String::from_utf8_lossy(&o.stdout), visible.as_deref())
    })
    .as_ref()
}

/// CUDA_VISIBLE_DEVICES from [env] in config/local.toml, which goes before the shell's for every step.
fn visible_in_local_toml() -> Option<String> {
    let root = std::env::current_exe().ok().and_then(|p| find_root(&p)).or_else(|| find_root(&std::env::current_dir().ok()?))?;
    let t: toml::Table = std::fs::read_to_string(root.join("config/local.toml")).ok()?.parse().ok()?;
    t.get("env")?.get("CUDA_VISIBLE_DEVICES").map(crate::manifest::value_str)
}

/// The card with the most memory of those CUDA 13 supports; if there is none, of all. `visible`:
/// CUDA_VISIBLE_DEVICES, if the user limits the choice (numbers as nvidia-smi counts, or UUIDs).
/// setup.sh and setup.ps1 choose the same way: what they compile has to fit this card.
pub fn choose_gpu(list: &str, visible: Option<&str>) -> Option<ChosenGpu> {
    let all: Vec<(&str, &str)> = list.lines().filter_map(|l| l.trim().split_once(", ")).collect();
    let mig = visible.is_some_and(|v| v.contains("MIG-")); // part of a card, which only CUDA can choose
    let allowed =
        |i: usize, uuid: &str| mig || visible.is_none_or(|v| v.split(',').map(str::trim).any(|x| x == i.to_string() || (x.len() > 4 && uuid.starts_with(x))));
    let rank = |line: &str| {
        let g = GpuInfo::parse(line);
        (!g.too_old(), g.vram_mib.unwrap_or(0))
    };
    let mut best: Option<&(&str, &str)> = None;
    for (_, g) in all.iter().enumerate().filter(|(i, g)| allowed(*i, g.0)) {
        if best.is_none_or(|b| rank(g.1) > rank(b.1)) {
            best = Some(g);
        }
    }
    best.map(|(uuid, line)| ChosenGpu { uuid: uuid.to_string(), line: line.to_string(), several: all.len() > 1 && !mig })
}

/// A `gpu_query()` line taken apart; a bare GPU name is fine too (no memory, no arch).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GpuInfo {
    pub name: String,
    pub vram_mib: Option<u64>,
    /// compute capability, e.g. "8.9" (= TORCH_CUDA_ARCH_LIST)
    pub arch: Option<String>,
}

impl GpuInfo {
    pub fn parse(line: &str) -> GpuInfo {
        let parts: Vec<&str> = line.split(", ").collect();
        if parts.len() >= 3 {
            let (v, a) = (parts[parts.len() - 2].trim(), parts[parts.len() - 1].trim());
            let arch_ok = a
                .split_once('.')
                .is_some_and(|(x, y)| !x.is_empty() && !y.is_empty() && x.chars().all(|c| c.is_ascii_digit()) && y.chars().all(|c| c.is_ascii_digit()));
            if let (Ok(v), true) = (v.parse::<u64>(), arch_ok) {
                return GpuInfo { name: parts[..parts.len() - 2].join(", "), vram_mib: Some(v), arch: Some(a.to_string()) };
            }
        }
        GpuInfo { name: line.to_string(), vram_mib: None, arch: None }
    }

    /// CUDA 13 dropped the cards before compute capability 7.5 (GTX 10xx and older): nothing can be compiled for them.
    pub fn too_old(&self) -> bool {
        let Some((major, minor)) = self.arch.as_deref().and_then(|a| a.split_once('.')) else { return false };
        matches!((major.parse::<u32>(), minor.parse::<u32>()), (Ok(x), Ok(y)) if (x, y) < (7, 5))
    }
}

/// Strip ANSI escape sequences (colours, cursor moves) as the runner does before matching.
pub fn strip_ansi(s: &str) -> String {
    let re = regex::Regex::new(r"\x1b\[[0-9;?]*[A-Za-z]").unwrap();
    re.replace_all(s, "").into_owned()
}

/// Find the repo root: `LOOM_ROOT`, else the first ancestor of `start` with `modules/` and `pipelines/`.
pub fn find_root(start: &Path) -> Option<PathBuf> {
    if let Some(r) = std::env::var_os("LOOM_ROOT") {
        return Some(PathBuf::from(r));
    }
    start.ancestors().find(|d| d.join("modules").is_dir() && d.join("pipelines").is_dir()).map(Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_largest_usable_gpu_is_used() {
        let pick = |list: &str, visible: Option<&str>| choose_gpu(list, visible).map(|g| (g.uuid, g.several));
        let two = "GPU-aaaa1, NVIDIA GeForce GTX 1080 Ti, 11264, 6.1\nGPU-bbbb2, NVIDIA GeForce RTX 4060, 8188, 8.9\nGPU-cccc3, NVIDIA GeForce RTX 5090, 32607, 12.0\n";
        assert_eq!(pick(two, None), Some(("GPU-cccc3".into(), true)));
        assert_eq!(pick(two, Some("1")), Some(("GPU-bbbb2".into(), true)));
        assert_eq!(pick(two, Some("0,GPU-bbbb")), Some(("GPU-bbbb2".into(), true)), "the old one only if there is no other");
        assert_eq!(pick(two, Some("-1")), None, "the user hides them all");
        assert_eq!(pick(two, Some("")), None, "so does an empty value");
        assert_eq!(pick(two, Some("MIG-1234")), Some(("GPU-cccc3".into(), false)));
        assert_eq!(pick("GPU-aaaa1, NVIDIA GeForce RTX 4060, 8188, 8.9\n", None), Some(("GPU-aaaa1".into(), false)));
        assert_eq!(choose_gpu("GPU-x1234, NVIDIA GeForce RTX 5080, 16303, 12.0", None).unwrap().line, "NVIDIA GeForce RTX 5080, 16303, 12.0");
        assert_eq!(pick("", None), None);
    }

    #[test]
    fn floats_like_python() {
        for (x, s) in [
            (30000.0, "30000.0"),
            (0.0001, "0.0001"),
            (1e-5, "1e-05"),
            (0.5, "0.5"),
            (1e16, "1e+16"),
            (123456.789, "123456.789"),
            (-2.5, "-2.5"),
            (0.00015, "0.00015"),
        ] {
            assert_eq!(py_float(x), s, "{x}");
        }
    }

    #[test]
    fn quote_like_shlex() {
        assert_eq!(shlex_quote("/a/b.py"), "/a/b.py");
        assert_eq!(shlex_quote("a b"), "'a b'");
        assert_eq!(shlex_quote("it's"), "'it'\"'\"'s'");
    }
}
