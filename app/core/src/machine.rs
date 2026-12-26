//! Machine profile and memory budgets (docs/MODULES.md, "Memory: fit, budgets, retry").
//!
//! `~/.config/sensorloom/machine.toml` is written once (well under a second: /proc/meminfo, one
//! nvidia-smi call, which OOM killer runs) and then only updated when the learned headroom
//! changes. A budget is "free now minus headroom % of the total"; the headroom grows after an
//! out-of-memory failure and shrinks slowly after successful runs.
use crate::sys::meminfo;
use crate::util::now_iso;
use std::path::PathBuf;
use std::process::Command;

pub const RAM_START: f64 = 20.0;
pub const RAM_MIN: f64 = 12.0;
pub const RAM_MAX: f64 = 35.0;
pub const VRAM_START: f64 = 10.0;
pub const VRAM_MIN: f64 = 5.0;
pub const VRAM_MAX: f64 = 25.0;
/// added to a resource's headroom after it ran out
pub const FAIL_STEP: f64 = 10.0;
/// removed after this many successful fitted runs in a row
pub const OK_STREAK: u32 = 5;
pub const OK_STEP: f64 = 2.0;

#[derive(Debug, Clone)]
pub struct Machine {
    pub path: PathBuf,
    pub created: String,
    pub gpu: String,
    pub vram_mib: u64,
    pub ram_mib: u64,
    pub swap_mib: u64,
    /// VRAM in use when the profile was made (desktop, compositor)
    pub desktop_vram_mib: u64,
    pub oom_killer: String,
    pub headroom_ram: f64,
    pub headroom_vram: f64,
    pub ok_streak: u32,
    pub failures_ram: u32,
    pub failures_vram: u32,
}

pub fn path() -> PathBuf {
    let base = crate::sys::config_dir();
    let p = base.join("sensorloom/machine.toml");
    // the profile of the app's earlier name (gsp) carries over: headroom learned from past runs
    let old = base.join("gsp/machine.toml");
    if !p.exists() && old.exists() {
        let _ = std::fs::create_dir_all(base.join("sensorloom"));
        let _ = std::fs::copy(&old, &p);
    }
    p
}

/// (name, total, used, free) MiB of the GPU that is used, if nvidia-smi works.
pub fn gpu() -> Option<(String, u64, u64, u64)> {
    let which = crate::util::chosen_gpu()?;
    let o = crate::sys::quiet("nvidia-smi")
        .args(["-i", which.uuid.as_str()])
        .args(["--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    let line = String::from_utf8_lossy(&o.stdout).lines().next()?.to_string();
    let f: Vec<&str> = line.split(',').map(str::trim).collect();
    let n = |i: usize| f.get(i).and_then(|x| x.parse::<u64>().ok());
    Some((f.first()?.to_string(), n(1)?, n(2)?, n(3)?))
}

fn oom_killer() -> String {
    if cfg!(windows) {
        return "none".into();
    }
    if let Ok(rd) = std::fs::read_dir("/proc") {
        for e in rd.flatten() {
            let p = e.path();
            if std::fs::read_to_string(p.join("comm")).map(|c| c.trim() == "earlyoom").unwrap_or(false) {
                let cmd = std::fs::read(p.join("cmdline")).unwrap_or_default();
                let cmd: Vec<String> = cmd.split(|b| *b == 0).filter(|x| !x.is_empty()).map(|x| String::from_utf8_lossy(x).into_owned()).collect();
                return cmd.join(" ");
            }
        }
    }
    let oomd = Command::new("systemctl").args(["is-active", "systemd-oomd"]).output();
    if oomd.map(|o| String::from_utf8_lossy(&o.stdout).trim() == "active").unwrap_or(false) {
        return "systemd-oomd".into();
    }
    "kernel".into()
}

impl Machine {
    /// Read the profile, or measure and write it (first run on this machine).
    pub fn load() -> Machine {
        let p = path();
        if let Some(m) = std::fs::read_to_string(&p).ok().and_then(|s| s.parse::<toml::Table>().ok()).map(|t| Machine::from_table(p.clone(), &t)) {
            return m;
        }
        let (ram, _, swap) = meminfo();
        let (gname, vtotal, vused, _) = gpu().unwrap_or_default();
        let m = Machine {
            path: p,
            created: now_iso(),
            gpu: gname,
            vram_mib: vtotal,
            ram_mib: ram,
            swap_mib: swap,
            desktop_vram_mib: vused,
            oom_killer: oom_killer(),
            headroom_ram: RAM_START,
            headroom_vram: VRAM_START,
            ok_streak: 0,
            failures_ram: 0,
            failures_vram: 0,
        };
        m.save();
        m
    }

    fn from_table(path: PathBuf, t: &toml::Table) -> Machine {
        let sect = |k: &str| t.get(k).and_then(toml::Value::as_table).cloned().unwrap_or_default();
        let (mach, head, learn) = (sect("machine"), sect("headroom"), sect("learn"));
        let s = |tb: &toml::Table, k: &str| tb.get(k).and_then(toml::Value::as_str).unwrap_or("").to_string();
        let u = |tb: &toml::Table, k: &str| tb.get(k).and_then(toml::Value::as_integer).unwrap_or(0).max(0) as u64;
        let f = |tb: &toml::Table, k: &str, d: f64| tb.get(k).and_then(|v| v.as_float().or_else(|| v.as_integer().map(|i| i as f64))).unwrap_or(d);
        Machine {
            path,
            created: s(&mach, "created"),
            gpu: s(&mach, "gpu"),
            vram_mib: u(&mach, "vram_mib"),
            ram_mib: u(&mach, "ram_mib"),
            swap_mib: u(&mach, "swap_mib"),
            desktop_vram_mib: u(&mach, "desktop_vram_mib"),
            oom_killer: s(&mach, "oom_killer"),
            headroom_ram: f(&head, "ram_pct", RAM_START).clamp(RAM_MIN, RAM_MAX),
            headroom_vram: f(&head, "vram_pct", VRAM_START).clamp(VRAM_MIN, VRAM_MAX),
            ok_streak: u(&learn, "ok_streak") as u32,
            failures_ram: u(&learn, "failures_ram") as u32,
            failures_vram: u(&learn, "failures_vram") as u32,
        }
    }

    pub fn save(&self) {
        let body = format!(
            "# Sensorloom machine profile: measured once, headroom learned from runs (docs/MODULES.md, \"Memory\").\n\
             # Delete this file to measure again.\n\n\
             [machine]\ncreated = {:?}\ngpu = {:?}\nvram_mib = {}\nram_mib = {}\nswap_mib = {}\ndesktop_vram_mib = {}\noom_killer = {:?}\n\n\
             [headroom]   # % of the total kept free; budget = free now - headroom\nram_pct = {:.1}\nvram_pct = {:.1}\n\n\
             [learn]\nok_streak = {}\nfailures_ram = {}\nfailures_vram = {}\n",
            self.created,
            self.gpu,
            self.vram_mib,
            self.ram_mib,
            self.swap_mib,
            self.desktop_vram_mib,
            self.oom_killer,
            self.headroom_ram,
            self.headroom_vram,
            self.ok_streak,
            self.failures_ram,
            self.failures_vram
        );
        if let Some(d) = self.path.parent() {
            let _ = std::fs::create_dir_all(d);
        }
        let tmp = self.path.with_extension("toml.tmp");
        if std::fs::write(&tmp, body).is_ok() {
            let _ = std::fs::rename(&tmp, &self.path);
        }
    }

    /// (ram, vram) MiB a step may use right now.
    pub fn budget(&self) -> (i64, i64) {
        let (total, avail, _) = meminfo();
        let ram = avail as i64 - (total as f64 * self.headroom_ram / 100.0) as i64;
        let vram = match gpu() {
            Some((_, t, _, free)) => free as i64 - (t as f64 * self.headroom_vram / 100.0) as i64,
            None => 0,
        };
        (ram, vram)
    }

    /// `res` ran out: widen its headroom (persisted).
    pub fn learn_fail(&mut self, res: &str) {
        let fresh = Machine::load(); // another run may have updated it meanwhile
        *self = fresh;
        if res == "vram" {
            self.headroom_vram = (self.headroom_vram + FAIL_STEP).min(VRAM_MAX);
            self.failures_vram += 1;
        } else {
            self.headroom_ram = (self.headroom_ram + FAIL_STEP).min(RAM_MAX);
            self.failures_ram += 1;
        }
        self.ok_streak = 0;
        self.save();
    }

    /// A fitted step succeeded: after OK_STREAK in a row, narrow both headrooms a little.
    pub fn learn_ok(&mut self) {
        *self = Machine::load();
        self.ok_streak += 1;
        if self.ok_streak >= OK_STREAK {
            self.headroom_ram = (self.headroom_ram - OK_STEP).max(RAM_MIN);
            self.headroom_vram = (self.headroom_vram - OK_STEP).max(VRAM_MIN);
            self.ok_streak = 0;
        }
        self.save();
    }
}

/// VRAM (MiB) used by `pids` according to nvidia-smi.
pub fn pids_vram(pids: &[i32]) -> u64 {
    let Ok(o) = crate::sys::quiet("nvidia-smi").args(["--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]).output() else {
        return 0;
    };
    String::from_utf8_lossy(&o.stdout)
        .lines()
        .filter_map(|l| {
            let (p, m) = l.split_once(',')?;
            let p = p.trim().parse::<i32>().ok()?;
            pids.contains(&p).then(|| m.trim().parse::<u64>().ok()).flatten()
        })
        .sum()
}

/// Was this failure an out-of-memory? `Some("vram")` for a CUDA OOM in the log, `Some("ram")`
/// when the process was killed and the journal shows an OOM killer acting since `since_epoch`.
pub fn classify_failure(log_tail: &str, rc: i32, since_epoch: i64) -> Option<&'static str> {
    let cuda = regex::Regex::new(r"(?i)cuda.{0,60}out of memory|OutOfMemoryError|cudaErrorMemoryAllocation|CUBLAS_STATUS_ALLOC_FAILED").unwrap();
    if cuda.is_match(log_tail) {
        return Some("vram");
    }
    let killed = matches!(rc, 137 | 143 | -9 | -15);
    let ram_log = regex::Regex::new(r"(?i)MemoryError|Cannot allocate memory|std::bad_alloc").unwrap();
    if ram_log.is_match(log_tail) {
        return Some("ram");
    }
    if killed {
        let j = Command::new("journalctl")
            .args(["--since", &format!("@{since_epoch}"), "--no-pager", "-q", "-o", "cat"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default();
        let oom =
            regex::Regex::new(r"(?i)earlyoom.*sending SIG(TERM|KILL)|sending SIG(TERM|KILL) to process|Out of memory: Killed|oom-kill|systemd-oomd.*Killed")
                .unwrap();
        if oom.is_match(&j) || rc == 137 || rc == -9 {
            return Some("ram");
        }
    }
    None
}

/// What to do about a failure whose cause is this computer and not the run.
pub fn advice(log_tail: &str) -> Option<String> {
    let has = |xs: &[&str]| xs.iter().any(|x| log_tail.contains(x));
    let s = if has(&["no kernel image is available"]) {
        "the GPU code was compiled for another graphics card: run ./setup.sh again"
    } else if has(&["NVIDIA driver on your system is too old", "CUDA driver version is insufficient"]) {
        "the NVIDIA driver is too old: update it to 580 or newer and restart the computer"
    } else if has(&["insufficient shared memory", "unable to allocate shared memory", "unable to write to file </torch_"]) {
        "this container has too little shared memory: start it with --shm-size=8g or more"
    } else if has(&["No space left on device", "There is not enough space on the disk"]) {
        "the disk is full"
    } else {
        return None;
    };
    Some(crate::sys::setup_hint(s))
}

#[cfg(test)]
mod tests {
    use super::{advice, classify_failure};

    #[test]
    fn advice_for_problems_of_the_computer() {
        let a = |s: &str| advice(s).unwrap_or_default();
        assert!(a("RuntimeError: CUDA error: no kernel image is available for execution on the device").contains("another graphics card"));
        assert!(a("RuntimeError: The NVIDIA driver on your system is too old (found version 12080)").contains("580"));
        assert!(a("OSError: [Errno 28] No space left on device").contains("disk is full"));
        assert!(a("RuntimeError: unable to write to file </torch_12_34_0>: No space left on device (28)").contains("shared memory"));
        assert_eq!(advice("ValueError: bad input"), None);
    }

    #[test]
    fn cuda_out_of_memory() {
        assert_eq!(classify_failure("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", 1, 0), Some("vram"));
        assert_eq!(classify_failure("RuntimeError: CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate", 1, 0), Some("vram"));
    }

    #[test]
    fn ram() {
        assert_eq!(classify_failure("numpy.core._exceptions.MemoryError: Unable to allocate", 1, 0), Some("ram"));
        assert_eq!(classify_failure("terminate called after throwing an instance of std::bad_alloc", 134, 0), Some("ram"));
    }

    #[test]
    fn other_failures_are_not_retried() {
        assert_eq!(classify_failure("ValueError: bad input", 1, 0), None);
        assert_eq!(classify_failure("", 2, 0), None);
    }
}
