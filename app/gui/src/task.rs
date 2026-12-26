//! A program the app runs in the background (an update, setup): its output goes to a log file, of which
//! the last lines are shown.
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};

pub struct Task {
    child: Child,
    pub log: PathBuf,
}

impl Task {
    pub fn start(mut c: Command, log: &Path) -> std::io::Result<Task> {
        if let Some(d) = log.parent() {
            std::fs::create_dir_all(d)?;
        }
        let out = std::fs::File::create(log)?;
        let err = out.try_clone()?;
        let child = c.stdin(Stdio::null()).stdout(out).stderr(err).spawn()?;
        Ok(Task { child, log: log.to_path_buf() })
    }

    /// None while it runs, then whether it succeeded.
    pub fn poll(&mut self) -> Option<bool> {
        self.child.try_wait().ok().flatten().map(|s| s.success())
    }
}

/// The last `n` lines of a log that say something, without colours; of a line that a progress bar wrote over
/// and over, its last state.
pub fn tail(log: &Path, n: usize) -> Vec<String> {
    let bytes = std::fs::read(log).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes[bytes.len().saturating_sub(20_000)..]).into_owned();
    let text = loom_core::util::strip_ansi(&text);
    let line = |l: &str| l.trim_end().rsplit('\r').next().unwrap_or_default().trim_end().to_string();
    let lines: Vec<String> = text.lines().map(line).filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].to_vec()
}

/// What it is doing: the last "== ..." heading of setup.sh and install.sh.
pub fn step(log: &Path) -> Option<String> {
    let text = std::fs::read(log).map(|b| String::from_utf8_lossy(&b).into_owned()).ok()?;
    text.lines().rev().find_map(|l| l.strip_prefix("== ")).map(|l| l.trim().to_string())
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_log_is_shown_without_noise() {
        let p = std::env::temp_dir().join(format!("loom_task_{}.log", std::process::id()));
        std::fs::write(&p, "== One\n\x1b[32mok\x1b[0m\n\n10%\r20%\r30%\n\n== Two (a minute)\nlast\n").unwrap();
        assert_eq!(super::tail(&p, 4), ["ok", "30%", "== Two (a minute)", "last"]);
        assert_eq!(super::step(&p).as_deref(), Some("Two (a minute)"));
        std::fs::remove_file(&p).unwrap();
    }
}
