//! Everything that differs between Linux and Windows: processes and their children, memory,
//! folder links, where settings live, opening things with the desktop.
use std::path::{Path, PathBuf};
use std::process::{Child, Command};

/// Separator of PATH-like variables.
pub const PATH_SEP: char = if cfg!(windows) { ';' } else { ':' };

/// `loom-cli` -> `loom-cli.exe` on Windows.
pub fn exe(name: &str) -> String {
    format!("{name}{}", std::env::consts::EXE_SUFFIX)
}

/// The user's home folder.
pub fn home() -> PathBuf {
    let var = |k| std::env::var_os(k).filter(|v| !v.is_empty());
    let h = if cfg!(windows) { var("USERPROFILE").or_else(|| var("HOME")) } else { var("HOME") };
    PathBuf::from(h.unwrap_or_default())
}

/// Folder of per-user settings: `$XDG_CONFIG_HOME`, else `%APPDATA%` (Windows) or `~/.config`.
pub fn config_dir() -> PathBuf {
    let appdata = if cfg!(windows) { std::env::var_os("APPDATA") } else { None };
    std::env::var_os("XDG_CONFIG_HOME").or(appdata).map(PathBuf::from).unwrap_or_else(|| home().join(".config"))
}

/// The environment of this process. Windows ignores case in names (`Path`): there they come out in
/// capitals, with HOME set, so manifests can say `${PATH}` and `${HOME}` everywhere.
pub fn env() -> indexmap::IndexMap<String, String> {
    let vars = std::env::vars_os().map(|(k, v)| (k.to_string_lossy().into_owned(), v.to_string_lossy().into_owned()));
    if !cfg!(windows) {
        return vars.collect();
    }
    let mut e: indexmap::IndexMap<String, String> = vars.map(|(k, v)| (k.to_uppercase(), v)).collect();
    e.insert("HOME".into(), home().to_string_lossy().into_owned());
    e.entry("PYTHONUTF8".into()).or_insert("1".into());
    e
}

/// A hint that names setup.sh, as this system's setup script.
pub fn setup_hint(s: &str) -> String {
    if !cfg!(windows) {
        return s.to_string();
    }
    s.replace("./setup.sh --rig", "setup.ps1 -Rig").replace("./setup.sh --cpu", "setup.ps1 -Cpu").replace("./setup.sh", "setup.ps1")
}

/// A venv's Python as manifests write it (`<venv>/bin/python`) is `<venv>/Scripts/python.exe` on Windows,
/// and `python3` is `python`.
pub fn venv_python(p: &str) -> String {
    match p.strip_suffix("/bin/python") {
        Some(venv) if cfg!(windows) => format!("{venv}/Scripts/python.exe"),
        None if cfg!(windows) && p == "python3" => "python".into(),
        _ => p.to_string(),
    }
}

/// Paths from `canonicalize` on Windows start with `\\?\`, which many programs do not take.
pub fn plain(p: PathBuf) -> PathBuf {
    if cfg!(windows) {
        if let Some(rest) = p.to_string_lossy().strip_prefix(r"\\?\") {
            return match rest.strip_prefix(r"UNC\") {
                Some(unc) => PathBuf::from(format!(r"\\{unc}")),
                None => PathBuf::from(rest),
            };
        }
    }
    p
}

pub use imp::*;

/// A program that runs until it is done, without a console window popping up on Windows.
pub fn quiet(program: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut c = Command::new(program);
    hide_window(&mut c);
    c
}

#[cfg(unix)]
mod imp {
    use super::*;
    use std::os::unix::process::CommandExt;

    pub fn hide_window(_: &mut Command) {}

    pub fn hostname() -> String {
        let mut buf = [0u8; 256];
        // SAFETY: buf is valid for its length; gethostname NUL-terminates on success.
        let r = unsafe { libc::gethostname(buf.as_mut_ptr() as *mut libc::c_char, buf.len()) };
        if r != 0 {
            return String::new();
        }
        let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        String::from_utf8_lossy(&buf[..n]).into_owned()
    }

    /// Is `pid` a live process on this machine?
    pub fn pid_alive(pid: i64) -> bool {
        if pid <= 0 {
            return false;
        }
        // SAFETY: signal 0 only checks existence/permission.
        let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
        r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
    }

    /// A process with everything it starts.
    pub struct Group {
        pid: i32,
    }

    /// Start `cmd` in its own session, so stopping reaches every child (colmap, torch workers, ...).
    pub fn spawn_group(cmd: &mut Command) -> std::io::Result<(Child, Group)> {
        let c = spawn_detached(cmd)?;
        let pid = c.id() as i32;
        Ok((c, Group { pid }))
    }

    /// Start `cmd` so that it outlives this program and its terminal.
    pub fn spawn_detached(cmd: &mut Command) -> std::io::Result<Child> {
        // SAFETY: setsid is async-signal-safe and touches no parent state.
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        cmd.spawn()
    }

    impl Group {
        /// Ask it to stop (SIGTERM).
        pub fn terminate(&self) {
            // SAFETY: plain syscall on the group's own process group.
            unsafe { libc::killpg(self.pid, libc::SIGTERM) };
        }
        pub fn kill(&self) {
            // SAFETY: as above.
            unsafe { libc::killpg(self.pid, libc::SIGKILL) };
        }
        /// Memory (MiB, resident + swapped out; shared memory once) and pids.
        pub fn usage(&self) -> (u64, Vec<i32>) {
            let mut kib = 0;
            let mut pids = Vec::new();
            if let Ok(rd) = std::fs::read_dir("/proc") {
                for e in rd.flatten() {
                    let Ok(pid) = e.file_name().to_string_lossy().parse::<i32>() else { continue };
                    let Ok(stat) = std::fs::read_to_string(e.path().join("stat")) else { continue };
                    let Some(after) = stat.rfind(')').map(|i| &stat[i + 2..]) else { continue };
                    // after "pid (comm) ": state ppid pgrp ...
                    if after.split_whitespace().nth(2).and_then(|x| x.parse::<i32>().ok()) != Some(self.pid) {
                        continue;
                    }
                    pids.push(pid);
                    // its share of the memory it has in common with others (picture loaders), so that this counts once
                    let sum = |file: &str, keys: [&str; 2]| -> Option<u64> {
                        let s = std::fs::read_to_string(e.path().join(file)).ok()?;
                        let kib = |l: &str| l.split_whitespace().nth(1)?.parse::<u64>().ok();
                        Some(s.lines().filter(|l| keys.iter().any(|k| l.starts_with(k))).filter_map(kib).sum())
                    };
                    kib += sum("smaps_rollup", ["Pss:", "SwapPss:"]).or_else(|| sum("status", ["VmRSS:", "VmSwap:"])).unwrap_or(0);
                }
            }
            (kib / 1024, pids)
        }
    }

    /// Ask a runner started elsewhere to stop (SIGTERM; it then stops its step cleanly).
    pub fn stop_runner(pid: i64, _run_dir: &Path) {
        // SAFETY: plain syscall.
        unsafe { libc::kill(pid as libc::pid_t, libc::SIGTERM) };
    }

    /// Stop a step whose runner is gone.
    pub fn stop_group(pid: i64) {
        Group { pid: pid as i32 }.terminate();
    }

    /// Call `f` when the user or the system asks this program to stop (Ctrl+C, SIGTERM). `f` runs
    /// in a signal handler: only async-signal-safe work.
    pub fn on_stop(f: extern "C" fn(i32), _stop_file: Option<PathBuf>) {
        // SAFETY: `f` is a plain extern "C" handler.
        unsafe {
            libc::signal(libc::SIGINT, f as *const () as libc::sighandler_t);
            libc::signal(libc::SIGTERM, f as *const () as libc::sighandler_t);
        }
    }

    pub fn exit_now(code: i32) -> ! {
        // SAFETY: ends the process; safe in a signal handler.
        unsafe { libc::_exit(code) }
    }

    pub fn exit_code(s: &std::process::ExitStatus) -> i32 {
        s.code().unwrap_or_else(|| -std::os::unix::process::ExitStatusExt::signal(s).unwrap_or(0))
    }

    /// Running programs of this user: (program file, MiB of its own memory), one entry per process.
    pub fn programs() -> Vec<(String, u64)> {
        let one = |p: PathBuf| {
            let exe = std::fs::read_link(p.join("exe")).ok()?; // only this user's
            let s = std::fs::read_to_string(p.join("status")).ok()?;
            let kb: u64 = s.lines().find(|l| l.starts_with("RssAnon:"))?.split_whitespace().nth(1)?.parse().ok()?;
            Some((exe.to_string_lossy().trim_end_matches(" (deleted)").to_string(), kb / 1024))
        };
        std::fs::read_dir("/proc").into_iter().flatten().flatten().filter_map(|e| one(e.path())).collect()
    }

    /// (total, available) MiB of RAM, and swap total.
    pub fn meminfo() -> (u64, u64, u64) {
        let s = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
        let get =
            |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0) / 1024;
        (get("MemTotal:"), get("MemAvailable:"), get("SwapTotal:"))
    }

    pub fn is_executable(p: &Path) -> bool {
        use std::os::unix::fs::PermissionsExt;
        p.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }

    /// Make `at` a link to the folder `to` (relative to `at`'s folder, or absolute).
    pub fn link_dir(to: &Path, at: &Path) -> std::io::Result<()> {
        std::os::unix::fs::symlink(to, at)
    }

    /// Remove a link made by `link_dir`, not what it points to.
    pub fn unlink_dir(at: &Path) -> std::io::Result<()> {
        std::fs::remove_file(at)
    }

    /// Open a file, folder or web page with the desktop's program for it.
    pub fn open(what: impl AsRef<std::ffi::OsStr>) -> std::io::Result<()> {
        Command::new("xdg-open").arg(what).spawn().map(|_| ())
    }

    /// Random bytes from the system.
    pub fn random(buf: &mut [u8]) -> std::io::Result<()> {
        std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, buf)
    }
}

#[cfg(windows)]
mod imp {
    use super::*;
    use std::os::windows::io::AsRawHandle;
    use std::os::windows::process::CommandExt;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, STILL_ACTIVE};
    use windows_sys::Win32::Security::Cryptography::{BCryptGenRandom, BCRYPT_USE_SYSTEM_PREFERRED_RNG};
    use windows_sys::Win32::System::Console::SetConsoleCtrlHandler;
    use windows_sys::Win32::System::JobObjects::*;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::*;

    pub fn hide_window(c: &mut Command) {
        c.creation_flags(CREATE_NO_WINDOW);
    }

    pub fn hostname() -> String {
        std::env::var("COMPUTERNAME").unwrap_or_default()
    }

    /// Is `pid` a live process on this machine?
    pub fn pid_alive(pid: i64) -> bool {
        if pid <= 0 {
            return false;
        }
        // SAFETY: the handle is checked and closed; `code` outlives the call.
        unsafe {
            let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid as u32);
            if h.is_null() {
                return false;
            }
            let mut code = 0u32;
            let ok = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE as u32;
            CloseHandle(h);
            ok
        }
    }

    /// A process with everything it starts: a job object. Closing it (also when the runner dies)
    /// ends them all.
    pub struct Group {
        job: HANDLE,
    }

    impl Drop for Group {
        fn drop(&mut self) {
            // SAFETY: a job handle this struct owns.
            unsafe { CloseHandle(self.job) };
        }
    }

    pub fn spawn_group(cmd: &mut Command) -> std::io::Result<(Child, Group)> {
        // SAFETY: standard job object setup; `info` outlives the call and its size is passed.
        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                return Err(std::io::Error::last_os_error());
            }
            let group = Group { job };
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            let size = std::mem::size_of_val(&info) as u32;
            if SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info as *const _ as *const _, size) == 0 {
                return Err(std::io::Error::last_os_error());
            }
            let mut child = cmd.creation_flags(CREATE_NO_WINDOW).spawn()?;
            if AssignProcessToJobObject(job, child.as_raw_handle() as HANDLE) == 0 {
                let e = std::io::Error::last_os_error();
                // a program that has already ended cannot be assigned, and needs no group
                if child.try_wait()?.is_none() {
                    let _ = child.kill();
                    return Err(e);
                }
            }
            Ok((child, group))
        }
    }

    pub fn spawn_detached(cmd: &mut Command) -> std::io::Result<Child> {
        cmd.creation_flags(CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP).spawn()
    }

    impl Group {
        /// Windows has no polite stop for programs without a window: same as `kill`.
        pub fn terminate(&self) {
            self.kill();
        }
        pub fn kill(&self) {
            // SAFETY: a valid job handle.
            unsafe { TerminateJobObject(self.job, 143) };
        }
        /// Memory (MiB, in RAM) and pids.
        pub fn usage(&self) -> (u64, Vec<i32>) {
            #[repr(C)]
            struct List {
                head: JOBOBJECT_BASIC_PROCESS_ID_LIST,
                more: [usize; 1023],
            }
            // SAFETY: `list` is large enough for the size passed; handles are checked and closed.
            unsafe {
                let mut list: List = std::mem::zeroed();
                let size = std::mem::size_of::<List>() as u32;
                if QueryInformationJobObject(self.job, JobObjectBasicProcessIdList, &mut list as *mut _ as *mut _, size, std::ptr::null_mut()) == 0 {
                    return (0, vec![]);
                }
                let n = (list.head.NumberOfProcessIdsInList as usize).min(1024);
                let first = std::ptr::addr_of!(list.head.ProcessIdList) as *const usize;
                let pids: Vec<i32> = (0..n).map(|i| first.add(i).read() as i32).collect();
                let mut bytes = 0u64;
                for p in &pids {
                    let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, *p as u32);
                    if h.is_null() {
                        continue;
                    }
                    let mut m: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
                    m.cb = std::mem::size_of_val(&m) as u32;
                    if K32GetProcessMemoryInfo(h, &mut m, m.cb) != 0 {
                        bytes += m.WorkingSetSize as u64;
                    }
                    CloseHandle(h);
                }
                (bytes / (1024 * 1024), pids)
            }
        }
    }

    /// File in a run's folder that asks its runner to stop.
    const STOP: &str = "stop";

    pub fn stop_runner(_pid: i64, run_dir: &Path) {
        let _ = std::fs::write(run_dir.join(STOP), "");
    }

    /// A step never outlives its runner here (job object).
    pub fn stop_group(_pid: i64) {}

    static HANDLER: OnceLock<extern "C" fn(i32)> = OnceLock::new();

    unsafe extern "system" fn console(_: u32) -> i32 {
        if let Some(f) = HANDLER.get() {
            f(0);
        }
        1
    }

    /// Call `f` on Ctrl+C, and when the file `stop` appears in the run folder (`stop_runner`).
    pub fn on_stop(f: extern "C" fn(i32), run_dir: Option<PathBuf>) {
        let _ = HANDLER.set(f);
        // SAFETY: `console` lives as long as the program.
        unsafe { SetConsoleCtrlHandler(Some(console), 1) };
        if let Some(p) = run_dir.map(|d| d.join(STOP)) {
            let _ = std::fs::remove_file(&p);
            std::thread::spawn(move || loop {
                if p.exists() {
                    let _ = std::fs::remove_file(&p);
                    f(0);
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(300));
            });
        }
    }

    pub fn exit_now(code: i32) -> ! {
        std::process::exit(code)
    }

    pub fn exit_code(s: &std::process::ExitStatus) -> i32 {
        s.code().unwrap_or(-1)
    }

    /// Running programs: (name, MiB), one entry per process.
    pub fn programs() -> Vec<(String, u64)> {
        let Ok(o) = quiet("tasklist").args(["/fo", "csv", "/nh"]).output() else { return vec![] };
        // "chrome.exe","1234","Console","1","123,456 K": the thousands separator depends on the language
        let one = |l: &str| {
            let f: Vec<&str> = l.trim().trim_matches('"').split("\",\"").collect();
            let kb: u64 = f.get(4)?.chars().filter(char::is_ascii_digit).collect::<String>().parse().ok()?;
            Some((f[0].trim_end_matches(".exe").to_string(), kb / 1024))
        };
        String::from_utf8_lossy(&o.stdout).lines().filter_map(one).collect()
    }

    pub fn meminfo() -> (u64, u64, u64) {
        // SAFETY: the struct is zeroed and its size set, as the call asks.
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = std::mem::size_of_val(&m) as u32;
            if GlobalMemoryStatusEx(&mut m) == 0 {
                return (0, 0, 0);
            }
            let mib = |b: u64| b / (1024 * 1024);
            (mib(m.ullTotalPhys), mib(m.ullAvailPhys), mib(m.ullTotalPageFile.saturating_sub(m.ullTotalPhys)))
        }
    }

    /// A program file: as named, or with one of the endings Windows runs (.exe, .bat, ...).
    pub fn is_executable(p: &Path) -> bool {
        let ends = std::env::var("PATHEXT").unwrap_or(".COM;.EXE;.BAT;.CMD".into());
        let known = |e: &str| ends.split(';').any(|x| x.trim_start_matches('.').eq_ignore_ascii_case(e));
        if p.is_file() && p.extension().is_some_and(|e| known(&e.to_string_lossy())) {
            return true;
        }
        ends.split(';').filter(|e| !e.is_empty()).any(|e| PathBuf::from(format!("{}{e}", p.display())).is_file())
    }

    /// A junction: a folder link that needs no special rights (symbolic links do).
    pub fn link_dir(to: &Path, at: &Path) -> std::io::Result<()> {
        let to = if to.is_absolute() { to.to_path_buf() } else { at.parent().unwrap_or(Path::new(".")).join(to) };
        let to = crate::util::resolve(to);
        let mut c = quiet("cmd");
        // cmd has its own quoting: paths go in as they are, inside quotes
        c.raw_arg(format!("/d /c mklink /J \"{}\" \"{}\"", crate::util::resolve(at).display(), to.display()));
        let o = c.output()?;
        if o.status.success() {
            Ok(())
        } else {
            Err(std::io::Error::other(format!("cannot link {}: {}", at.display(), String::from_utf8_lossy(&o.stderr).trim())))
        }
    }

    pub fn unlink_dir(at: &Path) -> std::io::Result<()> {
        std::fs::remove_dir(at)
    }

    pub fn open(what: impl AsRef<std::ffi::OsStr>) -> std::io::Result<()> {
        let what = what.as_ref();
        if what.to_string_lossy().starts_with("http") {
            return Command::new("rundll32").arg("url.dll,FileProtocolHandler").arg(what).spawn().map(|_| ());
        }
        Command::new("explorer").arg(what).spawn().map(|_| ())
    }

    pub fn random(buf: &mut [u8]) -> std::io::Result<()> {
        // SAFETY: buf is valid for its length.
        let r = unsafe { BCryptGenRandom(std::ptr::null_mut(), buf.as_mut_ptr(), buf.len() as u32, BCRYPT_USE_SYSTEM_PREFERRED_RNG) };
        if r == 0 {
            Ok(())
        } else {
            Err(std::io::Error::other(format!("BCryptGenRandom failed ({r:#x})")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folder_link() {
        let d = std::env::temp_dir().join(format!("loom_core_test_link_{}", std::process::id()));
        std::fs::create_dir_all(d.join("a/step")).unwrap();
        std::fs::create_dir_all(d.join("b")).unwrap();
        std::fs::write(d.join("a/step/f.txt"), "x").unwrap();
        let at = d.join("b/step");
        link_dir(Path::new("../a/step"), &at).unwrap();
        assert!(at.is_symlink() && at.join("f.txt").is_file());
        assert_eq!(crate::util::resolve(&at), crate::util::resolve(d.join("a/step")));
        unlink_dir(&at).unwrap();
        assert!(!at.exists() && d.join("a/step/f.txt").is_file());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn group_reports_and_stops() {
        let mut c = if cfg!(windows) { Command::new("ping") } else { Command::new("sleep") };
        c.args(if cfg!(windows) { ["-n", "60", "127.0.0.1"].as_slice() } else { ["60"].as_slice() }).stdout(std::process::Stdio::null());
        let (mut child, g) = spawn_group(&mut c).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(pid_alive(child.id() as i64));
        assert!(g.usage().1.contains(&(child.id() as i32)));
        g.terminate();
        assert_ne!(exit_code(&child.wait().unwrap()), 0);
        assert!(meminfo().0 > 100 && meminfo().1 > 0);
    }

    #[test]
    #[cfg(target_os = "linux")]
    fn shared_memory_counts_once() {
        let py = "import mmap, os, time\nm = mmap.mmap(-1, 200 << 20)\nm.write(b'x' * (200 << 20))\n\
                  for _ in range(3):\n    if os.fork() == 0: break\nm.seek(0); m.read(200 << 20)\nprint('ready', flush=True); time.sleep(60)";
        let mut c = Command::new("python3");
        c.args(["-c", py]).stdout(std::process::Stdio::piped());
        let (mut child, g) = spawn_group(&mut c).unwrap();
        let mut lines = std::io::BufRead::lines(std::io::BufReader::new(child.stdout.take().unwrap()));
        for _ in 0..4 {
            lines.next().unwrap().unwrap();
        }
        let (mib, pids) = g.usage();
        g.kill();
        child.wait().unwrap();
        assert_eq!(pids.len(), 4);
        assert!((200..400).contains(&mib), "{mib} MiB");
    }
}
