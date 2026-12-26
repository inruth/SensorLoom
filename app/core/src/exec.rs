//! Running one entry: environment, process group, output parsing, `<entry>.status.json`.
use crate::context::{Context, Runtime};
use crate::manifest::{Entry, Module};
use crate::params::PVal;
use crate::sys;
use crate::util::{hostname, now_iso, resolve, strip_ansi, write_json};
use crate::{bail_cfg, Result};
use indexmap::IndexMap;
use serde_json::{json, Map, Value as J};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

/// A program with its arguments, in the runtime it runs in.
#[derive(Debug, Clone)]
pub struct Launch {
    pub runtime: Runtime,
    pub program: String,
    pub args: Vec<String>,
}

impl Launch {
    pub fn command(&self) -> std::process::Command {
        self.runtime.command(&self.program, &self.args)
    }
}

/// Everything needed to run one entry, validated, with no side effects yet.
#[derive(Debug, Clone)]
pub struct Job {
    pub mid: String,
    pub name: String,
    pub entry: Entry,
    pub env: IndexMap<String, String>,
    pub out: PathBuf,
    pub node: Option<String>,
    /// input name -> absolute path
    pub inputs: IndexMap<String, String>,
    pub params: IndexMap<String, PVal>,
    pub patterns: Vec<(regex::Regex, Option<String>)>,
    /// `launch` as a shell command line, for display
    pub cmd: String,
    pub launch: Launch,
    /// the entry's `fit` script, run before each attempt
    pub fit: Option<Launch>,
}

pub fn prepare_entry(
    ctx: &Context,
    root: &Path,
    module: &Module,
    entry_name: &str,
    inputs: &IndexMap<String, String>,
    out_dir: &Path,
    params: IndexMap<String, PVal>,
    node: Option<&str>,
) -> Result<Job> {
    let mid = &module.id;
    let Some(entry) = module.entries.get(entry_name) else { bail_cfg!("{mid} has no entry '{entry_name}'") };
    for req in &module.requires {
        if req != "platform" && req != "profiles" {
            bail_cfg!("{mid}: unsupported requirement '{req}'");
        }
    }
    for (name, typ) in &entry.inputs {
        if !typ.ends_with('?') && !inputs.contains_key(name) {
            bail_cfg!("{mid}:{entry_name} needs input '{name}' ({typ})");
        }
    }
    for name in inputs.keys() {
        if !entry.inputs.contains_key(name) {
            bail_cfg!("{mid}:{entry_name} has no input '{name}'");
        }
    }
    let mut env = ctx.env.clone();
    let s = |p: &Path| p.to_string_lossy().into_owned();
    for (k, v) in [
        ("LOOM_ROOT", s(root)),
        ("LOOM_MODULE_DIR", s(&module.dir)),
        ("LOOM_OUT", s(out_dir)),
        ("LOOM_VENDOR", s(&root.join("vendor"))),
        ("LOOM_PLATFORM", ctx.platform.id.clone()),
        ("LOOM_PROFILE", ctx.profile.id.clone()),
        ("LOOM_NODE", node.unwrap_or("").to_string()),
        ("PYTHONUNBUFFERED", "1".to_string()),
    ] {
        env.insert(k.into(), v);
    }
    let pp: Vec<String> = [Some(s(&root.join("lib"))), env.get("PYTHONPATH").cloned()].into_iter().flatten().filter(|x| !x.is_empty()).collect();
    env.insert("PYTHONPATH".into(), pp.join(&sys::PATH_SEP.to_string()));
    for (k, rt) in &ctx.runtimes {
        env.insert(format!("LOOM_PY_{}", k.to_uppercase()), rt.python.clone());
    }
    // Files of this run keep their path inside the run folder: a step may be a link to an earlier
    // run's (share.rs) that is replaced before it runs again.
    let run_dir = node.and_then(|_| out_dir.parent());
    let at = |v: &str| match run_dir.and_then(|r| Some((r, Path::new(v).strip_prefix(r).ok()?))) {
        Some((r, inside)) => resolve(r).join(inside),
        None => resolve(v),
    };
    let inputs: IndexMap<String, String> = inputs.iter().map(|(k, v)| (k.clone(), s(&at(v)))).collect();
    for (k, v) in &inputs {
        env.insert(format!("LOOM_IN_{}", k.to_uppercase()), v.clone());
    }
    for (k, v) in &params {
        env.insert(format!("LOOM_P_{}", k.to_uppercase()), v.env_str());
    }
    let script = module.dir.join(&entry.run);
    if !script.exists() {
        bail_cfg!("{mid}:{entry_name}: {} not found", script.display());
    }
    let Some(rt) = ctx.runtimes.get(&entry.runtime) else { bail_cfg!("{mid}: unknown runtime '{}'", entry.runtime) };
    rt.add_tools(&mut env);
    let launch = |p: &Path| -> Result<Launch> {
        let (program, args) = if p.extension().is_some_and(|e| e == "py") {
            (rt.python.clone(), vec!["-u".to_string(), s(p)])
        } else if cfg!(windows) {
            bail_cfg!("{mid}:{entry_name}: {} is a shell script, which only runs on Linux", p.display())
        } else {
            ("bash".to_string(), vec![s(p)])
        };
        Ok(Launch { runtime: rt.clone(), program, args })
    };
    let main = launch(&script)?;
    let fit = match &entry.fit {
        Some(f) => {
            let fp = module.dir.join(f);
            if !fp.exists() {
                bail_cfg!("{mid}:{entry_name}: fit script {} not found", fp.display());
            }
            Some(launch(&fp)?)
        }
        None => None,
    };
    let mut patterns = Vec::new();
    for p in &entry.progress {
        let rx = regex::Regex::new(&p.regex).map_err(|e| crate::ConfigError(format!("{mid}:{entry_name}: bad progress regex {:?}: {e}", p.regex)))?;
        let names: Vec<&str> = rx.capture_names().flatten().collect();
        if !(names.contains(&"done") && names.contains(&"total")) {
            bail_cfg!("{mid}:{entry_name}: progress regex needs (?P<done>..) and (?P<total>..) groups");
        }
        patterns.push((rx, p.stage.clone()));
    }
    Ok(Job {
        mid: mid.clone(),
        name: entry_name.to_string(),
        entry: entry.clone(),
        env,
        out: out_dir.to_path_buf(),
        node: node.map(str::to_string),
        inputs,
        params,
        patterns,
        cmd: rt.shell_line(&main.program, &main.args),
        launch: main,
        fit,
    })
}

/// `<entry>.status.json`, rewritten on every change (progress at most every 0.5 s).
pub struct Status {
    path: PathBuf,
    last: Instant,
    pub d: Map<String, J>,
}

impl Status {
    pub fn new(path: PathBuf, fields: Map<String, J>) -> Status {
        let mut d = Map::new();
        d.insert("schema".into(), json!(1));
        d.insert("state".into(), json!("running"));
        d.insert("stage".into(), J::Null);
        d.insert("progress".into(), J::Null);
        d.insert("metrics".into(), json!({}));
        d.extend(fields);
        let mut s = Status { path, last: Instant::now(), d };
        s.write();
        s
    }

    pub fn write(&mut self) {
        let _ = write_json(&self.path, &J::Object(self.d.clone()));
        self.last = Instant::now();
    }

    pub fn update(&mut self, throttle: bool, kv: &[(&str, J)]) {
        for (k, v) in kv {
            self.d.insert((*k).into(), v.clone());
        }
        if !throttle || self.last.elapsed() > Duration::from_millis(500) {
            self.write();
        }
    }

    /// One output line: `@loom ...` protocol lines, then the entry's progress regexes.
    pub fn feed(&mut self, line: &str, patterns: &[(regex::Regex, Option<String>)]) {
        let s = strip_ansi(line);
        let s = s.trim();
        if let Some(rest) = s.strip_prefix("@loom ") {
            let (kind, rest) = rest.split_once(' ').unwrap_or((rest, ""));
            match kind {
                "stage" => {
                    let st = if rest.is_empty() { J::Null } else { json!(rest) };
                    self.update(false, &[("stage", st), ("progress", J::Null)]);
                }
                "progress" => {
                    let f: Vec<&str> = rest.splitn(3, char::is_whitespace).filter(|x| !x.is_empty()).collect();
                    let (Some(d), Some(t)) = (f.first().and_then(|x| x.parse::<f64>().ok()), f.get(1).and_then(|x| x.parse::<f64>().ok())) else {
                        return;
                    };
                    self.set_progress(d, t, f.get(2).map(|x| x.trim().to_string()));
                }
                "metric" => {
                    let (k, v) = rest.split_once(' ').unwrap_or((rest, ""));
                    let val = if v.contains('.') || v.to_lowercase().contains('e') {
                        v.parse::<f64>().ok().map(|x| json!(x))
                    } else {
                        v.parse::<i64>().ok().map(|x| json!(x))
                    };
                    if let Some(J::Object(m)) = self.d.get_mut("metrics") {
                        m.insert(k.into(), val.unwrap_or_else(|| json!(v)));
                    }
                    self.write();
                }
                "warn" if !rest.is_empty() => {
                    // the step goes on, but its result may not be what was wanted
                    if let J::Array(w) = self.d.entry("warnings").or_insert_with(|| json!([])) {
                        w.push(json!(rest));
                    }
                    self.write();
                }
                _ => {}
            }
            return;
        }
        for (rx, stage) in patterns {
            if let Some(c) = rx.captures(s) {
                if let Some(st) = stage {
                    if self.d.get("stage").and_then(J::as_str) != Some(st.as_str()) {
                        self.update(false, &[("stage", json!(st))]);
                    }
                }
                let num = |n: &str| c.name(n).and_then(|m| m.as_str().parse::<f64>().ok());
                if let (Some(d), Some(t)) = (num("done"), num("total")) {
                    self.set_progress(d, t, None);
                }
                return;
            }
        }
    }

    fn set_progress(&mut self, done: f64, total: f64, label: Option<String>) {
        let frac = if total > 0.0 { json!(((done / total).clamp(0.0, 1.0) * 10000.0).round() / 10000.0) } else { J::Null };
        let p = json!({"done": num(done), "total": num(total), "fraction": frac, "label": label});
        self.update(done < total, &[("progress", p)]);
    }
}

fn num(x: f64) -> J {
    if x.fract() == 0.0 && x.abs() < 9e15 {
        json!(x as i64)
    } else {
        json!(x)
    }
}

/// How an entry ended without success.
#[derive(Debug, Clone)]
pub struct Stopped {
    pub state: &'static str, // "failed" | "cancelled"
    pub msg: String,
}

/// Result of one run of the entry's process.
struct Attempt {
    rc: i32,
    cancelled: bool,
    peak_ram: u64,
    peak_vram: u64,
}

/// Run `job` in its own session/process group. `cancel` is polled: once set, the group gets
/// SIGTERM, then SIGKILL after the entry's `stop_grace`. `echo` copies output to stdout.
/// Entries with `fit` get a memory budget, and are retried after an out-of-memory failure
/// (docs/MODULES.md, "Memory: fit, budgets, retry"). Peak RAM / VRAM of every entry is recorded.
pub fn execute(job: &Job, cancel: &AtomicBool, echo: bool) -> std::result::Result<(), Stopped> {
    let (mid, name, out) = (&job.mid, &job.name, &job.out);
    if cancel.load(Ordering::SeqCst) {
        return Err(Stopped { state: "cancelled", msg: format!("{mid}:{name} not started (cancelled)") });
    }
    let fail = |msg: String| Stopped { state: "failed", msg };
    std::fs::create_dir_all(out).map_err(|e| fail(format!("{}: {e}", out.display())))?;
    let log_path = out.join(format!("{name}.log"));
    let mut fields = Map::new();
    for (k, v) in [
        ("module", json!(mid)),
        ("entry", json!(name)),
        ("node", json!(job.node)),
        ("pid", J::Null),
        ("host", json!(hostname())),
        ("started", json!(now_iso())),
        ("finished", J::Null),
        ("seconds", J::Null),
        ("exit_code", J::Null),
        ("error", J::Null),
        ("log", json!(format!("{name}.log"))),
        ("outputs", J::Object(job.entry.outputs.iter().map(|(k, o)| (k.clone(), json!(o.path))).collect())),
    ] {
        fields.insert(k.into(), v);
    }
    let mut st = Status::new(out.join(format!("{name}.status.json")), fields);
    let t0 = Instant::now();
    let mut log = std::fs::File::create(&log_path).map_err(|e| fail(format!("{}: {e}", log_path.display())))?;
    let log_s = log_path.display().to_string();

    let fitted = job.fit.is_some();
    let mut machine = fitted.then(crate::machine::Machine::load);
    let mut env = job.env.clone();
    let mut attempts: Vec<J> = Vec::new();
    let mut reason = String::new();
    let max_attempts = 1 + if fitted { job.entry.retries } else { 0 };
    let mut attempt_no = 0;
    let (mut peak_ram, mut peak_vram) = (0u64, 0u64);
    let mut last_log = String::new();
    let result = loop {
        attempt_no += 1;
        st.d.remove("warnings"); // they were about the attempt before
        let mut changes = IndexMap::<String, String>::new();
        let mut mem = Map::new();
        if let (Some(fc), Some(m)) = (&job.fit, &machine) {
            let (bram, bvram) = m.budget();
            for (k, v) in [
                ("LOOM_MEM_RAM_MB", bram.to_string()),
                ("LOOM_MEM_VRAM_MB", bvram.to_string()),
                ("LOOM_MEM_HEADROOM_RAM", format!("{:.0}", m.headroom_ram)),
                ("LOOM_MEM_HEADROOM_VRAM", format!("{:.0}", m.headroom_vram)),
                ("LOOM_ATTEMPT", attempt_no.to_string()),
                ("LOOM_RETRY_REASON", reason.clone()),
            ] {
                env.insert(k.into(), v);
            }
            mem.insert("budget_ram_mb".into(), json!(bram));
            mem.insert("budget_vram_mb".into(), json!(bvram));
            st.update(false, &[("stage", json!("fit"))]);
            let fit_out = fc.command().env_clear().envs(&env).current_dir(out).stdin(Stdio::null()).output();
            let fit_out = match fit_out {
                Ok(o) => o,
                Err(e) => break Err(fail(format!("{mid}:{name}: fit did not start: {e}"))),
            };
            let text = format!("{}{}", String::from_utf8_lossy(&fit_out.stdout), String::from_utf8_lossy(&fit_out.stderr));
            let _ = writeln!(
                log,
                "--- loom fit (attempt {attempt_no}{}): budget RAM {bram} MiB, VRAM {bvram} MiB",
                if reason.is_empty() { String::new() } else { format!(", after {reason} ran out") }
            );
            for line in text.lines() {
                let _ = writeln!(log, "{line}");
                if echo {
                    println!("{line}");
                }
                let l = strip_ansi(line);
                let l = l.trim();
                if let Some(r) = l.strip_prefix("@loom set ") {
                    if let Some((k, v)) = r.trim().split_once(' ') {
                        let key = format!("LOOM_P_{}", k.to_uppercase());
                        let before = env.get(&key).cloned().unwrap_or_default();
                        if before != v.trim() {
                            changes.insert(k.to_string(), format!("{before}→{}", v.trim()));
                            env.insert(key, v.trim().to_string());
                        }
                    }
                } else if let Some(r) = l.strip_prefix("@loom need ") {
                    if let Some((res, mb)) = r.trim().split_once(' ') {
                        if let Ok(x) = mb.trim().parse::<i64>() {
                            mem.insert(format!("need_{res}_mb"), json!(x));
                        }
                    }
                }
            }
            if !fit_out.status.success() {
                let last = text.lines().last().unwrap_or("").to_string();
                st.update(false, &[("state", json!("failed")), ("error", json!(format!("fit: {last}")))]);
                break Err(fail(format!("{mid}:{name}: fit failed: {last}")));
            }
            if !changes.is_empty() {
                let summary: Vec<String> = changes.iter().map(|(k, v)| format!("{k} {v}")).collect();
                let _ = writeln!(log, "loom: fit set {}", summary.join(", "));
                if echo {
                    println!("loom: fit set {}", summary.join(", "));
                }
            }
        }
        st.update(false, &[("stage", J::Null), ("progress", J::Null), ("memory", J::Object(mem.clone()))]);
        let since = chrono::Local::now().timestamp() - 1;
        let before = std::fs::metadata(&log_path).map_or(0, |m| m.len() as usize);
        let a = match run_process(job, &env, out, &mut log, &mut st, cancel, echo) {
            Ok(a) => a,
            Err(e) => break Err(e),
        };
        peak_ram = peak_ram.max(a.peak_ram);
        peak_vram = peak_vram.max(a.peak_vram);
        mem.insert("peak_ram_mb".into(), json!(a.peak_ram));
        mem.insert("peak_vram_mb".into(), json!(a.peak_vram));
        let mut rec = Map::new();
        rec.insert("attempt".into(), json!(attempt_no));
        rec.insert("exit_code".into(), json!(a.rc));
        rec.insert("set".into(), json!(changes));
        rec.insert("memory".into(), J::Object(mem.clone()));
        if a.cancelled || a.rc == 0 {
            attempts.push(J::Object(rec));
            break Ok(a);
        }
        last_log = std::fs::read(&log_path).map(|t| attempt_tail(&t, before)).unwrap_or_default();
        let oom = if fitted { crate::machine::classify_failure(&last_log, a.rc, since) } else { None };
        rec.insert("out_of".into(), json!(oom));
        attempts.push(J::Object(rec));
        st.update(false, &[("attempts", J::Array(attempts.clone()))]);
        match oom {
            Some(res) if attempt_no < max_attempts => {
                if let Some(m) = machine.as_mut() {
                    m.learn_fail(res);
                }
                let msg = format!(
                    "loom: {mid}:{name} ran out of {} (exit {}); headroom now RAM {:.0}% / VRAM {:.0}%, retrying (attempt {}/{max_attempts})",
                    res.to_uppercase(),
                    a.rc,
                    machine.as_ref().map(|m| m.headroom_ram).unwrap_or(0.0),
                    machine.as_ref().map(|m| m.headroom_vram).unwrap_or(0.0),
                    attempt_no + 1
                );
                let _ = writeln!(log, "\n{msg}\n");
                eprintln!("\n{msg}");
                reason = res.to_string();
                continue;
            }
            Some(res) => {
                if let Some(m) = machine.as_mut() {
                    m.learn_fail(res);
                }
                break Ok(Attempt { rc: a.rc, cancelled: false, peak_ram: a.peak_ram, peak_vram: a.peak_vram });
            }
            None => break Ok(a),
        }
    };
    let a = result?;
    let mut done = vec![
        ("finished", json!(now_iso())),
        ("seconds", json!((t0.elapsed().as_secs_f64() * 10.0).round() / 10.0)),
        ("exit_code", json!(a.rc)),
        ("attempts", J::Array(attempts.clone())),
    ];
    if let Some(J::Object(m)) = st.d.get_mut("metrics") {
        if peak_ram > 0 {
            m.insert("peak_ram_mb".into(), json!(peak_ram));
        }
        if peak_vram > 0 {
            m.insert("peak_vram_mb".into(), json!(peak_vram));
        }
        if attempts.len() > 1 {
            m.insert("attempts".into(), json!(attempts.len()));
        }
        let sets: Vec<String> = attempts
            .iter()
            .filter_map(|x| x.get("set").and_then(J::as_object))
            .flat_map(|o| o.iter().map(|(k, v)| format!("{k} {}", v.as_str().unwrap_or(""))))
            .collect();
        if !sets.is_empty() {
            m.insert("fit".into(), json!(sets.join(", ")));
        }
    }
    if a.cancelled {
        done.extend([("state", json!("cancelled")), ("error", json!("stopped by user"))]);
        st.update(false, &done);
        return Err(Stopped { state: "cancelled", msg: format!("{mid}:{name} cancelled, log: {log_s}") });
    }
    if a.rc != 0 {
        let last_oom = attempts.last().and_then(|x| x.get("out_of")).and_then(J::as_str).map(str::to_string);
        let err = match &last_oom {
            Some(r) => format!("exit {} (out of {}, after {} attempt(s))", a.rc, r.to_uppercase(), attempts.len()),
            None => match crate::machine::advice(&last_log) {
                Some(why) => format!("exit {}: {why}", a.rc),
                None => format!("exit {}", a.rc),
            },
        };
        done.extend([("state", json!("failed")), ("error", json!(err.clone()))]);
        st.update(false, &done);
        return Err(fail(format!("{mid}:{name} failed: {err}, log: {log_s}")));
    }
    for (oname, o) in &job.entry.outputs {
        if !o.optional && !out.join(&o.path).exists() {
            let err = format!("missing output '{oname}' ({})", o.path);
            done.extend([("state", json!("failed")), ("error", json!(err))]);
            st.update(false, &done);
            return Err(fail(format!("{mid}:{name} did not write output '{oname}' ({})", o.path)));
        }
    }
    if let Some(J::Object(p)) = st.d.get_mut("progress") {
        if p.get("total").and_then(J::as_f64).unwrap_or(0.0) != 0.0 {
            let t = p["total"].clone();
            p.insert("done".into(), t);
            p.insert("fraction".into(), json!(1.0));
        }
    }
    if let Some(m) = machine.as_mut() {
        m.learn_ok();
    }
    done.push(("state", json!("ok")));
    st.update(false, &done);
    Ok(())
}

/// The end of what one attempt wrote to the log: an earlier attempt's error is not this one's.
fn attempt_tail(log: &[u8], start: usize) -> String {
    let own = &log[start.min(log.len())..];
    String::from_utf8_lossy(&own[own.len().saturating_sub(20000)..]).into_owned()
}

/// One run of the entry process; samples the process group's RAM / VRAM every 2 s.
fn run_process(
    job: &Job,
    env: &IndexMap<String, String>,
    out: &Path,
    log: &mut std::fs::File,
    st: &mut Status,
    cancel: &AtomicBool,
    echo: bool,
) -> std::result::Result<Attempt, Stopped> {
    let (mid, name) = (&job.mid, &job.name);
    let fail = |msg: String| Stopped { state: "failed", msg };
    let (reader, writer) = std::io::pipe().map_err(|e| fail(format!("pipe: {e}")))?;
    let mut cmd = job.launch.command();
    cmd.env_clear().envs(env).current_dir(out).stdin(Stdio::null()).stdout(writer.try_clone().map_err(|e| fail(format!("pipe: {e}")))?).stderr(writer);
    let (mut child, group) = match sys::spawn_group(&mut cmd) {
        Ok(c) => c,
        Err(e) => {
            st.update(false, &[("state", json!("failed")), ("error", json!(format!("spawn: {e}")))]);
            return Err(fail(format!("{mid}:{name}: spawn failed: {e}")));
        }
    };
    drop(cmd); // closes our copies of the pipe's write end, so EOF arrives when the entry exits
    let pid = child.id() as i32;
    st.update(false, &[("pid", json!(pid))]);

    let (tx, rx) = mpsc::channel::<String>();
    let rd = std::thread::spawn(move || read_lines(reader, tx));
    let mut term_at: Option<Instant> = None;
    let mut killed = false;
    let grace = Duration::from_secs_f64(job.entry.stop_grace.max(0.0));
    let mut stdout = std::io::stdout();
    let has_gpu = !crate::util::gpu_query().is_empty();
    // nvidia-smi cannot say what each program uses on Windows and in a container: then what the card uses more than before
    let on_gpu = has_gpu && env.get("LOOM_DEVICE").is_some_and(|d| d == "cuda");
    let (used_before, mut grown) = (on_gpu.then(crate::machine::gpu).flatten().map(|g| g.2), 0u64);
    let (mut peak_ram, mut peak_vram) = (0u64, 0u64);
    let mut last_sample = Instant::now() - Duration::from_secs(10);
    loop {
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(line) => {
                let _ = writeln!(log, "{line}");
                if echo {
                    let _ = writeln!(stdout, "{line}");
                }
                st.feed(&line, &job.patterns);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
        if last_sample.elapsed() >= Duration::from_secs(2) {
            last_sample = Instant::now();
            let (rss, pids) = group.usage();
            peak_ram = peak_ram.max(rss);
            if has_gpu && !pids.is_empty() {
                peak_vram = peak_vram.max(crate::machine::pids_vram(&pids));
                if let (0, Some(before), Some(now)) = (peak_vram, used_before, on_gpu.then(crate::machine::gpu).flatten()) {
                    grown = grown.max(now.2.saturating_sub(before));
                }
            }
        }
        if cancel.load(Ordering::SeqCst) {
            match term_at {
                None => {
                    eprintln!("\nloom: stopping {mid}:{name} (killed in {} s if it does not)", grace.as_secs_f64());
                    group.terminate();
                    term_at = Some(Instant::now());
                }
                Some(t) if !killed && t.elapsed() >= grace => {
                    group.kill();
                    killed = true;
                }
                _ => {}
            }
        }
    }
    let _ = rd.join();
    let rc = match child.wait() {
        Ok(s) => sys::exit_code(&s),
        Err(_) => -1,
    };
    let _ = log.flush();
    if peak_vram == 0 && grown >= 100 {
        peak_vram = grown; // less is the desktop's own coming and going
    }
    Ok(Attempt { rc, cancelled: cancel.load(Ordering::SeqCst), peak_ram, peak_vram })
}

/// Split a byte stream into lines on `\n`, `\r\n` and `\r` (Python universal newlines), so tqdm
/// updates arrive as lines. Invalid UTF-8 is replaced.
fn read_lines(mut r: impl Read, tx: mpsc::Sender<String>) {
    let mut buf = [0u8; 65536];
    let mut cur: Vec<u8> = Vec::new();
    let mut after_cr = false;
    loop {
        let n = match r.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => n,
        };
        for &b in &buf[..n] {
            if after_cr {
                after_cr = false;
                if b == b'\n' {
                    continue;
                }
            }
            match b {
                b'\n' | b'\r' => {
                    after_cr = b == b'\r';
                    let _ = tx.send(String::from_utf8_lossy(&cur).into_owned());
                    cur.clear();
                }
                _ => cur.push(b),
            }
        }
    }
    if !cur.is_empty() {
        let _ = tx.send(String::from_utf8_lossy(&cur).into_owned());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_retry_is_judged_by_its_own_output() {
        let first = "torch.OutOfMemoryError: CUDA out of memory\nloom: retrying\n";
        let log = format!("{first}KeyError: 'X'\n");
        assert_eq!(attempt_tail(log.as_bytes(), first.len()), "KeyError: 'X'\n");
        let long = "→".repeat(9000); // 3 bytes each: the cut falls inside one
        assert!(attempt_tail(long.as_bytes(), 0).ends_with('→'));
    }

    #[test]
    fn a_step_can_warn() {
        let p = std::env::temp_dir().join(format!("loom_warn_{}.json", std::process::id()));
        let mut st = Status::new(p.clone(), Map::new());
        assert!(crate::runs::warnings(&J::Object(st.d.clone())).is_empty());
        st.feed("@loom warn the lens came out stretched", &[]);
        st.feed("@loom warn", &[]);
        st.feed("@loom warn only 40 of 100 pictures", &[]);
        assert_eq!(crate::runs::warnings(&J::Object(st.d.clone())), ["the lens came out stretched", "only 40 of 100 pictures"]);
        let _ = std::fs::remove_file(p);
    }
}
