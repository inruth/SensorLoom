//! loom-cli: the headless pipeline runner (`bin/loom` runs it). Usage: see USAGE below.
//! The GUI starts every run through this binary (detached), so closing the window never stops
//! a training run; the GUI only reads `run.json` / `status.json` and signals the runner.
use indexmap::IndexMap;
use loom_core::plan::{self, Request};
use loom_core::{params, runs, sys, util, ConfigError, Context, Modules};
use serde_json::Value as J;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const USAGE: &str = "\
usage: loom list
       loom show <module> [--platform P] [--profile P]
       loom run <module[:entry]> --out DIR [--in NAME=PATH]... [--set P=V]... [--preset X] [--dry-run]
       loom pipeline <file.toml> [--input N=PATH]... [--platform P] [--profile P] [--select CAT=MOD]...
                    [--set NODE.P=V]... [--enable NODE]... [--disable NODE]... [--preset X] [--name RUN]
                    [--control NAME=CHOICE]... [--preview] [--from NODE] [--fresh] [--dry-run]
       loom status [data/out/<run>]
       loom doctor [--platform P] [--profile P] [--json]

  loom pipeline pipelines/video_to_splat.toml --input video=data/in/clip.mp4 --select trainers=gsplat
  loom pipeline pipelines/convert_ply.toml --input splat=my.ply --enable mesh
  loom run ingest.video --in video=data/in/clip.mp4 --out data/out/test/frames --set fps=2

Param precedence: module default < profile override < pipeline node < preset < --control < --set < --preview.
--control quality=draft and the like are the simple controls of the trainers (loom show <module>); --preview
trains briefly on small pictures, and the full run after it keeps the steps before training.
A pipeline run writes data/out/<run>/run.json and <node>/<entry>.status.json; Ctrl+C stops it,
--from NODE resumes. Steps an earlier run finished with the same settings and inputs are linked, not
run again (training and scoring always run); --fresh runs them all. Exit codes: 0 ok, 1 an entry failed, 2 configuration error, 130 cancelled.
More: docs/GUIDE.md (usage) and docs/MODULES.md (the module contract).
";

static CANCEL: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);

extern "C" fn on_signal(_sig: i32) {
    if !ACTIVE.load(Ordering::SeqCst) {
        // still planning: nothing to clean up
        sys::exit_now(130);
    }
    CANCEL.store(true, Ordering::SeqCst); // the executor stops the entry group
}

fn die(msg: impl std::fmt::Display) -> ! {
    eprintln!("loom: {msg}");
    std::process::exit(2)
}

trait OrDie<T> {
    fn or_die(self) -> T;
}

impl<T> OrDie<T> for Result<T, ConfigError> {
    fn or_die(self) -> T {
        self.unwrap_or_else(|e| die(e))
    }
}

/// Minimal flag parser: positionals, repeatable `--flag value`, and boolean flags.
struct Args {
    pos: Vec<String>,
    opts: IndexMap<String, Vec<String>>,
    flags: Vec<String>,
}

impl Args {
    fn parse(raw: &[String], bool_flags: &[&str]) -> Args {
        let mut a = Args { pos: vec![], opts: IndexMap::new(), flags: vec![] };
        let mut it = raw.iter();
        while let Some(x) = it.next() {
            if let Some(f) = x.strip_prefix("--") {
                if bool_flags.contains(&f) {
                    a.flags.push(f.into());
                } else if let Some((k, v)) = f.split_once('=') {
                    a.opts.entry(k.into()).or_default().push(v.into());
                } else {
                    let v = it.next().unwrap_or_else(|| die(format!("--{f} needs a value")));
                    a.opts.entry(f.into()).or_default().push(v.clone());
                }
            } else {
                a.pos.push(x.clone());
            }
        }
        a
    }
    fn one(&self, k: &str) -> Option<String> {
        self.opts.get(k).and_then(|v| v.last().cloned())
    }
    fn many(&self, k: &str) -> Vec<String> {
        self.opts.get(k).cloned().unwrap_or_default()
    }
    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

fn root() -> PathBuf {
    let cwd = std::env::current_dir().unwrap_or_default();
    util::find_root(&cwd)
        .or_else(|| std::env::current_exe().ok().and_then(|e| util::find_root(&e)))
        .unwrap_or_else(|| die("repo root not found (run inside the repo or set LOOM_ROOT)"))
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    let Some(cmd) = argv.get(1).cloned() else {
        eprint!("{USAGE}");
        std::process::exit(2)
    };
    if matches!(cmd.as_str(), "help" | "-h" | "--help") {
        print!("{USAGE}");
        return;
    }
    sys::on_stop(on_signal, None);
    let root = root();
    let rest = &argv[2..];
    match cmd.as_str() {
        "list" => cmd_list(&root),
        "show" => cmd_show(&root, Args::parse(rest, &[])),
        "run" => cmd_run(&root, Args::parse(rest, &["dry-run"])),
        "pipeline" => cmd_pipeline(&root, Args::parse(rest, &["dry-run", "fresh", "preview"]), &argv),
        "status" => cmd_status(&root, Args::parse(rest, &[])),
        "doctor" => cmd_doctor(&root, Args::parse(rest, &["json"])),
        other => die(format!("unknown command {other:?}")),
    }
}

fn cmd_list(root: &Path) {
    let mods = Modules::load(root).or_die();
    let mut cat = String::new();
    for m in mods.map.values() {
        if m.category != cat {
            cat = m.category.clone();
            println!("\n{cat}/  (select {})", m.select);
        }
        let entries: Vec<&str> = m.entries.keys().map(String::as_str).collect();
        println!("  {:<36} {}  [{}]", m.id, m.name, entries.join(", "));
    }
}

fn cmd_show(root: &Path, a: Args) {
    let mods = Modules::load(root).or_die();
    let ctx = Context::new(&mods, &a.one("platform").unwrap_or("auto".into()), &a.one("profile").unwrap_or("auto".into())).or_die();
    let m = mods.get(a.pos.first().unwrap_or_else(|| die("show <module>")), None).or_die();
    println!("{}  ({})\n  {}", m.id, m.dir.strip_prefix(root).unwrap_or(&m.dir).display(), m.description);
    for (en, e) in &m.entries {
        println!(
            "  entry {en}: {} [{}]  in {:?}  out {:?}",
            e.run,
            e.runtime,
            e.inputs,
            e.outputs.iter().map(|(k, o)| (k.as_str(), o.kind.as_str())).collect::<Vec<_>>()
        );
    }
    for c in &m.controls {
        println!("  control {}: {}", c.id, c.choices.iter().map(|x| x.id.as_str()).collect::<Vec<_>>().join(" | "));
    }
    println!("  params with profile {}:", ctx.profile.id);
    let r = params::resolve(m, &ctx.profile, None, None, &IndexMap::new()).or_die();
    for (k, (v, src)) in &r {
        println!("    {k:<24} = {:<14} [{}] {}", v.py_str(), src.label(), m.params[k].help);
    }
}

fn cmd_doctor(root: &Path, a: Args) {
    let mods = Modules::load(root).or_die();
    let r = loom_core::doctor::check(&mods, &a.one("platform").unwrap_or("auto".into()), &a.one("profile").unwrap_or("auto".into())).or_die();
    if a.flag("json") {
        println!("{}", serde_json::to_string_pretty(&r).unwrap());
    } else {
        print!("{}", r.text());
    }
    std::process::exit(if r.all_ok() { 0 } else { 1 })
}

fn exit_for(state: &str) -> i32 {
    if state == "cancelled" {
        130
    } else {
        1
    }
}

fn cmd_run(root: &Path, a: Args) {
    let mods = Modules::load(root).or_die();
    let mut ctx = Context::new(&mods, &a.one("platform").unwrap_or("auto".into()), &a.one("profile").unwrap_or("auto".into())).or_die();
    if let Some(n) = &ctx.auto_note {
        println!("loom: {n}");
    }
    ctx.set_preset(root, a.one("preset").as_deref()).or_die();
    let spec = a.pos.first().unwrap_or_else(|| die("run <module[:entry]>"));
    let (mid, entry) = spec.split_once(':').unwrap_or((spec, "main"));
    let m = mods.get(mid, None).or_die();
    let out = util::resolve(a.one("out").unwrap_or_else(|| die("--out is required")));
    let cli = plan::kv(&a.many("set")).or_die();
    let r = params::resolve(m, &ctx.profile, ctx.preset.as_ref(), None, &cli).or_die();
    let inputs = plan::kv(&a.many("in")).or_die();
    let mut job = loom_core::exec::prepare_entry(&ctx, root, m, entry, &inputs, &out, params::values(&r), None).or_die();
    job.env.insert("LOOM_PINNED".into(), params::pinned(&r));
    plan::print_job(&job);
    if a.flag("dry-run") {
        return;
    }
    ACTIVE.store(true, Ordering::SeqCst);
    if let Err(e) = loom_core::exec::execute(&job, &CANCEL, true) {
        eprintln!("loom: {}", e.msg);
        std::process::exit(exit_for(e.state));
    }
}

fn cmd_pipeline(root: &Path, a: Args, argv: &[String]) {
    let mods = Modules::load(root).or_die();
    let req = Request {
        pipeline: PathBuf::from(a.pos.first().unwrap_or_else(|| die("pipeline <file.toml>"))),
        inputs: plan::kv(&a.many("input")).or_die(),
        platform: a.one("platform"),
        profile: a.one("profile"),
        select: plan::kv(&a.many("select")).or_die(),
        sets: a.many("set"),
        enable: a.many("enable"),
        disable: a.many("disable"),
        preset: a.one("preset"),
        name: a.one("name"),
        from: a.one("from"),
        fresh: a.flag("fresh"),
        controls: plan::kv(&a.many("control")).or_die(),
        preview: a.flag("preview"),
    };
    let mut p = plan::plan(&mods, &req).or_die();
    loom_core::share::share(&mut p, &mods).or_die();
    if let Some(n) = &p.ctx.auto_note {
        println!("loom: {n}");
    }
    if a.flag("dry-run") {
        for n in &p.nodes {
            match &n.job {
                Some(j) => plan::print_job(j),
                None => println!("--- {}", n.skipped()),
            }
        }
        return;
    }
    ACTIVE.store(true, Ordering::SeqCst);
    sys::on_stop(on_signal, Some(p.run_dir.clone()));
    let mut command = vec!["loom-cli".to_string()];
    command.extend(argv[1..].iter().cloned());
    match plan::run(&p, root, &CANCEL, true, command) {
        Ok(o) if o.state == "ok" => {
            println!();
            for (n, st) in runs::detail(&p.run_dir).iter().flat_map(|d| &d.nodes) {
                for w in st.iter().flat_map(|s| runs::warnings(s)).filter(|_| n["state"] != "disabled") {
                    println!("loom: WARNING from {}: {w}", n["id"].as_str().unwrap_or("?"));
                }
            }
            println!("loom: done -> {}", p.run_dir.display())
        }
        Ok(o) => {
            eprintln!("loom: {}\nloom: run {} -> {}", o.msg.unwrap_or_default(), o.state, p.run_dir.display());
            std::process::exit(exit_for(o.state));
        }
        Err(e) => {
            eprintln!("loom: {e}");
            std::process::exit(1);
        }
    }
}

fn cmd_status(root: &Path, a: Args) {
    let dir = match a.pos.first() {
        Some(d) => PathBuf::from(d),
        None => runs::list(root).into_iter().max_by(|x, y| x.mtime.cmp(&y.mtime)).map(|r| r.dir).unwrap_or_else(|| die("no runs with run.json in data/out")),
    };
    let d = runs::detail(&dir).unwrap_or_else(|| die(format!("{}/run.json not found", dir.display())));
    let r = &d.record;
    let g = |p: &str| r.pointer(p).map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string())).unwrap_or_default();
    println!("{}: {}   started {}  finished {}", g("/name"), d.state, g("/started"), r.get("finished").and_then(J::as_str).unwrap_or("-"));
    let commit = g("/git/commit");
    println!(
        "  {} / {}  select {}  git {}{}",
        g("/platform"),
        g("/profile"),
        r["select"],
        &commit[..commit.len().min(8)],
        if r.pointer("/git/dirty") == Some(&J::Bool(true)) { " (dirty)" } else { "" }
    );
    for (n, st) in &d.nodes {
        let state = n["state"].as_str().unwrap_or("?");
        let mut line = format!(
            "  {:<12} {:<40} {:<10}",
            n["id"].as_str().unwrap_or(""),
            format!("{}:{}", n["module"].as_str().unwrap_or(""), n["entry"].as_str().unwrap_or("")),
            state
        );
        if let (Some(st), true) = (st, state != "disabled") {
            if let Some(s) = st.get("seconds").and_then(J::as_f64) {
                line += &format!(" {s:>8.1} s");
            }
            if let (true, Some(p)) = (state == "running", st.get("progress").filter(|p| !p.is_null())) {
                line += &format!("  {} {}/{}", st["stage"].as_str().unwrap_or(""), p["done"], p["total"]);
                if let Some(f) = p["fraction"].as_f64() {
                    line += &format!(" ({:.0}%)", f * 100.0);
                }
            }
            if let Some(m) = st.get("metrics").and_then(J::as_object).filter(|m| !m.is_empty()) {
                line += "  ";
                line += &m.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ");
            }
            if let Some(e) = st.get("error").and_then(J::as_str) {
                line += &format!("  [{e}]");
            }
        }
        println!("{line}");
        for w in st.iter().flat_map(|s| runs::warnings(s)).filter(|_| state != "disabled") {
            println!("               WARNING: {w}");
        }
    }
}
