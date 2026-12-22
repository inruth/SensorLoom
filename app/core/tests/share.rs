//! Sharing finished steps between runs, on a small module tree made here.
use loom_core::plan::{plan_with_gpu, run, Plan, Request};
use loom_core::share::share;
use loom_core::Modules;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

fn write(p: PathBuf, t: &str) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, t).unwrap();
}

fn tree(name: &str) -> PathBuf {
    let r = std::env::temp_dir().join(format!("loom_share_{name}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&r);
    let real = loom_core::util::resolve(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."));
    for d in ["modules/platform/cuda13", "modules/profiles/rtx4060"] {
        write(r.join(d).join("module.toml"), &std::fs::read_to_string(real.join(d).join("module.toml")).unwrap());
    }
    write(r.join("config/runtimes.toml"), "[runtimes.system]\npython = \"python3\"\n");
    write(r.join("lib/x.py"), "");
    let module = |id: &str, cat: &str| {
        format!("[module]\nid = \"{id}\"\nname = \"x\"\ncategory = \"{cat}\"\n[entries.main]\nrun = \"run.py\"\nruntime = \"system\"\ninputs = {{ a = \"file\" }}\noutputs = {{ b = {{ type = \"file\", path = \"b\" }} }}\n[params.p]\ntype = \"int\"\ndefault = 1\n")
    };
    for (id, cat) in [("dataset.one", "dataset"), ("trainers.t", "trainers"), ("optimize.o", "optimize")] {
        let d = r.join("modules").join(id.replace('.', "/"));
        write(d.join("module.toml"), &module(id, cat));
        write(
            d.join("run.py"),
            "import os\nE = os.environ\nt = open(E['LOOM_IN_A']).read()\nopen(E['LOOM_OUT'] + '/b', 'w').write(t + E['LOOM_NODE'] + ' ' + E['LOOM_P_P'] + '\\n')\n",
        );
    }
    write(
        r.join("pipelines/p.toml"),
        "[inputs]\nin = { type = \"file\" }\n[select]\nplatform = \"cuda13\"\nprofiles = \"rtx4060\"\n\
         [[node]]\nid = \"one\"\nmodule = \"dataset.one\"\ninputs = { a = \"$in\" }\n\
         [[node]]\nid = \"two\"\nmodule = \"dataset.one\"\noptional = true\nenabled = true\ninputs = { a = \"one.b\" }\n\
         [[node]]\nid = \"train\"\nmodule = \"trainers.t\"\ninputs = { a = [\"two.b\", \"one.b\"] }\n\
         [[node]]\nid = \"clean\"\nmodule = \"optimize.o\"\ninputs = { a = \"train.b\" }\n",
    );
    write(r.join("in.txt"), "input\n");
    loom_core::util::resolve(r)
}

fn plan(r: &Path, name: &str, f: impl Fn(&mut Request)) -> Result<Plan, String> {
    let mut q = Request {
        pipeline: r.join("pipelines/p.toml"),
        inputs: [("in".to_string(), r.join("in.txt").display().to_string())].into_iter().collect(),
        name: Some(name.into()),
        ..Default::default()
    };
    f(&mut q);
    let mods = Modules::load(r).unwrap();
    let mut p = plan_with_gpu(&mods, &q, &|| "RTX 4060".into()).map_err(|e| e.0)?;
    share(&mut p, &mods).map_err(|e| e.0)?;
    Ok(p)
}

fn go(r: &Path, name: &str, f: impl Fn(&mut Request)) -> String {
    let p = plan(r, name, f).unwrap();
    let o = run(&p, r, &AtomicBool::new(false), false, vec![]).unwrap();
    assert_eq!(o.state, "ok", "{:?}", o.msg);
    states(&p)
}

fn states(p: &Plan) -> String {
    p.nodes
        .iter()
        .map(|n| {
            if n.shared.is_some() {
                "r"
            } else if n.job.is_some() {
                "x"
            } else {
                "-"
            }
        })
        .collect()
}

fn out(r: &Path, f: &str) -> String {
    std::fs::read_to_string(r.join("data/out").join(f)).unwrap()
}

#[test]
fn finished_steps_are_shared_until_something_changes() {
    let r = tree("a");
    let none = |_: &mut Request| {};
    assert_eq!(go(&r, "a", none), "xxxx");
    assert_eq!(go(&r, "b", none), "rrxx"); // training and what follows it always run
    assert!(r.join("data/out/b/one").is_symlink());
    assert_eq!(out(&r, "b/clean/b"), out(&r, "a/clean/b"));
    assert_eq!(go(&r, "c", |q| q.sets = vec!["train.p=5".into()]), "rrxx");
    assert_eq!(go(&r, "d", |q| q.sets = vec!["two.p=5".into()]), "rxxx");
    assert_eq!(go(&r, "e", |q| q.sets = vec!["one.p=5".into()]), "xxxx");
    assert_eq!(go(&r, "f", |q| q.fresh = true), "xxxx");
    assert_eq!(go(&r, "g", |q| q.disable = vec!["two".into()]), "r-xx");
    let rec = loom_core::runs::detail(&r.join("data/out/b")).unwrap();
    assert_eq!((rec.nodes[0].0["state"].as_str(), rec.nodes[0].0["params"]["p"].as_i64()), (Some("reused"), Some(1)));
    assert!(rec.nodes[0].0["reused_from"].is_string() && rec.nodes[0].1.is_some());

    // changed input, changed code
    std::fs::write(r.join("in.txt"), "other\n").unwrap();
    assert_eq!(states(&plan(&r, "h", none).unwrap()), "xxxx");
    std::fs::write(r.join("in.txt"), "input\n").unwrap();
    assert_eq!(states(&plan(&r, "h", none).unwrap()), "rrxx");
    std::fs::write(r.join("modules/dataset/one/helper.py"), "x = 1\n").unwrap();
    assert_eq!(states(&plan(&r, "h", none).unwrap()), "xxxx");
    std::fs::remove_dir_all(&r).unwrap();
}

#[test]
fn a_rerun_never_writes_into_another_run() {
    let r = tree("b");
    let none = |_: &mut Request| {};
    go(&r, "a", none);
    go(&r, "b", none);
    let before = out(&r, "a/two/b");
    // b reruns step two with another setting: its link becomes a folder of its own
    let again = |q: &mut Request| {
        q.from = Some("two".into());
        q.sets = vec!["two.p=9".into()];
    };
    go(&r, "b", again);
    assert_eq!(out(&r, "a/two/b"), before);
    assert!(!r.join("data/out/b/two").is_symlink() && out(&r, "b/train/b").contains("two 9"));
    // a's first step is still used by b
    let e = plan(&r, "a", |q| q.from = Some("one".into())).unwrap_err();
    assert!(e.contains("also used by b"), "{e}");
    assert!(plan(&r, "a", |q| q.from = Some("train".into())).is_ok());
    std::fs::remove_dir_all(&r).unwrap();
}
