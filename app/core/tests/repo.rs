//! Checks against the real module tree of this repo (app/ lives inside it).
use loom_core::plan::{plan_with_gpu, Request};
use loom_core::Modules;
use std::path::PathBuf;

fn root() -> PathBuf {
    loom_core::util::resolve(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../.."))
}

/// Trainers that run on this system: Inria 3DGS and 3DGUT are Linux only.
const INRIA: &str = if cfg!(windows) { "gsplat" } else { "inria3dgs" };
const GRUT: &str = if cfg!(windows) { "gsplat" } else { "3dgut" };

/// A placeholder video file (input kinds are checked at plan time).
fn video() -> String {
    let p = std::env::temp_dir().join("loom_core_test_x.mp4");
    std::fs::write(&p, b"").unwrap();
    p.to_string_lossy().into_owned()
}

fn req(pipeline: &str, sel: &[(&str, &str)], sets: &[&str], enable: &[&str]) -> Request {
    Request {
        pipeline: root().join("pipelines").join(pipeline),
        inputs: [("video".to_string(), video())].into_iter().collect(),
        select: sel.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        sets: sets.iter().map(|s| s.to_string()).collect(),
        enable: enable.iter().map(|s| s.to_string()).collect(),
        name: Some("test".into()),
        ..Default::default()
    }
}

#[test]
fn all_manifests_load() {
    let m = Modules::load(&root()).unwrap();
    assert!(m.map.contains_key("trainers.inria3dgs") && m.map.contains_key("profiles.rtx4090"));
    assert_eq!(m.categories().first().map(String::as_str), Some("platform"));
}

#[test]
fn auto_profile_and_precedence() {
    let mods = Modules::load(&root()).unwrap();
    let p = plan_with_gpu(&mods, &req("video_to_splat.toml", &[("trainers", INRIA)], &["train.iterations=7000"], &[]), &|| {
        "NVIDIA GeForce RTX 4060 Laptop GPU".into()
    })
    .unwrap();
    assert_eq!(p.ctx.profile.id, "profiles.rtx4060");
    let train = p.nodes.iter().find(|n| n.id == "train").unwrap().job.as_ref().unwrap();
    assert_eq!(train.env["LOOM_P_ITERATIONS"], "7000"); // --set
    assert_eq!(train.env["LOOM_P_DATA_DEVICE"], "cpu"); // rtx4060 override
    assert_eq!(train.env["LOOM_P_MAX_WIDTH"], "960");
    assert_eq!(std::env::split_paths(&train.env["PYTHONPATH"]).next().unwrap(), root().join("lib"));
    let gs = std::path::Path::new(&p.ctx.runtimes["gs"].python).parent().unwrap();
    assert!(std::env::split_paths(&train.env["PATH"]).any(|d| d == gs), "the gs venv's programs are on PATH");
}

#[test]
fn optional_nodes_rewire_inputs() {
    let mods = Modules::load(&root()).unwrap();
    let gpu = || "RTX 4090".to_string();
    let off = plan_with_gpu(&mods, &req("video_to_splat.toml", &[("trainers", GRUT)], &[], &[]), &gpu).unwrap();
    let on = plan_with_gpu(&mods, &req("video_to_splat.toml", &[("trainers", GRUT)], &[], &["split"]), &gpu).unwrap();
    let ds = |p: &loom_core::plan::Plan| p.nodes.iter().find(|n| n.id == "train").unwrap().job.as_ref().unwrap().inputs["dataset"].replace('\\', "/");
    assert!(ds(&off).ends_with("upright/dataset"));
    let own = Request { disable: vec!["upright".into()], ..req("video_to_splat.toml", &[("trainers", GRUT)], &[], &[]) };
    assert!(ds(&plan_with_gpu(&mods, &own, &gpu).unwrap()).ends_with("sfm/dataset"));
    assert!(ds(&on).ends_with("split/train"));
}

#[test]
fn rig_runs_are_scored_unless_switched_off() {
    let mods = Modules::load(&root()).unwrap();
    let d = std::env::temp_dir().join(format!("loom_core_bag_{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join("metadata.yaml"), "").unwrap();
    let mut r = req("rig_to_splat.toml", &[], &[], &[]);
    r.inputs =
        [("bag", d.clone()), ("rig", root().join("rigs/examples/smapper-light.toml"))].map(|(k, v)| (k.into(), v.display().to_string())).into_iter().collect();
    let on = |r: &Request| {
        let p = plan_with_gpu(&mods, r, &|| "RTX 4060".into()).unwrap();
        ["split", "render", "eval", "fog"].map(|id| p.nodes.iter().any(|n| n.id == id && n.job.is_some()))
    };
    assert_eq!(on(&r), [true; 4]);
    r.disable = ["split", "render", "eval", "fog"].map(String::from).to_vec();
    assert_eq!(on(&r), [false; 4]);
    // as in the docs, and in runs recorded before there was a fog score; the app names what is on, too
    r.disable = ["split", "render", "eval"].map(String::from).to_vec();
    assert_eq!(on(&r), [false; 4]);
    r.enable = vec!["fog".into()];
    assert_eq!(on(&r), [false; 4]);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn config_errors() {
    let mods = Modules::load(&root()).unwrap();
    let gpu = || "RTX 4060".to_string();
    let e = plan_with_gpu(&mods, &req("video_to_splat.toml", &[("trainers", INRIA)], &["train.nope=1"], &[]), &gpu).unwrap_err();
    assert!(e.0.contains("unknown param 'nope'"), "{}", e.0);
    let e = plan_with_gpu(&mods, &req("video_to_splat.toml", &[("trainers", INRIA)], &["sfm.matcher=bogus"], &[]), &gpu).unwrap_err();
    assert!(e.0.contains("not in"), "{}", e.0);
}

#[test]
fn input_kinds() {
    use loom_core::kinds::check;
    let r = root();
    let mp4 = video();
    assert!(check("video", &mp4).is_none());
    assert!(check("ros2bag", &mp4).unwrap().starts_with("not a ros2bag"));
    for f in ["loom_core_test.bag", "loom_core_test.mcap"] {
        let f = std::env::temp_dir().join(f);
        std::fs::write(&f, "").unwrap();
        assert!(check("ros2bag", f.to_str().unwrap()).is_none());
        let _ = std::fs::remove_file(&f);
    }
    assert!(check("quest_capture", &mp4).unwrap().starts_with("not a Quest capture"));
    assert!(check("point_cloud", &mp4).unwrap().contains(".ply"));
    assert!(check("tum_trajectory", &mp4).is_some());
    assert!(check("video", r.to_str().unwrap()).is_some());
    assert_eq!(check("video", "/nonexistent/x.mp4").as_deref(), Some("not found"));
    assert!(check("json", r.join("pipelines").to_str().unwrap()).is_some());
    let d = std::env::temp_dir().join("loom_core_test_tum.txt");
    std::fs::write(&d, "# t x y z qx qy qz qw\n0.0 1 2 3 0 0 0 1\n").unwrap();
    assert!(check("tum_trajectory", d.to_str().unwrap()).is_none());
    let e = plan_with_gpu(
        &Modules::load(&r).unwrap(),
        &Request { inputs: [("bag".to_string(), mp4)].into_iter().collect(), ..req("ros2bag_to_splat.toml", &[], &[], &[]) },
        &|| "RTX 4060".into(),
    )
    .unwrap_err();
    assert!(e.0.starts_with("input bag: ") && e.0.contains("not a ros2bag"), "{}", e.0);
}

#[test]
fn local_overlay() {
    // local/modules and local/pipelines are read after the repo's; a module id defined twice is an error
    let t = std::env::temp_dir().join(format!("loom_core_test_overlay_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&t);
    let src = root().join("modules/eval/masked_metrics/module.toml");
    let put = |dir: &str, id: &str| {
        let d = t.join(dir);
        std::fs::create_dir_all(&d).unwrap();
        let m = std::fs::read_to_string(&src).unwrap().replace("\"eval.masked_metrics\"", &format!("\"{id}\""));
        std::fs::write(d.join("module.toml"), m).unwrap();
    };
    put("modules/eval/masked_metrics", "eval.masked_metrics");
    put("local/modules/eval/mine", "eval.mine");
    std::fs::create_dir_all(t.join("pipelines")).unwrap();
    std::fs::create_dir_all(t.join("local/pipelines/presets")).unwrap();
    std::fs::write(t.join("local/pipelines/rig.toml"), "").unwrap();
    std::fs::write(t.join("local/pipelines/presets/cam.toml"), "x = 1\n").unwrap();
    let m = Modules::load(&t).unwrap();
    assert_eq!(m.map.keys().map(String::as_str).collect::<Vec<_>>(), ["eval.masked_metrics", "eval.mine"]);
    assert_eq!(m.map["eval.mine"].dir, t.join("local/modules/eval/mine"));
    assert_eq!(loom_core::manifest::Pipeline::list(&t), [t.join("local/pipelines/rig.toml")]);
    assert_eq!(loom_core::manifest::list_presets(&t), ["cam"]);
    assert!(loom_core::manifest::load_preset(&t, "cam").is_ok());
    put("local/modules/eval/masked_metrics", "eval.masked_metrics");
    assert!(Modules::load(&t).unwrap_err().0.contains("already defined"));
    std::fs::remove_dir_all(&t).unwrap();
}

#[test]
fn doctor_reports_missing_pieces() {
    let t = std::env::temp_dir().join(format!("loom_core_test_doctor_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&t);
    let r = root();
    for m in ["platform/cuda13", "profiles/rtx4060"] {
        let d = t.join("modules").join(m);
        std::fs::create_dir_all(&d).unwrap();
        let mut s = std::fs::read_to_string(r.join("modules").join(m).join("module.toml")).unwrap();
        for table in ["[check]", "[check_windows]"] {
            if let Some(i) = s.find(table) {
                let j = s[i..].find("\n\n").map(|j| i + j + 2).unwrap();
                s.replace_range(i..j, "");
            }
        }
        std::fs::write(d.join("module.toml"), s).unwrap();
    }
    let d = t.join("modules/eval/probe");
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("module.toml"),
        r#"[module]
id = "eval.probe"
name = "probe"
category = "eval"
select = "many"

[check]
tools   = ["git", "loom-no-such-tool"]
imports = { system = ["json", "loom_no_such_module"], gs = ["json"] }
hint    = "install it"

[entries.main]
run = "x.sh"
runtime = "system"
"#,
    )
    .unwrap();
    std::fs::create_dir_all(t.join("pipelines")).unwrap();
    std::fs::create_dir_all(t.join("config")).unwrap();
    std::fs::write(t.join("config/runtimes.toml"), "[runtimes.system]\npython = \"python3\"\n").unwrap();
    std::fs::write(t.join("config/local.toml"), "[runtimes.gs]\npython = \"/nonexistent/python\"\n").unwrap();
    let mods = Modules::load(&t).unwrap();

    let rep = loom_core::doctor::check_with_gpu(&mods, "cuda13", "auto", &|| "NVIDIA GeForce RTX 3060".into()).unwrap();
    assert_eq!(rep.profile, None);
    assert!(rep.profile_error.as_deref().unwrap().contains("RTX 3060"));
    assert!(rep.modules["platform.cuda13"].ok && rep.modules["profiles.rtx4060"].ok);
    let p = &rep.modules["eval.probe"];
    assert!(!p.ok && p.hint == "install it");
    assert_eq!(p.missing[0], "tool loom-no-such-tool");
    assert!(p.missing.iter().any(|m| m.starts_with("system: loom_no_such_module (ModuleNotFoundError")), "{:?}", p.missing);
    assert!(p.missing.iter().any(|m| m == "gs runtime: /nonexistent/python not found"), "{:?}", p.missing);
    assert_eq!(p.missing.len(), 3, "{:?}", p.missing);
    assert!(!rep.all_ok() && rep.text().contains("2 of 3 modules ready."));

    let rep = loom_core::doctor::check_with_gpu(&mods, "cuda13", "auto", &|| "NVIDIA GeForce RTX 4060 Laptop GPU".into()).unwrap();
    assert_eq!(rep.profile.as_deref(), Some("profiles.rtx4060"));
    std::fs::remove_dir_all(&t).unwrap();
}

#[test]
fn a_runtimes_own_programs_are_on_path() {
    // ninja is installed in the gs venv, and often nowhere else
    let rt = |p: &str| loom_core::context::Runtime { python: p.into(), activate: None, source: vec![] };
    let root = if cfg!(windows) { "C:\\" } else { "/" };
    let dir = |d: &str| std::path::Path::new(root).join(d);
    let mut env = indexmap::IndexMap::from([("PATH".to_string(), dir("sys").to_string_lossy().into_owned())]);
    let gs = rt(&dir("venv").join("python").to_string_lossy());
    gs.add_tools(&mut env);
    gs.add_tools(&mut env); // once only
    rt("python3").add_tools(&mut env); // found on PATH already
    assert_eq!(std::env::split_paths(&env["PATH"]).collect::<Vec<_>>(), [dir("sys"), dir("venv")]);
}

#[test]
fn profile_by_name_then_vram() {
    use loom_core::context::pick_profile;
    let mods = Modules::load(&root()).unwrap();
    let pick = |line: &str| pick_profile(&mods, "auto", &|| line.to_string()).map(|(m, how)| (m.id.clone(), how)).map_err(|e| e.0);
    let ok = |line: &str, id: &str, how: &str| assert_eq!(pick(line), Ok((format!("profiles.{id}"), how)), "{line}");
    ok("NVIDIA GeForce RTX 4060 Laptop GPU, 8188, 8.9", "rtx4060", "by name");
    ok("NVIDIA GeForce RTX 4060 Laptop GPU", "rtx4060", "by name"); // no memory known: name alone
    ok("NVIDIA GeForce RTX 4060 Ti, 16380, 8.9", "vram16", "by VRAM"); // same name, twice the memory
    ok("NVIDIA GeForce RTX 3060, 12288, 8.6", "vram12", "by VRAM");
    ok("NVIDIA GeForce RTX 4070, 12282, 8.9", "vram12", "by VRAM");
    ok("NVIDIA GeForce RTX 5080, 16303, 12.0", "vram16", "by VRAM");
    ok("NVIDIA GeForce RTX 3090, 24576, 8.6", "rtx4090", "by VRAM");
    ok("NVIDIA RTX A6000, 49140, 8.6", "rtx4090", "by VRAM");
    ok("NVIDIA GeForce GTX 1660 Ti, 6144, 7.5", "rtx4060", "smallest profile");
    // every RTX 40 and 50 card by the memory it has: laptop cards share a name with a desktop card that has more
    for (cards, id) in [
        ("4050 Laptop GPU, 6141|4060, 8188|4060 Ti, 8188|4070 Laptop GPU, 8188|5050, 8151|5060, 8151|5060 Ti, 8151|5070 Laptop GPU, 8151", "rtx4060"),
        ("4070, 12282|4070 SUPER, 12282|4070 Ti, 12282|4080 Laptop GPU, 12282|5070, 12227|5070 Ti Laptop GPU, 12227", "vram12"),
        ("4060 Ti, 16380|4070 Ti SUPER, 16376|4080, 16376|4090 Laptop GPU, 16376|5060 Ti, 16311|5070 Ti, 16303|5080 Laptop GPU, 16303", "vram16"),
        ("4090, 24564|4090 D, 24564|5090 Laptop GPU, 24463|5090, 32607|5090 D, 32607", "rtx4090"),
    ] {
        for card in cards.split('|') {
            let arch = if card.starts_with('4') { "8.9" } else { "12.0" };
            assert_eq!(pick(&format!("NVIDIA GeForce RTX {card}, {arch}")).unwrap().0, format!("profiles.{id}"), "{card}");
        }
    }
    assert!(pick("Some GPU").unwrap_err().contains("no GPU profile matches \"Some GPU\""));
    assert!(pick("").unwrap_err().contains("no NVIDIA GPU found"));
    assert_eq!(pick_profile(&mods, "vram12", &|| unreachable!()).unwrap().1, "chosen");

    // TORCH_CUDA_ARCH_LIST comes from the GPU unless the environment already sets it
    let ctx = loom_core::Context::with_gpu(&mods, "cuda13", "auto", &|| "NVIDIA GeForce RTX 3060, 12288, 8.6".into()).unwrap();
    assert_eq!(ctx.auto_note.as_deref(), Some("GPU \"NVIDIA GeForce RTX 3060\" (12288 MiB) -> profiles.vram12 (by VRAM)"));
    if std::env::var_os("TORCH_CUDA_ARCH_LIST").is_none() {
        assert_eq!(ctx.env.get("TORCH_CUDA_ARCH_LIST").map(String::as_str), Some("8.6"));
    }
    assert_eq!(loom_core::util::GpuInfo::parse("A, B GPU, 8188, 8.9").name, "A, B GPU");
}

#[test]
fn sensor_models() {
    use loom_core::sensors::{load, save, Spec};
    let (shipped, errors) = load(&root());
    assert!(errors.is_empty(), "{errors:?}");
    assert!(shipped.iter().any(|m| m.name == "Ouster OS0"));
    assert!(shipped.iter().all(|m| !m.source.is_empty()), "every shipped model says where its values come from");

    let d = std::env::temp_dir().join(format!("loom_core_sensors_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    let specs = [
        ("My \"best\" LiDAR", Spec::Lidar { min_range: 0.5, max_range: 60.0 }),
        ("My IMU", Spec::Imu { accel_scale: 9.80665 }),
        ("My 360", Spec::Camera { lens: "equirect".into(), axes: "ros".into() }),
    ];
    for (name, spec) in &specs {
        save(&d, name, spec, "measured").unwrap();
    }
    let (got, errors) = load(&d);
    assert!(errors.is_empty(), "{errors:?}");
    for (name, spec) in &specs {
        assert!(got.iter().any(|m| m.name == *name && m.spec == *spec && m.own), "{name}");
    }
    assert!(save(&d, "my imu", &specs[1].1, "").unwrap_err().0.contains("already"));
    assert!(save(&d, "Bad", &Spec::Lidar { min_range: 5.0, max_range: 1.0 }, "").is_err());
    std::fs::write(d.join("local/sensors/broken.toml"), "[sensor_model]\nname = \"x\"\ntype = \"gps\"\n").unwrap();
    let (still, errors) = load(&d);
    assert_eq!((still.len(), errors.len()), (3, 1));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn platform_follows_the_machine() {
    use loom_core::context::pick_platform;
    let mods = Modules::load(&root()).unwrap();
    if !root().join("config/local.toml").exists() {
        let pick = |line: &str| pick_platform(&mods, "auto", &|| line.to_string()).unwrap().id.clone();
        assert_eq!(pick("NVIDIA GeForce RTX 3060, 12288, 8.6"), "platform.cuda13");
        assert_eq!(pick("NVIDIA GeForce RTX 5090, 32607, 12.0"), "platform.cuda13");
        assert_eq!(pick("NVIDIA GeForce GTX 1650, 4096, 7.5"), "platform.cuda13");
        assert_eq!(pick("NVIDIA GeForce GTX 1080 Ti, 11264, 6.1"), "platform.cpu"); // CUDA 13 dropped it
        assert_eq!(pick(""), "platform.cpu");
    }
    let ctx = loom_core::Context::with_gpu(&mods, "cpu", "auto", &String::new).unwrap();
    assert_eq!((ctx.device(), ctx.profile.id.as_str()), ("cpu", "profiles.cpu"));
    assert_eq!(ctx.env.get("LOOM_DEVICE").map(String::as_str), Some("cpu"));
    assert!(loom_core::Context::with_gpu(&mods, "cpu", "rtx4090", &String::new).is_err());
    // what needs a GPU says so
    let grut = mods.get("trainers.3dgut", None).unwrap();
    assert!(grut.unusable("cpu").is_some());
    assert_eq!(grut.unusable("cuda").is_none(), cfg!(target_os = "linux"));
    assert!(mods.get("trainers.gsplat", None).unwrap().unusable("cpu").is_none());
}

#[test]
fn defaults_in_local_toml_choose_the_platform() {
    let t = std::env::temp_dir().join(format!("loom_core_test_defaults_{}", std::process::id()));
    for m in ["platform/cuda13", "platform/cpu"] {
        std::fs::create_dir_all(t.join("modules").join(m)).unwrap();
        for f in ["module.toml", "check.py"] {
            std::fs::copy(root().join("modules").join(m).join(f), t.join("modules").join(m).join(f)).unwrap();
        }
    }
    std::fs::create_dir_all(t.join("config")).unwrap();
    std::fs::write(t.join("config/local.toml"), "[defaults]\nplatform = \"cpu\"\n").unwrap();
    let mods = Modules::load(&t).unwrap();
    let gpu = || "NVIDIA GeForce RTX 3060, 12288, 8.6".to_string();
    assert_eq!(loom_core::context::pick_platform(&mods, "auto", &gpu).unwrap().id, "platform.cpu");
    assert_eq!(loom_core::context::pick_platform(&mods, "cuda13", &gpu).unwrap().id, "platform.cuda13");
    std::fs::remove_dir_all(&t).unwrap();
}

/// What `train` gets with these controls: (param, value) lookups and the pinned params.
fn trained(trainer: &str, controls: &[(&str, &str)], sets: &[&str], preview: bool) -> loom_core::Result<indexmap::IndexMap<String, String>> {
    let mods = Modules::load(&root()).unwrap();
    let r = Request {
        controls: controls.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        preview,
        ..req("video_to_splat.toml", &[("trainers", trainer)], sets, &[])
    };
    let p = plan_with_gpu(&mods, &r, &|| "RTX 4060".to_string())?;
    let env = p.nodes.iter().find(|n| n.id == "train").unwrap().job.as_ref().unwrap().env.clone();
    Ok(env.into_iter().collect())
}

#[test]
fn controls_change_the_profile_values_and_leave_your_own() {
    let e = trained("gsplat", &[("quality", "sharp"), ("size", "small")], &[], false).unwrap();
    assert_eq!((e["LOOM_P_MAX_WIDTH"].as_str(), e["LOOM_P_MAX_GAUSSIANS"].as_str()), ("1440", "500000"));
    assert_eq!(e["LOOM_PINNED"], "", "the memory fit may lower what a control sets");
    let e = trained("gsplat", &[("quality", "draft")], &["train.iterations=12000"], false).unwrap();
    assert_eq!((e["LOOM_P_ITERATIONS"].as_str(), e["LOOM_P_DENSIFY_UNTIL_ITER"].as_str()), ("12000", "5000"));
    assert!(trained("gsplat", &[("quality", "best")], &[], false).is_err());
    assert!(trained("gsplat", &[("colour", "red")], &[], false).is_err());
}

#[test]
fn a_preview_is_quick_whatever_else_is_set() {
    for t in ["gsplat", INRIA, GRUT] {
        let e = trained(t, &[("quality", "sharp")], &["train.iterations=40000", "train.max_width=0"], true).unwrap();
        assert_eq!((e["LOOM_P_ITERATIONS"].as_str(), e["LOOM_P_MAX_WIDTH"].as_str(), e["LOOM_PINNED"].as_str()), ("3000", "640", ""), "{t}");
    }
}

#[test]
fn every_control_choice_fits_its_module() {
    let mods = Modules::load(&root()).unwrap();
    for m in mods.map.values() {
        for p in mods.in_category("profiles") {
            for c in m.controls.iter().flat_map(|c| c.choices.iter().map(move |x| (c, x))) {
                let mut r = loom_core::params::resolve(m, p, None, None, &Default::default()).unwrap();
                let chosen = [(c.0.id.clone(), c.1.id.clone())].into_iter().collect();
                loom_core::control::adjust(m, &mut r, &chosen, true).unwrap();
            }
        }
    }
}

#[test]
fn a_choice_that_changes_nothing_is_marked() {
    let mods = Modules::load(&root()).unwrap();
    let pl = loom_core::Pipeline::load(&root().join("pipelines/video_to_splat.toml")).unwrap();
    let slots = [("trainers".to_string(), "gsplat".to_string())].into_iter().collect();
    let differs = |profile: &str| {
        let o = loom_core::control::offered(&mods, &pl, &slots, profile);
        assert_eq!(o.iter().map(|(c, _)| c.id.as_str()).collect::<Vec<_>>(), ["quality", "size"]);
        (o[0].1[0], o[1].1[0])
    };
    assert_eq!(differs("rtx4060"), (true, true));
    assert_eq!(differs("cpu").1, false, "the CPU profile has fewer Gaussians already");
}

#[test]
fn the_command_line_says_the_same() {
    let r = Request { controls: [("quality".into(), "draft".into())].into_iter().collect(), preview: true, fresh: true, ..Default::default() };
    let a = r.to_args().join(" ");
    assert!(a.contains("--control quality=draft") && a.contains("--preview") && a.contains("--fresh"), "{a}");
}

#[test]
fn the_profile_for_32_gb_is_only_used_when_chosen() {
    let mods = Modules::load(&root()).unwrap();
    let gpu = || "NVIDIA GeForce RTX 5090, 32607, 12.0".to_string();
    let width = |want: &str| {
        let r = Request { profile: Some(want.into()), ..req("video_to_splat.toml", &[("trainers", "gsplat")], &[], &[]) };
        let p = plan_with_gpu(&mods, &r, &gpu).unwrap();
        let env = &p.nodes.iter().find(|n| n.id == "train").unwrap().job.as_ref().unwrap().env;
        (p.ctx.profile.id.clone(), env["LOOM_P_MAX_WIDTH"].clone())
    };
    assert_eq!(width("auto"), ("profiles.rtx4090".into(), "1920".into()));
    assert_eq!(width("vram32"), ("profiles.vram32".into(), "2560".into()));
}

/// Placeholder files of the converters' input kinds.
fn convert(name: &str, enable: &[&str], disable: &[&str]) -> Request {
    let (input, file, head) = match name {
        "convert_ply.toml" => ("splat", "loom_core_test_c.ply", "ply\n"),
        "convert_sog.toml" => ("sog", "loom_core_test_c.sog", "PK"),
        _ => ("mesh_file", "loom_core_test_c.glb", "glTF"),
    };
    let f = std::env::temp_dir().join(file);
    std::fs::write(&f, head).unwrap();
    Request {
        inputs: [(input.to_string(), f.display().to_string())].into_iter().collect(),
        disable: disable.iter().map(|s| s.to_string()).collect(),
        ..req(name, &[], &[], enable)
    }
}

/// (step, its input names) of every step that runs.
fn steps(r: &Request) -> loom_core::Result<Vec<String>> {
    let p = plan_with_gpu(&Modules::load(&root()).unwrap(), r, &|| "RTX 4060".into())?;
    Ok(p.nodes.iter().filter_map(|n| Some(format!("{}({})", n.id, n.job.as_ref()?.inputs.keys().cloned().collect::<Vec<_>>().join(" ")))).collect())
}

#[test]
fn converters_make_what_is_chosen() {
    let run = |name: &str, on: &[&str], off: &[&str]| steps(&convert(name, on, off)).unwrap();
    assert_eq!(run("convert_ply.toml", &[], &[]), ["sog(splat)"]);
    assert_eq!(run("convert_ply.toml", &["mesh"], &["sog"]), ["mesh(splat)"]);
    assert_eq!(run("convert_ply.toml", &["mesh"], &[]), ["mesh(splat)", "sog(splat size)"]);
    let e = steps(&convert("convert_ply.toml", &[], &["sog"])).unwrap_err().0;
    assert!(e.contains("nothing would be made") && e.contains("--enable mesh or --enable sog"), "{e}");
    assert_eq!(run("convert_sog.toml", &[], &[]), ["splat(sog)"]);
    assert_eq!(run("convert_sog.toml", &["mesh"], &[]), ["splat(sog)", "mesh(splat)"]);
    assert_eq!(run("convert_glb.toml", &[], &[]), ["splat(mesh)"]);
    assert_eq!(run("convert_glb.toml", &["sog"], &[]), ["splat(mesh)", "sog(splat)"]);

    // the cameras are optional, but checked when given
    let d = std::env::temp_dir().join(format!("loom_core_test_cams_{}", std::process::id()));
    std::fs::create_dir_all(d.join("images")).unwrap();
    let mut r = convert("convert_ply.toml", &["mesh"], &["sog"]);
    r.inputs.insert("cameras".into(), d.display().to_string());
    assert!(steps(&r).unwrap_err().0.starts_with("input cameras: "));
    std::fs::create_dir_all(d.join("sparse/0")).unwrap();
    std::fs::write(d.join("sparse/0/cameras.txt"), "").unwrap();
    assert_eq!(steps(&r).unwrap(), ["mesh(splat cameras)"]);
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn memory_is_foretold_for_training_only() {
    use loom_core::forecast::Question;
    let ask = |r: &Request| Question::new(&plan_with_gpu(&Modules::load(&root()).unwrap(), r, &|| "RTX 4060".into()).unwrap());
    // the mesh step has a `fit` too, which knows no size of pictures
    assert!(ask(&convert("convert_ply.toml", &["mesh"], &["sog"])).is_none());
    let q = ask(&req("video_to_splat.toml", &[("trainers", "gsplat")], &[], &["mesh"])).unwrap();
    assert!(q.key().starts_with("trainers.gsplat "), "{}", q.key());
}

#[test]
fn outputs_of_the_pipelines() {
    use loom_core::Pipeline;
    let all = ["Splat (.ply)", "Mesh (.glb)", "Web splat (.sog)"];
    let mut froms = vec![];
    for p in Pipeline::list(&root()).iter().filter(|p| p.starts_with(root().join("pipelines"))) {
        let pl = Pipeline::load(p).unwrap();
        froms.push((pl.menu.order, pl.stem()));
        match pl.stem().as_str() {
            "convert_ply" => assert_eq!((pl.always(), pl.outputs()), (None, vec![all[2].to_string(), all[1].to_string()])),
            "convert_sog" => assert_eq!(pl.outputs(), all[..2]),
            "convert_glb" => assert_eq!(pl.outputs(), [all[0], all[2]]),
            x if x.ends_with("_to_splat") => assert_eq!((pl.always().as_deref(), pl.outputs()), (Some(all[0]), all.map(String::from).to_vec())),
            _ => assert_eq!(pl.outputs(), std::slice::from_ref(&pl.menu.to)),
        }
        assert_eq!(pl.trains(), pl.stem().ends_with("_to_splat"), "{}", pl.stem());
    }
    froms.sort();
    assert!(froms[froms.len() - 3..].iter().all(|(_, s)| s.starts_with("convert_")), "after the recordings");
    // runs from before To had several rows
    let old = steps(&req("video_to_splat.toml", &[("trainers", "gsplat")], &[], &["mesh", "sog"])).unwrap();
    assert!(old.contains(&"mesh(splat cameras)".into()) && old.contains(&"sog(splat size)".into()), "{old:?}");
}

#[test]
fn pipelines_without_a_menu_or_with_a_wrong_output() {
    let f = std::env::temp_dir().join(format!("loom_core_test_out_{}.toml", std::process::id()));
    let load = |t: &str| {
        std::fs::write(&f, t).unwrap();
        loom_core::Pipeline::load(&f)
    };
    let node = "[[node]]\nid = \"a\"\nmodule = \"x.y\"\noptional = true\n[[option]]\nid = \"a\"\n";
    assert_eq!(load("").unwrap().always().as_deref(), Some("Splat (.ply)"));
    let plain = load(&format!("[menu]\nto = \"Splat\"\n{node}enable = [\"a\"]\n")).unwrap();
    assert_eq!((plain.options[0].output.clone(), plain.outputs()), (None, vec!["Splat (.ply)".to_string()]));
    let e = load(&format!("{node}output = \"Thing\"\n")).unwrap_err().0;
    assert!(e.contains("needs a step"), "{e}");
    let e = load(&format!("{node}enable = [\"a\"]\noutput = \"T\"\n[[option]]\nid = \"b\"\nenable = [\"a\"]\noutput = \"T\"\n")).unwrap_err().0;
    assert!(e.contains("twice"), "{e}");
    std::fs::remove_file(&f).unwrap();
}
