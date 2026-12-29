//! Looking at results in the default browser.
//!
//! "Open in viewer": the app's own page (`../viewer/`, drawn with the PlayCanvas engine in `vendor/playcanvas`) for splats
//! (.ply, .sog) and meshes (.glb). Page and engine are built into the app, so it works offline.
//!
//! "Open in SuperSplat": SuperSplat (https://superspl.at/editor) is a web viewer and editor for
//! 3DGS .ply and .sog files. It can load a file from a URL (`?load=`). Chrome may ask once to let the page reach this
//! computer; if the browser blocks it anyway, drag the file into the editor page instead.
//!
//! For both the app serves the chosen files from 127.0.0.1 on a random port, under a random token (so other web pages cannot
//! guess the URL), only those files and only to this machine. SuperSplat gets links with a token of their own, which opens
//! nothing of the viewer. Requests name a file by its number, never by a path.
//!
//! The one thing a page can write is `scale.json`, the real size measured in the viewer, in the folder of the run whose file was
//! opened (`keep_scale`).
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Duration;

pub const EDITOR: &str = "https://superspl.at/editor";

const PAGE: &[u8] = include_bytes!("../viewer/index.html");
/// what the page loads, under /<token>/page/
const ASSETS: [(&str, &str, &[u8]); 6] = [
    ("viewer.js", "text/javascript; charset=utf-8", include_bytes!("../viewer/viewer.js")),
    ("walk.js", "text/javascript; charset=utf-8", include_bytes!("../viewer/walk.js")),
    ("scale.js", "text/javascript; charset=utf-8", include_bytes!("../viewer/scale.js")),
    ("viewer.css", "text/css; charset=utf-8", include_bytes!("../viewer/viewer.css")),
    ("playcanvas.mjs", "text/javascript; charset=utf-8", include_bytes!("../../../vendor/playcanvas/playcanvas.min.mjs")),
    ("LICENSE.txt", "text/plain; charset=utf-8", include_bytes!("../../../vendor/playcanvas/LICENSE")),
];

/// Only this server may give the page anything. The engine sorts splats in a worker made from a blob and unpacks pictures as blobs.
const PAGE_RULES: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; \
                          img-src 'self' blob: data:; worker-src blob:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\n";
/// for everything other web pages have no business with
const PRIVATE: &str = "Cross-Origin-Resource-Policy: same-origin\r\n";
/// for the files opened in SuperSplat, which is another web page
const CORS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\n\
                    Access-Control-Allow-Methods: GET, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n";

#[derive(Default)]
struct Chosen {
    /// what the viewer pages may load
    files: Vec<PathBuf>,
    /// what was opened in SuperSplat
    supersplat: Vec<PathBuf>,
    /// the viewer pages opened: the numbers of their files
    views: Vec<Vec<usize>>,
}

struct Server {
    port: u16,
    /// for the viewer pages and their files
    token: String,
    /// for the links given to SuperSplat
    supersplat: String,
    chosen: Mutex<Chosen>,
    /// one scale.json is written at a time
    writing: Mutex<()>,
}

impl Server {
    fn chosen(&self) -> MutexGuard<'_, Chosen> {
        self.chosen.lock().unwrap()
    }
}

/// 128 random bits as hex, from the system.
fn token() -> Result<String, String> {
    let mut b = [0u8; 16];
    loom_core::sys::random(&mut b).map_err(|e| e.to_string())?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

fn server() -> Result<&'static Server, String> {
    static S: OnceLock<Result<Arc<Server>, String>> = OnceLock::new();
    S.get_or_init(|| {
        let l = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("cannot serve the file: {e}"))?;
        let port = l.local_addr().map_err(|e| e.to_string())?.port();
        let srv = Arc::new(Server { port, token: token()?, supersplat: token()?, chosen: Mutex::default(), writing: Mutex::default() });
        let all = srv.clone();
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let srv = all.clone();
                std::thread::spawn(move || {
                    let _ = serve(s, &srv);
                });
            }
        });
        Ok(srv)
    })
    .as_ref()
    .map(|s| &**s)
    .map_err(Clone::clone)
}

fn reply(s: &mut TcpStream, method: &str, headers: &str, kind: &str, body: &[u8]) -> std::io::Result<()> {
    head(s, "200 OK", headers, kind, body.len() as u64)?;
    if method == "GET" {
        s.write_all(body)?;
    }
    Ok(())
}

fn head(s: &mut TcpStream, status: &str, headers: &str, kind: &str, len: u64) -> std::io::Result<()> {
    write!(
        s,
        "HTTP/1.1 {status}\r\n{headers}Content-Type: {kind}\r\nContent-Length: {len}\r\nX-Content-Type-Options: nosniff\r\n\
         Referrer-Policy: no-referrer\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
    )
}

fn serve(mut s: TcpStream, srv: &Server) -> std::io::Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut first = String::new();
    r.read_line(&mut first)?;
    let mut headers = vec![];
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        headers.extend(h.split_once(':').map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string())));
    }
    let all = |name: &str| headers.iter().filter(|(k, _)| k == name).map(|(_, v)| v.as_str()).collect::<Vec<_>>();
    // a web page can give its own name this computer's address (DNS rebinding); the browser then still sends that name
    if all("host") != [format!("127.0.0.1:{}", srv.port)] {
        return head(&mut s, "403 Forbidden", PRIVATE, "text/plain", 0);
    }
    let mut it = first.split_whitespace();
    let (method, path) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
    let missing = |s: &mut TcpStream| head(s, "404 Not Found", PRIVATE, "text/plain", 0);
    let parts: Vec<&str> = path.trim_start_matches('/').split('/').collect();
    let look = matches!(method, "GET" | "HEAD");
    match parts[..] {
        // /<token>/view/<n>/ and its scene.json, n = index into the pages this app opened
        [t, "view", n, what @ ("" | "scene.json")] if t == srv.token && look => {
            let files: Option<Vec<(usize, PathBuf)>> = n.parse::<usize>().ok().and_then(|n| {
                let c = srv.chosen();
                Some(c.views.get(n)?.iter().map(|i| (*i, c.files[*i].clone())).collect())
            });
            match files {
                Some(_) if what.is_empty() => reply(&mut s, method, &format!("{PRIVATE}{PAGE_RULES}"), "text/html; charset=utf-8", PAGE),
                // worked out here and not at the click: reading the cameras of a large run takes a while
                Some(files) => reply(&mut s, method, PRIVATE, "application/json", scene(&files, &srv.token).as_bytes()),
                None => missing(&mut s),
            }
        }
        // the only thing a page can write
        [t, "view", n, "scale.json"] if t == srv.token && matches!(method, "PUT" | "DELETE") => {
            let first = n.parse::<usize>().ok().and_then(|n| {
                let c = srv.chosen();
                Some(c.files[*c.views.get(n)?.first()?].clone())
            });
            let ours = all("origin") == [format!("http://127.0.0.1:{}", srv.port)];
            let long = match all("content-length")[..] {
                [n] => n.parse::<u64>().ok(),
                _ => None,
            };
            let status = match (first.as_deref().and_then(run_of), long) {
                _ if !ours => "403 Forbidden",
                (None, _) => "404 Not Found",
                (Some(run), _) if method == "DELETE" => keep_scale(srv, run, None),
                _ if all("content-type") != ["application/json"] => "415 Unsupported Media Type",
                (_, None) => "411 Length Required",
                (_, Some(n)) if n > MOST => "413 Content Too Large",
                (Some(run), Some(n)) => {
                    s.set_read_timeout(Some(Duration::from_secs(10)))?;
                    let mut body = vec![0; n as usize];
                    r.read_exact(&mut body)?;
                    keep_scale(srv, run, Some(&body))
                }
            };
            head(&mut s, status, PRIVATE, "text/plain", 0)?;
            // closing with something unread would take the answer away from the page
            s.shutdown(Shutdown::Write)?;
            s.set_read_timeout(Some(Duration::from_secs(1)))?;
            std::io::copy(&mut r.take(1 << 20), &mut std::io::sink()).map(|_| ())
        }
        [t, "page", name] if t == srv.token && look => match ASSETS.iter().find(|a| a.0 == name) {
            Some((_, kind, body)) => reply(&mut s, method, PRIVATE, kind, body),
            None => missing(&mut s),
        },
        // /<token>/<n>/splat.ply, n = index into the files this app chose to serve
        [t, n, _] if t == srv.token || t == srv.supersplat => {
            let supersplat = t == srv.supersplat;
            let file = n.parse::<usize>().ok().and_then(|n| {
                let c = srv.chosen();
                if supersplat { &c.supersplat } else { &c.files }.get(n).cloned()
            });
            let Some(file) = file else { return missing(&mut s) };
            let access = if supersplat { CORS } else { PRIVATE };
            if method == "OPTIONS" && supersplat {
                return write!(s, "HTTP/1.1 204 No Content\r\n{CORS}Content-Length: 0\r\nConnection: close\r\n\r\n");
            }
            let open = look.then(|| std::fs::File::open(&file).ok()).flatten();
            let Some(f) = open else { return head(&mut s, "404 Not Found", access, "text/plain", 0) };
            let len = f.metadata()?.len();
            let kind = if kind(&file) == Some("glb") { "model/gltf-binary" } else { "application/octet-stream" };
            head(&mut s, "200 OK", access, kind, len)?;
            if method == "GET" {
                std::io::copy(&mut f.take(len), &mut s)?;
            }
            Ok(())
        }
        _ => missing(&mut s),
    }
}

/// the largest scale.json taken, in bytes
const MOST: u64 = 64 * 1024;

/// Writes (or without a body removes) the scale.json of a run. Gives the status for the page.
fn keep_scale(srv: &Server, run: &Path, body: Option<&[u8]>) -> &'static str {
    let at = run.join("scale.json");
    let _one = srv.writing.lock().unwrap();
    let done = match body.map(|b| serde_json::from_slice(b).ok().as_ref().and_then(real_size)) {
        Some(None) => return "400 Bad Request",
        Some(Some(v)) => replace(&at, &format!("{v:#}\n")),
        None => std::fs::remove_file(&at).or_else(|e| if e.kind() == std::io::ErrorKind::NotFound { Ok(()) } else { Err(e) }),
    };
    match done {
        Ok(()) => "204 No Content",
        Err(_) => "500 Internal Server Error",
    }
}

/// Puts a file in place whole or not at all, by way of a new file beside it that nobody can have prepared.
fn replace(at: &Path, text: &str) -> std::io::Result<()> {
    let new = at.with_file_name(format!(".scale.json.{}", token().map_err(std::io::Error::other)?));
    let mut f = std::fs::File::create_new(&new)?;
    let done = f.write_all(text.as_bytes()).and_then(|()| f.sync_all());
    drop(f);
    done.and_then(|()| std::fs::rename(&new, at)).inspect_err(|_| {
        let _ = std::fs::remove_file(&new);
    })
}

/// A scale.json made anew from what is right in `v`, or None: metres per unit of the run's reconstruction, and the known lengths
/// it was worked out from, with their ends in the frame of its .ply.
fn real_size(v: &serde_json::Value) -> Option<serde_json::Value> {
    let above = |v: &serde_json::Value| v.as_f64().filter(|x| x.is_finite() && *x > 0.0);
    let point = |v: &serde_json::Value| {
        let p: Vec<f64> = v.as_array()?.iter().map(|x| x.as_f64().filter(|x| x.is_finite())).collect::<Option<_>>()?;
        <[f64; 3]>::try_from(p).ok()
    };
    let length = |l: &serde_json::Value| {
        let (a, b) = (point(&l["a"])?, point(&l["b"])?);
        (a != b).then_some(json!({ "a": a, "b": b, "metres": above(&l["metres"])? }))
    };
    let off = match v.get("uncertainty_pct")? {
        serde_json::Value::Null => None,
        x => Some(x.as_f64().filter(|x| x.is_finite() && *x >= 0.0)?),
    };
    let lengths = v["lengths"].as_array()?.iter().map(length).collect::<Option<Vec<_>>>()?;
    (v["schema"] == 1 && v["source"] == "manual").then_some(())?;
    Some(json!({ "schema": 1, "metres_per_unit": above(&v["metres_per_unit"])?, "source": "manual", "uncertainty_pct": off, "lengths": lengths }))
}

/// What the viewer makes of a file, by its ending.
fn kind(p: &Path) -> Option<&'static str> {
    let end = p.extension()?.to_str()?.to_ascii_lowercase();
    ["ply", "sog", "glb"].into_iter().find(|k| *k == end)
}

/// Serve `splat` (.ply or .sog) and open it in SuperSplat in the default browser.
pub fn open_in_supersplat(splat: &Path) -> Result<(), String> {
    let url = format!("{EDITOR}?load={}", serve_url(splat)?);
    loom_core::sys::open(url).map_err(|e| format!("cannot open the browser: {e}"))
}

/// Show splats (.ply, .sog) and meshes (.glb) in the app's own viewer page in the default browser. The first file is shown at
/// once, the others are listed on the page and loaded when ticked. Files of the same run fit together.
pub fn open_viewer(files: &[PathBuf]) -> Result<(), String> {
    loom_core::sys::open(view_url(files)?).map_err(|e| format!("cannot open the browser: {e}"))
}

/// The 127.0.0.1 URL SuperSplat can read `splat` from, from now on.
fn serve_url(splat: &Path) -> Result<String, String> {
    let srv = server()?;
    let i = number(&mut srv.chosen().supersplat, splat);
    Ok(format!("http://127.0.0.1:{}/{}/{i}/{}", srv.port, srv.supersplat, url_name(splat)))
}

/// The name in the URL: only its ending matters, SuperSplat and the engine tell the format by it.
fn url_name(p: &Path) -> &'static str {
    match kind(p) {
        Some("glb") => "mesh.glb",
        Some("sog") => "splat.sog",
        _ => "splat.ply",
    }
}

/// The number `file` is served under.
fn number(files: &mut Vec<PathBuf>, file: &Path) -> usize {
    files.iter().position(|f| f == file).unwrap_or_else(|| {
        files.push(file.to_path_buf());
        files.len() - 1
    })
}

/// The 127.0.0.1 URL of a viewer page with these files.
fn view_url(files: &[PathBuf]) -> Result<String, String> {
    if files.is_empty() {
        return Err("no file to show".into());
    }
    for f in files {
        if kind(f).is_none() {
            return Err(format!("the viewer shows .ply, .sog and .glb files, not {}", f.display()));
        }
        if !f.is_file() {
            return Err(format!("no such file: {}", f.display()));
        }
    }
    let srv = server()?;
    let mut c = srv.chosen();
    let view: Vec<usize> = files.iter().map(|f| number(&mut c.files, f)).collect();
    let n = c.views.iter().position(|v| *v == view).unwrap_or_else(|| {
        c.views.push(view);
        c.views.len() - 1
    });
    Ok(format!("http://127.0.0.1:{}/{}/view/{n}/", srv.port, srv.token))
}

/// scene.json of a page with these files (and their numbers): what to list, how large to show each, where to start, how large
/// a unit of the reconstruction is shown (that of the first file's run) and what is known of its real size. Nothing here fails:
/// what cannot be read is left out, and the page says which file it cannot load, or that there is a scale.json it cannot read.
fn scene(numbered: &[(usize, PathBuf)], token: &str) -> String {
    let files: Vec<&PathBuf> = numbered.iter().map(|(_, f)| f).collect();
    // everything is shown at the size of the mesh, or without one of the first file
    let sizes: Vec<f64> = files.iter().map(|f| size(f, 0)).collect();
    let shown = files.iter().position(|f| kind(f) == Some("glb")).unwrap_or(0);
    let (shown, mesh) = (sizes[shown], kind(files[shown]) == Some("glb"));
    // a .sog from elsewhere next to a mesh: nothing says how large it is, most likely as large as the mesh
    let from: Vec<PathBuf> = files.iter().filter_map(|f| source(f)).map(loom_core::util::resolve).collect();
    let unknown = |f: &Path| mesh && kind(f) == Some("sog") && run_of(f).is_none() && !from.contains(&loom_core::util::resolve(f));
    let (seen_from, at) = files.iter().map(|f| cameras(f, 0)).find(|c| !c.0.is_empty()).unwrap_or((vec![], 1.0));
    let runs: Vec<_> = files.iter().map(|f| run_of(f)).collect();
    let one_run = runs.iter().all(|r| *r == runs[0]);
    let list: Vec<_> = numbered
        .iter()
        .zip(&sizes)
        .map(|((i, f), size)| {
            // the step's folder tells two splats of a run apart, the run's name those of two runs
            let folders = if !one_run && run_of(f).is_some() { 3 } else { 2 };
            let name: Vec<_> = f.iter().rev().take(folders).map(|x| x.to_string_lossy()).collect();
            json!({
                "name": name.into_iter().rev().collect::<Vec<_>>().join("/"),
                "kind": kind(f),
                "url": format!("/{token}/{i}/{}", url_name(f)),
                "mb": f.metadata().map(|m| m.len() as f64 / 1e6).unwrap_or(0.0),
                "scale": if unknown(f) { 1.0 } else { shown / size },
            })
        })
        .collect();
    let run = run_of(files[0]);
    let at_run = run.map(|r| r.join("scale.json"));
    let kept = at_run.as_deref().and_then(|p| real_size(&read_json(p)));
    let damaged = kept.is_none() && at_run.is_some_and(|p| p.symlink_metadata().is_ok());
    json!({
        "files": list, "scale": shown / at, "cameras": seen_from, "unit": shown / unit(files[0], 0),
        "run": run.is_some(), "real": kept, "damaged": damaged,
    })
    .to_string()
}

/// The folder and run.json of the run that made `file`.
fn run_of(file: &Path) -> Option<&Path> {
    file.ancestors().skip(1).take(3).find(|d| d.join("run.json").is_file())
}

fn read_json(p: &Path) -> serde_json::Value {
    std::fs::read_to_string(p).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

/// Where a file named in the run.json of `run` is now.
fn there(run: &Path, old: &str) -> Option<PathBuf> {
    let root = loom_core::util::find_root(run);
    let p = root.as_deref().map_or_else(|| PathBuf::from(old), |r| r.join(old)); // an absolute path stays as it is
    if p.exists() {
        return Some(p);
    }
    loom_core::runs::moved(&root?, old).filter(|(_, sure)| *sure).map(|(p, _)| p)
}

/// The splat or mesh the run that made `file` was given to convert, if it is still there.
pub fn source(file: &Path) -> Option<PathBuf> {
    let run = run_of(file)?;
    let inputs = loom_core::manifest::Pipeline::load(&run.join("pipeline.toml")).ok()?.inputs;
    let rec = read_json(&run.join("run.json"));
    let mut given = inputs.iter().filter(|(_, i)| matches!(i.kind.as_str(), "splat_ply" | "splat_sog" | "mesh_glb"));
    given.find_map(|(name, _)| there(run, rec["inputs"][name.as_str()].as_str()?).filter(|p| p.is_file() && kind(p).is_some()))
}

/// conversions of conversions are followed this far
const FAR: u32 = 8;

/// How much larger `file` is than the trained splat it comes from: a mesh may have been scaled to the real size, and the .sog
/// made with it. What is converted from a file is as large as that file, times the scale of its own mesh.
fn size(file: &Path, depth: u32) -> f64 {
    own_scale(file) * unit(file, depth)
}

/// How large a unit of the run that made `file` is, in the same measure: its .ply has this size, whatever its mesh was scaled by.
fn unit(file: &Path, depth: u32) -> f64 {
    source(file).filter(|_| depth < FAR).map_or(1.0, |s| size(&s, depth + 1))
}

/// How much larger `file` is than the .ply of its run.
fn own_scale(file: &Path) -> f64 {
    match kind(file) {
        Some("glb") => mesh_scale(&file.with_file_name("mesh.json")),
        Some("sog") => run_of(file).map_or(1.0, |run| sog_scale(file, run)),
        _ => 1.0,
    }
}

/// The scale a run gave its .sog: that of its mesh, if it made one.
fn sog_scale(sog: &Path, run: &Path) -> f64 {
    let rec = read_json(&run.join("run.json"));
    let nodes = || rec["nodes"].as_array().into_iter().flatten().filter(|n| n["state"] != "disabled");
    let made_by = nodes().find(|n| n["out"].as_str().is_some_and(|o| sog.starts_with(run.join(o))));
    let in_run = || nodes().filter_map(|n| n["out"].as_str()).map(|o| run.join(o).join("mesh.json")).find(|p| p.is_file());
    let mesh = match made_by.and_then(|n| n["inputs"].as_object()) {
        // the recorded path is an old one when the run's folder was renamed
        Some(given) => given.get("size").and_then(|p| p.as_str()).and_then(|p| there(run, p).or_else(in_run)),
        // files of an earlier run are used: their inputs are not in the record
        None => in_run(),
    };
    mesh.map_or(1.0, |p| mesh_scale(&p))
}

/// How much larger a mesh is than the splat it was made from, from its mesh.json; 1 without.
fn mesh_scale(place: &Path) -> f64 {
    read_json(place)["splat_to_mesh"]["scale"].as_f64().filter(|s| s.is_finite() && *s > 0.0).unwrap_or(1.0)
}

/// Where the pictures of the run that made `file` were taken: position and direction of up to 60 cameras, and the size (as in
/// `size`) of the scene they stand in. The page starts at one of them, because a splat looks right only from about there. A
/// conversion has the cameras it was given, or else those of the run its source came from. Empty when nothing is found.
fn cameras(file: &Path, depth: u32) -> (Vec<[f64; 6]>, f64) {
    let Some(run) = run_of(file) else { return (vec![], 1.0) };
    let rec = read_json(&run.join("run.json"));
    // the dataset used last is in the frame of the splat (steps before it may turn the scene upright)
    let mut sets = vec![];
    let named = |v: &serde_json::Value| v.as_object().into_iter().flatten().filter_map(|(_, v)| there(run, v.as_str()?)).collect::<Vec<_>>();
    for n in rec["nodes"].as_array().into_iter().flatten().rev().filter(|n| n["state"] != "disabled") {
        sets.extend(named(&n["inputs"]));
        sets.extend(n["out"].as_str().into_iter().flat_map(|o| ["train", "dataset"].map(|d| run.join(o).join(d))));
    }
    sets.extend(named(&rec["inputs"]));
    let all = sets.iter().map(|d| poses(&d.join("sparse/0"))).find(|c| !c.is_empty()).unwrap_or_default();
    let from = source(file).filter(|_| depth < FAR);
    if all.is_empty() {
        return from.map_or((vec![], 1.0), |s| cameras(&s, depth + 1));
    }
    let every = all.len().div_ceil(60).max(1);
    (all.into_iter().step_by(every).collect(), from.map_or(1.0, |s| size(&s, depth + 1)))
}

/// The cameras of a COLMAP model: images.bin or images.txt.
fn poses(model: &Path) -> Vec<[f64; 6]> {
    if let Ok(f) = std::fs::File::open(model.join("images.bin")) {
        return poses_bin(BufReader::new(f)).unwrap_or_default();
    }
    let Ok(f) = std::fs::File::open(model.join("images.txt")) else { return vec![] };
    // two lines per picture: id, turn (w x y z), shift, camera, name; then its points
    let lines = BufReader::new(f).lines().map_while(Result::ok).filter(|l| !l.starts_with('#'));
    let numbers = |l: String| l.split_whitespace().skip(1).take(7).map_while(|x| x.parse().ok()).collect::<Vec<f64>>();
    lines.step_by(2).filter_map(|l| pose(&numbers(l))).collect()
}

fn poses_bin(mut r: BufReader<std::fs::File>) -> std::io::Result<Vec<[f64; 6]>> {
    fn take<const N: usize>(r: &mut impl Read) -> std::io::Result<[u8; N]> {
        let mut b = [0; N];
        r.read_exact(&mut b).map(|_| b)
    }
    let mut out = vec![];
    for _ in 0..u64::from_le_bytes(take(&mut r)?) {
        take::<4>(&mut r)?; // id
        let v = take::<56>(&mut r)?;
        out.extend(pose(&v.chunks(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect::<Vec<_>>()));
        take::<4>(&mut r)?; // camera
        r.read_until(0, &mut vec![])?; // name
        let points = u64::from_le_bytes(take(&mut r)?);
        r.seek_relative(points.saturating_mul(24).min(i64::MAX as u64) as i64)?;
    }
    Ok(out)
}

/// COLMAP's turn and shift (world to camera) as position and direction of the camera.
fn pose(v: &[f64]) -> Option<[f64; 6]> {
    let &[w, x, y, z, tx, ty, tz] = v else { return None };
    let n = (w * w + x * x + y * y + z * z).sqrt();
    let (w, x, y, z) = (w / n, x / n, y / n, z / n);
    let r = [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ];
    let at = |k: usize| -(r[0][k] * tx + r[1][k] * ty + r[2][k] * tz);
    let p = [at(0), at(1), at(2), r[2][0], r[2][1], r[2][2]];
    p.iter().all(|x| x.is_finite()).then_some(p)
}

#[cfg(not(windows))]
fn uri_path(p: &Path) -> String {
    let mut out = String::new();
    for b in p.to_string_lossy().bytes() {
        if b.is_ascii_alphanumeric() || b"/-_.~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// Open the folder holding `file` in the file manager, with the file selected where supported.
pub fn show_in_folder(file: &Path) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let _ = std::process::Command::new("explorer").raw_arg(format!("/select,\"{}\"", file.display())).spawn();
    }
    #[cfg(not(windows))]
    show_in_folder_dbus(file);
}

#[cfg(not(windows))]
fn show_in_folder_dbus(file: &Path) {
    let dbus = std::process::Command::new("dbus-send")
        .args(["--session", "--print-reply", "--dest=org.freedesktop.FileManager1", "/org/freedesktop/FileManager1", "org.freedesktop.FileManager1.ShowItems"])
        .arg(format!("array:string:file://{}", uri_path(file)))
        .arg("string:")
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    if !dbus {
        if let Some(d) = file.parent() {
            let _ = loom_core::sys::open(d);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(url: &str, method: &str) -> String {
        let host = url.trim_start_matches("http://").split('/').next().unwrap();
        ask(url, method, &format!("Host: {host}\r\n"))
    }

    fn ask(url: &str, method: &str, host_lines: &str) -> String {
        let (host, path) = url.trim_start_matches("http://").split_once('/').unwrap();
        let mut c = TcpStream::connect(host).unwrap();
        write!(c, "{method} /{path} HTTP/1.1\r\n{host_lines}Origin: https://superspl.at\r\n\r\n").unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn serves_only_the_chosen_file_with_cors() {
        let dir = std::env::temp_dir().join(format!("loom-viewer-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("splat.ply");
        std::fs::write(&f, b"ply\nformat binary_little_endian 1.0\nend_header\n").unwrap();
        let url = serve_url(&f).unwrap();
        assert_eq!(serve_url(&f).unwrap(), url, "same file, same URL");
        let r = get(&url, "GET");
        assert!(r.starts_with("HTTP/1.1 200"), "{r}");
        assert!(r.contains("Access-Control-Allow-Origin: *") && r.contains("Access-Control-Allow-Private-Network: true"));
        assert!(r.ends_with("ply\nformat binary_little_endian 1.0\nend_header\n"));
        assert!(get(&url, "OPTIONS").starts_with("HTTP/1.1 204"));
        let tok = url.rsplitn(3, '/').nth(2).unwrap(); // http://127.0.0.1:<port>/<token>
        let base = tok.rsplit_once('/').unwrap().0; // http://127.0.0.1:<port>
        assert_eq!(tok.len() - base.len(), 33, "token is 32 hex chars");
        for bad in ["0/splat.ply", "00000000000000000000000000000000/0/splat.ply", "../etc/passwd", ""] {
            assert!(get(&format!("{base}/{bad}"), "GET").starts_with("HTTP/1.1 404"), "{bad}");
        }
        for bad in ["99/splat.ply", "x/splat.ply"] {
            assert!(get(&format!("{tok}/{bad}"), "GET").starts_with("HTTP/1.1 404"), "{bad}");
        }
        assert!(serve_url(&dir.join("a.sog")).unwrap().ends_with("/splat.sog"), "SuperSplat goes by the ending");
        std::fs::remove_file(&f).unwrap();
        assert!(get(&url, "GET").starts_with("HTTP/1.1 404"), "deleted meanwhile");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn viewer_page() {
        let dir = std::env::temp_dir().join(format!("loom-viewer-page-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let files = ["<b>.ply", "splat.SOG", "mesh.glb"].map(|n| dir.join(if cfg!(windows) { n.replace(['<', '>'], "_") } else { n.into() }));
        for f in &files {
            std::fs::write(f, b"content").unwrap();
        }
        std::fs::write(dir.join("mesh.json"), r#"{"splat_to_mesh": {"scale": 2.5}}"#).unwrap();
        let url = view_url(&files).unwrap();
        assert_eq!(view_url(&files).unwrap(), url, "same files, same page");
        assert_ne!(view_url(&files[..1]).unwrap(), url);

        let r = get(&url, "GET");
        assert!(r.starts_with("HTTP/1.1 200") && r.contains("Content-Type: text/html"), "{r}");
        assert!(r.contains("Content-Security-Policy: default-src 'none'; script-src 'self';") && r.contains("frame-ancestors 'none'"));
        assert!(!r.contains("Access-Control") && !r.contains("<b>"));

        // everything the page asks for is there, with the right type
        let tok = url.split("/view/").next().unwrap();
        let page = std::str::from_utf8(PAGE).unwrap();
        for at in page.split('"').filter(|x| x.contains("page/")) {
            assert!(at.strip_prefix("../../page/").is_some_and(|n| ASSETS.iter().any(|a| a.0 == n)), "{at}");
        }
        for (name, kind, body) in ASSETS {
            assert!(page.contains(name) || std::str::from_utf8(ASSETS[0].2).unwrap().contains(name), "{name} is not used");
            let r = get(&format!("{tok}/page/{name}"), "GET");
            assert!(r.starts_with("HTTP/1.1 200") && r.contains(&format!("Content-Type: {kind}\r\n")), "{name}");
            assert!(r.contains(&format!("Content-Length: {}\r\n", body.len())) && r.as_bytes().ends_with(body), "{name}");
            assert!(!r.split("\r\n\r\n").next().unwrap().contains("Access-Control"), "{name}");
        }

        let r = get(&format!("{url}scene.json"), "GET");
        assert!(r.contains("Content-Type: application/json"));
        let scene: serde_json::Value = serde_json::from_str(r.split_once("\r\n\r\n").unwrap().1).unwrap();
        let list = scene["files"].as_array().unwrap();
        let col = |k: &str| list.iter().map(|f| f[k].clone()).collect::<Vec<_>>();
        assert_eq!(col("kind"), ["ply", "sog", "glb"]);
        assert_eq!(col("scale"), [2.5, 1.0, 1.0], "only the .ply still needs the scale of the mesh");
        assert_eq!((&scene["unit"], &scene["run"], &scene["real"]), (&json!(2.5), &json!(false), &json!(null)));
        assert_eq!(scene["cameras"], json!([]), "not from a run");
        let host = tok.rsplit_once('/').unwrap().0;
        for (f, kind) in list.iter().zip(["application/octet-stream", "application/octet-stream", "model/gltf-binary"]) {
            let at = format!("{host}{}", f["url"].as_str().unwrap());
            let r = get(&at, "GET");
            assert!(r.starts_with("HTTP/1.1 200") && r.ends_with("\r\n\r\ncontent") && r.contains(&format!("Content-Type: {kind}\r\n")), "{r}");
            assert!(!r.contains("Access-Control"), "not opened in SuperSplat: other pages may not read it");
            let r = get(&at, "HEAD");
            assert!(r.contains("Content-Length: 7\r\n") && r.ends_with("\r\n\r\n"), "{r}");
            assert!(get(&at, "OPTIONS").starts_with("HTTP/1.1 404") && get(&at, "POST").starts_with("HTTP/1.1 404"));
        }

        let other = "0".repeat(32);
        for bad in [format!("{host}/{other}/view/0/"), format!("{host}/{other}/page/viewer.js"), format!("{host}/view/0/")] {
            assert!(get(&bad, "GET").starts_with("HTTP/1.1 404"), "{bad}");
        }
        for bad in
            ["view/99/", "view/99/scene.json", "view/0/viewer.js", "view/0", "page/", "page/index.html", "page/../0/x", "page/..%2f..%2fCargo.toml", "", "0"]
        {
            assert!(get(&format!("{tok}/{bad}"), "GET").starts_with("HTTP/1.1 404"), "{bad}");
        }

        assert!(view_url(&[]).is_err() && view_url(&[dir.join("mesh.json")]).is_err() && view_url(&[dir.join("no.ply")]).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn supersplat_and_other_names_get_nothing_of_the_viewer() {
        let dir = std::env::temp_dir().join(format!("loom-viewer-token-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (f, mesh) = (dir.join("splat.ply"), dir.join("mesh.glb"));
        std::fs::write(&f, b"content").unwrap();
        std::fs::write(&mesh, b"content").unwrap();
        let (view, link) = (view_url(&[f.clone(), mesh]).unwrap(), serve_url(&f).unwrap());
        let srv = server().unwrap();
        let base = format!("http://127.0.0.1:{}", srv.port);
        assert!(srv.token != srv.supersplat && !link.contains(&srv.token) && !view.contains(&srv.supersplat));

        // the token of the link opens no page, and of the files only those opened in SuperSplat
        let n = view.trim_end_matches('/').rsplit('/').next().unwrap();
        for p in [format!("view/{n}/"), format!("view/{n}/scene.json"), "page/viewer.js".into(), "9999/mesh.glb".into()] {
            assert!(get(&format!("{base}/{}/{p}", srv.supersplat), "GET").starts_with("HTTP/1.1 404"), "{p}");
        }
        let shared = srv.chosen().supersplat.len();
        for i in 0..shared {
            assert!(!get(&format!("{base}/{}/{i}/mesh.glb", srv.supersplat), "HEAD").contains("gltf"), "the mesh was not opened there");
        }
        // and the viewer's own link to the same file stays closed to other pages
        let i = srv.chosen().files.iter().position(|x| *x == f).unwrap();
        let own = format!("{base}/{}/{i}/splat.ply", srv.token);
        let r = get(&own, "GET");
        assert!(r.starts_with("HTTP/1.1 200") && !r.contains("Access-Control"), "{r}");
        assert!(get(&own, "OPTIONS").starts_with("HTTP/1.1 404"));

        // only the address itself, not a name that points to it
        let port = srv.port;
        for url in [&view, &link, &own] {
            assert!(ask(url, "GET", &format!("hOST:127.0.0.1:{port}\r\n")).starts_with("HTTP/1.1 200"), "header names have no case");
            for bad in [
                String::new(),
                "Host: 127.0.0.1\r\n".into(),
                format!("Host: evil.example:{port}\r\n"),
                format!("Host: localhost:{port}\r\n"),
                format!("Host: 127.0.0.1:{port}.evil.example\r\n"),
                format!("Host: 127.0.0.1:{port}\r\nHost: evil.example:{port}\r\n"),
            ] {
                for method in ["GET", "OPTIONS"] {
                    let r = ask(url, method, &bad);
                    assert!(r.starts_with("HTTP/1.1 403") && !r.contains("Access-Control") && r.ends_with("\r\n\r\n"), "{bad:?}: {r}");
                }
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cameras_of_a_run() {
        let run = std::env::temp_dir().join(format!("loom-viewer-cameras-test-{}", std::process::id()));
        let model = run.join("split/train/sparse/0");
        std::fs::create_dir_all(&model).unwrap();
        std::fs::create_dir_all(run.join("train")).unwrap();
        let splat = run.join("train/splat.ply");
        assert!(cameras(&splat, 0).0.is_empty());
        std::fs::write(run.join("run.json"), r#"{"nodes": [{"out": "split", "state": "ok"}, {"out": "train", "state": "ok"}]}"#).unwrap();
        // the first looks along z from (-1, -2, -3), the second is turned by a quarter about y
        std::fs::write(model.join("images.txt"), "# text\n1 1 0 0 0 1 2 3 1 a b.jpg\n\n2 1 0 1 0 0 0 5 1 c.jpg\n1.5 2.5 -1\n").unwrap();
        let near = |c: Vec<[f64; 6]>| {
            let want = [[-1.0, -2.0, -3.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, -1.0, 0.0, 0.0]];
            assert!(c.len() == 2 && c.iter().flatten().zip(want.iter().flatten()).all(|(a, b)| (a - b).abs() < 1e-9), "{c:?}");
        };
        near(cameras(&splat, 0).0);
        let mut b = 2u64.to_le_bytes().to_vec();
        for (id, v) in [(1u32, [1.0f64, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0]), (2, [1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 5.0])] {
            b.extend(id.to_le_bytes());
            b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
            b.extend(1u32.to_le_bytes());
            b.extend(b"a b.jpg\0");
            b.extend(2u64.to_le_bytes());
            b.extend([7; 48]);
        }
        std::fs::write(model.join("images.bin"), &b).unwrap();
        near(cameras(&splat, 0).0);
        std::fs::write(model.join("images.bin"), &b[..90]).unwrap();
        assert!(cameras(&splat, 0).0.is_empty(), "a damaged file is no camera and no crash");
        std::fs::remove_dir_all(&run).unwrap();
    }

    #[test]
    fn a_conversion_fits_its_source() {
        let root = std::env::temp_dir().join(format!("loom-viewer-convert-test-{}", std::process::id()));
        let root = {
            std::fs::create_dir_all(root.join("modules")).and_then(|_| std::fs::create_dir_all(root.join("pipelines"))).unwrap();
            loom_core::util::resolve(root)
        };
        let write = |p: &str, text: String| {
            let p = root.join(p);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, text).unwrap();
        };
        let place = |run: &str, scale: f64| write(&format!("data/out/{run}/mesh/mesh.json"), json!({"splat_to_mesh": {"scale": scale}}).to_string());
        let poses = "1 1 0 0 0 1 2 3 1 a.jpg\n\n";
        // a run that trained, with a mesh and a .sog of the real size
        write("data/out/a/split/train/sparse/0/images.txt", poses.into());
        write("data/out/a/run.json", r#"{"nodes": [{"out": "split"}, {"out": "train"}, {"out": "mesh"}, {"out": "sog"}]}"#.into());
        place("a", 5.0);
        // and conversions: name, type of the input, the input, steps
        let convert = |run: &str, ty: &str, input: &str, nodes: serde_json::Value| {
            write(
                &format!("data/out/{run}/pipeline.toml"),
                format!("name = \"c\"\n[inputs]\ncameras = {{ type = \"colmap_dataset\", optional = true }}\nit = {{ type = \"{ty}\" }}\n"),
            );
            write(&format!("data/out/{run}/run.json"), json!({"inputs": {"it": input}, "nodes": nodes}).to_string());
        };
        let steps = json!([{"out": "splat"}, {"out": "mesh"}, {"out": "sog"}]);
        let at = |p: &str| root.join("data/out").join(p);
        let full = |p: &str| at(p).to_string_lossy().into_owned();
        convert("ply", "splat_ply", &full("a/train/splat.ply"), steps.clone());
        place("ply", 3.0);
        convert("alone", "splat_ply", "data/out/a/train/splat.ply", json!([{"out": "sog", "inputs": {"splat": "x"}}])); // relative, and no mesh
        convert("sog", "splat_sog", &full("a/sog/splat.sog"), steps.clone());
        place("sog", 2.0);
        convert("glb", "mesh_glb", &full("a/mesh/mesh.glb"), json!([{"out": "splat"}, {"out": "sog"}]));
        convert("again", "splat_ply", &full("glb/splat/splat.ply"), steps);
        place("again", 0.5);
        convert("cloud", "point_cloud", &full("a/train/splat.ply"), json!([]));
        convert("other", "splat_sog", "/nowhere/x.sog", json!([]));
        // a run whose folder was renamed: the recorded paths are gone. "plain" was made without a mesh, whatever is there now
        let old = |given: serde_json::Value| json!({"nodes": [{"out": "train"}, {"out": "mesh"}, {"out": "sog", "inputs": given}]}).to_string();
        write("data/out/renamed/run.json", old(json!({"splat": "x", "size": full("before/mesh/mesh.json")})));
        write("data/out/plain/run.json", old(json!({"splat": "x"})));
        for run in ["renamed", "plain"] {
            place(run, 4.0);
            write(&format!("data/out/{run}/sog/splat.sog"), "x".into());
        }
        assert_eq!(size(&at("renamed/sog/splat.sog"), 0), 4.0);
        assert_eq!(size(&at("plain/sog/splat.sog"), 0), 1.0);
        let made =
            ["a/train/splat.ply", "a/mesh/mesh.glb", "a/sog/splat.sog", "ply/mesh/mesh.glb", "ply/sog/splat.sog", "alone/sog/splat.sog", "sog/splat/splat.ply"];
        for f in made.iter().chain(&["sog/mesh/mesh.glb", "glb/splat/splat.ply", "glb/sog/splat.sog", "again/mesh/mesh.glb"]) {
            write(&format!("data/out/{f}"), "x".into());
        }

        assert_eq!(source(&at("ply/mesh/mesh.glb")), Some(at("a/train/splat.ply")));
        assert_eq!(source(&at("alone/sog/splat.sog")), Some(at("a/train/splat.ply")), "relative to the folder of the app");
        for f in ["a/mesh/mesh.glb", "cloud/x.ply", "other/x.ply"] {
            assert_eq!(source(&at(f)), None, "{f}: no splat or mesh was converted, or it is gone");
        }

        // files shown together, and what each is scaled by; the last is for the cameras of run a
        for (files, want) in [
            // the last but one: how large a unit of the run of the first file is shown
            (vec!["a/train/splat.ply", "a/mesh/mesh.glb", "a/sog/splat.sog"], vec![5.0, 1.0, 1.0, 5.0, 5.0]),
            (vec!["ply/mesh/mesh.glb", "a/train/splat.ply", "ply/sog/splat.sog"], vec![1.0, 3.0, 1.0, 3.0, 3.0]),
            (vec!["alone/sog/splat.sog", "a/train/splat.ply"], vec![1.0, 1.0, 1.0, 1.0]),
            (vec!["sog/splat/splat.ply", "a/sog/splat.sog"], vec![1.0, 1.0, 1.0, 5.0]),
            (vec!["sog/splat/splat.ply", "a/sog/splat.sog", "sog/mesh/mesh.glb"], vec![2.0, 2.0, 1.0, 2.0, 10.0]),
            (vec!["glb/splat/splat.ply", "a/mesh/mesh.glb"], vec![1.0, 1.0, 1.0, 5.0]),
            (vec!["again/mesh/mesh.glb", "glb/splat/splat.ply"], vec![1.0, 0.5, 0.5, 2.5]),
        ] {
            let url = view_url(&files.iter().map(|f| at(f)).collect::<Vec<_>>()).unwrap();
            let r = get(&format!("{url}scene.json"), "GET");
            let scene: serde_json::Value = serde_json::from_str(r.split_once("\r\n\r\n").unwrap().1).unwrap();
            let list = scene["files"].as_array().unwrap();
            let got: Vec<f64> = list.iter().map(|f| &f["scale"]).chain([&scene["unit"], &scene["scale"]]).map(|x| x.as_f64().unwrap()).collect();
            assert!(got.len() == want.len() && got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-9), "{files:?}: {got:?}, not {want:?}");
            assert_eq!(scene["cameras"].as_array().unwrap().len(), 1, "{files:?}: the cameras of run a");
            assert_eq!(list[0]["name"], if files[1].starts_with("a/") && files[0].starts_with("a/") { files[0].split_once('/').unwrap().1 } else { files[0] });
        }

        // the dataset given to the conversion itself comes first
        write("data/in/set/sparse/0/images.txt", poses.repeat(2));
        let rec = json!({"inputs": {"it": full("a/sog/splat.sog"), "cameras": "data/in/set"}, "nodes": []}).to_string();
        write("data/out/sog/run.json", rec);
        let (c, size) = cameras(&at("sog/splat/splat.ply"), 0);
        assert_eq!((c.len(), size), (2, 5.0), "they stand in the scene of the source");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// a run with a splat and a mesh that is larger than it
    fn small_run(name: &str) -> PathBuf {
        let run = std::env::temp_dir().join(format!("loom-viewer-{name}-test-{}", std::process::id()));
        for (f, text) in [("run.json", "{}"), ("train/splat.ply", "x"), ("mesh/mesh.glb", "x"), ("mesh/mesh.json", r#"{"splat_to_mesh": {"scale": 2.5}}"#)] {
            std::fs::create_dir_all(run.join(f).parent().unwrap()).unwrap();
            std::fs::write(run.join(f), text).unwrap();
        }
        run
    }

    fn scene_of(view: &str) -> serde_json::Value {
        serde_json::from_str(get(&format!("{view}scene.json"), "GET").split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    const GOOD: &str = r#"{"schema":1,"metres_per_unit":2.5,"source":"manual","uncertainty_pct":null,"lengths":[{"a":[0,0,1],"b":[2,0,1],"metres":5}]}"#;

    /// A request with a body; `headers` come after Host.
    fn send(url: &str, method: &str, headers: &str, body: &[u8]) -> String {
        let (host, path) = url.trim_start_matches("http://").split_once('/').unwrap();
        let mut c = TcpStream::connect(host).unwrap();
        write!(c, "{method} /{path} HTTP/1.1\r\nHost: {host}\r\n{headers}\r\n").unwrap();
        c.write_all(body).unwrap();
        c.shutdown(Shutdown::Write).unwrap();
        let mut out = String::new();
        c.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn the_scale_is_kept_with_the_run() {
        let run = small_run("scale");
        let (splat, mesh, at) = (run.join("train/splat.ply"), run.join("mesh/mesh.glb"), run.join("scale.json"));
        let view = view_url(&[splat.clone(), mesh.clone()]).unwrap();
        let own = format!("Origin: {}\r\nContent-Type: application/json\r\n", view.split_at(view[7..].find('/').unwrap() + 7).0);
        let put = |view: &str, body: &str| send(&format!("{view}scale.json"), "PUT", &format!("{own}Content-Length: {}\r\n", body.len()), body.as_bytes());
        let scene = scene_of(&view);
        assert_eq!((&scene["unit"], &scene["run"], &scene["real"]), (&json!(2.5), &json!(true), &json!(null)));

        let r = put(&view, &GOOD.replace("\"schema\"", "\"more\":\"<b>\",\"schema\""));
        assert!(r.starts_with("HTTP/1.1 204") && !r.contains("Access-Control"), "{r}");
        let want = json!({"schema": 1, "metres_per_unit": 2.5, "source": "manual", "uncertainty_pct": null,
            "lengths": [{"a": [0.0, 0.0, 1.0], "b": [2.0, 0.0, 1.0], "metres": 5.0}]});
        assert_eq!(read_json(&at), want, "only what is known is written");
        assert_eq!(scene_of(&view)["real"], want);
        // the same for a page that shows the mesh first: the unit is that of the .ply, whatever the mesh was scaled by
        let other = view_url(&[mesh, splat]).unwrap();
        assert_eq!((&scene_of(&other)["unit"], &scene_of(&other)["real"]), (&json!(2.5), &want));
        assert!(put(&other, &GOOD.replace("null", "1.5").replace("2.5", "3")).starts_with("HTTP/1.1 204"));
        assert_eq!((&read_json(&at)["metres_per_unit"], &read_json(&at)["uncertainty_pct"]), (&json!(3.0), &json!(1.5)));

        assert_eq!(scene_of(&view)["damaged"], json!(false));
        std::fs::write(&at, "{}").unwrap();
        assert_eq!((&scene_of(&view)["real"], &scene_of(&view)["damaged"]), (&json!(null), &json!(true)), "the page says so");
        assert!(put(&view, GOOD).starts_with("HTTP/1.1 204"), "and may replace it");
        assert_eq!((&scene_of(&view)["real"], &scene_of(&view)["damaged"]), (&want, &json!(false)));
        // links prepared in the folder are not followed, and a failed write leaves nothing behind
        #[cfg(unix)]
        {
            let other = run.join("train/other");
            std::fs::write(&other, "mine").unwrap();
            std::fs::remove_file(&at).unwrap();
            for link in ["scale.json", "scale.json.tmp"] {
                std::os::unix::fs::symlink(&other, run.join(link)).unwrap();
            }
            assert!(put(&view, GOOD).starts_with("HTTP/1.1 204"));
            assert_eq!((read_json(&at), std::fs::read_to_string(&other).unwrap()), (want.clone(), "mine".into()));
            assert!(at.symlink_metadata().unwrap().is_file());
            std::fs::remove_file(run.join("scale.json.tmp")).unwrap();
        }
        std::fs::remove_file(&at).unwrap();
        std::fs::create_dir(&at).unwrap();
        assert!(put(&view, GOOD).starts_with("HTTP/1.1 500"));
        std::fs::remove_dir(&at).unwrap();
        assert_eq!(std::fs::read_dir(&run).unwrap().count(), 3, "nothing is left behind");
        assert!(put(&view, GOOD).starts_with("HTTP/1.1 204"));
        for _ in 0..2 {
            assert!(send(&format!("{view}scale.json"), "DELETE", &own, b"").starts_with("HTTP/1.1 204"), "also when it is gone");
            assert!(!at.exists());
        }
        assert_eq!(std::fs::read_dir(&run).unwrap().count(), 3, "nothing is left behind");
        std::fs::remove_dir_all(&run).unwrap();
    }

    #[test]
    fn other_writes_are_refused() {
        let run = small_run("refused");
        let (splat, at) = (run.join("train/splat.ply"), run.join("scale.json"));
        let view = view_url(std::slice::from_ref(&splat)).unwrap();
        serve_url(&splat).unwrap();
        let srv = server().unwrap();
        let (base, n) = (format!("http://127.0.0.1:{}", srv.port), view.trim_end_matches('/').rsplit('/').next().unwrap());
        let (url, origin) = (format!("{view}scale.json"), format!("Origin: {base}\r\n"));
        let json = "Content-Type: application/json\r\n";
        let long = format!("Content-Length: {}\r\n", GOOD.len());
        let kept = "kept as it was";
        std::fs::write(&at, kept).unwrap();
        let refused = |r: String, status: &str, what: &str| {
            assert!(r.starts_with(&format!("HTTP/1.1 {status}")) && !r.contains("Access-Control"), "{what}: {r}");
            assert_eq!(std::fs::read_to_string(&at).unwrap(), kept, "{what}");
        };

        // from another page, or from nobody knows where
        for from in [
            String::new(),
            "Origin: null\r\n".into(),
            "Origin: https://superspl.at\r\n".into(),
            format!("Origin: http://localhost:{}\r\n", srv.port),
            format!("Origin: {base}.evil.example\r\n"),
            format!("{origin}Origin: https://evil.example\r\n"),
        ] {
            refused(send(&url, "PUT", &format!("{from}{json}{long}"), GOOD.as_bytes()), "403", &from);
            refused(send(&url, "DELETE", &from, b""), "403", &from);
        }
        for host in ["evil.example".to_string(), format!("localhost:{}", srv.port)] {
            refused(ask(&url, "PUT", &format!("Host: {host}\r\n{origin}{json}{long}")), "403", &host);
        }
        // with another token, for another page, under another name, in another way
        let all = format!("{origin}{json}{long}");
        let (own, link) = (&srv.token, &srv.supersplat);
        for to in [
            format!("{link}/view/{n}/scale.json"),
            format!("{}/view/{n}/scale.json", "0".repeat(32)),
            format!("{own}/view/9999/scale.json"),
            format!("{own}/view/x/scale.json"),
            format!("{own}/view/{n}/run.json"),
            format!("{own}/view/{n}/../scale.json"),
            format!("{own}/view/{n}/scene.json"),
            format!("{own}/view/{n}/"),
            format!("{own}/page/viewer.js"),
            format!("{own}/{}/splat.ply", srv.chosen().files.iter().position(|f| *f == splat).unwrap()),
        ] {
            refused(send(&format!("{base}/{to}"), "PUT", &all, b""), "404", &to); // answered before a body is looked at
            refused(send(&format!("{base}/{to}"), "DELETE", &all, b""), "404", &to);
        }
        // the name does not matter for a file opened in SuperSplat, but nothing is written there either
        for method in ["PUT", "DELETE"] {
            assert!(send(&format!("{base}/{link}/0/scale.json"), method, &all, b"").starts_with("HTTP/1.1 404"));
        }
        for method in ["POST", "PATCH", "OPTIONS", "GET", "put"] {
            refused(send(&url, method, &all, b""), "404", method);
        }
        // too much, of unknown length or kind
        refused(send(&url, "PUT", &format!("{origin}{json}Content-Length: {}\r\n", MOST + 1), &vec![b' '; MOST as usize + 1]), "413", "large");
        for bad in ["", "Content-Length: -1\r\n", "Transfer-Encoding: chunked\r\n", "Content-Length: 5\r\nContent-Length: 6\r\n"] {
            refused(send(&url, "PUT", &format!("{origin}{json}{bad}"), GOOD.as_bytes()), "411", bad);
        }
        for bad in ["", "Content-Type: text/plain\r\n"] {
            refused(send(&url, "PUT", &format!("{origin}{bad}{long}"), GOOD.as_bytes()), "415", bad);
        }
        let short = send(&url, "PUT", &format!("{origin}{json}Content-Length: {}\r\n", GOOD.len() + 1), GOOD.as_bytes());
        assert!(short.is_empty() && std::fs::read_to_string(&at).unwrap() == kept, "cut off: {short}");
        // wrong content
        for (a, b) in [
            ("{", "["),
            ("2.5", "0"),
            ("2.5", "-1"),
            ("2.5", "1e999"),
            ("2.5", "NaN"),
            ("2.5", "\"2.5\""),
            ("2.5", "null"),
            (":1,", ":2,"),
            ("manual", "gps"),
            ("null", "-1"),
            ("null", "\"x\""),
            ("\"uncertainty_pct\":null,", ""),
            ("[0,0,1]", "[0,0]"),
            ("[0,0,1]", "[0,0,null]"),
            ("[0,0,1]", "[2,0,1]"),
            ("\"metres\":5", "\"metres\":0"),
            ("\"metres\":5", "\"m\":5"),
            ("\"lengths\":[", "\"lengths\":[1,"),
            ("\"lengths\"", "\"length\""),
        ] {
            assert!(GOOD.contains(a), "{a}");
            let body = GOOD.replacen(a, b, 1);
            refused(send(&url, "PUT", &format!("{origin}{json}Content-Length: {}\r\n", body.len()), body.as_bytes()), "400", &body);
        }
        std::fs::remove_dir_all(&run).unwrap();

        // a file of no run: there is no place to keep it
        let dir = std::env::temp_dir().join(format!("loom-viewer-loose-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("splat.ply"), "x").unwrap();
        let view = view_url(&[dir.join("splat.ply")]).unwrap();
        assert_eq!(scene_of(&view)["run"], json!(false));
        assert!(send(&format!("{view}scale.json"), "PUT", &all, GOOD.as_bytes()).starts_with("HTTP/1.1 404"));
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn folder_kinds() {
        assert!(crate::pick::is_folder_kind("ros2bag") && crate::pick::is_folder_kind("model_dir") && crate::pick::is_folder_kind("image_set?"));
        assert!(!crate::pick::is_folder_kind("video") && !crate::pick::is_folder_kind("tum_trajectory"));
    }
}
