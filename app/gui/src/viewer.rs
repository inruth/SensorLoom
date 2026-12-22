//! "Open in SuperSplat": SuperSplat (https://superspl.at/editor) is a web viewer and editor for
//! 3DGS .ply files. It can load a file from a URL (`?load=`), so the app serves the chosen splat
//! from 127.0.0.1 on a random port, under a random token (so other web pages cannot guess the URL),
//! only that file and only to this machine, and opens the editor
//! in the default browser. Chrome may ask once to let the page reach this computer; if the
//! browser blocks it anyway, drag the .ply into the editor page instead.
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

pub const EDITOR: &str = "https://superspl.at/editor";

type Files = Arc<Mutex<Vec<PathBuf>>>;

struct Server {
    port: u16,
    token: String,
    files: Files,
}

/// 128 random bits as hex, from the system.
fn token() -> Result<String, String> {
    let mut b = [0u8; 16];
    loom_core::sys::random(&mut b).map_err(|e| e.to_string())?;
    Ok(b.iter().map(|x| format!("{x:02x}")).collect())
}

fn server() -> Result<&'static Server, String> {
    static S: OnceLock<Result<Server, String>> = OnceLock::new();
    S.get_or_init(|| {
        let l = TcpListener::bind("127.0.0.1:0").map_err(|e| format!("cannot serve the file: {e}"))?;
        let port = l.local_addr().map_err(|e| e.to_string())?.port();
        let files: Files = Arc::default();
        let token = token()?;
        let (f, t) = (files.clone(), token.clone());
        std::thread::spawn(move || {
            for s in l.incoming().flatten() {
                let (f, t) = (f.clone(), t.clone());
                std::thread::spawn(move || {
                    let _ = serve(s, &t, &f);
                });
            }
        });
        Ok(Server { port, token, files })
    })
    .as_ref()
    .map_err(Clone::clone)
}

fn serve(mut s: TcpStream, token: &str, files: &Files) -> std::io::Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut first = String::new();
    r.read_line(&mut first)?;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
    }
    let mut it = first.split_whitespace();
    let (method, path) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
    let cors = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Private-Network: true\r\n\
                Access-Control-Allow-Methods: GET, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\n";
    if method == "OPTIONS" {
        return write!(s, "HTTP/1.1 204 No Content\r\n{cors}Content-Length: 0\r\nConnection: close\r\n\r\n");
    }
    // /<token>/<n>/splat.ply, n = index into the files this app chose to serve
    let mut parts = path.trim_start_matches('/').split('/');
    let file =
        (parts.next() == Some(token)).then(|| parts.next()).flatten().and_then(|n| n.parse::<usize>().ok()).and_then(|i| files.lock().unwrap().get(i).cloned());
    let Some(file) = file.filter(|_| method == "GET" || method == "HEAD") else {
        return write!(s, "HTTP/1.1 404 Not Found\r\n{cors}Content-Length: 0\r\nConnection: close\r\n\r\n");
    };
    let mut f = std::fs::File::open(&file)?;
    let len = f.metadata()?.len();
    write!(s, "HTTP/1.1 200 OK\r\n{cors}Content-Type: application/octet-stream\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n")?;
    if method == "GET" {
        std::io::copy(&mut f, &mut s)?;
    }
    Ok(())
}

/// Serve `ply` and open it in SuperSplat in the default browser.
pub fn open_in_supersplat(ply: &Path) -> Result<(), String> {
    let url = format!("{EDITOR}?load={}", serve_url(ply)?);
    loom_core::sys::open(url).map_err(|e| format!("cannot open the browser: {e}"))
}

/// The 127.0.0.1 URL `ply` is served at from now on.
fn serve_url(ply: &Path) -> Result<String, String> {
    let srv = server()?;
    let i = {
        let mut v = srv.files.lock().unwrap();
        match v.iter().position(|p| p == ply) {
            Some(i) => i,
            None => {
                v.push(ply.to_path_buf());
                v.len() - 1
            }
        }
    };
    Ok(format!("http://127.0.0.1:{}/{}/{i}/splat.ply", srv.port, srv.token))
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
    use std::io::Read;

    fn get(url: &str, method: &str) -> String {
        let rest = url.trim_start_matches("http://");
        let (host, path) = rest.split_once('/').unwrap();
        let mut c = TcpStream::connect(host).unwrap();
        write!(c, "{method} /{path} HTTP/1.1\r\nHost: {host}\r\nOrigin: https://superspl.at\r\n\r\n").unwrap();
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
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn folder_kinds() {
        assert!(crate::pick::is_folder_kind("ros2bag") && crate::pick::is_folder_kind("model_dir") && crate::pick::is_folder_kind("image_set?"));
        assert!(!crate::pick::is_folder_kind("video") && !crate::pick::is_folder_kind("tum_trajectory"));
    }
}
