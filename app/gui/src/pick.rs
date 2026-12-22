//! The desktop's own file and folder dialogs, through `zenity` (GNOME and most desktops) or
//! `kdialog` (KDE), on Windows through PowerShell, so the app needs no GUI toolkit of its own. The dialog runs on a thread and
//! the window keeps drawing while it is open.
use eframe::egui;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::OnceLock;

/// The dialog program found on PATH, if any.
pub fn tool() -> Option<&'static str> {
    static T: OnceLock<Option<&'static str>> = OnceLock::new();
    *T.get_or_init(|| {
        if cfg!(windows) {
            return Some("powershell");
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        ["zenity", "kdialog"].into_iter().find(|t| std::env::split_paths(&path).any(|d| d.join(t).is_file()))
    })
}

/// The Windows dialogs, through PowerShell; the path comes out as UTF-8.
const WIN_FILE: &str = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; \
    $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Title = $env:LOOM_PICK_TITLE; $d.InitialDirectory = $env:LOOM_PICK_DIR; \
    if ($d.ShowDialog() -eq 'OK') { $d.FileName }";
const WIN_FOLDER: &str = "[Console]::OutputEncoding = [Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; \
    $d = New-Object System.Windows.Forms.FolderBrowserDialog; $d.Description = $env:LOOM_PICK_TITLE; $d.SelectedPath = $env:LOOM_PICK_DIR; \
    if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }";

/// Input types that are folders; everything else is picked as a file.
pub fn is_folder_kind(kind: &str) -> bool {
    let k = kind.trim_end_matches('?');
    matches!(k, "ros2bag" | "colmap_dataset" | "image_set") || k.ends_with("_dir")
}

/// An open dialog for the input `key`.
pub struct Picking {
    pub key: String,
    rx: Receiver<Option<PathBuf>>,
}

impl Picking {
    /// `Some(Some(path))` when picked, `Some(None)` when cancelled, `None` while still open.
    pub fn poll(&self) -> Option<Option<PathBuf>> {
        match self.rx.try_recv() {
            Ok(v) => Some(v),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => Some(None),
        }
    }
}

pub fn start(ctx: &egui::Context, key: &str, folder: bool, title: &str, start_in: &Path) -> Option<Picking> {
    let tool = tool()?;
    let mut c = loom_core::sys::quiet(tool);
    let dir = format!("{}/", start_in.display());
    if tool == "powershell" {
        // title and folder go in as variables, so nothing in them is read as code
        c.args(["-NoProfile", "-STA", "-Command", if folder { WIN_FOLDER } else { WIN_FILE }]);
        c.env("LOOM_PICK_TITLE", title).env("LOOM_PICK_DIR", start_in);
    } else if tool == "zenity" {
        c.arg("--file-selection").arg(format!("--title={title}")).arg(format!("--filename={dir}"));
        if folder {
            c.arg("--directory");
        }
    } else {
        c.arg("--title").arg(title).arg(if folder { "--getexistingdirectory" } else { "--getopenfilename" }).arg(&dir);
    }
    let (tx, rx) = channel();
    let ctx = ctx.clone();
    std::thread::spawn(move || {
        let picked = c
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from);
        let _ = tx.send(picked);
        ctx.request_repaint();
    });
    Some(Picking { key: key.to_string(), rx })
}
