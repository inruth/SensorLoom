//! Cheap shape checks of external inputs against their data type (docs/MODULES.md
//! "Data types").

use std::io::Read;
use std::path::Path;

const VIDEO_EXT: &[&str] = &["mp4", "mov", "mkv", "avi", "m4v", "webm", "mts", "insv", "360"];
const IMAGE_EXT: &[&str] = &["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"];

fn head(p: &Path, n: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Ok(f) = std::fs::File::open(p) {
        let _ = f.take(n as u64).read_to_end(&mut buf);
    }
    buf
}

fn is_tum(p: &Path) -> bool {
    let txt = String::from_utf8_lossy(&head(p, 1 << 16)).into_owned();
    for line in txt.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() || t[0].starts_with('#') {
            continue;
        }
        return t.len() == 8 && t.iter().all(|x| x.parse::<f64>().map(|v| !v.is_nan()).unwrap_or(false));
    }
    false
}

/// `None` if `path` looks like `kind`, else what is wrong. Unknown types only need to exist.
pub fn check(kind: &str, path: &str) -> Option<String> {
    let p = std::path::PathBuf::from(crate::util::expand_user(path));
    if !p.exists() {
        return Some("not found".into());
    }
    let sfx = p.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    let ok = |b: bool, why: &str| if b { None } else { Some(why.to_string()) };
    match kind {
        "ros2bag" => {
            let has = p.is_dir()
                && (p.join("metadata.yaml").exists()
                    || std::fs::read_dir(&p)
                        .map(|rd| {
                            rd.flatten().any(|e| {
                                let n = e.file_name().to_string_lossy().into_owned();
                                n.ends_with(".mcap") || n.ends_with(".db3")
                            })
                        })
                        .unwrap_or(false));
            ok(has, "not a ros2bag (expected a rosbag2 folder with metadata.yaml or .mcap/.db3)")
        }
        "video" => ok(p.is_file() && VIDEO_EXT.contains(&sfx.as_str()), "not a video (expected one video file, e.g. .mp4)"),
        "point_cloud" | "splat_ply" => ok(p.is_file() && head(&p, 3) == b"ply", "not a .ply file"),
        "tum_trajectory" => ok(
            p.is_file() && !VIDEO_EXT.contains(&sfx.as_str()) && !IMAGE_EXT.contains(&sfx.as_str()) && sfx != "ply" && is_tum(&p),
            "not a TUM trajectory (expected text lines \"t x y z qx qy qz qw\")",
        ),
        "colmap_dataset" => {
            let sp = p.join("sparse/0");
            ok(
                p.join("images").is_dir() && (sp.join("cameras.bin").exists() || sp.join("cameras.txt").exists()),
                "not a colmap_dataset (expected images/ and sparse/0/cameras.bin|txt)",
            )
        }
        "image_set" => ok(p.join("images").is_dir(), "not an image_set (expected a folder with images/)"),
        "quest_capture" => ok(
            if p.is_dir() {
                p.join("hmd_poses.csv").is_file()
                    || std::fs::read_dir(&p).map(|rd| rd.flatten().any(|e| e.path().join("hmd_poses.csv").is_file())).unwrap_or(false)
            } else {
                sfx == "zip"
            },
            "not a Quest capture (expected its .zip, or the unpacked folder with hmd_poses.csv)",
        ),
        "image" => ok(p.is_file() && IMAGE_EXT.contains(&sfx.as_str()), "not an image file"),
        "json" => ok(p.is_file(), "not a file"),
        "rig_file" => ok(
            p.is_file() && sfx == "toml" && String::from_utf8_lossy(&head(&p, 1 << 16)).contains("[[sensor]]"),
            "not a rig file (expected a .toml file with [[sensor]] entries, see docs/RIGS.md)",
        ),
        _ => None,
    }
}
