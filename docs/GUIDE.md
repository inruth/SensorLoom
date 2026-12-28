# Guide

Reference for the repository layout, how modules are chosen, and the command-line runners. For a
first run see the README's quick start; for writing modules see `MODULES.md`.

## Layout

```
sensorloom/
├── setup.sh                   asks what you need; gets missing tools (scripts/tools.sh), Python environments, the runner
├── bin/loom                    the runner (list / show / run / pipeline / status / doctor): runs loom-cli
├── app/                       Sensorloom Studio (Rust desktop app), loom-cli and loom-core (the runner)
├── config/
│   ├── runtimes.toml          Python runtimes that do not depend on CUDA (rig, system; ros for your own modules)
│   └── local.example.toml     copy to local.toml for machine-specific paths (git-ignored)
├── data/
│   ├── in/                    inputs: videos, bags, trajectories, maps (git-ignored)
│   └── out/<run>/<node>/      every node's outputs + log (git-ignored)
├── docs/MODULES.md            the module contract (manifest, env vars, data types, pipelines)
├── docs/RIGS.md               rig files: your own sensor rig without code
├── docs/templates/            starting point for a rig that needs its own code (fusion module + pipeline)
├── lib/                       shared helpers (COLMAP / PLY I/O, progress reporting, memory)
├── scripts/get-sample.sh      downloads the sample dataset into data/in/sample-tree
├── local/                     YOUR rigs, pipelines, presets, notes (git-ignored, see below)
├── rigs/examples/             example rig files (rig_to_splat)
├── rigs/sensors/              sensor models the New custom rig wizard offers (yours: local/sensors)
├── modules/
│   ├── fusion/rig/            any rig from a rig file: odometry, LiDAR map, posed views, calibration check
│   ├── platform/              cuda13 (NVIDIA GPU) or cpu, picked automatically  (pick one)
│   ├── profiles/              GPU profiles by memory, picked automatically      (pick one)
│   │                          8 GB (rtx4060), 12 GB (vram12), 16 GB (vram16), 24 GB+ (rtx4090)
│   ├── ingest/video/          any video -> frames (sharpest-of-N pick)          (pick one)
│   ├── dataset/upright/       stands every scene upright before training
│   ├── ingest/quest/          headset capture -> posed photos + depth point cloud
│   ├── ingest/ros2bag/        any ROS bag -> sensor inventory, frames, imu.csv (no ROS needed)
│   ├── sfm/colmap/            frames -> COLMAP dataset (masks undistorted too)
│   ├── dataset/holdout_split/ train / test split by capture moment             (any)
│   ├── dataset/people_masks/  cut people out of masks (Mask R-CNN)              (any)
│   ├── dataset/scene_masks/   leave out sky, people and vehicles (OneFormer)     (any)
│   ├── dataset/lidar_depth/   depth maps from a point cloud (LiDAR map)         (any)
│   ├── trainers/inria3dgs/    Inria 3DGS (vendored, CUDA 13 patched) + render   (pick one)
│   ├── trainers/3dgut/        NVIDIA 3DGUT (external 3dgrut checkout) + render, PLY export
│   ├── trainers/gsplat/       nerfstudio gsplat (pip): own trainer, + pose refinement, render
│   ├── slam/loop2d/           2D loop closure of any LiDAR trajectory (one floor) (any)
│   ├── optimize/lidar_floater_cleanup/   LiDAR free-space floater removal      (any)
│   ├── optimize/collision_mesh/          a surface for collisions, .glb        (any)
│   ├── optimize/sog_export/              a small copy for web pages, .sog      (any)
│   ├── optimize/sog_import/              .sog back to .ply                     (any)
│   ├── optimize/mesh_to_splat/           a .glb mesh as a splat                (any)
│   └── eval/                  masked PSNR / SSIM / LPIPS; off-path ghost score  (any)
├── pipelines/
│   ├── video_to_splat.toml       From "Video file"                      Setup "Generic"
│   ├── colmap_to_splat.toml      From "Photos with camera poses (COLMAP)" (e.g. the sample)
│   ├── rig_to_splat.toml         From "Sensor rig"                      any LiDAR + camera (+ IMU) rig
│   ├── rig_to_dataset.toml       From "Sensor rig", To "Dataset (train later)": stops before training
│   ├── rig_check.toml            the same, first 30 s, calibration check picture only (Rigs > New custom rig)
│   ├── quest_to_splat.toml       From a headset capture                 Setup "Headset poses and depth"
│   ├── ros2bag_to_splat.toml     From "Sensor rig"                      Setup "One camera, no LiDAR"
│   ├── convert_ply.toml         From "Splat (.ply)": web splat (.sog), mesh (.glb) or both, no training
│   ├── convert_sog.toml         From "Web splat (.sog)": .ply, and a mesh if wanted
│   ├── convert_glb.toml         From "Mesh (.glb)": .ply, and a web splat if wanted
│   └── presets/               camera-type param sets = more Setups of video_to_splat (GoPro, drone, phone)
└── vendor/gaussian-splatting/ Inria code, SIBR viewer removed, one CUDA 13 rasterizer copy
```

**Rule:** only rig files and `fusion/<rig>` modules may contain code or numbers for one
particular sensor rig or recording (topic names, extrinsics, IMU axis fixes, rig masks, view
yaws); `fusion/rig` itself reads them from the rig file. Everything else
must work on any input of its declared type.

## How selection works

| Category | Select | What choosing does |
|---|---|---|
| `platform` | one | `cuda13`: exports `CUDA_HOME`/`PATH`/`LD_LIBRARY_PATH`, and provides the cu130 venvs (`gs`, `grut`). `cpu`: no GPU, trains with gsplat. `auto` takes `cuda13` when `nvidia-smi` finds a GPU |
| `profiles` | one | overrides GPU-sensitive params of other modules (resolution, image device, densify). `auto` picks by GPU name, else by memory; only the selected profile file is read |
| `trainers` | one | fills every `slot = "trainers"` node (train **and** render) |
| `fusion` | one | fills `slot = "fusion"` nodes |
| `ingest`, `sfm` | one | fixed per pipeline today |
| `slam`, `dataset`, `optimize`, `eval` | many | optional nodes, `--enable <node>` |

Optimizations are standardized where possible: floater cleanup, the hold-out split and the
masked metrics are one module each for every trainer and profile (cleanup works on any
standard `.ply`; 3DGUT models are exported to one). What really differs per GPU (resolution,
image device, densify schedule) is expressed as profile overrides, not as copies of modules.
What differs per trainer (mask format, resolution handling, rendering) lives in that trainer's
own `prepare.py` / `render.py`.

## Usage

```bash
bin/loom doctor                                 # is this machine ready for each module?
~/venvs/3dgs/bin/python scripts/test_gpu.py     # try COLMAP and every trainer on this card; writes a report to send (5 to 10 min)
bin/loom list                                   # modules by category
bin/loom show trainers.inria3dgs --profile rtx4060   # params after the profile is applied
bin/loom run platform.cuda13 --out data/out/check    # toolkit + venv sanity check

# any video
bin/loom pipeline pipelines/video_to_splat.toml --input video=data/in/clip.mp4 --preset gopro-wide

# any ROS 2 bag (360 camera: cut into 4 pinhole views)
bin/loom pipeline pipelines/quest_to_splat.toml --input capture=data/in/my_capture.zip   # headset capture
bin/loom pipeline pipelines/ros2bag_to_splat.toml --input bag=data/in/my_bag \
    --set frames.equirect_views=4 --set sfm.camera_model=PINHOLE --select trainers=3dgut

# convert a splat or mesh you have, without training
bin/loom pipeline pipelines/convert_ply.toml --input splat=my.ply --enable mesh      # .sog and .glb; --disable sog: only the .glb
bin/loom pipeline pipelines/convert_sog.toml --input sog=my.sog                      # .ply
bin/loom pipeline pipelines/convert_glb.toml --input mesh_file=my.glb                # .ply

# a rig from its rig file: prepare now, train later or on another computer (docs/RIGS.md)
bin/loom pipeline pipelines/rig_to_dataset.toml --input bag=data/in/my_rig_bag --input rig=local/rigs/my_rig.toml --name my_scan

# your rig, with LiDAR depth supervision
bin/loom pipeline local/pipelines/myrig.toml --input bag=data/in/my_rig_bag --enable depth
```

Common flags: `--profile auto|rtx4060|vram12|vram16|rtx4090|vram32`, `--select <category>=<module>`,
`--set <node>.<param>=<value>`, `--preset <name>`, `--enable <optional node>`,
`--disable <node>` (one that is on by default), `--name <run>`, `--from <node>` (resume),
`--control quality=draft|standard|sharp`, `--control size=small|normal|large`, `--preview` (short training on small pictures),
`--fresh` (do not reuse steps an earlier run finished with the same settings), `--dry-run` (print wiring and params only).

Each run writes `data/out/<run>/run.json` (exact settings, git commit, node states) and each
step `<node>/<entry>.status.json` (state, stage, progress, metrics). `bin/loom status` shows the
newest run; Ctrl+C stops the running step cleanly. Details: `MODULES.md`, "Status, run
record, stopping".

## The app (Sensorloom Studio)

`app/` is the Rust desktop app (**Sensorloom Studio**) and the runner (`loom-core`, with `loom-cli` as its
command line, which `bin/loom` runs). The GitHub Releases have it prebuilt: download the tarball, unpack, run
`./setup.sh`, then `bin/loom-studio`. From source: `cd app && cargo build --release &&
./target/release/loom-studio`. See `app/README.md`.

**To** in New run lists what the run makes; **+** adds an output. With only a mesh or web splat chosen, the splat they
are made from is kept too. **From** also takes a splat, web splat or mesh, to convert it without training.

**Result** in New run has the simple choices: Quality and, where the trainer supports it, File size. **Quick
preview** trains only briefly on small pictures, to see whether a recording works before the long run. When it is
done, **Make the full version** in Runs starts the same settings with full training; the steps before training are
not done again, so keep the preview's folder.

**Memory**, above Start run, says whether the memory free now is enough: pictures at full size, smaller ones, or a run
that may stop, with how much more to free. It is worked out from a video or a COLMAP folder; for other
recordings only the free memory is shown. It looks again every few seconds, so close programs and watch it change.

When a run fails, **Runs** says what went wrong and what to try. **Try again** continues from the step that
failed. **Send report** shows the report (the step, its error lines, your system and graphics card), lets you
change it, and opens GitHub in your browser with it filled in; it is public once you submit it there.
Sensorloom sends nothing by itself. Paths and the names of recordings, runs and users are taken out where it
finds them, so read the report before you submit it. The code in the title (`SL-…`) is the same for the same
problem: **Was it reported before?** looks for it. If the app itself crashes, it offers the same at its next start.

## Sample results

The sample (`scripts/get-sample.sh`) trained with each trainer through `colmap_to_splat` with
the *score* option: 140 photos for training, 20 held out and compared with the render from the
same camera. 30,000 iterations, RTX 4060 Laptop GPU (8 GB), default `rtx4060` profile.

| Trainer | PSNR | SSIM | LPIPS | Time | Peak VRAM |
|---|---|---|---|---|---|
| Inria 3DGS | 21.67 | 0.629 | 0.346 | 37 min | 2.9 GB |
| 3DGUT | 21.91 | 0.625 | 0.347 | 31 min | 5.1 GB |
| gsplat | 21.20\* | 0.613 | 0.371 | 41 min | 4.8 GB |

Higher PSNR and SSIM are better, lower LPIPS is better. \*One held-out view looking almost
straight down rendered as plain sky (a large splat floating above the tree, in front of that
camera); without it gsplat scores 22.0.

To repeat (the app's *score* option is these three `--enable`s):

```bash
bin/loom pipeline pipelines/colmap_to_splat.toml --input dataset=data/in/sample-tree \
  --select trainers=gsplat --enable split --enable render --enable eval --name sample_gsplat
```

then compare `data/out/<run>/eval/summary.json`.
