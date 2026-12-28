# Module contract

Every step of the pipeline is a **module**: one folder under `modules/<category>/<name>/`
with a `module.toml` manifest and its scripts. The runner (`bin/loom`, which runs `loom-cli`)
and the desktop app only ever read `module.toml` files and run entry scripts; they never need
to know what is inside a module.

```
modules/
├── platform/   cuda13  cpu                 select: one     toolchain + Python runtimes built for it
├── profiles/   rtx4060 vram12 vram16 rtx4090 vram32 cpu  one  GPU profile (8/12/16/24/32 GB) or CPU; only the chosen one is loaded
├── ingest/     video  ros2bag  quest       select: one     raw input  -> image_set (quest: colmap_dataset)
├── slam/       loop2d                      select: many    ros2bag + LiDAR trajectory -> loop-closed trajectory
├── sfm/        colmap                      select: one     image_set  -> colmap_dataset
├── dataset/    holdout_split               select: many    colmap_dataset -> train / test
│               people_masks  scene_masks  lidar_depth      colmap_dataset (+ point_cloud) -> colmap_dataset
├── trainers/   inria3dgs  3dgut  gsplat    select: one     colmap_dataset -> splat_ply
├── optimize/   lidar_floater_cleanup       select: many    splat_ply -> splat_ply
│               collision_mesh                              splat_ply (+ colmap_dataset) -> mesh_glb
│               sog_export                                  splat_ply -> splat_sog
│               sog_import                                  splat_sog -> splat_ply
│               mesh_to_splat                               mesh_glb -> splat_ply
├── eval/       masked_metrics  fog         select: many    renders or splat + test set -> report
│               offpath                                     splat + LiDAR map + test set -> off-path report
└── fusion/     _template (+ your rigs)     select: one     sensor-rig-specific bag -> colmap_dataset + point_cloud
```

`fusion/` is the only place where code for **one specific sensor rig / bag** may live.
Everything else must work on any input of its declared type (rule: no bag-specific
thresholds, topic names, extrinsics or masks outside `fusion/`).

## Local overlay

`local/` (git-ignored) has the same layout as the repo and is read after it by the runner and
Sensorloom Studio:

| Path | Read as |
|---|---|
| `local/modules/<category>/<name>/module.toml` | more modules (usually `fusion/<your rig>`) |
| `local/pipelines/*.toml` | more pipelines, listed after the repo's |
| `local/pipelines/presets/*.toml` | more presets; on a name clash the repo's preset wins |

A module id defined in both places is an error. Your rig, its pipeline, notes and results stay
out of this repo; `local/` can be its own git repository (or a symlink to one). Start from
`docs/templates/` (see its README).

## module.toml

```toml
[module]
id          = "trainers.inria3dgs"   # <category folder>.<module folder>, unique
name        = "Inria 3DGS"           # shown in the app
category    = "trainers"             # = parent folder
select      = "one"                  # one: radio button in its category | many: checkboxes
description = "..."
requires    = ["platform", "profiles"]   # categories that must have a selection to run this module
device      = "cuda"                 # optional: only runs on a platform with this device (cuda | cpu)
os          = "linux"                # optional: only runs on this system (linux | windows)

[env]                                # exported before every entry (platform / profile modules)
TORCH_CUDA_ARCH_LIST = "8.9"

[entries.main]                       # every module has `main`; more entries are optional (e.g. render)
run     = "train.sh"                 # relative to the module folder; *.py runs with `runtime`, *.sh with bash
runtime = "gs"                       # key of a Python runtime (see Runtimes below)
inputs  = { dataset = "colmap_dataset", init = "point_cloud?" }        # `?` = optional
outputs = { splat = { type = "splat_ply", path = "splat.ply" } }       # path is relative to the node out dir
progress = [{ regex = 'Training progress:.*?\|\s*(?P<done>\d+)/(?P<total>\d+)', stage = "train" }]   # optional, see below
stop_grace = 15                      # optional: seconds between SIGTERM and SIGKILL when stopped
fit     = "fit.py"                   # optional: fits params to the memory budget before each attempt (see Memory)
retries = 2                          # optional: extra attempts after an out-of-memory failure (default 2 with fit, else 0)

[params.iterations]                  # shared by all entries of the module
type    = "int"                      # int | float | bool | str | enum | list
default = 30000
help    = "Training iterations."
# choices = [...]  for enum
```

### Profile modules

A profile is selected once per run and is the only profile file read. Besides `[env]` it can
override any module's params, keyed by module id. This is how per-GPU variants are handled
without duplicating modules.

`--profile auto` (the default) asks `nvidia-smi` for the GPU's name, memory and compute capability:

1. a profile whose `[gpu].match` is in the GPU name, if its `[gpu].vram_mib` is within 15 % of the
   GPU's memory (so an RTX 4060 Ti 16 GB does not get the 8 GB RTX 4060 profile);
2. else the profile with the largest `vram_mib` that fits the GPU (2 % slack);
3. a GPU smaller than every profile gets the smallest one; the trainers' `fit` scripts then lower
   resolution and caps to the memory actually free (see "Memory").

```toml
[gpu]
match    = "4060"      # optional: a GPU this profile was tested on
vram_mib = 8188        # the memory it is sized for
```

`TORCH_CUDA_ARCH_LIST` (what CUDA extensions are compiled for) is set to the GPU's compute
capability unless the environment, a module's `[env]` or `config/local.toml` sets it.
`LOOM_GPU="<name>, <MiB>, <compute cap>"` stands in for `nvidia-smi`, to see what another GPU
would get (`LOOM_GPU="NVIDIA GeForce RTX 3060, 12288, 8.6" bin/loom doctor`).

Overrides look like this:

```toml
[overrides."trainers.inria3dgs"]
data_device = "cpu"
max_width   = 1200
```

Param precedence (lowest → highest): module default → profile override → pipeline node
`params` → preset (`pipelines/presets/*.toml`, camera-type param sets) → simple controls
(`--control`) → command line `--set` → `--preview`.

### Controls and preview

A module can offer a few choices in plain words over its params. New run shows them under
"Result"; on the command line they are `--control quality=draft`. `[preview]` holds what
`--preview` (the **Quick preview** button) changes.

```toml
[[control]]
id    = "quality"
label = "Quality"
help  = "..."
[[control.choice]]
id    = "draft"
label = "Draft"
help  = "shown next to the choice"
set   = { iterations = "<=7000", max_width = "x0.5" }
[[control.choice]]                   # exactly one choice without `set`: the default
id    = "standard"
label = "Standard"

[preview]
iterations = "<=3000"
```

A value is a plain value, `"x1.5"` (times what profile, pipeline and preset give) or `"<=7000"` (at
most; a param at 0 counts as "no limit"). A control never changes a param the user set; a preview
does. Neither is pinned, so the memory fit may lower the values further. Trainers share the
ids `quality` and `size`, so a choice stays when the trainer is switched. Give `[preview]` only to steps
that always run (trainers): the steps before them are then the same as in the full run, which reuses them.

### Platform modules and runtimes

The platform module (CUDA toolkit) owns the Python runtimes whose wheels were built for it,
because a torch/rasterizer venv built for cu130 is only valid with CUDA 13:

```toml
[runtimes.gs]
python   = "~/venvs/3dgs/bin/python"
[runtimes.grut]
python   = "${THREEDGRUT_DIR}/.venv/bin/python"
activate = "${THREEDGRUT_DIR}/.venv/bin/activate"   # sourced before the entry (3DGUT JIT needs it)
```

`tools/bin` (COLMAP and ffmpeg, if `setup.sh` downloaded them) comes first on PATH, and `tools/cuda`, if it is there, is the
`CUDA_HOME` instead of the platform's; `[env] CUDA_HOME` in `config/local.toml` wins over both.

A platform's `device` says what it runs on. `--platform auto` (the default) takes the `cuda`
platform when `nvidia-smi` finds a GPU that CUDA 13 supports (compute capability 7.5: GTX 16 / RTX 20 series, or
newer) and the `cpu` one otherwise; `[defaults] platform = "cpu"` in
`config/local.toml` fixes it for a machine. `auto` profiles follow the platform. A module whose
`device` or `os` does not fit is greyed out in the app and refused by the runner; when a pipeline only
suggests it (`[select]`), the first module of its category that fits takes its place. Scripts that
work on both read `LOOM_DEVICE` (`lib/loom_raster.py` has `DEVICE`, and `rasterization` for both).

**Windows.** The same manifests are used: `<venv>/bin/python` is read as `<venv>\Scripts\python.exe`,
and `[env_windows]` / `[check_windows]` stand in for `[env]` / `[check]` where they differ. Entries
must be Python (`.sh` scripts, `source` and `activate` are Linux only). To link instead of copy, use
`loom.link(src, dst)`: `os.symlink` needs special rights there.

Runtimes that do not depend on CUDA are in `config/runtimes.toml`: `rig` reads ROS recordings (no ROS needed,
Linux and Windows), `system` is the computer's own Python, and `ros` (Linux, ROS 2 in `/opt/ros`, `./setup.sh --ros`) is
only for modules of your own that import `rosbag2_py` or run ROS nodes.
Machine-specific paths go in `config/local.toml` (git-ignored; copy `config/local.example.toml`),
which overrides both.

### Checking a machine

`[check]` says what a module needs beyond its own files. `bin/loom doctor` and
Sensorloom Studio's **Setup** tab check it on this machine:

```toml
[check]
tools   = ["colmap"]                                   # on PATH (after the platform's [env])
imports = { gs = ["pycolmap", "PIL"], rig = ["rosbags"] }  # importable in that runtime
hint    = "COLMAP 3.12 or newer on PATH; pycolmap comes with ./setup.sh."   # shown when missing
```

Imports run in the runtime as an entry would (its `source` / `activate`, `PYTHONPATH` with
`lib/`); `torch` must also see a CUDA GPU, except on the CPU platform. A module is ready when every tool and import is
there. `doctor --json` gives `gpu`, `vram_mib`, `arch`, `profile` and `profile_how` (or `profile_error`), `runtimes` (python, error)
and `modules` (`ok`, `missing`, `hint`); the exit code is 0 only when everything is ready.
Optional speed-ups (e.g. `fused_ssim`, which Inria falls back from) are not listed.

## What an entry script receives

All values are environment variables, so entries can be written in any language:

| Variable | Meaning |
|---|---|
| `LOOM_ROOT` | repo root |
| `LOOM_MODULE_DIR` | this module's folder |
| `LOOM_OUT` | this node's output folder (created if missing, not cleared; it is also the working directory) |
| `LOOM_IN_<NAME>` | path of input `<name>` (unset if an optional input is not wired) |
| `LOOM_P_<PARAM>` | param value; bools are `0`/`1`, lists are space-separated |
| `LOOM_PLATFORM`, `LOOM_PROFILE` | selected module ids |
| `LOOM_PY_<RUNTIME>` | python executable of every runtime (e.g. `LOOM_PY_GS`) |
| `LOOM_VENDOR` | `<repo>/vendor` |
| `LOOM_NODE` | pipeline node id (empty for a single `loom run`) |
| `PYTHONPATH` | starts with `<repo>/lib`, so `import loom` / `import colmap_io` work |
| + `[env]` of platform and profile | e.g. `CUDA_HOME`, `TORCH_CUDA_ARCH_LIST` |

An entry must write every declared (non-optional) output to `LOOM_OUT/<path>` and exit 0, or
exit non-zero. stdout/stderr go to `LOOM_OUT/<entry>.log` and the console.

## Reporting to the runner

An entry reports what it is doing by printing lines that start with `@loom ` on stdout. They are
ordinary log lines too, so any language can emit them:

| Line | Meaning |
|---|---|
| `@loom stage <label>` | a new phase starts (`features`, `train`, `export`); resets progress |
| `@loom progress <done> <total> [label]` | progress within the current stage (`label` = unit, e.g. `images`) |
| `@loom warn <text>` | the step goes on, but its result may not be what was wanted; shown with the run |
| `@loom metric <key> <value>` | a result worth showing without opening files (`psnr 27.4`, `registered 1200`) |

Helpers: `lib/loom.py` (`loom.stage()`, `loom.progress()` throttled to 1 line/s, `loom.metric()`,
`loom.track(iterable)`) and `lib/loom.sh` (`loom_stage`, `loom_progress`, `loom_metric`).

For third-party tools that print their own progress (Inria's tqdm bar, COLMAP's
`Processed file [i/n]`), the entry declares regexes instead of changing the tool:
`progress = [{ regex = '...(?P<done>\d+)/(?P<total>\d+)', stage = "train" }]`. The runner
strips ANSI colour codes, splits on `\r` as well as `\n` (so tqdm updates count as lines) and
tries the patterns on every line that is not an `@loom` line. `stage` is optional.

Tools that draw nothing when stdout is not a terminal need a shim
(`trainers/3dgut/progress_shim.py` hooks 3DGRUT's rich progress bar).

## Reading recordings

`lib/loom_bag.py` reads ROS 2 bags (mcap, sqlite3) and ROS 1 bags with the Python package `rosbags`. It needs no ROS
and works on Windows; use it in entries with `runtime = "rig"`:

| Call | Gives |
|---|---|
| `open_bag(path)` | the reader; `close()` it at the end. Takes a folder, also without `metadata.yaml`, or one file |
| `topics(reader)` | `{topic: (message type, count)}` |
| `messages(reader, topic, limit=None, clock='header')` | `(time in s, message)` in recording order; `clock='bag'`: when it was recorded, not the message's own time |
| `camera_frames(reader, topic, msgtype, want=None, clock='header')` | `(time in s, BGR picture)` of an image or video topic; `want(t)` false: `None` instead of the picture, which is faster |
| `first_image(reader, topic, msgtype)` | the first picture, or `None` |
| `cloud(msg, step=1)` | points (N x 3, m, the sensor's frame) and the time of each point (s) of a `PointCloud2`; `step`: every n-th point |

A recording it cannot read (an unknown image or video format) raises `BagError`, worded for the user.

**2D loop closure.** `slam.loop2d` takes `bag`, `trajectory` and an optional `rig` (type `json`: the `rig.json` of
`fusion.rig`). Wire `rig` when the trajectory is that of the rig's base; without it, it must be the LiDAR's own.

## Memory: fit, budgets, retry

**Machine profile.** The first run on a machine writes `~/.config/sensorloom/machine.toml` (well under
a second: `/proc/meminfo`, one `nvidia-smi` call, which OOM killer runs). It holds the totals and
the learned **headroom**, the % of total RAM / VRAM kept free. Delete it to measure again.

| | start | lowest | highest |
|---|---|---|---|
| RAM | 20 % | 12 % | 35 % |
| VRAM | 10 % | 5 % | 25 % |

RAM starts higher because earlyoom / systemd-oomd act at ~10 % free and other apps change what is
free during a run. After a resource runs out its headroom grows by 10 points; after 5 successful
fitted steps in a row both shrink by 2 points.

**Fit.** An entry with `fit` gets, before each attempt, the entry's environment plus:

| Variable | Meaning |
|---|---|
| `LOOM_MEM_RAM_MB`, `LOOM_MEM_VRAM_MB` | what the step may use now: free minus headroom (MiB) |
| `LOOM_MEM_HEADROOM_RAM`, `LOOM_MEM_HEADROOM_VRAM` | current headroom (%) |
| `LOOM_ATTEMPT` | 1, 2, ... |
| `LOOM_RETRY_REASON` | `ram` / `vram` after an out-of-memory failure, else empty |
| `LOOM_PINNED` | params the user set (`--set`, GUI edits, reconstruction options), space separated |

It prints `@loom need ram|vram <MiB>` (its estimate) and `@loom set <param> <value>` (a param
change for this attempt; the entry sees the new `LOOM_P_*`), then exits 0 (non-zero = the step
fails with its last line). It must be quick: estimate from sizes, never train. Helpers:
`lib/loom_fit.py`. The trainers step `max_width` down a fixed ladder (gsplat first keeps the pictures as JPEG in memory, and Inria moves images to
the CPU first); a VRAM retry of Inria also continues from its newest checkpoint. A param in
`LOOM_PINNED` is never changed: `loom_fit.set_param` keeps it and logs what fit would have set
(pin `max_width` to compare runs at one resolution, at your own risk of running out).

**Retry.** A failed attempt counts as out of memory when the log shows a CUDA OOM (`vram`), a
`MemoryError` / `bad_alloc` (`ram`), or the process was killed (exit 137/143) and the journal shows
earlyoom / oom-kill / systemd-oomd acting (`ram`). Then the headroom grows, `fit` runs again with
`LOOM_RETRY_REASON`, and the entry runs again, up to `retries` times. Any other failure, and Stop,
never retry. Every attempt (exit code, `out_of`, params `fit` changed, budget / estimate / peaks) is
in the status file's `attempts`; the settings that ran are reproducible from it.

**Peaks.** Every entry (fitted or not) is sampled every 2 s: RAM = resident + swapped memory of
its process group (shared memory once), VRAM = nvidia-smi per-process use. `metrics.peak_ram_mb` / `peak_vram_mb`.

The app asks the same `fit` script before a run starts, twice: with the memory free now and with plenty
(`app/core/src/forecast.rs`). So a fit script must only print, and take the pictures from
`loom_fit.dataset_images`, which also reads `LOOM_FIT_IMAGES="<count> <width> <height>"` for a dataset that is
not there yet.

## Fog

Training only has to match the photos, so sky or a plain wall can end up as a soft curtain just in front of a camera.
Held-out photos lie on the same path and do not show it. `lib/loom_fog.py` holds what is known about it:

- `eval.fog` draws only what is nearer than half the distance of the first reconstructed point in view, at every held-out
  camera and one step right, left, up, closer and back. The share of the picture it covers is the score. Close
  surfaces without any reconstructed point count too: compare runs of one recording with each other.
- `remove_fog` (gsplat) removes, every 250 iterations up to 80 % of training, Gaussians near the cameras that look large
  from there and have no reconstructed point in or near them. Removing them after training instead leaves holes where they
  stood in for the sky.

## Status, run record, stopping

**`LOOM_OUT/<entry>.status.json`** is written by the runner (not the entry) when the entry starts,
on every stage/metric line, at most every 0.5 s on progress, and at the end. Written atomically
(temp file + rename), so a reader never sees half a file.

```json
{ "schema": 1, "state": "running", "stage": "train",
  "progress": { "done": 11899, "total": 200000, "fraction": 0.0595, "label": null },
  "metrics": { "psnr": 19.42 }, "module": "trainers.3dgut", "entry": "main", "node": "train",
  "pid": 77815, "host": "...", "started": "2026-12-07T13:17:33+05:30", "finished": null,
  "seconds": null, "exit_code": null, "error": null, "log": "main.log",
  "outputs": { "splat": "splat.ply", "model": "model" } }
```

`state`: `running` → `ok` | `failed` | `cancelled`. `failed` also covers a missing declared output
(`error` says which). If `state` is `running` but `pid` no longer exists on `host`, the runner
died; show it as interrupted.

**`data/out/<run>/run.json`** (pipeline runs) records everything needed to repeat the run:
the command line, a copy of the pipeline file (`pipeline.toml`) and its sha256, git commit /
branch / dirty flag, host and GPU, platform, profile, slot selections, preset, enabled nodes,
`--disable`, `--from`, `--set` values, external inputs, and per node: module, entry, resolved inputs, **fully
resolved params**, state (`pending`, `running`, `ok`, `failed`, `cancelled`, `not_run`, `reused`
(files reused: skipped by `--from`, or shared with an earlier run, then `reused_from` names it), `disabled` (optional, not enabled)) and the path of its
status file. A `--from` rerun keeps the previous record as `run.<timestamp>.json`.

**Standing upright.** `dataset.upright` turns poses and point clouds together before training, so
every splat opens upright (x right, y down, z forward; floor at 0). It is on by default in every
pipeline; give a new pipeline the same node after its dataset, and read its `points` output wherever
the source's cloud was used. It works out which way is up; a source that knows it (gravity) can
write `world.json` next to `images/`: `{"up": [x, y, z]}` in the dataset's own coordinates.

Every node is resolved (module, inputs, params, script exists, progress regexes compile) before
the first one starts, so a configuration error fails at once instead of after training.

**Sharing finished steps.** Before a run starts, every step gets a `key` from its module, params,
runtime command, the code in the module's folder and `lib/`, its external inputs and the keys of
the steps it reads from. If an earlier run finished a step with the same key, the new run's
`<node>/` is a link to that folder and the step does not run. Trainers, `eval` modules and
everything after them always run. Files over 4 MB count by size and time, smaller ones by content;
code in `vendor/` and installed packages do not count, so use `--fresh` (in the app: Advanced,
*Run every step again*) after changing those. Keep a run's folder while others link to it; the
runner refuses to rerun a step in place that another run uses.

**Stopping**: each entry runs in its own process group (session). To stop, send `SIGTERM` to the
group (`killpg`), then `SIGKILL` after the entry's `stop_grace` (default 15 s). This reaches every
child (colmap, torch dataloader workers). `bin/loom` does this on Ctrl+C / SIGTERM, marks the entry
and the run `cancelled` and does not start further nodes. Entries need no special handling;
they are expected to lose their partial output.

**Exit codes** of `bin/loom`: `0` ok, `1` an entry failed, `2` configuration error (nothing ran),
`130` cancelled. `bin/loom status [data/out/<run>]` prints a run's state from these files.

## Data types (what flows between nodes)

| Type | On disk |
|---|---|
| `video` | one video file |
| `quest_capture` | Meta Quest 3 / 3S capture (OpenQuestCapture, Quest Reality Capture): its `.zip` or the folder with `hmd_poses.csv` |
| `ros2bag` | a ROS recording: `.mcap`, `.db3` or ROS 1 `.bag`, the file or its folder |
| `image_set` | folder: `images/**` (+ optional `masks/<image relpath>.png`, 255 = keep) + `frames.csv` (name, timestamp); optional `rig.json` (COLMAP rig format, one rig, with `camera_model_name` and `camera_params`): pictures with the same file name in its folders were taken at one moment, with known lenses and angles |
| `colmap_dataset` | folder: `images/**`, `sparse/0/{cameras,images,points3D}.{bin,txt}`, optional `masks/<image relpath>.png` (COLMAP mask convention, 255 = keep), optional `sky/` and `movers/` in the same layout (255 = sky; person or vehicle; from `dataset.scene_masks`), optional `sparse/0/points3D.ply` |
| `point_cloud` | `.ply` with x y z (+ red green blue) |
| `splat_ply` | standard 3DGS `.ply` (SuperSplat / SIBR readable) |
| `splat_sog` | a splat in PlayCanvas' compressed web format (one .sog file), coordinates as in the .ply |
| `mesh_glb` | a triangle mesh, glTF 2.0 binary: metres, y up, vertex colours |
| `model_dir` | trainer-native model folder (checkpoint etc.) |
| `render_set` | folder of renders, same relative names as the test set's `images/` |
| `report` | folder with `summary.json` |
| `image` | one image file (e.g. a rig mask) |
| `json` | one JSON file |
| `tum_trajectory` | TUM text trajectory: `t x y z qx qy qz qw` per line |
| `rig_file` | a rig description, `.toml` with `[[sensor]]` entries (docs/RIGS.md) |

Before anything runs, the runner (and Sensorloom Studio) checks each pipeline input against
its type: a `ros2bag` must be a `.mcap`, `.db3` or `.bag` file or a folder with one, a `video` a video file,
`point_cloud`/`splat_ply` a `.ply`, a `tum_trajectory` text whose first data line has 8 numbers, etc.
A mismatch is a configuration error (exit 2). Types without a rule only have to exist.

Masks are always stored the COLMAP way (separate `masks/` folder). Each trainer adapts them
to its own convention inside its entry (Inria: RGBA alpha; 3DGUT: `<stem>_mask.png`), so a
dataset never has to be re-exported per trainer.

## Pipelines

`pipelines/*.toml` wire nodes together. A node names a module, or a **slot** (`slot =
"trainers"`) that is filled by whatever module the user selects for that category:

```toml
[[node]]
id     = "train"
slot   = "trainers"             # or: module = "trainers.inria3dgs"
inputs = { dataset = "split.train", init = "fusion.map" }   # <node id>.<output name>  or  a path
params = { iterations = 30000 }
```

Node `params` with plain keys apply to whichever module fills the node; a table keyed by
module id applies only when that module is selected:
`params = { "trainers.inria3dgs" = { densify_grad_threshold = 0.0001 } }`.
`optional = true` nodes run only when enabled (`--enable <id>`); inputs from a node that is not
enabled are left unwired. An input may list alternatives, first enabled one wins:
`inputs = { dataset = ["split.train", "sfm.dataset"] }`.

**Menu.** A `[menu]` table places the pipeline in Sensorloom Studio's New run pickers: **From** (the kind of
recording, or a file to convert), **To** (what it always makes), **Setup** (the camera or rig). A preset with a `[menu]` naming a
`pipeline` is one more Setup of that pipeline. Without `[menu]` a pipeline is listed under From
"Other". The runner ignores it. Further outputs come from options with `output` (below); in a pipeline
that has some and no `to`, all of them are a choice, and one has to be chosen (`convert_ply.toml`). `"Splat"`, the older name of
`"Splat (.ply)"`, still works.

```toml
[menu]
from  = "Sensor rig"
to    = "Splat (.ply)"
setup = "My rig: 360 camera + LiDAR"
help  = "LiDAR poses and map, rig SfM; fusion.myrig"
order = 4                                # sort key of the From groups, and of the setups in one
# in a preset: from + setup + pipeline = "video_to_splat"
```

A new sensor rig = a `fusion/<rig>` module + a pipeline (both in `local/`, see "Local overlay") whose `[menu]` has `from = "Sensor rig"`
and its own `setup`.

**Options.** `[[option]]` tables name a switch over the pipeline, shown in the GUI under
"Reconstruction options". One option = optional nodes to enable + node params to set; nothing
else, so on the command line it is the same `--enable` / `--set`. The GUI greys an option out
when the module a node runs (e.g. the selected trainer) lacks one of its params, and then also
switches its nodes off.

```toml
[[option]]
id     = "depth"
label  = "LiDAR depth supervision"
help   = "depth maps from the LiDAR map; depth loss keeps Gaussians on the scanned surfaces"
enable = ["depth"]                              # optional nodes
set    = { train = { depth_weight = 1.0 } }     # node -> param -> value
```

With `output`, an option is one more thing the pipeline can make: New run offers it under **To** and not as a checkbox. It
needs at least one step in `enable`. Use the same names as the other pipelines (`Mesh (.glb)`, `Web splat (.sog)`), so the
choice stays when From or Setup changes.

```toml
[[option]]
id     = "sog"
output = "Web splat (.sog)"
help   = "the same splat, many times smaller, for showing it on a web page"
enable = ["sog"]
```

Trainers share option param names so one option fits all that support it: `exposure` (bool),
`depth_weight` (float, needs `depths/` in the dataset, from `dataset.lidar_depth`), `pose_opt`
(bool, gsplat), `freespace_weight` (float, gsplat and inria3dgs, needs `depths/`: opacity penalty on
Gaussians in space the LiDAR rays passed through; the grid is built by `lib/loom_freespace.py`). Depth
and free space work for any capture whose point cloud is metric LiDAR in the cameras' frame (a fusion
pipeline); a COLMAP sparse cloud is too thin to carve free space from. A `colmap_dataset` may carry `depths/<image without ext>.png` (uint16 inverse
depth, `depths/depth_params.json` gives the scale; 0 = no depth), at any size.

A model trained with `exposure` carries `model/exposure.json` (`{image name: 3x4}`, Inria's layout:
`img @ M[:, :3] + M[:, 3]`, before clamping). Render entries apply it (`render_exposure = borrow`,
default): training views use their own transform, any other view interpolates one from the
training views of the same slot (path with the capture-moment number taken out) at the nearest
earlier and later moments. `lib/loom_exposure.py` does the lookup for every trainer.

Outputs land in `data/out/<run name>/<node id>/`.
