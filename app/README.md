# Sensorloom Studio (app/)

Desktop app for the module tree (Linux and Windows), in Rust. Four crates:

| Crate | What it is |
|---|---|
| `core/` (`loom-core`) | The module contract (`docs/MODULES.md`) as a library: reads `module.toml`, pipelines and presets, resolves platform + profile, merges params (default < profile < pipeline < preset < set), plans a run, executes entries in their own process groups, writes `status.json` / `run.json`, reads runs back. No GUI code. |
| `cli/` (`loom-cli`) | The runner's command line (`list`, `show`, `run`, `pipeline`, `status`, `doctor`, `help`); `bin/loom` runs it. |
| `raster/` (`loom-raster`) | Draws Gaussians and their gradients on the CPU, and SSIM: a plain C library that `lib/loom_raster.py` loads when there is no GPU. |
| `gui/` (`loom-studio`) | egui desktop app: **New run**, **Runs**, **Modules**. |

## Get it

**Prebuilt (no Rust needed):** download `sensorloom-<version>-linux-x86_64.tar.gz` from the
repository's GitHub Releases. It is the whole repo at that version plus `bin/loom-studio` and
`bin/loom-cli`, built on Ubuntu 22.04 (runs on glibc 2.35 or newer):

```bash
tar xzf sensorloom-0.10.0-linux-x86_64.tar.gz && cd sensorloom-0.10.0-linux-x86_64
./setup.sh             # asks what you need, installs it
bin/loom-studio         # finds the modules next to it; no LOOM_ROOT needed
```

On Windows: `sensorloom-<version>-windows-x86_64.zip`, `setup.ps1`, `bin\loom-studio.exe`;
or `sensorloom-<version>-windows-x86_64-setup.exe` (`windows/sensorloom.iss`, Inno Setup).

**From source:**

```bash
cd app && cargo build --release
./target/release/loom-studio        # from anywhere inside the repo, or set LOOM_ROOT
```

`loom-studio` looks for `loom-cli` next to itself, so build the whole workspace.

**Click-to-open launcher:** `desktop/install.sh` adds *Sensorloom Studio* (with icon) to the app menu and
`~/Desktop`; pin it to the dock from the app grid. In a release it uses the bundled binaries, in a
git checkout it builds them first (`--no-build` skips that). `desktop/loom-studio-launch` starts the
app with your terminal environment (`~/.bashrc`: PATH, conda, CUDA) and `LOOM_ROOT` set.
`--uninstall` removes it. The `.desktop` file is generated (it holds this machine's absolute
paths), so it is not in the repo.

## Releases

Bump `[workspace.package] version` in `Cargo.toml`, commit, then push a tag with that version:

```bash
git tag -a v0.10.0 -m "Sensorloom Studio 0.10.0" && git push origin v0.10.0
```

`.github/workflows/release.yml` checks the tag matches `Cargo.toml`, runs `app/release.sh` in an
Ubuntu 22.04 container (build, tests, package) and publishes a GitHub Release with
`sensorloom-<version>-linux-x86_64.tar.gz` and its `.sha256`. A Windows job compiles gsplat for NVIDIA
GPUs and adds `sensorloom-<version>-windows-x86_64.zip` with `app/release.ps1`. The bundle is `git archive` of the
tag (git-ignored files such as `local/` and `config/local.toml` are never in it) plus the stripped
binaries in `bin/`, `VERSION` (commit, build date, glibc, rustc) and `RELEASE.txt`.

For a trial before tagging, start the same workflow by hand (GitHub: Actions > Release > Run workflow, pick the
branch): it builds and tests the bundles and publishes nothing.

`app/release.sh` also runs locally: `--tag` creates the tag, `--no-test` skips the tests,
`--allow-dirty` makes a trial build (marked `-dirty`, never tagged). A local build needs this
machine's glibc or newer, so publish the CI one. `.github/workflows/ci.yml` builds and tests every
push and pull request the same way, and checks that `bin/loom` and `loom-cli` plan identical runs.

Everything that differs between Linux and Windows is in `core/src/sys.rs`. To check the Windows code on
Linux: `rustup target add x86_64-pc-windows-msvc`, then
`cargo check --workspace --tests --target x86_64-pc-windows-msvc`.

## How it works

- **Runs are detached.** *Start run* launches `loom-cli pipeline …` in its own session
  (`data/out/<run>/runner.log` gets its output). Closing the app, or its terminal, never stops
  a training run; reopening it shows the run again from its files.
- **The files are the interface.** The app only reads `data/out/*/run.json` and each node's
  `<entry>.status.json` (polled twice a second) and tails `<entry>.log`. Runs started with
  `bin/loom` show up the same way.
- **Stop** sends SIGTERM to the runner, which stops the running step's whole process group
  (SIGKILL after `stop_grace`) and marks the step and run `cancelled`. If the runner died, Stop
  signals the entry's process group directly; such runs show as `interrupted`.
- **The plan is resolved live** with the runner's own code while you edit the form, so what
  you see (inputs, every param and which layer it came from) is exactly what will run, and
  config errors (unknown param, bad enum, missing input, no profile for this GPU) appear before
  anything starts. Only the selected profile's overrides are applied.
- **Resume from…** reruns a finished/cancelled/failed run from a chosen node in the same
  folder (`--from`); earlier nodes' outputs are reused and the previous `run.json` is kept as
  `run.<timestamp>.json`. **Load into New run** copies a run's settings into the form under a new name.

## Screens

- **Setup**: what each step needs on this machine (`loom-cli doctor`): GPU and profile, the Python
  environments, then every module with ✔ or what is missing and how to fix it. Checked in the
  background at startup; the tab shows ⚠ and a count when something is missing, and a fresh repo
  (no runs yet) opens on it. New run warns when the plan uses a step that is not set up.
- **New run**: *What to make*: **From** (the recording: video file, photos with
  camera poses, sensor rig; or a splat, `.sog` or `.glb` to convert) → **To** (splat, mesh, web splat; **+** adds one
  more, **✖** takes one away) → **Setup** (the camera or rig: a pipeline, or a pipeline
  with a camera preset, e.g. GoPro Wide under Video file; hidden when there is only one). The lists
  come from the `[menu]` tables of `pipelines/*.toml` and `pipelines/presets/*.toml` (and the same
  folders under `local/`), so a new rig or camera shows up by adding its file. Then external inputs
  (type a path, *Choose file…* / *Choose folder…* with the desktop's own dialog through `zenity`
  or `kdialog`, or pick from `data/in`); platform; GPU profile (preselected for this GPU, with the
  reason); one module per slot (e.g. trainer); reconstruction options. **Advanced** (folded, opens
  by itself when something in it is edited): optional nodes (checkbox) and per-node params with
  source labels and *reset*. Switching the trainer drops edits of params the new trainer does not have.
- **Runs**: list with state; per run: settings, git commit, GPU, timing; the splats (`.ply`,
  `.sog`) and meshes (`.glb`) it made, each with **Open in viewer**, **Open in SuperSplat** (splats only), *Show file* and
  *copy path*; node table with state, stage, progress
  bar, time, metrics, errors; log of the running (or a clicked) node. *Open in viewer* shows the file in the default browser
  with the app's own page (`gui/viewer/`, drawn with PlayCanvas), which is built in and works without internet. The page
  starts where one of the pictures was taken. The other splats and meshes of the same run, and the file a result was converted
  from, are listed there too: tick them to compare; they are scaled to fit. With a `.glb` there is also **Walk**: a person
  with the mesh under *Walk on* as floor and walls, ticked or not, so several meshes of a scene can be compared at the same
  spot. Click to look around with the mouse (Esc releases it), W A S D walks, Shift runs, Space jumps, R goes back to the start.
  Falls through holes are counted per mesh. *Person* sets the size of the person, for scenes that have no real size.
  **Measure** gives a scene its real size: click two points on a mesh, then type the length measured on site, or move *Adjust*
  until the length fits. All other lengths and the person in Walk (1.7 m) follow. With several known lengths the best fit is
  taken, and the page says how well they agree. Until then lengths are in units of the reconstruction. *Save* keeps the scale
  in `scale.json` in the run's folder, as `metres_per_unit` of the run's `.ply`, for the next time and for other programs.
  Measuring needs a `.glb`, a splat alone has no surface to click on. *Open in SuperSplat* opens
  `https://superspl.at/editor?load=<URL of the file>`. Chrome may ask once to let
  the page reach this computer; if a browser blocks it, drag the file from *Show file* into the page.
  Both read the files from 127.0.0.1 (random port and address, this machine only, while the app is open).
- **Compare** (in Runs, *⇆ Compare*): tick runs in the list; their settings and headline scores
  side by side, best value per row in green: held-out PSNR / SSIM / LPIPS, training-view PSNR,
  beside-the-path PSNR and ghost share before and after cleanup, SfM images registered, map and
  mask fractions. Rows no ticked run has are hidden; every other node metric is under *All metrics*.
  Warnings on top say when runs do not match (recording, held-out photos, image width, no scores);
  with different held-out photos no run is marked best. Below the table, a plain reading of each
  run's diagnostics (see below) and the held-out pictures: the photo next to every run's render.
- **Modules**: categories in pipeline order; entries, inputs/outputs, progress patterns, params,
  and which profile overrides which param.

## Judging a run: is it the data or the method?

Held-out PSNR on views from the same walk can't tell the two apart, so a pipeline can offer a
**Diagnostics** option (New run > Reconstruction options). It adds:

| Node | What it scores | Reads as |
|---|---|---|
| `fitsplit` → `fitrender` → `fiteval` | the model on ~200 of its own training views | low here as well as on held-out (gap < 3 dB, under 30 dB) = **data-limited**: photos or poses cap quality (blur, glare, things that move, rig parts in view). Much higher than held-out = **coverage-limited**: more viewpoints would help |
| `offpath` | renders from 0.3–0.7 m beside the path vs photos re-projected through the LiDAR map; with cleanup on, the cleaned splat too | ghost share = pixels drawn in front of the LiDAR surface (floaters, haze); what cleanup removed vs what it cost |

Compare puts these next to each other and states the reading ("data-limited: …",
"cleanup: ghosts −34 %, beside-path PSNR cc −0.18 dB, on-path −1.03 dB").

## Tests

```bash
cargo test                       # unit tests + checks against the real module tree
node --test gui/viewer/*.test.mjs   # walking and measuring in the viewer, needs Node.js 22 or newer
```

Parity with `bin/loom` was checked by diffing `--dry-run` output (resolved inputs and every
`LOOM_P_*` value) on 10 cases across all three pipelines, both profiles, presets, `--from`,
optional nodes and config errors: identical. Real runs (Inria end to end, 3DGUT cancel,
resume, stop from the GUI) produce the same `run.json` / `status.json` fields as `bin/loom`, plus
a `runner` field.

## Notes

- eframe/egui are pinned to 0.35 because the installed toolchain is rustc 1.92 (egui ≥ 0.36
  needs 1.95). Bumping later is a version change in `gui/Cargo.toml` plus minor API fixes.
- Not in the app yet: running a single module (use `loom-cli run`), a native file dialog,
  queueing several runs on one GPU, remote machines.

Checks without a desktop screenshot tool: `LOOM_STUDIO_TAB=new LOOM_STUDIO_SCREENSHOT=out.ppm
loom-studio` opens New run, writes the window to `out.ppm` after a few frames and quits.
