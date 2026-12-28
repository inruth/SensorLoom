# Sensorloom

3D Gaussian splats from your own sensor rig. Recordings from LiDAR and cameras (ROS 2 bags), or
plain photos and video, go in; splats (`.ply`) come out. Every step is a self-contained **module** with a `module.toml` manifest, so a runner (or the
desktop app in `app/`) can list them, let you pick one per category (CUDA version, GPU profile,
trainer, …), and run them without knowing what is inside. Swap trainers (Inria 3DGS, NVIDIA
3DGUT, gsplat) on the same data, and add your own sensor rig without touching the rest.

## Download

Get the newest version from the **[latest release](https://github.com/inruth/SensorLoom/releases/latest)**:

| Your computer | File to pick | Then |
|---|---|---|
| Windows 10 / 11 | `sensorloom-…-windows-x86_64-setup.exe` | Run it. Remove it again under *Settings > Apps*. |
| Ubuntu 22.04, 24.04, 26.04 | `sensorloom-…-linux-x86_64.tar.gz` | Unpack it, run `./setup.sh`, then `bin/loom-studio`. Or use the one line [below](#quick-start). |

There is one file per system, with or without an NVIDIA GPU: setup looks for one and downloads what
fits (several GB). In the app, **Run on** in *New run* switches between **GPU** and **CPU**. If you add
a GPU later, run the installer or `./setup.sh` again. The other files are for updates (`.zip`) and
checksums (`.sha256`).

The Windows installer is not signed, so Windows may warn about an unknown publisher: *More info* >
*Run anyway*.

## Quick start

An NVIDIA GPU (8 GB or more, up to the RTX 50 series) works best. Without one, everything runs on the processor: slower, with
smaller pictures and lighter splats. No Rust and no 3DGS background needed.

| | Trainers | Also needs |
|---|---|---|
| Linux, NVIDIA GPU | Inria 3DGS, 3DGUT, gsplat | driver (580 or newer) |
| Windows, NVIDIA GPU | gsplat | driver |
| Linux or Windows, CPU only | gsplat | nothing |

1. Install (into `~/sensorloom`; a few GB of Python packages the first time):

   ```bash
   curl -fsSL https://raw.githubusercontent.com/inruth/SensorLoom/main/scripts/install.sh | bash
   ```

   It asks a few questions (sensor rigs? 3DGUT?), then downloads everything that is missing, COLMAP and
   NVIDIA's CUDA compiler included, and adds **Sensorloom Studio** to the app menu. Nothing to compile
   or install before it, no administrator rights.

   On **Windows**, run the setup `.exe` from [Download](#download). It needs no administrator rights,
   keeps everything it downloads in its own folder, and asks before deleting your recordings and results
   when you remove it. Or in PowerShell (into `%USERPROFILE%\sensorloom`):

   ```powershell
   irm https://raw.githubusercontent.com/inruth/SensorLoom/main/scripts/install.ps1 | iex
   ```
2. Get the sample (160 drone photos of a tree with camera poses, 130 MB):
   `~/sensorloom/scripts/get-sample.sh` (on Windows run it in Git Bash).
3. Start **Sensorloom Studio** from the app menu or Start menu.
4. **New run**: From *Photos with camera poses (COLMAP)*, *Choose folder…*
   `data/in/sample-tree`, **Start run**.
5. **Runs** shows each step's progress and log. When it is done, **Open in viewer** shows
   the result in your browser, also without internet; **Open in SuperSplat** opens it for editing.

![A held-out sample photo (left) next to the 3DGUT render from the same camera (right)](docs/img/sample-heldout.jpg)

*Left: a sample photo the trainer never saw. Right: the trained scene rendered from the same
camera. Scores for all three trainers: [docs/GUIDE.md](docs/GUIDE.md#sample-results).*

Then try your own: From *Video file*, choose a video, Start run. Walk slowly around the subject
while filming; 1-3 minutes of video is plenty.

**To** says what the run makes: a splat (`.ply`), a small web splat (`.sog`), a mesh (`.glb`), or several with **+**. A
`.ply`, `.sog` or `.glb` you already have can be converted: choose it in From.

A **headset capture** works too: choose its `.zip` under the headset option in From, which names the
recordings it reads. The headset's own poses and depth are used, so COLMAP is not needed. Turn your
head slowly while recording.

The **Setup** tab says what is missing on this machine; **Install** there gets it, and adds parts you left out. The GPU profile is
picked from your card's memory; the trainer, camera preset and the options under *Advanced*
can stay as they are for a first run.

**Updates**: the app checks for a new release when it starts and shows *Update to …* in its
top bar; one click installs it, keeping your `data/`, `local/` and settings, and the version
before stays in `~/sensorloom.previous`. *Setup* > *Install updates automatically* does it
without asking (never while a run is going). From a terminal:
`bash ~/sensorloom/scripts/install.sh` updates, `--rollback` goes back (Windows:
`scripts\install.ps1 -Update`, `-Rollback`). In a git checkout on Linux the same button gets the new commits of
your branch, sets up what they need and builds the app again; files you changed stay as they are.

## Setup

**Linux**, in a git checkout or an unpacked release:

```bash
./setup.sh
```

It asks what you need and installs the rest by itself: Python and its packages, and, where the computer has none
that fit, COLMAP, ffmpeg and NVIDIA's CUDA 13 compiler (ready-made, into `tools/`). Only the NVIDIA driver has to be there. Run it
again at any time to add a part or to repair something; what is there already is kept. In a git checkout it also
builds the runner (`loom-cli`), for which it installs Rust for your user; that needs a C compiler
(`build-essential`), which it offers to install.

For scripts, options answer the questions: `--yes`, `--rig`, `--3dgut`, `--cpu`, `--desktop`, and `--venvs DIR`,
`--3dgrut-dir DIR`, `--cuda DIR` for other folders (`./setup.sh --help`). `--ros` is only for modules of your own that
use ROS 2 itself; no built-in step needs it. Your own COLMAP is used if it is 3.12 or newer
and, with a GPU, built with CUDA. `bin/loom doctor` lists what each step needs and whether this machine has it, like the
app's **Setup** tab.

**Does everything work on your card?** `scripts/test_gpu.py` (run it with the Python of the `3dgs` environment) tries COLMAP
and every trainer with the sample photos and writes a short report, without names or folders. On a computer that has nothing
installed yet, such as a rented one, `scripts/test-gpu.sh` installs the development version first.

**Windows**: `setup.ps1` does the same, and downloads COLMAP and ffmpeg if they are not on PATH.
`-Cpu` ignores the GPU, `-Rig` adds ROS recordings: sensor rigs, or only a camera. A release brings gsplat compiled; from a git
checkout it is compiled here, which needs Visual Studio Build Tools and the CUDA 13 toolkit.

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1
bin\loom doctor
```

Inria 3DGS and 3DGUT are Linux only. Everything else works on Windows too, ROS 1 / ROS 2 recordings included
(`-Rig`; ROS itself is not needed).

## Your own rig

Describe your rig in a **rig file**: its LiDAR, cameras (pinhole, fisheye or 360) and IMU, their
topics, and where each sits on the rig, or let the recording's `/tf_static` and `camera_info`
say. No code. Then:

```bash
./setup.sh --rig       # once (or answer yes to ROS recordings; Windows: setup.ps1 -Rig). No ROS install needed
bin/loom pipeline pipelines/rig_to_splat.toml --input bag=<recording> --input rig=<rig file>
```

It works out the trajectory (LiDAR + IMU), builds the LiDAR map, poses every camera frame and
draws the map over a few frames so you can check the calibration by eye. In the app, **Rigs** >
**New custom rig** makes the rig file from a recording: pick each sensor's model, or add your own.

Long walk on one level floor? **Close loops** (`--enable loop`) straightens a trajectory that drifts. To train later or
on another computer, `pipelines/rig_to_dataset.toml` stops before the training. `docs/RIGS.md` describes both, the
rig file format and a worked example (`rigs/examples/smapper-light.toml`, on a public dataset).

Keep your rig files in `local/rigs/` (ignored by git). Rigs that need their own code get a
module in `local/modules/fusion/` instead (`docs/templates/README.md`); `local/` can be a
separate private repository, so your rig never ends up here.

## Documentation

- [docs/WEB.md](docs/WEB.md): a splat on a web page, also to walk around in
- [docs/UNITY.md](docs/UNITY.md): a splat with collisions in Unity
- [docs/GUIDE.md](docs/GUIDE.md): repository layout, how modules are chosen, command-line usage
- [docs/MODULES.md](docs/MODULES.md): the module contract, for adding trainers and other steps
- [docs/RIGS.md](docs/RIGS.md): your own sensor rig from a rig file (no code)
- [docs/templates/README.md](docs/templates/README.md): a rig that needs its own code
- [app/README.md](app/README.md): Sensorloom Studio and loom-cli, building, releases

## Credits

Built on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) (Inria /
MPII), [gsplat](https://github.com/nerfstudio-project/gsplat), [3DGRUT / 3DGUT](https://github.com/nv-tlabs/3dgrut)
(NVIDIA), [COLMAP](https://colmap.github.io/) and [SuperSplat](https://superspl.at/) (PlayCanvas).
If you use one of the trainers in research, cite its paper.

The sample dataset is made from the
[Single Tree Photogrammetry Dataset](https://github.com/Matt1Up/tree-photogrammetry-dataset) by
Matthew Guertin (2020), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/):
160 of its photos, resized, with camera poses solved again by COLMAP (`scripts/sample/`).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Questions go to
[Discussions](https://github.com/inruth/sensorloom/discussions); changes are listed in
[CHANGELOG.md](CHANGELOG.md).

## License

MIT (`LICENSE`), except third-party code under `vendor/`.

`vendor/gaussian-splatting/` is Inria / MPII's Gaussian-Splatting code under its own license
(`vendor/gaussian-splatting/LICENSE.md`): research and evaluation only, no commercial use without
their consent. That applies to the `inria3dgs` trainer. 3DGUT and gsplat are installed separately
under their own licenses.
