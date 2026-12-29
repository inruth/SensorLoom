# Changelog

Notable changes per release. Versions follow `app/Cargo.toml`; downloads are on the
[Releases](https://github.com/inruth/sensorloom/releases) page.

## Unreleased

- **The collision mesh lies closer to the real surfaces.** Depth is taken where half the light is stopped, neighbouring views vote
  on it, small loose bits go and specks are closed. In six recordings, 72 to 85 % of the reconstructed points in pictures kept out of
  the training now have the mesh in the right place, before 36 to 77 %; mesh in front of them where nothing is: 0.5 to 14 %,
  before 1 to 55 % (one run each). In some recordings more of the mesh now lies slightly too deep, and without the cameras of the
  splat the gain is smaller. It takes 3 to 6 times as long (1 to 6 minutes here) and up to 2.5 times the memory, and fits itself
  to what is free; fewer `views` is faster. If no floor is found under the cameras, `camera_height` says so instead of guessing.
- New gsplat option `split_rule` = `near`, for long recordings of narrow places: the size from which Gaussians are split follows
  how near the cameras come to surfaces, not only the size of the scene. PSNR in pictures kept out of the training, mean of two
  runs of 7,000 steps: 20.3 to 22.2 in a narrow building, 23.9 to 24.7 in rooms; at a large open site one run each showed no
  difference (22.6 and 22.7). It made 5 to 15 % more Gaussians there, and more in longer trainings. Off by default.
- **To in New run takes several outputs**: splat (.ply), mesh (.glb) and web splat (.sog), added with **+**. On the command
  line they are `--enable mesh` and `--enable sog`.
- **Convert without training**: From also takes a splat (.ply), a web splat (.sog) or a mesh (.glb) (`pipelines/convert_*.toml`).
  A mesh becomes a splat in its own colours and textures. A .sog is lossy: what its compression dropped does not come back.
- The collision mesh no longer needs the cameras: without them the step finds viewpoints from the splat alone, which is less
  exact, and says so. New `scale` sets the size of the mesh, and `viewpoints` says how to look at the scene when the automatic
  choice is wrong.
- **Open in viewer**: the Runs tab shows every splat (.ply, .sog) and mesh (.glb) in your browser with the app's own viewer. It
  works without internet, starts where one of the pictures was taken, and can show the splat and mesh of a run together.
- **Walk in the viewer**: walk through a splat with keyboard and mouse, with any mesh of the run as floor and walls, to feel
  where a mesh has holes or invisible obstacles. The viewer now lists all splats and meshes of a run.
- **Measure in the viewer**: click two points on a mesh and type the real length, or adjust the scale until it fits; all other
  lengths follow. The scale can be saved with the run (`scale.json`).
- *Open in SuperSplat* also works for .sog files. Only files opened there can be read by another web page.
- Pipelines can offer further outputs under To: `output` in an `[[option]]` (`docs/MODULES.md`).
- Long videos keep their detail with gsplat: pictures that do not fit in memory are kept as JPEG instead of being shrunk
  (`pack_pictures`). Before, 2,800 pictures on a computer with 16 GB were trained at 600 instead of 960 pixels.
- A splat trained with gsplat's `antialiased` option says so in its .ply and .sog file, so viewers can draw it the same way.
- GitHub's automatic key can only read during builds and checks; only the job that publishes a release may write.
- New output "Web splat (.sog)": the same splat, many times smaller, for web pages (PlayCanvas, SuperSplat).
  Together with the collision mesh you can walk around in it in a browser (`docs/WEB.md`).
- New output "Mesh (.glb)": a simple coloured surface that fits the splat, for collisions and floors in
  Unity and other 3D programs. `mesh.json` says how the splat is placed on it. For a video, `camera_height` gives it its
  real size. Run setup again to use it.
- **360 videos work in "Video to splat"**: they are recognised, cut into flat views and solved as one rig. Before, the run
  finished with a wrong scene and said nothing.
- A warning when the cameras COLMAP found look wrong: a stretched lens, or many pictures that could not be placed.
  Steps can now warn about their own result; it shows with the run and at the end in the terminal.
- A calmer app: explanations show when you hover over an option instead of all the time.
- New options "Remove the sky" and "Remove people and vehicles", both off by default. With gsplat the sky stays empty instead
  of filling with smears, and all pictures vote on what is a person or a vehicle, so one missed in some pictures goes too.
  Run setup again to use them.
- No step needs a ROS installation any more, on Linux or Windows: 2D loop closure and "ROS 2 bag to splat" read recordings themselves. They now use the environment for sensor rigs (`--rig`, on Windows `-Rig`).
- Sensor rigs: new option "Close loops" for longer walks on one level floor, where the trajectory drifts.
- New "Sensor rig to dataset": stops before the training. Train the folder it makes later, with other settings or on another computer.
- A `time_offset_s` on the LiDAR in a rig file now also moves the trajectory; before, map and pictures did not fit it. The guide had the sign of the offset the wrong way round.
- A recording that was cut off gives a clear message with how to repair it.
- ROS 1 recordings (`.bag`) are accepted, as the guide said, and a single recording file as well as its folder.
- Loop closure no longer drops scans of LiDARs that count their time from the start of each scan, and frames taken from a video topic have the right time (they could be up to half a second late).
- **Setup asks instead of expecting options**: `./setup.sh` shows what it found, asks what you need (sensor rigs, 3DGUT,
  the app icon) and installs it. The options still work, for scripts; `--yes` asks nothing.
- **Nothing to install by hand on Linux**: setup downloads COLMAP (with CUDA), ffmpeg, uv and NVIDIA's CUDA 13 compiler
  when they are missing, ready-made and without administrator rights. Only the NVIDIA driver has to be there.
- Fixed on a new Linux: installing the missing C compiler failed when the system had no package lists yet, and 3DGUT stopped
  after the long downloads when git was missing. Setup now checks for git, and offers to install it, at the start.
- The one-line installer says when the setup was declined or did not finish, instead of "ready"; running it again goes on with
  the setup. It also says so when python3 is missing.
- **Install in the app's Setup tab**: gets what is missing and adds parts such as sensor rigs or 3DGUT, without a terminal.
- **One-click update for git checkouts** (Linux): the Update button gets the new commits, sets up what they need and builds
  the app again. Before, it only said to use `git pull`.
- An update of a git checkout that stopped half way (setup or the build failed, or the computer was turned off) can be
  finished: the app offers **Finish the update** at the next start, also without internet.
- The app looks for updates at every start. Before, an update it had found was not shown again for six hours.
- Fixed videos and gsplat failing on a Linux without desktop libraries ("libgthread-2.0.so.0: cannot open shared object file").
- Fixed a CUDA 13 toolkit in another folder than `/usr/local/cuda-13.1` not being on the PATH of a run.
- **RTX 50 series**: Inria 3DGS and gsplat are checked to compile for these cards (CUDA 13), and `--profile auto`
  picks settings by their memory, up to the 32 GB of an RTX 5090. `./setup.sh` says when the NVIDIA driver is too old for CUDA 13.
- **Windows without developer tools**: the app, PyTorch and COLMAP start on a new Windows. Before, they needed Microsoft's
  Visual C++ runtime to be installed.
- Windows: photos and recordings in folders with letters such as é or 木 in their name work. If the user name has such letters,
  Sensorloom installs to `C:\sensorloom`. The N editions of Windows work without the Media Feature Pack.
- `setup.ps1` notices a graphics driver that does not work, and repeats at the end what is left to do. Running it again after a
  new card or driver, or after `-Cpu`, repairs the installation. `install.ps1` says when the setup did not finish, and goes on
  with it when run again.
- **Several NVIDIA cards in one computer**: the one with the most memory (of those CUDA 13 supports) is used everywhere: for the
  settings, the memory limits, the compiled code and the training. Before, these could each take another card. `CUDA_VISIBLE_DEVICES` limits the choice.
- **Test for your graphics card**: `scripts/test_gpu.py` tries COLMAP and every trainer, and writes a short report without names or
  folders. `scripts/test-gpu.sh` does the same on a computer that has nothing installed yet, such as a rented one.
- 3DGUT works on a Linux without desktop libraries, such as a rented server.
- Runs on Windows and in containers show the graphics memory they used; before, it was missing.
- Setup on Linux goes on with a download that broke off, and 3DGUT installs without `which` and `wget`.
- Setup on Linux: works with a C++ compiler that is too new for CUDA (it downloads a fitting one), says when there is an NVIDIA card
  whose driver does not answer, builds 3DGUT again after a change of the graphics card, warns when the disk is too small, and works
  as root without sudo.
- A run that fails because of the computer says what to do: code compiled for another card, an old driver, a full disk, or too
  little shared memory in a container.
- **Older NVIDIA cards** (GTX 10 series and before), which CUDA 13 no longer supports: setup and new runs use the
  processor and say so, instead of failing. `setup.ps1` also says when the NVIDIA driver is too old, like `setup.sh`.
- **Lining up the pictures of a video (COLMAP) is faster**: 38 to 46 % less time in the mapping step on 114 to 575
  pictures, with every picture placed and the same reprojection error. `--set sfm.mapping=thorough` brings back the
  old way.
- The mapping step shows its progress (pictures placed). COLMAP's "Linear solver failure" and "Matrix not positive
  definite" warnings, which are normal and looked like an error, are summed up in one line.
- **Simple controls** in New run: Quality (Draft, Standard, Sharper) and File size (Small, Normal, Large), instead
  of trainer parameters. Also `--control quality=draft` on the command line.
- **Quick preview**: trains briefly on small pictures to see whether a recording works. **Make the full version**
  then continues with full training and keeps the steps before it. Also `--preview`.
- **Fog score**: a scored run also measures how much of the picture is hidden by fog, on the camera path and one step
  beside it, and Compare shows it. Fog is big soft Gaussians hanging near the cameras: from the path they look like sky or
  wall, so PSNR does not show them.
- gsplat can **remove fog while training** (`remove_fog`).
- `./setup.sh` asks at the end whether to add Sensorloom Studio to the app menu and the Desktop (`--desktop` and
  `--no-desktop` answer beforehand).
- **Memory in New run**: shows the memory free now and what it means for this run (full-size pictures, smaller ones, or
  too little), how much more to free and which programs use the most. It follows as you close programs.
- The memory a run needs on the graphics card is estimated from measured runs. It was several times too low for detailed
  scenes. New run also says when the chosen profile is made for a larger card than yours.
- gsplat stops adding Gaussians when the graphics memory is full, instead of running out and starting again.
- gsplat and Inria 3DGS need much less memory (RAM) to save a splat: 3.6 instead of 11.3 GB at the peak of a headset
  recording with 3 million Gaussians. Large splats could stop a computer with 16 GB at the very end of the training.
- **Profile for 32 GB cards** (`vram32`): uses the memory for larger pictures (2560 px) and more Gaussians. Training takes longer.
  Choose it in New run or with `--profile vram32`; `auto` does not pick it until it has been tested on such a card.
- gsplat starts from fewer points when a recording has more than the graphics memory, or File size, allows. Before, the limit
  only stopped it from adding more.
- Old runs work after the Sensorloom folder was moved: Load into New run and Try again find the recording, rig file
  and pipeline in the new place. A pipeline that is gone is said so, where another one was opened before.
- 3DGUT starts at most 8 processes that load pictures, instead of 24 on every computer.
- 3DGUT has `densify_until_iter`, like the other trainers.
- The memory shown for a run counts what its processes share only once (Linux). For 3DGUT it was shown several times too high.
- gsplat needs less graphics memory while it adds Gaussians: gigabytes were reserved in pieces it could not use.
- A retry that fails for another reason is no longer reported as out of memory.
- Fixed gsplat training stopping with "Ninja is required" (or "cannot import name 'csrc'") on computers without a
  system-wide ninja: the one `./setup.sh` installs is now found. Setup also compiles gsplat's CUDA code right away,
  so the first training starts sooner and a problem shows during setup.
- Fixed `--fresh`, and with it "Run every step again" in the app: the run did not start.
- **A failed run says why in plain words**: Runs shows what went wrong, what to try, and **Try again**, which
  keeps the finished steps. It knows the common problems (memory, full disk, graphics driver, missing parts,
  pictures that cannot be lined up, damaged recordings, downloads).
- **Send report** on a failed run, and after the app itself crashed: shows the whole report first, then opens
  GitHub with it filled in. The app sends nothing by itself. Paths and the names of recordings, runs and users are
  taken out; every report has a code, so that the same problem can be found again.
- `./setup.sh --3dgut` accepts any CUDA 13.x toolkit (tested with 13.1; it stopped with "Unsupported
  CUDA version" on anything but 13.0), picks a GCC that can build it, and leaves out Kaolin, which only 3dgrut's own
  demo viewer needs.
- `./setup.sh --cuda DIR` with a toolkit that is not CUDA 13 says so at once, instead of failing later.

## 0.11.0 (2026-12-23)

First version for Windows, tried with an NVIDIA GPU (8 GB) and without one.

- **No GPU needed**: on Linux and Windows a splat can now be trained on the processor. gsplat runs with
  Sensorloom's own CPU rasterizer (`app/raster`), with a CPU profile (smaller pictures, at most about
  150,000 Gaussians, 7,000 iterations). It is chosen by itself when there is no NVIDIA GPU;
  `./setup.sh --cpu` or `setup.ps1 -Cpu` chooses it on a machine that has one.
- **Windows 10 / 11**, with an NVIDIA GPU or without: the app, the runner, a one-line installer
  (`scripts/install.ps1`), a setup `.exe` with an uninstaller, `setup.ps1` and updates from the app. Trains with gsplat; Inria 3DGS, 3DGUT
  and the ROS steps stay Linux only.
- New run has a **Run on: GPU / CPU** switch that remembers your choice, and shows only what this machine
  can run (`--platform auto` on the command line).
- Running the setup again after adding an NVIDIA GPU replaces the CPU build of PyTorch.
- Fixed the Windows installer stopping with "untrusted mount point" (os error 448) on accounts without
  administrator rights.
- Fixed gsplat training on an NVIDIA GPU in Windows stopping with "No module named 'utils'".
- The Setup tab on Windows no longer lists the ROS step `slam.loop2d` as missing: it is Linux only.
- `setup.ps1` run by hand in a folder made by the Windows installer keeps everything inside that folder.
- The Windows installer always brings its own COLMAP and ffmpeg, also when the PC already has them.
- One Linux download for Ubuntu 22.04, 24.04 and 26.04, tested on all three before a release.
- gsplat: `max_gaussians` limits how many Gaussians a run may grow to.
- Modules can say which device and system they need (`device`, `os`), see `docs/MODULES.md`.

## 0.10.0 (2026-12-22)

- **Meta Quest 3 / 3S captures**: new pipeline `quest_to_splat` (From *Meta Quest capture*) takes the
  `.zip` of OpenQuestCapture or Quest Reality Capture. It uses the headset's own poses and depth
  maps, so there is no SfM and rooms with blank walls work.
- **Splats open upright**: a new step in every pipeline turns the scene so the floor is level at 0 and
  the walls are square to the axes, whatever the source's coordinates. `--disable upright`, or
  untick *Stand the scene upright*, keeps the source's own.
- **New custom rig** replaces *Add rig*: after reading a recording, pick each sensor's **model**
  (or Generic) and its settings are filled in; *Add my own…* saves a model to `local/sensors/`,
  with a guide to finding its values. Shipped models: `rigs/sensors/`.
- Positions have their own step with a guide, axis drawings and a *looks…* menu for camera angles.
- The wizard measures from the recording whether an IMU reports g or m/s².
- New run: every rig recording is under one entry, From *Sensor rig*, where you choose a saved rig
  or start a new one. The camera + IMU + GPS entry is now its setup *One camera, no LiDAR*, which is
  what it does.
- **Fixed: held-out scores of rigs with several cameras or a 360 camera.** Rig views were numbered one
  by one, so a 360 camera was only tested in one direction and other pictures of the same instant
  stayed in training. All cameras now share capture moments, held out as a whole. Scores of earlier
  `rig_to_splat` runs are not comparable with new ones.
- `rig_to_splat` scores on held-out views by default (`--disable` turns a default step off).
- **Finished steps are shared between runs**: a run that differs only in the trainer starts at
  training. `--fresh`, or *Run every step again* in the app, runs everything.
- Fixed: Inria 3DGS failed to start with no more iterations than `checkpoint_every` (5,000).
- **Compare** warns when runs do not match and shows the held-out photo next to every run's render.
- `fusion.rig` param `method` is a choice list (`auto`, `lio`, `lidar`).

## 0.9.0 (2026-12-21)

- **One-line install**: `curl -fsSL .../scripts/install.sh | bash` downloads the newest release
  into `~/sensorloom`, checks it, sets up the Python environments and adds Sensorloom Studio to
  the app menu. The same script updates an install (your `data/`, `local/`, `config/local.toml`
  carry over; the version before stays as `~/sensorloom.previous`, `--rollback` returns to it).
- **Updates in the app**: Sensorloom Studio checks GitHub for a new release at start (at most
  every 6 h) and offers *Update to …* in the top bar; *Setup* > *Updates* can install them
  automatically. Never during a run; restart to use it. Git checkouts are left to `git pull`.
- `setup.sh` remembers its options (`config/setup-options`), so updates set up the same
  environments.
- Rig files: cameras can be **video streams** (`foxglove_msgs/CompressedVideo`, H.264 / H.265 /
  AV1 / VP9), decoded with PyAV (`setup.sh --rig` installs it); `axes = "ros"` for cameras whose
  frame is x forward, y left, z up (many 360 cameras); `accel_scale` for IMUs that report g.
  The Add rig wizard lists video topics as cameras and has both settings.
- `fusion.rig` odometry with an IMU feeds rko-lio from the module, so `accel_scale` and
  `duration_s` apply to it too (the quick rig check now uses LiDAR + IMU as well).

## 0.8.0 (2026-12-21)

- **Add rig in Sensorloom Studio**: a new **Rigs** tab lists your rig files and has an Add rig
  wizard. Choose a recording; the app reads its topics and suggests the sensors, takes lens
  data and positions from `camera_info` and `/tf_static`, asks for what is missing, saves
  `local/rigs/<name>.toml`, tests it on the first 30 s and shows the calibration check picture.
- New pipeline `rig_check`: a rig file tested on the first 30 s of a recording (about 20 s),
  no training. New entry `fusion.rig:scan` (what a recording holds, suggested sensors) and
  odometry param `duration_s`.
- `fusion.rig`: per-point LiDAR times are read by comparing them with the scan's header stamp;
  scans slightly longer than 0.1 s were misread before, and left out of the map.

## 0.7.0 (2026-12-21)

- **Sensor rigs without code.** A rig file (`.toml`) lists a rig's LiDAR, cameras (pinhole,
  fisheye, 360) and IMU, their topics and calibration, or takes them from the recording's
  `/tf_static` and `camera_info`. New pipeline `rig_to_splat` and module `fusion.rig`: checks the
  rig file against the recording, trajectory with rko-lio (LiDAR + IMU) or KISS-ICP (LiDAR
  only), LiDAR map, posed and undistorted camera views, and a calibration check picture.
  Format and walk-through: `docs/RIGS.md`; example: `rigs/examples/smapper-light.toml`.
- `./setup.sh --rig`: the rig environment. It reads ROS 1 and ROS 2 bags with rosbags, so no
  ROS install is needed.
- New data type `rig_file`.
- Sensorloom Studio: inputs of type `rig_file` get a **rigs** menu (`local/rigs`, `rigs/examples`)
  and their file dialog opens there; the **data/in** menu also lists recordings one folder down
  (`data/in/<dataset>/<recording>`). `LOOM_STUDIO_LOAD=<run dir>` opens New run with a run's
  settings.

## 0.6.0 (2026-12-18)

- **New name: Sensorloom** (was 3DvisionHUB / GSP Studio). Everything is renamed, including the
  module protocol, so modules written for an earlier version need the same renames:

  | Before | Now |
  |---|---|
  | `bin/gsp` | `bin/loom` |
  | `gsp-cli`, `gsp-studio`, `gsp-core` | `loom-cli`, `loom-studio`, `loom-core` |
  | `GSP_*` environment variables | `LOOM_*` |
  | `@gsp stage / progress / metric / set / need` lines | `@loom ...` |
  | `lib/gsp.py`, `lib/gsp.sh`, `lib/gsp_*.py` | `lib/loom.py`, `lib/loom.sh`, `lib/loom_*.py` |
  | `~/.config/gsp/machine.toml` | `~/.config/sensorloom/machine.toml` (copied over on first run) |
  | release `gsp-studio-<version>-linux-x86_64.tar.gz` | `sensorloom-<version>-linux-x86_64.tar.gz` |

  `app/desktop/install.sh` removes the old GSP Studio launcher.
- One runner: `bin/loom` now runs `loom-cli` (Rust) instead of its own Python copy of the runner;
  same commands and flags (`bin/loom help` lists them). In a git checkout it builds or rebuilds
  `loom-cli` when needed; `setup.sh` builds it once and installs Rust with rustup if it is missing.
  Release bundles are unchanged (`bin/loom-cli` prebuilt).
- Python tests in `tests/` (no GPU needed): COLMAP model I/O, hold-out split, fit helpers, failure
  classification, runner progress lines.
- Code style: Rust formatted with `cargo fmt` (`app/rustfmt.toml`), Python linted and formatted
  with ruff (`ruff.toml`). CI checks formatting, lint and the Python tests.

## 0.5.0 (2026-12-18)

- `slam.loop2d`: loop matching only tries submap pairs close enough to match and correlates only
  the area a submap can move into; about 2x faster on short walks and close to linear in time
  on long ones (was quadratic).
- `eval.masked_metrics`: images are read on worker threads while the GPU scores, and the colour fit
  runs on the GPU; about 1.7x faster (208 views: 78 s -> 45 s), same scores.
- Releases: only the 3 newest app releases are kept; publishing a new one deletes older
  releases (their git tags stay). The sample dataset release is not affected.
- Sensorloom Studio: the Runs tab refreshes every 5 s when nothing is running (every 0.5 s while a run
  is), re-reads a log only when it changed, and looks up the run's splats only on refresh.

## 0.4.0 (2026-12-16)

- Sample dataset: `scripts/get-sample.sh` downloads a small cut of the CC BY 4.0 single-tree
  dataset (photos with camera poses) into `data/in/sample-tree`.
- New pipeline `colmap_to_splat`: photos with known camera poses straight to a splat, no SfM.
- "Score on held-out views" option in the video and COLMAP pipelines (enables split, render, eval).
- `eval.masked_metrics` runs in the `gs` environment, so scores work without 3DGUT.
- Contributing guide, code of conduct, security policy, issue and pull request templates.
- README shortened to quick start, setup and links; reference material moved to `docs/GUIDE.md`.
- Sample results for the three trainers in `docs/GUIDE.md`, with a held-out photo and render in the README.
- *Open in SuperSplat* serves the file under a random token, so other web pages cannot guess its URL.

## 0.3.0 (2026-12-15)

- Sensorloom Studio: *Choose file* / *Choose folder* for inputs, using the desktop's own dialog.
- Sensorloom Studio: per-step settings fold into *Advanced*, so a first run fits on one screen.
- Sensorloom Studio: *Open in SuperSplat*, *Show file* and *copy path* for every splat a run made.
- README quick start.

## 0.2.0 (2026-12-15)

- First public release: the whole repository plus prebuilt `loom-studio` and `loom-cli`, built on
  Ubuntu 22.04 (glibc 2.35 or newer).
- GPU profiles for 8, 12, 16 and 24 GB cards, picked automatically from the card's memory;
  `TORCH_CUDA_ARCH_LIST` from the card.
- `setup.sh`, `bin/loom doctor` and Sensorloom Studio's Setup tab check what is installed.
- CI builds and tests every push and checks that both runners plan the same runs.
