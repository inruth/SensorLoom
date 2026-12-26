#!/usr/bin/env bash
# Builds the runner (loom-cli; installs Rust with rustup if needed, unless this is a release bundle
# with bin/loom-cli), sets up the Python environments the modules run in, then checks the machine
# (bin/loom doctor).
#
#   ./setup.sh              gs venv: torch (CUDA 13), the Inria rasterizers from vendor/, gsplat,
#                           pycolmap, opencv ... (enough for video -> splat with Inria 3DGS or gsplat)
#   ./setup.sh --cpu        without an NVIDIA GPU (also chosen when there is none): CPU torch, gsplat and
#                           Sensorloom's own CPU rasterizer; no CUDA toolkit needed
#   ./setup.sh --3dgut      also NVIDIA 3DGUT (clones 3dgrut, runs its installer; slow: builds kaolin)
#   ./setup.sh --rig        also the rig venv for sensor rigs from a rig file (LiDAR, cameras, IMU;
#                           reads ROS 1 / ROS 2 bags without a ROS install)
#   ./setup.sh --ros        also the ros venv for ROS 2 bags (needs ROS 2 installed in /opt/ros)
#   ./setup.sh --all        all of the above
#
# Options: --venvs DIR (default ~/venvs), --3dgrut-dir DIR (default ~/src/3dgrut),
#          --cuda DIR (default /usr/local/cuda-13.1, else the newest /usr/local/cuda-13.*)
#          --desktop / --no-desktop: add Sensorloom Studio to the app menu and the Desktop, or do not
#          (without either, it asks at the end when run in a terminal)
# Safe to rerun: existing venvs are reused and only missing packages are installed.
# Non-default paths are written to config/local.toml (created if missing, never overwritten).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# Versions tested together (CUDA 13; RTX 40 series, and compiled for RTX 50 series)
TORCH="torch==2.14.1 torchvision==0.29.1"
TORCH_BUILD=cu130
GS_PACKAGES="gsplat==1.5.3 torchmetrics==1.8.2 pycolmap numpy scipy opencv-python pillow plyfile tqdm joblib ninja setuptools wheel"
RIG_PACKAGES="rosbags==0.11.11 rko-lio==0.4.3 kiss-icp==1.3.0 av==19.1.0 numpy scipy opencv-python-headless pillow"
GRUT_REPO="https://github.com/nv-tlabs/3dgrut.git"
GRUT_COMMIT="dfd3d54"

venvs="$HOME/venvs"; grut_dir="$HOME/src/3dgrut"; cuda=""
do_grut=0; do_ros=0; do_rig=0; cpu=0; icon=ask
setup_args=("$@")
while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) cpu=1 ;;
    --3dgut) do_grut=1 ;;
    --ros) do_ros=1 ;;
    --rig) do_rig=1 ;;
    --all) do_grut=1; do_ros=1; do_rig=1 ;;
    --venvs) venvs="$2"; shift ;;
    --3dgrut-dir) grut_dir="$2"; shift ;;
    --cuda) cuda="$2"; shift ;;
    --desktop) icon=yes ;;
    --no-desktop) icon=no ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
venvs="$(realpath -m "$venvs")"; grut_dir="$(realpath -m "$grut_dir")"
# remembered, so updates (scripts/install.sh) set up the same environments again
mkdir -p "$ROOT/config" && printf '%s\n' "${setup_args[*]}" > "$ROOT/config/setup-options"

step() { printf '\n== %s\n' "$*"; }
fail() { printf '\nsetup: %s\n' "$*" >&2; exit 1; }
local_lines=()   # what config/local.toml needs for non-default paths

# ---- preflight
step "Checking the basics"
if [ "$cpu" = 0 ] && ! nvidia-smi >/dev/null 2>&1; then
  echo "No NVIDIA GPU found (nvidia-smi): setting up for the CPU. With a GPU, install its driver and run this again."
  cpu=1
fi
old_gpu=0
if [ "$cpu" = 0 ]; then
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
  if [[ "$cap" =~ ^[0-9]+\.[0-9]+$ ]] && [ "$(printf '%s\n' "$cap" 7.5 | sort -V | head -1)" != 7.5 ]; then
    echo "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) is too old for CUDA 13 (it needs a GTX 16 / RTX 20 series card or newer): setting up for the CPU."
    cpu=1; old_gpu=1
  fi
fi
if [ "$cpu" = 1 ]; then
  [ "$do_grut" = 0 ] || fail "--3dgut needs an NVIDIA GPU (GTX 16 / RTX 20 series or newer)"
  # with a GPU here, --cpu is a choice the runner has to know about (it sees by itself that one is too old)
  [ "$old_gpu" = 1 ] || ! nvidia-smi >/dev/null 2>&1 || local_lines+=("[defaults]" 'platform = "cpu"')
  TORCH_BUILD=cpu
else
gpu="$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader | head -1)"
arch="$(echo "$gpu" | awk -F', ' '{print $NF}')"
echo "GPU: $gpu"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
[ "${driver%%.*}" -ge 580 ] 2>/dev/null || echo "note: NVIDIA driver $driver is too old for CUDA 13: training needs 580 or newer. Update it, then restart the computer."
if [ -z "$cuda" ]; then
  if [ -x /usr/local/cuda-13.1/bin/nvcc ]; then cuda=/usr/local/cuda-13.1
  else cuda="$(ls -d /usr/local/cuda-13.* 2>/dev/null | sort -V | tail -1 || true)"; fi
fi
[ -n "$cuda" ] && [ -x "$cuda/bin/nvcc" ] || fail "CUDA 13 toolkit not found (looked for /usr/local/cuda-13.*). Install it from NVIDIA, or pass --cuda DIR."
"$cuda/bin/nvcc" --version | tail -1
cuda_release="$("$cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
[ "${cuda_release%%.*}" = 13 ] || fail "needs CUDA 13 (any 13.x), but $cuda is CUDA ${cuda_release:-of an unknown version}. Install a CUDA 13 toolkit from NVIDIA (it can sit next to this one), or pass its folder with --cuda DIR."
[ "$cuda" = /usr/local/cuda-13.1 ] || local_lines+=("[env]" "CUDA_HOME = \"$cuda\"")
fi
command -v uv >/dev/null || fail "uv not found. Install it (https://docs.astral.sh/uv/), e.g.: curl -LsSf https://astral.sh/uv/install.sh | sh"
for t in ffmpeg colmap; do
  command -v $t >/dev/null || echo "note: $t not found on PATH (needed later: ffmpeg for videos, colmap for poses; see bin/loom doctor)"
done

# ---- the runner: bin/loom runs loom-cli (Rust); a release bundle ships it prebuilt
if [ ! -x "$ROOT/bin/loom-cli" ]; then
  step "Building the runner (loom-cli, Rust; a minute or two the first time)"
  export PATH="$HOME/.cargo/bin:$PATH"
  if ! command -v cargo >/dev/null; then
    command -v cc >/dev/null || fail "no C compiler (Rust needs one to link): sudo apt install build-essential"
    command -v curl >/dev/null || fail "curl not found: sudo apt install curl"
    echo "Rust not found: installing it for this user with rustup (into ~/.rustup and ~/.cargo; your shell profile is not changed)"
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
  fi
  cargo build --release --locked -p loom-cli -p loom-raster --manifest-path "$ROOT/app/Cargo.toml"
fi

[ "$cpu" = 1 ] || export CUDA_HOME="$cuda" PATH="$cuda/bin:$PATH" TORCH_CUDA_ARCH_LIST="$arch"

# ---- gs venv
gs="$venvs/3dgs"
step "gs venv: $gs"
[ -x "$gs/bin/python" ] || uv venv --python 3.12 "$gs"
# with its build (+cpu, +cu130): else the other one counts as installed, e.g. after a GPU was added
uv pip install --python "$gs/bin/python" $(printf "%s+$TORCH_BUILD " $TORCH) --index-url "https://download.pytorch.org/whl/$TORCH_BUILD"
uv pip install --python "$gs/bin/python" $GS_PACKAGES
if [ "$cpu" = 0 ]; then
  step "Building the Inria rasterizers from vendor/ for sm_$arch (a few minutes)"
  sub="$ROOT/vendor/gaussian-splatting/submodules"
  uv pip install --python "$gs/bin/python" --no-build-isolation \
    "$sub/diff-gaussian-rasterization" "$sub/simple-knn" "$sub/fused-ssim"
  # gsplat compiles its CUDA code on first use: do it now, so that a problem shows here and not in a run
  step "Compiling gsplat's CUDA code (a few minutes the first time)"
  PATH="$PATH:$gs/bin" "$gs/bin/python" -c 'from gsplat.cuda._backend import _C; assert _C, "no CUDA toolkit found"' \
    || fail "gsplat's CUDA code did not compile (see above)"
fi
[ "$gs" = "$HOME/venvs/3dgs" ] || local_lines+=("[runtimes.gs]" "python = \"$gs/bin/python\"")

# ---- 3DGUT
if [ "$do_grut" = 1 ]; then
  step "3DGUT: $grut_dir"
  if [ ! -d "$grut_dir/.git" ]; then
    git clone "$GRUT_REPO" "$grut_dir"
    git -C "$grut_dir" checkout -q "$GRUT_COMMIT"
  fi
  # its installer takes 13.0 only, though any 13.x toolkit works with the cu130 torch it installs
  sed -i 's/^\( *\)13\.0\.2 | 13\.0 | 13)/\113 | 13.*)/' "$grut_dir/scripts/cuda_helper.sh"
  # Kaolin does not build with CUDA 13 on every system, and only 3dgrut's own demo viewer needs it
  sed -i -e '/^# Step 7: Build Kaolin/,/^# Step 8:/d' -e '/import kaolin/d' "$grut_dir/install_env_uv.sh"
  # tiny-cuda-nn does not compile with GCC 15 or newer
  grut_cc="${CC:-gcc}"; grut_cxx="${CXX:-g++}"
  if [ "$("$grut_cc" -dumpversion | cut -d. -f1)" -ge 15 ]; then
    grut_cc=""
    for v in 14 13 12 11; do
      if command -v "gcc-$v" >/dev/null && command -v "g++-$v" >/dev/null; then
        grut_cc="$(command -v "gcc-$v")"; grut_cxx="$(command -v "g++-$v")"; break
      fi
    done
    [ -n "$grut_cc" ] || fail "3DGUT needs GCC 14 or older: sudo apt install gcc-13 g++-13, then run this again"
  fi
  echo "compiler: $grut_cc"
  (cd "$grut_dir" && CC="$grut_cc" CXX="$grut_cxx" ./install_env_uv.sh)
  [ "$grut_dir" = "$HOME/src/3dgrut" ] || local_lines+=("[env]" "THREEDGRUT_DIR = \"$grut_dir\"")
fi

# ---- rig venv
if [ "$do_rig" = 1 ]; then
  rig="$venvs/rig"
  step "rig venv: $rig (rosbags, rko-lio, KISS-ICP)"
  [ -x "$rig/bin/python" ] || uv venv --python 3.12 "$rig"
  uv pip install --python "$rig/bin/python" $RIG_PACKAGES
  [ "$rig" = "$HOME/venvs/rig" ] || local_lines+=("[runtimes.rig]" "python = \"$rig/bin/python\"")
fi

# ---- ros venv
if [ "$do_ros" = 1 ]; then
  distro="$(ls /opt/ros 2>/dev/null | sort | tail -1 || true)"
  [ -n "$distro" ] && [ -f "/opt/ros/$distro/setup.bash" ] || fail "ROS 2 not found in /opt/ros: install it first (docs.ros.org), then rerun with --ros."
  ros="$venvs/ros"
  step "ros venv: $ros (ROS 2 $distro, system Python + av)"
  [ -x "$ros/bin/python" ] || uv venv --system-site-packages --python /usr/bin/python3 "$ros"
  uv pip install --python "$ros/bin/python" av
  /usr/bin/python3 -c 'import cv2, scipy, yaml' 2>/dev/null \
    || echo "note: install opencv, scipy and yaml for the system Python, e.g. sudo apt install python3-opencv python3-scipy python3-yaml"
  [ "$ros" = "$HOME/venvs/ros" ] || local_lines+=("[runtimes.ros]" "python = \"$ros/bin/python\"")
  [ "$distro" = lyrical ] || local_lines+=("[runtimes.ros]" "source = [\"/opt/ros/$distro/setup.bash\"]")
fi

# ---- config/local.toml for non-default paths
if [ ${#local_lines[@]} -gt 0 ]; then
  # merge repeated table headers: keep each table once, in first-seen order
  merged="$(printf '%s\n' "${local_lines[@]}" | awk '/^\[/{t=$0; if(!(t in seen)){seen[t]=1; order[++n]=t}; next} {body[t]=body[t] $0 "\n"} END{for(i=1;i<=n;i++){printf "%s\n%s\n", order[i], body[order[i]]}}')"
  if [ -e "$ROOT/config/local.toml" ]; then
    step "config/local.toml exists; make sure it has:"
    echo "$merged"
  else
    { echo "# Written by setup.sh: this machine's paths (git-ignored)."; echo; echo "$merged"; } > "$ROOT/config/local.toml"
    step "Wrote config/local.toml"
    cat "$ROOT/config/local.toml"
  fi
fi

step "Checking every module (bin/loom doctor)"
"$ROOT/bin/loom" doctor || true

# ---- Sensorloom Studio in the app menu and on the Desktop
launch="$ROOT/app/desktop/loom-studio-launch"
entry="${XDG_DATA_HOME:-$HOME/.local/share}/applications/loom-studio.desktop"
if [ "$icon" = ask ]; then
  icon=no
  if grep -qsF "Exec=\"$launch\"" "$entry"; then
    printf '\nSensorloom Studio is in the app menu.\n'
  elif [ -t 0 ] && [ -t 1 ] && [ -z "${LOOM_INSTALLER:-}" ]; then   # scripts/install.sh adds it itself
    q="Add Sensorloom Studio to the app menu and the Desktop?"
    [ ! -e "$entry" ] || q="The Sensorloom Studio icon opens another folder. Make it open this one?"
    [ -x "$ROOT/bin/loom-studio" ] || q="$q (builds the app first, a few minutes the first time)"
    printf '\n'
    read -r -p "$q [Y/n] " answer || answer=n
    case "$answer" in ""|[Yy]*) icon=yes ;; esac
  fi
fi
start="cd app && cargo build --release && ./target/release/loom-studio"
[ ! -x "$ROOT/bin/loom-studio" ] || start="bin/loom-studio"
if [ "$icon" = yes ]; then
  step "Adding Sensorloom Studio to the app menu and the Desktop"
  if PATH="$HOME/.cargo/bin:$PATH" "$ROOT/app/desktop/install.sh"; then
    start="Sensorloom Studio in the app menu"
  else
    echo "The icon was not added (see above); everything else is set up. Try again with: app/desktop/install.sh"
  fi
fi
cat <<EOF

Done. Steps marked MISSING above list what they still need.
Start the app:   $start
or the runner:   bin/loom pipeline pipelines/video_to_splat.toml --input video=<your video>
EOF
