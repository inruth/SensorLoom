#!/usr/bin/env bash
# Sets up Sensorloom. Just run it: it asks what you need, then downloads and installs everything that is
# missing into this folder and ~/venvs. No administrator rights, no other commands to run before it.
#
#   ./setup.sh              asks, then installs. Safe to run again: to add something, or after a problem
#   ./setup.sh --yes        does not ask: what was chosen before, else videos, photos and headset captures
#
# The answers as options (also without questions; what was installed before stays):
#   --rig                   ROS 1 / ROS 2 recordings: sensor rigs (LiDAR, cameras, IMU) or only a camera; no ROS needed
#   --3dgut                 the trainer NVIDIA 3DGUT (needs an NVIDIA GPU; slow to install)
#   --ros                   only for your own modules that use ROS 2 itself (needs it in /opt/ros); includes --rig
#   --all                   all of the above
#   --cpu                   do not use the NVIDIA GPU (chosen by itself when there is none)
#   --desktop, --no-desktop add Sensorloom Studio to the app menu and the Desktop, or do not
# Folders: --venvs DIR (default ~/venvs), --3dgrut-dir DIR (default ~/src/3dgrut), --cuda DIR (a CUDA 13
# toolkit; default /usr/local/cuda-13.*, else NVIDIA's compiler is downloaded into tools/)
#
# What it does: the runner (loom-cli; built with Rust, unless this is a release), COLMAP, ffmpeg and the CUDA
# compiler (scripts/tools.sh) if they are missing, the Python environments, then a check (bin/loom doctor).
# Folders that are not the default are written to config/local.toml (created if missing, never overwritten).
set -euo pipefail
ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# Versions tested together (CUDA 13; RTX 40 series, and compiled for RTX 50 series)
TORCH="torch==2.14.1 torchvision==0.29.1"
TORCH_BUILD=cu130
GS_PACKAGES="gsplat==1.5.3 torchmetrics==1.8.2 transformers==5.27.1 scikit-image==0.26.0 fast-simplification==0.2.0 pycolmap numpy scipy opencv-python-headless pillow plyfile tqdm joblib ninja setuptools wheel"
RIG_PACKAGES="rosbags==0.11.11 rko-lio==0.4.3 kiss-icp==1.3.0 av==19.1.0 numpy scipy opencv-python-headless pillow"
GRUT_REPO="https://github.com/nv-tlabs/3dgrut.git"
GRUT_COMMIT="dfd3d54c8c612003fb7948443edf7778f2bcd5ec"

# the folders used so far (config/local.toml), else the usual ones
toml() { [ ! -f "$ROOT/config/local.toml" ] || sed -n "s|^ *$1 *= *\"\(.*\)\".*|\1|p" "$ROOT/config/local.toml" 2>/dev/null | sed "s|^~|$HOME|" ; }
venvs="$(toml python | sed -n 's|/3dgs/bin/python$||p' | head -1)"; venvs="${venvs:-$HOME/venvs}"
grut_dir="$(toml THREEDGRUT_DIR)"; grut_dir="${grut_dir:-$HOME/src/3dgrut}"
cuda="$(toml CUDA_HOME)"; [ -x "$cuda/bin/nvcc" ] || cuda=""
yes=0
do_grut=0; do_ros=0; do_rig=0; cpu=0; icon=ask; ask=1; dirs=()
while [ $# -gt 0 ]; do
  case "$1" in
    --yes|-y) ask=0; yes=1 ;;
    --cpu) cpu=1; ask=0 ;;
    --3dgut) do_grut=1; ask=0 ;;
    --ros) do_ros=1; ask=0 ;;
    --rig) do_rig=1; ask=0 ;;
    --all) do_grut=1; do_ros=1; do_rig=1; ask=0 ;;
    --venvs) venvs="$2"; dirs+=("$1" "$2"); shift ;;
    --3dgrut-dir) grut_dir="$2"; dirs+=("$1" "$2"); shift ;;
    --cuda) cuda="$2"; dirs+=("$1" "$2"); shift ;;
    --desktop) icon=yes ;;
    --no-desktop) icon=no ;;
    -h|--help) awk 'NR > 1 { if (!/^#/) exit; print }' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
venvs="$(realpath -m "$venvs")"; grut_dir="$(realpath -m "$grut_dir")"
step() { printf '\n== %s\n' "$*"; }
fail() { printf '\nsetup: %s\n' "$*" >&2; exit 1; }
local_lines=()   # what config/local.toml needs for non-default paths
. "$ROOT/scripts/tools.sh"

# ---- the graphics card
# of several, the one the runner uses (choose_gpu in app/core/src/util.rs): the most memory among those CUDA 13 supports
v="$(toml CUDA_VISIBLE_DEVICES)"; [ -z "$v" ] || export CUDA_VISIBLE_DEVICES="$v"   # goes before the shell's, as in a run
gpu_name=""; arch=""; driver=""; old_gpu=0; driver_old=0; gpu_silent=0
if gpus="$(nvidia-smi --query-gpu=uuid,driver_version,compute_cap,memory.total,name --format=csv,noheader,nounits 2>/dev/null)"; then
  gpu="$(awk -F', ' -v set="${CUDA_VISIBLE_DEVICES+1}" -v visible="${CUDA_VISIBLE_DEVICES:-}" '
    BEGIN { n = split(visible, v, /[ ,]+/); best = -1 }
    { ok = !set
      for (i = 1; i <= n; i++) if (v[i] == NR - 1 "" || v[i] ~ /^MIG-/ || (length(v[i]) > 4 && index($1, v[i]) == 1)) ok = 1
      split($3, cap, "."); rank = $4 + ((cap[1] * 100 + cap[2] >= 705 || $3 !~ /^[0-9]/) ? 1e9 : 0)
      if (ok && rank > best) { best = rank; line = $0 } }
    END { print line }' <<< "$gpus")"
  IFS=, read -r gpu_uuid driver arch gpu_mib gpu_name <<< "${gpu//, /,}"
  if [ -n "$gpu_name" ] && [ "$(wc -l <<< "$gpus")" -gt 1 ] && [[ "${CUDA_VISIBLE_DEVICES:-}" != *MIG-* ]]; then export CUDA_VISIBLE_DEVICES="$gpu_uuid"; fi
fi
if [ -n "$gpu_name" ]; then
  if [[ "$arch" =~ ^[0-9]+\.[0-9]+$ ]] && [ "$(printf '%s\n' "$arch" 7.5 | sort -V | head -1)" != 7.5 ]; then old_gpu=1; fi
  if [ "${driver%%.*}" -lt 580 ] 2>/dev/null; then driver_old=1; fi
elif [ -z "${CUDA_VISIBLE_DEVICES+1}" ]; then   # there is a card, but its driver does not work
  for d in /sys/bus/pci/devices/*; do
    [[ "$(cat "$d/vendor" 2>/dev/null)" = 0x10de && "$(cat "$d/class" 2>/dev/null)" = 0x03* ]] && gpu_silent=1
  done
fi
silent_gpu() {
  echo "There is an NVIDIA card in this computer, but its driver does not answer (nvidia-smi). Install or update the"
  echo "driver (580 or newer; an RTX 50 card needs the one with \"open\" in its name), restart, and run this again."
}

# ---- what was chosen before: the answers to start from, and what an update sets up again
before="$ROOT/config/setup-options"; had=" $(cat "$before" 2>/dev/null || true) "
[[ "$had" != *" --all "* ]] || had+="--rig --3dgut --ros "
had() { [[ "$had" == *" $1 "* ]]; }
if [ "$yes" = 1 ] && [ "$cpu$do_rig$do_grut$do_ros" = 0000 ]; then
  ! had --cpu || cpu=1; ! had --rig || do_rig=1; ! had --3dgut || do_grut=1
fi
! had --ros || do_ros=1   # not asked about: remembered, it stays

# ---- the questions (only in a terminal, and when no option answered them)
yesno() {   # yesno QUESTION Y|N: the default is what Enter answers
  local a hint="[y/N]"; [ "$2" = N ] || hint="[Y/n]"
  while true; do
    printf '%s %s ' "$1" "$hint"
    read -r a <&3 || exit 1
    case "${a:-$2}" in [Yy]*) return 0 ;; [Nn]*) return 1 ;; *) echo "Please answer y or n." ;; esac
  done
}
apt_install() {   # apt_install PACKAGE "WHAT IS MISSING": asks, then installs it; the caller checks if it is there now
  [ "$ask" = 1 ] && command -v apt-get >/dev/null || return 0
  yesno "$2 Install it now (sudo apt-get install $1; asks for your password)?" Y || return 0
  local sudo=sudo; [ "$(id -u)" != 0 ] || sudo=""   # a container may not have it
  $sudo apt-get update <&3 || true   # a new system may not have the package lists yet, or old ones
  $sudo apt-get install -y "$1" <&3 || true
}
was() { if had "$1"; then echo Y; else echo N; fi; }
[ "$ask" = 1 ] && [ -t 1 ] && { exec 3</dev/tty; } 2>/dev/null || ask=0
# before, --ros was for bags with one camera, which the rig environment reads now
[ "$do_ros" = 0 ] || [ "$ask" = 1 ] || do_rig=1
if [ "$ask" = 1 ]; then
  printf '\nSensorloom setup\n\n'
  if [ -z "$gpu_name" ]; then
    echo "Graphics card:  no NVIDIA card found. The processor is used: slower, with smaller pictures."
    if [ "$gpu_silent" = 1 ]; then silent_gpu; else echo "                (There is one? Install its driver first, restart, and run this again.)"; fi
  elif [ "$old_gpu" = 1 ]; then
    echo "Graphics card:  $gpu_name is too old (GTX 16 / RTX 20 series or newer). The processor is used."
  else
    echo "Graphics card:  $gpu_name"
    [ "$driver_old" = 0 ] || echo "                Its driver $driver is too old: update it to 580 or newer, or training will not start."
  fi
  echo "Free space:     $(df -h --output=avail "$ROOT" | tail -1 | tr -d ' ') (needs about 15 GB)"
  printf '\nVideos, photos and headset captures always work. What else do you need?\n(Enter takes the answer in capitals; run ./setup.sh again to add something later.)\n\n'
  if had --rig || had --ros; then d=Y; else d=N; fi
  if yesno "ROS recordings: sensor rigs (LiDAR + cameras), or only a camera (ROS itself is not needed)?" "$d"; then do_rig=1; fi
  if [ -n "$gpu_name" ] && [ "$old_gpu" = 0 ]; then
    if had --cpu; then d=N; else d=Y; fi
    if ! yesno "Use the graphics card for training?" "$d"; then cpu=1; fi
    if [ "$cpu" = 0 ] && yesno "NVIDIA 3DGUT, a third trainer for wide-angle lenses (some GB more, takes a while to install)?" "$(was --3dgut)"; then do_grut=1; fi
  fi
  if [ "$icon" = ask ] && [ -z "${LOOM_INSTALLER:-}" ]; then
    if yesno "Add Sensorloom Studio to the app menu and the Desktop?" Y; then icon=yes; else icon=no; fi
  fi
  printf '\n'
  yesno "Install now? Missing programs are downloaded (several GB the first time)." Y || { echo "Nothing was changed."; [ -z "${LOOM_INSTALLER:-}" ] || exit 3; exit 0; }   # 3: scripts/install.sh has to know
fi

# remembered, so updates (scripts/install.sh) set up the same again; parts installed before stay
opts=(); [ "$cpu" = 0 ] || opts+=(--cpu)
if [ "$do_rig" = 1 ] || { [ "$ask" = 0 ] && had --rig; }; then opts+=(--rig); fi
if [ "$cpu" = 0 ] && { [ "$do_grut" = 1 ] || { [ "$ask" = 0 ] && had --3dgut; }; }; then opts+=(--3dgut); fi
[ "$do_ros" = 0 ] || opts+=(--ros)
mkdir -p "$ROOT/config" && echo "${opts[*]}${dirs[*]:+ ${dirs[*]}}" > "$before"

# ---- preflight
step "Checking the basics"
[ "$(uname -m)" = x86_64 ] || fail "this is a $(uname -m) computer; Sensorloom needs a 64-bit Intel or AMD one (x86_64)"
unset PYTHONHOME PYTHONPATH   # another program's Python would get in the way of the environments
command -v curl >/dev/null || fail "curl not found. Install it first: sudo apt install curl"
if [ "$cpu" = 0 ] && [ -z "$gpu_name" ]; then
  echo "No NVIDIA GPU found (nvidia-smi): setting up for the CPU. With a GPU, install its driver and run this again."
  [ "$gpu_silent" = 0 ] || silent_gpu
  cpu=1
elif [ "$cpu" = 0 ] && [ "$old_gpu" = 1 ]; then
  echo "$gpu_name is too old for CUDA 13 (it needs a GTX 16 / RTX 20 series card or newer): setting up for the CPU."
  cpu=1
fi
if [ "$cpu" = 1 ]; then
  [ "$do_grut" = 0 ] || fail "--3dgut needs an NVIDIA GPU (GTX 16 / RTX 20 series or newer)"
  # with a GPU here, --cpu is a choice the runner has to know about (it sees by itself that one is too old)
  [ "$old_gpu" = 1 ] || [ -z "$gpu_name" ] || local_lines+=("[defaults]" 'platform = "cpu"')
  TORCH_BUILD=cpu
else
  echo "GPU: $gpu_name, $arch"
  [ "$driver_old" = 0 ] || echo "note: NVIDIA driver $driver is too old for CUDA 13: training needs 580 or newer. Update it, then restart the computer."
fi
if [ "$cpu" = 0 ] && [[ "$venvs" = *" "* ]]; then
  fail "the folder for the Python environments has a space in its name ($venvs), and the GPU code cannot be compiled there. Choose another: --venvs DIR"
fi
if [ ! -x "$venvs/3dgs/bin/python" ]; then   # first time
  need=6; [ "$cpu" = 1 ] || need=$((15 + 12 * do_grut))
  mkdir -p "$venvs"
  for d in "$ROOT" "$venvs"; do
    free="$(df -k --output=avail "$d" | tail -1)"
    [ "$free" -ge $((need * 1048576)) ] || { echo "note: only $((free / 1048576)) GB free in $d; the setup needs about $need GB in all and may stop half way."; break; }
  done
fi
if [ "$do_grut" = 1 ] && ! command -v git >/dev/null; then   # now, not after the long downloads
  apt_install git "Git is missing (3DGUT is downloaded with it)."
  command -v git >/dev/null || fail "--3dgut needs git. Install it first: sudo apt update && sudo apt install git"
fi
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv >/dev/null; then
  step "Installing uv (the Python package manager) for this user"
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi

# ---- the runner: bin/loom runs loom-cli (Rust); a release bundle ships it prebuilt
if [ ! -x "$ROOT/bin/loom-cli" ]; then
  step "Building the runner (loom-cli, Rust; a minute or two the first time)"
  export PATH="$HOME/.cargo/bin:$PATH"
  command -v cc >/dev/null || apt_install build-essential "The C compiler is missing."
  command -v cc >/dev/null || fail "no C compiler (Rust needs one to link). Install it first: sudo apt update && sudo apt install build-essential"
  if ! command -v cargo >/dev/null; then
    command -v curl >/dev/null || fail "curl not found: sudo apt install curl"
    echo "Rust not found: installing it for this user with rustup (into ~/.rustup and ~/.cargo; your shell profile is not changed)"
    curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path
  fi
  cargo build --release --locked -p loom-cli -p loom-raster --manifest-path "$ROOT/app/Cargo.toml"
fi

# ---- COLMAP, ffmpeg and the CUDA compiler, where this computer has none that fit
kind=gpu; [ "$cpu" = 0 ] || kind=cpu
colmap_ok $kind || get_colmap $kind
PATH="$ROOT/tools/bin:$PATH" command -v ffmpeg >/dev/null || get_ffmpeg
base_path="$PATH"
grut_other_card=0
grut_ready() {   # complete, and the version this Sensorloom wants: its installer builds for many minutes each time
  [ "$(git -C "$grut_dir" rev-parse HEAD 2>/dev/null)" = "$GRUT_COMMIT" ] || return 1
  [ -x "$grut_dir/.venv/bin/slangc" ] || return 1   # its last step, which an installation that broke off lacks
  "$grut_dir/.venv/bin/python" -c 'import torch, tinycudann, ppisp, fused_ssim' >/dev/null 2>&1 || return 1
  # built for the card that is here now?
  local said; said="$("$grut_dir/.venv/bin/python" -c 'import torch, fused_ssim; x = torch.rand(1, 3, 32, 32, device="cuda"); fused_ssim.fused_ssim(x, x)' 2>&1 || true)"
  [[ "$said" != *"no kernel image"* ]] || { grut_other_card=1; return 1; }
}
# does this CUDA compiler take this computer's C++ compiler (a new distribution's can be too new)? 3DGUT: GCC 14 or older
compiles() {
  local t rc=0; t="$(mktemp -d)"
  printf '#include <vector>\n__global__ void f(int *x) { *x = 1; }\nint main() { std::vector<int> v(1); return v[0]; }\n' > "$t/a.cu"
  (cd "$t" && PATH="$1/bin:$PATH" "$1/bin/nvcc" ${CC:+-ccbin "$CC"} -std=c++20 -c a.cu -o a.o >/dev/null 2>&1) || rc=1
  rm -rf "$t"
  if [ "$rc" = 0 ] && [ "$do_grut" = 1 ] && [ "$(PATH="$1/bin:$PATH" "${CXX:-g++}" -dumpversion | cut -d. -f1)" -ge 15 ]; then
    ls /usr/bin/g++-1[1-4] >/dev/null 2>&1 || grut_ready || rc=1
  fi
  return "$rc"
}
if [ "$cpu" = 0 ]; then
  if [ -z "$cuda" ]; then
    if [ -f "$ROOT/tools/cuda/sensorloom.txt" ]; then cuda="$ROOT/tools/cuda"   # as the runner chooses
    elif [ -x /usr/local/cuda-13.1/bin/nvcc ]; then cuda=/usr/local/cuda-13.1
    else cuda="$(ls -d /usr/local/cuda-13.* 2>/dev/null | sort -V | tail -1 || true)"; fi
    if [ ! -x "$cuda/bin/nvcc" ] || [ "$cuda" = "$ROOT/tools/cuda" ] || ! command -v g++ >/dev/null || ! compiles "$cuda"; then
      [[ "$ROOT" != *" "* ]] || fail "the CUDA compiler does not work in a folder with a space in its name. Move this folder, then run setup.sh again: $ROOT"
      get_cuda "$([ "$do_grut" = 0 ] || echo 3dgut)"; cuda="$ROOT/tools/cuda"
    fi
  elif [ -x "$cuda/bin/nvcc" ] && command -v g++ >/dev/null && ! compiles "$cuda"; then
    fail "the CUDA compiler in $cuda does not work with this computer's C++ compiler ($(g++ --version | head -1)). Leave out --cuda, or remove CUDA_HOME from config/local.toml, to have a fitting pair downloaded."
  fi
  [ -x "$cuda/bin/nvcc" ] || fail "no CUDA toolkit in $cuda (no bin/nvcc). Leave out --cuda to have NVIDIA's compiler downloaded."
  cuda_release="$("$cuda/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
  [ "${cuda_release%%.*}" = 13 ] || fail "needs CUDA 13 (any 13.x), but $cuda is CUDA ${cuda_release:-of an unknown version}. Leave out --cuda to have the right one downloaded."
  echo "CUDA compiler: $cuda_release in $cuda"
  case "$cuda" in /usr/local/cuda-13.1|"$ROOT/tools/cuda") ;; *) local_lines+=("[env]" "CUDA_HOME = \"$cuda\"") ;; esac
fi

[ "$cpu" = 1 ] || export CUDA_HOME="$cuda" PATH="$cuda/bin:$PATH" TORCH_CUDA_ARCH_LIST="$arch"

# ---- gs venv
gs="$venvs/3dgs"
step "gs venv: $gs"
[ -x "$gs/bin/python" ] || uv venv --python 3.12 "$gs"
# with its build (+cpu, +cu130): else the other one counts as installed, e.g. after a GPU was added
uv pip install --python "$gs/bin/python" $(printf "%s+$TORCH_BUILD " $TORCH) --index-url "https://download.pytorch.org/whl/$TORCH_BUILD"
# before 0.12 it was opencv-python, which needs libraries of a desktop; the two share their files
! uv pip show -q --python "$gs/bin/python" opencv-python >/dev/null 2>&1 || uv pip uninstall --python "$gs/bin/python" opencv-python opencv-python-headless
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
grut_git() {   # git in its folder, again when the download breaks off
  local try
  for try in 1 2 3 4; do
    if git -C "$grut_dir" "$@"; then return; fi
    [ "$try" = 4 ] || { echo "the download broke off; trying again"; sleep 5; }
  done
  fail "could not download 3DGUT from GitHub; run this again"
}
if [ "$do_grut" = 1 ] && grut_ready; then
  step "3DGUT: $grut_dir is up to date"
  [ "$grut_dir" = "$HOME/src/3dgrut" ] || local_lines+=("[env]" "THREEDGRUT_DIR = \"$grut_dir\"")
elif [ "$do_grut" = 1 ]; then
  step "3DGUT: $grut_dir"
  if [ ! -d "$grut_dir/.git" ] || ! git -C "$grut_dir" rev-parse -q --verify HEAD >/dev/null 2>&1; then   # also after a download that broke off
    # this version only, without its history of some hundred MB
    git init -q "$grut_dir"
    grut_git fetch --depth 1 "$GRUT_REPO" "$GRUT_COMMIT"
    git -C "$grut_dir" checkout -q "$GRUT_COMMIT"
  fi
  grut_git submodule update --init --recursive
  # its installer would keep the parts compiled for the old card, and the card's version that the environment remembers
  [ "$grut_other_card" = 0 ] || rm -rf "$grut_dir/.venv"
  # its installer takes 13.0 only, though any 13.x toolkit works with the cu130 torch it installs
  sed -i 's/^\( *\)13\.0\.2 | 13\.0 | 13)/\113 | 13.*)/' "$grut_dir/scripts/cuda_helper.sh"
  # Kaolin does not build with CUDA 13 on every system, and only 3dgrut's own demo viewer needs it
  sed -i -e '/^# Step 7: Build Kaolin/,/^# Step 8:/d' -e '/import kaolin/d' "$grut_dir/install_env_uv.sh"
  # not every system has `which` and wget
  sed -i -e 's/\$(which /$(command -v /g' -e 's/^\( *\)wget -O /\1curl -fL --retry 8 --retry-all-errors --retry-delay 3 --speed-limit 20000 --speed-time 20 -C - -o /' "$grut_dir"/install_env_uv.sh "$grut_dir"/scripts/*.sh
  for t in /tmp/slang-*-linux-*.tar.gz; do   # it would use a download that broke off again and again
    [ ! -f "$t" ] || tar -tzf "$t" >/dev/null 2>&1 || rm -f "$t"
  done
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
  # the downloaded linker does not look where the driver's libcuda is; the toolkit's stub is for linking only
  stubs="$cuda/targets/x86_64-linux/lib/stubs"; [ -d "$stubs" ] || stubs="$cuda/lib64/stubs"
  (cd "$grut_dir" && CC="$grut_cc" CXX="$grut_cxx" LDFLAGS="-L$stubs ${LDFLAGS:-}" ./install_env_uv.sh)
  [ "$grut_dir" = "$HOME/src/3dgrut" ] || local_lines+=("[env]" "THREEDGRUT_DIR = \"$grut_dir\"")
fi

if [ "$do_grut" = 1 ] && uv pip show -q --python "$grut_dir/.venv/bin/python" opencv-python >/dev/null 2>&1; then
  # the one it installs needs libraries of a desktop, which a server lacks
  v="$(uv pip show --python "$grut_dir/.venv/bin/python" opencv-python 2>/dev/null | sed -n 's/^Version: //p')"
  uv pip uninstall --python "$grut_dir/.venv/bin/python" opencv-python
  uv pip install --python "$grut_dir/.venv/bin/python" --no-deps --reinstall "opencv-python-headless==$v"
fi

# ---- rig venv
if [ "$do_rig" = 1 ]; then
  rig="$venvs/rig"
  step "rig venv: $rig (rosbags, rko-lio, KISS-ICP)"
  [ -x "$rig/bin/python" ] || uv venv --python 3.12 "$rig"
  uv pip install --python "$rig/bin/python" $RIG_PACKAGES
  [ "$rig" = "$HOME/venvs/rig" ] || local_lines+=("[runtimes.rig]" "python = \"$rig/bin/python\"")
fi

# ---- ros venv: only for people's own modules
if [ "$do_ros" = 1 ]; then
  distro="$(ls /opt/ros 2>/dev/null | sort | tail -1 || true)"
  if [ -z "$distro" ] || [ ! -f "/opt/ros/$distro/setup.bash" ]; then
    echo "note: ROS 2 is not in /opt/ros, so nothing was set up for your own modules that use it (--ros). ROS recordings work without it. If you need it, install ROS 2 (docs.ros.org) and run this again; if not, remove --ros from config/setup-options."
    do_ros=0
  fi
fi
if [ "$do_ros" = 1 ]; then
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
  if [ -e "$ROOT/config/local.toml" ] && ! printf '%s\n' "${local_lines[@]}" | grep -vxFf "$ROOT/config/local.toml" | grep -q .; then
    :   # has it all
  elif [ -e "$ROOT/config/local.toml" ]; then
    step "config/local.toml exists; make sure it has:"
    echo "$merged"
  else
    { echo "# Written by setup.sh: this machine's paths (git-ignored)."; echo; echo "$merged"; } > "$ROOT/config/local.toml"
    step "Wrote config/local.toml"
    cat "$ROOT/config/local.toml"
  fi
fi

rm -f "$ROOT/config/setup-unfinished"   # from scripts/install.sh
step "Checking every module (bin/loom doctor)"
left_out=(-e '')   # what was not chosen is no problem
[ -x "$venvs/rig/bin/python" ] || left_out+=(-e 's/^MISSING  \([^ ]*\)  rig runtime: .*/-        \1  not chosen (ROS recordings: --rig)/')
[ -x "$grut_dir/.venv/bin/python" ] || left_out+=(-e 's/^MISSING  \([^ ]*\)  grut runtime: .*/-        \1  not chosen (3DGUT)/')
[ -x "$venvs/ros/bin/python" ] || left_out+=(-e 's/^MISSING  \([^ ]*\)  ros runtime: .*/-        \1  not chosen (ROS 2 for your own modules: --ros)/')
"$ROOT/bin/loom" doctor | sed "${left_out[@]}" || true

# ---- Sensorloom Studio in the app menu and on the Desktop
launch="$ROOT/app/desktop/loom-studio-launch"
entry="${XDG_DATA_HOME:-$HOME/.local/share}/applications/loom-studio.desktop"
if [ "$icon" = ask ]; then
  icon=no
  if grep -qsF "Exec=\"$launch\"" "$entry"; then
    printf '\nSensorloom Studio is in the app menu.\n'
  elif [ "$yes" = 0 ] && [ -t 0 ] && [ -t 1 ] && [ -z "${LOOM_INSTALLER:-}" ]; then   # scripts/install.sh adds it itself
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
  if PATH="$HOME/.cargo/bin:$base_path" "$ROOT/app/desktop/install.sh"; then
    start="Sensorloom Studio in the app menu"
  else
    echo "The icon was not added (see above); everything else is set up. Try again with: app/desktop/install.sh"
  fi
fi
if [ "$cpu" = 0 ] && [ "$driver_old" = 1 ]; then
  printf '\nIMPORTANT: update the NVIDIA driver (%s) to 580 or newer and restart the computer. Until then training does not start.\n' "$driver"
fi
cat <<EOF

Done. If a step above is marked MISSING, it says what it still needs; run ./setup.sh again to add a part.
Start the app:   $start
or the runner:   bin/loom pipeline pipelines/video_to_splat.toml --input video=<your video>
EOF
if [ "$ask" = 1 ] && [ "$icon" = yes ] && [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && yesno "Open Sensorloom Studio now?" Y; then
  setsid "$launch" >/dev/null 2>&1 < /dev/null &
fi
