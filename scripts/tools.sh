# Ready-made COLMAP, ffmpeg and CUDA compiler for setup.sh, into tools/ of this folder: no administrator
# rights, nothing to compile, nothing outside the folder. From conda-forge, with micromamba (one file).
# Sourced by setup.sh, which sets ROOT and has step() and fail(). The runner finds them by itself:
# tools/bin is first on PATH, and tools/cuda is the CUDA_HOME (app/core/src/context.rs).

MAMBA_URL="https://github.com/mamba-org/micromamba-releases/releases/download/2.10.0-1/micromamba-linux-64"
MAMBA_SHA=73ffc9f5294c552c6abf3c647a014e3076a19e6dccd01286302e923a1cba9d1d
COLMAP_VERSION=4.2.1

# get_tool NAME WHICH "WHAT IT IS" PACKAGE...: into tools/NAME, unless WHICH is there already
get_tool() {
  local name="$1" which="$2" what="$3" dir="$ROOT/tools/$1" mamba="$ROOT/tools/micromamba"; shift 3
  [ "$(cat "$dir/sensorloom.txt" 2>/dev/null)" != "$which" ] || return 0
  step "Downloading $what"
  mkdir -p "$ROOT/tools/bin"
  if ! echo "$MAMBA_SHA  $mamba" | sha256sum -c --quiet - >/dev/null 2>&1; then
    curl -fsSL --retry 5 --retry-all-errors -o "$mamba" "$MAMBA_URL" || fail "could not download $MAMBA_URL (is there an internet connection?)"
    echo "$MAMBA_SHA  $mamba" | sha256sum -c --quiet - || fail "the download of micromamba is damaged; run this again"
    chmod +x "$mamba"
  fi
  rm -rf "$dir"   # another version, or a download that was stopped
  # CONDA_OVERRIDE_CUDA: the CUDA that the packages may expect, also where the driver cannot be asked
  MAMBA_ROOT_PREFIX="$ROOT/tools/mamba" CONDA_OVERRIDE_CUDA=13.0 "$mamba" create -y -q --no-rc \
    --override-channels -c conda-forge -p "$dir" "$@" || fail "could not install $what (see above); run this again"
  rm -rf "$ROOT/tools/mamba"   # the downloaded packages, some GB
  case "$name" in
    cuda)
      # conda keeps the headers in a folder that only its own compiler looks into
      local x
      for x in "$dir"/targets/x86_64-linux/include/*; do
        [ -e "$dir/include/$(basename "$x")" ] || ln -s "../targets/x86_64-linux/include/$(basename "$x")" "$dir/include/"
      done
      [ -e "$dir/lib64" ] || ln -s lib "$dir/lib64"
      for x in gcc g++ cc c++; do ln -sf "x86_64-conda-linux-gnu-$x" "$dir/bin/$x"; done ;;
    *)
      local p
      for p in colmap ffmpeg ffprobe; do
        [ ! -x "$dir/bin/$p" ] || ln -sfn "../$name/bin/$p" "$ROOT/tools/bin/$p"
      done ;;
  esac
  echo "$which" > "$dir/sensorloom.txt"   # last: complete
}

# colmap_ok gpu|cpu: a COLMAP that is new enough, and with a GPU one that uses it (a distribution's does not)
colmap_ok() {
  local v; v="$(PATH="$ROOT/tools/bin:$PATH" colmap help 2>/dev/null | grep -m1 '^COLMAP ' || true)"
  local n; n="$(echo "$v" | sed -n 's/^COLMAP \([0-9]*\.[0-9]*\).*/\1/p')"
  [ -n "$n" ] && [ "$(printf '%s\n' "$n" 3.12 | sort -V | head -1)" = 3.12 ] || return 1
  [ "$1" = cpu ] || [[ "$v" == *"with CUDA"* ]]
}

get_colmap() {   # gpu|cpu
  if [ "$1" = gpu ]; then
    get_tool colmap "$COLMAP_VERSION gpu" "COLMAP $COLMAP_VERSION for the graphics card (1.5 GB)" "colmap=$COLMAP_VERSION=cuda_129gpl*" ffmpeg
  else
    get_tool colmap "$COLMAP_VERSION cpu" "COLMAP $COLMAP_VERSION" "colmap=$COLMAP_VERSION=cpu_gpl*" ffmpeg
  fi
}

get_ffmpeg() { get_tool ffmpeg 1 "ffmpeg" ffmpeg; }

# NVIDIA's compiler for the CUDA of the torch wheels (cu130), with a C++ compiler that suits it; glibc 2.28
# and GCC 12, so that what it builds runs on every distribution the releases support
get_cuda() {   # get_cuda [3dgut]: with the libraries that 3DGUT is built with
  local base=(cuda-nvcc=13.0 cuda-cudart-dev=13.0 cuda-version=13.0 gxx_linux-64=12 sysroot_linux-64=2.28)
  local have; have="$(cat "$ROOT/tools/cuda/sensorloom.txt" 2>/dev/null || true)"
  if [ "${1:-}" = 3dgut ]; then
    get_tool cuda "13.0 gcc12 3dgut" "NVIDIA's CUDA 13 compiler and libraries for 3DGUT (1.5 GB)" "${base[@]}" cuda-nvrtc-dev libcublas-dev libcusparse-dev libcusolver-dev
  elif [ "$have" != "13.0 gcc12 3dgut" ]; then
    get_tool cuda "13.0 gcc12" "NVIDIA's CUDA 13 compiler (300 MB)" "${base[@]}"
  fi
}
