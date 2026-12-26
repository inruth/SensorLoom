#!/usr/bin/env bash
# Tests Sensorloom on a computer that has nothing yet, such as a rented one with an RTX 50 card (Ubuntu 22.04
# or 24.04): checks the computer, installs the dev version into ~/sensorloom-test with all three trainers,
# tests it, and shows a report to send back. One line:
#
#   curl -fsSL https://raw.githubusercontent.com/inruth/SensorLoom/dev/scripts/test-gpu.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/inruth/SensorLoom/dev/scripts/test-gpu.sh | bash -s -- --full
#
# --full also compares the 24 GB and the 32 GB profile in full trainings (some hours). Other options:
# scripts/test_gpu.py. On a computer that has Sensorloom, run that one directly. Safe to run again.
set -euo pipefail
dir="${LOOM_TEST_DIR:-$HOME/sensorloom-test}"; branch="${LOOM_TEST_BRANCH:-dev}"
repo="${LOOM_TEST_REPO:-https://github.com/inruth/SensorLoom.git}"
fail() { printf '\ntest-gpu: %s\n' "$*" >&2; exit 1; }

main() {   # read whole before it starts, also through a pipe
# before anything is downloaded: a rented computer costs money by the hour
[ "$(uname -sm)" = "Linux x86_64" ] || fail "needs Linux on a 64-bit Intel or AMD computer"
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)" || fail "no NVIDIA card found (nvidia-smi)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
[ "${driver%%.*}" -ge 580 ] || fail "the NVIDIA driver is $driver; CUDA 13 needs 580 or newer. Rent a computer with a newer driver."
at="$dir"; while [ ! -d "$at" ]; do at="$(dirname "$at")"; done
free="$(df -k --output=avail "$at" | tail -1)"; need=35
[[ " $* " != *" --full "* ]] || need=50
[ -d "$dir/venvs" ] || [ "$free" -ge $((need * 1048576)) ] || fail "only $((free / 1048576)) GB free in $at; needs $need GB (LOOM_TEST_DIR chooses another folder)"
[ "$(awk '/MemTotal/ { print int($2 / 1048576) }' /proc/meminfo)" -ge 14 ] || echo "note: less than 16 GB of RAM: pictures will be made smaller"

missing=(); for t in git curl; do command -v $t >/dev/null || missing+=("$t"); done
command -v cc >/dev/null || missing+=(build-essential)
if [ ${#missing[@]} -gt 0 ]; then
  sudo=""; [ "$(id -u)" = 0 ] || sudo=sudo
  command -v apt-get >/dev/null || fail "install these first: ${missing[*]}"
  $sudo apt-get update -q </dev/null && $sudo env DEBIAN_FRONTEND=noninteractive apt-get install -yq "${missing[@]}" </dev/null
fi

if [ -d "$dir/.git" ]; then git -C "$dir" pull --ff-only
else git clone --depth 1 -b "$branch" "$repo" "$dir"; fi
cd "$dir"
start=$SECONDS
./setup.sh --3dgut --no-desktop --venvs "$dir/venvs" --3dgrut-dir "$dir/tools/3dgrut" </dev/null
echo "setup took $(((SECONDS - start) / 60)) min"
rc=0; venvs/3dgs/bin/python scripts/test_gpu.py "$@" </dev/null || rc=$?
printf '\n======== the report (copy from here) ========\n'
cat data/out/gputest_report.txt
exit $rc
}
main "$@"
