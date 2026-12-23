#!/usr/bin/env bash
# The Linux release bundle on a plain Ubuntu, as a user without a GPU gets it: unpack, set up, open
# the app, train a little. For CI, in a container, as root.   test-linux-bundle.sh <bundle.tar.gz>
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -q
# what a desktop Ubuntu has anyway, a screen for the app, and ffmpeg
apt-get install -yq --no-install-recommends ca-certificates curl python3 ffmpeg xvfb xauth \
  libgl1 libegl1 libgl1-mesa-dri libxkbcommon-x11-0 libx11-xcb1 libxcursor1 libxi6 libxrandr2 libwayland-client0
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
mkdir -p /tmp/t && tar xzf "$1" -C /tmp/t
cd /tmp/t/sensorloom-*
./setup.sh
rc=0; timeout 10 xvfb-run -a bin/loom-studio || rc=$?
[ "$rc" = 124 ] || { echo "error: the app closed by itself (exit $rc)"; exit 1; }   # 124: still open after 10 s
scripts/get-sample.sh
bin/loom pipeline pipelines/colmap_to_splat.toml --input dataset=data/in/sample-tree --name t \
  --enable split --enable render --enable eval --set train.iterations=100 --set train.max_width=320
test -s data/out/t/train/splat.ply
echo "bundle: works on $(. /etc/os-release; echo "$PRETTY_NAME")"
