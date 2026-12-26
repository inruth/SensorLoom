#!/usr/bin/env bash
# Downloads the sample dataset into data/in/sample-tree: 160 drone photos of a single tree with
# camera poses (a COLMAP model), 130 MB. Then:
#   bin/loom pipeline pipelines/colmap_to_splat.toml --input dataset=data/in/sample-tree
# or in Sensorloom Studio: New run, From "Photos with camera poses (COLMAP)", Choose folder.
#
# Made from the Single Tree Photogrammetry Dataset by Matthew Guertin (2020), CC BY 4.0,
# https://github.com/Matt1Up/tree-photogrammetry-dataset . See data/in/sample-tree/README.txt
# for the changes and scripts/sample/ for how it was built.
#
# Usage: scripts/get-sample.sh [--force]
set -euo pipefail
NAME=sample-tree
TAG=sample-tree-v1
URL="${LOOM_SAMPLE_URL:-https://github.com/inruth/sensorloom/releases/download/$TAG/$TAG.tar.gz}"
SHA256=49b7943a82ed5e3c2e5157fa2c11541c10a136b156d8c0a7678220336cd0ce64

root="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
dest="$root/data/in/$NAME"
force=0
for a in "$@"; do
  case "$a" in
    --force) force=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done
if [ -d "$dest/sparse/0" ] && [ "$force" = 0 ]; then
  echo "already there: $dest (--force to download again)"; exit 0
fi

tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
echo "downloading $URL"
curl -fL --retry 5 --retry-all-errors --progress-bar -o "$tmp/$TAG.tar.gz" "$URL"
echo "$SHA256  $tmp/$TAG.tar.gz" | sha256sum -c --quiet - || { echo "checksum does not match; not unpacking" >&2; exit 1; }
mkdir -p "$tmp/x"
tar -xzf "$tmp/$TAG.tar.gz" -C "$tmp/x" --no-same-owner
[ -d "$tmp/x/$NAME/sparse/0" ] || { echo "unexpected archive layout" >&2; exit 1; }
rm -rf "$dest"; mkdir -p "$(dirname "$dest")"
mv "$tmp/x/$NAME" "$dest"
echo "ready: $dest ($(ls "$dest/images" | wc -l) photos)"
echo "next:  bin/loom pipeline pipelines/colmap_to_splat.toml --input dataset=data/in/$NAME"
