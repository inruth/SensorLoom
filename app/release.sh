#!/usr/bin/env bash
# Builds Sensorloom Studio and packages a complete release: the repo at HEAD plus the binaries.
#   app/dist/sensorloom-<version>-linux-<arch>.tar.gz  (+ .sha256)
# Unpacked, it is a normal checkout (modules, pipelines, setup.sh, docs) with bin/loom-studio and
# bin/loom-cli next to bin/loom, so the app finds everything without LOOM_ROOT or a separate clone.
# The version comes from [workspace.package] in app/Cargo.toml; the tag is v<version>.
# GitHub Actions (.github/workflows/release.yml) runs this on Ubuntu 22.04 for every v* tag.
#
# Usage: app/release.sh [--tag] [--no-test] [--allow-dirty]
#   --tag          create the annotated git tag v<version> on HEAD (local only; push it yourself)
#   --no-test      skip `cargo test`
#   --allow-dirty  package with uncommitted changes (VERSION then says "dirty"; never with --tag)
set -euo pipefail
app="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
root="$(cd "$app/.." && pwd)"

tag=0; test=1; dirty_ok=0
for a in "$@"; do
  case "$a" in
    --tag) tag=1 ;;
    --no-test) test=0 ;;
    --allow-dirty) dirty_ok=1 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

version="$(sed -n '/^\[workspace.package\]/,/^\[/s/^version *= *"\(.*\)"/\1/p' "$app/Cargo.toml" | head -1)"
[ -n "$version" ] || { echo "no version in [workspace.package] of app/Cargo.toml" >&2; exit 1; }
vtag="v$version"
arch="$(uname -m)"
name="sensorloom-$version-linux-$arch"

cd "$root"
dirty=""
if [ -n "$(git status --porcelain)" ]; then
  [ "$dirty_ok" = 1 ] && [ "$tag" = 0 ] || { echo "working tree has uncommitted changes; commit them (or --allow-dirty without --tag)" >&2; exit 1; }
  dirty="-dirty"
fi
commit="$(git rev-parse HEAD)"
if [ "$tag" = 1 ] && git rev-parse -q --verify "refs/tags/$vtag" >/dev/null; then
  [ "$(git rev-parse "$vtag^{commit}")" = "$commit" ] || { echo "tag $vtag already exists on another commit; bump version in app/Cargo.toml" >&2; exit 1; }
  tag=0; echo "tag $vtag already on HEAD"
fi

cd "$app"
cargo build --release --locked
[ "$test" = 0 ] || cargo test --release --locked

dist="$app/dist"; stage="$dist/$name"
rm -rf "$stage" "$dist/$name.tar.gz" "$dist/$name.tar.gz.sha256"
mkdir -p "$stage"
# the repo as committed (git-ignored files such as local/, config/local.toml, data/ stay out)
git -C "$root" archive HEAD | tar -x -C "$stage"
install -m 755 target/release/loom-studio target/release/loom-cli target/release/libloom_raster.so "$stage/bin/"
strip "$stage/bin/loom-studio" "$stage/bin/loom-cli" "$stage/bin/libloom_raster.so" 2>/dev/null || true
{
  echo "$version"
  echo "commit $commit$dirty"
  echo "built $(date -u +%Y-%m-%dT%H:%M:%SZ) on $(uname -sr) $arch, $(ldd --version 2>/dev/null | head -1 | sed 's/.* //;s/^/glibc /')"
  echo "rustc $(rustc --version | cut -d' ' -f2)"
} > "$stage/VERSION"
cat > "$stage/RELEASE.txt" <<EOF
Sensorloom Studio $version ($name)

Sensorloom at $vtag with prebuilt binaries: bin/loom-studio (desktop app) and
bin/loom-cli (the runner, which bin/loom runs). No Rust needed.

  ./setup.sh                      Python environments (needs uv; an NVIDIA GPU with CUDA 13, or --cpu)
  bin/loom doctor                  what is still missing
  bin/loom-studio                  start the app
  app/desktop/install.sh          add it to the app menu and the Desktop

Linux $arch; needs glibc $(ldd --version 2>/dev/null | head -1 | sed 's/.* //') or newer and an X11 or Wayland desktop.
See README.md.
EOF

tar -C "$dist" --owner=0 --group=0 --numeric-owner -czf "$dist/$name.tar.gz" "$name"
(cd "$dist" && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")

if [ "$tag" = 1 ]; then
  git -C "$root" tag -a "$vtag" -m "Sensorloom Studio $version"
  echo "tagged $vtag on ${commit:0:7} (not pushed: git push origin $vtag)"
fi
echo "release: $dist/$name.tar.gz"
cat "$dist/$name.tar.gz.sha256"
