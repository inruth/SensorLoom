#!/usr/bin/env bash
# Installs or updates Sensorloom from its GitHub releases. One line, nothing to build:
#
#   curl -fsSL https://raw.githubusercontent.com/inruth/SensorLoom/main/scripts/install.sh | bash
#
# First install: downloads the newest release into ~/sensorloom, checks its checksum, runs
# ./setup.sh (Python environments; installs uv first if it is missing), adds Sensorloom Studio to
# the app menu and `loom` / `loom-studio` to ~/.local/bin.
# Update (also what the app's "Update" button runs): the new release is unpacked next to the
# installed one, your own files are moved into it (data/, local/, config/local.toml,
# config/setup-options), the folders are swapped (the old one stays as <dir>.previous), and
# setup.sh runs again with the options you first gave it, so new Python packages get installed.
#
#   bash install.sh [--dir DIR] [--version vX.Y.Z] [--update] [--check] [--rollback] [-- SETUP OPTIONS]
#     --dir DIR       where Sensorloom lives (default ~/sensorloom)
#     --version TAG   that release instead of the newest
#     --update        only update an existing install (no first-time steps)
#     --check         print "<installed> <newest>" and exit (0 = update available, 1 = up to date)
#     --rollback      swap back to <dir>.previous
#     --no-setup      skip setup.sh (Python environments); --no-launchers: no app menu entry or ~/.local/bin links
#   A git checkout is updated too (--update --dir DIR): git pull, setup.sh, and the app is built again.
#     -- ...          options for setup.sh on a first install, e.g. -- --rig --3dgut
set -euo pipefail

REPO="inruth/SensorLoom"
dir="$HOME/sensorloom"; want=""; update=0; check=0; rollback=0; setup_opts=(); do_setup=1; launchers=1
while [ $# -gt 0 ]; do
  case "$1" in
    --dir) dir="$2"; shift ;;
    --version) want="$2"; shift ;;
    --update) update=1 ;;
    --check) check=1 ;;
    --rollback) rollback=1 ;;
    --no-setup) do_setup=0 ;;
    --no-launchers) launchers=0 ;;
    --) shift; setup_opts=("$@"); break ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
  esac
  shift
done
dir="$(realpath -m "$dir")"
say() { printf '\n== %s\n' "$*"; }
fail() { printf '\ninstall: %s\n' "$*" >&2; exit 1; }
installed() { [ -f "$dir/VERSION" ] && head -1 "$dir/VERSION" || true; }

# ---- roll back to the previous version
if [ "$rollback" = 1 ]; then
  [ -d "$dir.previous" ] || fail "no previous version at $dir.previous"
  cur="$(installed)"
  mv "$dir" "$dir.rollback-tmp" && mv "$dir.previous" "$dir"
  for p in data local tools venvs config/local.toml config/setup-options; do
    [ -e "$dir.rollback-tmp/$p" ] || continue
    rm -rf "${dir:?}/$p"; mkdir -p "$(dirname "$dir/$p")"; mv "$dir.rollback-tmp/$p" "$dir/$p"
  done
  mv "$dir.rollback-tmp" "$dir.previous"
  echo "rolled back from $cur to $(installed) (the newer one is now $dir.previous)"
  exit 0
fi

# ---- what is there and what is new
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || fail "Sensorloom releases are for Linux x86_64 (this is $(uname -sm))"
for t in curl tar sha256sum python3; do command -v $t >/dev/null || fail "$t not found (sudo apt install $t)"; done

# ---- a git checkout: the newest commit of its branch, then setup.sh and the app again
if [ -e "$dir/.git" ]; then
  export GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -oBatchMode=yes}" PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
  [ -z "$want" ] || fail "$dir is a git checkout: --version is for installed releases"
  git -C "$dir" rev-parse -q --verify '@{u}' >/dev/null || fail "the branch in $dir follows none on GitHub: there is nothing to update from"
  # there from the merge until the app is built: an update that stopped in between can be finished later
  # (the app looks for it too); the path may be relative to $dir
  marker="$(cd "$dir" && realpath -m "$(git rev-parse --git-path sensorloom-update)")"
  unfinished=0; [ ! -e "$marker" ] || unfinished=1
  if ! git -C "$dir" fetch -q; then
    [ "$unfinished" = 1 ] || fail "could not reach GitHub"
    echo "could not reach GitHub: only the update that stopped half way can be finished" >&2
  fi
  n="$(git -C "$dir" rev-list --count 'HEAD..@{u}')"
  if [ "$check" = 1 ]; then
    echo "$(git -C "$dir" rev-parse --short HEAD) $(git -C "$dir" rev-parse --short '@{u}')"
    [ "$n" -gt 0 ] || [ "$unfinished" = 1 ] && exit 0 || exit 1
  fi
  if [ "$n" -gt 0 ]; then
    say "Updating $dir: $n new change(s)"
    : > "$marker"
    git -C "$dir" merge --ff-only '@{u}' || { [ "$unfinished" = 1 ] || rm -f "$marker"; fail "files you changed are in the way (see above); nothing was updated. Commit them or put them aside (git stash), then update again"; }
  fi
  # also when there is nothing new: the last update may have stopped here
  say "Setting up what is new"
  (cd "$dir" && ./setup.sh --yes --no-desktop) || fail "the new version is there, but setup.sh did not finish (see above). Try again, or run ./setup.sh in $dir"
  say "Building the app"
  cargo build --release --locked --manifest-path "$dir/app/Cargo.toml" || fail "the app did not build (see above)"
  rm -f "$marker"
  say "Sensorloom is up to date in $dir"
  exit 0
fi
api="https://api.github.com/repos/$REPO/releases/${want:+tags/$want}"; [ -n "$want" ] || api="${api}latest"
json="$(curl -fsSL -H 'Accept: application/vnd.github+json' "$api")" || fail "could not reach GitHub ($api)"
field() { printf '%s' "$json" | python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
tag="$(field "d['tag_name']")"
newest="${tag#v}"
url="$(field "next(a['browser_download_url'] for a in d['assets'] if a['name'].endswith('linux-x86_64.tar.gz'))")" || fail "release $tag has no Linux bundle"
have="$(installed)"
if [ "$check" = 1 ]; then
  echo "${have:-none} $newest"
  [ "$have" != "$newest" ] && [ "$(printf '%s\n%s\n' "$newest" "${have:-0}" | sort -V | tail -1)" = "$newest" ] && exit 0 || exit 1
fi
# there from the download until setup.sh has finished: running this again then goes on with the setup
unset_up="$dir/config/setup-unfinished"
resume=0; [ "$have" != "$newest" ] || [ ! -e "$unset_up" ] || [ "$do_setup" = 0 ] || resume=1
if [ "$have" = "$newest" ] && [ "$resume" = 0 ]; then
  echo "Sensorloom $have is installed in $dir: up to date"
  exit 0
fi
[ "$update" = 1 ] && [ -z "$have" ] && fail "no Sensorloom install in $dir to update (run without --update to install)"

if [ "$resume" = 0 ]; then
  # ---- download and check
  tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
  say "Downloading Sensorloom $newest"
  curl -fL --retry 8 --retry-all-errors --retry-delay 3 -C - --progress-bar -o "$tmp/r.tar.gz" "$url"
  curl -fsSL --retry 5 --retry-all-errors -o "$tmp/r.sha256" "$url.sha256"
  (cd "$tmp" && echo "$(cut -d' ' -f1 r.sha256)  r.tar.gz" | sha256sum -c --quiet -) || fail "checksum mismatch: download damaged, nothing changed"
  mkdir -p "$tmp/x" && tar -xzf "$tmp/r.tar.gz" -C "$tmp/x"
  src="$(find "$tmp/x" -mindepth 1 -maxdepth 1 -type d | head -1)"
  [ -x "$src/bin/loom-studio" ] || fail "the bundle has no bin/loom-studio"

  # ---- put it in place
  mkdir -p "$(dirname "$dir")"
  new="$dir.new"; rm -rf "$new"; mv "$src" "$new"
  if [ -n "$have" ]; then
    say "Updating $have -> $newest in $dir"
    # your own files move into the new version (same disk: instant, nothing is copied)
    for p in data local tools venvs config/local.toml config/setup-options; do
      [ -e "$dir/$p" ] || continue
      rm -rf "${new:?}/$p"; mkdir -p "$(dirname "$new/$p")"; mv "$dir/$p" "$new/$p"
    done
    rm -rf "$dir.previous"; mv "$dir" "$dir.previous"
  else
    say "Installing Sensorloom $newest in $dir"
    [ -e "$dir" ] && fail "$dir exists and is not a Sensorloom install; move it away or use --dir"
  fi
  mv "$new" "$dir"
  mkdir -p "$dir/config" && : > "$unset_up"
fi

# ---- Python environments (setup.sh: only installs what is missing)
if [ -n "$have" ] && [ -f "$dir/config/setup-options" ]; then
  read -r -a setup_opts < "$dir/config/setup-options" || true
  setup_opts=(--yes "${setup_opts[@]}")
elif [ -n "$have" ] && [ "$resume" = 0 ]; then
  setup_opts=(--yes "${setup_opts[@]}")
fi
if [ "$do_setup" = 1 ]; then
  say "Setting up: ./setup.sh ${setup_opts[*]:-}"
  # a first install asks what is needed (setup.sh reads the answers from the terminal, also after curl | bash)
  (cd "$dir" && LOOM_INSTALLER=1 ./setup.sh "${setup_opts[@]}") && rm -f "$unset_up" || true
fi

# ---- launchers (first install)
if [ -z "$have" ] && [ "$launchers" = 1 ]; then
  mkdir -p "$HOME/.local/bin"
  ln -sf "$dir/bin/loom" "$HOME/.local/bin/loom"
  ln -sf "$dir/app/desktop/loom-studio-launch" "$HOME/.local/bin/loom-studio"
  "$dir/app/desktop/install.sh" --no-build >/dev/null 2>&1 && echo "Sensorloom Studio is in the app menu" || true
fi
if [ ! -e "$unset_up" ] || [ "$do_setup" = 0 ]; then
  say "Sensorloom $newest is ready in $dir"
else
  say "Sensorloom $newest is in $dir, but not set up yet"
fi
[ -n "$have" ] && [ "$resume" = 0 ] && echo "The previous version ($have) is kept in $dir.previous (bash $dir/scripts/install.sh --rollback)."
if [ -e "$unset_up" ] && [ "$do_setup" = 1 ]; then
  echo "setup.sh did not finish: run it again in $dir (or press Install in the app's Setup tab)"
  [ "$update" = 1 ] || exit 1   # the app goes by the text: its new version is in place
elif [ "$launchers" = 1 ]; then
  echo "Start: Sensorloom Studio from the app menu, or loom-studio"
else
  echo "Start: $dir/bin/loom-studio"
fi
