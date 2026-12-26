"""Helpers for entry `fit` scripts (docs/MODULES.md, "Memory: fit, budgets, retry").

A fit script runs before each attempt of its entry with the entry's environment plus
LOOM_MEM_RAM_MB / LOOM_MEM_VRAM_MB (what the step may use now, headroom already taken off),
LOOM_ATTEMPT and LOOM_RETRY_REASON ("ram" / "vram" after an out-of-memory failure, else empty).
It prints `@loom need ram|vram <MiB>` (its estimate) and `@loom set <param> <value>` (a param
change for this attempt), and exits 0. It must be quick: no training, no full image reads.
"""

import os
import sys

E = os.environ
MiB = 1024 * 1024
# max_width ladder used when stepping down
WIDTHS = [3840, 3200, 2560, 1920, 1600, 1440, 1280, 1200, 1080, 960, 840, 720, 600, 480]
MIN_WIDTH = 480


def param(k, cast=str):
    return cast(E[f'LOOM_P_{k.upper()}'])


def budget():
    return int(E.get('LOOM_MEM_RAM_MB', 0)), int(E.get('LOOM_MEM_VRAM_MB', 0))


def attempt():
    return int(E.get('LOOM_ATTEMPT', 1)), E.get('LOOM_RETRY_REASON', '')


PINNED = set(os.environ.get('LOOM_PINNED', '').split())


def set_param(k, v):
    """Change a param for this attempt, unless the user set it (--set / GUI edit): then it is kept."""
    if k in PINNED and os.environ.get(f'LOOM_P_{k.upper()}') != 'auto':  # "auto" asks for a choice
        if str(v) != os.environ.get(f'LOOM_P_{k.upper()}'):
            print(f'fit would set {k} {v}, kept {os.environ.get(f"LOOM_P_{k.upper()}")} (set by you)', file=sys.stderr)
        return
    print(f'@loom set {k} {v}', flush=True)


def need(res, mib):
    print(f'@loom need {res} {int(mib)}', flush=True)


def dataset_images(path):
    """(count, width, height) of a colmap_dataset's images (size from the first image header).

    LOOM_FIT_IMAGES="<count> <width> <height>" stands in for a dataset that is not there yet (the
    app's memory forecast)."""
    if E.get('LOOM_FIT_IMAGES'):
        n, w, h = map(int, E['LOOM_FIT_IMAGES'].split())
        return n, w, h
    root = os.path.join(path, 'images')
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(root, followlinks=True) for f in fs)
    if not files:
        raise SystemExit(f'no images under {root}')
    from PIL import Image

    with Image.open(files[0]) as im:
        w, h = im.size
    return len(files), w, h


def ply_points(path):
    """Vertex count from a .ply header (0 if unreadable)."""
    try:
        with open(path, 'rb') as f:
            for _ in range(40):
                line = f.readline()
                if line.startswith(b'element vertex'):
                    return int(line.split()[2])
                if line.startswith(b'end_header'):
                    break
    except OSError:
        pass
    return 0


def capped(w, h, max_width):
    """Training size after the max_width cap (0 = full size)."""
    if not max_width or w <= max_width:
        return w, h
    return max_width, max(1, round(h * max_width / w))


def next_width(w):
    """Next lower width of the ladder, or None below MIN_WIDTH."""
    lower = [x for x in WIDTHS if x < w]
    return lower[0] if lower and lower[0] >= MIN_WIDTH else None


def expected_gaussians(full, init, until, finer=1.0):
    """How many Gaussians a detailed scene ends up with; nobody can know before training. `full`: measured
    with this trainer for a whole schedule; until: iteration at which it stops adding; finer: 2 = half the
    densify threshold. Plain scenes stay far below it, so it is for warnings and for choices that are safe
    either way, never to refuse a run."""
    return int(max(init * 1.5, full * min(1.0, until / 15000) ** 0.8 * finer**1.5))
