"""Fit the collision mesh to the memory that is free (docs/MODULES.md, "Memory"): fewer cells, and when RAM is short also fewer views."""

import loom_fit as F

CPU = F.E.get('LOOM_DEVICE') == 'cpu'
CELLS = 1e6 / F.MiB  # MiB of one byte for each of a million cells
GRID, SURFACE = 4 * CELLS, 21.5 * CELLS  # the grid (on the GPU if there is one); taking the surface out of it, in RAM
KEPT = GRID if CPU else 0  # of the grid, in RAM
BASE_RAM, BASE_VRAM = 1500, 1000  # PyTorch, small things, one picture
GAUSSIANS = 500 / F.MiB  # of graphics memory for each, while the depth is drawn
SIDE = 640 if CPU else 960  # of a depth picture, as in mesh.py
PICTURE = SIDE * SIDE * 2 / F.MiB  # MiB of RAM for each view, at most
LEAST_CELLS, LEAST_VIEWS = 8, 50

cells, views = F.param('voxels', float), F.param('views', int)
few_cells, few_views = min(LEAST_CELLS, cells), min(LEAST_VIEWS, views)
ram, vram = F.budget()
_, reason = F.attempt()
splat = F.ply_points(F.E.get('LOOM_IN_SPLAT', '')) * GAUSSIANS
if CPU:
    cells, views = min(cells, 16), min(views, 150)  # about 2 s for each view


def drawing():
    return BASE_RAM + views * PICTURE + cells * KEPT


def surface():
    """The depth pictures are gone by then."""
    return BASE_RAM + cells * (KEPT + SURFACE)


# after a failure less than last time: these are last time's values
if reason == 'ram' and (drawing() > surface() or cells <= few_cells):
    views //= 2
elif reason:
    cells /= 2
if ram:
    cells = min(cells, (ram - BASE_RAM) / (KEPT + SURFACE))
if vram and not CPU:
    cells = min(cells, (vram - BASE_VRAM - splat) / GRID)
cells = int(max(cells, few_cells))
if ram:
    views = min(views, int((ram - BASE_RAM - cells * KEPT) / PICTURE))
views = max(views, few_views)
F.need('ram', max(drawing(), surface()))
if not CPU:
    F.need('vram', BASE_VRAM + splat + cells * GRID)
F.set_param('voxels', cells)
F.set_param('views', views)
