"""How far away a splat's surface is (lib/loom_depth.py), on the CPU."""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
os.environ.setdefault('LOOM_DEVICE', 'cpu')
try:
    import loom_depth
    from loom_raster import DEVICE
except (ImportError, OSError, SystemExit) as e:
    pytest.skip(f'loom_raster: {e}', allow_module_level=True)
if DEVICE != 'cpu':
    pytest.skip('for the CPU', allow_module_level=True)

W, H = 80, 60
K = torch.tensor([[60.0, 0, 40], [0, 60, 30], [0, 0, 1]])


def sheet(z, slope=0.0, opacity=0.99, step=0.1):
    """Gaussians on the plane z + slope x, flat along it."""
    a = np.arange(-4, 4, step)
    x, y = (torch.tensor(q.ravel(), dtype=torch.float32) for q in np.meshgrid(a, a))
    half = np.arctan(slope) / -2  # a turn about y
    n = len(x)
    quats = torch.tensor([[np.cos(half), 0, np.sin(half), 0]], dtype=torch.float32).expand(n, 4)
    return torch.stack([x, y, z + slope * x], 1), quats, torch.tensor([[step, step, 0.001]]).expand(n, 3), torch.full((n,), opacity)


def draw(*sheets):
    return loom_depth.depth(*(torch.cat(x) for x in zip(*sheets)), torch.eye(4), K, W, H)


def test_a_slanted_wall():
    d = draw(sheet(3.0, 0.8))
    u = ((torch.arange(W) + 0.5 - K[0, 2]) / K[0, 0])[None]
    true = 3.0 / (1 - 0.8 * u)
    assert (d > 0).float().mean() > 0.95
    assert (abs(d - true) / true)[5:-5, 5:-5].max() < 0.02  # as far as views may differ and still agree, in the step


def test_haze_does_not_move_the_wall():
    d = draw(sheet(3.0), sheet(1.0, opacity=0.05))
    assert abs(d - 3).max() < 0.05


def test_nothing_there():
    assert not draw(sheet(3.0, opacity=0.01)).any() and not draw(sheet(-3.0)).any()


def test_normals_at_borders_and_holes():
    """Right wherever there is depth, or 0: a wrong one would fill solid far behind the surface."""
    u, v = loom_depth.rays(K, W, H)
    for n in ([0, 0, -1.0], [0, -1.0, 0], [0.6, -0.3, -0.74]):
        n = torch.nn.functional.normalize(torch.tensor(n), dim=0)
        d = -1.5 / (n[0] * u + n[1] * v + n[2])
        d = torch.where((d > 0) & (d < 20), d, 0)
        d[20:23], d[:, 50:53], d[40:43, 10:14] = 0, 0, 0
        d[:, 60:] = 0
        d[33, 64:74] = 2.0  # one row alone: it faces nowhere
        out = loom_depth.normals(d, K)
        known = out.any(-1)
        assert not known[:, 60:].any() and not known[d == 0].any()
        assert known[:, :60][d[:, :60] > 0].all()
        assert (out[known] @ n).min() > 0.999


def test_normals_do_not_mix_two_walls():
    d = torch.full((H, W), 2.0)
    d[:, 40:] = 5.0
    d[:, 39:41] = 0  # as the step does where near and far meet
    out = loom_depth.normals(d, K)
    assert (out[d > 0] @ torch.tensor([0, 0, -1.0])).min() > 0.999
