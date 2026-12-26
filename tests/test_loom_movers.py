"""The vote on people and vehicles (lib/loom_movers.py), on a small artificial scene."""

import os
import sys

import pytest

torch = pytest.importorskip('torch')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
import loom_movers  # noqa: E402

K = [[100.0, 0, 50], [0, 100.0, 50], [0, 0, 1]]


def sheet(half, z, n):
    g = torch.linspace(-half, half, n)
    x, y = torch.meshgrid(g, g, indexing='ij')
    return torch.stack([x, y, torch.full_like(x, z)], -1).reshape(-1, 3)


def run(recognised, hidden):
    """A car before a wall in 10 pictures, recognised in some; and pictures that see only a screen before both."""
    wall, car, screen = sheet(2.5, 5.0, 60), torch.cat([sheet(0.4, z, 14) for z in (3.0, 3.1, 3.2)]), sheet(1.0, -2.0, 40)
    means = torch.cat([wall, car, screen])
    n = len(means)
    sp = {
        'means': means,
        'quats': torch.tensor([[1.0, 0, 0, 0]]).repeat(n, 1),
        'scales': torch.full((n, 3), -3.2),
        'opacities': torch.full((n,), 5.0),
    }
    views, masks = [], []
    for i in range(10 + hidden):
        V = torch.eye(4)
        V[0, 3] = -(i % 10 - 4.5) * 0.05
        m = torch.zeros(100, 100, dtype=torch.bool)
        if i < 10:
            if i < recognised:
                c = 50 + 100 * V[0, 3].item() / 3
                m[34:67, round(c) - 16 : round(c) + 17] = True
        else:
            V[2, 3] = 4.0  # further back: the screen is 2 in front of the camera and fills the picture
        views.append(V)
        masks.append(m)
    cams = [(str(i), None, K, 100, 100) for i in range(len(views))]
    drawn = []
    gone = loom_movers.vote(sp, cams, lambda i: views[i], lambda i: masks[i], lambda i, m: drawn.append(i))
    a, b = len(wall), len(wall) + len(car)
    rest = torch.cat([gone[:a], gone[b:]])
    return gone[a:b].float().mean().item(), rest.float().mean().item(), drawn


def test_missed_in_some_pictures():
    car, rest, drawn = run(recognised=6, hidden=0)
    assert car > 0.99 and rest < 0.005  # a pixel on the outline shows both
    assert drawn == list(range(10))


def test_hidden_in_most_pictures():
    car, rest, _ = run(recognised=10, hidden=20)
    assert car > 0.99 and rest < 0.005


def test_one_wrong_picture():
    car, rest, drawn = run(recognised=1, hidden=0)
    assert car == 0 and rest == 0 and not drawn
