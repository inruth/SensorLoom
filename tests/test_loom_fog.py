"""lib/loom_fog.py: fog is large and unsupported; real things near a camera are not touched."""

import numpy as np
import pytest

import loom_fog

K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]], np.float32)
WALL = np.array([[x, y, 4.0] for x in np.linspace(-1.5, 1.5, 20) for y in np.linspace(-1.5, 1.5, 20)])


def test_first_surface():
    assert loom_fog.first_surface(WALL, np.eye(4), K, 100, 100) == pytest.approx(4.0)
    away = np.diag([-1.0, 1, -1, 1])
    assert loom_fog.first_surface(WALL, away, K, 100, 100) is None
    assert loom_fog.reach(WALL, [('a', np.eye(4), K, 100, 100), ('b', away, K, 100, 100)]) == pytest.approx(4.0)


def test_only_large_unsupported_gaussians_are_fog():
    torch = pytest.importorskip('torch')
    sign = np.array([[0.5, 0, 1.0]])  # a real thing near the camera, with a reconstructed point
    pts = torch.tensor(np.concatenate([WALL, sign]), dtype=torch.float32)
    #                     curtain        speck          on the sign      on the wall      far sky
    means = torch.tensor([[-0.5, 0, 1.0], [-0.5, 0, 1.0], [0.52, 0, 1.0], [0.0, 0, 3.95], [0, 0, 40.0]])
    sizes = torch.tensor([0.3, 0.01, 0.3, 0.5, 9.0])
    fog = loom_fog.is_fog(means, sizes, torch.zeros(1, 3), pts, reach=4.0)
    assert fog.tolist() == [True, False, False, False, False]
