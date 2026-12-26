"""Training pictures packed in memory (lib/loom_pictures.py) must be the same pictures."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from loom_pictures import Pictures  # noqa: E402


def pictures(n=6, h=70, w=90):
    y, x = np.mgrid[0:h, 0:w]
    r = np.random.default_rng(0)
    out = []
    for k in range(n):
        rgb = np.stack([x * 2 + k * 5, y * 3, np.full_like(x, 40 * k)], -1).clip(0, 255)  # red, green and blue all differ
        out.append(np.dstack([rgb, r.choice([0, 1, 2, 255], (h, w))]).astype(np.uint8))
    return out


@pytest.mark.parametrize('packed', [False, True])
def test_the_same_pictures(packed):
    a, p = pictures(), Pictures(packed=packed)
    for x in a:
        p.add(x.copy())
    assert len(p) == 6
    order = [3, 0, 5, 1, 4, 2]
    for at, i in enumerate(order):
        p.ahead(order[at : at + 3])
        got = p[i].numpy()
        assert got.shape == a[i].shape and got.dtype == np.uint8
        assert (got[..., 3] == a[i][..., 3]).all()  # the codes exactly
        assert np.abs(got[..., :3].astype(int) - a[i][..., :3]).mean() < (1.5 if packed else 1e-9)


@pytest.mark.parametrize('packed', [False, True])
def test_changed_codes_reach_a_picture_already_on_its_way(packed):
    a, p = pictures(2), Pictures(packed=packed)
    for x in a:
        p.add(x.copy())
    p.ahead([0, 1])
    m = p.codes(1)
    m[:10] = 2
    p.set_codes(1, m)
    assert (p[1][:10, :, 3] == 2).all() and (p[1][10:, :, 3].numpy() == a[1][10:, :, 3]).all()
    assert (p[0][..., 3].numpy() == a[0][..., 3]).all()


def test_packed_is_small():
    p = Pictures(packed=True)
    for x in pictures(3, 400, 600):
        x[..., 3] = 255
        p.add(x)
    assert p.megabytes() < 3 * 400 * 600 * 1e-6
