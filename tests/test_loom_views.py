"""lib/loom_views.py: where to look at a splat from when its cameras are not known, on scenes made of boxes."""

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('scipy')
import loom_views  # noqa: E402

ROOM = np.array([[-2.5, -2.6, -2], [2.5, 0, 2]])  # y down: the floor is at 0
FURNITURE = [([0, -0.8, 0], [1, -0.02, 1.5]), ([-2.4, -1.8, -1.9], [-1.6, -0.02, -0.5]), ([1.5, -0.5, -1.5], [2.2, -0.02, -0.8])]


def splat(boxes, ground=None, step=0.05, strays=0):
    """Flat Gaussians on the sides of boxes; ground: (height, half its width)."""
    r = np.random.default_rng(0)
    points, turns = [], []
    flat = {0: (np.sqrt(0.5), 0, np.sqrt(0.5), 0), 1: (np.sqrt(0.5), np.sqrt(0.5), 0, 0), 2: (1, 0, 0, 0)}

    def side(axis, at, lo, hi):
        lo, hi = np.array(lo, float), np.array(hi, float)
        rows = [[at] if k == axis else np.arange(lo[k] + step / 2, hi[k], step) for k in range(3)]
        p = np.stack(np.meshgrid(*rows), -1).reshape(-1, 3)
        points.append(p + r.uniform(-0.2, 0.2, p.shape) * step * (np.arange(3) != axis))
        turns.append(np.tile(flat[axis], (len(p), 1)))

    for lo, hi in boxes:
        for axis in range(3):
            side(axis, lo[axis], lo, hi)
            side(axis, hi[axis], lo, hi)
    if ground:
        side(1, ground[0], [-ground[1], 0, -ground[1]], [ground[1], 0, ground[1]])
    scales = np.tile([0.6 * step, 0.6 * step, 0.002], (sum(map(len, points)), 1))
    if strays:  # large and far off, as skies leave them
        points.append(r.normal(0, 1, (strays, 3)) * 300)
        turns.append(np.tile(flat[0], (strays, 1)))
        scales = np.r_[scales, np.full((strays, 3), 5.0)]
    points, turns = np.concatenate(points), np.concatenate(turns)
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    return t(points), t(turns), t(scales), torch.full((len(points),), 0.99)


def places(views):
    return np.array([-(V[:3, :3].T @ V[:3, 3]).numpy() for V, *_ in views])


def check_cameras(views):
    for V, K, W, H in views:
        R = V[:3, :3].numpy()
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-5) and np.linalg.det(R) == pytest.approx(1, abs=1e-4)  # not mirrored
        assert W == H == 640 and K[0, 2] == W / 2


@pytest.mark.parametrize('strays', [0, 1500])
def test_a_room_from_inside(strays):
    views, kind, seen = loom_views.find(*splat([ROOM, *FURNITURE], strays=strays), views=60)
    assert kind == 'inside' and seen['inside'] > 0.85 and 30 < len(views) <= 60
    check_cameras(views)
    c = places(views)
    assert ((c > ROOM[0]) & (c < ROOM[1])).all()
    for lo, hi in FURNITURE:
        assert not ((c > lo) & (c < hi)).all(1).any()


def test_a_street_from_the_ground():
    house = ([-1, -2, -0.6], [1, 0, 0.6])
    views, kind, _ = loom_views.find(*splat([house, ([3, -1, 2], [4, 0, 3])], ground=(0, 6), strays=300), views=60)
    assert kind == 'open'
    check_cameras(views)
    c = places(views)
    assert (c[:, 1] < 0).all() and (np.abs(c[:, [0, 2]]) < 6.5).all()  # above the ground, not under it
    assert not ((c > house[0]) & (c < house[1])).all(1).any()


def test_an_object_from_around():
    body = [([-0.2, -1.5, -0.12], [0.2, -0.8, 0.12]), ([-0.18, -0.8, -0.08], [-0.03, 0, 0.08]), ([0.03, -0.8, -0.08], [0.18, 0, 0.08])]
    body += [([-0.12, -1.8, -0.12], [0.12, -1.55, 0.12]), ([-0.32, -1.45, -0.05], [-0.22, -0.8, 0.05]), ([0.22, -1.45, -0.05], [0.32, -0.8, 0.05])]
    views, kind, seen = loom_views.find(*splat(body, step=0.02), views=60)
    assert kind == 'around' and seen['around'] > 0.8 and len(views) == 60
    check_cameras(views)
    middle = np.array([0, -0.9, 0])
    for (V, K, W, _), c in zip(views, places(views)):
        assert np.linalg.norm(c - middle) > 1.5
        x = V[:3, :3].numpy() @ (np.array([[0, -1.8, 0], [0, 0, 0]]) - c).T
        assert (x[2] > 0).all()
        assert (np.abs(x[:2] / x[2]) * K[0, 0].item() < W / 2).all()  # all of it is in the picture


def test_the_kind_can_be_chosen():
    room = splat([ROOM, *FURNITURE])
    for kind in ('open', 'around'):
        assert loom_views.find(*room, views=12, kind=kind)[1] == kind


def test_nothing_solid():
    means, quats, scales, opacity = splat([ROOM])
    with pytest.raises(SystemExit, match='almost nothing solid'):
        loom_views.find(means, quats, scales, opacity * 0.1)


def test_a_closed_shell_looks_the_same_from_both_sides():
    """Nothing tells an empty room from a box: the shares say so, and the step warns."""
    _, kind, seen = loom_views.find(*splat([ROOM]), views=12)
    assert kind == 'inside' and seen['around'] >= 0.95 * seen['inside']


@pytest.mark.parametrize('kind', ['auto', 'around'])
def test_a_long_thin_object(kind):
    """It fills little of any picture."""
    views, _, seen = loom_views.find(*splat([([-0.02, -3, -0.02], [0.02, 0, 0.02])], step=0.02), views=30, kind=kind)
    assert len(views) >= 20 and seen['around'] > 0.5
    check_cameras(views)


def test_nothing_to_be_seen(monkeypatch):
    monkeypatch.setattr(loom_views.Space, 'look', lambda self, places, rays: torch.full((len(places), rays.shape[-2]), -1))
    with pytest.raises(SystemExit, match='no place was found'):
        loom_views.find(*splat([ROOM]), views=12)
