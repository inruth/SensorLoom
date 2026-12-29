"""The surface of a room from depth pictures (lib/loom_mesh.py)."""

import json
import os
import struct
import sys

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('skimage')
pytest.importorskip('fast_simplification')
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'lib'))
import loom_mesh  # noqa: E402

LO, HI = np.array([-2.0, -1.0, -3.0]), np.array([2.0, 1.5, 3.0])  # a room, y down: the floor is at 1.5


def look(yaw, pitch, at):
    """A camera in the room and the true depth it sees."""
    a, b = np.radians([yaw, pitch])
    R = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]]) @ np.array(
        [[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]
    )
    V = np.eye(4)
    V[:3, :3], V[:3, 3] = R, -R @ at
    f, n = 80.0, 160
    u, v = np.meshgrid(np.arange(n) + 0.5, np.arange(n) + 0.5)
    ray = np.stack([(u - n / 2) / f, (v - n / 2) / f, np.ones_like(u)], -1) @ R
    with np.errstate(divide='ignore'):
        depth = np.where(ray > 0, (HI - at) / ray, (LO - at) / ray).min(-1)
    K = [[f, 0, n / 2], [0, f, n / 2], [0, 0, 1]]
    return tuple(torch.tensor(np.asarray(x), dtype=torch.float32) for x in (depth, V, K))


@pytest.fixture(scope='module')
def room():
    vol = loom_mesh.Volume(LO - 0.3, HI + 0.3, 6e5, 'cpu')
    for at in ([0, 0, -1.0], [0.5, 0.1, 1.0]):
        for yaw in range(0, 360, 60):
            for pitch in (-45, 0, 45):
                vol.add(*look(yaw, pitch, np.array(at)), 20.0)
    return vol


def test_room(room):
    v, f = loom_mesh.without_loose_bits(*room.surface(), 1.0)
    off = np.abs(np.minimum(np.abs(v - LO), np.abs(v - HI)).min(1))
    assert np.percentile(off, 95) < room.cell  # on the walls
    assert np.allclose(v.min(0), LO, atol=1.5 * room.cell) and np.allclose(v.max(0), HI, atol=1.5 * room.cell)
    s, g = loom_mesh.simplify(v, f, 500)
    assert 100 < len(g) <= 520
    a, b, c = (s[g[:, k]] for k in range(3))
    normal, middle = np.cross(b - a, c - a), (a + b + c) / 3
    size = np.linalg.norm(normal, axis=1)
    assert size.min() > 0 and abs(size.sum() / 2 - 2 * (4 * 2.5 + 4 * 6 + 2.5 * 6)) < 6
    inward = (normal * ((LO + HI) / 2 - middle)).sum(1) > 0
    assert size[inward].sum() > 0.97 * size.sum()  # the solid side is the wall: seen from inside


def test_a_table_seen_at_a_slant():
    """Its top gets a solid side though every ray is nearly along it, and that side ends where the table does."""
    end, top = 1.0, 0.5
    vol = loom_mesh.Volume(LO, HI, 1e6, 'cpu')
    room, V, K = look(0, 0, np.array([0, 0, -2.0]))
    down = ((torch.arange(160) + 0.5 - 80) / 80)[:, None].expand(160, 160)
    table = (down > 0) & (top / down.clamp_min(1e-6) < 2 + end)
    depth = torch.where(table, top / down.clamp_min(1e-6), room)
    normals = torch.zeros(160, 160, 3)
    normals[..., 2] = -1
    normals[table] = torch.tensor([0.0, -1, 0])
    vol.add(depth, V, K, 20.0, normals)
    x, y, z = (vol.lo[k] + vol.cell * np.arange(vol.shape[k]) for k in range(3))
    solid = ((vol.weight > 0) & (vol.sdf < 0)).numpy()[abs(x) < 0.3]
    just_under = solid[:, (y > top) & (y < top + 2.1 * vol.cell)]
    assert just_under[:, :, (z > 0) & (z < end - 2 * vol.cell)].any(1).mean() > 0.95
    under = solid[:, (y > top) & (y < top + 4 * vol.cell)]
    pixel = 3.0**2 / (80 * top)  # how much of the table's end one pixel covers
    assert not under[:, :, (z > end + pixel + vol.cell) & (z < 2.5)].any()  # 4 cells deep are 24 along the ray here


def test_depth_without_a_normal_is_not_used():
    depth, V, K = look(0, 0, np.array([0, 0, -2.0]))
    vol = loom_mesh.Volume(LO, HI, 1e5, 'cpu')
    vol.add(depth, V, K, 20.0, torch.zeros(160, 160, 3))
    assert not vol.weight.any()


def test_the_distance_is_straight_even_in_the_corner_of_a_wide_picture():
    """A wall square to the camera, whose rays meet it at up to 55 degrees."""
    _, V, K = look(0, 0, np.array([0, 0, 0.0]))
    vol = loom_mesh.Volume([-2, -2, 0.5], [2, 2, 2.5], 1e6, 'cpu')
    vol.add(torch.full((160, 160), 2.0), V, K, 20.0, torch.tensor([0, 0, -1.0]).expand(160, 160, 3))
    z = float(vol.lo[2]) + vol.cell * torch.arange(vol.shape[2])
    known = vol.weight > 0
    true = ((2.0 - z) / (loom_mesh.TRUNC * vol.cell)).clamp(max=1).expand(vol.shape)
    assert known.float().mean() > 0.3 and (vol.sdf - true)[known].abs().max() < 0.01


def test_loose_bits_and_specks():
    n = 21
    y, x = np.mgrid[:n, :n] * 0.1
    v = np.c_[x.ravel(), y.ravel(), np.zeros(n * n)]
    q = (np.arange(n * n).reshape(n, n)[:-1, :-1]).ravel()
    f = np.r_[np.c_[q, q + 1, q + n], np.c_[q + 1, q + n + 1, q + n]]
    middle = v[f].mean(1)
    speck = (np.abs(middle[:, :2] - 0.55) < 0.05).all(1)  # one square
    window = (np.abs(middle[:, :2] - 1.4) < 0.3).all(1)
    f = f[~speck & ~window]
    v2, f2, closed = loom_mesh.close_specks(v, f, 0.3)
    assert closed == 1 and len(f2) == len(f) + 4  # the window and the rim stay
    a, b, c = (v2[f2[-4:, k]] for k in range(3))
    old = np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])
    assert (np.cross(b - a, c - a) @ old > 0).all()  # faces as what is around it
    assert loom_mesh.close_specks(v, f, 0.3, lambda p: np.ones(len(p), bool))[2] == 0  # somebody looked through it
    crumb = np.array([[9, 9, 9], [9.1, 9, 9], [9, 9.1, 9]])
    v3, f3 = loom_mesh.without_loose_bits(np.r_[v, crumb], np.r_[f, [[len(v), len(v) + 1, len(v) + 2]]], 0.1)
    assert len(f3) == len(f) and v3.max() < 3
    assert len(loom_mesh.without_loose_bits(v, f, 1e9)[1]) == len(f)  # never nothing
    assert len(loom_mesh.without_loose_bits(v, f[:0], 1.0)[1]) == 0


def test_looked_through(room):
    assert room.looked_through([[0, 0, 0], [0, HI[1], 0], [50, 0, 0]]).tolist() == [True, False, False]


def test_height_above_the_floor(room):
    h = room.height_above([[0, 0, -1.0], [0.5, 0.1, 1.0], [50, 0, 0]])
    assert np.allclose(h[:2], [1.5, 1.4], atol=0.5 * room.cell) and np.isnan(h[2])


def test_glb(tmp_path):
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], float)
    loom_mesh.write_glb(tmp_path / 'm.glb', v, np.array([[0, 1, 2]]), np.array([[1, 0, 0]] * 3, float))
    data = (tmp_path / 'm.glb').read_bytes()
    magic, version, size = struct.unpack('<4sII', data[:12])
    n = struct.unpack('<I', data[12:16])[0]
    doc = json.loads(data[20 : 20 + n])
    assert (magic, version, size) == (b'glTF', 2, len(data)) and len(data) % 4 == 0
    start = 20 + n + 8
    assert np.allclose(np.frombuffer(data, '<f4', 9, start).reshape(3, 3), v)
    assert np.allclose(np.frombuffer(data, '<f4', 3, start + doc['bufferViews'][1]['byteOffset']), [0, 0, 1])
    assert np.frombuffer(data, '<u4', 3, start + doc['bufferViews'][3]['byteOffset']).tolist() == [0, 1, 2]


def test_small_things(tmp_path):
    line = np.linspace([0, 0, 0], [5, 0, 0], 50)
    assert not loom_mesh.strays(line).any()
    assert loom_mesh.strays(np.r_[line, [[60, 60, 60]]]).tolist() == [False] * 50 + [True]
    v = np.array([[0, 0, 0], [1e-5, 0, 0], [0, 1e-5, 0], [2e-5, 0, 0]])
    v, f = loom_mesh.simplify(v, np.array([[0, 1, 2], [0, 1, 3]]), 1000)
    assert f.tolist() == [[0, 1, 2]]  # the other has no area
    loom_mesh.write_glb(tmp_path / 's.glb', v, f, np.zeros((4, 3)))
    data = (tmp_path / 's.glb').read_bytes()
    n = struct.unpack('<I', data[12:16])[0]
    normals = np.frombuffer(data, '<f4', 12, 28 + n + 48).reshape(4, 3)
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
