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
    v, f = loom_mesh.largest_parts(*room.surface())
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
