"""lib/loom_upright and modules/dataset/upright: a made-up room, turned any way, comes out upright."""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, 'lib'))
import loom_upright as lu  # noqa: E402


def room(rng, n=20000):
    """4 x 3 m, 2.5 m high; x right, y down, z forward, floor at 0. A person looks around, slightly down."""
    a = rng.uniform(0, 1, (n, 2))
    floor, ceiling = np.c_[a[:, 0] * 4, 0 * a[:, 0], a[:, 1] * 3], np.c_[a[:, 0] * 4, 0 * a[:, 0] - 2.5, a[:, 1] * 3]
    left, back = np.c_[0 * a[:, 0], -a[:, 1] * 2.5, a[:, 0] * 3], np.c_[a[:, 0] * 4, -a[:, 1] * 2.5, 0 * a[:, 0]]
    xyz = np.vstack([floor, ceiling, left, back]) - [2, 0, 1.5]
    yaw = np.linspace(0, 330, 40)
    Rwc = Rotation.from_euler('yxz', np.c_[yaw, rng.uniform(-25, 5, 40), rng.uniform(-4, 4, 40)], degrees=True).as_matrix()
    return Rwc, np.c_[rng.uniform(-1, 1, 40), np.full(40, -1.6), rng.uniform(-1, 1, 40)], xyz


@pytest.mark.parametrize('seed', range(4))
def test_any_orientation_ends_up_upright(seed):
    Rwc, centres, xyz = room(np.random.default_rng(seed))
    Q = Rotation.random(random_state=seed).as_matrix()
    R, t, how = lu.upright(Q @ Rwc, centres @ Q.T + 5, xyz @ Q.T + 5)
    back = (xyz @ Q.T + 5) @ R.T + t
    assert how == 'up from floor / ceiling, walls square to the axes'
    assert np.degrees(np.arccos((R @ Q)[1, 1])) < 0.3  # down is down
    np.testing.assert_allclose(back[:20000, 1], 0, atol=0.03)  # the floor is at 0
    assert np.ptp(back[40000:60000], axis=0)[[0, 2]].min() < 0.05  # a wall runs along an axis
    assert np.linalg.det(R) == pytest.approx(1)


def test_known_up_is_kept_and_few_points_are_fine():
    Rwc, centres, _ = room(np.random.default_rng(0))
    R, _, how = lu.upright(Rwc, centres, np.zeros((0, 3)), up=[0, 0, 1])
    np.testing.assert_allclose(R @ [0, 0, 1], [0, -1, 0], atol=1e-12)
    assert how.startswith('up from the recording')
    assert lu.upright(Rwc, centres, np.zeros((0, 3)))[2].startswith('up from the cameras')
    np.testing.assert_allclose(lu.turn_onto([0, 1, 0], [0, -1, 0]) @ [0, 1, 0], [0, -1, 0], atol=1e-12)


def test_poses_points_and_clouds_turn_together(tmp_path):
    pytest.importorskip('plyfile')
    from colmap_io import read_model, read_ply_points, world_to_cam, write_text_model
    from plyfile import PlyData, PlyElement

    Rwc, centres, xyz = room(np.random.default_rng(0))
    Q = Rotation.random(random_state=9).as_matrix()
    Rwc, centres, xyz = Q @ Rwc, centres @ Q.T, xyz @ Q.T
    src, out = tmp_path / 'src', tmp_path / 'out'
    (src / 'images').mkdir(parents=True)
    out.mkdir()
    imgs = []
    for i, (R, c) in enumerate(zip(Rwc, centres), 1):
        q = Rotation.from_matrix(R.T).as_quat()
        imgs.append({'id': i, 'camera_id': 1, 'name': f'{i:05d}.jpg', 'qvec': [q[3], *q[:3]], 'tvec': -R.T @ c})
    cams = {1: {'id': 1, 'model': 'PINHOLE', 'width': 64, 'height': 64, 'params': [40, 40, 32, 32]}}
    write_text_model(str(src / 'sparse/0'), cams, imgs, np.c_[xyz[::40], np.full((len(xyz[::40]), 3), 9)])
    v = np.zeros(len(xyz), [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
    v['x'], v['y'], v['z'], v['red'] = *xyz.T, 7
    PlyData([PlyElement.describe(v, 'vertex')]).write(str(tmp_path / 'map.ply'))
    env = {**os.environ, 'LOOM_ROOT': ROOT, 'PYTHONPATH': os.path.join(ROOT, 'lib'), 'LOOM_OUT': str(out)}
    env |= {'LOOM_IN_DATASET': str(src), 'LOOM_IN_POINTS': str(tmp_path / 'map.ply')}
    subprocess.run([sys.executable, os.path.join(ROOT, 'modules/dataset/upright/upright.py')], env=env, check=True)

    _, new, pts = read_model(str(out / 'dataset/sparse/0'))
    cloud = read_ply_points(str(out / 'points.ply'))[0]
    T = json.load(open(out / 'transform.json'))
    np.testing.assert_allclose(cloud, xyz @ np.array(T['R']).T + T['t'], atol=1e-4)
    assert PlyData.read(str(out / 'points.ply'))['vertex']['red'][0] == 7 and len(pts) == len(xyz[::40])
    for a, b in zip(imgs, new):  # every point keeps its place in every camera
        assert a['name'] == b['name']
        (Ra, ta), (Rb, tb) = world_to_cam(a), world_to_cam(b)
        np.testing.assert_allclose(xyz[:50] @ Ra.T + ta, cloud[:50] @ Rb.T + tb, atol=1e-3)
    assert (out / 'dataset/images').samefile(src / 'images')  # linked, not copied
