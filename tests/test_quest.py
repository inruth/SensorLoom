"""modules/ingest/quest: axes, picture formats and depth of a Quest capture, on a small one made here."""

import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, 'modules', 'ingest', 'quest'))
import quest  # noqa: E402

W = 64


@pytest.fixture(params=['folder', 'zip'])
def capture(request, tmp_path):
    """A head at (1, 1.5, 2) in Unity axes looking along +z at a wall 2 m away, then turning right."""
    d = tmp_path / 'walk'
    for s in quest.SIDES:
        (d / f'{s}_camera_rgb').mkdir(parents=True)
        (d / f'{s}_depth').mkdir()
        x = -0.03 if s == 'left' else 0.03
        (d / f'{s}_camera_characteristics.json').write_text(
            json.dumps(
                {
                    # half a turn about x: the camera looks where the head looks
                    'pose': {'translation': [x, 0, 0], 'rotation': [1, 0, 0, 0]},
                    'intrinsics': {'fx': 32.0, 'fy': 32.0, 'cx': 32.0, 'cy': 32.0},
                    'sensor': {'pixelArraySize': {'width': W, 'height': W}},
                }
            )
        )
        for k in range(3):
            ms = 1000 + 500 * k + (4 if s == 'right' else 0)
            cv2.imwrite(str(d / f'{s}_camera_rgb' / f'{ms}.png'), np.full((W, W, 3), 50 * k, np.uint8))
        np.full((8, 8), 1 - 0.1 / 2.0, '<f4').tofile(d / f'{s}_depth' / '1000.raw')
        head = 'timestamp_ms,create_pose_location_x,create_pose_location_y,create_pose_location_z,create_pose_rotation_x,create_pose_rotation_y,'
        head += 'create_pose_rotation_z,create_pose_rotation_w,fov_left_angle_tangent,fov_right_angle_tangent,fov_top_angle_tangent,fov_down_angle_tangent,'
        (d / f'{s}_depth_descriptors.csv').write_text(head + f'near_z,far_z,width,height\n1000,{1 + x},1.5,2,0,0,0,1,1,1,1,0.5,0.1,Infinity,8,8\n')
    rows = ['unix_time,ovr_timestamp,pos_x,pos_y,pos_z,rot_x,rot_y,rot_z,rot_w']
    for ms in range(900, 2101, 10):
        a = np.radians(90 * np.clip((ms - 1500) / 500, 0, 1)) / 2  # 90 degrees right in the last half second
        rows.append(f'{ms},0,1,1.5,2,0,{np.sin(a)},0,{np.cos(a)}')
    (d / 'hmd_poses.csv').write_text('\n'.join(rows))
    if request.param == 'folder':
        return str(d)
    z = tmp_path / 'walk.zip'
    with zipfile.ZipFile(z, 'w') as f:
        for r, _, fs in os.walk(d):
            for n in fs:
                f.write(os.path.join(r, n), os.path.relpath(os.path.join(r, n), tmp_path))
    return str(z)


def test_axes(capture):
    c = quest.Capture(capture)
    T = c.camera_pose('left', 1.0)
    # x right, y down, z forward: a level camera looking ahead has no rotation
    np.testing.assert_allclose(T[:3, 3], [0.97, -1.5, 2], atol=1e-9)
    np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-9)
    np.testing.assert_allclose(c.camera_pose('left', 2.0)[:3, 2], [1, 0, 0], atol=1e-6)  # after turning right
    assert c.turn_rate(1.2) == pytest.approx(0, abs=1e-3) and c.turn_rate(1.75) == pytest.approx(180, rel=0.01)


def test_moments_pair_the_cameras(capture):
    c = quest.Capture(capture)
    assert c.moments() == [{'left': 1000 + 500 * k, 'right': 1004 + 500 * k} for k in range(3)]
    assert c.photo('right', 1504)[0, 0].tolist() == [50, 50, 50]


def test_depth_lands_on_the_wall(capture):
    maps = list(quest.Capture(capture).depth_maps())
    assert len(maps) == 2
    t, T, z, tangents = maps[0]
    p = quest.depth_points(z, tangents, 4.0) @ T[:3, :3].T + T[:3, 3]
    assert len(p) == 64
    np.testing.assert_allclose(p[:, 2], 4.0, atol=1e-5)  # 2 m in front of the head
    assert p[0, 1] < p[-1, 1]  # the first row is the top one
    assert -p[:, 1].min() == pytest.approx(1.5 + 2 * (1 - 1.5 / 16), abs=1e-4)
    assert len(quest.depth_points(z, tangents, 1.0)) == 0


def test_yuv_strides_and_colour():
    h, w, row = 4, 6, 8
    y = np.full((h, row), 81, np.uint8)
    u = np.full((h // 2, row), 90, np.uint8)
    v = np.full((h // 2, row), 240, np.uint8)
    fmt = {
        'width': w,
        'height': h,
        'planes': [{'rowStride': row, 'pixelStride': 1, 'bufferSize': h * row}] + [{'rowStride': row, 'pixelStride': 2, 'bufferSize': h * row // 2 - 1}] * 2,
    }
    img = quest.yuv_to_bgr(y.tobytes() + u.tobytes()[:-1] + v.tobytes()[:-1], fmt)
    assert img.shape == (h, w, 3)
    np.testing.assert_allclose(img.reshape(-1, 3), np.tile([0, 0, 255], (h * w, 1)), atol=2)  # BT.601 red


def test_not_a_capture(tmp_path):
    with pytest.raises(SystemExit, match='not a Quest capture'):
        quest.Capture(str(tmp_path))
