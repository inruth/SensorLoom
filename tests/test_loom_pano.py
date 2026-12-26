"""360 videos as flat views (lib/loom_pano.py, modules/ingest/video)."""

import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, os.path.join(ROOT, 'lib'))
import loom_colmap  # noqa: E402
import loom_pano  # noqa: E402

cv2 = pytest.importorskip('cv2')


def matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def test_what_ffmpeg_says():
    assert loom_pano.says_equirect('    Side data:\n      spherical: equirectangular \n')
    assert loom_pano.says_equirect('      spherical: equirectangular (0.000000/0.000000/0.000000) \n')
    assert not loom_pano.says_equirect('      spherical: cubemap \n')
    assert not loom_pano.says_equirect('Stream #0:0: Video: h264, 3840x1920, 25 fps\n')


def test_rig_angles(tmp_path):
    loom_pano.write_rig(tmp_path / 'rig.json', 1200)
    cams = json.load(open(tmp_path / 'rig.json'))[0]['cameras']
    assert len(cams) == 8 and cams[0]['ref_sensor']
    first = loom_pano.world_from_view(0)
    for cam, yaw in list(zip(cams, loom_pano.yaws()))[1:]:
        want = loom_pano.world_from_view(yaw).T @ first
        assert np.allclose(matrix(cam['cam_from_rig_rotation']), want, atol=1e-9), yaw
    assert np.allclose(cams[3]['camera_params'], 600)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg')
def test_views_of_a_panorama(tmp_path):
    """A dot at a known direction shows up in every view where the rig's angles say it should."""
    w, h = 1600, 800
    pano = np.full((h, w, 3), 40, np.uint8)
    yaw, pitch = 30.0, 5.0
    cv2.circle(pano, (round((yaw / 360 + 0.5) * w), round((0.5 - pitch / 180) * h)), 6, (255, 255, 255), -1)
    cv2.imwrite(str(tmp_path / 'p.png'), pano)
    clip = tmp_path / 'clip.mp4'
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-loop', '1', '-i', tmp_path / 'p.png', '-t', '2', '-r', '4', '-pix_fmt', 'yuv420p', clip], check=True)
    out = tmp_path / 'out'
    out.mkdir()
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'lib'), LOOM_IN_VIDEO=str(clip), LOOM_OUT=str(out))
    env.update(LOOM_P_FPS='2', LOOM_P_SHARP_PICK='1', LOOM_P_PANORAMA='yes', LOOM_P_VIEW_SIZE='0')
    module = os.path.join(ROOT, 'modules/ingest/video/extract.py')
    for pick in '12':  # straight from the video, and by way of the sharpest pick
        subprocess.run([sys.executable, module], env=dict(env, LOOM_P_SHARP_PICK=pick), check=True)
        assert sorted(os.listdir(out)) == ['frames.csv', 'images', 'rig.json']
        n = len(os.listdir(out / 'images/v0'))
        assert n in (4, 5) and len(open(out / 'frames.csv').readlines()) == 1 + 8 * n
        d = loom_pano.world_from_view(yaw, pitch)[:, 2]
        seen = 0
        for v, y in enumerate(loom_pano.yaws()):
            img = cv2.imread(str(out / f'images/v{v}/frame_00001.jpg'), 0)
            assert img.shape == (400, 400)
            c = loom_pano.world_from_view(y).T @ d
            if c[2] <= 0.1 or max(abs(c[0]), abs(c[1])) > 0.95 * c[2]:
                continue
            seen += 1
            r, q = np.nonzero(img > 160)
            assert abs(q.mean() - (200 + 200 * c[0] / c[2])) < 2 and abs(r.mean() - (200 + 200 * c[1] / c[2])) < 2
        assert seen == 2
    subprocess.run([sys.executable, module], env=dict(env, LOOM_P_PANORAMA='no'), check=True)
    assert sorted(os.listdir(out)) == ['frames.csv', 'images'] and os.path.exists(out / 'images/frame_00001.jpg')


def scene(w=800, h=400):
    x, y = np.meshgrid(np.linspace(0, 2 * np.pi, w, endpoint=False), np.linspace(0, np.pi, h))
    tone = 120 + 60 * np.sin(y) * np.sin(3 * x + 1) + 30 * np.sin(y) * np.cos(7 * x) + 20 * np.cos(y)
    return np.dstack([tone] * 3).astype(np.uint8)


def title(color):
    img = np.full((400, 800, 3), color, np.uint8)
    cv2.putText(img, 'My holiday', (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 8)
    return img


def test_looks_like_a_panorama():
    tone, look = scene(), loom_pano.looks_equirect
    assert look(tone) is True
    assert not look(tone[:350, :700])  # a part of one: the edges do not meet
    assert not look(np.roll(tone, 200, axis=0))  # the top row is not one point
    assert look(tone[:, :600]) is False
    assert look(np.zeros((400, 800, 3), np.uint8)) is None and look(title(0)) is None and look(title((160, 60, 20))) is None
    assert loom_pano.agree([None, True, True, True, False]) and not loom_pano.agree([True, False, False])
    assert not loom_pano.agree([None] * 7 + [True]) and not loom_pano.agree([])


def film(path, pictures, *extra):
    """Two seconds of each picture."""
    for i, p in enumerate(pictures):
        cv2.imwrite(f'{path}_{i}.png', p)
    inputs = [x for i in range(len(pictures)) for x in ('-loop', '1', '-t', '2', '-r', '4', '-i', f'{path}_{i}.png')]
    join = ''.join(f'[{i}:v]' for i in range(len(pictures))) + f'concat=n={len(pictures)}:v=1[o]'
    subprocess.run(
        ['ffmpeg', '-loglevel', 'error', '-y', *inputs, '-filter_complex', join, '-map', '[o]', '-pix_fmt', 'yuv420p', str(path), *extra], check=True
    )
    return str(path)


def run_extract(video, out, **params):
    p = {'FPS': '1', 'SHARP_PICK': '1', 'PANORAMA': 'auto', 'VIEW_SIZE': '0', **params}
    env = dict(os.environ, PYTHONPATH=os.path.join(ROOT, 'lib'), LOOM_IN_VIDEO=video, LOOM_OUT=str(out), **{f'LOOM_P_{k}': v for k, v in p.items()})
    subprocess.run([sys.executable, os.path.join(ROOT, 'modules/ingest/video/extract.py')], env=env, check=True)


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg')
def test_recognised_without_the_note(tmp_path):
    half = scene()[:, :400].repeat(2, axis=1)  # stretched: its edges do not meet
    run_extract(film(tmp_path / 'pano.mp4', [title(0), scene(), scene(), scene()]), tmp_path / 'a')
    assert (tmp_path / 'a/rig.json').exists()  # it opens with a title
    run_extract(film(tmp_path / 'flat.mp4', [title(0), half, half]), tmp_path / 'b')
    assert not (tmp_path / 'b/rig.json').exists() and (tmp_path / 'b/images/frame_00001.jpg').exists()


@pytest.mark.skipif(not shutil.which('ffmpeg'), reason='ffmpeg')
def test_keeps_what_it_did_not_write(tmp_path):
    out = tmp_path / 'mine'
    (out / 'images/v0').mkdir(parents=True)
    for f in ('images/holiday.jpg', 'images/v0/notes.txt', 'images/frame_00099.jpg'):
        (out / f).write_text('x')
    run_extract(film(tmp_path / 'c.mp4', [title(0)]), out)
    assert (out / 'images/holiday.jpg').exists() and (out / 'images/v0/notes.txt').exists()
    assert not (out / 'images/frame_00099.jpg').exists()  # left over from an earlier run


def test_largest_video_stream():
    info = (
        '  Stream #0:0[0x1]: Video: h264 (High), yuv420p(tv, bt709), 640x320, 90 kb/s, 25 fps\n'
        '  Stream #0:1[0x2](eng): Video: h264 (avc1 / 0x31637661), yuvj420p(pc), 7680x3840, 96314 kb/s, SAR 1:1 DAR 2:1\n'
        '  Stream #0:2: Video: mjpeg, yuvj420p, 9000x9000, 90k tbr (attached pic)\n'
    )
    assert loom_pano.best_video(info) == ('0:1', 7680, 3840)
    assert loom_pano.best_video('Stream #0:0: Audio: aac') is None


def test_doubts():
    def rec(fx=1000, fy=1000, placed=100, bent=0.0, points=600, others=0):
        def cam(a, b, p):
            return SimpleNamespace(focal_length_x=a, focal_length_y=b, params=[a, b, 0, 0, 0, 0, p, 0], model=SimpleNamespace(name='OPENCV'))

        return SimpleNamespace(
            cameras=dict(enumerate([cam(fx, fy, bent)] + [cam(1000, 1000, 0.0)] * others)),
            images={i: SimpleNamespace(num_points3D=points, has_pose=True) for i in range(placed)},
            num_reg_images=lambda: placed,
        )

    def doubts(views=1, **k):
        return loom_colmap.doubts(rec(**k), 100, views)

    assert doubts() == [] and doubts(fx=1005, bent=0.004, points=200, placed=70) == []
    assert doubts(fx=750) == []  # oblong pixels
    assert doubts(fx=4122, fy=2320, others=4) == []  # one odd camera of five
    assert doubts(points=60, views=8) == []  # the views of a 360 video share a moment
    assert 'stretched' in doubts(fx=4122, fy=2320)[0] and '360' in doubts(fx=4122, fy=2320)[0]
    assert 'bent' in doubts(bent=-0.18)[0]
    assert 'few points' in doubts(points=95)[0]
    assert 'only 40 of 100' in doubts(placed=40)[0]
