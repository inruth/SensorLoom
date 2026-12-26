"""360 pictures (equirectangular) as flat views, and those views as a COLMAP rig.

COLMAP has no lens that sees all around: it solves such a video as a wide flat picture and gets a wrong scene.
Cut into flat views it is exact, and since the views of one moment share their centre and their angles are
known, COLMAP places all of them at once (sfm.colmap, rig.json)."""

import json
import re

import numpy as np

VIEWS = 8  # all around, each overlapping its neighbours by half
FOV = 90.0
PITCH = -10.0  # a little down: less sky, still not the one who carries the camera
MAX_SIZE = 1600


def says_equirect(ffmpeg_info):
    """Whether `ffmpeg -i` reports a full equirectangular video ("spherical: equirectangular")."""
    return re.search(r'spherical:\s*equirectangular\s*(?:\(|$)', ffmpeg_info, re.M | re.I) is not None


def best_video(ffmpeg_info):
    """The largest video stream of a file, as ffmpeg takes by itself, -> ("0:1", width, height); None if there is none."""
    found = re.findall(r'Stream #(\d+:\d+).*?: Video: (?!.*attached pic).*?[ ,](\d{2,5})x(\d{2,5})[ ,\n]', ffmpeg_info)
    best = max(found, key=lambda f: int(f[1]) * int(f[2]), default=None)  # the first of equal ones
    return best and (best[0], int(best[1]), int(best[2]))


def looks_equirect(img):
    """Whether a picture is a full panorama by itself, for videos that lost the note when they were trimmed: twice
    as wide as high, the left edge goes on at the right one, and the top row is one point of the sky or ceiling.
    None if it shows too little to tell: black, a title on a plain colour."""
    from loom_cv import cv2

    if abs(img.shape[1] / img.shape[0] - 2) > 0.01:
        return False
    s = cv2.resize(img, (512, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    if (s.std(axis=0).mean(axis=1) > 5).mean() < 0.95:  # columns with nothing in them
        return None
    seam = np.abs(s[:, 0] - s[:, -1]).mean()
    step = np.abs(s[:, 1:] - s[:, :-1]).mean()  # what neighbouring columns differ by
    apart = np.abs(s - np.roll(s, 128, axis=1)).mean()  # what distant ones do
    top = np.abs(np.diff(s[0], axis=0)).mean() + s[0].std(axis=0).mean()
    return bool(seam < 3 * step + 1 and seam < 0.5 * apart and top < 0.35 * s.std(axis=(0, 1)).mean() + 2)


def agree(answers):
    """Several pictures of a video, one answer: enough of them have to tell, and nearly all the same."""
    told = [a for a in answers if a is not None]
    return len(told) >= 2 and sum(told) >= 0.7 * len(told)


def yaws():
    return [(360.0 / VIEWS * v + 180) % 360 - 180 for v in range(VIEWS)]


def view_size(picture, wanted=0):
    """A view as sharp as the panorama: 90 of its 360 degrees, a multiple of 8."""
    if wanted:
        return wanted
    from loom_cv import cv2

    h, w = cv2.imread(picture).shape[:2]
    if not 1.9 < w / h < 2.1:
        raise SystemExit(f'a full 360 picture is twice as wide as high; this one is {w} x {h}. Set panorama = no if it is a normal video.')
    return min(MAX_SIZE, w // 4) // 8 * 8


def ffmpeg_graph(size, fps, stream='0:v'):
    """-> (filter_complex, the names of its outputs)."""
    parts = [f'[{stream}]fps={fps:g},split={VIEWS}' + ''.join(f'[s{v}]' for v in range(VIEWS))]
    for v, yaw in enumerate(yaws()):
        parts.append(f'[s{v}]v360=e:flat:h_fov={FOV:g}:v_fov={FOV:g}:yaw={yaw:g}:pitch={PITCH:g}:w={size}:h={size}[v{v}]')
    return ';'.join(parts), [f'[v{v}]' for v in range(VIEWS)]


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]]}[axis])


def world_from_view(yaw, pitch=PITCH):
    """Camera axes x right, y down, z forward; yaw turns right, pitch up."""
    return _rot('y', yaw) @ _rot('x', pitch)


def _quat(R):
    """Rotation matrix -> w, x, y, z."""
    w, x, y, z = (
        1 + R[0, 0] + R[1, 1] + R[2, 2],
        1 + R[0, 0] - R[1, 1] - R[2, 2],
        1 - R[0, 0] + R[1, 1] - R[2, 2],
        1 - R[0, 0] - R[1, 1] + R[2, 2],
    )
    q = np.sqrt(np.maximum([w, x, y, z], 0)) / 2
    q[1:] = np.copysign(q[1:], [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if q[0] < 1e-6:  # half a turn: the signs come from the products of the axis
        k = int(np.argmax(q[1:]))
        for j in range(3):
            if j != k:
                q[1 + j] = np.copysign(q[1 + j], R[j, k] + R[k, j])
    return [float(v) for v in q]


def write_rig(path, size):
    f = size / 2 / np.tan(np.radians(FOV) / 2)
    first = world_from_view(yaws()[0])
    cams = []
    for v, yaw in enumerate(yaws()):
        cam = {'image_prefix': f'v{v}/'}
        if v == 0:
            cam['ref_sensor'] = True
        else:
            cam['cam_from_rig_rotation'] = _quat(world_from_view(yaw).T @ first)
            cam['cam_from_rig_translation'] = [0.0, 0.0, 0.0]
        cam['camera_model_name'] = 'PINHOLE'
        cam['camera_params'] = [float(f), float(f), size / 2, size / 2]
        cams.append(cam)
    with open(path, 'w', newline='\n') as out:
        json.dump([{'cameras': cams}], out, indent=1)
