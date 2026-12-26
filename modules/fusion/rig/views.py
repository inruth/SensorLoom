"""Entry views: camera frames with poses from the trajectory -> COLMAP dataset, and the map coloured.

A new capture moment starts whenever the rig has moved `frame_every_m` or turned `frame_every_deg`;
every camera keeps one frame per moment, named after its number (front/00012.jpg); undistort it to pinhole (fisheye: one view, 360: a
ring of views); pose = trajectory at the frame time x the camera's place on the rig. Then every
map point takes the mean colour of the frames that see it (nearest surface only).
"""

import json
import os
import shutil
import sys

from loom_cv import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import Moments, Trajectory, camera_frames, inv, load_resolved, open_bag, pinhole_views, read_ply, remap, sensors_of, write_colmap, write_ply  # noqa: E402

E = os.environ
OUT = E['LOOM_OUT']
P = lambda k: E['LOOM_P_' + k.upper()]  # noqa: E731
EVERY_M, EVERY_DEG = float(P('frame_every_m')), float(P('frame_every_deg'))
WIDTH, FISH_FOV = int(P('out_width')), float(P('fisheye_fov'))
EQ_VIEWS, EQ_FOV = int(P('equirect_views')), float(P('equirect_fov'))
MAX_FRAMES, MAX_PTS = int(P('max_frames')), int(P('max_points3d'))
rj = load_resolved(E['LOOM_IN_RIG'])
traj = Trajectory(E['LOOM_IN_TRAJECTORY'])
moments = Moments(traj, EVERY_M, EVERY_DEG)
xyz, _ = read_ply(E['LOOM_IN_MAP'])
DS = os.path.join(OUT, 'dataset')
shutil.rmtree(DS, ignore_errors=True)  # a rerun leaves no pictures of the last one
os.makedirs(os.path.join(DS, 'images'))

col_sum = np.zeros((len(xyz), 3))
col_n = np.zeros(len(xyz))
cams, imgs = {}, []


def colour(img, K, Twc, mask):
    """Add this view's colour to the map points it sees (z-buffer at quarter resolution)."""
    h, w = img.shape[:2]
    Tcw = inv(Twc)
    pc = xyz @ Tcw[:3, :3].T + Tcw[:3, 3]
    z = pc[:, 2]
    ok = z > 0.2
    idx = np.nonzero(ok)[0]
    u = K[0, 0] * pc[idx, 0] / z[idx] + K[0, 2]
    v = K[1, 1] * pc[idx, 1] / z[idx] + K[1, 2]
    inside = (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    idx, u, v = idx[inside], u[inside], v[inside]
    if not len(idx):
        return
    s = 4
    cell = (v // s).astype(np.int64) * (w // s + 1) + (u // s).astype(np.int64)
    order = np.argsort(-z[idx])  # far first, so the nearest point of a cell is written last
    best = np.full((h // s + 1) * (w // s + 1), -1, np.int64)
    best[cell[order]] = np.arange(len(idx))[order]
    near = z[idx] <= z[idx[best[cell]]] * 1.03 + 0.03  # on the nearest surface of its cell
    ui, vi = u.astype(int), v.astype(int)
    if mask is not None:
        near &= mask[vi, ui] > 127
    sel = idx[near]
    col_sum[sel] += img[vi[near], ui[near], ::-1]
    col_n[sel] += 1


reader = open_bag(E['LOOM_IN_BAG'])
n_img = 0
try:
    for s in sensors_of(rj, 'camera'):
        loom.stage(f'camera {s["id"]}')
        plans = pinhole_views(s, fov_deg=EQ_FOV if s['model'] == 'equirect' else FISH_FOV, views=EQ_VIEWS, out_width=WIDTH or None)
        mask = None
        if s.get('mask'):
            mp = s['mask'] if os.path.isabs(s['mask']) else os.path.join(rj.get('rig_dir', ''), s['mask'])
            mask = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                sys.exit(f'views: {s["id"]}: mask {mp} not found')
            mask = cv2.resize(mask, (s['width'], s['height']), interpolation=cv2.INTER_NEAREST)
        for k, (suffix, K, size, m1, m2, T_cam_view) in enumerate(plans):
            cid = len(cams) + 1
            cams[cid] = (size[0], size[1], K[0, 0], K[1, 1], K[0, 2], K[1, 2])
            plans[k] = (suffix, K, size, m1, m2, T_cam_view, cid, None if mask is None else remap(mask, m1, m2, size, nearest=True))
        state = {'pose': None, 'moment': None}

        def keep(t_raw, s=s, state=state):
            """The camera's first frame of each capture moment."""
            t = t_raw + s['time_offset_s']
            m = moments.number(t)
            if m is None or m == state['moment']:
                return False
            state['pose'], state['moment'] = traj.poses(t)[0] @ s['T_base_sensor'], m
            return True

        kept = 0
        for n, (t, frame) in enumerate(camera_frames(reader, s['topic'], s['msgtype'], want=keep), 1):
            loom.progress(n, s['messages'], 'frames')
            t = t + s['time_offset_s']
            if t > traj.t[-1] + 1.0:  # past the end of the trajectory (a shortened test run)
                break
            if frame is None:
                continue
            Twc0 = state['pose']
            for suffix, K, size, m1, m2, T_cam_view, cid, vmask in plans:
                n_img += 1
                name = f'{s["id"]}{"_" + suffix if suffix else ""}/{state["moment"]:05d}.jpg'
                view = remap(frame, m1, m2, size)
                Twc = Twc0 @ T_cam_view
                os.makedirs(os.path.dirname(os.path.join(DS, 'images', name)), exist_ok=True)
                cv2.imwrite(os.path.join(DS, 'images', name), view, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if vmask is not None:
                    mpath = os.path.join(DS, 'masks', name + '.png')
                    os.makedirs(os.path.dirname(mpath), exist_ok=True)
                    cv2.imwrite(mpath, vmask)
                imgs.append((n_img, cid, name, Twc))
                colour(view, K, Twc, vmask)
            kept += 1
            if MAX_FRAMES and kept >= MAX_FRAMES:
                break
        print(f'{s["id"]}: {kept} frames kept ({len(plans)} view(s) each) of {s["messages"]}')
finally:
    reader.close()
if not imgs:
    sys.exit('views: no camera frame inside the trajectory time range')

loom.stage('colours')
seen = col_n > 0
rgb = np.full((len(xyz), 3), 128, np.uint8)
rgb[seen] = np.clip(col_sum[seen] / col_n[seen, None], 0, 255).astype(np.uint8)
write_ply(os.path.join(OUT, 'map.ply'), xyz, rgb)
pick = np.nonzero(seen)[0]
if len(pick) > MAX_PTS:
    pick = np.random.default_rng(0).choice(pick, MAX_PTS, replace=False)
write_colmap(os.path.join(DS, 'sparse', '0'), cams, imgs, xyz[pick], rgb[pick])
print(f'{len(moments)} capture moments, {len(imgs)} images, {len(cams)} camera models; {seen.mean():.0%} of {len(xyz):,} map points seen by a camera')
json.dump(
    {'moments': len(moments), 'images': len(imgs), 'cameras': len(cams), 'map_points_coloured': float(seen.mean())},
    open(os.path.join(OUT, 'summary.json'), 'w'),
    indent=1,
)
loom.metric('moments', len(moments))
loom.metric('images', len(imgs))
loom.metric('map_coloured', round(float(seen.mean()), 3))
