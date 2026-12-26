"""Quest capture -> COLMAP dataset (left/00012.jpg, right/00012.jpg with the headset's poses) and a
coloured point cloud from its depth maps. The number is the moment both cameras took together."""

import json
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

from loom_cv import cv2
import loom
import numpy as np
from quest import Capture, depth_points
from scipy.spatial.transform import Rotation

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
from colmap_io import write_text_model  # noqa: E402

OUT, MAX_TURN = E['LOOM_OUT'], float(E['LOOM_P_MAX_TURN_DEG_S'])
VOXEL, MAX_DEPTH, MIN_SEEN = float(E['LOOM_P_VOXEL']), float(E['LOOM_P_MAX_DEPTH']), int(E['LOOM_P_MIN_SEEN'])
QUALITY = [cv2.IMWRITE_JPEG_QUALITY, int(E['LOOM_P_JPEG_QUALITY'])]
DS = os.path.join(OUT, 'dataset')
shutil.rmtree(DS, ignore_errors=True)

loom.stage('read')
cap = Capture(E['LOOM_IN_CAPTURE'])
cams = {i: {'id': i, 'model': 'PINHOLE', 'width': c[0], 'height': c[1], 'params': list(c[2:])} for i, c in enumerate(cap.cams.values(), 1)}
cam_id = {s: i for i, s in enumerate(cap.cams, 1)}
for s in cap.photos:
    os.makedirs(os.path.join(DS, 'images', s))

shots, fast, outside = [], 0, 0
moments = cap.moments()
for m, sides in enumerate(moments, 1):
    for s, ms in sides.items():
        if not cap.covers(ms / 1000):
            outside += 1
        elif MAX_TURN and cap.turn_rate(ms / 1000) > MAX_TURN:
            fast += 1
        else:
            shots.append((m, s, ms))
if not shots:
    sys.exit('no picture left: raise max_turn_deg_s')

loom.stage('photos')


def save(shot):
    m, s, ms = shot
    img = cap.photo(s, ms)
    c = cams[cam_id[s]]
    if img is None or img.shape[:2] != (c['height'], c['width']):
        sys.exit(f'{s} picture {ms}: cannot be read at {c["width"]} x {c["height"]}')
    name = f'{s}/{m:05d}.jpg'
    cv2.imwrite(os.path.join(DS, 'images', name), img, QUALITY)
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    return name, small


views, imgs = [], []
with ThreadPoolExecutor(4) as pool:
    # in groups, so a large capture is not held in memory undecoded
    done = (r for k in range(0, len(shots), 16) for r in pool.map(save, shots[k : k + 16]))
    for i, ((m, s, ms), (name, small)) in enumerate(zip(shots, done), 1):
        loom.progress(i, len(shots), 'photos')
        Tcw = np.linalg.inv(cap.camera_pose(s, ms / 1000))
        q = Rotation.from_matrix(Tcw[:3, :3]).as_quat()
        imgs.append({'id': i, 'camera_id': cam_id[s], 'name': name, 'qvec': [q[3], *q[:3]], 'tvec': Tcw[:3, 3]})
        views.append((ms / 1000, Tcw, cams[cam_id[s]]['params'], small))

loom.stage('depth')
view_t = np.array([v[0] for v in views])
keys, sums = np.zeros((0, 3), np.int64), np.zeros((0, 8))  # per voxel: xyz, rgb, colour count, depth maps


def merge(k, v):
    """Add up rows that share a voxel."""
    u, inv = np.unique(k, axis=0, return_inverse=True)
    out = np.zeros((len(u), v.shape[1]))
    np.add.at(out, inv.ravel(), v)
    return u, out


n_maps, parts = 0, []
for t, T, z, tangents in cap.depth_maps():
    p = depth_points(z, tangents, MAX_DEPTH) @ T[:3, :3].T + T[:3, 3]
    n_maps += 1
    if not len(p):
        continue
    rgb, seen = np.zeros((len(p), 3)), np.zeros(len(p))
    for k in np.argsort(abs(view_t - t))[:2]:  # colour from the pictures taken closest in time
        if abs(view_t[k] - t) > 0.25:
            continue
        _, Tcw, (fx, fy, cx, cy), small = views[k]
        c = p @ Tcw[:3, :3].T + Tcw[:3, 3]
        h, w = small.shape[:2]
        front = c[:, 2] > 0.1
        zc = np.where(front, c[:, 2], 1)
        x, y = (c[:, 0] / zc * fx + cx) / 4, (c[:, 1] / zc * fy + cy) / 4
        ok = front & (x >= 0) & (x < w) & (y >= 0) & (y < h)
        rgb[ok] += small[y[ok].astype(int), x[ok].astype(int), ::-1]
        seen[ok] += 1
    k, v = merge(np.floor(p / VOXEL).astype(np.int64), np.c_[p, rgb, seen, np.ones(len(p))])
    v[:, [0, 1, 2]] /= v[:, 7:8]  # one vote per depth map
    v[:, 7] = 1
    parts.append((k, v))
    if len(parts) == 32:
        keys, sums = merge(np.vstack([keys, *(a for a, _ in parts)]), np.vstack([sums, *(b for _, b in parts)]))
        parts = []
if parts:
    keys, sums = merge(np.vstack([keys, *(a for a, _ in parts)]), np.vstack([sums, *(b for _, b in parts)]))
keep = sums[:, 7] >= MIN_SEEN
if not keep.any():
    sys.exit('no depth maps in this capture (or none agree): there is nothing to start the splat from')
sums = sums[keep]
xyz = sums[:, :3] / sums[:, 7:8]
rgb = np.where(sums[:, 6:7] > 0, sums[:, 3:6] / np.maximum(sums[:, 6:7], 1), 128).round().clip(0, 255).astype(np.uint8)

v = np.zeros(len(xyz), [('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('red', 'u1'), ('green', 'u1'), ('blue', 'u1')])
for i, c in enumerate(('x', 'y', 'z')):
    v[c] = xyz[:, i]
for i, c in enumerate(('red', 'green', 'blue')):
    v[c] = rgb[:, i]
with open(os.path.join(OUT, 'points.ply'), 'wb') as f:
    props = ''.join(f'property {"uchar" if v.dtype[n].kind == "u" else "float"} {n}\n' for n in v.dtype.names)
    f.write(f'ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n{props}end_header\n'.encode() + v.tobytes())
some = np.random.default_rng(0).permutation(len(xyz))[:200000]
write_text_model(os.path.join(DS, 'sparse/0'), cams, imgs, np.c_[xyz[some], rgb[some]])
json.dump({'up': [0, -1, 0]}, open(os.path.join(DS, 'world.json'), 'w'))  # for dataset.upright: the headset knows gravity

for k, x in (('images', len(imgs)), ('left_out_fast', fast), ('depth_maps', n_maps), ('points', len(xyz))):
    loom.metric(k, x)
print(f'{len(moments)} moments, {len(imgs)} pictures kept; left out: {fast} while turning fast, {outside} without a head pose')
print(f'{n_maps} depth maps -> {len(xyz):,} points, {np.ptp(xyz, axis=0).round(2)} m')
