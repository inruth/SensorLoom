"""Entry check: the LiDAR map drawn over a few frames of every camera -> check/*.jpg + check.jpg.

The map is drawn from each camera as dots coloured by distance (blue near, red far; nearest
surface only). If the calibration (camera position on the rig, intrinsics, time offset) is
right, the colour changes line up with the edges in the photo: door and window frames, table
edges, a person in front of a wall. If they are shifted or turned, fix the extrinsic or time_offset_s of that
camera in the rig file.
"""

import json
import os
import sys

from loom_cv import cv2
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import read_ply  # noqa: E402

E = os.environ
OUT, DS = E['LOOM_OUT'], E['LOOM_IN_DATASET']
PER_CAMERA = int(E['LOOM_P_CHECK_FRAMES'])
xyz, _ = read_ply(E['LOOM_IN_MAP'])
sp = os.path.join(DS, 'sparse', '0')

cams = {}
for line in open(os.path.join(sp, 'cameras.txt')):
    w = line.split()
    if w and not w[0].startswith('#'):
        cams[int(w[0])] = (int(w[2]), int(w[3]), *map(float, w[4:8]))
imgs = {}
lines = [ln for ln in open(os.path.join(sp, 'images.txt')) if ln.strip() and not ln.startswith('#')]
for ln in lines:
    w = ln.split()
    if len(w) >= 10:
        qw, qx, qy, qz, tx, ty, tz = map(float, w[1:8])
        imgs.setdefault(int(w[8]), []).append((w[9], Rotation.from_quat([qx, qy, qz, qw]).as_matrix(), np.array([tx, ty, tz])))


def dots_over(img, R, t, cam):
    """The photo with the map drawn as dots coloured by distance: nearest surface only, one dot per
    small cell, isolated stray points (people, reflections, noise) left out."""
    W, H, fx, fy, cx, cy = cam
    pc = xyz @ R.T + t
    z = pc[:, 2]
    k = (z > 0.3) & (z < 40)
    u = fx * pc[k, 0] / z[k] + cx
    v = fy * pc[k, 1] / z[k] + cy
    d = z[k].astype(np.float32)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    u, v, d = u[inside], v[inside], d[inside]
    c = max(3, W // 200)
    gw, gh = int(W // c) + 1, int(H // c) + 1
    cell = (v // c).astype(np.int64) * gw + (u // c).astype(np.int64)
    order = np.argsort(-d)  # far first: the nearest point of each cell is written last
    best = np.full(gw * gh, -1, np.int64)
    best[cell[order]] = order
    depth = np.full(gw * gh, np.nan, np.float32)
    has = best >= 0
    depth[has] = d[best[has]]
    depth = depth.reshape(gh, gw)
    filled = np.where(np.isnan(depth), 0, depth)
    count = cv2.boxFilter((~np.isnan(depth)).astype(np.float32), -1, (5, 5), normalize=False)
    mean = cv2.boxFilter(filled, -1, (5, 5), normalize=False) / np.maximum(count, 1)
    keep = (~np.isnan(depth)) & (count >= 6) & (depth > 0.6 * mean)  # drop lone points in front of their neighbours
    sel = best.reshape(gh, gw)[keep]
    lo, hi = np.percentile(d[sel], [2, 98]) if len(sel) else (0.5, 40)  # colour scale of this view
    scale = np.log(d[sel] / lo) / max(np.log(hi / lo), 1e-6)
    colours = cv2.applyColorMap(np.clip(scale * 255, 0, 255).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)[:, 0]
    over = (img * 0.75).astype(np.uint8)
    r = max(1, c // 2)
    for (x, y), col in zip(np.column_stack([u[sel], v[sel]]).astype(int), colours):
        cv2.circle(over, (int(x), int(y)), r, tuple(int(q) for q in col), -1)
    return over, int(len(d))


loom.stage('draw')
os.makedirs(os.path.join(OUT, 'check'), exist_ok=True)
tiles, report = [], {}
for cid, (W, H, fx, fy, cx, cy) in sorted(cams.items()):
    group = imgs.get(cid, [])
    pick = [group[int(k)] for k in np.linspace(0, len(group) - 1, min(PER_CAMERA, len(group)))] if group else []
    for name, R, t in pick:
        img = cv2.imread(os.path.join(DS, 'images', name))
        over, n_pts = dots_over(img, R, t, (W, H, fx, fy, cx, cy))
        out = os.path.join(OUT, 'check', name.replace('/', '_'))
        cv2.imwrite(out, over, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tile = cv2.resize(over, (480, round(480 * H / W)))
        cv2.putText(tile, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        tiles.append(tile)
        report[name] = n_pts
if tiles:
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    cols = max(1, min(PER_CAMERA, 4))
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r : r + cols]) for r in range(0, len(tiles), cols)])
    cv2.imwrite(os.path.join(OUT, 'check.jpg'), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
print(f'{len(report)} frames drawn: {OUT}/check.jpg (map dots: blue near, red far)')
json.dump({'frames': report, 'summary': 'check.jpg'}, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
