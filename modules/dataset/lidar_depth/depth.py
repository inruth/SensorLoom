"""colmap_dataset + point cloud -> same dataset (images, masks, sparse symlinked) with depths/.

depths/<image name without extension>.png: uint16 inverse depth, value = 1/z / SCALE * 65536
(0 = no depth), saved at the z-buffer size (1/downscale; readers resize with nearest).
SCALE is in depths/depth_params.json. Same encoding as Inria's depth maps, so its
loader reads them with depth_params {"scale": SCALE, "offset": 0}. Masked-out pixels get no depth.
"""

import json
import os
import shutil
import sys
import loom
import numpy as np
from loom_cv import cv2
import torch

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
from colmap_io import read_model, pinhole, world_to_cam, read_ply_points

SCALE = 4.0  # inverse depth up to 4 (z >= 0.25 m) fits in uint16
SRC, OUT = E['LOOM_IN_DATASET'], os.path.join(E['LOOM_OUT'], 'dataset')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
DS, RATIO, ZMIN = int(E['LOOM_P_DOWNSCALE']), float(E['LOOM_P_OCCLUSION_RATIO']), float(E['LOOM_P_MIN_DEPTH'])

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(os.path.join(OUT, 'depths'))
for d in ('images', 'masks', 'sky', 'movers', 'sparse'):
    if os.path.exists(os.path.join(SRC, d)):
        loom.link(os.path.join(SRC, d), os.path.join(OUT, d))
json.dump({'scale': SCALE, 'offset': 0.0, 'encoding': 'uint16 png, inverse depth / scale * 65536'}, open(os.path.join(OUT, 'depths/depth_params.json'), 'w'))

loom.stage('load')
xyz, _ = read_ply_points(E['LOOM_IN_POINTS'])
P = torch.tensor(np.asarray(xyz), dtype=torch.float32, device=dev)
cams, imgs, _ = read_model(os.path.join(SRC, 'sparse/0'))
print(f'{len(P):,} points, {len(imgs)} images, z-buffer at 1/{DS}')

loom.stage('project')
cover = []
for im in loom.track(sorted(imgs, key=lambda x: x['name']), label='images'):
    c = cams[im['camera_id']]
    W, H = c['width'], c['height']
    fx, fy, cx, cy = pinhole(c)
    w, h = (W + DS - 1) // DS, (H + DS - 1) // DS
    R, t = world_to_cam(im)
    pc = P @ torch.tensor(R, dtype=torch.float32, device=dev).T + torch.tensor(t, dtype=torch.float32, device=dev)
    z = pc[:, 2]
    ok = z > ZMIN
    u = (pc[ok, 0] / z[ok] * fx + cx) / DS
    v = (pc[ok, 1] / z[ok] * fy + cy) / DS
    zz = z[ok]
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    idx = v[inb].long() * w + u[inb].long()
    zb = torch.full((h * w,), float('inf'), device=dev).scatter_reduce(0, idx, zz[inb], 'amin')
    zb = zb.view(h, w)
    # background seen through gaps between foreground points: behind the 5x5 nearest by > RATIO
    near = -torch.nn.functional.max_pool2d(-zb[None, None], 5, 1, 2)[0, 0]
    zb[zb > near * RATIO] = float('inf')
    inv = torch.where(torch.isfinite(zb), 1.0 / zb, torch.zeros_like(zb)).cpu().numpy()
    mp = os.path.join(SRC, 'masks', im['name'] + '.png')
    if os.path.exists(mp):
        inv[cv2.resize(cv2.imread(mp, cv2.IMREAD_GRAYSCALE), (w, h), interpolation=cv2.INTER_AREA) < 250] = 0
    q = np.clip(inv / SCALE * 65536, 0, 65535).astype(np.uint16)
    dst = os.path.join(OUT, 'depths', os.path.splitext(im['name'])[0] + '.png')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, q)
    cover.append(float((q > 0).mean()))

loom.metric('depth_coverage', round(float(np.mean(cover)), 3))
print(f'depth on {np.mean(cover):.1%} of pixels on average (min {min(cover):.1%}) -> {OUT}/depths')
