"""Adapt a standard colmap_dataset to what Inria train.py reads, in <work>:

- masks/ -> RGBA images (alpha = mask); Inria ignores alpha-0 pixels in the loss
- depths/ (dataset.lidar_depth) -> depths/ + sparse/0/depth_params.json when depth_weight > 0
- init point cloud (any x y z [rgb] .ply) -> sparse/0/points3D.ply in Inria's own layout
- prints the -r value that caps the width at max_width
"""

import os
import shutil
import sys
import numpy as np
from loom_cv import cv2

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
from colmap_io import read_ply_points

E = os.environ
SRC, WORK = E['LOOM_IN_DATASET'], sys.argv[1]
shutil.rmtree(WORK, ignore_errors=True)
os.makedirs(os.path.join(WORK, 'sparse/0'))
log = lambda *a: print(*a, file=sys.stderr)

sp = os.path.join(SRC, 'sparse/0')
for f in os.listdir(sp):
    if f.split('.')[0] in ('cameras', 'images') or (f.startswith('points3D') and 'LOOM_IN_INIT' not in E):
        os.symlink(os.path.realpath(os.path.join(sp, f)), os.path.join(WORK, 'sparse/0', f))

img_root, msk_root = os.path.join(SRC, 'images'), os.path.join(SRC, 'masks')
names = sorted(os.path.relpath(os.path.join(r, f), img_root) for r, _, fs in os.walk(img_root, followlinks=True) for f in fs)
if os.path.isdir(msk_root):
    # Inria matches images by file name; keep the name, write RGBA PNG bytes under it
    for n in names:
        rgb = cv2.imread(os.path.join(img_root, n), cv2.IMREAD_COLOR)
        m = cv2.imread(os.path.join(msk_root, n + '.png'), cv2.IMREAD_GRAYSCALE)
        m = np.where(m > 127, 255, 0).astype(np.uint8)
        rgb[m == 0] = 0
        dst = os.path.join(WORK, 'images', n)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ok, buf = cv2.imencode('.png', np.dstack([rgb, m]))
        open(dst, 'wb').write(buf.tobytes())
    log(f'{len(names)} images with alpha masks')
else:
    os.symlink(os.path.realpath(img_root), os.path.join(WORK, 'images'))

dep = os.path.join(SRC, 'depths')
if os.path.isdir(dep) and float(E.get('LOOM_P_DEPTH_WEIGHT', '0')) > 0:
    # Inria -d: depths/<name>.png (uint16 inverse depth) + sparse/0/depth_params.json per image
    import json

    os.symlink(os.path.realpath(dep), os.path.join(WORK, 'depths'))
    dp = json.load(open(os.path.join(dep, 'depth_params.json')))
    json.dump(
        {os.path.splitext(n)[0]: {'scale': dp['scale'], 'offset': dp.get('offset', 0.0)} for n in names},
        open(os.path.join(WORK, 'sparse/0/depth_params.json'), 'w'),
    )
    log(f'depth maps: {dep} (weight {E["LOOM_P_DEPTH_WEIGHT"]})')

if 'LOOM_IN_INIT' in E:
    sys.path.insert(0, os.path.join(E['LOOM_VENDOR'], 'gaussian-splatting'))
    from scene.dataset_readers import storePly

    xyz, rgb = read_ply_points(E['LOOM_IN_INIT'])
    storePly(os.path.join(WORK, 'sparse/0/points3D.ply'), xyz, rgb)
    log(f'init: {len(xyz):,} points from {E["LOOM_IN_INIT"]}')

w = cv2.imread(os.path.join(img_root, names[0]), cv2.IMREAD_UNCHANGED).shape[1]
mw = int(E['LOOM_P_MAX_WIDTH'])
# Inria -r: 1/2/4/8 = scale factor, any other value = target width
r = mw if (mw and w > mw and mw not in (1, 2, 4, 8)) else 1
log(f'image width {w}px, max_width {mw} -> -r {r}')
print(r)
