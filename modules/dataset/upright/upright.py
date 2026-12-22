"""colmap_dataset (+ point clouds) -> the same scene standing upright: x right, y down, z forward,
floor at 0, walls square to the axes. Only poses and points turn; images and masks are linked.

Up comes from <dataset>/world.json ({"up": [x, y, z]}) when the source knows it, else from how the
cameras were held, corrected by the floor, ceiling and other level surfaces in the points.
"""

import json
import os
import shutil
import sys

import loom
import numpy as np
from plyfile import PlyData
from scipy.spatial.transform import Rotation

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
from colmap_io import read_model, read_ply_points, world_to_cam, write_text_model  # noqa: E402
from loom_upright import upright  # noqa: E402

SRC, OUT = E['LOOM_IN_DATASET'], E['LOOM_OUT']
DS = os.path.join(OUT, 'dataset')
shutil.rmtree(DS, ignore_errors=True)
os.makedirs(os.path.join(DS, 'sparse/0'))

cams, imgs, pts = read_model(os.path.join(SRC, 'sparse/0'))
if not imgs:
    sys.exit('the dataset has no posed images')
Rcw = np.array([world_to_cam(i)[0] for i in imgs])
tcw = np.array([i['tvec'] for i in imgs], float)
centres = -np.einsum('nji,nj->ni', Rcw, tcw)
clouds = {k: E['LOOM_IN_' + k.upper()] for k in ('points', 'init') if E.get('LOOM_IN_' + k.upper())}
xyz = read_ply_points(next(iter(clouds.values())))[0] if clouds else pts[:, :3]
hint = os.path.join(SRC, 'world.json')
up = json.load(open(hint)).get('up') if os.path.exists(hint) else None
R, t, how = upright(Rcw.transpose(0, 2, 1), centres, xyz, up)

for i, r, x in zip(imgs, Rcw, tcw):
    r = r @ R.T
    q = Rotation.from_matrix(r).as_quat()
    i['qvec'], i['tvec'] = [q[3], *q[:3]], x - r @ t
if len(pts):
    pts[:, :3] = pts[:, :3] @ R.T + t
write_text_model(os.path.join(DS, 'sparse/0'), cams, imgs, pts)


def turn_ply(src, dst):
    ply = PlyData.read(src, mmap=False)
    v = ply['vertex'].data
    for names, shift in ((('x', 'y', 'z'), t), (('nx', 'ny', 'nz'), 0)):
        if all(n in v.dtype.names for n in names):
            p = np.stack([v[n] for n in names], 1).astype(np.float64) @ R.T + shift
            for k, n in enumerate(names):
                v[n] = p[:, k]
    ply.write(dst)


for name, src in clouds.items():
    turn_ply(src, os.path.join(OUT, name + '.ply'))
if os.path.exists(os.path.join(SRC, 'sparse/0/points3D.ply')):
    turn_ply(os.path.join(SRC, 'sparse/0/points3D.ply'), os.path.join(DS, 'sparse/0/points3D.ply'))
for d in os.listdir(SRC):  # images, masks, depths
    if d not in ('sparse', 'world.json'):
        os.symlink(os.path.realpath(os.path.join(SRC, d)), os.path.join(DS, d))
json.dump({'up': [0, -1, 0]}, open(os.path.join(DS, 'world.json'), 'w'))
json.dump({'R': R.tolist(), 't': t.tolist(), 'how': how}, open(os.path.join(OUT, 'transform.json'), 'w'), indent=1)
turned = float(np.degrees(Rotation.from_matrix(R).magnitude()))
loom.metric('turned_deg', round(turned, 1))
print(f'{how}; turned {turned:.1f} deg (new = R @ old + t in transform.json)')
