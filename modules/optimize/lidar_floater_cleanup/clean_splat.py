"""Remove floaters from a trained splat using a LiDAR (or any metric) point cloud as the surface.

Floaters hang in free space *in front of* surfaces (between the cameras and the wall).
Reflections are Gaussians *behind* glossy surfaces and must stay, so "far from the LiDAR
points" is the wrong rule (tested: deletes reflections, -1.8 to -4 dB held-out PSNR).
Free space as seen from the training cameras is used instead:

  1. z-buffer the map points into a small depth map for a subset of training cameras
  2. per Gaussian, count cameras that see it (in frustum, map depth known) and how many
     place it clearly in front of the surface: z_gauss < z_map - (margin + rel * z_map)
  3. remove it if in front in >= front_frac of those views and seen by >= min_views.

LiDAR misses glass, black and very thin objects; anything the LiDAR did not see stays.
"""

import json
import os
import sys
import loom
import numpy as np
from plyfile import PlyData, PlyElement
from scipy.ndimage import grey_erosion

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
from colmap_io import read_model, read_ply_points, pinhole, world_to_cam

P = lambda k: E[f'LOOM_P_{k.upper()}']
PRESETS = {'strong': (0.5, 0.0), 'gentle': (0.7, 0.7)}
ff, kb = PRESETS[P('preset')]
ff = ff if float(P('front_frac')) < 0 else float(P('front_frac'))
kb = kb if float(P('keep_bright')) < 0 else float(P('keep_bright'))
margin, rel, every = float(P('margin_cm')) / 100, float(P('rel')), int(P('every'))

cams, imgs, _ = read_model(os.path.join(E['LOOM_IN_CAMERAS'], 'sparse/0'))
imgs = imgs[::every]
Pm = read_ply_points(E['LOOM_IN_MAP'])[0].astype(np.float32)
ply = PlyData.read(E['LOOM_IN_SPLAT'])
v = ply['vertex'].data
G = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float32)
op = 1 / (1 + np.exp(-v['opacity'].astype(np.float64)))

seen = np.zeros(len(G), np.int32)
front = np.zeros(len(G), np.int32)
for im in loom.track(imgs, label='cameras'):
    c = cams[im['camera_id']]
    s = int(P('res')) / c['width']
    fx, fy, cx, cy = (x * s for x in pinhole(c))
    Wd, Hd = int(P('res')), max(1, round(c['height'] * s))
    R, t = world_to_cam(im)

    def project(X):
        k = X[:, 2] > 0.1
        u = np.full(len(X), -1)
        w = np.full(len(X), -1)
        u[k] = np.floor(fx * X[k, 0] / X[k, 2] + cx)
        w[k] = np.floor(fy * X[k, 1] / X[k, 2] + cy)
        return k & (u >= 0) & (u < Wd) & (w >= 0) & (w < Hd), u, w

    X = Pm @ R.T + t
    ok, u, w = project(X)
    zb = np.full(Wd * Hd, np.inf, np.float32)
    np.minimum.at(zb, w[ok] * Wd + u[ok], X[ok, 2])
    zb = grey_erosion(zb.reshape(Hd, Wd), size=(3, 3))  # fill small holes with nearest surface
    Y = G @ R.T + t
    vis, gu, gw = project(Y)
    zl = np.full(len(G), np.inf, np.float32)
    zl[vis] = zb[gw[vis], gu[vis]]
    vis &= np.isfinite(zl)
    seen += vis
    front[vis] += Y[vis, 2] < zl[vis] - (margin + rel * zl[vis])

frac = np.where(seen > 0, front / np.maximum(seen, 1), 0)
rm = (seen >= int(P('min_views'))) & (frac >= ff) & (op < float(P('max_opacity')))
if kb > 0:
    rgb = np.clip(np.stack([v['f_dc_0'], v['f_dc_1'], v['f_dc_2']], 1) * 0.28209479 + 0.5, 0, 1)
    rm &= rgb @ np.array([0.299, 0.587, 0.114]) < kb
out = E['LOOM_OUT']
PlyData([PlyElement.describe(v[~rm], 'vertex')], text=False, comments=ply.comments).write(os.path.join(out, 'splat.ply'))
stats = {
    'in': int(len(v)),
    'removed': int(rm.sum()),
    'removed_frac': float(rm.mean()),
    'cameras_used': len(imgs),
    'rule': {'margin_m': margin, 'rel': rel, 'front_frac': ff, 'keep_bright': kb, 'min_views': int(P('min_views')), 'max_opacity': float(P('max_opacity'))},
}
json.dump(stats, open(os.path.join(out, 'stats.json'), 'w'), indent=1)
loom.metric('removed_frac', round(stats['removed_frac'], 4))
print(f'removed {rm.sum():,} of {len(v):,} ({rm.mean():.1%}) using {len(imgs)} cameras')
