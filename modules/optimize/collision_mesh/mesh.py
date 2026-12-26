"""splat_ply + cameras -> mesh.glb (collision mesh, y up) and mesh.json (how the splat fits onto it).

1. draw the splat's depth at the training cameras, 2. merge it into signed distances (lib/loom_mesh.py),
3. take the surface out, drop loose bits, simplify, 4. scale by the camera's height above the floor if given.
"""

import json
import os

import loom
import loom_mesh
import loom_upright
import numpy as np
import torch
import fast_simplification  # noqa: F401  (missing: say so now, not after the merge)
import skimage.measure  # noqa: F401
from colmap_io import pinhole, read_model, world_to_cam
from loom_raster import DEVICE, rasterization
from plyfile import PlyData
from scipy.spatial import cKDTree

E = os.environ
P = lambda k: float(E[f'LOOM_P_{k.upper()}'])
WIDTH = 640  # of a depth picture
C0 = 0.28209479177387814

loom.stage('load')
v = PlyData.read(E['LOOM_IN_SPLAT'])['vertex'].data
col = lambda *names: torch.from_numpy(np.stack([v[n] for n in names], 1).astype(np.float32)).to(DEVICE)
means = col('x', 'y', 'z')
quats, scales, opacity = col(*(f'rot_{i}' for i in range(4))), torch.exp(col(*(f'scale_{i}' for i in range(3)))), torch.sigmoid(col('opacity')[:, 0])
rgb = np.stack([v[f'f_dc_{i}'] for i in range(3)], 1) * C0 + 0.5
flat = torch.zeros(len(means), 1, 3, device=DEVICE)
cams, imgs, _ = read_model(os.path.join(E['LOOM_IN_CAMERAS'], 'sparse/0'))
imgs = sorted(imgs, key=lambda i: i['name'])
if not imgs:
    raise SystemExit('the dataset has no posed images')
pick = np.unique(np.linspace(0, len(imgs) - 1, min(len(imgs), max(1, int(P('views'))))).round().astype(int))
views = []
for i in pick:
    c = cams[imgs[i]['camera_id']]
    s = min(1.0, WIDTH / c['width'])
    W, H = round(c['width'] * s), round(c['height'] * s)
    fx, fy, cx, cy = (x * s for x in pinhole(c))
    R, t = world_to_cam(imgs[i])
    V = np.eye(4, dtype=np.float32)
    V[:3, :3], V[:3, 3] = R, t
    views.append((torch.from_numpy(V).to(DEVICE), torch.tensor([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=torch.float32, device=DEVICE), W, H))
centres = np.array([-(V[:3, :3].T @ V[:3, 3]).cpu().numpy() for V, *_ in views])
far_off = loom_mesh.strays(centres)
if far_off.any():
    print(f'{int(far_off.sum())} cameras far away from all others are left out')
    views, centres = [w for w, bad in zip(views, far_off) if not bad], centres[~far_off]
up = loom_upright.up_from_cameras(np.array([V[:3, :3].T.cpu().numpy() for V, *_ in views]))
tilt = float(np.degrees(np.arccos(np.clip(-up[1] / np.linalg.norm(up), -1, 1))))  # y points down
if tilt > 30:
    text = f'the scene does not stand upright (about {tilt:.0f} degrees off), so the mesh leans too. Turn on "Stand the scene upright".'
    if P('camera_height') > 0:
        raise SystemExit(f'camera_height: {text} The height above the floor cannot be measured.')
    loom.warn(text)
print(f'{len(means):,} Gaussians, {len(views)} of {len(imgs)} views on {DEVICE}')


@torch.no_grad()
def depth_of(V, K, W, H):
    out, alpha, _ = rasterization(means, quats, scales, opacity, flat, V[None], K[None], W, H, sh_degree=0, packed=False, render_mode='RGB+ED')
    d, a = out[0, ..., 3], alpha[0, ..., 0]
    d = torch.where(a > 0.8, d, torch.zeros_like(d))
    # between something near and something far the depth is a mixture of both: leave edges out
    x = d[None, None]
    top, low = torch.nn.functional.max_pool2d(x, 3, 1, 1), -torch.nn.functional.max_pool2d(-x, 3, 1, 1)
    return torch.where((top - low)[0, 0] < 0.15 * d, d, torch.zeros_like(d))


loom.stage('extent')
seen, away = [], []
for V, K, W, H in views[:: max(1, len(views) // 60)]:
    d = depth_of(V, K, W, H)[::16, ::16]
    r, u = torch.nonzero(d, as_tuple=True)
    z = d[r, u]
    p = torch.stack([(u * 16 + 0.5 - K[0, 2]) / K[0, 0] * z, (r * 16 + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
    seen.append(((p - V[:3, 3]) @ V[:3, :3]).cpu().numpy())
    away.append(p.norm(dim=1).cpu().numpy())
seen, away = np.concatenate(seen), np.concatenate(away)
if not len(seen):
    raise SystemExit('the splat is empty where the cameras look')
reach = P('reach') or float(np.percentile(away, 75))
near = seen[cKDTree(centres).query(seen)[0] <= reach]
pad = 0.02 * reach
lo = np.minimum(np.percentile(near, 0.5, axis=0), centres.min(0)) - pad
hi = np.maximum(np.percentile(near, 99.5, axis=0), centres.max(0)) + pad
vol = loom_mesh.Volume(lo, hi, 1e6 * (P('voxels') if DEVICE == 'cuda' else min(16, P('voxels'))), DEVICE)
print(f'reach {reach:.2f}, {" x ".join(map(str, vol.shape))} cells of {vol.cell:.4f}')

loom.stage('merge')
for V, K, W, H in loom.track(views, label='views'):
    vol.add(depth_of(V, K, W, H), V, K, 1.5 * reach)

loom.stage('surface')
xyz, faces = vol.surface()
xyz, faces = loom_mesh.largest_parts(xyz, faces)
full = len(faces)
xyz, faces = loom_mesh.simplify(xyz, faces, int(P('triangles')))
h = vol.height_above(centres)
height = float(np.nanmedian(h)) if np.isfinite(h).mean() > 0.3 else 0.0
scale = 1.0
if P('camera_height') > 0:
    if not height:
        raise SystemExit('camera_height: no floor found under the cameras, so the size cannot be worked out')
    scale = P('camera_height') / height
elif height:
    print(f'the cameras are {height:.2f} above the floor; if that is not metres, set camera_height')
solid = opacity.cpu().numpy() > 0.5
colour = rgb[solid][cKDTree(means.cpu().numpy()[solid]).query(xyz, workers=-1)[1]]
out = xyz * scale * [-1, -1, 1]  # y down -> y up by half a turn about z, as PlayCanvas and SuperSplat stand a splat up
loom_mesh.write_glb(os.path.join(E['LOOM_OUT'], 'mesh.glb'), out, faces, colour)
with open(os.path.join(E['LOOM_OUT'], 'mesh.json'), 'w') as f:
    json.dump({'splat_to_mesh': {'scale': scale, 'rotate_z_deg': 180}, 'camera_height_m': height * scale, 'cell_m': vol.cell * scale}, f, indent=1)
loom.metric('triangles', len(faces))
loom.metric('scale', round(scale, 4))
loom.metric('size_m', 'x'.join(f'{s:.1f}' for s in np.ptp(out, axis=0)))
print(f'{full:,} -> {len(faces):,} triangles, cells of {vol.cell * scale:.3f}, splat x {scale:.4f} -> mesh')
