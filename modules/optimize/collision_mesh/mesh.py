"""splat_ply (+ cameras) -> mesh.glb (collision mesh, y up) and mesh.json (how the splat fits onto it).

1. draw the splat's depth at the training cameras, or without them at viewpoints found from the splat (lib/loom_views.py),
2. merge it into signed distances (lib/loom_mesh.py), 3. take the surface out, drop loose bits, simplify,
4. scale by the camera's height above the floor, or by `scale`, if given.
"""

import json
import os

import loom
import loom_mesh
import loom_sog
import loom_upright
import loom_views
import numpy as np
import torch
import fast_simplification  # noqa: F401  (missing: say so now, not after the merge)
import skimage.measure  # noqa: F401
from colmap_io import pinhole, read_model, world_to_cam
from loom_raster import DEVICE, rasterization
from scipy.spatial import cKDTree

E = os.environ
P = lambda k: float(E[f'LOOM_P_{k.upper()}'])
WIDTH = 640  # of a depth picture
C0 = 0.28209479177387814
CAMERAS = E.get('LOOM_IN_CAMERAS')

if not P('scale') > 0:
    raise SystemExit('scale: a number above 0')
if P('camera_height') > 0 and P('scale') != 1:
    raise SystemExit('camera_height and scale both set the size of the mesh: give only one of them')
if P('camera_height') > 0 and not CAMERAS:
    raise SystemExit('camera_height needs the cameras of the splat, and none were given. Set scale instead: how many metres 1 in the splat is')

loom.stage('load')
v = loom_sog.open_ply(E['LOOM_IN_SPLAT'])['vertex'].data
col = lambda *names: torch.from_numpy(np.stack([v[n] for n in names], 1).astype(np.float32)).to(DEVICE)
means = col('x', 'y', 'z')
quats, scales, opacity = col(*(f'rot_{i}' for i in range(4))), torch.exp(col(*(f'scale_{i}' for i in range(3)))), torch.sigmoid(col('opacity')[:, 0])
rgb = np.stack([v[f'f_dc_{i}'] for i in range(3)], 1) * C0 + 0.5
fine = torch.isfinite(torch.cat([means, quats, scales, opacity[:, None]], 1)).all(1)
if not fine.all():
    loom.warn(f'{int((~fine).sum()):,} of {len(fine):,} Gaussians had values that are not finite numbers and were left out')
    means, quats, scales, opacity, rgb = means[fine], quats[fine], scales[fine], opacity[fine], rgb[fine.cpu().numpy()]
flat = torch.zeros(len(means), 1, 3, device=DEVICE)


def training_views():
    """The cameras of the dataset, where they are, and whether that is in the scene."""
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
    return views, centres, True


def found_views():
    """The same from the splat alone."""
    loom.stage('viewpoints')
    views, kind, seen = loom_views.find(means, quats, scales, opacity, max(6, int(P('views'))), E['LOOM_P_VIEWPOINTS'], WIDTH)
    centres = np.array([-(V[:3, :3].T @ V[:3, 3]).cpu().numpy() for V, *_ in views])
    how = {'inside': 'from inside, as a room', 'open': 'from the ground, as outdoors', 'around': 'from all around, as a single object'}[kind]
    loom.warn(
        f'made without the cameras of the splat. It was looked at {how}, taking y to point down in it. If the mesh is wrong, set viewpoints, '
        'or give the cameras, which is more exact.'
    )
    if kind == 'inside' and E['LOOM_P_VIEWPOINTS'] == 'auto' and seen.get('around', 0) >= 0.95 * seen['inside']:
        loom.warn(
            'From outside as much of this splat is seen as from inside, so a room and a single closed object look the same. '
            'For an object set viewpoints = around, otherwise its surface faces inwards.'
        )
    print(f'{len(means):,} Gaussians, {len(views)} views, {kind} (share of the detail seen: {seen}) on {DEVICE}')
    return views, centres, kind != 'around'


views, centres, among = training_views() if CAMERAS else found_views()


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
reach = P('reach') or float(np.percentile(away, 75 if CAMERAS else 90))  # found viewpoints stand closer to things than people do
near = seen[cKDTree(centres).query(seen)[0] <= reach]
pad = 0.02 * reach
lo, hi = np.percentile(near, 0.5, axis=0), np.percentile(near, 99.5, axis=0)
if among:  # the cameras stand in the scene; around an object, the space between would only cost cells
    lo, hi = np.minimum(lo, centres.min(0)), np.maximum(hi, centres.max(0))
lo, hi = lo - pad, hi + pad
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
height = float(np.nanmedian(h)) if CAMERAS and np.isfinite(h).mean() > 0.3 else 0.0
scale = P('scale')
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
    json.dump(
        {'splat_to_mesh': {'scale': scale, 'rotate_z_deg': 180}, 'camera_height_m': height * scale if CAMERAS else None, 'cell_m': vol.cell * scale},
        f,
        indent=1,
    )
loom.metric('triangles', len(faces))
loom.metric('scale', round(scale, 4))
loom.metric('size_m', 'x'.join(f'{s:.1f}' for s in np.ptp(out, axis=0)))
print(f'{full:,} -> {len(faces):,} triangles, cells of {vol.cell * scale:.3f}, splat x {scale:.4f} -> mesh')
