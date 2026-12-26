"""Off-path score: how a splat looks from viewpoints beside the capture path.

Held-out views lie on the walked path, so floaters, haze and smears that only show from elsewhere
cost them nothing. Here every test camera is moved by each offset (in its own frame, rotation
kept); the test photo is re-projected into the moved view through the LiDAR map:

  1. z-buffer the map into the moved view (zN) and the photo's view (zP)
  2. back-project each moved-view pixel at zN, move it into the photo's frame (same rotation, so
     X_photo = X_moved + offset), keep it where the photo sees that surface (|z - zP| small)
     and the photo's mask allows it, then sample the photo there
  3. render the splat in the moved view and score it on those pixels.

Offset `on` (0) runs the same code at the photo's own pose: on-path reference on the same kind
of pixels. Scores per view: psnr, psnr_cc (per-view affine colour fit first, so the photo's
exposure is not scored), ghost (share of pixels whose rendered depth is clearly in front of the
LiDAR surface: floaters / haze with depth), depth_err_cm (median |render depth - LiDAR|),
sharp (Laplacian variance render / warped photo; < 1 = softer than the photo).

Re-projection is approximate (LiDAR noise, view-dependent effects, bilinear resampling), equally
for every splat scored: compare splats with each other, not with on-path PSNR from eval.masked_metrics.
"""

import json
import math
import os
import sys
import loom
import numpy as np
import torch
from loom_cv import cv2
import torch.nn.functional as F

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
from colmap_io import read_model, read_ply_points, pinhole, world_to_cam
from plyfile import PlyData
from scipy.spatial import cKDTree
from loom_raster import DEVICE as dev, rasterization

P = lambda k: E[f'LOOM_P_{k.upper()}']
TEST, OUT = E['LOOM_IN_TEST'], E['LOOM_OUT']
RW, GM, NPREV = int(P('width')), float(P('ghost_margin')), int(P('previews'))
CLEAR, MINCOV = float(P('min_clearance')), float(P('min_coverage'))
GAP_R, GAP_WIN = float(P('gap_ratio')), int(P('gap_window')) | 1
offsets = [('on', np.zeros(3))]
for part in P('offsets').split(';'):
    if part.strip():
        n, xyz = part.split('=')
        offsets.append((n.strip(), np.array([float(x) for x in xyz.split(',')])))
T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)


# ---- splats (Inria layout): the trained one, and optionally its cleaned version (same views, same warps)
def load_splat(path):
    v = PlyData.read(path)['vertex'].data
    rest = sorted((n for n in v.dtype.names if n.startswith('f_rest_')), key=lambda n: int(n.split('_')[-1]))
    nk = len(rest) // 3
    sh = np.stack([v[f'f_dc_{i}'] for i in range(3)], 1)[:, None]
    if nk:
        sh = np.concatenate([sh, np.stack([v[n] for n in rest], 1).reshape(-1, 3, nk).transpose(0, 2, 1)], 1)
    print(f'{os.path.basename(os.path.dirname(path)) or path}: {len(v):,} Gaussians, SH degree {int(round(math.sqrt(nk + 1))) - 1}')
    return (
        T(np.stack([v['x'], v['y'], v['z']], 1)),
        T(np.stack([v[f'rot_{i}'] for i in range(4)], 1)),
        torch.exp(T(np.stack([v[f'scale_{i}'] for i in range(3)], 1))),
        torch.sigmoid(T(v['opacity'])),
        T(sh),
        int(round(math.sqrt(nk + 1))) - 1,
    )


loom.stage('load')
splats = [('', load_splat(E['LOOM_IN_SPLAT']))]
if E.get('LOOM_IN_CLEANED'):
    splats.append(('clean_', load_splat(E['LOOM_IN_CLEANED'])))

# ---- map
pm = read_ply_points(E['LOOM_IN_MAP'])[0]
Pm, tree = T(pm), cKDTree(pm)
print(f'{len(pm):,} map points')


def zbuffer(R, t, fx, fy, cx, cy, W, H):
    """Nearest map depth per pixel (inf = no point). With gap_ratio, a depth more than that factor behind
    the nearest one in its gap_window neighbourhood is background seen through a gap in the (sparse)
    map and is dropped; holes are then filled from the nearest neighbours (3 passes; 1 without)."""
    X = Pm @ T(R).T + T(t)
    z = X[:, 2]
    u, w = torch.floor(fx * X[:, 0] / z + cx), torch.floor(fy * X[:, 1] / z + cy)
    k = (z > 0.05) & (u >= 0) & (u < W) & (w >= 0) & (w < H)
    zb = torch.full((H * W,), float('inf'), device=dev)
    zb.scatter_reduce_(0, (w[k] * W + u[k]).long(), z[k], reduce='amin')
    zb = zb.view(H, W)
    if GAP_R > 0:
        front = -F.max_pool2d(-zb[None, None], GAP_WIN, 1, GAP_WIN // 2)[0, 0]
        zb = torch.where(zb > front * GAP_R, torch.full_like(zb, float('inf')), zb)
    for _ in range(3 if GAP_R > 0 else 1):
        fill = -F.max_pool2d(-zb[None, None], 3, 1, 1)[0, 0]
        zb = torch.where(torch.isinf(zb), fill, zb)
    return zb


def lap_var(gray, m):
    lap = F.conv2d(gray[None, None], T([[0, 1, 0], [1, -4, 1], [0, 1, 0]])[None, None], padding=1)[0, 0]
    return lap[m].var().item()


# ---- views
cams, imgs, _ = read_model(os.path.join(TEST, 'sparse/0'))
imgs = sorted(imgs, key=lambda x: x['name'])[:: int(P('every'))]
os.makedirs(os.path.join(OUT, 'previews'), exist_ok=True)
prev_every = max(1, len(imgs) // NPREV) if NPREV else 0
rows, skipped = [], {n: 0 for n, _ in offsets}
loom.stage('score')
for vi, im in enumerate(loom.track(imgs, label='views')):
    c = cams[im['camera_id']]
    s = RW / c['width']
    W, H = RW, round(c['height'] * s)
    fx, fy, cx, cy = (x * s for x in pinhole(c))
    R, t = world_to_cam(im)
    centre = -R.T @ t
    photo = cv2.imread(os.path.join(TEST, 'images', im['name']), cv2.IMREAD_COLOR)[..., ::-1]
    photo = T(cv2.resize(photo, (W, H), interpolation=cv2.INTER_AREA) / 255.0).permute(2, 0, 1)[None]
    mp = os.path.join(TEST, 'masks', im['name'] + '.png')
    mask = T(cv2.resize(cv2.imread(mp, 0), (W, H), interpolation=cv2.INTER_NEAREST) > 127) if os.path.exists(mp) else torch.ones(H, W, device=dev)
    zP = zbuffer(R, t, fx, fy, cx, cy, W, H)
    Kt = T([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    vv, uu = torch.meshgrid(torch.arange(H, device=dev) + 0.5, torch.arange(W, device=dev) + 0.5, indexing='ij')
    strip = []
    for name, d in offsets:
        tN = t - d  # same rotation, centre moved by R^T d  ->  t_N = -R c_N = t - d
        if name != 'on' and tree.query(centre + R.T @ d)[0] < CLEAR:
            skipped[name] += 1
            continue
        zN = zbuffer(R, tN, fx, fy, cx, cy, W, H)
        Xp = torch.stack([(uu - cx) / fx * zN, (vv - cy) / fy * zN, zN], -1) + T(d)  # in the photo's frame
        up, vp, zp = fx * Xp[..., 0] / Xp[..., 2] + cx, fy * Xp[..., 1] / Xp[..., 2] + cy, Xp[..., 2]
        ok = torch.isfinite(zN) & (zp > 0.05) & (up >= 0) & (up < W) & (vp >= 0) & (vp < H)
        up, vp = up.nan_to_num(-1, -1, -1), vp.nan_to_num(-1, -1, -1)  # no LiDAR depth -> off-image
        zs = zP[vp.clamp(0, H - 1).long(), up.clamp(0, W - 1).long()]
        ok &= (zp - zs).abs() < 0.03 + 0.02 * zp  # the photo sees this surface (not occluded)
        grid = torch.stack([2 * up / W - 1, 2 * vp / H - 1], -1)[None]
        gt = F.grid_sample(photo, grid, mode='bilinear', align_corners=False)[0].permute(1, 2, 0)
        ok &= F.grid_sample(mask[None, None], grid, mode='nearest', align_corners=False)[0, 0] > 0.5
        cov = ok.float().mean().item()
        if name != 'on' and cov < MINCOV:
            skipped[name] += 1
            continue
        Vm = torch.eye(4, device=dev)
        Vm[:3, :3] = T(R)
        Vm[:3, 3] = T(tN)
        g = T([0.299, 0.587, 0.114])
        inner = -F.max_pool2d(-ok.float()[None, None], 3, 1, 1)[0, 0] > 0.5  # away from mask edges
        renders = []
        for tag, (means, quats, scales, opac, colors, deg) in splats:
            with torch.no_grad():
                out, alpha, _ = rasterization(
                    means, quats, scales, opac, colors, Vm[None], Kt[None], W, H, sh_degree=deg, render_mode='RGB+ED', packed=False
                )  # black background
            rgb, ed = out[0, ..., :3].clamp(0, 1), out[0, ..., 3]
            a, b = rgb[ok], gt[ok]
            psnr = -10 * math.log10(max(((a - b) ** 2).mean().item(), 1e-10))
            X = torch.cat([a, torch.ones_like(a[:, :1])], 1)
            A = torch.linalg.lstsq(X, b).solution
            psnr_cc = -10 * math.log10(max(((torch.clamp(X @ A, 0, 1) - b) ** 2).mean().item(), 1e-10))
            drawn = ok & (alpha[0, ..., 0] > 0.5)
            ghost = (drawn & (ed < zN - (GM + 0.05 * zN))).sum().item() / max(drawn.sum().item(), 1)
            derr = (ed[drawn] - zN[drawn]).abs().median().item() * 100 if drawn.any() else float('nan')
            sharp = lap_var(rgb @ g, inner) / max(lap_var(gt @ g, inner), 1e-8)
            rows.append(
                {
                    'splat': tag.rstrip('_') or 'trained',
                    'image': im['name'],
                    'offset': name,
                    'psnr': psnr,
                    'psnr_cc': psnr_cc,
                    'ghost': ghost,
                    'depth_err_cm': derr,
                    'sharp': sharp,
                    'coverage': cov,
                }
            )
            renders.append(rgb)
        if prev_every and vi % prev_every == 0:
            pair = torch.cat(renders + [gt * ok[..., None]], 1).cpu().numpy()  # render(s) | warped photo
            cv2.putText(pair := np.ascontiguousarray((pair[..., ::-1] * 255).astype(np.uint8)), name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            strip.append(pair)
    if strip:
        cv2.imwrite(
            os.path.join(OUT, 'previews', im['name'].replace('/', '_').rsplit('.', 1)[0] + '.jpg'), np.concatenate(strip, 0), [cv2.IMWRITE_JPEG_QUALITY, 85]
        )

KEYS = ('psnr', 'psnr_cc', 'ghost', 'depth_err_cm', 'sharp', 'coverage')


def summarize(rs):
    return {'n': len(rs), **{k: float(np.nanmean([r[k] for r in rs])) for k in KEYS}} if rs else {'n': 0}


summary, table = {}, []
for tag, _ in splats:
    rs = [r for r in rows if r['splat'] == (tag.rstrip('_') or 'trained')]
    sm = {n: summarize([r for r in rs if r['offset'] == n]) for n, _ in offsets}
    sm['off'] = summarize([r for r in rs if r['offset'] != 'on'])
    summary[tag.rstrip('_') or 'trained'] = sm
    for grp in ('on', 'off'):
        for k in ('psnr', 'psnr_cc', 'ghost', 'sharp'):
            if k in sm[grp]:
                loom.metric(f'{tag}{grp}_{k}', round(sm[grp][k], 4))
    table += [(f'{tag}{n}', s) for n, s in sm.items()]
json.dump(rows, open(os.path.join(OUT, 'per_view.json'), 'w'), indent=1)
json.dump(
    {
        'splat': E['LOOM_IN_SPLAT'],
        'cleaned': E.get('LOOM_IN_CLEANED'),
        'test': TEST,
        'skipped': skipped,
        **summary['trained'],
        **({'clean': summary['clean']} if 'clean' in summary else {}),
    },
    open(os.path.join(OUT, 'summary.json'), 'w'),
    indent=1,
)
print(f'{"offset":<14}{"n":>5}{"PSNR":>8}{"PSNRcc":>8}{"ghost":>8}{"d err":>8}{"sharp":>7}{"cover":>7}  skipped')
for n, s in table:
    if s['n']:
        print(
            f'{n:<14}{s["n"]:>5}{s["psnr"]:>8.2f}{s["psnr_cc"]:>8.2f}{s["ghost"]:>8.3f}{s["depth_err_cm"]:>7.1f}c'
            f'{s["sharp"]:>7.2f}{s["coverage"]:>7.2f}  {skipped.get(n.replace("clean_", ""), "")}'
        )
