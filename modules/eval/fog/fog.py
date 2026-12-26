"""Fog score: the share of the picture covered by Gaussians that hang in front of everything known.

For each held-out camera, and the same camera moved a step in five directions, only the Gaussians
nearer than half the distance of the first reconstructed point in view are drawn; what they cover
is fog. Close real surfaces without any reconstructed point would count as well, so compare runs of one
recording with each other.
"""

import json
import os
import sys
import traceback
import loom
import numpy as np
import torch

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'modules/trainers/gsplat'))
import loom_fog
from colmap_io import read_model

TEST, OUT = E['LOOM_IN_TEST'], E['LOOM_OUT']


def score():
    from common import load_cameras, load_ply
    from loom_raster import DEVICE as dev, rasterization

    FOGGY = float(E['LOOM_P_FOGGY'])
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=dev)

    pts = np.asarray(read_model(os.path.join(TEST, 'sparse/0'))[2])
    cams = load_cameras(TEST, int(E['LOOM_P_WIDTH']))
    reach = loom_fog.reach(pts[:, :3].astype(np.float64), cams) if len(pts) else 0.0
    if not reach:
        print('no fog score: the cameras see too few reconstructed points')
        json.dump({'n': 0}, open(os.path.join(OUT, 'summary.json'), 'w'))
        return
    pts, s = pts[:, :3].astype(np.float64), float(E['LOOM_P_STEP']) * reach
    MOVES = {'on path': (0, 0, 0), 'right': (s, 0, 0), 'left': (-s, 0, 0), 'up': (0, -s, 0), 'closer': (0, 0, s), 'back': (0, 0, -s)}
    sp, _ = load_ply(E['LOOM_IN_SPLAT'], dev)
    scales, opac = torch.exp(sp['scales']), torch.sigmoid(sp['opacities'])

    rows = []
    for name, V, K, W, H in loom.track(cams, label='views'):
        for move, d in MOVES.items():
            M = V.copy()
            M[:3, 3] -= np.array(d, np.float32)
            first = loom_fog.first_surface(pts, M, K, W, H)
            if first is None:
                continue
            z = sp['means'] @ T(M[2, :3]) + float(M[2, 3])
            k = torch.nonzero((z > 0.01) & (z < 0.5 * first))[:, 0]
            cover = 0.0
            if len(k):
                with torch.no_grad():
                    _, alpha, _ = rasterization(
                        sp['means'][k], sp['quats'][k], scales[k], opac[k], sp['sh0'][k], T(M)[None], T(K)[None], W, H, sh_degree=0, packed=False
                    )
                cover = float(alpha.mean())
            rows.append({'image': name, 'move': move, 'fog': cover})

    on = [r['fog'] for r in rows if r['move'] == 'on path']
    off = [r['fog'] for r in rows if r['move'] != 'on path']
    summary = {'n': len(rows), 'on': float(np.mean(on or [0])), 'off': float(np.mean(off or [0])), 'foggy': float(np.mean([r['fog'] > FOGGY for r in rows]))}
    json.dump(rows, open(os.path.join(OUT, 'per_view.json'), 'w'), indent=1)
    json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
    loom.metric('n', len(rows))
    for k in ('on', 'off', 'foggy'):
        loom.metric(k, round(summary[k], 4))
    worst = sorted(rows, key=lambda r: -r['fog'])[:5]
    print(
        f'fog: {summary["on"]:.1%} of the picture on the path, {summary["off"]:.1%} one step aside; {summary["foggy"]:.1%} of {len(rows)} positions are foggy'
    )
    print('worst: ' + ', '.join(f'{r["image"]} {r["move"]} {r["fog"]:.0%}' for r in worst))


try:
    score()
except Exception as e:  # the splat and its other scores are done: a run does not fail for this one
    traceback.print_exc()
    print(f'no fog score: {type(e).__name__}: {e}')
    json.dump({'n': 0}, open(os.path.join(OUT, 'summary.json'), 'w'))
