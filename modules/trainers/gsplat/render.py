"""Render every camera of a colmap_dataset from a gsplat model -> renders/<image relpath>.png
(at the width the model was trained at, black background, like the Inria render entry).
A model trained with exposure renders every view with its own or a borrowed exposure (lib/loom_exposure.py)."""

import os
import sys
import numpy as np
import torch
from loom_cv import cv2
import loom

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
sys.path.insert(0, E['LOOM_MODULE_DIR'])
from common import load_cameras
from loom_raster import DEVICE, rasterization
import loom_exposure

ck = torch.load(os.path.join(E['LOOM_IN_MODEL'], 'ckpt.pt'), map_location=DEVICE)
sp, deg = ck['splats'], ck.get('sh_degree', 3)
colors = torch.cat([sp['sh0'], sp['shN']], 1)
mode = 'antialiased' if E.get('LOOM_P_ANTIALIASED') == '1' else 'classic'
out = os.path.join(E['LOOM_OUT'], 'renders')
# render at the width the model was trained at (fit may have lowered it), else the param
mw = int(ck.get('max_width', E['LOOM_P_MAX_WIDTH']))
cams = load_cameras(E['LOOM_IN_CAMERAS'], mw)
print(f'rendering at max_width {mw} (trained)' if 'max_width' in ck else f'rendering at max_width {mw}')
table = loom_exposure.load(E['LOOM_IN_MODEL']) if E.get('LOOM_P_RENDER_EXPOSURE', 'borrow') == 'borrow' else None
borrow = loom_exposure.Borrow(table, E.get('LOOM_P_EXPOSURE_MOMENT_REGEX', r'(\d+)')) if table else None
how = {}
with torch.no_grad():
    for name, V, K, W, H in loom.track(cams, label='views'):
        img, _, _ = rasterization(
            sp['means'],
            sp['quats'],
            torch.exp(sp['scales']),
            torch.sigmoid(sp['opacities']),
            colors,
            torch.tensor(V, device=DEVICE)[None],
            torch.tensor(K, device=DEVICE)[None],
            W,
            H,
            sh_degree=deg,
            packed=False,
            backgrounds=torch.zeros(1, 3, device=DEVICE),
            rasterize_mode=mode,
        )
        if borrow:
            M, h = borrow.for_view(name)
            how[h] = how.get(h, 0) + 1
            M = torch.tensor(M, dtype=torch.float32, device=DEVICE)
            img = img @ M[:, :3] + M[:, 3]
        dst = os.path.join(out, os.path.splitext(name)[0] + '.png')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cv2.imwrite(dst, (img[0].clamp(0, 1).cpu().numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8))
if borrow:
    print('exposure: ' + ', '.join(f'{v} {k}' for k, v in sorted(how.items())))
    loom.metric('exposure_borrowed', how.get('interpolated', 0) + how.get('nearest', 0))
print(f'rendered {len(cams)} views -> {out}')
