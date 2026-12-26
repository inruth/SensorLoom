"""Render every camera of a colmap_dataset from a trained Inria model -> renders/<image relpath>.png

Rendered at the width the model was trained at (model/loom_train.json; fit may have lowered it), else param max_width.
A model trained with exposure renders every view with its own or a borrowed exposure (lib/loom_exposure.py),
applied by the vendored renderer before clamping.
"""

import math
import os
import sys
import loom
import numpy as np
import torch
from loom_cv import cv2

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
sys.path.insert(0, os.path.join(E['LOOM_VENDOR'], 'gaussian-splatting'))
from colmap_io import read_model, pinhole, world_to_cam
import loom_exposure
from gaussian_renderer import render
from scene import GaussianModel
from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix


class Pipe:
    debug = False
    antialiasing = False
    compute_cov3D_python = False
    convert_SHs_python = False


model = E['LOOM_IN_MODEL']
it = max(int(d.split('_')[1]) for d in os.listdir(os.path.join(model, 'point_cloud')))
g = GaussianModel(3)
g.load_ply(os.path.join(model, f'point_cloud/iteration_{it}/point_cloud.ply'))
cams, imgs, _ = read_model(os.path.join(E['LOOM_IN_CAMERAS'], 'sparse/0'))
out = os.path.join(E['LOOM_OUT'], 'renders')
# render at the width the model was trained at (fit may have lowered it), else the param
_tj = os.path.join(model, 'loom_train.json')
MW = int(__import__('json').load(open(_tj))['max_width']) if os.path.exists(_tj) else int(E['LOOM_P_MAX_WIDTH'])
print(f'rendering at max_width {MW}')
table = loom_exposure.load(model) if E.get('LOOM_P_RENDER_EXPOSURE', 'borrow') == 'borrow' else None
borrow = loom_exposure.Borrow(table, E.get('LOOM_P_EXPOSURE_MOMENT_REGEX', r'(\d+)')) if table else None
how = {}
with torch.no_grad():
    for im in loom.track(imgs, label='views'):
        c = cams[im['camera_id']]
        fx, fy, cx, cy = pinhole(c)
        mw = MW
        s = mw / c['width'] if mw and c['width'] > mw else 1.0
        W, H, fx, fy = round(c['width'] * s), round(c['height'] * s), fx * s, fy * s
        fovx, fovy = 2 * math.atan(W / 2 / fx), 2 * math.atan(H / 2 / fy)
        proj = getProjectionMatrix(0.01, 100.0, fovx, fovy).T.cuda()
        R, t = world_to_cam(im)
        Wv = np.eye(4)
        Wv[:3, :3] = R
        Wv[:3, 3] = t
        wv = torch.tensor(Wv, dtype=torch.float32).T.cuda()
        cam = MiniCam(W, H, fovy, fovx, 0.01, 100.0, wv, wv.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0))
        if borrow:
            M, h = borrow.for_view(im['name'])
            how[h] = how.get(h, 0) + 1
            cam.image_name = im['name']
            g.pretrained_exposures = {im['name']: torch.tensor(M, dtype=torch.float32, device='cuda')}
        img = render(cam, g, Pipe, torch.zeros(3, device='cuda'), use_trained_exp=bool(borrow))['render'].clamp(0, 1)
        dst = os.path.join(out, os.path.splitext(im['name'])[0] + '.png')
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        cv2.imwrite(dst, (img.permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8))
if borrow:
    print('exposure: ' + ', '.join(f'{v} {k}' for k, v in sorted(how.items())))
    loom.metric('exposure_borrowed', how.get('interpolated', 0) + how.get('nearest', 0))
print(f'rendered {len(imgs)} views (iteration {it}) -> {out}')
