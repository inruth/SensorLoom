"""Masked metrics: PSNR over mask pixels, colour-corrected PSNR (psnr_cc: per-view affine colour fit
first, so held-out exposure differences are not scored), SSIM map averaged over the mask, LPIPS (VGG) with the
masked area black in both images. GT is resized to the render size if they differ.
Per-view rows -> per_view.json; summary (+ per first sub-folder, e.g. per rig view) -> summary.json.
Images are read and resized on worker threads while the GPU scores the previous ones; all the maths
runs on the GPU, if there is one.
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
import loom
import numpy as np
from loom_cv import cv2
import torch
from torchmetrics.functional.image import structural_similarity_index_measure as ssim_fn

E = os.environ
REN, TEST, OUT = E['LOOM_IN_RENDERS'], E['LOOM_IN_TEST'], E['LOOM_OUT']
MAX_W = int(E['LOOM_P_MAX_WIDTH'])
lp = None
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
if E['LOOM_P_LPIPS'] == '1':
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    lp = LearnedPerceptualImagePatchSimilarity(net_type='vgg', normalize=True).to(dev).net.eval()

img_root = os.path.join(TEST, 'images')
files = []
for r, _, fs in os.walk(img_root, followlinks=True):
    files += [os.path.relpath(os.path.join(r, f), img_root) for f in sorted(fs)]


def test_set_id():
    """Same photos, names and masks -> same id. Scores are only comparable between runs that share it."""
    h = hashlib.sha256()
    for rel in sorted(files):
        for p in (os.path.join(img_root, rel), os.path.join(TEST, 'masks', rel + '.png')):
            h.update(rel.replace(os.sep, '/').encode())
            if os.path.exists(p):
                with open(p, 'rb') as f:
                    h.update(hashlib.sha256(f.read()).digest())
    return 'set-' + h.hexdigest()[:12]


def load(rel):
    """Render, GT (resized to the render) and mask as uint8 / bool arrays, RGB."""
    pr_path = os.path.join(REN, os.path.splitext(rel)[0] + '.png')
    pr = cv2.imread(pr_path)
    if pr is None:
        raise SystemExit(f'missing render for {rel}')
    if MAX_W and pr.shape[1] > MAX_W:
        pr = cv2.resize(pr, (MAX_W, round(pr.shape[0] * MAX_W / pr.shape[1])), interpolation=cv2.INTER_AREA)
    h, w = pr.shape[:2]
    gt = cv2.resize(cv2.imread(os.path.join(img_root, rel)), (w, h), interpolation=cv2.INTER_AREA)
    mp = os.path.join(TEST, 'masks', rel + '.png')
    m = cv2.resize(cv2.imread(mp, 0), (w, h), interpolation=cv2.INTER_NEAREST) > 127 if os.path.exists(mp) else np.ones((h, w), bool)
    return rel, np.ascontiguousarray(pr[..., ::-1]), np.ascontiguousarray(gt[..., ::-1]), m


def gpu(a):
    return torch.from_numpy(a).to(dev, non_blocking=True)


@torch.no_grad()
def score(rel, pr, gt, m):
    m = gpu(m)
    mf = m[None].float()
    pr = gpu(pr).permute(2, 0, 1).float().div_(255) * mf  # 3 x H x W, masked area black
    gt = gpu(gt).permute(2, 0, 1).float().div_(255) * mf
    P, G = pr[:, m].T.double(), gt[:, m].T.double()  # mask pixels x 3
    psnr = -10 * torch.log10(((P - G) ** 2).mean().clamp_min(1e-10))
    # colour-corrected PSNR: best per-view affine colour map render -> GT (least squares over the
    # mask) first, so an exposure / white-balance difference of the held-out photo is not scored.
    # Normal equations (4 x 4) solved by minimum-norm least squares, as lstsq on the pixels would.
    X = torch.cat([P, torch.ones_like(P[:, :1])], 1)
    A = torch.from_numpy(np.linalg.lstsq((X.T @ X).cpu().numpy(), (X.T @ G).cpu().numpy(), rcond=None)[0]).to(dev)
    psnr_cc = -10 * torch.log10(((X @ A).clamp(0, 1) - G).pow(2).mean().clamp_min(1e-10))
    _, smap = ssim_fn(pr[None], gt[None], data_range=1.0, return_full_image=True)
    row = {'image': rel, 'psnr': float(psnr), 'psnr_cc': float(psnr_cc), 'ssim': float(smap[0].mean(0)[m].mean()), 'valid_frac': float(m.float().mean())}
    if lp is not None:
        row['lpips'] = float(lp(pr[None], gt[None], normalize=True))
    return row


rows, widths, AHEAD = [], [], 8
with ThreadPoolExecutor(4) as pool:  # reads ahead while the GPU works
    pending = [pool.submit(load, f) for f in files[:AHEAD]]
    for k in range(len(files)):
        item = pending.pop(0).result()
        if k + AHEAD < len(files):
            pending.append(pool.submit(load, files[k + AHEAD]))
        loom.progress(len(rows), len(files), 'images')
        widths.append(item[1].shape[1])
        rows.append(score(*item))


def summarize(rs):
    ps = np.array([r['psnr'] for r in rs])
    s = {
        'n': len(rs),
        'psnr': ps.mean(),
        'psnr_p5': np.percentile(ps, 5),
        'psnr_min': ps.min(),
        'psnr_cc': np.mean([r['psnr_cc'] for r in rs]),
        'ssim': np.mean([r['ssim'] for r in rs]),
    }
    if 'lpips' in rs[0]:
        s['lpips'] = np.mean([r['lpips'] for r in rs])
    return {k: (v if k == 'n' else float(v)) for k, v in s.items()}


summary = {'all': summarize(rows)}
groups = sorted({r['image'].split(os.sep)[0] for r in rows if os.sep in r['image']})
for g in groups:
    summary[g] = summarize([r for r in rows if r['image'].startswith(g + os.sep)])
json.dump(rows, open(os.path.join(OUT, 'per_view.json'), 'w'), indent=1)
json.dump({'renders': REN, 'test': TEST, **summary}, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
for k in ('n', 'psnr', 'psnr_p5', 'psnr_cc', 'ssim', 'lpips'):
    if k in summary['all']:
        loom.metric(k, round(summary['all'][k], 4))
loom.metric('width', max(widths))
loom.metric('test_set', test_set_id())
print(f'{"group":<10}{"n":>6}{"PSNR":>8}{"p5":>7}{"min":>7}{"PSNRcc":>8}{"SSIM":>8}{"LPIPS":>8}')
for k, s in summary.items():
    print(
        f'{k:<10}{s["n"]:>6}{s["psnr"]:>8.2f}{s["psnr_p5"]:>7.2f}{s["psnr_min"]:>7.2f}{s["psnr_cc"]:>8.2f}{s["ssim"]:>8.4f}{s.get("lpips", float("nan")):>8.4f}'
    )
