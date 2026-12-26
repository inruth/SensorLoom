"""Take people and vehicles out of a splat while it trains.

The detector finds the same car in one picture and misses it in the next, and one miss is enough for it to be
built. So the pictures vote: a Gaussian most of its pictures call a mover is one. What was voted out is drawn
back into every picture, which masks it also where it was missed, and what lies inside that shape is removed.
"""

import torch

from loom_raster import rasterization

WIDTH = 480  # a vote needs no detail
MIN_VIEWS = 3
C0 = 0.28209479177387814


def _view(cam, V):
    W, H = cam[3], cam[4]
    s = min(1.0, WIDTH / W)
    w, h = max(1, round(W * s)), max(1, round(H * s))
    K = torch.tensor(cam[2], dtype=torch.float32, device=V.device)
    return torch.diag(torch.tensor([w / W, h / H, 1.0], device=V.device)) @ K, w, h


def _draw(sp, value, V, K, w, h):
    """Depth and `value` (one number per Gaussian) as this view sees them, h x w each, and the opacity."""
    sh = ((value - 0.5) / C0)[:, None, None].expand(-1, 1, 3)
    out, alpha, _ = rasterization(
        sp['means'],
        sp['quats'],
        torch.exp(sp['scales']),
        torch.sigmoid(sp['opacities']),
        sh,
        V[None],
        K[None],
        w,
        h,
        sh_degree=0,
        packed=False,
        render_mode='RGB+ED',
    )
    return out[0, ..., 3], out[0, ..., 0], alpha[0, ..., 0]


def _project(means, V, K, w, h):
    """The Gaussians inside the picture: their indices, pixel row and column, and depth."""
    p = means @ V[:3, :3].T + V[:3, 3]
    d = p[:, 2]
    q = p @ K.T
    z = d.clamp_min(1e-6)
    u, v = torch.floor(q[:, 0] / z), torch.floor(q[:, 1] / z)
    i = ((d > 1e-3) & (u >= 0) & (v >= 0) & (u < w) & (v < h)).nonzero()[:, 0]
    return i, v[i].long(), u[i].long(), d[i]


def _resize(mask, h, w):
    return torch.nn.functional.interpolate(mask[None, None].float(), size=(h, w), mode='nearest')[0, 0] > 0


@torch.no_grad()
def vote(sp, cams, view_of, mask_of, add_mask):
    """-> bool per Gaussian: remove it.

    view_of(i): world->camera of picture i. mask_of(i): its movers, H x W bool. add_mask(i, m): called with
    the movers the vote found in it, H x W bool, to be left out from now on.
    """
    means = sp['means']
    n, dev = len(means), means.device
    seen, hit = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    for c, cam in enumerate(cams):
        V = view_of(c)
        K, w, h = _view(cam, V)
        depth, _, _ = _draw(sp, seen * 0, V, K, w, h)
        i, r, u, d = _project(means, V, K, w, h)
        front = (d / depth[r, u].clamp_min(1e-6) - 1).abs() < 0.05
        i, r, u = i[front], r[front], u[front]
        seen[i] += 1
        hit[i] += _resize(mask_of(c), h, w)[r, u].float()
    share = hit / seen.clamp_min(1) * (seen >= MIN_VIEWS)
    if not (share > 0.5).any():
        return share > 0.5
    seen, hit = torch.zeros(n, device=dev), torch.zeros(n, device=dev)
    for c, cam in enumerate(cams):
        V = view_of(c)
        K, w, h = _view(cam, V)
        depth, val, alpha = _draw(sp, share, V, K, w, h)
        found = (val > 0.5) & (alpha > 0.5)
        if found.any():  # masked with a small margin
            wide = torch.nn.functional.max_pool2d(found[None, None].float(), 5, 1, 2)[0, 0] > 0
            add_mask(c, _resize(wide, cam[4], cam[3]))
        i, r, u, d = _project(means, V, K, w, h)
        z = depth[r, u]
        # at the surface or a little behind it (the inside of a car); hidden far behind something else, or
        # standing in front, the picture says nothing about it
        inside, mover = (d > z * 0.95) & (d < z * 1.25), found[r, u]
        counts = inside | (mover & (d > z))
        seen[i[counts]] += 1
        hit[i[inside & mover]] += 1
    return (hit >= 0.5 * seen) & (seen >= MIN_VIEWS)
