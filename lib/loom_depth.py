"""How far away a splat's surface is at each pixel: closer to the truth than the mean of its Gaussians' middles."""

import torch
from loom_raster import DEVICE, rasterization

BINS = 24  # steps of depth in which the middle one is looked for
PASS = 8 if DEVICE == 'cuda' else 1  # steps drawn at once, at most: 4 channels each, and the CPU draws no more than 4
MOST = 2**25  # Gaussians x steps drawn at once: 16 bytes each, and gsplat needs about as much again


def _turn(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=1).unbind(1)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]
    rows += [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    rows += [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack(rows, 1).view(-1, 3, 3)


def planes(means, quats, scales, V, K):
    """Depth of each Gaussian as it changes over the picture: depth = a + b u + c v, with u, v = x / z, y / z.

    A flat Gaussian on a floor is near at its lower edge and far at its upper one; its middle alone would make steps of it."""
    c = means @ V[:3, :3].T + V[:3, 3]
    z = c[:, 2].clamp_min(1e-3)
    M = V[:3, :3] @ (_turn(quats) * scales[:, None, :])
    u, v = c[:, 0] / z, c[:, 1] / z
    p, q, r = (M[:, 0] - u[:, None] * M[:, 2]) / z[:, None], (M[:, 1] - v[:, None] * M[:, 2]) / z[:, None], M[:, 2]
    blur = 0.3 / K[0, 0] ** 2  # the drawing widens each by this
    pp, qq, pq, pr, qr = (p * p).sum(1) + blur, (q * q).sum(1) + blur, (p * q).sum(1), (p * r).sum(1), (q * r).sum(1)
    det = (pp * qq - pq * pq).clamp_min(1e-20)
    b, d = (pr * qq - qr * pq) / det, (qr * pp - pr * pq) / det
    return torch.stack([c[:, 2] - b * u - d * v, b, d], 1)


def rays(K, W, H):
    """x / z of each column (1 x W) and y / z of each row (H x 1)."""
    at = lambda n: torch.arange(n, device=K.device) + 0.5
    return ((at(W) - K[0, 2]) / K[0, 0])[None], ((at(H) - K[1, 2]) / K[1, 1])[:, None]


def points(d, K):
    """Where each pixel's surface is, in the camera: H x W x 3."""
    u, v = rays(K, *d.shape[::-1])
    return torch.stack([d * u, d * v, d], -1)


def normals(d, K):
    """Which way each pixel's surface faces, towards the camera: H x W x 3, 0 where that is not known."""
    roll, blur = torch.roll, lambda x: torch.nn.functional.avg_pool2d(x, 5, 1, 2)
    on = d > 0
    p = (blur(points(d, K).permute(2, 0, 1)[None]) / blur(on.float()[None, None]).clamp_min(1e-6))[0].permute(1, 2, 0)
    along = []
    for k in (1, 0):  # from the pixel 2 before to the one 2 further on, or only one of them at an edge or a hole
        n = d.shape[k]
        i = torch.arange(n, device=d.device).view((1, n) if k else (n, 1))
        after, before = on & roll(on, -2, k) & (i < n - 2), on & roll(on, 2, k) & (i >= 2)
        along.append((roll(p, -2, k) - p) * after[..., None] + (p - roll(p, 2, k)) * before[..., None])
    n = torch.nn.functional.normalize(torch.linalg.cross(*along), dim=-1)
    return n * -torch.sign((n * p).sum(-1, keepdim=True))


@torch.no_grad()
def depth(means, quats, scales, opacity, V, K, W, H, least=0.8):
    """-> H x W, 0 where less than `least` of the light is stopped.

    It is where half of the light that is stopped at all has been stopped, so neither a haze in front nor what shines through
    from behind moves the surface. Each Gaussian counts as the plane it is."""
    c = means @ V[:3, :3].T + V[:3, 3]
    z, r = c[:, 2], 3.4 * scales.amax(1)
    a, b = (max(float(K[k, 2]), n - float(K[k, 2])) / float(K[k, k]) * 1.1 for k, n in ((0, W), (1, H)))
    keep = torch.nonzero((z > 0.01) & (c[:, 0].abs() < a * z + (1 + a) * r) & (c[:, 1].abs() < b * z + (1 + b) * r))[:, 0]
    if not len(keep):
        return torch.zeros(H, W, device=means.device)
    means, quats, scales, opacity, z = means[keep], quats[keep], scales[keep], opacity[keep], z[keep]
    light = torch.cat([torch.ones(len(z), 1, device=z.device), planes(means, quats, scales, V, K)], 1)
    lo, hi = torch.quantile(z[:: max(1, len(z) // 100000)].clamp_min(0.05), torch.tensor([0.01, 0.99], device=z.device)).log().tolist()
    step = max((hi - lo) / BINS, 0.02)
    k = ((z.log() - lo) / step).floor().clamp(0, BINS - 1).long()
    parts = []  # each step of depth: how much light it stops, and its planes
    most = PASS  # fewer for very large splats, or a small graphics card runs out
    while most > 1 and most * len(z) > MOST:
        most //= 2
    for first in range(0, BINS, most):
        f = torch.zeros(len(z), most, 4, device=z.device)
        here = torch.nonzero((k >= first) & (k < first + most))[:, 0]
        f[here, k[here] - first] = light[here]
        out, alpha, _ = rasterization(
            means, quats, scales, opacity, f.view(len(z), -1), V[None], K[None], W, H, sh_degree=None, packed=False, render_mode='RGB'
        )
        parts.append(out[0].view(H, W, most, 4))
    parts, alpha = torch.cat(parts, 2), alpha[0, ..., 0]
    at = (parts[..., 0].cumsum(2) < 0.5 * alpha[..., None]).sum(2).clamp_max(BINS - 1)
    p = parts.gather(2, at[..., None, None].expand(H, W, 1, 4))[:, :, 0]
    u, v = rays(K, W, H)
    d = (p[..., 1] + p[..., 2] * u + p[..., 3] * v) / p[..., 0].clamp_min(1e-6)
    return torch.where((alpha > least) & (d > 0.01) & (p[..., 0] > 0.02), d, 0)
