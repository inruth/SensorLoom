"""Fog: big, soft Gaussians hanging close to the cameras.

Training only has to match the photos, and a sky-coloured curtain just in front of a camera matches
the sky as well as a sky far away does. From that camera it looks right; one step aside it hides the scene.

What tells fog from a real object near the camera: it looks large from a camera (size / distance) and
no reconstructed point lies in or near it. Real things that close are made of small Gaussians beside
points. Deleting fog after training leaves holes where it stood in for the sky, so trainers remove it
while they train.
"""

import numpy as np


def first_surface(pts, V, K, W, H, min_points=50):
    """Depth in front of which this view has no reconstructed point (2nd percentile), or None."""
    X = pts @ V[:3, :3].T + V[:3, 3]
    z = X[:, 2]
    k = z > 0.05
    z, u, v = z[k], K[0, 0] * X[k, 0] / z[k] + K[0, 2], K[1, 1] * X[k, 1] / z[k] + K[1, 2]
    k = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return float(np.percentile(z[k], 2)) if k.sum() >= min_points else None


def reach(pts, cams):
    """How far from the cameras fog is looked for: the usual distance of the first surface."""
    d = [x for c in cams if (x := first_surface(pts, *c[1:])) is not None]
    return float(np.median(d)) if d else 0.0


def is_fog(means, sizes, centers, pts, reach, apparent=0.08, support=1.5):
    """Torch mask. sizes: largest scale of each Gaussian; centers: camera positions; pts: reconstructed points."""
    import torch

    out = torch.zeros(len(means), dtype=torch.bool, device=means.device)
    big = torch.nonzero(sizes > apparent * 0.02 * reach)[:, 0]
    for ids in big.split(65536):
        d = torch.cdist(means[ids], centers).min(1).values
        ids = ids[(d < reach) & (sizes[ids] > apparent * d)]
        for part in ids.split(2048):
            near = torch.stack([torch.cdist(means[part], p).min(1).values for p in pts.split(65536)]).min(0).values
            out[part] = near > support * sizes[part]
    return out
