"""Shared by train.py / render.py: dataset loading, cameras, Inria-layout PLY I/O."""

import math
import os
import numpy as np
import torch
from loom_cv import cv2
from colmap_io import read_model, pinhole, world_to_cam

SH_C0 = 0.28209479177387814


def load_cameras(dataset, max_width):
    """[(name, viewmat 4x4 world->cam, K 3x3, W, H)] at the max_width cap, sorted by name."""
    cams, imgs, _ = read_model(os.path.join(dataset, 'sparse/0'))
    out = []
    for im in sorted(imgs, key=lambda x: x['name']):
        c = cams[im['camera_id']]
        fx, fy, cx, cy = pinhole(c)
        s = max_width / c['width'] if max_width and c['width'] > max_width else 1.0
        W, H = round(c['width'] * s), round(c['height'] * s)
        K = np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1]], np.float32)
        R, t = world_to_cam(im)
        V = np.eye(4, dtype=np.float32)
        V[:3, :3] = R
        V[:3, 3] = t
        out.append((im['name'], V, K, W, H))
    return out


def nearest_surfaces(xyz, cams):
    """How far the nearest surfaces are from the cameras: the 2nd percentile of the depth of the reconstructed points that a
    view has in its picture (hidden ones too: nobody knows what stands before them), and of up to 300 views the 10th percentile.
    0 where no view has 50 points. cams: as from load_cameras."""
    near = []
    # drawn by lot, always the same: every nth could be the same lens of a rig each time
    for i in np.random.default_rng(0).permutation(len(cams))[:300]:
        _, V, K, W, H = cams[i]
        V = torch.as_tensor(V, dtype=torch.float32, device=xyz.device)
        p = xyz @ V[:3, :3].T + V[:3, 3]
        p = p[p[:, 2] > 1e-6]
        u, v = K[0, 0] * p[:, 0] / p[:, 2] + K[0, 2], K[1, 1] * p[:, 1] / p[:, 2] + K[1, 2]
        z = p[(u >= 0) & (u < W) & (v >= 0) & (v < H), 2]
        if len(z) >= 50:
            near.append(np.percentile(z.cpu().numpy(), 2))
    return float(np.percentile(near, 10)) if near else 0.0


SKY, MOVER = 1, 2  # in the mask channel of load_image


def load_image(dataset, name, W, H):
    """uint8 HxWx4 (RGB + mask: 255 = use, also without a masks/ folder; 0 = ignore; SKY = keep empty; MOVER = ignore, and vote on it)."""
    img = cv2.imread(os.path.join(dataset, 'images', name), cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f'cannot read image {name}')
    m_path = os.path.join(dataset, 'masks', name + '.png')
    m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(m_path) else None
    if img.shape[1] != W:
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if m is not None:
            m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    m = np.full(img.shape[:2], 255, np.uint8) if m is None else np.where(m > 127, 255, 0).astype(np.uint8)
    for kind, code in (('sky', SKY), ('movers', MOVER)):
        k_path = os.path.join(dataset, kind, name + '.png')
        if os.path.exists(k_path):
            k = cv2.imread(k_path, cv2.IMREAD_GRAYSCALE)
            m[cv2.resize(k, (W, H), interpolation=cv2.INTER_NEAREST) > 127] = code
    return np.dstack([img[..., ::-1], m])


def save_ply(path, sp, mip=False):
    """Inria 3DGS layout: x y z nx ny nz f_dc_0..2 f_rest_* opacity scale_0..2 rot_0..3.

    mip: trained with the anti-aliasing filter; viewers that know the note in the header draw it the same way."""
    from plyfile import PlyData, PlyElement

    xyz = sp['means'].detach().cpu().numpy()
    f_dc = sp['sh0'].detach().transpose(1, 2).flatten(1).cpu().numpy()
    f_rest = sp['shN'].detach().transpose(1, 2).flatten(1).cpu().numpy()
    attrs = (
        ['x', 'y', 'z', 'nx', 'ny', 'nz']
        + [f'f_dc_{i}' for i in range(f_dc.shape[1])]
        + [f'f_rest_{i}' for i in range(f_rest.shape[1])]
        + ['opacity']
        + [f'scale_{i}' for i in range(3)]
        + [f'rot_{i}' for i in range(4)]
    )
    data = np.concatenate(
        [
            xyz,
            np.zeros_like(xyz),
            f_dc,
            f_rest,
            sp['opacities'].detach().cpu().numpy()[:, None],
            sp['scales'].detach().cpu().numpy(),
            sp['quats'].detach().cpu().numpy(),
        ],
        1,
    ).astype(np.float32)
    # the same memory seen as records: a list of tuples took 2.3 kB per Gaussian, gigabytes for a large splat
    el = np.ascontiguousarray(data).view([(a, 'f4') for a in attrs]).reshape(len(xyz))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    PlyData([PlyElement.describe(el, 'vertex')], comments=['SplatRenderMode: mip'] if mip else []).write(path)


def load_ply(path, device):
    """Inverse of save_ply -> dict of tensors and the SH degree."""
    from plyfile import PlyData

    v = PlyData.read(path)['vertex']
    names = [p.name for p in v.properties]
    get = lambda pre: np.stack([np.asarray(v[n]) for n in sorted((n for n in names if n.startswith(pre)), key=lambda n: int(n.split('_')[-1]))], 1)
    n_rest = len([n for n in names if n.startswith('f_rest_')]) // 3
    deg = int(round(math.sqrt(n_rest + 1))) - 1
    t = lambda a: torch.tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)
    sp = {
        'means': t(np.stack([v['x'], v['y'], v['z']], 1)),
        'opacities': t(np.asarray(v['opacity'])),
        'scales': t(get('scale_')),
        'quats': t(get('rot_')),
        'sh0': t(get('f_dc_')).reshape(-1, 3, 1).transpose(1, 2),
    }
    sp['shN'] = t(get('f_rest_')).reshape(-1, 3, n_rest).transpose(1, 2) if n_rest else torch.zeros(len(sp['means']), 0, 3, device=device)
    return sp, deg
