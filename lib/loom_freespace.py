"""LiDAR free space as a voxel grid, from a dataset's depth maps (dataset.lidar_depth).

Every depth pixel is a camera ray that reaches the LiDAR surface at depth z, so the space on that
ray in front of the surface is empty. A voxel is *free* when at least `min_hits` rays carved it
and no ray ended in it (or next to it). Trainers penalise Gaussians whose centre is in free space:
those are the "depth ghosts" (floaters, haze) that held-out views on the walked path cannot see but
views beside the path do. Space no ray reached (beyond the map, LiDAR-blind glass and black
surfaces, masked pixels) stays unknown and is left alone.
"""

import json
import os
import numpy as np
from loom_cv import cv2
import torch

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


class FreeSpace:
    def __init__(self, free, lo, voxel):
        self.free, self.lo, self.voxel = free, lo, voxel
        self.shape = torch.tensor(free.shape, device=free.device)

    def save(self, path):
        torch.save({'free': self.free.cpu(), 'lo': self.lo.cpu(), 'voxel': self.voxel}, path)

    @staticmethod
    def load(path, dev=None):
        d = torch.load(path, map_location=dev or DEVICE)
        return FreeSpace(d['free'], d['lo'], d['voxel'])

    def lookup(self, xyz):
        """bool per point: centre in free space."""
        ijk = torch.floor((xyz - self.lo) / self.voxel).long()
        inb = ((ijk >= 0) & (ijk < self.shape)).all(1)
        out = torch.zeros(len(xyz), dtype=torch.bool, device=xyz.device)
        i = ijk[inb]
        out[inb] = self.free[i[:, 0], i[:, 1], i[:, 2]]
        return out


def build(dataset, cams, points, voxel=0.05, margin=0.05, margin_rel=0.03, min_hits=2, stride=2, near=0.3, dev=None, log=print):
    """cams: [(name, viewmat 4x4, K 3x3, W, H)] (trainer layout); points: Nx3 map points (sets the
    grid bounds, and every point is occupied). Free on each ray up to z - (margin + margin_rel * z)."""
    dev = dev or DEVICE
    dd = os.path.join(dataset, 'depths')
    dunit = json.load(open(os.path.join(dd, 'depth_params.json')))['scale'] / 65536.0
    P = torch.as_tensor(points, dtype=torch.float32, device=dev)
    lo = torch.quantile(P[torch.randperm(len(P), device=dev)[:1_000_000]], 0.001, dim=0) - 0.5
    hi = torch.quantile(P[torch.randperm(len(P), device=dev)[:1_000_000]], 0.999, dim=0) + 0.5
    shape = torch.ceil((hi - lo) / voxel).long()
    nvox = int(shape.prod())
    log(f'free space grid {tuple(shape.tolist())} at {voxel * 100:.0f} cm ({nvox / 1e6:.1f} M voxels)')
    strides = torch.tensor([shape[1] * shape[2], shape[2], 1], device=dev)

    def flat(x):
        ijk = torch.floor((x - lo) / voxel).long()
        ok = ((ijk >= 0) & (ijk < shape)).all(1)
        return (ijk[ok] * strides).sum(1)

    carved = torch.zeros(nvox, dtype=torch.int32, device=dev)
    occ = torch.zeros(nvox, dtype=torch.bool, device=dev)
    occ[flat(P)] = True
    step = voxel * 0.5
    n_rays = 0
    for name, V, K, W, H in cams:
        p = os.path.join(dd, os.path.splitext(name)[0] + '.png')
        d = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if d is None:
            continue
        d = torch.from_numpy(d.astype(np.float32)).to(dev)[::stride, ::stride]
        h, w = d.shape
        sx, sy = w / W, h / H  # depth map (strided) vs trainer image size
        v, u = torch.nonzero(d > 0, as_tuple=True)
        z = 1.0 / (d[v, u] * dunit)
        if len(z) == 0:
            continue
        xn = ((u.float() + 0.5) / sx - float(K[0, 2])) / float(K[0, 0])
        yn = ((v.float() + 0.5) / sy - float(K[1, 2])) / float(K[1, 1])
        c2w = torch.linalg.inv(torch.as_tensor(V, dtype=torch.float32, device=dev))
        Rw, C = c2w[:3, :3], c2w[:3, 3]
        dirs = torch.stack([xn, yn, torch.ones_like(xn)], 1) @ Rw.T  # world, per unit camera z
        ends = C + dirs * z[:, None]
        occ[flat(ends)] = True
        lim = z - (margin + margin_rel * z)
        ns = int(torch.ceil((lim.max() - near) / step).clamp_min(0))
        n_rays += len(z)
        seen = []
        for s0 in range(0, ns, 64):  # chunks of 64 samples along every ray
            t = near + step * torch.arange(s0, min(s0 + 64, ns), device=dev, dtype=torch.float32)
            r, k = torch.nonzero(t[None, :] < lim[:, None], as_tuple=True)
            if len(r) == 0:
                break
            seen.append(torch.unique(flat(C + dirs[r] * t[k, None])))
        if seen:
            idx = torch.unique(torch.cat(seen))  # one vote per view and voxel
            carved.index_add_(0, idx, torch.ones_like(idx, dtype=torch.int32))
    occ = occ.view(*shape.tolist()).float()[None, None]
    occ = torch.nn.functional.max_pool3d(occ, 3, 1, 1)[0, 0] > 0  # one voxel of slack round surfaces
    free = (carved.view(*shape.tolist()) >= min_hits) & ~occ
    log(f'free space: {n_rays / 1e6:.1f} M rays, {free.float().mean():.1%} of the grid free, {(carved > 0).float().mean():.1%} seen')
    return FreeSpace(free, lo, voxel)


def dataset_cameras(dataset):
    """[(name, viewmat 4x4 world->cam, K 3x3, W, H)] at the cameras' own size, from sparse/0."""
    from colmap_io import read_model, pinhole, world_to_cam

    cams, imgs, _ = read_model(os.path.join(dataset, 'sparse/0'))
    out = []
    for im in sorted(imgs, key=lambda x: x['name']):
        c = cams[im['camera_id']]
        fx, fy, cx, cy = pinhole(c)
        R, t = world_to_cam(im)
        V = np.eye(4, dtype=np.float32)
        V[:3, :3] = R
        V[:3, 3] = t
        out.append((im['name'], V, np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float32), c['width'], c['height']))
    return out


if __name__ == '__main__':
    # python loom_freespace.py <dataset with depths/> <points.ply> <out.pt> [voxel margin min_hits]
    # (trainers without the grid in their own process, e.g. Inria: built once before training)
    import sys

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from colmap_io import read_ply_points

    ds, ply, out = sys.argv[1:4]
    voxel, margin, hits = (float(sys.argv[4]), float(sys.argv[5]), int(sys.argv[6])) if len(sys.argv) > 6 else (0.05, 0.05, 2)
    pts = torch.tensor(np.asarray(read_ply_points(ply)[0]), dtype=torch.float32, device=DEVICE)
    build(ds, dataset_cameras(ds), pts, voxel=voxel, margin=margin, min_hits=hits).save(out)
    print(f'-> {out}')
