"""A surface from depth pictures: merge them in a grid of cells, take the surface out, simplify it, write .glb."""

import json
import struct

import numpy as np
import torch

TRUNC = 4.0  # cells on each side of a surface that a depth picture speaks about


def _slant(p, normals):
    """How squarely rays from the camera to p meet surfaces with these normals (n x 3 each): 0.15 to 1."""
    return -(normals * torch.nn.functional.normalize(p, dim=-1)).sum(-1).clamp(-1, -0.15)


class Volume:
    """Signed distance to the surface in cells of one size (mean over the views that see a cell)."""

    def __init__(self, lo, hi, cells, device):
        size = np.maximum(np.asarray(hi, float) - lo, 1e-6)
        self.cell = float((np.prod(size) / cells) ** (1 / 3))
        self.lo = np.asarray(lo, float)
        self.shape = tuple(int(n) for n in np.ceil(size / self.cell) + 1)
        self.device = device
        self.sdf = torch.ones(self.shape, dtype=torch.float16, device=device)
        self.weight = torch.zeros(self.shape, dtype=torch.float16, device=device)

    def add(self, depth, V, K, far, normals=None):
        """depth H x W, 0 where unknown; V world->camera 4 x 4, K 3 x 3; normals H x W x 3 in the camera, towards it, 0 where
        not known: that depth is not used. With them the distance is taken straight to the surface, not along the ray, and what is
        seen at a slant counts less."""
        H, W = depth.shape
        trunc = TRUNC * self.cell
        # only the cells between the camera and the corners of what it sees
        rim = torch.tensor([[x, y, 1.0] for x in (0, W) for y in (0, H)], device=self.device)
        rim = torch.stack([(rim[:, 0] - K[0, 2]) / K[0, 0], (rim[:, 1] - K[1, 2]) / K[1, 1], rim[:, 2]], 1) * min(far, float(depth.max()) + trunc)
        rim = ((torch.cat([rim, rim[:1] * 0]) - V[:3, 3]) @ V[:3, :3]).cpu().numpy()
        lo = np.floor((rim.min(0) - self.lo) / self.cell).astype(int).clip(0, self.shape)
        hi = (np.ceil((rim.max(0) - self.lo) / self.cell).astype(int) + 1).clip(0, self.shape)
        if (hi <= lo).any():
            return
        axis = [torch.arange(int(a), int(b), device=self.device, dtype=torch.float32) * self.cell + float(o) for a, b, o in zip(lo, hi, self.lo)]
        rows = max(1, 4_000_000 // (len(axis[1]) * len(axis[2])))
        y, z = torch.meshgrid(axis[1], axis[2], indexing='ij')
        base = y[..., None] * V[:3, 1] + z[..., None] * V[:3, 2] + V[:3, 3]
        for a in range(0, len(axis[0]), rows):
            p = base[None] + axis[0][a : a + rows, None, None, None] * V[:3, 0]
            d = p[..., 2]
            q = d.clamp_min(1e-6)
            u, v = (K[0, 0] * p[..., 0] / q + K[0, 2]).floor(), (K[1, 1] * p[..., 1] / q + K[1, 2]).floor()
            ok = (d > 1e-3) & (d < far) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
            at = v[ok].long(), u[ok].long()
            seen = torch.zeros_like(d)
            seen[ok] = depth[at] if normals is None else depth[at] * normals[at].any(-1)
            gap = seen - d  # to the surface along the camera's axis, then along the ray, then straight
            if normals is not None:
                gap *= p.norm(dim=-1) / q
                slant = torch.ones_like(d)
                slant[ok] = _slant(p[ok], normals[at])
            s = gap / trunc if normals is None else gap * slant / trunc
            known = (seen > 0) & (s > -1)
            if normals is not None:
                # At a slant a ray is still close under the surface many cells on, and may have passed its edge: solid is only
                # what has the surface straight above it in this picture too, or edges grow ledges.
                i = torch.nonzero(known & (gap < -self.cell), as_tuple=True)
                n, below = normals[v[i].long(), u[i].long()], p[i]
                above = below - n * (gap[i] * -(n * below).sum(-1) / below.norm(dim=-1))[:, None]
                known[i] = self._on_surface(above, n, depth, K)
            # the further behind the surface, the less is known: near an edge that is open air again, not solid
            w = known * (1 + s).clamp(0.02, 1.0) * (self.cell * 40 / d.clamp_min(1e-6)).clamp(0.05, 1.0)  # what is close is measured better
            if normals is not None:
                w = w * slant
            here = slice(lo[0] + a, min(lo[0] + a + rows, hi[0])), slice(lo[1], hi[1]), slice(lo[2], hi[2])
            w0, s0 = self.weight[here].float(), self.sdf[here].float()
            self.sdf[here] = torch.where(known, (s0 * w0 + s.clamp(max=1.0) * w) / (w0 + w).clamp_min(1e-6), s0).half()
            self.weight[here] = (w0 + w).half()

    def _on_surface(self, p, normals, depth, K):
        """Does the depth picture show a surface at these points, to within 2 cells? (n x 3 each, in the camera; bool each)"""
        H, W = depth.shape
        z = p[:, 2].clamp_min(1e-3)
        u, v = (K[0, 0] * p[:, 0] / z + K[0, 2]).floor(), (K[1, 1] * p[:, 1] / z + K[1, 2]).floor()
        seen = depth[v.clamp(0, H - 1).long(), u.clamp(0, W - 1).long()]
        off = (seen - p[:, 2]).abs() * p.norm(dim=1) / z * _slant(p, normals)
        return (p[:, 2] > 1e-3) & (u >= 0) & (v >= 0) & (u < W) & (v < H) & (seen > 0) & (off < 2 * self.cell)

    def surface(self, least=0.1):
        """-> vertices, triangles (counter-clockwise from the outside)."""
        from skimage.measure import marching_cubes

        known = (self.weight >= least).cpu().numpy()
        sdf = self.sdf.cpu().float().numpy()
        if not known.any() or not (sdf[known].min() < 0 < sdf[known].max()):
            raise SystemExit('no surface found: the cameras see nothing solid within reach')
        # skimage asks the mask only for the last corner of a cube: let that one speak for all eight, or a second
        # skin appears behind walls, where what was seen ends
        for k in range(3):
            whole = np.zeros_like(known)
            last, first = [slice(None)] * 3, [slice(None)] * 3
            last[k], first[k] = slice(1, None), slice(None, -1)
            whole[tuple(last)] = known[tuple(last)] & known[tuple(first)]
            known = whole
        v, f, _, _ = marching_cubes(sdf, 0.0, mask=known, gradient_direction='descent')
        return v * self.cell + self.lo, f.astype(np.int64)

    def height_above(self, points, down=1):
        """Distance from each point along +axis `down` to the first surface; nan where there is none."""
        out = []
        for p in np.atleast_2d(points):
            i = np.round((p - self.lo) / self.cell).astype(int)
            if (i < 0).any() or (i >= self.shape).any():
                out.append(np.nan)
                continue
            line = [int(x) for x in i]
            line[down] = slice(int(i[down]), None)
            s, w = self.sdf[tuple(line)].float().cpu().numpy(), self.weight[tuple(line)].cpu().numpy()
            hit = np.nonzero((s[:-1] > 0) & (s[1:] <= 0) & (w[:-1] > 0) & (w[1:] > 0))[0]
            out.append(self.lo[down] + self.cell * (i[down] + hit[0] + s[hit[0]] / (s[hit[0]] - s[hit[0] + 1])) - p[down] if len(hit) else np.nan)
        return np.array(out)

    def looked_through(self, points):
        """Is it known that these points are in the open, 2 cells or more from any surface? (bool each)"""
        i = torch.tensor(np.round((np.atleast_2d(points) - self.lo) / self.cell)).long()
        shape = torch.tensor(self.shape)
        inside = ((i >= 0) & (i < shape)).all(1)
        i = tuple(torch.minimum(i.clamp_min(0), shape - 1).T.to(self.device))
        return (inside & ((self.weight[i] >= 0.1) & (self.sdf[i] > 2 / TRUNC)).cpu()).numpy()


def strays(centres):
    """Cameras COLMAP put far away from all others (bool each): one is enough to stretch the grid."""
    away = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    return away > 10 * max(np.median(away), 1e-9)


def without_loose_bits(v, f, least):
    """Without parts that have less surface than `least` (an area)."""
    if not len(f):
        return v, f
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, part = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(len(v), len(v))), directed=False)
    part = part[f[:, 0]]
    area = np.bincount(part, np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2)
    f = f[area[part] >= min(least, area.max())]  # the largest stays in any case
    used, new = np.unique(f, return_inverse=True)
    return v[used], new.reshape(-1, 3)


def _open_edges(n, f):
    """Edges that only one triangle has: from, to, and the third corner."""
    back = np.sort(np.concatenate([f[:, b].astype(np.int64) * n + f[:, a] for a, b in ((0, 1), (1, 2), (2, 0))]))
    out = []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        key = f[:, a].astype(np.int64) * n + f[:, b]
        out.append(f[back[np.searchsorted(back, key).clip(max=len(back) - 1)] != key][:, [a, b, c]])
    return np.concatenate(out).astype(np.int64)


def close_specks(v, f, widest, is_open=None):
    """Close holes up to `widest` across, each with a fan of triangles -> vertices, triangles, how many were closed.

    That is surface nobody saw, so `widest` has to be small. The end of a tube and the rim of a loose sheet stay open (a fan there
    would not face as what is around it does), and so does a hole that somebody looked through (is_open: points -> bool)."""
    n, new_v, new_f = len(v), [], []
    e = _open_edges(n, f)
    e = e[np.bincount(e[:, 0], minlength=n)[e[:, 0]] == 1]
    following = {int(a): (int(b), int(c)) for a, b, c in e}
    while following:
        start, (b, c) = following.popitem()
        loop, inner = [start], [c]
        while b != start and b in following:
            loop.append(b)
            b, c = following.pop(b)
            inner.append(c)
        if b != start or len(loop) < 3:
            continue
        p = v[loop].astype(float)
        q, middle = np.roll(p, -1, 0), p.mean(0)
        if 2 * np.linalg.norm(p - middle, axis=1).max() > widest:
            continue
        fan = np.cross(q - middle, p - middle).sum(0)
        around = np.cross(q - p, v[inner] - p)
        around = (around / np.linalg.norm(around, axis=1).clip(1e-30)[:, None]).mean(0)
        if around @ fan < 0.5 * np.linalg.norm(fan) or not fan.any() or (is_open is not None and is_open(middle)[0]):
            continue
        new_f += [(loop[(i + 1) % len(loop)], loop[i], n + len(new_v)) for i in range(len(loop))]
        new_v.append(middle)
    if new_v:
        v, f = np.concatenate([v, np.array(new_v, v.dtype)]), np.concatenate([f, np.array(new_f, f.dtype)])
    return v, f, len(new_v)


def simplify(v, f, triangles):
    if len(f) > triangles:
        import fast_simplification

        v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int32), target_count=int(triangles))
    a, b, c = (v[f[:, k]] for k in range(3))
    f = f[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 0]  # no triangle without area: physics engines refuse them
    return v, f


def write_glb(path, v, f, rgb, name='collision'):
    """v in metres, y up; rgb 0..1 as in the pictures (sRGB)."""
    v, idx = v.astype('<f4'), f.astype('<u4').ravel()
    n = np.zeros_like(v)
    a, b, c = (v[f[:, k]] for k in range(3))
    face = np.cross(b - a, c - a)
    for k in range(3):
        np.add.at(n, f[:, k], face)
    n = n.astype(np.float64)
    size = np.linalg.norm(n, axis=1)
    n[size == 0], size[size == 0] = (0, 1, 0), 1
    n = (n / size[:, None]).astype('<f4')
    rgb = np.clip(rgb, 0, 1)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    col = np.c_[np.round(linear * 65535), np.full(len(v), 65535)].astype('<u2')
    parts = [v.tobytes(), n.tobytes(), col.tobytes(), idx.tobytes()]
    offs = np.r_[0, np.cumsum([len(p) for p in parts])]
    acc = [
        {'bufferView': 0, 'componentType': 5126, 'count': len(v), 'type': 'VEC3', 'min': v.min(0).tolist(), 'max': v.max(0).tolist()},
        {'bufferView': 1, 'componentType': 5126, 'count': len(v), 'type': 'VEC3'},
        {'bufferView': 2, 'componentType': 5123, 'normalized': True, 'count': len(v), 'type': 'VEC4'},
        {'bufferView': 3, 'componentType': 5125, 'count': len(idx), 'type': 'SCALAR'},
    ]
    doc = {
        'asset': {'version': '2.0', 'generator': 'SensorLoom'},
        'scene': 0,
        'scenes': [{'nodes': [0]}],
        'nodes': [{'mesh': 0, 'name': name}],
        'meshes': [{'name': name, 'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1, 'COLOR_0': 2}, 'indices': 3, 'material': 0}]}],
        'materials': [{'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 1.0}, 'doubleSided': True}],
        'accessors': acc,
        'bufferViews': [
            {'buffer': 0, 'byteOffset': int(o), 'byteLength': len(p), 'target': 34963 if k == 3 else 34962} for k, (o, p) in enumerate(zip(offs, parts))
        ],
        'buffers': [{'byteLength': int(offs[-1])}],
    }
    text = json.dumps(doc, separators=(',', ':')).encode()
    text += b' ' * (-len(text) % 4)
    with open(path, 'wb') as out:
        out.write(struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(text) + 8 + int(offs[-1])))
        out.write(struct.pack('<I4s', len(text), b'JSON') + text)
        out.write(struct.pack('<I4s', int(offs[-1]), b'BIN\0'))
        for p in parts:
            out.write(p)
