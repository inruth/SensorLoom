"""A surface from depth pictures: merge them in a grid of cells, take the surface out, simplify it, write .glb."""

import json
import struct

import numpy as np
import torch

TRUNC = 4.0  # cells on each side of a surface that a depth picture speaks about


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

    def add(self, depth, V, K, far):
        """depth H x W, 0 where unknown; V world->camera 4 x 4, K 3 x 3."""
        H, W = depth.shape
        trunc = TRUNC * self.cell
        axis = [torch.arange(n, device=self.device, dtype=torch.float32) * self.cell + float(o) for n, o in zip(self.shape, self.lo)]
        rows = max(1, 4_000_000 // (self.shape[1] * self.shape[2]))
        y, z = torch.meshgrid(axis[1], axis[2], indexing='ij')
        base = y[..., None] * V[:3, 1] + z[..., None] * V[:3, 2] + V[:3, 3]
        for a in range(0, self.shape[0], rows):
            p = base[None] + axis[0][a : a + rows, None, None, None] * V[:3, 0]
            d = p[..., 2]
            q = d.clamp_min(1e-6)
            u, v = (K[0, 0] * p[..., 0] / q + K[0, 2]).floor(), (K[1, 1] * p[..., 1] / q + K[1, 2]).floor()
            ok = (d > 1e-3) & (d < far) & (u >= 0) & (v >= 0) & (u < W) & (v < H)
            seen = torch.zeros_like(d)
            seen[ok] = depth[v[ok].long(), u[ok].long()]
            s = (seen - d) / trunc
            ok = (seen > 0) & (s > -1)
            w0 = self.weight[a : a + rows].float()
            # the further behind the surface, the less is known: near an edge that is open air again, not solid
            w = ok * (1 + s).clamp(0.02, 1.0) * (self.cell * 40 / q).clamp(0.05, 1.0)  # what is close is measured better
            s0 = self.sdf[a : a + rows].float()
            self.sdf[a : a + rows] = torch.where(ok, (s0 * w0 + s.clamp(max=1.0) * w) / (w0 + w).clamp_min(1e-6), s0).half()
            self.weight[a : a + rows] = (w0 + w).half()

    def surface(self, least=0.1):
        """-> vertices, triangles (counter-clockwise from the outside)."""
        from skimage.measure import marching_cubes

        known = (self.weight >= least).cpu().numpy()
        sdf = self.sdf.float().cpu().numpy()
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


def strays(centres):
    """Cameras COLMAP put far away from all others (bool each): one is enough to stretch the grid."""
    away = np.linalg.norm(centres - np.median(centres, axis=0), axis=1)
    return away > 10 * max(np.median(away), 1e-9)


def largest_parts(v, f, share=0.002):
    """Without loose bits: parts with fewer than `share` of the largest part's triangles."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    e = np.concatenate([f[:, :2], f[:, 1:]])
    _, part = connected_components(coo_matrix((np.ones(len(e), bool), (e[:, 0], e[:, 1])), shape=(len(v), len(v))), directed=False)
    count = np.bincount(part[f[:, 0]])
    f = f[count[part[f[:, 0]]] >= share * count.max()]
    used, new = np.unique(f, return_inverse=True)
    return v[used], new.reshape(-1, 3)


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
