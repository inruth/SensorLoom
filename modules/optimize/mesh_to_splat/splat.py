"""mesh_glb -> splat.ply: the surface of a mesh, covered with flat opaque Gaussians in its colours.

1. read the triangles (lib/loom_glb.py), 2. halve the longest edges until there are as many pieces as Gaussians are wanted,
3. one Gaussian per piece, stretched as the piece is, coloured by what lies under it.
"""

import os

import loom
import loom_sog
import numpy as np
from loom_glb import GlbError, linear_to_srgb, read_glb, srgb_to_linear

E = os.environ
C0 = 0.28209479177387814
WIDE = 2.1  # times the spread of the piece itself: neighbours overlap enough to leave no holes, edges stay sharp
THIN = 0.02  # thickness, in the size of a typical piece
UNEVEN = 16  # times the mean size: a larger piece would be a blur
SOLID = 1 - 1e-4
MOST = 20_000_000


def split(corners, n):
    """Pieces of the triangles (m x 3 x 3, m <= n): their triangle, and their corners as shares of its corners (n x 3 x 3).
    The longest edge is always halved next, so pieces are neither long and thin nor of very different sizes."""
    tri, share = np.arange(len(corners)), np.tile(np.eye(3, dtype=np.float32), (len(corners), 1, 1))

    def longest(tri, share):
        p = share @ corners[tri]
        d = np.stack([np.linalg.norm(p[:, (k + 1) % 3] - p[:, k], axis=1) for k in range(3)], 1)
        k = d.argmax(1)
        return k, d[np.arange(len(d)), k]

    edge, size = longest(tri, share)
    limit = size.max()
    while len(tri) < n:
        limit *= 0.8
        go = np.flatnonzero(size > limit)
        if not len(go):
            limit = min(limit, size.max())
            continue
        if len(go) > n - len(tri):
            go = go[np.argpartition(-size[go], n - len(tri) - 1)[: n - len(tri)]]
        a, b = edge[go], (edge[go] + 1) % 3
        row, old = np.arange(len(go)), share[go]
        middle = (old[row, a] + old[row, b]) / 2
        one, two = old.copy(), old
        one[row, b], two[row, a] = middle, middle
        new_tri = np.r_[tri[go], tri[go]]
        new_share = np.concatenate([one, two])
        new_edge, new_size = longest(new_tri, new_share)
        share[go], edge[go], size[go] = one, new_edge[: len(go)], new_size[: len(go)]
        tri, share = np.r_[tri, tri[go]], np.concatenate([share, two])
        edge, size = np.r_[edge, new_edge[len(go) :]], np.r_[size, new_size[len(go) :]]
        loom.progress(len(tri), n, 'Gaussians')
    return tri, share


def scatter(corners, area, n):
    """For more triangles than Gaussians: n places at equal steps of area along a path through neighbouring triangles."""
    order = loom_sog.morton_order(corners.mean(1))
    end = np.cumsum(area[order])
    tri = order[np.minimum(np.searchsorted(end, (np.arange(n) + 0.5) * end[-1] / n), len(order) - 1)]
    a, b = np.modf(np.arange(1, n + 1)[:, None] * [0.7548776662466927, 0.5698402909980532])[0].T  # even in a square, folded onto the triangle
    fold = a + b > 1
    a, b = np.where(fold, 1 - a, a), np.where(fold, 1 - b, b)
    return tri, np.stack([1 - a - b, a, b], 1)


class Texture:
    """Colours of a picture, linear, each the mean over about as many of its pixels as a Gaussian covers.
    Inside, colours are times their alpha: what is see-through has no say in the colour of a mean."""

    def __init__(self, pixels, wrap):
        self.levels, self.wrap = [pixels], wrap

    @staticmethod
    def _linear(c):
        c = c.astype(np.float32) / 255
        c[..., :3] = srgb_to_linear(c[..., :3]) * c[..., 3:]
        return c

    def _level(self, k):
        while len(self.levels) <= k and max(self.levels[-1].shape[:2]) > 1:
            c = self.levels[-1]
            c = np.pad(c, ((0, c.shape[0] % 2), (0, c.shape[1] % 2), (0, 0)), 'edge')
            c = self._linear(c) if c.dtype == np.uint8 else c
            self.levels.append((c[::2, ::2] + c[1::2, ::2] + c[::2, 1::2] + c[1::2, 1::2]) / 4)
        return self.levels[min(k, len(self.levels) - 1)]

    def _place(self, i, n, wrap):
        if wrap == 33071:  # the edge goes on
            return np.clip(i, 0, n - 1)
        if wrap == 33648:  # mirrored
            i = i % (2 * n)
            return np.where(i < n, i, 2 * n - 1 - i)
        return i % n

    def __call__(self, uv, pixels):
        """pixels: how many each Gaussian covers."""
        out = np.empty((len(uv), 4), np.float32)
        level = np.clip(np.round(np.log2(np.maximum(pixels, 1)) / 2), 0, 16).astype(int)
        for k in np.unique(level):
            c, here = self._level(k), np.flatnonzero(level == k)
            h, w, _ = c.shape
            x, y = uv[here, 0] * w - 0.5, uv[here, 1] * h - 0.5
            i, j = np.floor(x).astype(int), np.floor(y).astype(int)
            fx, fy = (x - i)[:, None], (y - j)[:, None]
            total = 0
            for di, dj, much in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
                v = c[self._place(j + dj, h, self.wrap[1]), self._place(i + di, w, self.wrap[0])]
                total = total + much * (self._linear(v) if v.dtype == np.uint8 else v)
            out[here] = total
        out[:, :3] /= np.maximum(out[:, 3:], 1e-6)
        return out


def colours(parts, starts, tri, share, size, area):
    """Linear r g b a of every Gaussian. share: its place in its triangle, size: the area it stands for."""
    out, textures = np.empty((len(tri), 4)), {}
    part_of = np.searchsorted(starts, tri, 'right') - 1
    order = np.argsort(part_of, kind='stable')
    ends = np.searchsorted(part_of[order], np.arange(len(parts) + 1))
    # one texture at a time: they are large
    keys = [(id(p.paint.texture), p.paint.wrap, p.paint.mode == 'OPAQUE') for p in parts]
    for i in sorted(range(len(parts)), key=keys.__getitem__):
        p, key = parts[i], keys[i]
        rows = order[ends[i] : ends[i + 1]]
        if not len(rows):
            continue
        f, s = p.faces[tri[rows] - starts[i]], share[rows]
        c = np.tile(p.paint.factor, (len(rows), 1))
        if p.colour is not None:
            c *= np.einsum('nk,nkc->nc', s, p.colour[f])
        if p.uv is not None and key not in textures:
            pixels = p.paint.texture.pixels(solid=key[2])
            textures = {key: None if pixels is None else Texture(pixels, p.paint.wrap)}
        if p.uv is not None and textures[key]:
            texture, corners = textures[key], p.uv[f]
            pixels = texture.levels[0]
            a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            covered = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) / 2 * pixels.shape[0] * pixels.shape[1]
            c *= texture(np.einsum('nk,nkc->nc', s, corners), covered * size[rows] / area[tri[rows]])
        if p.paint.mode == 'OPAQUE':
            c[:, 3] = 1
        elif p.paint.mode == 'MASK':
            c[:, 3] = c[:, 3] >= p.paint.cutoff
        out[rows] = c
    return out


def quaternions(x, y, z):
    """w x y z of the rotations whose columns are x, y and z."""
    q = np.empty((len(x), 4))
    t = np.stack([x[:, 0] + y[:, 1] + z[:, 2], x[:, 0] - y[:, 1] - z[:, 2], y[:, 1] - x[:, 0] - z[:, 2], z[:, 2] - x[:, 0] - y[:, 1]], 1)
    a, b, c = y[:, 2] - z[:, 1], z[:, 0] - x[:, 2], x[:, 1] - y[:, 0]
    d, e, f = x[:, 1] + y[:, 0], z[:, 0] + x[:, 2], y[:, 2] + z[:, 1]
    rows = (1 + t[:, 0], a, b, c), (a, 1 + t[:, 1], d, e), (b, d, 1 + t[:, 2], f), (c, e, f, 1 + t[:, 3])
    best = t.argmax(1)
    for k in range(4):
        q[best == k] = np.stack(rows[k], 1)[best == k]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def main():
    n, out = int(E['LOOM_P_GAUSSIANS']), os.path.join(E['LOOM_OUT'], 'splat.ply')
    if not 1 <= n <= MOST:
        raise SystemExit(f'gaussians: between 1 and {MOST:,}')
    if os.path.exists(out + '.part'):  # of a run that was killed
        os.remove(out + '.part')
    loom.stage('load')
    parts, notes = read_glb(E['LOOM_IN_MESH'])
    for text in notes:
        loom.warn(text)
    corners = np.concatenate([p.xyz[p.faces] for p in parts])
    starts = np.cumsum([0, *(len(p.faces) for p in parts)])[:-1]
    print(f'{len(corners):,} triangles in {len(parts)} parts')

    loom.stage('cover')
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    good = np.flatnonzero(np.isfinite(area) & (area > 0))
    if not len(good):
        raise SystemExit('all triangles of the mesh are empty: there is no surface to cover')
    whole = area[good].sum()
    typical = np.sqrt(whole / n)
    piece = None
    if len(good) <= n:
        piece, share = split(corners[good], n)
        tri = good[piece]
        # many small triangles can use up the Gaussians and leave next to none for a large one
        if (area[tri] * np.abs(np.linalg.det(share))).max() > UNEVEN * whole / n:
            piece = None
    if piece is not None:
        p, middle = share @ corners[tri], share.mean(1)
        size = area[tri] * np.abs(np.linalg.det(share))
        d = p - p.mean(1, keepdims=True)
        spread = np.einsum('nki,nkj->nij', d, d) / 12  # of a triangle's surface about its middle
        up = normal[tri] / (2 * area[tri, None])
        # the longest and shortest direction in the plane of the piece
        a = d[np.arange(len(d)), np.linalg.norm(d, axis=2).argmax(1)]
        a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-300)
        b = np.cross(up, a)
        aa, ab, bb = (np.einsum('ni,nij,nj->n', u, spread, w) for u, w in ((a, a), (a, b), (b, b)))
        turn = np.arctan2(2 * ab, aa - bb)[:, None] / 2
        x = np.cos(turn) * a + np.sin(turn) * b
        half, root = (aa + bb) / 2, np.hypot((aa - bb) / 2, ab)
        sides = WIDE * np.sqrt(np.maximum(np.stack([half + root, half - root], 1), 0))
        xyz = p.mean(1)
    else:
        print('too many triangles for a piece of its own for each Gaussian: they are spread evenly over the surface')
        tri, middle = scatter(corners[good], area[good], n)
        tri = good[tri]
        xyz, size = np.einsum('nk,nkc->nc', middle, corners[tri]), np.full(n, whole / n)
        up = normal[tri] / (2 * area[tri, None])
        x = corners[tri, 1] - corners[tri, 0]
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sides = np.full((n, 2), 0.7 * typical)
    x -= up * (x * up).sum(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    loom.stage('colour')
    told = len(notes)
    rgba = colours(parts, starts, tri, middle, size, area)
    for text in notes[told:]:  # only now the textures were unpacked
        loom.warn(text)
    keep = rgba[:, 3] > 0.02
    if not keep.any():
        raise SystemExit('the mesh is fully transparent')
    xyz, x, up, sides, rgba = (v[keep] for v in (xyz, x, up, sides, rgba))
    # y up -> y down by half a turn about z, the way back from the collision mesh
    half_turn = np.array([-1.0, -1.0, 1.0])
    x, up = x * half_turn, up * half_turn
    alpha = np.clip(rgba[:, 3], 0, SOLID)
    splat = loom_sog.Splat(
        xyz=(xyz * half_turn).astype(np.float32),
        quat=quaternions(x, np.cross(up, x), up).astype(np.float32),
        scale=np.log(np.maximum(np.c_[sides, np.zeros(len(x))], THIN * typical)).astype(np.float32),
        opacity=np.log(alpha / (1 - alpha)).astype(np.float32),
        dc=((linear_to_srgb(np.clip(rgba[:, :3], 0, 1)) - 0.5) / C0).astype(np.float32),
    )
    loom.stage('write')
    try:
        loom_sog.write_ply(out, splat)
    except ValueError as e:  # the disk is full
        raise SystemExit(str(e)) from None
    loom.metric('gaussians', len(xyz))
    loom.metric('spacing_mm', round(1000 * typical, 1))
    print(f'{len(parts)} parts, {whole:.2f} square units of surface -> {len(xyz):,} Gaussians -> splat')


if __name__ == '__main__':
    try:
        main()
    except GlbError as e:
        raise SystemExit(str(e)) from None
    except MemoryError:
        raise SystemExit('not enough memory for this mesh (MemoryError): make it simpler, its textures smaller, or set fewer gaussians') from None
