"""Splats in PlayCanvas' compressed web format SOG: .ply in, one .sog file out, and back again.

Written from https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/ (version 3) and sog-v2/ : a zip of lossless WebP
pictures, one pixel per Gaussian, and a meta.json that says how to read their bytes. Large splats are read from the
.ply in pieces; only the spherical harmonics are too big to be held as they are, and are never in memory all at once.
"""

import io
import json
import os
import shutil
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import loom
import numpy as np
import torch
from PIL import Image

COEFFS = {0: 0, 1: 3, 2: 8, 3: 15}  # SH coefficients per colour channel, without the first
PALETTE = 65536  # most entries of the SH palette
ROW = 64  # palette entries in a row of its picture
FULL = 204  # the byte of opacity 1 in version 3
FLAT = -20.0  # log scale that stands for no thickness at all
KEPT = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])  # version 2: what is stored when w, x, y or z is left out
CHUNK = 1 << 18
SPARE = 1e9  # bytes of the disk that stay free, or ten times the file if that is less
MOST = 1 << 26  # Gaussians (or pixels of one picture) that are read from a .sog: a small file can claim to hold any number
SCALE_POWER = 0.5


@dataclass
class Splat:
    """Gaussians as in a 3DGS .ply: quaternions w x y z of any length, log scales, opacity before the sigmoid."""

    xyz: np.ndarray
    quat: np.ndarray
    scale: np.ndarray
    opacity: np.ndarray
    dc: np.ndarray
    rest: Callable | None = None  # row numbers -> n x 3 * COEFFS[degree], all of red first, then green, then blue
    degree: int = 0
    dropped: int = 0  # had values that are not finite
    antialiased: bool = False  # trained with Mip-Splatting's filter, and to be drawn with it


def open_ply(path):
    """The PlyData of a splat from anywhere; ends the step with one plain line when it is not one."""
    from plyfile import PlyData, PlyParseError

    name = os.path.basename(str(path))
    try:
        ply = PlyData.read(str(path))
    except (PlyParseError, KeyError, ValueError, IndexError, OverflowError):  # a broken header shows in many ways
        raise SystemExit(f'{name}: not a .ply file, or a damaged one') from None
    if 'vertex' not in ply:
        raise SystemExit(f'{name}: there are no Gaussians in this .ply')
    v = ply['vertex'].data
    if 'packed_position' in (v.dtype.names or ()):
        raise SystemExit(f'{name}: a compressed .ply, which cannot be read here. Open it in SuperSplat and export it as a normal .ply')
    kinds = {k: v.dtype[k].kind for k in v.dtype.names or ()}
    lacks = lambda *names: any(kinds.get(k) not in ('f', 'i', 'u') for k in names)
    if lacks('x', 'y', 'z') or not len(v):
        raise SystemExit(f'{name}: there are no Gaussians in this .ply')
    if lacks('opacity', *(f'rot_{i}' for i in range(4)), *(f'scale_{i}' for i in range(3))):
        raise SystemExit(f'{name}: not a splat: it has no rotations, sizes and opacities. It may be a point cloud or a mesh')
    if lacks(*(f'f_dc_{i}' for i in range(3))):
        raise SystemExit(f'{name}: its Gaussians have no colours (f_dc)')
    return ply


def read_ply(path, degree=3):
    """The splat with at most `degree` bands of SH; bands that are zero everywhere are left out."""
    ply = open_ply(path)
    v = ply['vertex'].data
    notes = [''.join(c.lower().split()) for c in (*ply.comments, *ply['vertex'].comments)]
    have = sum(n.startswith('f_rest_') for n in v.dtype.names)
    stored = {3 * c: d for d, c in COEFFS.items()}
    if have not in stored:
        raise ValueError(f'{path}: {have} f_rest values per Gaussian; 0, 9, 24 or 45 expected')
    degree = max(0, min(int(degree), stored[have]))
    names = [f'f_rest_{ch * have // 3 + i}' for ch in range(3) for i in range(COEFFS[degree])]
    base = ['x', 'y', 'z', *(f'rot_{i}' for i in range(4)), *(f'scale_{i}' for i in range(3)), 'opacity', *(f'f_dc_{i}' for i in range(3))]

    def columns(rows, names):
        out = np.empty((len(rows), len(names)), np.float32)
        for i, n in enumerate(names):
            out[:, i] = rows[n]
        return out

    kept, tables, largest = [], [], np.zeros(len(names), np.float32)
    for a in loom.track(range(0, len(v), CHUNK), label='parts'):
        rows = np.array(v[a : a + CHUNK])
        t, sh = columns(rows, base), columns(rows, names)
        # some programs write fully opaque, fully transparent and flat as infinities
        t[:, 10] = np.clip(t[:, 10], -100, 100)
        t[:, 7:10][np.isneginf(t[:, 7:10])] = FLAT
        ok = np.isfinite(t).all(1) & np.isfinite(sh).all(1)
        kept.append(a + np.flatnonzero(ok))
        tables.append(t[ok])
        if names and ok.any():
            largest = np.maximum(largest, np.abs(sh[ok]).max(0))
    kept = np.concatenate(kept) if kept else np.zeros(0, int)
    if not len(kept):
        raise ValueError(f'{path}: no Gaussian with finite values')
    t = np.concatenate(tables)
    del tables
    full = COEFFS[degree]
    while degree and not largest.reshape(3, full)[:, COEFFS[degree - 1] : COEFFS[degree]].any():
        degree -= 1
    names = [names[ch * full + i] for ch in range(3) for i in range(COEFFS[degree])]
    rest = (lambda rows: columns(v[kept[rows]], names)) if degree else None
    return Splat(t[:, :3], t[:, 3:7], t[:, 7:10], t[:, 10], t[:, 11:14], rest, degree, len(v) - len(kept), 'splatrendermode:mip' in notes)


def morton_order(xyz):
    """Order along a Z-shaped curve, so that neighbours in the pictures are neighbours in space."""
    lo = xyz.min(0).astype(np.float64)
    size = np.maximum(xyz.max(0) - lo, 1e-30)
    code = np.zeros(len(xyz), np.uint64)
    for axis in range(3):
        c = np.minimum((xyz[:, axis] - lo[axis]) / size[axis] * (1 << 21), (1 << 21) - 1).astype(np.uint64)
        for shift, mask in ((32, 0x1F00000000FFFF), (16, 0x1F0000FF0000FF), (8, 0x100F00F00F00F00F), (4, 0x10C30C30C30C30C3), (2, 0x1249249249249249)):
            c = (c | (c << np.uint64(shift))) & np.uint64(mask)
        code |= c << np.uint64(axis)
    return np.argsort(code, kind='stable')


def codebook(values, power=0.0, size=256, iters=100, sample=4_000_000):
    """`size` ascending numbers that stand for `values` with little squared error (1-D k-means); an error counts exp(power * value)."""
    x = np.asarray(values, np.float32).ravel()
    ends = x.min(), x.max()
    if len(x) > sample:
        x = np.r_[np.random.default_rng(0).choice(x, sample), ends]
    x = np.sort(x).astype(np.float64)
    distinct = x[np.r_[True, np.diff(x) > 0]]
    if len(distinct) <= size:
        return np.r_[distinct, np.full(size - len(distinct), distinct[-1])].astype(np.float32)
    # start as dense as the cube root of the density of the values, which is best for many small steps
    q = x[np.linspace(0, len(x) - 1, 16 * size + 1).astype(int)]
    weigh = lambda v: np.exp(np.maximum(power * (v - x[-1]), -100))
    share = np.r_[0, np.cumsum(np.diff(q) ** (2 / 3) * weigh(q[1:]) ** (1 / 3))]
    c = np.interp((np.arange(size) + 0.5) / size * share[-1], share, q)
    w = weigh(x)
    weight, total = np.r_[0, np.cumsum(w)], np.r_[0, np.cumsum(w * x)]
    for _ in range(iters):
        cut = np.r_[0, np.searchsorted(x, (c[1:] + c[:-1]) / 2), len(x)]
        n = np.diff(weight[cut])
        c = np.sort(np.where(n > 0, np.diff(total[cut]) / np.maximum(n, 1e-300), c))
    return c.astype(np.float32)


def nearest(values, book):
    return np.searchsorted((book[1:] + book[:-1]) / 2, values).astype(np.uint8)


class Palette:
    """k-means for tens of thousands of centres: these are grouped too, and a point looks only into the groups near it."""

    def __init__(self, x, weight, k, iters=6, probes=6):
        """x: n x d on the device to work on, n >= k; weight: n, how much each row matters."""
        self.probes = probes
        pick = torch.Generator().manual_seed(0)
        self.centres = x[torch.randperm(len(x), generator=pick)[:k].to(x.device)].clone()
        self.groups = self.centres[torch.randperm(k, generator=pick)[: max(1, round(k**0.5))].to(x.device)].clone()
        self._group(8)
        size = (x * x).sum(1)
        for _ in loom.track(range(iters), label='rounds'):
            label, score = self.assign(x)
            count = torch.bincount(label, weight, minlength=k)
            total = torch.zeros_like(self.centres).index_add_(0, label, x * weight[:, None])
            self.centres = torch.where(count[:, None] > 0, total / count.clamp_min(1e-20)[:, None], self.centres)
            unused = torch.nonzero(count == 0)[:, 0]
            if len(unused):  # to the points that are served worst
                self.centres[unused] = x[torch.topk(weight * (size - 2 * score), len(unused)).indices]
            self._group(2)

    def _group(self, iters):
        for i in range(iters + 1):
            label = torch.cat([self._scores(c, self.groups).argmax(1) for c in self.centres.split(8192)])
            count = torch.bincount(label, minlength=len(self.groups))
            if i < iters:
                total = torch.zeros_like(self.groups).index_add_(0, label, self.centres)
                self.groups = torch.where(count[:, None] > 0, total / count.clamp_min(1)[:, None], self.groups)
        self.members = torch.argsort(label, stable=True).split(count.tolist())

    @staticmethod
    def _scores(x, centres):
        """Largest for the nearest centre: (|x|^2 - distance^2) / 2."""
        return torch.addmm((centres * centres).sum(1)[None], x, centres.T, beta=-0.5)

    def assign(self, x):
        """Number of the nearest centre for every row of x, and its score."""
        out = [self._assign(part) for part in x.split(CHUNK)]
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    def _assign(self, x):
        probes = min(self.probes, len(self.groups))
        near = torch.cat([self._scores(p, self.groups).topk(probes, 1).indices for p in x.split(65536)]).ravel()
        points = torch.argsort(near, stable=True).div(probes, rounding_mode='floor')
        points = points.split(torch.bincount(near, minlength=len(self.groups)).tolist())
        best, label = torch.full((len(x),), -torch.inf, device=x.device), torch.zeros(len(x), dtype=torch.long, device=x.device)
        for here, members in zip(points, self.members):
            if not len(members):
                continue
            for here in here.split(max(1, (1 << 25) // len(members))):  # a group can be large: near zero, usually
                score, j = self._scores(x[here], self.centres[members]).max(1)
                better = score > best[here]
                best[here] = torch.where(better, score, best[here])
                label[here] = torch.where(better, members[j], label[here])
        return label, best


def sh_palette(rest, weight, device, most=PALETTE):
    """Palette (k x d) and the entry of each of the n Gaussians. `rest`: row numbers -> values; weight: n, how much each matters."""
    n = len(weight)
    k = min(most, 1 << (n.bit_length() - 1))
    rows = np.arange(n)
    if n > 16 * k:
        rows = np.sort(np.random.default_rng(0).choice(n, 16 * k, replace=False))
    parts = [torch.from_numpy(rest(rows[a : a + CHUNK])) for a in range(0, len(rows), CHUNK)]
    x = torch.empty(len(rows), parts[0].shape[1], device=device)
    a = 0
    while parts:
        p = parts.pop(0)
        x[a : a + len(p)] = p
        a += len(p)
    pal = Palette(x, torch.from_numpy(weight[rows]).to(device), k)
    pal.probes *= 2  # the last time, look further
    del x
    labels = np.empty(n, np.int64)
    for a in loom.track(range(0, n, CHUNK), label='parts'):
        b = min(n, a + CHUNK)
        labels[a:b] = pal.assign(torch.from_numpy(rest(np.arange(a, b))).to(device))[0].cpu().numpy()
    # entries that are alike next to each other: smaller pictures
    order = torch.cat(pal.members).cpu().numpy()
    place = np.empty(k, np.int64)
    place[order] = np.arange(k)
    return pal.centres.cpu().numpy()[order], place[labels]


def _webp(pixels):
    f = io.BytesIO()
    Image.fromarray(pixels).save(f, 'WEBP', lossless=True, exact=True, quality=75, method=4)  # exact: keep colours where alpha is 0
    return f.getvalue()


def _quats(q, version):
    q = q.astype(np.float64)
    q[~q.any(1)] = 1, 0, 0, 0
    q /= np.abs(q).max(1, keepdims=True)  # so that the squares neither vanish nor overflow
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    if version == 2:  # the three smaller components of w x y z; which one is left out goes into alpha
        row, largest = np.arange(len(q)), np.abs(q).argmax(1)
        q *= np.where(q[row, largest] < 0, -1, 1)[:, None]
        three = np.take_along_axis(q, KEPT[largest], 1)
        return np.c_[np.clip(np.round((three / np.sqrt(2) + 0.5) * 255), 0, 255), 252 + largest]
    # half the turning angle over 90 degrees, along the axis; w >= 0
    q *= np.where(q[:, :1] < 0, -1, 1)
    size = np.linalg.norm(q[:, 1:], axis=1)
    q = q[:, 1:] * (np.arctan2(size, q[:, 0]) / np.maximum(size, 1e-300) / (np.pi / 2))[:, None]
    return np.clip(np.round(q * 127 + 128), 0, 255)


def _read_quats(b, version):
    if version == 2:
        three = (b[:, :3] / 255 - 0.5) * np.sqrt(2)
        q = np.empty((len(b), 4))
        largest = b[:, 3].astype(int) - 252
        np.put_along_axis(q, KEPT[largest], three, 1)
        q[np.arange(len(b)), largest] = np.sqrt(np.maximum(0, 1 - (three**2).sum(1)))
        return q.astype(np.float32)
    r = (b[:, :3] - 128.0) / 127
    size = np.linalg.norm(r, axis=1)
    return np.c_[np.cos(size * np.pi / 2), r * (np.sin(size * np.pi / 2) / np.maximum(size, 1e-300))[:, None]].astype(np.float32)


def write_sog(path, splat, device='cpu', version=2):
    """Writes `path`, whole or not at all."""
    if version not in (2, 3):
        raise ValueError(f'SOG version {version}: 2 or 3 expected')
    n = len(splat.xyz)
    order = morton_order(splat.xyz)
    width = int(np.ceil(np.sqrt(n) / 4)) * 4
    height = int(np.ceil(n / width / 4)) * 4
    if width > 16383:
        raise ValueError(f'{n:,} Gaussians do not fit in one .sog')

    def picture(values, w=width, h=height):
        out = np.zeros((h * w, values.shape[1]), np.uint8)
        out[: len(values)] = values
        return out.reshape(h, w, -1)

    pictures = {}
    p = splat.xyz.astype(np.float64)
    p = np.sign(p) * np.log1p(np.abs(p))
    lo, hi = p.min(0), p.max(0)
    q = np.round((p[order] - lo) / np.where(hi > lo, hi - lo, 1) * 65535).astype(np.uint16)
    pictures['means_l.webp'], pictures['means_u.webp'] = picture(q & 255), picture(q >> 8)
    del p, q

    pictures['quats.webp'] = picture(_quats(splat.quat[order], version))

    # on the logarithms an error is the same share of any size; it shows more on large Gaussians
    scales, colours = codebook(splat.scale, SCALE_POWER), codebook(splat.dc)
    pictures['scales.webp'] = picture(nearest(splat.scale[order], scales))
    alpha = np.exp(-np.logaddexp(0, -splat.opacity[order].astype(np.float64)))  # the sigmoid
    alpha = alpha * 255 if version == 2 else np.sqrt(alpha) * FULL
    pictures['sh0.webp'] = picture(np.c_[nearest(splat.dc[order], colours), np.round(alpha).astype(np.uint8)])

    numbers = lambda book: [float(f'{x:.9g}') for x in book]
    meta = {
        'version': version,
        'asset': {'generator': 'Sensorloom'},
        'count': n,
        **({'model': 'antialiased'} if splat.antialiased else {}),
        'means': {'mins': lo.tolist(), 'maxs': hi.tolist(), 'files': ['means_l.webp', 'means_u.webp']},
        'scales': {'codebook': numbers(scales), 'files': ['scales.webp']},
        'quats': {'files': ['quats.webp']},
        'sh0': {'codebook': numbers(colours), 'files': ['sh0.webp']},
    }
    if splat.degree:
        c = COEFFS[splat.degree]
        weight = np.exp(-np.logaddexp(0, -splat.opacity.astype(np.float64))) + 1e-6  # what is hardly seen matters less
        palette, labels = sh_palette(splat.rest, weight.astype(np.float32), device)
        book = codebook(palette)
        entries = nearest(palette, book).reshape(-1, 3, c).transpose(0, 2, 1).reshape(-1, 3)
        pictures['shN_centroids.webp'] = picture(entries, ROW * c, -(-len(palette) // ROW))
        labels = labels[order]
        pictures['shN_labels.webp'] = picture(np.stack([labels & 255, labels >> 8 & 255, labels >> 16], 1))
        meta['shN'] = {'count': len(palette), 'bands': splat.degree, 'codebook': numbers(book), 'files': ['shN_centroids.webp', 'shN_labels.webp']}

    part = f'{path}.part'
    try:
        # stored, not deflated: WebP does not get smaller, and browsers can use it as it is
        with zipfile.ZipFile(part, 'w', zipfile.ZIP_STORED) as z, ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
            z.writestr('meta.json', json.dumps(meta, separators=(',', ':'), allow_nan=False))
            for name, data in zip(pictures, loom.track(pool.map(_webp, pictures.values()), len(pictures), 'pictures')):
                z.writestr(name, data)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return meta


def _bad(path, why):
    return ValueError(f'{os.path.basename(path)}: {why}')


def _members(z, path):
    """name -> bytes of a member. Nothing is unpacked to the disk, and nothing larger than it can sensibly be."""

    def read(name, most):
        try:
            info = z.getinfo(name)
        except KeyError:
            raise _bad(path, f'{name} is missing in it, so the file is not complete') from None
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise _bad(path, 'it is damaged or packed in an unknown way')
        if info.flag_bits & 1:
            raise _bad(path, 'it is locked with a password')
        if info.file_size > most:
            raise _bad(path, f'{name} in it is far too large ({info.file_size / 1e6:,.0f} MB)')
        return z.read(info)

    return read


def open_sog(path):
    """(Splat, meta) of a .sog of version 2 or 3, in the order of the file and with the values a .ply has. The file may come
    from anywhere: ValueError, worded for the user, when it cannot be read."""
    path = str(path)
    try:
        with zipfile.ZipFile(path) as z:
            return _open_sog(z, path)
    except zipfile.BadZipFile:
        raise _bad(path, 'not a .sog file, or a damaged one (it should be a zip archive)') from None
    except (KeyError, TypeError, IndexError, AttributeError, OverflowError):  # a field that is missing or of another kind
        raise _bad(path, 'the description in it (meta.json) is not as the .sog format asks for') from None
    except (EOFError, zlib.error, NotImplementedError, RuntimeError):
        raise _bad(path, 'it is damaged or packed in an unknown way') from None


def _open_sog(z, path):
    read = _members(z, path)
    if 'meta.json' not in z.namelist():
        raise _bad(path, 'not a .sog file: there is no meta.json in it')
    try:
        meta = json.loads(read('meta.json', 1 << 22))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
        raise _bad(path, 'the description in it (meta.json) cannot be read') from None
    version = meta.get('version')
    if version not in (2, 3):
        what = 'an early .sog without a version number' if version is None else f'.sog version {str(version)[:20]}'
        raise _bad(path, f'{what}; versions 2 and 3 can be read. Open it in SuperSplat and export it again')
    n = meta['count']
    if type(n) is not int or n < 1:
        raise _bad(path, 'there are no Gaussians in it')
    if n > MOST:
        raise _bad(path, f'it claims to hold {n:,} Gaussians; at most {MOST:,} can be read')
    if n > 100_000 + os.path.getsize(path):  # real ones take 10 bytes and more for each
        raise _bad(path, f'it claims to hold {n:,} Gaussians, far more than fit in a file of its size')

    def image(key, i=0, need=0):
        name = meta[key]['files'][i]
        data = read(name, 1 << 30)
        try:
            with Image.open(io.BytesIO(data), formats=['WEBP']) as im:
                w, h = im.size
                if w * h > MOST:
                    raise _bad(path, f'the picture {name} in it is far too large ({w} x {h})')
                if w * h < need:
                    raise _bad(path, f'the picture {name} in it is too small for {need:,} values')
                return np.array(im.convert('RGBA'))
        except (OSError, SyntaxError, Image.DecompressionBombError):
            raise _bad(path, f'the picture {name} in it is damaged') from None

    def numbers(values, size):
        try:
            out = np.array(values, np.float64)
        except ValueError:  # words, or lists in lists
            out = np.zeros(0)
        if out.shape != (size,) or not np.isfinite(out).all() or np.abs(out).max() > 1e30:
            raise _bad(path, 'the tables in its meta.json are not as the .sog format asks for')
        return out

    flat = lambda key, i=0: image(key, i, n).reshape(-1, 4)[:n]
    book = lambda key: numbers(meta[key]['codebook'], 256).astype(np.float32)
    lo, hi = numbers(meta['means']['mins'], 3), numbers(meta['means']['maxs'], 3)
    if max(np.abs(lo).max(), np.abs(hi).max()) > 80:  # e^80: near the end of what a .ply can say
        raise _bad(path, 'the places of its Gaussians are out of all bounds')
    q = flat('means')[:, :3] + 256.0 * flat('means', 1)[:, :3]
    p = lo + (hi - lo) * q / 65535
    xyz = (np.sign(p) * np.expm1(np.abs(p))).astype(np.float32)
    del p, q
    turns = flat('quats')
    if version == 2 and turns[:, 3].min() < 252:
        raise _bad(path, 'the picture of the rotations in it is damaged')
    quat = _read_quats(turns, version)
    sh0 = flat('sh0')
    alpha = sh0[:, 3] / 255 if version == 2 else (sh0[:, 3] / FULL) ** 2
    over = int((alpha > 1).sum())
    alpha = np.clip(alpha, 1e-6, 1 - 1e-6)  # a .ply holds the value before the sigmoid, which is infinite at 0 and 1
    opacity = np.log(alpha / (1 - alpha)).astype(np.float32)
    rest, degree = None, 0
    if 'shN' in meta:
        bands, k = meta['shN']['bands'], meta['shN']['count']
        if type(bands) is not int or type(k) is not int or not 1 <= bands <= version + 1 or not 1 <= k <= 1 << 24:
            raise _bad(path, 'the description of its view-dependent colours is not as the .sog format asks for')
        c, degree = (bands + 1) ** 2 - 1, min(bands, 3)
        entries = image('shN')
        if entries.shape[1] != ROW * c or entries.shape[0] * ROW < k:
            raise _bad(path, 'the picture of its view-dependent colours has the wrong size')
        label = flat('shN', 1).astype(np.int64)
        label = label[:, 0] + (label[:, 1] << 8) + (label[:, 2] << 16)
        if label.max() >= k:
            raise _bad(path, 'the pictures of its view-dependent colours do not belong together')
        # a .ply has at most 3 bands: a fourth one, which version 3 allows, is left out
        entries = entries.reshape(-1, c, 4)[:k, : COEFFS[degree], :3].transpose(0, 2, 1).reshape(k, -1)
        values = book('shN')
        rest = lambda rows: values[entries[label[rows]]]
    scale, dc = book('scales')[flat('scales')[:, :3]], book('sh0')[sh0[:, :3]]
    if over:
        loom.warn(f'{over:,} Gaussians are more than opaque, which a .ply cannot say: they are opaque now')
    if 'shN' in meta and meta['shN']['bands'] > 3:
        loom.warn('the finest view-dependent colours (band 4) do not fit in a .ply and were left out')
    return Splat(xyz, quat, scale, opacity, dc, rest, degree, antialiased=meta.get('model') == 'antialiased'), meta


def read_sog(path):
    """What a viewer gets from a file: as open_sog, but with the opacity itself (0 to 1) and `rest` as an array (n x 0 without SH).
    For tests; all in memory."""
    splat, meta = open_sog(path)
    n = len(splat.xyz)
    splat.rest = splat.rest(np.arange(n)) if splat.degree else np.zeros((n, 0), np.float32)
    a = 1 / (1 + np.exp(-splat.opacity.astype(np.float64)))
    splat.opacity = np.where(a < 2e-6, 0, np.where(a > 1 - 2e-6, 1, a)).astype(np.float32)
    return splat, meta


def write_ply(path, splat):
    """A standard 3DGS .ply, whole or not at all: x y z nx ny nz f_dc f_rest opacity scale rot, as many f_rest as the splat has bands."""
    n, d = len(splat.xyz), 3 * COEFFS[splat.degree]
    names = ['x', 'y', 'z', 'nx', 'ny', 'nz', *(f'f_dc_{i}' for i in range(3)), *(f'f_rest_{i}' for i in range(d)), 'opacity']
    names += [*(f'scale_{i}' for i in range(3)), *(f'rot_{i}' for i in range(4))]
    size, free = 4 * n * len(names), shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
    if size + min(SPARE, 10 * size) > free:
        raise ValueError(f'the .ply needs {size / 1e9:.1f} GB, but only {free / 1e9:.1f} GB of the disk are free')
    head = ['ply', 'format binary_little_endian 1.0', *(['comment SplatRenderMode: mip'] if splat.antialiased else []), f'element vertex {n}']
    part = f'{path}.part'
    try:
        with open(part, 'wb') as f:
            f.write('\n'.join([*head, *(f'property float {k}' for k in names), 'end_header', '']).encode())
            for a in loom.track(range(0, n, CHUNK), label='parts'):
                s = slice(a, min(n, a + CHUNK))
                rest = splat.rest(np.arange(s.start, s.stop)) if d else np.zeros((s.stop - s.start, 0))
                rows = [splat.xyz[s], np.zeros((len(rest), 3)), splat.dc[s], rest, splat.opacity[s, None], splat.scale[s], splat.quat[s]]
                f.write(np.concatenate(rows, 1).astype('<f4').tobytes())
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
