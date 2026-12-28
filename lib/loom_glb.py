"""The triangles and colours of a .glb file (glTF 2.0 binary) from any program: what is needed to paint its surface, nothing else.

Written from https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html . Needs numpy and Pillow only. Every size in the
file is checked before it is used: GlbError, worded for the user, for what is broken or cannot be read.
"""

import base64
import io
import json
import os
import struct
from dataclasses import dataclass, field

import numpy as np

TYPES = {5120: 'i1', 5121: 'u1', 5122: '<i2', 5123: '<u2', 5125: '<u4', 5126: '<f4'}
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
COMPRESSED = {'KHR_draco_mesh_compression': 'Draco', 'EXT_meshopt_compression': 'meshopt', 'KHR_meshopt_compression': 'meshopt'}
# a file may demand these: they are understood here, or only change how light plays on the surface
FINE = ('KHR_materials_', 'KHR_texture_transform', 'KHR_mesh_quantization', 'KHR_lights_', 'EXT_texture_webp', 'KHR_texture_basisu', 'KHR_xmp', 'KHR_animation')
LARGEST = 4096  # side of a texture; larger ones are halved, no splat shows more
PIXELS = 1 << 28  # and beyond this a picture is not opened at all
MOST = 30_000_000  # triangles
CORNERS = 60_000_000  # and their corners, all together
PARTS = 200_000  # pieces of meshes, each time one is shown
BLANK = 5_000_000  # length of a list that has no data of its own, only changes to zeros


class GlbError(Exception):
    """The file cannot be used; the text is for the user."""


class Picture:
    """A texture that stays packed until it is needed: a file can hold more of them than fit in memory."""

    def __init__(self, data, note):
        self.data, self.note = data, note
        with self._open() as im:
            if im.width * im.height > PIXELS:
                raise GlbError(f'a texture is far too large ({im.width} x {im.height})')

    def _open(self):
        from PIL import Image

        limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None  # Pillow's own is lower; the size is checked above
        try:
            return Image.open(io.BytesIO(self.data), formats=['PNG', 'JPEG', 'WEBP'])
        finally:
            Image.MAX_IMAGE_PIXELS = limit

    def pixels(self, solid=True):
        """Bytes H x W x 4, at most LARGEST on a side; solid: as if nothing in it were see-through. None, with a note, when it is damaged."""
        try:
            with self._open() as im:
                shrink = -(-max(im.size) // LARGEST)
                im = im.convert('RGB' if solid else 'RGBA')
                if shrink > 1:  # what is see-through must not bleed into its neighbours: weigh by alpha
                    im = im.reduce(shrink) if solid else im.convert('RGBa').reduce(shrink).convert('RGBA')
                return np.array(im.convert('RGBA'))
        except (OSError, SyntaxError, ValueError):
            self.note('a texture could not be opened and was left out')
            return None


@dataclass
class Paint:
    """How a surface is coloured: factor (linear r g b a) x texture (sRGB, its alpha as it is) x vertex colour."""

    factor: np.ndarray = field(default_factory=lambda: np.ones(4))
    texture: Picture | None = None
    wrap: tuple = (10497, 10497)
    turn: np.ndarray | None = None  # 2 x 3, applied to the texture coordinates
    mode: str = 'OPAQUE'
    cutoff: float = 0.5


@dataclass
class Part:
    """Triangles with one paint. Places are in the coordinates of the scene (metres, y up)."""

    xyz: np.ndarray  # n x 3
    faces: np.ndarray  # m x 3
    paint: Paint
    colour: np.ndarray | None = None  # n x 4, linear, 0 to 1
    uv: np.ndarray | None = None  # n x 2


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((np.maximum(c, 0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0.0031308) ** (1 / 2.4) - 0.055)


def _index(i, things):
    if type(i) is not int or not 0 <= i < len(things):
        raise GlbError('the file is damaged: it points to something that is not in it')
    return things[i]


def _length(accessor):
    count = accessor['count']
    if type(count) is not int or not 0 < count <= 3 * MOST:
        raise GlbError('the file is damaged: a list in it has an impossible length')
    if 'bufferView' not in accessor and count > BLANK:
        raise GlbError('a list in the file is far too long for what is in it')
    return count


class _File:
    def __init__(self, path):
        with open(path, 'rb') as f:
            data = f.read()
        if data[:4] != b'glTF':
            if data[:200].lstrip()[:1] == b'{':
                raise GlbError('this is a .gltf text file, whose pictures and shapes are in other files. Export it as one binary file, .glb')
            raise GlbError('not a .glb file')
        if len(data) < 20:
            raise GlbError('the file is cut off')
        version, size = struct.unpack_from('<II', data, 4)
        if version != 2:
            raise GlbError(f'glTF version {version}; only version 2 can be read')
        if size > len(data):
            raise GlbError('the file is cut off')
        chunks, at = {}, 12
        while at + 8 <= size:
            length, kind = struct.unpack_from('<I4s', data, at)
            if at + 8 + length > size:
                raise GlbError('the file is cut off')
            chunks.setdefault(kind, memoryview(data)[at + 8 : at + 8 + length])
            at += 8 + length
        try:
            self.doc = json.loads(bytes(chunks[b'JSON']).decode('utf-8'))
        except (KeyError, ValueError, RecursionError):
            raise GlbError('the file is damaged: its description cannot be read') from None
        self.blob = chunks.get(b'BIN\0', memoryview(b''))
        self.buffers, self.pictures, self.notes = {}, {}, []

    def list(self, key):
        return self.doc.get(key) or []

    def note(self, text):
        if text not in self.notes:
            self.notes.append(text)

    def data_uri(self, uri):
        head, _, body = uri.partition(',')
        if not head.startswith('data:') or not head.endswith(';base64'):
            raise GlbError('a part of the mesh is in another file. Export it as one binary file, .glb, with everything in it')
        return memoryview(base64.b64decode(body))

    def view(self, i):
        v = _index(i, self.list('bufferViews'))
        if any(k in COMPRESSED for k in v.get('extensions') or {}):
            raise _compressed('meshopt')
        b = v['buffer']
        if b not in self.buffers:
            buffer = _index(b, self.list('buffers'))
            self.buffers[b] = self.data_uri(buffer['uri']) if 'uri' in buffer else self.blob
        start, length = v.get('byteOffset', 0), v['byteLength']
        if start < 0 or length < 0 or start + length > len(self.buffers[b]):
            raise GlbError('the file is damaged or cut off: a part of its data is missing')
        return self.buffers[b][start : start + length], v.get('byteStride')

    def _array(self, view, offset, kind, width, count):
        data, stride = self.view(view)
        dtype = np.dtype(TYPES[kind])
        stride = stride or dtype.itemsize * width
        if count < 1 or offset < 0 or stride < dtype.itemsize * width or offset + stride * (count - 1) + dtype.itemsize * width > len(data):
            raise GlbError('the file is damaged: a list in it is longer than its data')
        return np.ndarray((count, width), dtype, data, offset, (stride, dtype.itemsize))

    def accessor(self, i, scale=True, rows=None):
        """Values of accessor i, count x width, or only of some rows; whole numbers that stand for 0 to 1 as such when `scale`."""
        a = _index(i, self.list('accessors'))
        kind, width, count = a['componentType'], WIDTH[a['type']], _length(a)
        if 'bufferView' in a:
            out = self._array(a['bufferView'], a.get('byteOffset', 0), kind, width, count)
        elif 'sparse' in a:
            out = np.zeros((count, width), TYPES[kind])
        else:
            raise GlbError('the file is damaged: a list in it has no data')
        if 'sparse' in a:
            s, out = a['sparse'], out.copy()
            changed = self._array(s['indices']['bufferView'], s['indices'].get('byteOffset', 0), s['indices']['componentType'], 1, s['count'])[:, 0]
            if changed.max() >= count:
                raise GlbError('the file is damaged: a list in it is longer than its data')
            out[changed] = self._array(s['values']['bufferView'], s['values'].get('byteOffset', 0), kind, width, s['count'])
        if rows is not None:
            if rows[-1] >= count:  # they are in order
                raise GlbError('the file is damaged: its colours do not fit its corners')
            out = out[rows]
        if scale and a.get('normalized') and kind != 5126:
            return np.maximum(out / float(np.iinfo(out.dtype).max), -1)
        return out

    def picture(self, texture):
        """The Picture of a texture, or None with a note when it is of a kind that cannot be read."""
        t = _index(texture, self.list('textures'))
        source = ((t.get('extensions') or {}).get('EXT_texture_webp') or {}).get('source', t.get('source'))
        if source is None:
            self.note('a texture is in a format for graphics cards (KTX2) and was left out: export the mesh with PNG or JPEG textures')
            return None
        if source not in self.pictures:
            image = _index(source, self.list('images'))
            data = self.view(image['bufferView'])[0] if 'bufferView' in image else self.data_uri(image['uri'])
            try:
                self.pictures[source] = Picture(data, self.note)
            except (OSError, SyntaxError, ValueError):
                self.note('a texture could not be opened and was left out')
                self.pictures[source] = None
        return self.pictures[source]

    def paint(self, i):
        """-> Paint, and which set of texture coordinates it uses."""
        if i is None:
            return Paint(), 0
        m = _index(i, self.list('materials'))
        old = (m.get('extensions') or {}).get('KHR_materials_pbrSpecularGlossiness')
        look = m.get('pbrMetallicRoughness') or {}
        factor, info = look.get('baseColorFactor'), look.get('baseColorTexture')
        if old and not look:
            factor, info = old.get('diffuseFactor'), old.get('diffuseTexture')
        out, uv = Paint(mode=m.get('alphaMode', 'OPAQUE'), cutoff=float(m.get('alphaCutoff', 0.5))), 0
        if factor is not None:
            out.factor = np.array(factor, float)
            if out.factor.shape != (4,) or not np.isfinite(out.factor).all():
                raise GlbError('the file is damaged: a colour in it is not one')
        if info:
            out.texture, uv = self.picture(info['index']), info.get('texCoord', 0)
            s = self.list('textures')[info['index']].get('sampler')
            s = {} if s is None else _index(s, self.list('samplers'))
            out.wrap = s.get('wrapS', 10497), s.get('wrapT', 10497)
            move = (info.get('extensions') or {}).get('KHR_texture_transform')
            if move:
                (sx, sy), (ox, oy), a = move.get('scale', (1, 1)), move.get('offset', (0, 0)), move.get('rotation', 0.0)
                out.turn = np.array([[np.cos(a) * sx, np.sin(a) * sy, ox], [-np.sin(a) * sx, np.cos(a) * sy, oy]], float)
                uv = move.get('texCoord', uv)
        return out, uv

    def places(self):
        """(mesh, 4 x 4 matrix) for every node of the scene that shows a mesh."""
        nodes, scenes = self.list('nodes'), self.list('scenes')
        if scenes:
            roots = _index(self.doc.get('scene', 0), scenes).get('nodes') or []
        else:
            below = {c for n in nodes for c in n.get('children') or []}
            roots = [i for i in range(len(nodes)) if i not in below]
        todo, seen = [(i, np.eye(4)) for i in reversed(roots)], set()
        while todo:
            i, above = todo.pop()
            node = _index(i, nodes)
            if i in seen:
                raise GlbError('the file is damaged: a part of the scene is inside itself')
            seen.add(i)
            here = above @ _matrix(node)
            if 'mesh' in node:
                yield _index(node['mesh'], self.list('meshes')), here
            todo += [(c, here) for c in reversed(node.get('children') or [])]


def _matrix(node):
    M = np.eye(4)
    if 'matrix' in node:
        M = np.array(node['matrix'], float).reshape(4, 4).T
    else:
        x, y, z, w = np.array(node.get('rotation', (0, 0, 0, 1)), float) / max(np.linalg.norm(node.get('rotation', (0, 0, 0, 1))), 1e-12)
        R = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
        M[:3, :3] = np.array(R) * np.array(node.get('scale', (1, 1, 1)), float)
        M[:3, 3] = node.get('translation', (0, 0, 0))
    return M


def _compressed(how):
    return GlbError(f'the mesh is compressed with {how}, which cannot be read here. Export it again without compression')


def _triangles(idx, mode):
    if mode == 4:
        return idx[: len(idx) // 3 * 3].reshape(-1, 3)
    if len(idx) < 3:
        return np.zeros((0, 3), np.int64)
    if mode == 5:  # a strip: every second one is the other way round
        f = np.stack([idx[:-2], idx[1:-1], idx[2:]], 1)
        f[1::2] = f[1::2, ::-1]
        return f
    return np.stack([np.full(len(idx) - 2, idx[0]), idx[1:-1], idx[2:]], 1)  # a fan


def read_glb(path):
    """-> list of Part, and notes for the user about what was left out."""
    try:
        return _read_glb(path)
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError):  # a field that is missing or of another kind
        raise GlbError(f'{os.path.basename(path)}: the file is damaged: its description is not as glTF asks for') from None
    except GlbError as e:
        raise GlbError(f'{os.path.basename(path)}: {e}') from None


def _read_glb(path):
    file = _File(path)
    for name in file.list('extensionsRequired'):
        if name in COMPRESSED:
            raise _compressed(COMPRESSED[name])
        if not name.startswith(FINE):
            raise GlbError(f'the file needs {name}, which is not known here. Export it again without it')
    parts, total, corners, shown = [], 0, 0, 0
    for mesh, M in file.places():
        for prim in mesh['primitives']:
            shown += 1
            if shown > PARTS:
                raise GlbError(f'more than {PARTS:,} parts: join them first')
            mode, where = prim.get('mode', 4), prim['attributes']
            if mode not in (4, 5, 6) or 'POSITION' not in where:
                file.note('points and lines in the file were left out')
                continue
            packed = 'KHR_draco_mesh_compression' in (prim.get('extensions') or {})
            if packed and 'bufferView' not in _index(where['POSITION'], file.list('accessors')):
                raise _compressed('Draco')
            spec = _index(where['POSITION'], file.list('accessors'))
            count = _length(spec)
            if spec['type'] != 'VEC3':
                raise GlbError('the file is damaged: its places have no x, y and z')
            if 'indices' in prim:
                idx = file.accessor(prim['indices'], scale=False)[:, 0].astype(np.int64)
                if idx.max() >= count or idx.min() < 0:
                    raise GlbError('the file is damaged: a triangle has a corner that is not in it')
            else:
                idx = np.arange(count)
            faces = _triangles(idx, mode)
            total += len(faces)
            if total > MOST:
                raise GlbError(f'more than {MOST:,} triangles: make the mesh simpler first')
            if not len(faces):
                continue
            # many parts may share one long list of corners: keep what this one uses
            used, faces = np.unique(faces, return_inverse=True)
            faces = faces.reshape(-1, 3)
            corners += len(used)
            if corners > CORNERS:
                raise GlbError(f'more than {CORNERS:,} corners: make the mesh simpler first')
            xyz = file.accessor(where['POSITION'], rows=used).astype(np.float64)
            paint, uv_set = file.paint(prim.get('material'))
            colour = uv = None
            if 'COLOR_0' in where:
                c = file.accessor(where['COLOR_0'], rows=used)
                if c.dtype.kind != 'f':  # not marked as standing for 0 to 1, though they can mean nothing else
                    c = c / float(np.iinfo(c.dtype).max)
                c = np.nan_to_num(c.astype(np.float32))
                colour = np.clip(np.c_[c, np.ones(len(c), np.float32)] if c.shape[1] == 3 else c, 0, 1)
            if paint.texture is not None:
                if f'TEXCOORD_{uv_set}' in where:
                    uv = file.accessor(where[f'TEXCOORD_{uv_set}'], rows=used).astype(np.float64)
                    uv = uv if paint.turn is None else uv @ paint.turn[:, :2].T + paint.turn[:, 2]
                    uv = np.clip(np.nan_to_num(uv, posinf=0, neginf=0), -1e6, 1e6)
                else:  # as every viewer does: without coordinates, no texture
                    paint.texture = None
            if (colour is not None and colour.shape[1] != 4) or (uv is not None and uv.shape[1] != 2):
                raise GlbError('the file is damaged: its colours do not fit its corners')
            if 'targets' in prim:
                file.note('shapes the mesh can change into were left out: it is taken as it stands at rest')
            parts.append(Part(xyz @ M[:3, :3].T + M[:3, 3], faces, paint, colour, uv))
    if any('skin' in n for n in file.list('nodes')) or file.list('animations'):
        file.note('the mesh can move; it is taken as it stands at rest')
    if not sum(len(p.faces) for p in parts):
        raise GlbError('there are no triangles in the file')
    return parts, file.notes
