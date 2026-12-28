"""lib/loom_glb.py: .glb files as different programs write them, and files that are broken."""

import io
import json
import struct

import numpy as np
import pytest

pytest.importorskip('PIL')
import loom_glb  # noqa: E402
from PIL import Image  # noqa: E402

KIND = {'f4': 5126, 'u1': 5121, 'u2': 5123, 'u4': 5125, 'i2': 5122}
SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], '<f4')


class Glb:
    """Puts a file together piece by piece."""

    def __init__(self, **doc):
        self.doc = {'asset': {'version': '2.0'}, 'accessors': [], 'bufferViews': [], 'meshes': [], **doc}
        self.blob = b''

    def view(self, data, **more):
        self.blob += b'\0' * (-len(self.blob) % 4)
        self.doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(self.blob), 'byteLength': len(data), **more})
        self.blob += data
        return len(self.doc['bufferViews']) - 1

    def add(self, a, **more):
        a = np.asarray(a)
        width = {1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4'}[1 if a.ndim == 1 else a.shape[1]]
        acc = {'bufferView': self.view(a.tobytes()), 'componentType': KIND[a.dtype.str[1:]], 'count': len(a), 'type': width, **more}
        self.doc['accessors'].append(acc)
        return len(self.doc['accessors']) - 1

    def image(self, pixels, kind='PNG', **more):
        f = io.BytesIO()
        Image.fromarray(np.asarray(pixels, np.uint8)).save(f, kind, **more)
        self.doc.setdefault('images', []).append({'bufferView': self.view(f.getvalue()), 'mimeType': f'image/{kind.lower()}'})
        self.doc.setdefault('textures', []).append({'source': len(self.doc['images']) - 1})
        return len(self.doc['textures']) - 1

    def mesh(self, *prims):
        self.doc['meshes'].append({'primitives': list(prims)})
        self.doc.setdefault('nodes', []).append({'mesh': len(self.doc['meshes']) - 1})
        return self

    def write(self, path):
        self.doc['buffers'] = [{'byteLength': len(self.blob)}]
        text = json.dumps(self.doc).encode()
        text += b' ' * (-len(text) % 4)
        blob = self.blob + b'\0' * (-len(self.blob) % 4)
        with open(path, 'wb') as f:
            f.write(struct.pack('<4sII', b'glTF', 2, 28 + len(text) + len(blob)) + struct.pack('<I4s', len(text), b'JSON') + text)
            f.write(struct.pack('<I4s', len(blob), b'BIN\0') + blob)
        return path


def corners(part):
    return part.xyz[part.faces]


def test_nodes(tmp_path):
    """Turned, scaled and moved nodes inside each other, a matrix, one mesh used twice, and one that the scene does not show."""
    g = Glb()
    g.mesh({'attributes': {'POSITION': g.add(SQUARE)}, 'indices': g.add(np.array([0, 1, 2, 0, 2, 3], '<u2'))})
    quarter = [0, 0, np.sqrt(0.5), np.sqrt(0.5)]  # about z: x -> y
    g.doc['nodes'] = [
        {'children': [1, 2], 'translation': [10, 0, 0]},
        {'mesh': 0, 'rotation': quarter, 'scale': [2, 1, 1]},
        {'mesh': 0, 'matrix': [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 5, 1]},
        {'mesh': 0},
    ]
    g.doc |= {'scenes': [{'nodes': [3]}, {'nodes': [0]}], 'scene': 1}
    a, b = loom_glb.read_glb(g.write(tmp_path / 'a.glb'))[0]
    assert np.allclose(a.xyz, [[10, 0, 0], [10, 2, 0], [9, 2, 0], [9, 0, 0]]) and a.faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert np.allclose(b.xyz, SQUARE + [10, 0, 5])


def test_ways_to_list_triangles(tmp_path):
    g = Glb()
    at = g.add(SQUARE[[0, 1, 3, 2]])
    fan = g.add(SQUARE)
    every = g.add(SQUARE[[0, 1, 2, 0, 2, 3]])
    prims = [{'attributes': {'POSITION': at}, 'mode': 5}, {'attributes': {'POSITION': fan}, 'mode': 6}, {'attributes': {'POSITION': every}}]
    g.mesh(*prims, {'attributes': {'POSITION': fan}, 'mode': 0})  # and some points
    parts, notes = loom_glb.read_glb(g.write(tmp_path / 'a.glb'))
    assert len(parts) == 3 and notes == ['points and lines in the file were left out']
    for p in parts:
        n = np.cross(corners(p)[:, 1] - corners(p)[:, 0], corners(p)[:, 2] - corners(p)[:, 0])
        assert np.allclose(n, [[0, 0, 1], [0, 0, 1]])  # the same side is the front


def test_interleaved_and_sparse(tmp_path):
    g = Glb()
    mixed = np.zeros(4, [('p', '<f4', 3), ('c', 'u1', 4)])
    mixed['p'], mixed['c'] = SQUARE, [255, 0, 51, 255]
    v = g.view(mixed.tobytes(), byteStride=16)
    g.doc['accessors'] += [
        {'bufferView': v, 'componentType': 5126, 'count': 4, 'type': 'VEC3'},
        {'bufferView': v, 'byteOffset': 12, 'componentType': 5121, 'normalized': True, 'count': 4, 'type': 'VEC4'},
    ]
    idx, val = g.view(np.array([2], '<u2').tobytes()), g.view(np.array([[5, 5, 5]], '<f4').tobytes())
    moved = {'count': 1, 'indices': {'bufferView': idx, 'componentType': 5123}, 'values': {'bufferView': val}}
    g.doc['accessors'].append({**g.doc['accessors'][0], 'sparse': moved})
    g.mesh({'attributes': {'POSITION': 0, 'COLOR_0': 1}, 'mode': 6}, {'attributes': {'POSITION': 2}, 'mode': 6})
    a, b = loom_glb.read_glb(g.write(tmp_path / 'a.glb'))[0]
    assert np.allclose(a.xyz, SQUARE) and np.allclose(a.colour, [1, 0, 0.2, 1])
    assert np.allclose(b.xyz, np.where(np.arange(4)[:, None] == 2, 5, SQUARE)) and b.colour is None


def test_materials(tmp_path):
    g = Glb()
    red = g.image(np.full((4, 4, 3), [200, 0, 0]))
    uv = g.add(SQUARE[:, :2].copy(order='C'))
    move = {'KHR_texture_transform': {'offset': [0, 1], 'rotation': np.pi / 2, 'scale': [0.5, 0.5]}}
    g.doc['samplers'] = [{'wrapS': 33071, 'wrapT': 33648}]
    g.doc['textures'][0]['sampler'] = 0
    g.doc['materials'] = [
        {'pbrMetallicRoughness': {'baseColorFactor': [0.5, 1, 1, 0.25], 'baseColorTexture': {'index': red, 'extensions': move}}, 'alphaMode': 'BLEND'},
        {'pbrMetallicRoughness': {'baseColorTexture': {'index': red, 'texCoord': 3}}},
    ]
    at = g.add(SQUARE)
    for m in (0, 1):
        g.mesh({'attributes': {'POSITION': at, 'TEXCOORD_0': uv}, 'mode': 6, 'material': m})
    a, b = loom_glb.read_glb(g.write(tmp_path / 'a.glb'))[0]
    assert a.paint.factor.tolist() == [0.5, 1, 1, 0.25] and a.paint.mode == 'BLEND' and a.paint.wrap == (33071, 33648)
    assert a.paint.texture.pixels().shape == (4, 4, 4) and a.paint.texture.pixels()[0, 0].tolist() == [200, 0, 0, 255]
    # the example of the extension's own text: the lower left quarter of the picture (v grows downwards), turned
    assert np.allclose([a.uv.min(0), a.uv.max(0)], [[0, 0.5], [0.5, 1]])
    assert b.uv is None and b.paint.texture is None  # it asks for coordinates that are not there


def test_what_is_left_out(tmp_path):
    g = Glb()
    g.doc |= {
        'textures': [{'extensions': {'KHR_texture_basisu': {'source': 0}}}],
        'images': [{'bufferView': g.view(b'?')}],
        'extensionsRequired': ['KHR_texture_basisu'],
    }
    g.doc['textures'].append({'source': 0})
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': i}}} for i in (0, 1)]
    at, uv = g.add(SQUARE), g.add(SQUARE[:, :2].copy(order='C'))
    g.mesh(*({'attributes': {'POSITION': at, 'TEXCOORD_0': uv}, 'mode': 6, 'material': m} for m in (0, 1)))
    parts, notes = loom_glb.read_glb(g.write(tmp_path / 'a.glb'))
    assert [p.paint.texture for p in parts] == [None, None]
    assert 'KTX2' in notes[0] and 'could not be opened' in notes[1]


def test_refused(tmp_path):
    def fails(why, change=None, data=None, cut=None):
        g = Glb()
        g.mesh({'attributes': {'POSITION': g.add(SQUARE)}, 'indices': g.add(np.array([0, 1, 2, 0, 2, 3], '<u2'))})
        if change:
            change(g.doc)
        g.write(tmp_path / 'a.glb')
        if data is not None:
            (tmp_path / 'a.glb').write_bytes(data)
        if cut:
            (tmp_path / 'a.glb').write_bytes((tmp_path / 'a.glb').read_bytes()[:cut])
        with pytest.raises(loom_glb.GlbError, match=f'^a.glb: .*{why}'):
            loom_glb.read_glb(tmp_path / 'a.glb')

    prim = lambda d: d['meshes'][0]['primitives'][0]
    fails('not a .glb', data=b'solid something')
    fails('.gltf text file', data=b'{"asset": {"version": "2.0"}}')
    fails('version 1', data=struct.pack('<4sII', b'glTF', 1, 20) + b'\0' * 8)
    fails('cut off', cut=-8)
    fails('cut off', cut=14)
    fails('compressed with Draco', lambda d: d.update(extensionsRequired=['KHR_draco_mesh_compression']))
    fails('compressed with meshopt', lambda d: d.update(extensionsRequired=['EXT_meshopt_compression']))
    fails('compressed with meshopt', lambda d: d['bufferViews'][0].update(extensions={'EXT_meshopt_compression': {}}))

    def draco(d):
        prim(d)['extensions'] = {'KHR_draco_mesh_compression': {'bufferView': 0}}
        del d['accessors'][0]['bufferView']

    fails('compressed with Draco', draco)
    fails('needs EXT_something', lambda d: d.update(extensionsRequired=['EXT_something']))
    fails('no triangles', lambda d: prim(d).update(mode=1))
    fails('no triangles', lambda d: d.update(nodes=[]))

    def outside(d):
        d |= {'images': [{'uri': 'x.png'}], 'textures': [{'source': 0}], 'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]}
        prim(d)['material'] = 0

    fails('in another file', outside)
    fails('longer than its data', lambda d: d['accessors'][0].update(count=400))
    fails('impossible length', lambda d: d['accessors'][0].update(count=10**15))
    fails('impossible length', lambda d: d['accessors'][0].update(count=-1))
    fails('corner that is not in it', lambda d: d['accessors'][0].update(count=3))
    fails('missing', lambda d: d['bufferViews'][0].update(byteLength=10**9))
    fails('points to something', lambda d: prim(d).update(indices=99))
    fails('not as glTF asks for', lambda d: prim(d).pop('attributes'))
    fails('inside itself', lambda d: d.update(nodes=[{'mesh': 0, 'children': [0]}], scenes=[{'nodes': [0]}], scene=0))


def test_only_the_corners_that_are_used(tmp_path):
    """Many parts may share one long list of corners."""
    g = Glb()
    many = np.arange(3000, dtype='<f4').reshape(-1, 3)
    at, colour = g.add(many), g.add(np.linspace(0, 1, 3000, dtype='<f4').reshape(-1, 3))
    prims = [{'attributes': {'POSITION': at, 'COLOR_0': colour}, 'indices': g.add(np.array(i, '<u2'))} for i in ([900, 5, 7], [7, 5, 999])]
    a, b = loom_glb.read_glb(g.mesh(*prims).write(tmp_path / 'a.glb'))[0]
    assert len(a.xyz) == len(b.xyz) == len(a.colour) == 3
    assert np.allclose(corners(a), many[[[900, 5, 7]]]) and np.allclose(corners(b), many[[[7, 5, 999]]])
    assert np.allclose(a.colour[a.faces][0, :, 0], np.linspace(0, 1, 3000)[[2700, 15, 21]])


def test_limits(tmp_path, monkeypatch):
    def fails(why, g):
        with pytest.raises(loom_glb.GlbError, match=why):
            loom_glb.read_glb(g.write(tmp_path / 'a.glb'))

    def square(nodes=1):
        g = Glb()
        g.mesh({'attributes': {'POSITION': g.add(SQUARE)}, 'mode': 6})
        g.doc['nodes'] *= nodes
        return g

    zeros = square()
    one = {'count': 1, 'indices': {'bufferView': 0, 'componentType': 5121}, 'values': {'bufferView': 0}}
    zeros.doc['accessors'][0] = {'componentType': 5126, 'type': 'VEC3', 'count': 80_000_000, 'sparse': one}
    fails('far too long', zeros)
    for name, most, why in (('MOST', 9, 'triangles'), ('CORNERS', 19, 'corners'), ('PARTS', 4, 'parts')):
        with monkeypatch.context() as m:
            m.setattr(loom_glb, name, most)
            fails(f'more than {most} {why}', square(5))
    g = Glb()
    g.image(np.zeros((40, 40, 3)))
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE)}, 'mode': 6, 'material': 0})
    monkeypatch.setattr(loom_glb, 'PIXELS', 1000)
    fails('far too large .40 x 40', g)


def test_large_textures(tmp_path, monkeypatch):
    """Above Pillow's own limit they are read too, and made smaller without colour from where they are see-through."""
    monkeypatch.setattr(Image, 'MAX_IMAGE_PIXELS', 100)
    monkeypatch.setattr(loom_glb, 'LARGEST', 16)
    pixels = np.zeros((64, 64, 4), np.uint8)
    pixels[:, ::2] = [200, 100, 50, 255]
    f = io.BytesIO()
    Image.fromarray(pixels).save(f, 'PNG')
    picture = loom_glb.Picture(f.getvalue(), pytest.fail)
    small = picture.pixels(solid=False)
    assert small.shape == (16, 16, 4) and np.abs(small.astype(int) - [200, 100, 50, 128]).max() <= 2
    assert np.abs(picture.pixels()[..., :3].astype(int) - [100, 50, 25]).max() <= 1 and Image.MAX_IMAGE_PIXELS == 100
