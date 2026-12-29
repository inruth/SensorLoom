"""The whole step modules/optimize/collision_mesh, on the CPU: a room of known size, drawn as a splat, must come out as that room."""

import json
import os
import shutil
import struct
import subprocess
import sys

import numpy as np
import pytest

tomllib = pytest.importorskip('tomllib')
for needed in ('torch', 'plyfile', 'scipy', 'skimage', 'fast_simplification', 'pycolmap'):
    pytest.importorskip(needed)
from colmap_io import write_text_model  # noqa: E402
from plyfile import PlyData, PlyElement  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = os.path.join(ROOT, 'modules/optimize/collision_mesh')
RASTER = {'win32': 'loom_raster.dll', 'darwin': 'libloom_raster.dylib'}.get(sys.platform, 'libloom_raster.so')
if not any(os.path.exists(os.path.join(ROOT, d, RASTER)) for d in ('bin', 'app/target/release')):
    pytest.skip('loom_raster is not built', allow_module_level=True)

# x right, y down, z forward, as in COLMAP; nothing is symmetric, so that a mirrored or turned result is noticed
ROOM = np.array([[-1.5, -1.2, -1.0], [2.5, 1.3, 4.0]])  # the floor is at y = 1.3
BOX = np.array([[0.6, 0.5, 0.5], [1.6, 1.3, 1.7]])  # stands on it, 0.8 high
CAMERA_HEIGHT = 1.5
WALLS = [(0.8, 0.3, 0.3), (0.3, 0.7, 0.3), (0.9, 0.9, 0.9), (0.5, 0.4, 0.3), (0.3, 0.3, 0.8), (0.8, 0.8, 0.3)]  # -x +x ceiling floor -z +z
BOX_COLOUR = (0.1, 0.8, 0.9)
TRIANGLES = 6000
FLIP = np.array([-1, -1, 1])  # to glTF: y up, turned as web viewers turn a splat


def surfaces():
    """Every visible rectangle: axis it is square to, where, its corners, the side it is seen from, colour."""
    for k in range(6):
        axis, end = divmod(k, 2)
        yield axis, ROOM[end, axis], ROOM, 1 - 2 * end, WALLS[k]
        if (axis, end) != (1, 1):  # nobody sees the underside of the box
            yield axis, BOX[end, axis], BOX, 2 * end - 1, BOX_COLOUR


def write_splat(path, wide=0.1, fine=0.05):
    # the step's depth is the mean of what a pixel's Gaussians say, and at a slant the near ones win: with wide, coarse
    # ones (0.08 at 0.14 apart) every surface comes out 3 to 4.5 cm towards the cameras, with these about 2 cm
    rows = []
    for axis, at, corners, side, colour in surfaces():
        lo, hi = corners
        step = fine if corners is BOX else wide  # small ones where there are edges, as training makes them
        a, b = (k for k in range(3) if k != axis)
        na, nb = (int(np.ceil((hi[k] - lo[k]) / step)) for k in (a, b))
        p = np.zeros((na * nb, 3))
        p[:, axis] = at
        p[:, a] = np.repeat(lo[a] + (np.arange(na) + 0.5) * (hi[a] - lo[a]) / na, nb)
        p[:, b] = np.tile(lo[b] + (np.arange(nb) + 0.5) * (hi[b] - lo[b]) / nb, na)
        if axis == 1 and side < 0 and at == ROOM[1, 1]:  # no floor under the box
            p = p[~((p > BOX[0] - 1e-6) & (p < BOX[1] + 1e-6)).all(1)]
        # flat along its own z, turned so that this looks along the axis; w x y z
        quat = {0: (np.sqrt(0.5), 0, np.sqrt(0.5), 0), 1: (np.sqrt(0.5), np.sqrt(0.5), 0, 0), 2: (1, 0, 0, 0)}[axis]
        dc = (np.array(colour) - 0.5) / 0.28209479177387814
        scale = np.log([0.5 * step, 0.5 * step, 0.002])
        rows.append(np.c_[p, np.tile(np.r_[np.zeros(3), dc, np.zeros(45), 6.0, scale, quat], (len(p), 1))])
    names = [*'xyz', 'nx', 'ny', 'nz', *(f'f_dc_{i}' for i in range(3)), *(f'f_rest_{i}' for i in range(45)), 'opacity']
    names += [*(f'scale_{i}' for i in range(3)), *(f'rot_{i}' for i in range(4))]
    data = np.ascontiguousarray(np.concatenate(rows), '<f4')
    PlyData([PlyElement.describe(data.view([(n, '<f4') for n in names])[:, 0], 'vertex')]).write(str(path))


def write_cameras(path, poses):
    """poses: (centre, yaw, pitch); yaw 0 looks along z, a positive pitch looks down."""
    imgs = []
    for i, (centre, yaw, pitch) in enumerate(poses, 1):
        to_world = Rotation.from_euler('YX', [yaw, -pitch], degrees=True)
        x, y, z, w = to_world.inv().as_quat()
        imgs.append({'id': i, 'camera_id': 1, 'name': f'{i:03d}.jpg', 'qvec': [w, x, y, z], 'tvec': -to_world.inv().apply(centre)})
    cam = {'id': 1, 'model': 'PINHOLE', 'width': 160, 'height': 120, 'params': [80.0, 80.0, 80.0, 60.0]}
    write_text_model(str(path / 'sparse/0'), {1: cam}, imgs)


def run_step(scene, cameras, out, **params):
    """As the runner starts it (app/core/src/exec.rs), on the CPU; cameras: None = not given."""
    with open(os.path.join(STEP, 'module.toml'), 'rb') as f:
        spec = tomllib.load(f)['params']
    assert set(params) <= set(spec)
    out.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    env |= {f'LOOM_P_{k.upper()}': str(params.get(k, p['default'])) for k, p in spec.items()}
    env |= {'LOOM_ROOT': ROOT, 'LOOM_MODULE_DIR': STEP, 'LOOM_OUT': str(out), 'LOOM_IN_SPLAT': str(scene / 'splat.ply')}
    env |= {'LOOM_IN_CAMERAS': str(cameras)} if cameras else {}
    env |= {'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib'), 'PYTHONUNBUFFERED': '1'}
    env.setdefault('OMP_NUM_THREADS', '4')
    return subprocess.run([sys.executable, '-u', os.path.join(STEP, 'mesh.py')], env=env, capture_output=True, text=True, timeout=300)


def read_glb(path):
    """A strict reader of its own: what glTF 2.0 demands of a file like this is checked, not assumed."""
    data = path.read_bytes()
    assert struct.unpack_from('<4sII', data) == (b'glTF', 2, len(data))
    chunks, at = [], 12
    while at < len(data):
        size, kind = struct.unpack_from('<I4s', data, at)
        assert size % 4 == 0 and at + 8 + size <= len(data)
        chunks.append((kind, data[at + 8 : at + 8 + size]))
        at += 8 + size
    assert [k for k, _ in chunks] == [b'JSON', b'BIN\0']
    text, blob = chunks[0][1], chunks[1][1]
    assert text[:1] == b'{' and text.rstrip(b' ')[-1:] == b'}'  # padded with spaces only
    doc = json.loads(text.decode('utf-8'))
    assert doc['asset']['version'] == '2.0' and not doc.get('extensionsRequired')
    (buffer,) = doc['buffers']
    assert 'uri' not in buffer and 0 <= len(blob) - buffer['byteLength'] <= 3
    assert not any(blob[buffer['byteLength'] :])

    def accessor(i, target):
        acc = doc['accessors'][i]
        view = doc['bufferViews'][acc['bufferView']]
        start, length = view.get('byteOffset', 0), view['byteLength']
        assert view['buffer'] == 0 and length > 0 and start + length <= buffer['byteLength'] and view.get('target', target) == target
        dtype = np.dtype({5121: '<u1', 5123: '<u2', 5125: '<u4', 5126: '<f4'}[acc['componentType']])
        width = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}[acc['type']]
        inside, item = acc.get('byteOffset', 0), dtype.itemsize * width
        stride = view.get('byteStride', item)
        assert inside % dtype.itemsize == 0 and (start + inside) % dtype.itemsize == 0
        if target == 34962:  # what belongs to vertices starts and steps in fours
            assert inside % 4 == 0 and (start + inside) % 4 == 0 and stride % 4 == 0 and item <= stride <= 252
        else:
            assert 'byteStride' not in view
        assert acc['count'] > 0 and inside + stride * (acc['count'] - 1) + item <= length
        out = np.ndarray((acc['count'], width), dtype, blob, start + inside, (stride, dtype.itemsize))
        for key, fold in (('min', np.min), ('max', np.max)):
            if key in acc:
                assert np.array_equal(np.array(acc[key], dtype), fold(out, 0))
        return acc, out

    (root,) = doc['scenes'][doc['scene']]['nodes']
    node = doc['nodes'][root]
    assert not {'matrix', 'rotation', 'scale', 'translation', 'children'} & set(node)  # so that the numbers are metres as they are
    (prim,) = doc['meshes'][node['mesh']]['primitives']
    assert prim.get('mode', 4) == 4 and 0 <= prim['material'] < len(doc['materials'])
    where = {k: accessor(i, 34962) for k, i in prim['attributes'].items()}
    acc, v = where['POSITION']
    assert (acc['componentType'], acc['type']) == (5126, 'VEC3') and {'min', 'max'} <= set(acc) and np.isfinite(v).all()
    acc, normals = where['NORMAL']
    assert (acc['componentType'], acc['type']) == (5126, 'VEC3')
    assert np.allclose(np.linalg.norm(normals, axis=1), 1, atol=1e-4)
    acc, colours = where['COLOR_0']
    assert acc['type'] in ('VEC3', 'VEC4') and acc['componentType'] in (5121, 5123) and acc['normalized'] is True
    acc, idx = accessor(prim['indices'], 34963)
    assert acc['type'] == 'SCALAR' and acc['componentType'] in (5121, 5123, 5125) and acc['count'] % 3 == 0
    assert len(v) == len(normals) == len(colours) and idx.max() < min(len(v), np.iinfo(idx.dtype).max)  # the highest index is reserved
    linear = colours[:, :3] / np.iinfo(colours.dtype).max
    srgb = np.where(linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055)
    return v.astype(float), normals.astype(float), srgb, idx.reshape(-1, 3).astype(int)


@pytest.fixture(scope='module')
def scene(tmp_path_factory):
    d = tmp_path_factory.mktemp('scene')
    write_splat(d / 'splat.ply')
    poses = []
    for x, z, up in ((-0.8, -0.3, 1.4), (2.1, 2.2, 1.5), (-0.6, 3.0, 1.5), (0.2, 1.4, 1.6)):
        at = np.array([x, ROOM[1, 1] - up, z])
        poses += [(at, yaw, pitch) for yaw in range(0, 360, 60) for pitch in (-35, 5, 45)]
    write_cameras(d / 'cameras', poses)
    return d


@pytest.fixture(scope='module')
def made(scene, tmp_path_factory):
    """The step's result with the size kept, and with the camera's height given as 1.2: 0.8 x the size."""
    d = tmp_path_factory.mktemp('made')
    out = {}
    for name, height in (('as it is', 0.0), ('scaled', 1.2)):
        done = run_step(scene, scene / 'cameras', d / name, voxels=1, triangles=TRIANGLES, camera_height=height)
        assert done.returncode == 0, done.stderr
        out[name] = (*read_glb(d / name / 'mesh.glb'), json.loads((d / name / 'mesh.json').read_text()), done.stdout)
    return out


def on_box(v, scale=1.0):
    """The vertices of the box: above the floor and off the walls."""
    lo, hi = np.sort(ROOM * FLIP * scale, axis=0)
    return v[((v > lo + 0.25 * scale) & (v < hi - 0.25 * scale)).all(1)]


@pytest.mark.parametrize('name, scale', [('as it is', 1.0), ('scaled', 0.8)])
def test_size_and_place(made, name, scale):
    v, _, _, f, about, log = made[name]
    lo, hi = np.sort(ROOM * FLIP * scale, axis=0)  # y up: the floor is the lowest
    assert lo[1] == pytest.approx(-1.3 * scale)
    cell = about['cell_m']
    assert 0.02 * scale < cell < 0.06 * scale
    assert np.allclose(v.min(0), lo, atol=1.5 * cell) and np.allclose(v.max(0), hi, atol=1.5 * cell)
    box = on_box(v, scale)
    assert len(box) > 20 and box[:, 1].max() == pytest.approx(-BOX[0, 1] * scale, abs=1.5 * cell)  # as high as it is
    assert 0.5 * TRIANGLES < len(f) <= TRIANGLES
    assert f'@loom metric triangles {len(f)}\n' in log


@pytest.mark.parametrize('name, scale', [('as it is', 1.0), ('scaled', 0.8)])
def test_nothing_sticks_out_of_the_box(made, name, scale):
    """No ledges at its edges: something moving past would bump into them."""
    v, *_, about, _ = made[name]
    lo, hi = np.sort(BOX * FLIP * scale, axis=0)
    box = on_box(v, scale)
    out = np.maximum(box - hi, lo - box)[:, [0, 2]].max(1)
    far = out > 1.5 * about['cell_m']
    assert not far.any(), f'{far.sum()} of {len(box)} vertices, up to {out.max():.3f} m ({out.max() / about["cell_m"]:.1f} cells)'


@pytest.mark.parametrize('name, scale', [('as it is', 1.0), ('scaled', 0.8)])
def test_what_mesh_json_says(made, name, scale):
    *_, about, _ = made[name]
    assert about['splat_to_mesh']['scale'] == pytest.approx(scale, rel=0.02) and about['splat_to_mesh']['rotate_z_deg'] == 180
    assert about['camera_height_m'] == pytest.approx(CAMERA_HEIGHT * scale, rel=0.02)
    if name == 'as it is':
        assert about['splat_to_mesh']['scale'] == 1
    else:
        assert about['camera_height_m'] == pytest.approx(1.2)
        # the file is scaled by just what mesh.json says
        assert np.allclose(np.ptp(made[name][0], 0), np.ptp(made['as it is'][0], 0) * about['splat_to_mesh']['scale'], atol=1e-3)


def test_every_side(made):
    """Each wall and each side of the box: where it is, its colour, and that it faces those who are in the room."""
    v, normals, rgb, f, about, _ = made['as it is']
    middle, face = v[f].mean(1), np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = np.linalg.norm(face, axis=1)
    assert area.min() > 0
    for axis, at, corners, side, colour in surfaces():
        at, side = at * FLIP[axis], side * FLIP[axis]
        lo, hi = np.sort(corners * FLIP, axis=0)
        lo, hi = lo + 0.2, hi - 0.2  # away from the edges, which are round
        lo[axis], hi[axis] = at - 0.15, at + 0.15

        def here(p):
            ok = ((p > lo) & (p < hi)).all(1)
            if corners is ROOM and axis == 1 and side > 0:  # the floor, not the foot of the box
                a, b = np.sort(BOX * FLIP, axis=0)
                ok &= ~((p > a - 0.2) & (p < b + 0.2))[:, [0, 2]].all(1)
            return ok

        t, p = here(middle), here(v)
        what = f'axis {axis} at {at}'
        assert p.sum() >= 5, what
        assert area[t].sum() / 2 > 0.8 * np.prod(np.delete(hi - lo, axis)) - (1.4 * 1.6 if corners is ROOM and axis == 1 else 0), what
        assert abs(np.average(middle[t, axis], weights=area[t]) - at) < about['cell_m'], what
        assert np.average(face[t, axis] * side / area[t], weights=area[t]) > 0.95, what  # counter-clockwise seen from the room
        assert np.mean(normals[p, axis]) * side > 0.9, what
        assert np.allclose(np.median(rgb[p], 0), colour, atol=0.05), what


def write_slabs(path, slabs, step):
    """Level sheets that hang free: x from, to, y, z from, to."""
    rows = []
    for x0, x1, y, z0, z1 in slabs:
        x, z = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(z0 + step / 2, z1, step))
        scale = np.log([0.5 * step, 0.5 * step, 0.02 * step])
        rest = np.r_[np.zeros(6), 6.0, scale, np.sqrt(0.5), np.sqrt(0.5), 0, 0]
        rows.append(np.c_[x.ravel(), np.full(x.size, y), z.ravel(), np.tile(rest, (x.size, 1))])
    names = [*'xyz', 'nx', 'ny', 'nz', *(f'f_dc_{i}' for i in range(3)), 'opacity', *(f'scale_{i}' for i in range(3)), *(f'rot_{i}' for i in range(4))]
    data = np.ascontiguousarray(np.concatenate(rows), '<f4')
    PlyData([PlyElement.describe(data.view([(n, '<f4') for n in names])[:, 0], 'vertex')]).write(str(path))


@pytest.mark.parametrize('height', [1.6, 40])
def test_what_hangs_free_and_is_real_stays(tmp_path, height):
    """A table top seen by somebody who walks around it; roofs seen from 40 m up, where the camera's height says nothing about their size."""
    if height < 2:
        floor, slabs, step = (-3, 3, 1.6, -3, 3), [(-0.7, 0.7, 0.85, -0.4, 0.4)], 0.05
        around = np.linspace(0, 2 * np.pi, 10, endpoint=False)
        poses = [(np.array([1.9 * np.cos(t), 0, 1.9 * np.sin(t)]), 270 - np.degrees(t), pitch) for t in around for pitch in (25, 55, 85)]
    else:
        floor, slabs, step = (-60, 60, 40, -60, 60), [(-8, 8, 30, -8, 8), (20, 30, 32, 20, 30)], 1.0
        poses = [(np.array([x, 0.0, z]), 0, pitch) for x in (-40, -15, 15, 40) for z in (-40, -15, 15, 40) for pitch in (60, 88)]
    write_slabs(tmp_path / 'splat.ply', [floor, *slabs], step)
    write_cameras(tmp_path / 'cameras', poses)
    done = run_step(tmp_path, tmp_path / 'cameras', tmp_path / 'out', voxels=2)
    assert done.returncode == 0, done.stderr
    v, _, _, f = read_glb(tmp_path / 'out/mesh.glb')
    v = v * FLIP
    middle, area = v[f].mean(1), np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1) / 2
    for x0, x1, y, z0, z1 in slabs:
        here = (np.abs(middle - [(x0 + x1) / 2, y, (z0 + z1) / 2]) < [(x1 - x0) / 2 + step, 2 * step, (z1 - z0) / 2 + step]).all(1)
        assert area[here].sum() > 0.8 * (x1 - x0) * (z1 - z0), (x0, y)


def test_a_mask_that_is_no_picture(scene, tmp_path):
    shutil.copytree(scene / 'cameras', tmp_path / 'cameras')
    (tmp_path / 'cameras/masks').mkdir()
    (tmp_path / 'cameras/masks/001.jpg.png').write_bytes(b'hello')
    done = run_step(scene, tmp_path / 'cameras', tmp_path / 'out', voxels=1)
    assert done.returncode == 1 and 'Traceback' not in done.stderr
    assert '001.jpg.png: this mask cannot be read' in done.stderr


def test_cameras_that_see_nothing(scene, tmp_path):
    write_cameras(tmp_path / 'cameras', [(np.array([0.5, 0.0, 10.0 + k]), 0, 0) for k in range(3)])  # behind the room, looking away
    done = run_step(scene, tmp_path / 'cameras', tmp_path / 'out', voxels=1)
    assert done.returncode != 0
    assert 'Traceback' not in done.stderr and 'the splat is empty where the cameras look' in done.stderr
    assert not (tmp_path / 'out/mesh.glb').exists()


@pytest.fixture(scope='module')
def alone(scene, tmp_path_factory):
    """The step's result from the splat alone, twice as large."""
    out = tmp_path_factory.mktemp('alone') / 'out'
    done = run_step(scene, None, out, voxels=1, triangles=TRIANGLES, views=60, scale=2)
    assert done.returncode == 0, done.stderr
    return out, *read_glb(out / 'mesh.glb'), json.loads((out / 'mesh.json').read_text()), done.stdout


def test_without_cameras(alone):
    """The same room comes out: its walls, the box in it, facing those who are inside, in the size that `scale` asks for."""
    _, v, normals, rgb, f, about, log = alone
    assert '@loom warn made without the cameras' in log and '60 views, inside' in log
    assert about['splat_to_mesh'] == {'scale': 2, 'rotate_z_deg': 180} and about['camera_height_m'] is None
    cell = about['cell_m']
    lo, hi = np.sort(ROOM * FLIP * 2, axis=0)
    assert np.allclose(v.min(0), lo, atol=2 * cell) and np.allclose(v.max(0), hi, atol=2 * cell)
    box = on_box(v, 2)
    assert len(box) > 20 and box[:, 1].max() == pytest.approx(-BOX[0, 1] * 2, abs=2 * cell)
    middle, area = v[f].mean(1), np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    for axis, at, corners, side, colour in surfaces():
        a, b = np.sort(corners * FLIP * 2, axis=0)
        a, b = a + 0.4, b - 0.4
        a[axis], b[axis] = at * FLIP[axis] * 2 - 0.3, at * FLIP[axis] * 2 + 0.3
        here = ((v > a) & (v < b)).all(1)
        what = f'axis {axis} at {at}'
        assert here.sum() >= 3, what  # a flat side needs few
        whole = np.prod(np.delete(b - a, axis)) - (4 * 1.4 * 1.6 if corners is ROOM and axis == 1 else 0)
        assert area[((middle > a) & (middle < b)).all(1)].sum() / 2 > 0.8 * whole, what
        if corners is ROOM and axis == 1 and side < 0:  # the foot of the box is on the floor
            continue
        assert abs(np.median(v[here, axis]) - at * FLIP[axis] * 2) < 2 * cell, what
        assert np.median(normals[here, axis]) * side * FLIP[axis] > 0.7, what
        assert np.allclose(np.median(rgb[here], 0), colour, atol=0.05), what


def test_there_and_back_again(alone, tmp_path):
    """splat -> mesh -> splat stands where the first one stood (here twice as large)."""
    out, *_ = alone
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    env |= {'LOOM_IN_MESH': str(out / 'mesh.glb'), 'LOOM_OUT': str(tmp_path), 'LOOM_P_GAUSSIANS': '20000'}
    env |= {'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib')}
    subprocess.run([sys.executable, os.path.join(ROOT, 'modules/optimize/mesh_to_splat/splat.py')], env=env, check=True, timeout=120)
    v = PlyData.read(tmp_path / 'splat.ply')['vertex'].data
    p = np.stack([v[k] for k in 'xyz'], 1) / 2
    assert np.allclose(p.min(0), ROOM[0], atol=0.12) and np.allclose(p.max(0), ROOM[1], atol=0.12)
    rgb = np.stack([v[f'f_dc_{i}'] for i in range(3)], 1) * 0.28209479177387814 + 0.5
    size = np.exp(np.stack([v[f'scale_{i}'] for i in range(3)], 1)) / 2
    turn = Rotation.from_quat(np.stack([v[f'rot_{i}'] for i in (1, 2, 3, 0)], 1)).as_matrix()
    for axis, at, corners, _, colour in surfaces():
        lo, hi = corners[0] + 0.25, corners[1] - 0.25
        lo[axis], hi[axis] = at - 0.12, at + 0.12
        here = ((p > lo) & (p < hi)).all(1)
        if corners is ROOM and axis == 1:
            here &= ~((p > BOX[0] - 0.2) & (p < BOX[1] + 0.2))[:, [0, 2]].all(1)
        assert here.any() and np.allclose(np.median(rgb[here], 0), colour, atol=0.05), (axis, at)
        # No hole: how many Gaussians a side gets depends on how its triangles halve, but each place of a triangle is within
        # 2 sqrt(2) times the piece's own spread of its middle, so within 1.35 of the 2.1 times as wide Gaussian.
        q = [k for k in range(3) if k != axis]
        w = np.flatnonzero((np.abs(p[:, axis] - at) < 0.12) & (np.abs(turn[:, axis, 2]) > 0.9) & ((p > lo - 0.3) & (p < hi + 0.3)).all(1))
        places = np.stack(np.meshgrid(*(np.linspace(lo[k], hi[k], 25) for k in q), indexing='ij'), -1).reshape(-1, 2)
        if corners is ROOM and axis == 1 and at > 0:
            places = places[~((places > BOX[0, q] - 0.2) & (places < BOX[1, q] + 0.2)).all(1)]
        gap = np.zeros((len(places), len(w), 3))
        gap[..., q] = places[:, None] - p[w][:, q]
        away = np.einsum('nji,mnj->mni', turn[w], gap)[..., :2] / size[w, :2]
        assert np.linalg.norm(away, axis=2).min(1).max() < 1.4, (axis, at)


def test_size_needs_one_answer(scene, tmp_path):
    for i, (cameras, params, why) in enumerate(
        (
            (None, {'camera_height': 1.6}, 'camera_height needs the cameras'),
            (scene / 'cameras', {'camera_height': 1.6, 'scale': 2}, 'give only one of them'),
            (None, {'scale': 0}, 'scale: a number above 0'),
        )
    ):
        done = run_step(scene, cameras, tmp_path / str(i), voxels=1, **params)
        assert done.returncode == 1 and why in done.stderr and 'Traceback' not in done.stderr


def test_gaussians_that_are_not_finite(scene, tmp_path):
    """Files from outside have them; one must not spoil the search for the middle of the scene."""
    ply = PlyData.read(scene / 'splat.ply')
    v = ply['vertex'].data.copy()
    v['x'][5], v['scale_1'][9], v['rot_0'][11] = np.nan, np.inf, np.nan
    PlyData([PlyElement.describe(v, 'vertex')]).write(tmp_path / 'splat.ply')
    done = run_step(tmp_path, None, tmp_path / 'out', voxels=1, views=60)
    assert done.returncode == 0, done.stderr
    assert '@loom warn 3 of ' in done.stdout and ', inside ' in done.stdout
    assert np.allclose(np.ptp(read_glb(tmp_path / 'out/mesh.glb')[0], 0), np.ptp(ROOM, 0), atol=0.15)


def test_an_empty_box_is_a_room_or_an_object(tmp_path):
    from test_loom_views import ROOM as BARE
    from test_loom_views import splat

    means, quats, scales, opacity = splat([BARE], step=0.1)
    values = np.c_[means, quats, np.log(scales), np.full(len(means), 6.0), np.zeros((len(means), 3))].astype('<f4')
    names = [*'xyz', *(f'rot_{i}' for i in range(4)), *(f'scale_{i}' for i in range(3)), 'opacity', *(f'f_dc_{i}' for i in range(3))]
    rows = np.ascontiguousarray(values).view([(n, '<f4') for n in names])[:, 0]
    PlyData([PlyElement.describe(rows, 'vertex')]).write(tmp_path / 'splat.ply')
    for kind, warned in (('auto', True), ('around', False)):
        done = run_step(tmp_path, None, tmp_path / kind, voxels=1, views=30, viewpoints=kind)
        assert done.returncode == 0, done.stderr
        assert ('For an object set viewpoints = around' in done.stdout) == warned


def test_not_a_splat(tmp_path):
    (tmp_path / 'splat.ply').write_bytes(b'hello')
    done = run_step(tmp_path, None, tmp_path / 'out', voxels=1)
    assert done.returncode == 1 and done.stderr.strip() == 'splat.ply: not a .ply file, or a damaged one'
