"""The step modules/optimize/mesh_to_splat: the Gaussians lie on the mesh, cover it without holes and have its colours."""

import os
import subprocess
import sys

import numpy as np
import pytest

for needed in ('torch', 'plyfile', 'scipy', 'PIL'):
    pytest.importorskip(needed)
import loom_mesh  # noqa: E402
import loom_sog  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from test_loom_glb import SQUARE, Glb  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = os.path.join(ROOT, 'modules/optimize/mesh_to_splat/splat.py')
UV = SQUARE[:, :2].copy(order='C')


def run_step(mesh, out, gaussians=2000):
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    env |= {'LOOM_IN_MESH': str(mesh), 'LOOM_OUT': str(out), 'LOOM_P_GAUSSIANS': str(gaussians), 'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': ''}
    env |= {'PYTHONPATH': os.path.join(ROOT, 'lib')}
    return subprocess.run([sys.executable, STEP], env=env, capture_output=True, text=True, timeout=120)


def splat_of(mesh, out, gaussians=2000):
    run = run_step(mesh, out, gaussians)
    assert run.returncode == 0, run.stderr
    s = loom_sog.read_ply(str(out / 'splat.ply'))
    assert s.dropped == 0 and s.degree == 0
    s.rgb = s.dc * 0.28209479177387814 + 0.5  # sRGB, as in a picture
    s.alpha = 1 / (1 + np.exp(-s.opacity.astype(float)))
    s.log = run.stdout
    return s


def cover(s, points):
    """How opaque the splat is where a line square to the surface goes through each point (its Gaussians are flat there)."""
    R = Rotation.from_quat(s.quat[:, [1, 2, 3, 0]]).as_matrix()
    left = np.ones(len(points))
    for x, r, scale, a in zip(s.xyz, R, np.exp(s.scale), s.alpha):
        d = (points - x) @ r[:, :2] / scale[:2]
        left *= 1 - a * np.exp(-0.5 * (d**2).sum(1)) * (np.abs((points - x) @ r[:, 2]) < 0.01)
    return 1 - left


@pytest.mark.parametrize('gaussians', [700, 60])  # more and fewer than there are triangles
def test_no_holes(tmp_path, gaussians):
    """A bent sheet of 128 triangles of very different sizes and shapes."""
    g = np.linspace(0, 1, 9) ** 2
    u, v = np.meshgrid(g, np.linspace(0, 0.6, 9))
    p = np.stack([u, v, np.zeros_like(u)], -1).reshape(-1, 3)
    i = np.arange(81).reshape(9, 9)
    a, b, c, d = (x.ravel() for x in (i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]))
    loom_mesh.write_glb(tmp_path / 'm.glb', p, np.r_[np.c_[a, b, c], np.c_[a, c, d]], np.full((81, 3), 0.5))
    s = splat_of(tmp_path / 'm.glb', tmp_path, gaussians)
    assert len(s.xyz) == gaussians and f'@loom metric gaussians {gaussians}\n' in s.log
    r = np.random.default_rng(0)
    inside = np.c_[-r.uniform(0.05, 0.95, 400), -r.uniform(0.05, 0.55, 400), np.zeros(400)]
    alpha = cover(s, inside)
    assert alpha.min() > (0.75 if gaussians == 700 else 0.6) and np.median(alpha) > 0.95
    step = np.sqrt(0.6 / gaussians)
    outside = np.array([[-0.5, 2.5 * step, 0], [-0.5, -0.6 - 2.5 * step, 0], [2.5 * step, -0.3, 0]])
    assert cover(s, outside).max() < 0.1  # and it ends where the mesh ends
    assert np.abs(s.xyz[:, 2]).max() < 1e-6 and (np.exp(s.scale).min(1) < 0.05 * step).all()  # flat, on the sheet


def test_place_and_direction(tmp_path):
    """Half a turn about z back, as splat x [-1, -1, 1] = mesh; flat along the normal of each side."""
    tilt = Rotation.from_euler('xyz', [20, 35, 50], degrees=True)
    p = tilt.apply(SQUARE * [2, 1, 1] + [1, 2, 3])
    loom_mesh.write_glb(tmp_path / 'm.glb', p, np.array([[0, 1, 2], [0, 2, 3]]), np.eye(4)[:, :3])
    s = splat_of(tmp_path / 'm.glb', tmp_path)
    back = tilt.inv().apply(s.xyz * [-1, -1, 1]) - [1, 2, 3]
    assert back.min() > -1e-5 and (back.max(0) < [2, 1, 1e-5]).all() and np.allclose(back.mean(0), [1, 0.5, 0], atol=0.02)
    R = Rotation.from_quat(s.quat[:, [1, 2, 3, 0]]).as_matrix()
    assert np.linalg.norm(s.quat, axis=1) == pytest.approx(1, abs=1e-5)
    thin = R[np.arange(len(R)), :, s.scale.argmin(1)]
    normal = tilt.apply([0, 0, 1]) * [-1, -1, 1]
    assert np.abs(thin @ normal).min() > 0.9999


def test_colours_of_our_own_mesh(tmp_path):
    """write_glb takes sRGB and stores linear; it has to come back as sRGB."""
    r = np.random.default_rng(1)
    n = 60
    corner = np.c_[np.arange(n) * 3.0, np.zeros(n), np.zeros(n)]
    rgb = np.r_[[[0, 0, 0], [1, 1, 1], [0.02, 0.5, 0.98]], r.uniform(0, 1, (n - 3, 3))]
    v = (corner[:, None] + [[0, 0, 0], [1, 0, 0], [0, 1, 0]]).reshape(-1, 3)
    loom_mesh.write_glb(tmp_path / 'm.glb', v, np.arange(3 * n).reshape(-1, 3), rgb.repeat(3, 0))
    s = splat_of(tmp_path / 'm.glb', tmp_path)
    which = np.round((-s.xyz[:, 0] - 0.33) / 3).astype(int)
    assert set(which) == set(range(n)) and np.abs(s.rgb - rgb[which]).max() < 0.002
    assert s.alpha.min() > 0.99


def test_texture(tmp_path):
    """sRGB, the right way up, times the factor and the vertex colours, which are linear."""
    pixels = np.zeros((64, 64, 3), np.uint8)
    pixels[:32, :32], pixels[:32, 32:], pixels[32:, :32], pixels[32:, 32:] = [128, 0, 0], [0, 128, 0], [0, 0, 128], [200, 200, 200]
    g = Glb()
    for kind in ('PNG', 'JPEG'):
        g.image(pixels, kind, **({'quality': 95, 'subsampling': 0} if kind == 'JPEG' else {}))
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': i}}} for i in (0, 1)]
    g.doc['materials'].append({'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'baseColorFactor': [0.5, 0.5, 0.5, 1]}})
    uv, half = g.add(UV), g.add(np.full((4, 4), 32768, '<u2'), normalized=True)
    for i, m in enumerate((0, 1, 2)):
        where = {'POSITION': g.add((SQUARE + [2 * i, 0, 0]).astype('<f4')), 'TEXCOORD_0': uv}
        g.mesh({'attributes': where | ({'COLOR_0': half} if m == 2 else {}), 'mode': 6, 'material': m})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 6000)
    x, y = -s.xyz[:, 0], -s.xyz[:, 1]
    linear = lambda c: (c / 255 + 0.055) ** 2.4 / 1.055**2.4
    srgb = lambda c: 1.055 * c ** (1 / 2.4) - 0.055
    for i, (factor, off) in enumerate(((1, 0.01), (1, 0.04), (0.25, 0.01))):
        for u, v, colour in ((0, 0, [128, 0, 0]), (0.5, 0, [0, 128, 0]), (0, 0.5, [0, 0, 128]), (0.5, 0.5, [200, 200, 200])):
            here = (x > 2 * i + u + 0.06) & (x < 2 * i + u + 0.44) & (y > v + 0.06) & (y < v + 0.44)  # v = 0 is the top row, and v = y here
            want = [srgb(factor * linear(c)) if c else 0 for c in colour]
            assert here.sum() > 100 and np.abs(s.rgb[here] - want).max() < off, (i, u, v)


def test_fine_patterns_become_their_mean(tmp_path):
    """One Gaussian covers many pixels: it gets their mean, not the one in its middle; and the picture repeats."""
    pixels = np.zeros((256, 256, 3), np.uint8)
    pixels[::2] = 255
    g = Glb()
    g.image(pixels)
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE), 'TEXCOORD_0': g.add(UV * 3 - 1)}, 'mode': 6, 'material': 0})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 500)
    assert np.abs(s.rgb - 0.7354).max() < 0.01  # half the light, as sRGB


def test_see_through(tmp_path):
    g = Glb()
    colour = [1, 0.2, 0.2, 0.4]
    g.doc['materials'] = [{'alphaMode': m, 'pbrMetallicRoughness': {'baseColorFactor': colour}} for m in ('OPAQUE', 'BLEND', 'MASK')]
    for m in range(3):
        g.mesh({'attributes': {'POSITION': g.add((SQUARE + [2 * m, 0, 0]).astype('<f4'))}, 'mode': 6, 'material': m})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 300)
    x = -s.xyz[:, 0]
    assert s.alpha[x < 1].min() > 0.99 and np.allclose(s.alpha[x > 1.5], 0.4, atol=0.001) and x.max() < 3.5  # cut out: left away


def test_refused(tmp_path):
    g = Glb()
    g.mesh({'attributes': {'POSITION': g.add(np.zeros((3, 3), '<f4'))}})
    flat = g.write(tmp_path / 'flat.glb')
    (tmp_path / 'other.glb').write_bytes(b'not a mesh')
    ok = tmp_path / 'ok.glb'
    loom_mesh.write_glb(ok, SQUARE, np.array([[0, 1, 2]]), np.ones((4, 3)))
    for path, n, why in ((flat, 100, 'no surface to cover'), (tmp_path / 'other.glb', 100, 'other.glb: not a .glb file'), (ok, 0, 'gaussians: between')):
        run = run_step(path, tmp_path, n)
        assert run.returncode == 1 and why in run.stderr and 'Traceback' not in run.stderr
    assert not (tmp_path / 'splat.ply').exists()


def test_a_large_floor_among_many_small_triangles(tmp_path):
    """The small ones must not use up all Gaussians: the floor would be two huge smears."""
    g = Glb()
    r = np.random.default_rng(0)
    small = (r.uniform(0, 1, (1998, 1, 3)) + r.uniform(0, 0.01, (1998, 3, 3)) + [0, 0, 1]).reshape(-1, 3).astype('<f4')
    pixels = np.zeros((64, 64, 3), np.uint8)
    pixels[:, :32] = 255
    g.image(pixels)
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE * 20), 'TEXCOORD_0': g.add(UV)}, 'mode': 6, 'material': 0}, {'attributes': {'POSITION': g.add(small)}})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 2000)
    floor = np.abs(s.xyz[:, 2]) < 1e-6
    assert len(s.xyz) == 2000 and floor.sum() > 1900 and np.exp(s.scale).max() < 1
    x = -s.xyz[floor, 0]
    assert (s.rgb[floor][(x > 1) & (x < 9)] > 0.99).all() and (s.rgb[floor][(x > 11) & (x < 19)] < 0.01).all()


def test_no_dark_edges_where_it_is_see_through(tmp_path):
    """A leaf in a picture that is black where it is see-through: means count only the leaf."""
    pixels = np.zeros((256, 256, 4), np.uint8)
    pixels[:, ::2] = [100, 200, 50, 255]
    g = Glb()
    g.image(pixels)
    g.doc['materials'] = [{'alphaMode': 'BLEND', 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE), 'TEXCOORD_0': g.add(UV)}, 'mode': 6, 'material': 0})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 500)
    assert np.abs(s.rgb - np.array([100, 200, 50]) / 255).max() < 0.01 and np.allclose(s.alpha, 0.5, atol=0.02)


def test_texture_coordinates_that_are_not_finite(tmp_path):
    g = Glb()
    g.image(np.full((8, 8, 3), 200))
    uv = UV.copy()
    uv[0], uv[1], uv[2] = np.nan, np.inf, -3e38
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE), 'TEXCOORD_0': g.add(uv)}, 'mode': 6, 'material': 0})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 50)
    assert np.allclose(s.rgb, 200 / 255, atol=0.01)


def test_a_damaged_texture_is_told(tmp_path):
    g = Glb()
    g.image(np.random.default_rng(0).integers(0, 255, (64, 64, 3)))
    g.doc['bufferViews'][0]['byteLength'] //= 2
    g.doc['materials'] = [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}]
    g.mesh({'attributes': {'POSITION': g.add(SQUARE), 'TEXCOORD_0': g.add(UV)}, 'mode': 6, 'material': 0})
    s = splat_of(g.write(tmp_path / 'm.glb'), tmp_path, 50)
    assert '@loom warn a texture could not be opened' in s.log and (s.rgb > 0.99).all()
