"""lib/loom_sog.py and the step modules/optimize/sog_export: what goes into a .sog must come out of it, and the file must be as specified."""

import io
import json
import os
import struct
import subprocess
import sys
import zipfile

import numpy as np
import pytest

for needed in ('torch', 'plyfile', 'PIL'):
    pytest.importorskip(needed)
import loom_sog  # noqa: E402
from PIL import Image  # noqa: E402
from plyfile import PlyData, PlyElement  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = os.path.join(ROOT, 'modules/optimize/sog_export')
COEFFS = {0: 0, 1: 3, 2: 8, 3: 15}
sigmoid = lambda x: 1 / (1 + np.exp(-x.astype(np.float64)))


def columns(n, degree, seed=0):
    """name -> values of an artificial splat; the view-dependent colours come from 40 materials with a little noise."""
    r = np.random.default_rng(seed)
    c = {k: r.normal(0, s, n) for k, s in (('x', 3), ('y', 1), ('z', 30))}
    c |= {f'f_dc_{i}': r.normal(0, 1, n) for i in range(3)}
    d = 3 * COEFFS[degree]
    sh = r.normal(0, 0.2, (40, d))[r.integers(0, 40, n)] + r.normal(0, 0.005, (n, d))
    c |= {f'f_rest_{i}': sh[:, i] for i in range(d)}
    c['opacity'] = r.normal(0, 4, n)
    c |= {f'scale_{i}': r.normal(-4, 1.5, n) for i in range(3)}
    quat = r.normal(0, 1, (n, 4)) * r.uniform(0.01, 50, (n, 1))
    c |= {f'rot_{i}': quat[:, i] for i in range(4)}
    return {k: v.astype(np.float32) for k, v in c.items()}


def write_ply(path, c, comments=()):
    data = np.empty(len(c['x']), [(k, '<f4') for k in c])
    for k, v in c.items():
        data[k] = v
    PlyData([PlyElement.describe(data, 'vertex')], comments=list(comments)).write(str(path))
    return str(path)


def there_and_back(tmp_path, c, version=2, comments=()):
    src = loom_sog.read_ply(write_ply(tmp_path / 'in.ply', c, comments))
    out = tmp_path / 'out.sog'
    loom_sog.write_sog(str(out), src, version=version)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['in.ply', 'out.sog']
    got, meta = loom_sog.read_sog(str(out))
    return src, got, meta, loom_sog.morton_order(src.xyz)


def check_file(path, version=2):
    """The rules of the specification, read here without the library's own decoder."""
    data = path.read_bytes()
    # what the engine's own small zip reader needs: nothing after the end record, no zip64
    magic, files, size, start = struct.unpack_from('<I6xHII', data, len(data) - 22)
    assert magic == 0x06054B50 and start + size == len(data) - 22
    with zipfile.ZipFile(path) as z:
        assert len(z.infolist()) == files and all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
        meta = json.loads(z.read('meta.json'), parse_constant=lambda s: pytest.fail(f'{s} is not JSON'))
        names = [f for key in ('means', 'scales', 'quats', 'sh0', 'shN') if key in meta for f in meta[key]['files']]
        assert sorted(z.namelist()) == sorted(['meta.json', *names])
        images = {}
        for name in names:
            raw = z.read(name)
            assert raw[:4] == b'RIFF' and raw[8:16] == b'WEBPVP8L'  # lossless
            images[name] = np.array(Image.open(io.BytesIO(raw)).convert('RGBA'))
    assert meta['version'] == version and 'opacity' not in meta
    assert meta['means']['files'] == ['means_l.webp', 'means_u.webp']
    assert all(a <= b for a, b in zip(meta['means']['mins'], meta['means']['maxs']))
    shapes = {images[n].shape for n in names if n != 'shN_centroids.webp'}
    assert len(shapes) == 1
    h, w, _ = shapes.pop()
    assert w % 4 == h % 4 == 0 and meta['count'] <= w * h
    for key in ('scales', 'sh0', 'shN'):
        if key in meta:
            assert len(meta[key]['codebook']) == 256
    for name in names:
        alpha = images[name].reshape(-1, 4)[: meta['count'], 3]
        if name == 'quats.webp' and version == 2:
            assert alpha.min() >= 252
        else:
            assert name == 'sh0.webp' or (alpha == 255).all()
    if 'shN' in meta:
        sh, c = meta['shN'], COEFFS[meta['shN']['bands']]
        assert images['shN_centroids.webp'].shape == (-(-sh['count'] // 64), 64 * c, 4)
        label = images['shN_labels.webp'].reshape(-1, 4)[: meta['count']].astype(int)
        assert (label[:, 0] + 256 * label[:, 1] + 65536 * label[:, 2]).max() < sh['count'] <= 65536
    return meta, images


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('degree', [0, 3])
def test_round_trip(tmp_path, degree, version):
    n = 20011  # not a multiple of anything: the last row is not full
    src, got, meta, order = there_and_back(tmp_path, columns(n, degree), version)
    checked, images = check_file(tmp_path / 'out.sog', version)
    h, w, _ = images['means_l.webp'].shape
    assert meta == checked and meta['count'] == n and n % w and ('shN' in meta) == (degree > 0)

    # positions: half a step of 1/65535 of the range, in the logarithm
    x = src.xyz[order].astype(np.float64)
    step = np.subtract(meta['means']['maxs'], meta['means']['mins']) / 65535
    assert (np.abs(got.xyz - x) <= (1 + np.abs(x)) * step * 0.51 + 1e-6).all()

    q = src.quat[order].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    angle = np.degrees(2 * np.arccos(np.clip(np.abs((q * got.quat).sum(1)), 0, 1)))
    assert angle.max() < 1.25 and np.sqrt((angle**2).mean()) < (0.45 if version == 2 else 0.75)

    for a, b in ((src.scale, got.scale), (src.dc, got.dc)):
        err = np.abs(a[order] - b)
        assert np.sqrt((err**2).mean()) < 0.01 * a.std() and err.max() < 0.3 * a.std()
    want = sigmoid(src.opacity[order])
    if version == 2:
        assert np.abs(want - got.opacity).max() < 0.51 / 255
    else:
        assert np.abs(np.sqrt(want) - np.sqrt(got.opacity)).max() < 0.51 / 204

    if degree:
        rest = src.rest(order)
        assert rest.shape == got.rest.shape == (n, 45)
        assert np.sqrt(((rest - got.rest) ** 2).mean()) < 0.006  # the noise is 0.005; mixed up values would give 0.28


@pytest.mark.parametrize('version', [2, 3])
def test_layout_as_specified(tmp_path, version):
    """Bytes decoded by the formulas of the specification, not by read_sog."""
    c = columns(500, 2)
    c['opacity'][:5] = -200, 200, 0, 3e38, -3e38
    src, _, _, order = there_and_back(tmp_path, c, version)
    meta, images = check_file(tmp_path / 'out.sog', version)
    modes = images['quats.webp'].reshape(-1, 4)[:500, 3]
    assert version == 3 or set(modes) == {252, 253, 254, 255}
    # one of every kind that version 2 knows
    for i in {0, 77, 499, *(int(np.flatnonzero(modes == m)[0]) for m in set(modes))}:
        g = order[i]
        px = lambda name: images[name][divmod(i, images[name].shape[1])].astype(int)
        code = px('means_u.webp')[1] << 8 | px('means_l.webp')[1]
        y = meta['means']['mins'][1] + (meta['means']['maxs'][1] - meta['means']['mins'][1]) * code / 65535
        assert np.sign(y) * (np.exp(abs(y)) - 1) == pytest.approx(src.xyz[g, 1], abs=2e-3)
        r, gr, b, a = (float(v) for v in px('quats.webp'))
        if version == 2:
            q = [(v / 255 - 0.5) * 2 / np.sqrt(2) for v in (r, gr, b)]
            q.insert(int(a) - 252, np.sqrt(max(0, 1 - sum(v * v for v in q))))
        else:
            q = [(v - 128) / 127 for v in (r, gr, b)]
            t = np.sqrt(sum(v * v for v in q))
            q = [np.cos(np.pi / 2 * t), *(v * np.sin(np.pi / 2 * t) / t for v in q)]
        assert abs(np.dot(q, src.quat[g] / np.linalg.norm(src.quat[g]))) > 0.9999
        label = px('shN_labels.webp')
        label = label[0] + (label[1] << 8) + (label[2] << 16)
        for k in range(8):
            texel = images['shN_centroids.webp'][label // 64, label % 64 * 8 + k]
            for ch in range(3):
                assert meta['shN']['codebook'][texel[ch]] == pytest.approx(c[f'f_rest_{ch * 8 + k}'][g], abs=0.06)
    alpha = {int(g): int(images['sh0.webp'].reshape(-1, 4)[i, 3]) for i, g in enumerate(order)}
    assert [alpha[g] for g in range(5)] == ([0, 255, 128, 255, 0] if version == 2 else [0, 204, 144, 204, 0])


def test_colours_survive_where_opacity_is_zero(tmp_path):
    c = columns(3000, 0)
    c['opacity'][:] = -100
    src, got, _, order = there_and_back(tmp_path, c)
    assert (got.opacity == 0).all() and np.abs(got.dc - src.dc[order]).max() < 0.3


def test_values_that_are_not_finite(tmp_path):
    c = columns(1000, 3)
    c['x'][3], c['f_rest_44'][500], c['scale_1'][999], c['rot_0'][3] = np.nan, np.inf, np.inf, np.nan
    src, got, meta, order = there_and_back(tmp_path, c)
    assert src.dropped == 3 and meta['count'] == len(got.xyz) == 997
    left = np.delete(np.arange(1000), [3, 500, 999])
    np.testing.assert_array_equal(src.rest(np.arange(997))[:, 0], c['f_rest_0'][left])
    np.testing.assert_allclose(got.xyz[:, 0], c['x'][left][order], atol=0.01)


def test_infinities_with_a_meaning(tmp_path):
    c = columns(1000, 0)
    c['opacity'][:2], c['scale_2'][2] = (np.inf, -np.inf), -np.inf
    src, got, _, order = there_and_back(tmp_path, c)
    place = np.argsort(order)
    assert src.dropped == 0 and got.opacity[place[:2]].tolist() == [1, 0]
    assert np.exp(got.scale[place[2], 2]) < 1e-8 and got.scale[place[2], :2] == pytest.approx(src.scale[2, :2], abs=0.1)
    c['opacity'][3] = np.nan
    assert loom_sog.read_ply(write_ply(tmp_path / 'nan.ply', c)).dropped == 1


@pytest.mark.parametrize('version', [2, 3])
def test_antialiased(tmp_path, version):
    _, got, meta, _ = there_and_back(tmp_path, columns(50, 0), version, ['by a trainer', 'SplatRenderMode: mip'])
    assert meta['model'] == 'antialiased' and got.antialiased
    _, got, meta, _ = there_and_back(tmp_path, columns(50, 0), version, ['SplatRenderMode: default'])
    assert 'model' not in meta and not got.antialiased


def test_size_of_the_largest(tmp_path):
    c = columns(60000, 0)
    src, got, _, order = there_and_back(tmp_path, c)
    want, err = src.scale[order], np.abs(np.expm1(got.scale - src.scale[order]))
    largest = want >= np.quantile(want, 0.999)
    assert err[largest].mean() < 0.025 and err[largest].max() < 0.12 and err.mean() < 0.02


@pytest.mark.parametrize('degree', [0, 3])
def test_one_gaussian(tmp_path, degree):
    c = columns(1, degree)
    c |= {f'rot_{i}': np.zeros(1, np.float32) for i in range(4)}  # no direction at all: not turned
    src, got, meta, _ = there_and_back(tmp_path, c)
    check_file(tmp_path / 'out.sog')
    assert meta['count'] == 1 and got.quat[0] == pytest.approx([1, 0, 0, 0], abs=0.003)  # version 2 has no exact 0
    for a, b in ((src.xyz, got.xyz), (src.scale, got.scale), (src.dc, got.dc)):
        np.testing.assert_allclose(a, b, rtol=1e-5)
    if degree:
        np.testing.assert_allclose(got.rest, src.rest(np.arange(1)), atol=1e-6)


def test_fewer_bands(tmp_path):
    c = columns(300, 3)
    path = write_ply(tmp_path / 'a.ply', c)
    one = loom_sog.read_ply(path, 1)
    assert one.degree == 1
    np.testing.assert_array_equal(one.rest(np.arange(300)), np.stack([c[f'f_rest_{i}'] for i in (0, 1, 2, 15, 16, 17, 30, 31, 32)], 1))
    for i in range(45):
        if i % 15 >= 3:
            c[f'f_rest_{i}'][:] = 0
    assert loom_sog.read_ply(write_ply(tmp_path / 'b.ply', c), 3).degree == 1  # empty bands are not stored
    assert loom_sog.read_ply(write_ply(tmp_path / 'c.ply', columns(9, 1)), 3).degree == 1  # never more than there is


def test_step(tmp_path):
    c = columns(2000, 1)
    c['y'][7] = np.nan
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    env |= {
        'LOOM_IN_SPLAT': write_ply(tmp_path / 'splat.ply', c),
        'LOOM_OUT': str(tmp_path),
        'LOOM_P_SH_DEGREE': '3',
        'LOOM_P_VERSION': '2',
        'LOOM_DEVICE': 'cpu',
    }
    env |= {'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib')}
    (tmp_path / 'splat.sog.part').write_bytes(b'left by a run that was killed')
    run = subprocess.run([sys.executable, os.path.join(STEP, 'sog.py')], env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout + run.stderr
    assert not (tmp_path / 'splat.sog.part').exists()
    assert check_file(tmp_path / 'splat.sog')[0]['count'] == 1999
    assert '@loom metric gaussians 1999' in run.stdout and '@loom warn 1 of 2,000' in run.stdout


def test_takes_the_size_of_the_mesh(tmp_path):
    """With mesh.json of the collision mesh the splat gets the same real size: places and sizes, nothing else."""
    c = columns(500, 0)
    (tmp_path / 'mesh.json').write_text(json.dumps({'splat_to_mesh': {'scale': 2.5, 'rotate_z_deg': 180}}))
    env = os.environ | {'LOOM_IN_SPLAT': write_ply(tmp_path / 'a.ply', c), 'LOOM_IN_SIZE': str(tmp_path / 'mesh.json'), 'LOOM_OUT': str(tmp_path)}
    env |= {'LOOM_P_SH_DEGREE': '3', 'LOOM_P_VERSION': '2', 'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib')}
    subprocess.run([sys.executable, os.path.join(STEP, 'sog.py')], env=env, check=True, timeout=120)
    big = loom_sog.read_sog(tmp_path / 'splat.sog')[0]
    loom_sog.write_sog(tmp_path / 'plain.sog', loom_sog.read_ply(str(tmp_path / 'a.ply'), 3))
    plain = loom_sog.read_sog(tmp_path / 'plain.sog')[0]
    assert np.allclose(np.sort(big.xyz, 0), np.sort(plain.xyz, 0) * 2.5, atol=0.02 * np.abs(big.xyz).max(0))
    assert np.allclose(np.median(big.scale, 0), np.median(plain.scale, 0) + np.log(2.5), atol=0.05)
    assert np.allclose(np.sort(big.opacity), np.sort(plain.opacity), atol=0.01)


def test_files_that_are_not_splats(tmp_path):
    """One plain line each, from the library and from the step."""
    whole = open(write_ply(tmp_path / 'whole.ply', columns(50, 0)), 'rb').read()
    c = columns(50, 0)
    write_ply(tmp_path / 'cloud.ply', {k: c[k] for k in 'xyz'})
    write_ply(tmp_path / 'grey.ply', {k: v for k, v in c.items() if not k.startswith('f_dc')})
    write_ply(tmp_path / 'none.ply', {k: v[:0] for k, v in c.items()})
    write_ply(tmp_path / 'packed.ply', {'x': c['x'], 'packed_position': c['x']})
    (tmp_path / 'text.ply').write_bytes(b'hello')
    (tmp_path / 'empty.ply').write_bytes(b'')
    (tmp_path / 'cut.ply').write_bytes(whole[:-100])
    (tmp_path / 'head.ply').write_bytes(whole[:60])
    (tmp_path / 'type.ply').write_bytes(whole.replace(b'property float x', b'property thing x'))
    (tmp_path / 'other.ply').write_bytes(whole.replace(b'element vertex', b'element corner'))
    damaged = {k: 'not a .ply file, or a damaged one' for k in ('text', 'empty', 'cut', 'head', 'type')}
    lacking = {'cloud': 'may be a point cloud', 'grey': 'no colours', 'none': 'no Gaussians', 'other': 'no Gaussians', 'packed': 'a compressed .ply'}
    for name, why in (damaged | lacking).items():
        with pytest.raises(SystemExit, match=f'^{name}.ply: .*{why}'):
            loom_sog.read_ply(str(tmp_path / f'{name}.ply'))
    write_ply(tmp_path / 'odd.ply', c | {'f_rest_0': c['x']})
    for name, why in (('cloud', 'point cloud'), ('odd', '1 f_rest values')):
        env = os.environ | {'LOOM_IN_SPLAT': str(tmp_path / f'{name}.ply'), 'LOOM_OUT': str(tmp_path), 'LOOM_P_SH_DEGREE': '3', 'LOOM_P_VERSION': '2'}
        env |= {'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib')}
        run = subprocess.run([sys.executable, os.path.join(STEP, 'sog.py')], env=env, capture_output=True, text=True, timeout=120)
        assert run.returncode == 1 and why in run.stderr and 'Traceback' not in run.stderr
