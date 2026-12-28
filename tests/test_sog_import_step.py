"""The step modules/optimize/sog_import: .ply -> .sog -> .ply, and files that are broken or made to do harm."""

import io
import json
import os
import subprocess
import sys
import zipfile

import numpy as np
import pytest

for needed in ('torch', 'plyfile', 'PIL'):
    pytest.importorskip(needed)
import loom_sog  # noqa: E402
from PIL import Image  # noqa: E402
from plyfile import PlyData  # noqa: E402
from test_loom_sog import columns, write_ply  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STEP = os.path.join(ROOT, 'modules/optimize/sog_import/unsog.py')


def run_step(sog, out):
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    env |= {'LOOM_IN_SOG': str(sog), 'LOOM_OUT': str(out), 'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': os.path.join(ROOT, 'lib')}
    return subprocess.run([sys.executable, STEP], env=env, capture_output=True, text=True, timeout=120)


def make(tmp_path, n=500, degree=1, version=2, comments=(), change=None):
    c = columns(n, degree)
    if change:
        change(c)
    src = loom_sog.read_ply(write_ply(tmp_path / 'in.ply', c, comments))
    loom_sog.write_sog(str(tmp_path / 'a.sog'), src, version=version)
    return src, tmp_path / 'a.sog'


def rewrite(path, meta=None, **files):
    """The same .sog with a changed description, or other bytes for a member (None: without it)."""
    with zipfile.ZipFile(path) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    if meta:
        about = json.loads(parts['meta.json'])
        meta(about)
        parts['meta.json'] = json.dumps(about).encode()
    parts |= {k.replace('__', '.'): v for k, v in files.items()}
    out = path.with_name('changed.sog')
    with zipfile.ZipFile(out, 'w') as z:
        for name, data in parts.items():
            if data is not None:
                z.writestr(name, data)
    return out


@pytest.mark.parametrize('version', [2, 3])
@pytest.mark.parametrize('degree', [0, 1, 3])
def test_there_and_back(tmp_path, version, degree):
    src, sog = make(tmp_path, 3001, degree, version, ['SplatRenderMode: mip'], lambda c: c['opacity'].__setitem__(slice(2), [90, -90]))
    out = tmp_path / 'out'
    out.mkdir()
    (out / 'splat.ply.part').write_bytes(b'left by a run that was killed')
    run = run_step(sog, out)
    assert run.returncode == 0, run.stderr
    assert '@loom metric gaussians 3001\n' in run.stdout and [p.name for p in out.iterdir()] == ['splat.ply']
    names = [p.name for p in PlyData.read(out / 'splat.ply')['vertex'].properties]
    d = {0: 0, 1: 9, 3: 45}[degree]
    want = ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0', 'f_dc_1', 'f_dc_2', *(f'f_rest_{i}' for i in range(d)), 'opacity']
    assert names == [*want, 'scale_0', 'scale_1', 'scale_2', 'rot_0', 'rot_1', 'rot_2', 'rot_3']  # as every 3DGS program expects them
    got, order = loom_sog.read_ply(str(out / 'splat.ply')), loom_sog.morton_order(src.xyz)
    assert got.antialiased and got.degree == degree and got.dropped == 0
    assert np.abs(got.xyz - src.xyz[order]).max() < 0.01 * np.abs(src.xyz).max()
    assert np.sqrt(((got.scale - src.scale[order]) ** 2).mean()) < 0.03 and np.sqrt(((got.dc - src.dc[order]) ** 2).mean()) < 0.03
    alpha = lambda x: 1 / (1 + np.exp(-x.astype(float)))
    assert np.abs(alpha(got.opacity) - alpha(src.opacity[order])).max() < 0.006
    q = src.quat[order] / np.linalg.norm(src.quat[order], axis=1, keepdims=True)
    assert np.abs((q * got.quat).sum(1)).min() > 0.9999
    if degree:
        rows = np.arange(3001)
        assert np.sqrt(((got.rest(rows) - src.rest(rows)[order]) ** 2).mean()) < 0.01
    # and once more: what was rounded once stays as it is
    loom_sog.write_sog(str(tmp_path / 'b.sog'), got, version=version)
    a, b = loom_sog.read_sog(sog)[0], loom_sog.read_sog(tmp_path / 'b.sog')[0]
    assert np.allclose(np.sort(a.opacity), np.sort(b.opacity), atol=1e-6) and np.allclose(np.sort(a.dc, 0), np.sort(b.dc, 0), atol=1e-5)


def picture(w, h, alpha=255):
    f = io.BytesIO()
    Image.fromarray(np.full((h, w, 4), alpha, np.uint8)).save(f, 'WEBP', lossless=True)
    return f.getvalue()


def test_broken_files(tmp_path):
    """Each says what is wrong, in one line that starts with the name of the file."""
    _, sog = make(tmp_path)
    data = sog.read_bytes()
    (tmp_path / 'cut.sog').write_bytes(data[: len(data) // 2])
    (tmp_path / 'text.sog').write_bytes(b'hello')
    with zipfile.ZipFile(tmp_path / 'other.sog', 'w') as z:
        z.writestr('readme.txt', 'hi')
    for name, why in (('cut', 'zip archive'), ('text', 'zip archive'), ('other', 'no meta.json')):
        with pytest.raises(ValueError, match=f'^{name}.sog: .*{why}'):
            loom_sog.open_sog(tmp_path / f'{name}.sog')

    def fails(why, meta=None, **files):
        with pytest.raises(ValueError, match=f'^changed.sog: .*{why}'):
            loom_sog.open_sog(rewrite(sog, meta, **files))

    fails('version 7; versions 2 and 3', lambda m: m.update(version=7))
    fails('early .sog without a version', lambda m: m.pop('version'))
    fails('not as the .sog format', lambda m: m.pop('means'))
    fails('not as the .sog format', lambda m: m['scales'].update(files=7))
    fails('not as the .sog format', lambda m: m.pop('count'))
    fails('no Gaussians', lambda m: m.update(count=0))
    fails('no Gaussians', lambda m: m.update(count='many'))
    fails('at most', lambda m: m.update(count=10**12))
    fails('too small', lambda m: m.update(count=100_000))
    fails('is missing', scales__webp=None)
    fails('is missing', lambda m: m['quats'].update(files=['../../../etc/passwd']))  # looked up in the archive, never on the disk
    fails('is damaged', quats__webp=b'RIFF nothing')
    fails('rotations', quats__webp=picture(24, 24, 100))
    fails('tables', lambda m: m['scales'].update(codebook=[1, 2]))
    fails('tables', lambda m: m['sh0'].update(codebook=['a'] * 256))
    fails('tables', lambda m: m['means'].update(mins=[0, 0, float('nan')]))
    fails('out of all bounds', lambda m: m['means'].update(maxs=[1, 1, 900]))
    fails('view-dependent colours', lambda m: m['shN'].update(bands=9))
    fails('wrong size', lambda m: m['shN'].update(bands=2))
    fails('do not belong together', lambda m: m['shN'].update(count=1))
    fails('cannot be read', meta__json=b'{"version": 2,')


def test_absurd_sizes(tmp_path):
    """A small file that would unpack to gigabytes is refused before it is unpacked."""
    _, sog = make(tmp_path)
    with zipfile.ZipFile(sog) as z:
        parts = {n: z.read(n) for n in z.namelist()}
    bomb = tmp_path / 'bomb.sog'
    with zipfile.ZipFile(bomb, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('meta.json', b' ' * (1 << 23) + parts['meta.json'])
    assert bomb.stat().st_size < 20_000
    with pytest.raises(ValueError, match='far too large'):
        loom_sog.open_sog(bomb)


def test_too_many_pixels(tmp_path, monkeypatch):
    _, sog = make(tmp_path)
    monkeypatch.setattr(loom_sog, 'MOST', 1000)
    with pytest.raises(ValueError, match='scales.webp in it is far too large'):
        loom_sog.open_sog(rewrite(sog, scales__webp=picture(40, 40)))


def test_what_a_ply_cannot_say(tmp_path, capsys):
    """Version 3 knows a fourth band and Gaussians that are more than opaque."""
    src, sog = make(tmp_path, 300, 3, 3)
    with zipfile.ZipFile(sog) as z:
        meta = json.loads(z.read('meta.json'))
        rgba = np.array(Image.open(io.BytesIO(z.read('shN_centroids.webp'))).convert('RGBA'))
        sh0 = np.array(Image.open(io.BytesIO(z.read('sh0.webp'))).convert('RGBA'))
    h = len(rgba)
    wide = np.zeros((h, 64 * 24, 4), np.uint8)
    wide.reshape(h, 64, 24, 4)[:, :, :15] = rgba.reshape(h, 64, 15, 4)
    sh0[0, 0, 3] = 255

    def webp(a):
        f = io.BytesIO()
        Image.fromarray(a).save(f, 'WEBP', lossless=True, exact=True)
        return f.getvalue()

    got, _ = loom_sog.open_sog(rewrite(sog, lambda m: m['shN'].update(bands=4), shN_centroids__webp=webp(wide), sh0__webp=webp(sh0)))
    said = capsys.readouterr().out
    assert '@loom warn 1 Gaussians are more than opaque' in said and '(band 4)' in said
    plain, _ = loom_sog.open_sog(sog)
    rows = np.arange(300)
    assert got.degree == 3 and np.array_equal(got.rest(rows), plain.rest(rows)) and np.isfinite(got.opacity).all()
    assert meta['version'] == 3


def test_step_says_what_is_wrong(tmp_path):
    (tmp_path / 'x.sog').write_bytes(b'PK nonsense')
    run = run_step(tmp_path / 'x.sog', tmp_path)
    assert run.returncode == 1 and run.stderr.startswith('x.sog: not a .sog file') and 'Traceback' not in run.stderr
    assert not (tmp_path / 'splat.ply').exists()


def test_no_room_on_the_disk(tmp_path, monkeypatch):
    src, _ = make(tmp_path)
    monkeypatch.setattr(loom_sog.shutil, 'disk_usage', lambda p: type('Usage', (), {'free': 1000}))
    with pytest.raises(ValueError, match='of the disk are free'):
        loom_sog.write_ply(str(tmp_path / 'b.ply'), src)
    assert not list(tmp_path.glob('b.ply*'))


def test_more_gaussians_than_the_file_can_hold(tmp_path):
    _, sog = make(tmp_path)
    with pytest.raises(ValueError, match='far more than fit in a file of its size'):
        loom_sog.open_sog(rewrite(sog, lambda m: m.update(count=5_000_000)))


@pytest.mark.parametrize('how', [zipfile.ZIP_LZMA, zipfile.ZIP_BZIP2])
def test_other_ways_of_packing(tmp_path, how):
    _, sog = make(tmp_path)
    with zipfile.ZipFile(sog) as old, zipfile.ZipFile(tmp_path / 'b.sog', 'w', how) as new:
        for name in old.namelist():
            new.writestr(name, old.read(name))
    with pytest.raises(ValueError, match='^b.sog: .*packed in an unknown way'):
        loom_sog.open_sog(tmp_path / 'b.sog')
