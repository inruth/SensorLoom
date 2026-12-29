"""modules/trainers/gsplat: splat.ply holds every value in its place; how near the nearest surfaces are and what split_rule does with it."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / 'modules/trainers/gsplat'


def load_common():
    spec = importlib.util.spec_from_file_location('gsplat_common', MODULE / 'common.py')
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
    return common


def test_splat_ply_round_trip(tmp_path):
    torch = pytest.importorskip('torch')
    plyfile = pytest.importorskip('plyfile')
    common = load_common()
    n = 7
    shapes = {'means': (n, 3), 'scales': (n, 3), 'quats': (n, 4), 'opacities': (n,), 'sh0': (n, 1, 3), 'shN': (n, 15, 3)}
    sp = {k: torch.rand(s) for k, s in shapes.items()}
    common.save_ply(str(tmp_path / 'a.ply'), sp)
    v = plyfile.PlyData.read(tmp_path / 'a.ply')['vertex']
    assert len(v) == n and [p.name for p in v.properties][:7] == ['x', 'y', 'z', 'nx', 'ny', 'nz', 'f_dc_0']
    assert np.allclose(v['opacity'], sp['opacities']) and np.allclose(v['rot_3'], sp['quats'][:, 3]) and np.allclose(v['nx'], 0)
    assert plyfile.PlyData.read(tmp_path / 'a.ply').comments == []
    common.save_ply(str(tmp_path / 'mip.ply'), sp, mip=True)  # for programs that draw such a splat with the same filter
    mip = plyfile.PlyData.read(tmp_path / 'mip.ply')
    assert mip.comments == ['SplatRenderMode: mip'] and (mip['vertex'].data == v.data).all()
    back, degree = common.load_ply(str(tmp_path / 'a.ply'), 'cpu')
    assert degree == 3 and all(torch.equal(back[k], sp[k]) for k in shapes)


def test_nearest_surfaces():
    torch = pytest.importorskip('torch')
    common = load_common()
    rng = np.random.default_rng(0)
    wall = lambda n, z: np.c_[rng.uniform(-0.4, 0.4, (n, 2)) * z, np.full(n, z)]
    K = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]], np.float32)
    away = np.diag([-1, 1, -1, 1]).astype(np.float32)  # looks the other way: sees no point, so it does not count
    cams = [('a', np.eye(4, dtype=np.float32), K, 100, 100), ('b', away, K, 100, 100)]
    xyz = lambda *parts: torch.tensor(np.concatenate(parts), dtype=torch.float32)
    assert np.isclose(common.nearest_surfaces(xyz(wall(500, 2.0), wall(500, 30.0)), cams), 2.0)
    # a few stray points right at the camera do not decide it, nor do points outside the picture
    assert np.isclose(common.nearest_surfaces(xyz(wall(500, 2.0), wall(500, 30.0), wall(5, 0.1), [[9, 0, 0.5]] * 200), cams), 2.0)
    assert common.nearest_surfaces(xyz(wall(20, 2.0)), cams) == 0.0
    # a rig whose lenses take turns: the one that looks at the wall is not left out
    assert np.isclose(common.nearest_surfaces(xyz(wall(500, 2.0)), [cams[1], cams[0]] * 300), 2.0)


# train.py as it is, but it says which size gsplat's strategy gets, as a share of the scene's extent
SPY = """
import runpy, sys, gsplat.strategy as s
class Spy(s.DefaultStrategy):
    def initialize_state(self, scene_scale=1.0):
        print('SPLIT', self.grow_scale3d, scene_scale)
        return super().initialize_state(scene_scale)
s.DefaultStrategy = Spy
runpy.run_path(sys.argv[1], run_name='__main__')
"""


def train(dataset, out, **params):
    """One step on the CPU with the module's own defaults."""
    import tomllib

    given = {'iterations': 1, 'data_device': 'cpu', 'pack_pictures': 'no', 'sh_degree': 0} | params
    env = {k: v for k, v in os.environ.items() if not k.startswith('LOOM_')}
    for k, p in tomllib.loads((MODULE / 'module.toml').read_text(encoding='utf-8'))['params'].items():
        v = given.pop(k, p['default'])
        env[f'LOOM_P_{k.upper()}'] = str(int(v) if isinstance(v, bool) else v)
    assert not given
    env |= {'LOOM_ROOT': str(ROOT), 'LOOM_MODULE_DIR': str(MODULE), 'LOOM_IN_DATASET': str(dataset), 'LOOM_OUT': str(out)}
    env |= {'LOOM_DEVICE': 'cpu', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(ROOT / 'lib')}
    return subprocess.run([sys.executable, '-c', SPY, str(MODULE / 'train.py')], env=env, capture_output=True, text=True, timeout=300)


def corridor(path, wall, points=400):
    """Four cameras along 30 units, all looking at a wall this far away. Scene extent: 15 * 1.1."""
    from colmap_io import write_text_model
    from PIL import Image

    rng = np.random.default_rng(0)
    (path / 'images').mkdir(parents=True)
    imgs = []
    for i, x in enumerate((0, 10, 20, 30)):
        Image.fromarray(rng.integers(0, 255, (48, 64, 3), np.uint8)).save(path / 'images' / f'{i}.png')
        imgs.append({'id': i + 1, 'camera_id': 1, 'name': f'{i}.png', 'qvec': [1, 0, 0, 0], 'tvec': [-x, 0, 0]})
    at = np.concatenate([np.c_[x + rng.uniform(-0.4, 0.4, points) * wall, rng.uniform(-0.3, 0.3, points) * wall] for x in (0, 10, 20, 30)])
    pts = np.c_[at, np.full(len(at), wall), np.full((len(at), 3), 128)]
    write_text_model(str(path / 'sparse/0'), {1: {'id': 1, 'model': 'PINHOLE', 'width': 64, 'height': 48, 'params': [64, 64, 32, 24]}}, imgs, pts)
    return path


def test_split_rule(tmp_path):
    for needed in ('tomllib', 'torch', 'gsplat', 'plyfile', 'pycolmap', 'scipy', 'cv2'):
        pytest.importorskip(needed)
    raster = {'win32': 'loom_raster.dll', 'darwin': 'libloom_raster.dylib'}.get(sys.platform, 'libloom_raster.so')
    if not any((ROOT / d / raster).exists() for d in ('bin', 'app/target/release')):
        pytest.skip('loom_raster is not built')
    from gsplat.strategy import DefaultStrategy

    narrow, wide, bare = corridor(tmp_path / 'narrow', 1.0), corridor(tmp_path / 'wide', 10.0), corridor(tmp_path / 'bare', 1.0, points=10)

    def split(dataset, **params):
        run = train(dataset, tmp_path / 'out', **params)
        assert run.returncode == 0, run.stderr
        share, extent = next(x for x in run.stdout.splitlines() if x.startswith('SPLIT')).split()[1:]
        assert float(extent) == pytest.approx(16.5)
        return float(share), run.stdout

    usual = DefaultStrategy().grow_scale3d
    share, log = split(narrow)  # by default nothing changes and nothing is said
    assert share == usual and 'nearest surfaces' not in log
    share, log = split(narrow, split_rule='near')
    assert share * 16.5 == pytest.approx(0.05) and 'nearest surfaces about 1 from the cameras' in log
    assert split(narrow, split_rule='near', near_share=0.1)[0] * 16.5 == pytest.approx(0.1)
    assert split(wide, split_rule='near')[0] == usual  # never coarser than extent
    share, log = split(bare, split_rule='near')
    assert share == usual and 'cannot tell how near' in log
    run = train(narrow, tmp_path / 'refused', split_rule='near', near_share=0)
    assert run.returncode == 1 and 'near_share must be above 0' in run.stderr and 'Traceback' not in run.stderr
