"""modules/trainers/gsplat/common.py: splat.ply holds every value in its place."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


def test_splat_ply_round_trip(tmp_path):
    torch = pytest.importorskip('torch')
    plyfile = pytest.importorskip('plyfile')
    spec = importlib.util.spec_from_file_location('gsplat_common', Path(__file__).parent.parent / 'modules/trainers/gsplat/common.py')
    common = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(common)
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
