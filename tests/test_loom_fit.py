"""lib/loom_fit.py: size cap, width ladder and the user-set params that fit scripts must keep."""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

import loom_fit

ROOT = Path(__file__).resolve().parent.parent


def test_capped():
    assert loom_fit.capped(1600, 1067, 1200) == (1200, 800)
    assert loom_fit.capped(1000, 500, 1200) == (1000, 500)
    assert loom_fit.capped(1600, 1067, 0) == (1600, 1067)


def test_next_width():
    assert loom_fit.next_width(1600) == 1440
    assert loom_fit.next_width(1500) == 1440
    assert loom_fit.next_width(600) == 480
    assert loom_fit.next_width(480) is None


def test_ply_points(tmp_path):
    p = tmp_path / 'a.ply'
    p.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex 1234\nproperty float x\nend_header\n')
    assert loom_fit.ply_points(p) == 1234
    assert loom_fit.ply_points(tmp_path / 'missing.ply') == 0


def test_dataset_images(tmp_path):
    (tmp_path / 'images' / 'v0').mkdir(parents=True)
    for k in range(3):
        Image.new('RGB', (64, 48)).save(tmp_path / 'images' / 'v0' / f'{k}.jpg')
    assert loom_fit.dataset_images(str(tmp_path)) == (3, 64, 48)
    with pytest.raises(SystemExit):
        loom_fit.dataset_images(str(tmp_path / 'empty'))


def test_images_that_are_not_there_yet(monkeypatch):
    monkeypatch.setitem(loom_fit.E, 'LOOM_FIT_IMAGES', '300 3840 2160')
    assert loom_fit.dataset_images('/nowhere') == (300, 3840, 2160)


DEFAULTS = {
    'gsplat': {'strategy': 'default', 'cap_max': 1000000, 'max_gaussians': 0, 'grow_grad2d': 0.0002, 'pack_pictures': 'auto'},
    'inria3dgs': {'densify_grad_threshold': 0.0002},
    '3dgut': {},
}


def run_fit(trainer, vram, images='140 1738 1102', ram=9000, more={}, **params):
    """What a trainer's fit script says with this much graphics memory: (set, need)."""
    p = {'max_width': 960, 'data_device': 'cpu', 'densify_until_iter': 15000, **DEFAULTS[trainer], **params}
    env = {**os.environ, **{f'LOOM_P_{k.upper()}': str(v) for k, v in p.items()}, 'PYTHONPATH': str(ROOT / 'lib'), 'LOOM_DEVICE': 'cuda'}
    env.update(LOOM_MEM_RAM_MB=str(ram), LOOM_MEM_VRAM_MB=str(vram), LOOM_IN_DATASET='-', LOOM_FIT_IMAGES=images, **more)
    out = subprocess.run([sys.executable, ROOT / f'modules/trainers/{trainer}/fit.py'], env=env, capture_output=True, text=True, check=True).stdout
    said = [line.split() for line in out.splitlines() if line.startswith('@loom ')]
    return {x[2]: x[3] for x in said if x[1] == 'set'}, {x[2]: int(x[3]) for x in said if x[1] == 'need'}


def gsplat_fit(vram, **params):
    return run_fit('gsplat', vram, **params)[0]


@pytest.mark.parametrize(
    'trainer, until, measured',
    [('gsplat', 5000, 1904), ('gsplat', 15000, 4762), ('inria3dgs', 12000, 2906), ('3dgut', 15000, 5116)],
)
def test_graphics_memory_estimate_is_near_what_runs_used(trainer, until, measured):
    need = run_fit(trainer, 7000, densify_until_iter=until)[1]['vram']
    assert 0.95 * measured < need < 1.3 * measured


def test_pictures_leave_the_graphics_card_when_the_scene_needs_the_room():
    assert run_fit('inria3dgs', 3000, max_width=1920, data_device='cuda')[0]['data_device'] == 'cpu'
    assert run_fit('gsplat', 3000, max_width=1920, data_device='cuda')[0]['data_device'] == 'cpu'
    assert run_fit('gsplat', 23000, max_width=1920, data_device='cuda')[0]['data_device'] == 'cuda'


def test_gsplat_stops_growing_when_the_graphics_card_is_full():
    assert 2_500_000 < int(gsplat_fit(6990)['max_gaussians']) < 3_000_000  # ran out at 3.0 M on this card
    assert int(gsplat_fit(3000)['max_gaussians']) < 1_100_000
    assert gsplat_fit(6990, max_gaussians=500000)['max_gaussians'] == '500000'
    assert gsplat_fit(0)['max_gaussians'] == '0'  # not known how much there is: no limit


def test_gsplat_rather_moves_the_pictures_than_have_fewer_gaussians():
    many = {'max_width': 1920, 'data_device': 'cuda'}
    s = run_fit('gsplat', 21000, images='2000 1920 1080', ram=24000, **many)[0]
    assert s['data_device'] == 'cpu' and int(s['max_gaussians']) > 9_000_000
    s = run_fit('gsplat', 21000, images='2000 1920 1080', ram=9000, **many)[0]
    assert s['data_device'] == 'cuda' and s['max_width'] == '1920'


def test_gsplat_packs_the_pictures_before_it_shrinks_them():
    long_video = {'images': '2824 1440 1440', 'ram': 7300}
    assert run_fit('gsplat', 6700)[0]['pack_pictures'] == 'auto'  # fits as it is
    s, need = run_fit('gsplat', 6700, **long_video)
    assert s['pack_pictures'] == 'yes' and s['max_width'] == '960' and need['ram'] < 7300
    s = run_fit('gsplat', 6700, pack_pictures='no', **long_video)[0]
    assert s['pack_pictures'] == 'no' and s['max_width'] == '600'
    s = run_fit('gsplat', 6700, images='9000 1440 1440', ram=7300)[0]
    assert s['pack_pictures'] == 'yes' and 480 <= int(s['max_width']) < 960  # even packed too many


def test_gsplat_packing_with_values_set_by_the_user_and_after_a_failure():
    long_video = {'images': '2824 1440 1440', 'ram': 7300}
    s = run_fit('gsplat', 6700, more={'LOOM_PINNED': 'pack_pictures'}, **long_video)[0]
    assert s['pack_pictures'] == 'yes'  # "auto" set by hand is still a choice to make
    s = run_fit('gsplat', 6700, more={'LOOM_PINNED': 'data_device'}, data_device='cuda', **long_video)[0]
    assert s['pack_pictures'] == 'auto' and int(s['max_width']) < 960  # on the graphics card they are never packed
    failed = {'LOOM_ATTEMPT': '2', 'LOOM_RETRY_REASON': 'ram'}
    s = run_fit('gsplat', 6700, more=failed)[0]
    assert s['pack_pictures'] == 'yes' and s['max_width'] == '960'
    s = run_fit('gsplat', 6700, more=failed, pack_pictures='yes')[0]
    assert int(s['max_width']) < 960
    s = run_fit('gsplat', 23000, more=failed, data_device='cuda')[0]
    assert s['pack_pictures'] == 'auto' and int(s['max_width']) < 960


def mesh_fit(tmp_path, vram, ram=12000, gaussians=1_000_000, device='cuda', reason='', attempt=1, more={}, **params):
    """What the collision mesh's fit script says: (set, need)."""
    splat = tmp_path / 'splat.ply'
    splat.write_bytes(b'ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float x\nend_header\n' % gaussians)
    p = {'voxels': 250, 'views': 900, **params}
    env = {**os.environ, **{f'LOOM_P_{k.upper()}': str(v) for k, v in p.items()}, 'PYTHONPATH': str(ROOT / 'lib'), 'LOOM_DEVICE': device}
    env.update(LOOM_MEM_RAM_MB=str(ram), LOOM_MEM_VRAM_MB=str(vram), LOOM_IN_SPLAT=str(splat), LOOM_ATTEMPT=str(attempt), LOOM_RETRY_REASON=reason, **more)
    out = subprocess.run([sys.executable, ROOT / 'modules/optimize/collision_mesh/fit.py'], env=env, capture_output=True, text=True, check=True).stdout
    said = [line.split() for line in out.splitlines() if line.startswith('@loom ')]
    return {x[2]: int(x[3]) for x in said if x[1] == 'set'}, {x[2]: int(x[3]) for x in said if x[1] == 'need'}


def test_mesh_keeps_its_cells_when_there_is_room(tmp_path):
    s, need = mesh_fit(tmp_path, 7000)
    assert s == {'voxels': 250, 'views': 900} and need['ram'] < 12000 and need['vram'] < 7000
    # the depth pictures and the surface are not in RAM at the same time
    assert need['ram'] == mesh_fit(tmp_path, 7000, views=100)[1]['ram']


@pytest.mark.parametrize('gaussians', [200_000, 3_000_000, 6_000_000])
def test_mesh_fits_small_memory(tmp_path, gaussians):
    for vram, ram in ((7000, 5000), (4500, 9000), (5000, 3500)):
        s, need = mesh_fit(tmp_path, vram, ram, gaussians)
        assert 8 <= s['voxels'] <= 250 and 50 <= s['views'] <= 900
        assert need['ram'] <= ram and need['vram'] <= vram
    assert mesh_fit(tmp_path, 4500, gaussians=6_000_000)[0]['voxels'] < mesh_fit(tmp_path, 4500)[0]['voxels']  # a large splat needs the room


def test_mesh_halves_once_per_retry(tmp_path):
    """The runner passes on what the attempt before was lowered to."""
    second = mesh_fit(tmp_path, 7000, reason='vram', attempt=2)[0]
    assert second == {'voxels': 125, 'views': 900}
    assert mesh_fit(tmp_path, 7000, reason='vram', attempt=3, **second)[0] == {'voxels': 62, 'views': 900}
    assert mesh_fit(tmp_path, 7000, reason='ram', attempt=2)[0] == {'voxels': 125, 'views': 900}  # the surface needed most
    assert mesh_fit(tmp_path, 7000, reason='ram', attempt=2, voxels=30)[0] == {'voxels': 30, 'views': 450}  # the pictures did
    assert mesh_fit(tmp_path, 7000, reason='ram', attempt=2, voxels=8, views=60)[0] == {'voxels': 8, 'views': 50}


def test_mesh_on_the_cpu_has_its_grid_in_ram(tmp_path):
    s, cpu = mesh_fit(tmp_path, 0, device='cpu')
    assert s == {'voxels': 16, 'views': 150} and 'vram' not in cpu
    assert cpu['ram'] > mesh_fit(tmp_path, 7000, voxels=16, views=150)[1]['ram']
    assert mesh_fit(tmp_path, 0, device='cpu', voxels=1, views=60)[0] == {'voxels': 1, 'views': 60}


def test_set_param_keeps_pinned(monkeypatch, capsys):
    monkeypatch.setenv('LOOM_PINNED', 'max_width')
    monkeypatch.setenv('LOOM_P_MAX_WIDTH', '1600')
    fit = importlib.reload(loom_fit)
    fit.set_param('max_width', 1200)  # set by the user: kept
    fit.set_param('batch', 2)
    out = capsys.readouterr()
    assert out.out == '@loom set batch 2\n'
    assert 'kept 1600' in out.err
    monkeypatch.delenv('LOOM_PINNED')
    importlib.reload(loom_fit)
