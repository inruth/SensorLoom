"""modules/dataset/holdout_split: run the entry script the way the runner does, on a tiny dataset."""

import os
import subprocess
import sys

from colmap_io import read_model, write_text_model

from conftest import ROOT

SCRIPT = os.path.join(ROOT, 'modules', 'dataset', 'holdout_split', 'split.py')


def dataset(root, frames=10, views=2):
    """`frames` capture moments seen by `views` cameras each: images v<k>/<frame>.jpg plus masks."""
    cams = {1: {'id': 1, 'model': 'PINHOLE', 'width': 64, 'height': 48, 'params': [50.0, 50.0, 32.0, 24.0]}}
    imgs, k = [], 0
    for f in range(frames):
        for v in range(views):
            k += 1
            name = f'v{v}/{f:04d}.jpg'
            imgs.append({'id': k, 'camera_id': 1, 'name': name, 'qvec': [1.0, 0.0, 0.0, 0.0], 'tvec': [float(f), 0.0, 0.0]})
            for sub in ('images', 'masks'):
                p = os.path.join(root, sub, name + ('.png' if sub == 'masks' else ''))
                os.makedirs(os.path.dirname(p), exist_ok=True)
                open(p, 'wb').close()
    write_text_model(os.path.join(root, 'sparse', '0'), cams, imgs)


def split(src, out, every=4, group=r'(\d+)\.jpg$', test=''):
    env = dict(
        os.environ, LOOM_ROOT=ROOT, LOOM_IN_DATASET=str(src), LOOM_OUT=str(out), LOOM_P_EVERY=str(every), LOOM_P_GROUP_REGEX=group, LOOM_P_TEST_REGEX=test
    )
    r = subprocess.run([sys.executable, SCRIPT], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return {side: [i['name'] for i in read_model(os.path.join(out, side, 'sparse', '0'))[1]] for side in ('train', 'test')}


def test_moments_stay_together(tmp_path):
    dataset(tmp_path / 'ds')
    s = split(tmp_path / 'ds', tmp_path / 'out')
    assert sorted(s['test']) == ['v0/0000.jpg', 'v0/0004.jpg', 'v0/0008.jpg', 'v1/0000.jpg', 'v1/0004.jpg', 'v1/0008.jpg']
    assert len(s['train']) == 14 and not set(s['train']) & set(s['test'])
    for side in ('train', 'test'):  # images and masks linked, not copied
        for n in s[side]:
            assert os.path.samefile(tmp_path / 'out' / side / 'images' / n, tmp_path / 'ds/images' / n)
            assert os.path.samefile(tmp_path / 'out' / side / 'masks' / (n + '.png'), tmp_path / 'ds/masks' / (n + '.png'))


def test_test_regex_drops_other_views(tmp_path):
    dataset(tmp_path / 'ds')
    s = split(tmp_path / 'ds', tmp_path / 'out', test='^v0/')
    assert sorted(s['test']) == ['v0/0000.jpg', 'v0/0004.jpg', 'v0/0008.jpg']
    assert len(s['train']) == 14  # v1 of held-out moments is used on neither side


def test_rerun_starts_clean(tmp_path):
    dataset(tmp_path / 'ds')
    split(tmp_path / 'ds', tmp_path / 'out', every=2)
    s = split(tmp_path / 'ds', tmp_path / 'out', every=5)
    assert len(s['test']) == 4 and len(s['train']) == 16
