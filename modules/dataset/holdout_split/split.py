"""colmap_dataset -> train/ and test/ colmap_datasets (text model, images and masks symlinked)."""

import os
import re
import shutil
import sys

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom
from colmap_io import read_model, write_text_model, link_tree

E = os.environ
SRC, OUT = E['LOOM_IN_DATASET'], E['LOOM_OUT']
every, rx = int(E['LOOM_P_EVERY']), re.compile(E['LOOM_P_GROUP_REGEX'])
test_rx = re.compile(E['LOOM_P_TEST_REGEX']) if E.get('LOOM_P_TEST_REGEX') else None
cams, imgs, pts = read_model(os.path.join(SRC, 'sparse/0'))


def group(name):
    m = rx.search(os.path.basename(name))
    if not m:
        sys.exit(f'group_regex does not match {name}')
    return int(m.group(1)) if m.group(1).isdigit() else m.group(1)


groups = sorted({group(i['name']) for i in imgs})
test_groups = set(groups[::every])
for side in ('train', 'test'):  # rerun / resume: start from empty folders
    shutil.rmtree(os.path.join(OUT, side), ignore_errors=True)
for side, keep in (('train', lambda g: g not in test_groups), ('test', lambda g: g in test_groups)):
    sel = [i for i in imgs if keep(group(i['name']))]
    if test_rx and side == 'test':  # other images of held-out moments go to neither side
        sel = [i for i in sel if test_rx.search(i['name'])]
    d = os.path.join(OUT, side)
    write_text_model(os.path.join(d, 'sparse/0'), cams, sel, pts)
    names = [i['name'] for i in sel]
    link_tree(os.path.join(SRC, 'images'), os.path.join(d, 'images'), names)
    for k in ('masks', 'sky', 'movers'):
        if os.path.isdir(os.path.join(SRC, k)):
            link_tree(os.path.join(SRC, k), os.path.join(d, k), [n + '.png' for n in names])
    ply = os.path.join(SRC, 'sparse/0/points3D.ply')
    if os.path.exists(ply):
        loom.link(ply, os.path.join(d, 'sparse/0/points3D.ply'))
    print(f'{side}: {len(sel)} images')
print(f'{len(groups)} capture moments, {len(test_groups)} held out (every {every})')
