"""colmap_dataset -> same dataset with sky and / or people and vehicles left out (images and sparse/ linked).

Model: OneFormer Swin-T, ADE20K classes (MIT, github.com/SHI-Labs/OneFormer), 200 MB on first use.
masks/<image>.png: 255 = use, 0 = ignore; an existing mask is kept and ANDed.
sky/<image>.png:   255 = sky, which gsplat keeps empty. A few pixels smaller than the sky, so edges are in neither.
movers/<image>.png: 255 = person or vehicle; while training, gsplat lets all pictures vote on them (lib/loom_movers.py).
"""

import os
import shutil
import sys

import loom
import numpy as np
from loom_cv import cv2
import torch
from transformers import OneFormerForUniversalSegmentation, OneFormerProcessor

E = os.environ
SRC, OUT = E['LOOM_IN_DATASET'], os.path.join(E['LOOM_OUT'], 'dataset')
SKY, MOVERS, DIL, BATCH = E['LOOM_P_SKY'] == '1', E['LOOM_P_MOVERS'] == '1', int(E['LOOM_P_DILATE_PX']), int(E['LOOM_P_BATCH'])
MODEL, REVISION = 'shi-labs/oneformer_ade20k_swin_tiny', '05f2812b1eccf9909b3897777450f8d68148cafc'
KINDS = {'person', 'animal', 'car', 'truck', 'bus', 'van', 'minibike', 'bicycle', 'boat', 'ship', 'airplane'}
SIDE = 640  # what the model was trained at
if not SKY and not MOVERS:
    sys.exit('scene_masks: nothing to leave out (set sky and / or movers)')

shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
for d, needed in (('images', True), ('sparse', True), ('sky', not SKY), ('movers', not MOVERS)):
    if needed and os.path.isdir(os.path.join(SRC, d)):  # what an earlier run of this step found stays
        loom.link(os.path.join(SRC, d), os.path.join(OUT, d))
img_root = os.path.join(SRC, 'images')
names = sorted(os.path.relpath(os.path.join(r, f), img_root) for r, _, fs in os.walk(img_root, followlinks=True) for f in fs)

loom.stage('load model')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
where = {'revision': REVISION, 'cache_dir': os.path.join(torch.hub.get_dir(), 'huggingface')}
proc = OneFormerProcessor.from_pretrained(MODEL, **where)
model = OneFormerForUniversalSegmentation.from_pretrained(MODEL, **where).to(dev).eval()
label = {i: n.split(',')[0].strip() for i, n in model.config.id2label.items()}
sky_ids, mover_ids = [i for i, n in label.items() if n == 'sky'], [i for i, n in label.items() if n in KINDS]


def disk(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def write(kind, name, m):
    dst = os.path.join(OUT, kind, name + '.png')
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, m)


loom.stage('detect')
sky_sum, with_movers = 0.0, 0
BATCH = BATCH if dev == 'cuda' else 1
for k in loom.track(range(0, len(names), BATCH), label='batches'):
    part = names[k : k + BATCH]
    imgs = [cv2.imread(os.path.join(img_root, n), cv2.IMREAD_COLOR) for n in part]
    small = [cv2.resize(i, (SIDE, SIDE), interpolation=cv2.INTER_AREA)[..., ::-1].copy() for i in imgs]
    x = proc(images=small, task_inputs=['semantic'] * len(part), return_tensors='pt').to(dev)
    with torch.no_grad(), torch.autocast(dev, enabled=dev == 'cuda'):
        o = model(**x)
    for n, img, seg in zip(part, imgs, proc.post_process_semantic_segmentation(o, target_sizes=[(SIDE, SIDE)] * len(part))):
        h, w = img.shape[:2]
        seg = cv2.resize(seg.cpu().numpy().astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        mp = os.path.join(SRC, 'masks', n + '.png')
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE) if os.path.exists(mp) else np.full((h, w), 255, np.uint8)
        if MOVERS:
            mv = np.isin(seg, mover_ids).astype(np.uint8)
            with_movers += bool(mv.any())
            mv = cv2.dilate(mv, disk(DIL)) if DIL else mv
            m[mv > 0] = 0
            write('movers', n, mv * 255)
        if SKY:
            sky = np.isin(seg, sky_ids).astype(np.uint8)
            sky_sum += float(sky.mean())
            m[sky > 0] = 0
            write('sky', n, cv2.erode(sky, disk(max(2, w // 200))) * 255)
        write('masks', n, np.where(m > 127, 255, 0).astype(np.uint8))

if SKY:
    loom.metric('sky_share', round(sky_sum / len(names), 3))
if MOVERS:
    loom.metric('images_with_movers', with_movers)
print(f'{len(names)} images' + (f', {sky_sum / len(names):.0%} sky' if SKY else '') + (f', people or vehicles in {with_movers}' if MOVERS else ''))
