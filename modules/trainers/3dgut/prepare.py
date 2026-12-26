"""Adapt a standard colmap_dataset to 3DGRUT's COLMAP reader, in <work>:

- masks/<name>.png -> <stem>_mask.png next to each image (3DGRUT's convention)
- width above max_width -> images_<f>/ downscaled copy (3DGRUT scales the intrinsics itself)
Returns the downsample factor. Usable as a module (render.py) and as a script (train.sh).
"""

import math
import os
import shutil
import sys
import numpy as np
from loom_cv import cv2


def prepare(src, work, max_width=0, factor=None):
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(os.path.join(work, 'sparse'))
    os.symlink(os.path.realpath(os.path.join(src, 'sparse/0')), os.path.join(work, 'sparse/0'))
    img_root, msk_root = os.path.join(src, 'images'), os.path.join(src, 'masks')
    names = sorted(os.path.relpath(os.path.join(r, f), img_root) for r, _, fs in os.walk(img_root, followlinks=True) for f in fs)
    w = cv2.imread(os.path.join(img_root, names[0])).shape[1]
    if factor is None:
        factor = math.ceil(w / max_width) if max_width and w > max_width else 1
    f = factor
    has_masks = os.path.isdir(msk_root)
    dirs = ['images'] + ([f'images_{f}'] if f > 1 else [])
    for n in names:
        stem = os.path.splitext(n)[0]
        m = cv2.imread(os.path.join(msk_root, n + '.png'), cv2.IMREAD_GRAYSCALE) if has_masks else None
        for d in dirs:
            os.makedirs(os.path.dirname(os.path.join(work, d, n)), exist_ok=True)
            if d == 'images':
                os.symlink(os.path.realpath(os.path.join(img_root, n)), os.path.join(work, d, n))
                if m is not None:
                    cv2.imwrite(os.path.join(work, d, stem + '_mask.png'), np.where(m > 127, 255, 0).astype(np.uint8))
            else:
                img = cv2.imread(os.path.join(img_root, n))
                size = (img.shape[1] // f, img.shape[0] // f)
                cv2.imwrite(os.path.join(work, d, n), cv2.resize(img, size, interpolation=cv2.INTER_AREA))
                if m is not None:
                    cv2.imwrite(
                        os.path.join(work, d, stem + '_mask.png'), np.where(cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 127, 255, 0).astype(np.uint8)
                    )
    print(f'{len(names)} images, width {w}px, max_width {max_width} -> downsample {f}, masks: {has_masks}', file=sys.stderr)
    return f


if __name__ == '__main__':
    print(prepare(os.environ['LOOM_IN_DATASET'], sys.argv[1], int(os.environ['LOOM_P_MAX_WIDTH'])))
