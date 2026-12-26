"""OpenCV whose imread and imwrite also open files on Windows when a folder has letters like é or 木 in its name.

    from loom_cv import cv2      instead of: import cv2

There OpenCV opens files the old way, which cannot find such names: imread returns nothing. Python can, so on
Windows it reads and writes the files, and OpenCV only decodes and encodes them."""

import os
import sys
import cv2
import numpy as np


def imread(path, flags=cv2.IMREAD_COLOR):
    try:
        data = np.fromfile(path, np.uint8)
    except OSError:
        return None  # as OpenCV does
    return cv2.imdecode(data, flags) if len(data) else None


def imwrite(path, img, params=()):
    ok, data = cv2.imencode(os.path.splitext(path)[1], img, list(params))
    if ok:
        data.tofile(path)
    return ok


if sys.platform == 'win32':
    cv2.imread, cv2.imwrite = imread, imwrite
