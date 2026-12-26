"""The training pictures in memory: as they are (4 bytes per pixel), or packed as JPEG and unpacked just before they are needed.

A picture is H x W x 4 uint8: RGB and a code per pixel (use, ignore, sky ...). Packed, the colours are JPEG (quality 95, full
colour resolution) and the codes PNG, which loses nothing. Threads unpack the next few while the GPU works on the current one.
"""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from loom_cv import cv2

QUALITY = 95


def _memory(f, *args):
    """OpenCV words a lack of ordinary memory like PyTorch words a full graphics card: say which it is."""
    try:
        return f(*args)
    except cv2.error as e:
        if 'OutOfMemory' in str(e) or 'Insufficient memory' in str(e):
            raise MemoryError('not enough memory for the training pictures') from None
        raise


def _pack(ext, a, *flags):
    ok, data = _memory(cv2.imencode, ext, a, list(flags))
    if not ok:
        raise SystemExit('a picture could not be packed')
    return data


class Pictures:
    def __init__(self, device='cpu', packed=False):
        self.device, self.packed = device, packed
        self.items, self.coming = [], {}
        self.pool = ThreadPoolExecutor(2) if packed else None

    def __len__(self):
        return len(self.items)

    def add(self, a):
        if self.packed:
            rgb = _pack('.jpg', a[..., 2::-1], cv2.IMWRITE_JPEG_QUALITY, QUALITY, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444)
            self.items.append((rgb, self._codes(a[..., 3])))
        else:
            t = torch.from_numpy(a)
            self.items.append(t.to(self.device) if self.device != 'cpu' else t)

    @staticmethod
    def _codes(m):
        return _pack('.png', np.ascontiguousarray(m), cv2.IMWRITE_PNG_COMPRESSION, 1)

    def megabytes(self):
        return sum(sum(x.nbytes for x in i) if self.packed else i.numel() for i in self.items) / 1e6

    def _unpack(self, item):
        rgb, codes = item
        bgr = _memory(cv2.imdecode, rgb, cv2.IMREAD_COLOR)
        return torch.from_numpy(np.dstack([bgr[..., ::-1], _memory(cv2.imdecode, codes, cv2.IMREAD_GRAYSCALE)]))

    def ahead(self, ids):
        """These are needed next: start unpacking them, and forget what is no longer in the list."""
        if self.packed:
            self.coming = {i: self.coming.get(i) or self.pool.submit(self._unpack, self.items[i]) for i in ids}

    def __getitem__(self, i):
        if not self.packed:
            return self.items[i]
        f = self.coming.pop(i, None)
        return f.result() if f else self._unpack(self.items[i])

    def codes(self, i):
        """H x W codes of picture i. Change them only with set_codes."""
        return torch.from_numpy(cv2.imdecode(self.items[i][1], cv2.IMREAD_GRAYSCALE)) if self.packed else self.items[i][..., 3]

    def set_codes(self, i, m):
        if self.packed:
            self.items[i] = (self.items[i][0], self._codes(m.cpu().numpy()))
            self.coming.pop(i, None)  # unpacked with the old codes
        else:
            self.items[i][..., 3] = m
