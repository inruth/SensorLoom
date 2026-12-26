import numpy as np
import cv2
import loom_cv


def test_reads_and_writes_as_opencv_does(tmp_path):
    d = tmp_path / 'Zoë 木'
    d.mkdir()
    rng = np.random.default_rng(1)
    for name, img, flags, params in [
        ('a.png', rng.integers(0, 65535, (9, 7), np.uint16), cv2.IMREAD_UNCHANGED, []),
        ('b.jpg', rng.integers(0, 255, (16, 16, 3), np.uint8), cv2.IMREAD_COLOR, [cv2.IMWRITE_JPEG_QUALITY, 95]),
        ('c.png', rng.integers(0, 255, (9, 7, 3), np.uint8), cv2.IMREAD_GRAYSCALE, []),
    ]:
        assert loom_cv.imwrite(str(d / name), img, params)
        assert cv2.imwrite(str(d / ('cv_' + name)), img, params)
        assert (d / name).read_bytes() == (d / ('cv_' + name)).read_bytes()
        assert np.array_equal(loom_cv.imread(str(d / name), flags), cv2.imread(str(d / name), flags))
    assert loom_cv.imread(str(d / 'none.png')) is None
