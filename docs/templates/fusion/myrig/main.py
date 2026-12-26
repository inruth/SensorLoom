"""Template fusion entry: rig recording -> COLMAP dataset (images + poses) + point cloud.

Fill in `frames()` and `map_points()`. The rest writes the standard outputs the generic modules
read (docs/MODULES.md, "Data types"), so the split, trainers and eval work unchanged.
"""

import os
from loom_cv import cv2
import numpy as np

import loom

E = os.environ
P = lambda k: E['LOOM_P_' + k.upper()]  # noqa: E731
BAG, OUT = E['LOOM_IN_BAG'], E['LOOM_OUT']


def frames():
    """TODO: yield (name, bgr_image, camera, qvec, tvec) for each kept frame.

    name:   relative image path, e.g. 'cam0/00012.png' (subfolders are fine)
    camera: {'id': 1, 'model': 'PINHOLE', 'width': w, 'height': h, 'params': [fx, fy, cx, cy]}
            (one dict per physical camera; reuse the same dict for all its frames)
    qvec, tvec: world -> camera rotation (w, x, y, z) and translation, COLMAP convention

    Typical rig: take every P('frame_step')-th frame of P('camera_topic'), look up the pose at its
    time in your trajectory (LIO / SLAM / GNSS) and apply your camera <- LiDAR extrinsic.
    Undistort here if your camera is not a pinhole. lib/loom_bag.py reads the recording:

        import loom_bag
        bag, topic = loom_bag.open_bag(BAG), P('camera_topic')
        msgtype = loom_bag.topics(bag)[topic][0]            # {topic: (message type, count)}
        for n, (t, img) in enumerate(loom_bag.camera_frames(bag, topic, msgtype)):
            if n % int(P('frame_step')) == 0:               # t: seconds, img: BGR
                qvec, tvec = ...                            # your world -> camera pose at time t
                yield f'cam0/{n:05d}.png', img, camera, qvec, tvec
        bag.close()
    """
    raise NotImplementedError('fill in frames() in ' + os.path.join(E['LOOM_MODULE_DIR'], 'main.py'))
    yield


def map_points():
    """TODO: return an N x 6 array (x y z r g b, world frame) to start training from and to
    check splats against: your LiDAR map, or np.zeros((0, 6)) if you have none.

        import loom_bag
        bag = loom_bag.open_bag(BAG)
        for t, msg in loom_bag.messages(bag, P('lidar_topic')):
            xyz, times = loom_bag.cloud(msg)                # N x 3 in the LiDAR's frame (m), time of each point (s)
            ...                                             # to the world frame with your trajectory
    """
    raise NotImplementedError('fill in map_points() in ' + os.path.join(E['LOOM_MODULE_DIR'], 'main.py'))


def write_model(path, cams, imgs, pts):
    """COLMAP text model (same layout as lib/colmap_io.write_text_model, without pycolmap)."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'cameras.txt'), 'w') as f:
        for c in cams.values():
            f.write(f'{c["id"]} {c["model"]} {c["width"]} {c["height"]} {" ".join(map(str, c["params"]))}\n')
    with open(os.path.join(path, 'images.txt'), 'w') as f:
        for i in imgs:
            f.write(f'{i["id"]} {" ".join(map(str, i["qvec"]))} {" ".join(map(str, i["tvec"]))} {i["camera_id"]} {i["name"]}\n\n')
    with open(os.path.join(path, 'points3D.txt'), 'w') as f:
        for j, p in enumerate(pts, 1):
            f.write(f'{j} {p[0]} {p[1]} {p[2]} {int(p[3])} {int(p[4])} {int(p[5])} 0\n')


def write_ply(path, pts):
    with open(path, 'w') as f:
        f.write(
            'ply\nformat ascii 1.0\n'
            f'element vertex {len(pts)}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'
        )
        for x, y, z, r, g, b in pts:
            f.write(f'{x} {y} {z} {int(r)} {int(g)} {int(b)}\n')


loom.stage('frames')
ds = os.path.join(OUT, 'dataset')
cams, imgs = {}, []
for i, (name, img, cam, q, t) in enumerate(frames(), 1):
    dst = os.path.join(ds, 'images', name)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    cv2.imwrite(dst, img)
    cams[cam['id']] = cam
    imgs.append({'id': i, 'camera_id': cam['id'], 'name': name, 'qvec': list(q), 'tvec': list(t)})
loom.metric('images', len(imgs))

loom.stage('map')
pts = np.asarray(map_points(), dtype=float).reshape(-1, 6)
write_model(os.path.join(ds, 'sparse/0'), cams, imgs, pts)
write_ply(os.path.join(OUT, 'map.ply'), pts)
loom.metric('map_points', len(pts))
