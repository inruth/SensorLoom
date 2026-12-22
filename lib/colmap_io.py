"""COLMAP model I/O shared by modules (needs pycolmap). Plain dicts so callers stay simple.

camera: {id, model, width, height, params}; image: {id, camera_id, name, qvec (w,x,y,z), tvec}
(world -> camera); points: N x 6 array (x y z r g b).
"""

import os
import numpy as np
import loom
import pycolmap


def _model_name(cam):
    m = cam.model
    return m.name if hasattr(m, 'name') else str(m)


def read_model(path):
    rec = pycolmap.Reconstruction(path)
    cams = {
        cid: {'id': cid, 'model': _model_name(c), 'width': c.width, 'height': c.height, 'params': list(map(float, c.params))} for cid, c in rec.cameras.items()
    }
    imgs = []
    for iid, im in sorted(rec.images.items()):
        T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
        q = T.rotation.quat  # x y z w
        imgs.append({'id': iid, 'camera_id': im.camera_id, 'name': im.name, 'qvec': [q[3], q[0], q[1], q[2]], 'tvec': list(map(float, T.translation))})
    pts = np.array([[*p.xyz, *p.color] for p in rec.points3D.values()]) if len(rec.points3D) else np.zeros((0, 6))
    return cams, imgs, pts


def write_text_model(path, cams, imgs, pts=None):
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'cameras.txt'), 'w') as f:
        for c in cams.values():
            f.write(f'{c["id"]} {c["model"]} {c["width"]} {c["height"]} {" ".join(map(str, c["params"]))}\n')
    with open(os.path.join(path, 'images.txt'), 'w') as f:
        for i in imgs:
            f.write(f'{i["id"]} {" ".join(map(str, i["qvec"]))} {" ".join(map(str, i["tvec"]))} {i["camera_id"]} {i["name"]}\n\n')
    with open(os.path.join(path, 'points3D.txt'), 'w') as f:
        for j, p in enumerate(pts if pts is not None else [], 1):
            f.write(f'{j} {p[0]} {p[1]} {p[2]} {int(p[3])} {int(p[4])} {int(p[5])} 0\n')


def link_tree(src_root, dst_root, rel_paths):
    for rel in rel_paths:
        dst = os.path.join(dst_root, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.lexists(dst):
            loom.link(os.path.join(src_root, rel), dst)


def pinhole(cam):
    """fx, fy, cx, cy of an undistorted camera."""
    p = cam['params']
    if cam['model'] == 'SIMPLE_PINHOLE':
        return p[0], p[0], p[1], p[2]
    if cam['model'] == 'PINHOLE':
        return p[0], p[1], p[2], p[3]
    raise ValueError(f'camera model {cam["model"]} is not undistorted (PINHOLE / SIMPLE_PINHOLE)')


def world_to_cam(img):
    from scipy.spatial.transform import Rotation

    w, x, y, z = img['qvec']
    return Rotation.from_quat([x, y, z, w]).as_matrix(), np.array(img['tvec'])


def read_ply_points(path):
    """x y z and (if present) red green blue of any .ply vertex element."""
    from plyfile import PlyData

    v = PlyData.read(path)['vertex'].data
    xyz = np.stack([v['x'], v['y'], v['z']], 1).astype(np.float64)
    names = v.dtype.names
    rgb = np.stack([v['red'], v['green'], v['blue']], 1) if 'red' in names else np.full((len(v), 3), 128)
    return xyz, rgb.astype(np.uint8)
