"""Reads a Quest capture (.zip or folder, as OpenQuestCapture / Quest Reality Capture write it).

    hmd_poses.csv                               head pose, Unity axes (x right, y up, z forward; left-handed)
    {left,right}_camera_characteristics.json    intrinsics; camera pose on the head (Android LENS_POSE: OpenXR axes)
    {left,right}_camera_raw/<unix ms>.yuv       YUV_420_888 planes one after the other (.._image_format.json)
    {left,right}_camera_rgb/<unix ms>.png       the same pictures if already converted
    {left,right}_depth/<unix ms>.raw            float32, top row first, 1 - near / z
    {left,right}_depth_descriptors.csv          pose and field of view of every depth map

Poses returned here are 4x4 (camera or eye -> world) in metres. World: x right, y down, z forward,
floor at y = 0, the way COLMAP cameras and splat viewers have it, so SuperSplat shows the room upright.
Cameras look along +z with y down (COLMAP); depth eyes along -z with y up (OpenXR).
"""

import csv
import io
import json
import os
import posixpath
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SIDES = ('left', 'right')
Y_DOWN = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenXR world (y up, z back) -> y down, z forward


def unity_pose(p, q):
    """Unity position and x y z w quaternion -> 4x4 in the y-down world."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([-q[0], -q[1], q[2], q[3]]).as_matrix()
    T[:3, 3] = [p[0], p[1], -p[2]]
    return Y_DOWN @ T


def yuv_to_bgr(data, fmt):
    """YUV_420_888 planes (Y, U, V one after the other, with their strides) -> BGR."""
    w, h = fmt['width'], fmt['height']
    buf, at, planes = np.frombuffer(data, np.uint8), 0, []
    for k, p in enumerate(fmt['planes']):
        pw, ph = (w, h) if k == 0 else (w // 2, h // 2)
        row, px = p['rowStride'], p['pixelStride']
        a = np.zeros(row * ph, np.uint8)  # the last row of a buffer may end early
        part = buf[at : at + p['bufferSize']][: row * ph]
        a[: len(part)] = part
        planes.append(a.reshape(ph, row)[:, ::px][:, :pw])
        at += p['bufferSize']
    # limited range BT.601: fitted against the capture app's own PNGs of the same pictures
    y, u, v = (cv2.resize(c, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) for c in planes)
    y, u, v = 1.164 * (y - 16), u - 128, v - 128
    bgr = np.dstack([y + 2.017 * u, y - 0.392 * u - 0.813 * v, y + 1.596 * v])
    return bgr.round().clip(0, 255).astype(np.uint8)


class Capture:
    def __init__(self, path):
        self.zip = zipfile.ZipFile(path) if os.path.isfile(path) else None
        self.path = path
        if self.zip:
            names = [n for n in self.zip.namelist() if not n.endswith('/')]
        else:
            names = [os.path.relpath(os.path.join(r, f), path).replace(os.sep, '/') for r, _, fs in os.walk(path) for f in fs]
        found = [n for n in names if os.path.basename(n) == 'hmd_poses.csv']
        if not found:
            raise SystemExit(f'{path}: not a Quest capture (no hmd_poses.csv inside)')
        if len(found) > 1:
            raise SystemExit(f'{path}: holds {len(found)} captures, give one: {", ".join(os.path.dirname(n) for n in found)}')
        self.root = os.path.dirname(found[0])
        self.names = {posixpath.relpath(n, self.root) if self.root else n for n in names}

        h = self.table('hmd_poses.csv')
        t, first = np.unique(h['unix_time'], return_index=True)
        self.t = t / 1000
        self.head = np.array([unity_pose(p, q) for p, q in zip(self.xyz(h, 'pos_')[first], self.quat(h, 'rot_')[first])])
        self.slerp = Slerp(self.t, Rotation.from_matrix(self.head[:, :3, :3]))
        self.cams, self.mount, self.photos = {}, {}, {}
        for s in SIDES:
            f = f'{s}_camera_characteristics.json'
            if f not in self.names:
                continue
            c = json.loads(self.read(f))
            k, size = c['intrinsics'], c['sensor']['pixelArraySize']
            self.cams[s] = (size['width'], size['height'], k['fx'], k['fy'], k['cx'], k['cy'])
            T = np.eye(4)  # LENS_POSE_ROTATION turns head axes into camera axes
            T[:3, :3] = Rotation.from_quat(c['pose']['rotation']).as_matrix().T
            T[:3, 3] = c['pose']['translation']
            self.mount[s] = T
            for folder, ext in ((f'{s}_camera_rgb', '.png'), (f'{s}_camera_raw', '.yuv')):
                v = {
                    int(os.path.basename(n)[:-4]): n
                    for n in self.names
                    if os.path.dirname(n) == folder and n.endswith(ext) and os.path.basename(n)[:-4].isdigit()
                }
                if v:
                    self.photos[s] = v
                    break
        if not self.photos:
            raise SystemExit(f'{path}: no camera pictures inside')

    def read(self, name):
        if self.zip:
            return self.zip.read(posixpath.join(self.root, name))
        with open(os.path.join(self.path, self.root, name), 'rb') as f:
            return f.read()

    def table(self, name):
        rows = list(csv.reader(io.StringIO(self.read(name).decode())))
        a = np.array([[float(x) for x in r] for r in rows[1:] if len(r) == len(rows[0])]).reshape(-1, len(rows[0]))
        return dict(zip(rows[0], a.T))

    @staticmethod
    def xyz(tab, prefix):
        return np.stack([tab[prefix + c] for c in 'xyz'], 1)

    @staticmethod
    def quat(tab, prefix):
        return np.stack([tab[prefix + c] for c in 'xyzw'], 1)

    def covers(self, t):
        return self.t[0] - 0.02 <= t <= self.t[-1] + 0.02

    def head_at(self, t):
        t = np.clip(t, self.t[0], self.t[-1])
        T = np.eye(4)
        T[:3, :3] = self.slerp(t).as_matrix()
        T[:3, 3] = [np.interp(t, self.t, self.head[:, k, 3]) for k in range(3)]
        return T

    def camera_pose(self, side, t):
        return self.head_at(t) @ self.mount[side]

    def turn_rate(self, t, half=0.02):
        """Degrees per second the head turns at time t."""
        a, b = np.clip([t - half, t + half], self.t[0], self.t[-1])
        return np.degrees((self.slerp(a).inv() * self.slerp(b)).magnitude()) / max(b - a, 1e-6)

    def photo(self, side, ms):
        name = self.photos[side][ms]
        data = self.read(name)
        if name.endswith('.yuv'):
            return yuv_to_bgr(data, json.loads(self.read(f'{side}_camera_image_format.json')))
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    def moments(self, tolerance_ms=60):
        """[{side: unix ms}]: pictures the cameras took together."""
        a = sorted(self.photos)
        out = [{a[0]: t} for t in sorted(self.photos[a[0]])]
        for s in a[1:]:
            base = np.array([m[a[0]] for m in out])
            for t in sorted(self.photos[s]):
                k = int(np.argmin(abs(base - t)))
                if abs(base[k] - t) <= tolerance_ms and s not in out[k]:
                    out[k][s] = t
                else:
                    out.append({s: t})
        return sorted(out, key=lambda m: min(m.values()))

    def depth_maps(self):
        """Yields (unix s, eye -> world, z map in metres (inf = none), tangents left right top down)."""
        for s in SIDES:
            if f'{s}_depth_descriptors.csv' not in self.names:
                continue
            d = self.table(f'{s}_depth_descriptors.csv')
            p, q = self.xyz(d, 'create_pose_location_'), self.quat(d, 'create_pose_rotation_')
            for k, ms in enumerate(d['timestamp_ms']):
                name = f'{s}_depth/{int(ms)}.raw'
                w, h = int(d['width'][k]), int(d['height'][k])
                raw = np.frombuffer(self.read(name), '<f4') if name in self.names else np.zeros(0)
                if raw.size != w * h:
                    continue
                near, far = d['near_z'][k], d['far_z'][k]
                v = 1 - raw.reshape(h, w) * (1 if np.isinf(far) else 1 - near / far)
                z = np.where((v > 1e-4) & (v < 1), near / np.maximum(v, 1e-4), np.inf)
                yield ms / 1000, unity_pose(p[k], q[k]), z, [d[f'fov_{e}_angle_tangent'][k] for e in ('left', 'right', 'top', 'down')]


def depth_points(z, tangents, max_depth, edge=0.05):
    """Depth map -> N x 3 points in the eye's axes; pixels at depth edges are left out."""
    h, w = z.shape
    left, right, top, down = tangents
    u = (np.arange(w) + 0.5) / w * (left + right) - left
    v = top - (np.arange(h) + 0.5) / h * (top + down)
    k = np.ones((3, 3), np.uint8)
    f = np.where(np.isfinite(z), z, 1e3).astype(np.float32)
    ok = (z < max_depth) & (cv2.dilate(f, k) - cv2.erode(f, k) < edge * f)
    uu, vv = np.meshgrid(u, v)
    return np.stack([uu[ok] * z[ok], vv[ok] * z[ok], -z[ok]], 1)
