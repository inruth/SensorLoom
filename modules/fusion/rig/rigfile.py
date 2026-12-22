"""Shared code of fusion.rig: the rig file, the bag, poses and camera models.

A rig file (rig.toml) lists the sensors of a rig: what each is, its topic, its intrinsics and
where it sits on the rig. `inspect` checks it against a recording and writes rig.json, with
every transform and intrinsic resolved; the other entries only read rig.json.

Frames: `T_a_b` is a 4 x 4 matrix that maps points in frame b into frame a. Every sensor gets
`T_base_sensor`. Camera frames follow the optical convention (x right, y down, z forward), as
ROS camera topics do.
"""

import json
import math
import os
import tomllib

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

SENSOR_TYPES = ('lidar', 'camera', 'imu')
CAMERA_MODELS = ('pinhole', 'fisheye', 'equirect')
# camera frame axes: optical = x right, y down, z forward (ROS camera topics); ros = x forward, y left, z up
CAMERA_AXES = ('optical', 'ros')
R_ROS_OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])  # optical axes in a ros (body) frame
LIDAR_MSG = 'sensor_msgs/msg/PointCloud2'
IMU_MSG = 'sensor_msgs/msg/Imu'
IMAGE_MSGS = ('sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage')
VIDEO_MSG = 'foxglove_msgs/msg/CompressedVideo'  # an H.264 / H.265 / AV1 / VP9 stream, one packet per message
CAMERA_MSGS = IMAGE_MSGS + (VIDEO_MSG,)
INFO_MSG = 'sensor_msgs/msg/CameraInfo'
TF_MSG = 'tf2_msgs/msg/TFMessage'


class RigError(Exception):
    """A problem with the rig file or the recording, worded for the person who wrote the file."""


# ---------------------------------------------------------------- rig file


def load_rig(path):
    """Read and check a rig file on its own (no recording needed). Returns a dict."""
    try:
        with open(path, 'rb') as f:
            rig = tomllib.load(f)
    except FileNotFoundError:
        raise RigError(f'rig file not found: {path}') from None
    except tomllib.TOMLDecodeError as e:
        raise RigError(f'{path}: not valid TOML ({e})') from None
    errors = check_rig(rig)
    if errors:
        raise RigError(f'{path}:\n  - ' + '\n  - '.join(errors))
    return rig


def check_rig(rig):
    """All problems of a rig dict, as messages (empty list = fine)."""
    err = []
    sensors = rig.get('sensor', [])
    if not isinstance(sensors, list) or not sensors:
        return ['no [[sensor]] entries']
    ids = [s.get('id') for s in sensors]
    for k, s in enumerate(sensors, 1):
        name = s.get('id') or f'sensor {k}'
        if not s.get('id'):
            err.append(f'sensor {k}: missing id')
        elif ids.count(s['id']) > 1:
            err.append(f'{name}: id used twice')
        if s.get('type') not in SENSOR_TYPES:
            err.append(f'{name}: type must be one of {", ".join(SENSOR_TYPES)} (got {s.get("type")!r})')
        if not s.get('topic'):
            err.append(f'{name}: missing topic')
        ext = s.get('extrinsic', {'from': 'tf_static'})
        if not (ext.get('from') == 'tf_static' or ('xyz' in ext and 'rpy_deg' in ext)):
            err.append(f'{name}: extrinsic must be {{ from = "tf_static" }} or {{ xyz = [x, y, z], rpy_deg = [roll, pitch, yaw] }}')
        for key in ('xyz', 'rpy_deg'):
            if key in ext and (len(ext[key]) != 3 or not all(isinstance(v, (int, float)) for v in ext[key])):
                err.append(f'{name}: extrinsic.{key} needs three numbers')
        if s.get('type') == 'imu' and not (isinstance(s.get('accel_scale', 1.0), (int, float)) and s.get('accel_scale', 1.0) > 0):
            err.append(f'{name}: accel_scale must be a positive number (9.81 for an IMU that reports g)')
        if s.get('type') == 'camera':
            if s.get('axes', 'optical') not in CAMERA_AXES:
                err.append(f'{name}: axes must be one of {", ".join(CAMERA_AXES)}')
            if s.get('model', 'pinhole') not in CAMERA_MODELS:
                err.append(f'{name}: model must be one of {", ".join(CAMERA_MODELS)}')
            intr = s.get('intrinsics', 'camera_info')
            if s.get('model') != 'equirect' and intr != 'camera_info' and not all(k in intr for k in ('fx', 'fy', 'cx', 'cy')):
                err.append(f'{name}: intrinsics must be "camera_info" or {{ fx, fy, cx, cy, dist = [...] }}')
    types = [s.get('type') for s in sensors]
    if 'lidar' not in types:
        err.append('needs a lidar sensor (rigs without LiDAR: use the "Photos" or "Video" pipelines)')
    if 'camera' not in types:
        err.append('needs at least one camera sensor')
    base = rig.get('rig', {}).get('base') or next((s.get('id') for s in sensors if s.get('type') == 'lidar'), None)
    if base not in ids:
        err.append(f'[rig] base = {base!r} is not a sensor id')
    return err


def base_id(rig):
    return rig.get('rig', {}).get('base') or next(s['id'] for s in rig['sensor'] if s['type'] == 'lidar')


# ---------------------------------------------------------------- transforms


def mat(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def from_xyz_rpy(xyz, rpy_deg):
    return mat(Rotation.from_euler('xyz', rpy_deg, degrees=True).as_matrix(), xyz)


def from_xyz_quat(xyz, q_xyzw):
    return mat(Rotation.from_quat(q_xyzw).as_matrix(), xyz)


def to_xyz_quat(T):
    return T[:3, 3].copy(), Rotation.from_matrix(T[:3, :3]).as_quat()


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    return mat(R.T, -R.T @ t)


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


def tf_chain(edges, target, source):
    """T_target_source from static transforms {(parent, child): T_parent_child}, None if unconnected."""
    if target == source:
        return np.eye(4)
    nb = {}
    for (p, c), T in edges.items():
        nb.setdefault(p, []).append((c, T))  # T maps c into p
        nb.setdefault(c, []).append((p, inv(T)))
    seen, todo = {target}, [(target, np.eye(4))]
    while todo:  # breadth first from target; T maps the reached frame into target
        f, T = todo.pop(0)
        for g, Tfg in nb.get(f, []):
            if g in seen:
                continue
            Tg = T @ Tfg
            if g == source:
                return Tg
            seen.add(g)
            todo.append((g, Tg))
    return None


class Trajectory:
    """TUM trajectory of the base frame: pose(t) interpolated (linear position, slerp rotation)."""

    def __init__(self, path):
        a = np.loadtxt(path, comments='#', ndmin=2)
        order = np.argsort(a[:, 0])
        a = a[order]
        keep = np.concatenate([[True], np.diff(a[:, 0]) > 0])
        a = a[keep]
        self.t, self.p = a[:, 0], a[:, 1:4]
        self.rot = Rotation.from_quat(a[:, 4:8])
        self.slerp = Slerp(self.t, self.rot)

    def covers(self, t):
        return (t >= self.t[0]) & (t <= self.t[-1])

    def poses(self, t):
        """World <- base, N x 4 x 4, for times inside the trajectory."""
        t = np.clip(np.atleast_1d(np.asarray(t, float)), self.t[0], self.t[-1])
        T = np.tile(np.eye(4), (len(t), 1, 1))
        T[:, :3, :3] = self.slerp(t).as_matrix()
        T[:, :3, 3] = np.column_stack([np.interp(t, self.t, self.p[:, k]) for k in range(3)])
        return T

    def distance(self):
        """Distance travelled up to each trajectory time (m)."""
        return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.p, axis=0), axis=1))])


class Moments:
    """Capture moments shared by all cameras: a new one starts whenever the rig has moved `every_m`
    or turned `every_deg` since the last one started. Each camera keeps its first picture of a
    moment and names it after the moment's number, so a hold-out split takes every camera and
    direction of a moment together."""

    def __init__(self, traj, every_m, every_deg, step=0.02):
        t = np.append(np.arange(traj.t[0], traj.t[-1], step), traj.t[-1])
        T = traj.poses(t)
        p, R = T[:, :3, 3], T[:, :3, :3]
        cos = math.cos(math.radians(min(every_deg, 180.0)))
        starts, last = [t[0]], 0
        for k in range(1, len(t)):
            moved = math.dist(p[k], p[last]) >= every_m
            if moved or (np.sum(R[last] * R[k]) - 1) / 2 <= cos:
                starts.append(t[k])
                last = k
        self.traj, self.starts = traj, np.array(starts)

    def __len__(self):
        return len(self.starts)

    def number(self, t):
        """The moment (1, 2, ...) at time t, or None outside the trajectory."""
        return int(np.searchsorted(self.starts, t, side='right')) if self.traj.covers(t) else None


def write_tum(path, t, T):
    with open(path, 'w') as f:
        for ti, Ti in zip(t, T):
            x, q = to_xyz_quat(Ti)
            f.write(f'{ti:.9f} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n')


# ---------------------------------------------------------------- recording


def open_bag(path):
    """rosbags AnyReader for a ROS 2 (mcap / sqlite3) or ROS 1 bag; no ROS install needed."""
    from pathlib import Path

    from rosbags.highlevel import AnyReader
    from rosbags.typesys import Stores, get_typestore

    r = AnyReader([Path(path)], default_typestore=get_typestore(Stores.ROS2_JAZZY))
    r.open()
    return r


def topics(reader):
    """{topic: (msgtype, count)}"""
    out = {}
    for c in reader.connections:
        n, cnt = out.get(c.topic, (c.msgtype, 0))
        out[c.topic] = (c.msgtype, cnt + c.msgcount)
    return out


def messages(reader, topic, limit=None):
    """(time_s from the header, msg) for one topic, in recording order."""
    conns = [c for c in reader.connections if c.topic == topic]
    n = 0
    for c, _, raw in reader.messages(connections=conns):
        msg = reader.deserialize(raw, c.msgtype)
        yield stamp(msg, c.msgtype), msg
        n += 1
        if limit and n >= limit:
            return


def stamp(msg, msgtype=''):
    h = getattr(msg, 'header', None)
    s = h.stamp if h is not None else getattr(msg, 'timestamp', None)  # foxglove messages: timestamp, no header
    return None if s is None else s.sec + s.nanosec * 1e-9


def frame_id(msg):
    h = getattr(msg, 'header', None)
    return (h.frame_id if h is not None else getattr(msg, 'frame_id', '')).lstrip('/')


def camera_frames(reader, topic, msgtype, want=None):
    """(time_s, BGR image or None) for every frame of a camera topic, in order.

    Image and CompressedImage topics: one frame per message. Video topics (CompressedVideo):
    the stream is decoded in order, as a video needs, and each picture gets the time of the
    packet it came from. `want(t)` says whether the caller needs the picture; for the others
    None is yielded and the conversion skipped."""
    if msgtype != VIDEO_MSG:
        for t, msg in messages(reader, topic):
            yield t, (image(msg, msgtype) if want is None or want(t) else None)
        return
    import av

    codec, pending = None, []

    def out(frames):
        for f in frames:
            t = pending.pop(0) if pending else None
            if t is not None:
                yield t, (f.to_ndarray(format='bgr24') if want is None or want(t) else None)

    for t, msg in messages(reader, topic):
        if codec is None:
            fmt = {'h264': 'h264', 'h265': 'hevc', 'hevc': 'hevc', 'av1': 'av1', 'vp9': 'vp9'}.get(msg.format.lower())
            if fmt is None:
                raise RigError(f'{topic}: video format {msg.format!r} is not supported (h264, h265, av1, vp9)')
            codec = av.CodecContext.create(fmt, 'r')
        pending.append(t)  # one message = one frame (foxglove CompressedVideo), so no stream parser
        yield from out(codec.decode(av.Packet(bytes(msg.data))))
    if codec is not None:
        yield from out(codec.decode(None))  # the frames still inside the decoder


def first_image(reader, topic, msgtype):
    """The first picture of a camera topic (BGR), or None."""
    for _, img in camera_frames(reader, topic, msgtype):
        return img
    return None


FIELD_DT = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}
TIME_FIELDS = ('t', 'time', 'timestamp', 'offset_time', 'time_offset')


def point_times(raw, t0):
    """Absolute seconds from a per-point time field whose unit and origin vary by driver: absolute
    (ns or s) or relative to the header stamp t0 (ns, us or s). The reading that lands next to t0
    (within a second, inside the scan) wins; relative ns when nothing does."""
    if not len(raw):
        return raw
    med, span = float(np.nanmedian(raw)), float(np.nanmax(raw) - np.nanmin(raw))
    for scale, rel in ((1e-9, False), (1.0, False), (1e-9, True), (1e-6, True), (1.0, True)):
        near = abs(med * scale + (t0 if rel else 0.0) - t0) < 1.0
        if near and (span == 0 or 1e-4 < span * scale < 1.0):  # a scan lasts between 0.1 ms and 1 s
            return raw * scale + (t0 if rel else 0.0)
    return t0 + raw * 1e-9


def cloud(msg, step=1):
    """xyz (sensor frame, N x 3 float64) and absolute time per point (s) of a PointCloud2."""
    names = [f.name for f in msg.fields]
    dt = np.dtype(
        {'names': names, 'formats': [FIELD_DT[f.datatype] for f in msg.fields], 'offsets': [f.offset for f in msg.fields], 'itemsize': msg.point_step}
    )
    a = np.frombuffer(bytes(msg.data), dtype=dt, count=msg.width * msg.height)[::step]
    xyz = np.column_stack([a['x'], a['y'], a['z']]).astype(np.float64)
    t0 = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    tf = next((n for n in TIME_FIELDS if n in names), None)
    if tf is None or not len(a):
        t = np.full(len(a), t0)
    else:
        t = point_times(a[tf].astype(np.float64), t0)
    ok = np.isfinite(xyz).all(1) & np.isfinite(t)
    return xyz[ok], t[ok]


def image(msg, msgtype):
    """BGR uint8 image from an Image or CompressedImage message."""
    import cv2

    if msgtype.endswith('CompressedImage'):
        img = cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RigError(f'cannot decode a compressed image (format {msg.format!r})')
        return img
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    if enc in ('bgr8', 'rgb8'):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if enc == 'rgb8' else img.copy()
    if enc in ('bgra8', 'rgba8'):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * 4].reshape(msg.height, msg.width, 4)
        return cv2.cvtColor(img, cv2.COLOR_RGBA2BGR if enc == 'rgba8' else cv2.COLOR_BGRA2BGR)
    if enc in ('mono8', '8uc1'):
        return cv2.cvtColor(buf.reshape(msg.height, msg.step)[:, : msg.width], cv2.COLOR_GRAY2BGR)
    if enc.startswith('bayer_'):
        code = {'rggb8': cv2.COLOR_BayerRG2BGR, 'bggr8': cv2.COLOR_BayerBG2BGR, 'gbrg8': cv2.COLOR_BayerGB2BGR, 'grbg8': cv2.COLOR_BayerGR2BGR}[enc[6:]]
        return cv2.cvtColor(buf.reshape(msg.height, msg.step)[:, : msg.width], code)
    if enc in ('yuv422', 'uyvy'):
        return cv2.cvtColor(buf.reshape(msg.height, msg.width, 2), cv2.COLOR_YUV2BGR_UYVY)
    if enc in ('yuv422_yuy2', 'yuyv'):
        return cv2.cvtColor(buf.reshape(msg.height, msg.width, 2), cv2.COLOR_YUV2BGR_YUYV)
    raise RigError(f'image encoding {msg.encoding!r} is not supported yet')


# ---------------------------------------------------------------- resolve against a recording


def find_camera_info(tp, image_topic):
    """The CameraInfo topic that shares the longest namespace with an image topic."""
    infos = [t for t, (ty, _) in tp.items() if ty == INFO_MSG]
    parts = image_topic.strip('/').split('/')

    def common(t):
        q = t.strip('/').split('/')
        n = 0
        while n < min(len(q), len(parts)) and q[n] == parts[n]:
            n += 1
        return n

    best = max(infos, key=common, default=None)
    return best if best and common(best) > 0 else None


def resolve(rig, bag_path, log=print):
    """Check a rig against a recording and resolve frames, transforms and intrinsics -> dict (rig.json)."""
    reader = open_bag(bag_path)
    try:
        tp = topics(reader)
        problems = []
        want = {'lidar': (LIDAR_MSG,), 'imu': (IMU_MSG,), 'camera': CAMERA_MSGS}
        for s in rig['sensor']:
            if s['topic'] not in tp:
                problems.append(f'{s["id"]}: topic {s["topic"]} is not in the recording')
            elif tp[s['topic']][0] not in want[s['type']]:
                problems.append(f'{s["id"]}: topic {s["topic"]} has {tp[s["topic"]][0]}, a {s["type"]} needs {" or ".join(want[s["type"]])}')
        if problems:
            listing = '\n'.join(f'    {t}  ({ty}, {n} messages)' for t, (ty, n) in sorted(tp.items()))
            raise RigError('\n  - '.join(['rig does not match the recording:'] + problems) + f'\n  topics in the recording:\n{listing}')

        # static transforms
        edges = {}
        for t in tp:
            if tp[t][0] == TF_MSG and t.endswith('tf_static'):
                for _, m in messages(reader, t):
                    for tr in m.transforms:
                        g = tr.transform
                        edges[(tr.header.frame_id.lstrip('/'), tr.child_frame_id.lstrip('/'))] = from_xyz_quat(
                            [g.translation.x, g.translation.y, g.translation.z], [g.rotation.x, g.rotation.y, g.rotation.z, g.rotation.w]
                        )

        out = {'bag': os.path.abspath(bag_path), 'base': base_id(rig), 'sensors': [], 'static_frames': sorted({f for e in edges for f in e})}
        first = {}
        for s in rig['sensor']:
            _, msg = next(messages(reader, s['topic'], limit=1))
            first[s['id']] = msg
        base = next(s for s in rig['sensor'] if s['id'] == out['base'])
        base_frame = base.get('frame') or frame_id(first[base['id']])
        conns = {c.topic: c for c in reader.connections}
        span = (reader.start_time * 1e-9, reader.end_time * 1e-9)
        for s in rig['sensor']:
            frame = s.get('frame') or frame_id(first[s['id']])
            ext = s.get('extrinsic', {'from': 'tf_static'})
            if s['id'] == out['base']:
                T, how = np.eye(4), 'base'
            elif ext.get('from') == 'tf_static':
                T = tf_chain(edges, base_frame, frame)
                how = 'tf_static'
                if T is None:
                    known = ', '.join(out['static_frames']) or 'none'
                    raise RigError(
                        f'{s["id"]}: no /tf_static path from {base_frame!r} to {frame!r} (frames in the recording: {known}).'
                        f' Give extrinsic = {{ xyz = [...], rpy_deg = [...] }} for it in the rig file.'
                    )
            else:
                T, how = from_xyz_rpy(ext['xyz'], ext['rpy_deg']), 'rig file'
            n = tp[s['topic']][1]
            r = {
                'id': s['id'],
                'type': s['type'],
                'topic': s['topic'],
                'msgtype': tp[s['topic']][0],
                'frame': frame,
                'messages': n,
                'rate_hz': round(n / max(span[1] - span[0], 1e-9), 2),
                'T_base_sensor': T.tolist(),
                'extrinsic_from': how,
                'time_offset_s': float(s.get('time_offset_s', 0.0)),
            }
            if s['type'] == 'imu':
                r['accel_scale'] = float(s.get('accel_scale', 1.0))
            if s['type'] == 'camera' and s.get('axes', 'optical') == 'ros':
                r['T_base_sensor'] = (T @ mat(R_ROS_OPTICAL)).tolist()  # everything after works in optical axes
                r['axes'] = 'ros'
            if s['type'] == 'lidar':
                r['min_range'] = float(s.get('min_range', 0.5))
                r['max_range'] = float(s.get('max_range', 80.0))
                r['fields'] = [f.name for f in first[s['id']].fields]
                r['time_field'] = next((x for x in TIME_FIELDS if x in r['fields']), None)
            if s['type'] == 'camera':
                r.update(camera(s, tp, reader, conns[s['topic']].msgtype, log))
            out['sensors'].append(r)
        out['start'], out['end'] = span
        return out
    finally:
        reader.close()


def camera(s, tp, reader, msgtype, log):
    """Model, size and intrinsics of a camera sensor."""
    model = s.get('model', 'pinhole')
    img = first_image(reader, s['topic'], msgtype)
    if img is None:
        raise RigError(f'{s["id"]}: no picture could be read from {s["topic"]}')
    h, w = img.shape[:2]
    r = {'model': model, 'width': w, 'height': h, 'mask': s.get('mask', '')}
    if model == 'equirect':
        if abs(w - 2 * h) > 2:
            log(f'note: {s["id"]}: equirect images are usually 2:1, this one is {w} x {h}')
        return r
    intr = s.get('intrinsics', 'camera_info')
    if intr == 'camera_info':
        info = s.get('camera_info_topic') or find_camera_info(tp, s['topic'])
        if not info:
            raise RigError(
                f'{s["id"]}: no CameraInfo topic found next to {s["topic"]}; set camera_info_topic, or give intrinsics = {{ fx, fy, cx, cy, dist = [...] }}'
            )
        _, m = next(messages(reader, info, limit=1))
        K = np.array(m.k, float).reshape(3, 3)
        if K[0, 0] <= 0:
            raise RigError(f'{s["id"]}: {info} has no intrinsics (all zero); give them in the rig file')
        sx, sy = w / m.width, h / m.height  # info for another resolution: scale
        r.update(
            fx=K[0, 0] * sx,
            fy=K[1, 1] * sy,
            cx=K[0, 2] * sx,
            cy=K[1, 2] * sy,
            dist=list(map(float, m.d)),
            distortion_model=m.distortion_model,
            intrinsics_from=info,
        )
        if model == 'pinhole' and m.distortion_model == 'equidistant':
            log(f'note: {s["id"]}: {info} says equidistant (fisheye) distortion; using model = "fisheye"')
            r['model'] = 'fisheye'
    else:
        r.update(fx=intr['fx'], fy=intr['fy'], cx=intr['cx'], cy=intr['cy'], dist=list(map(float, intr.get('dist', []))), intrinsics_from='rig file')
    return r


def load_resolved(path):
    with open(path) as f:
        rj = json.load(f)
    for s in rj['sensors']:
        s['T_base_sensor'] = np.array(s['T_base_sensor'])
    return rj


def sensors_of(rj, kind):
    return [s for s in rj['sensors'] if s['type'] == kind]


# ---------------------------------------------------------------- cameras


def pinhole_views(s, fov_deg=100.0, views=4, out_width=None):
    """Undistortion plan of one camera: list of (suffix, K_new, (w, h), map1, map2, T_cam_view)."""
    import cv2

    w, h = s['width'], s['height']
    if s['model'] == 'equirect':
        # `views` pinhole views around the horizon (yaw steps), each fov_deg wide
        size = out_width or max(320, int(w / views * 1.1))
        f = size / 2 / math.tan(math.radians(fov_deg) / 2)
        K = np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1]])
        u, v = np.meshgrid(np.arange(size) + 0.5, np.arange(size) + 0.5)
        rays = np.stack([(u - K[0, 2]) / f, (v - K[1, 2]) / f, np.ones_like(u)], -1)
        out = []
        for k in range(views):
            yaw = 2 * math.pi * k / views
            R = Rotation.from_euler('y', yaw).as_matrix()  # view -> camera (y down: yaw about y)
            d = rays @ R.T
            lon = np.arctan2(d[..., 0], d[..., 2])
            lat = np.arcsin(np.clip(d[..., 1] / np.linalg.norm(d, axis=-1), -1, 1))
            mx = ((lon / (2 * math.pi) + 0.5) * w - 0.5).astype(np.float32)
            my = ((lat / math.pi + 0.5) * h - 0.5).astype(np.float32)
            out.append((f'v{k}', K, (size, size), mx, my, mat(R)))
        return out
    K = np.array([[s['fx'], 0, s['cx']], [0, s['fy'], s['cy']], [0, 0, 1]], float)
    D = np.array(s.get('dist') or [], float)
    if out_width and out_width > w:  # never upscale
        out_width = None
    if s['model'] == 'fisheye':
        D4 = np.zeros(4)
        D4[: min(4, len(D))] = D[:4]
        nw = out_width or w
        nh = round(nw * h / w)
        f = nw / 2 / math.tan(math.radians(min(fov_deg, 150)) / 2)
        Kn = np.array([[f, 0, nw / 2], [0, f, nh / 2], [0, 0, 1]])
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D4, np.eye(3), Kn, (nw, nh), cv2.CV_32FC1)
        return [('', Kn, (nw, nh), m1, m2, np.eye(4))]
    if not len(D) or not np.any(D):
        nw = out_width or w
        sc = nw / w
        Kn = K.copy()
        Kn[:2] *= sc
        return [('', Kn, (nw, round(h * sc)), None, None, np.eye(4))]
    Kn, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0, (w, h))
    if out_width:
        sc = out_width / w
        Kn = Kn.copy()
        Kn[:2] *= sc
        size = (out_width, round(h * sc))
    else:
        size = (w, h)
    m1, m2 = cv2.initUndistortRectifyMap(K, D, None, Kn, size, cv2.CV_32FC1)
    return [('', Kn, size, m1, m2, np.eye(4))]


def remap(img, m1, m2, size, nearest=False):
    import cv2

    if m1 is None:
        return img if img.shape[1] == size[0] else cv2.resize(img, size, interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA)
    return cv2.remap(img, m1, m2, cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


# ---------------------------------------------------------------- files


def read_ply(path):
    """x y z (float64) and r g b (uint8, 128 if absent) of a .ply vertex element (ascii or binary)."""
    with open(path, 'rb') as f:
        head, props, n, fmt = [], [], 0, 'ascii'
        while True:
            line = f.readline().decode('ascii', 'replace').strip()
            head.append(line)
            w = line.split()
            if not w:
                continue
            if w[0] == 'format':
                fmt = w[1]
            elif w[0] == 'element':
                cur = w[1]
                if cur == 'vertex':
                    n = int(w[2])
            elif w[0] == 'property' and cur == 'vertex':
                props.append((w[-1], w[1]))
            elif w[0] == 'end_header':
                break
        types = {
            'float': 'f4',
            'float32': 'f4',
            'double': 'f8',
            'float64': 'f8',
            'uchar': 'u1',
            'uint8': 'u1',
            'char': 'i1',
            'int8': 'i1',
            'short': 'i2',
            'int16': 'i2',
            'ushort': 'u2',
            'uint16': 'u2',
            'int': 'i4',
            'int32': 'i4',
            'uint': 'u4',
            'uint32': 'u4',
        }
        if fmt == 'ascii':
            a = np.loadtxt(f, max_rows=n, ndmin=2)
            col = {name: a[:, k] for k, (name, _) in enumerate(props)}
        else:
            end = '<' if fmt == 'binary_little_endian' else '>'
            dt = np.dtype([(name, end + types[ty]) for name, ty in props])
            a = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
            col = {name: a[name] for name, _ in props}
    xyz = np.column_stack([col['x'], col['y'], col['z']]).astype(np.float64)
    rgb = np.column_stack([col['red'], col['green'], col['blue']]).astype(np.uint8) if 'red' in col else np.full((n, 3), 128, np.uint8)
    return xyz, rgb


def write_ply(path, xyz, rgb):
    rec = np.zeros(len(xyz), dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
    rec['x'], rec['y'], rec['z'] = np.asarray(xyz, np.float32).T
    rec['r'], rec['g'], rec['b'] = np.asarray(rgb, np.uint8).T
    with open(path, 'wb') as f:
        f.write(
            f'ply\nformat binary_little_endian 1.0\nelement vertex {len(rec)}\n'
            'property float x\nproperty float y\nproperty float z\n'
            'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n'.encode()
        )
        f.write(rec.tobytes())


def write_colmap(path, cams, imgs, xyz, rgb):
    """COLMAP text model. cams: {id: (w, h, fx, fy, cx, cy)}; imgs: [(id, cam_id, name, T_world_cam)]."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, 'cameras.txt'), 'w') as f:
        for cid, (w, h, fx, fy, cx, cy) in cams.items():
            f.write(f'{cid} PINHOLE {w} {h} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}\n')
    with open(os.path.join(path, 'images.txt'), 'w') as f:
        for iid, cid, name, Twc in imgs:
            Tcw = inv(Twc)
            x, y, z, w = Rotation.from_matrix(Tcw[:3, :3]).as_quat()
            t = Tcw[:3, 3]
            f.write(f'{iid} {w:.9f} {x:.9f} {y:.9f} {z:.9f} {t[0]:.6f} {t[1]:.6f} {t[2]:.6f} {cid} {name}\n\n')
    with open(os.path.join(path, 'points3D.txt'), 'w') as f:
        for j, (p, c) in enumerate(zip(xyz, rgb), 1):
            f.write(f'{j} {p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} 0\n')
