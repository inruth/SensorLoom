"""Recordings (ROS 2 bags in mcap or sqlite3, ROS 1 bags) read with rosbags: plain Python, no ROS install, also on Windows.

r = open_bag(path); topics(r); messages(r, topic); camera_frames(r, topic, msgtype); cloud(msg)
"""

import re

import numpy as np

LIDAR_MSG = 'sensor_msgs/msg/PointCloud2'
IMU_MSG = 'sensor_msgs/msg/Imu'
IMAGE_MSGS = ('sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage')
VIDEO_MSG = 'foxglove_msgs/msg/CompressedVideo'  # an H.264 / H.265 / AV1 / VP9 stream, one packet per message
CAMERA_MSGS = IMAGE_MSGS + (VIDEO_MSG,)
INFO_MSG = 'sensor_msgs/msg/CameraInfo'
TF_MSG = 'tf2_msgs/msg/TFMessage'


class BagError(Exception):
    """A problem with a recording, worded for the person who made it."""


def open_bag(path):
    """rosbags AnyReader for a ROS 2 (mcap / sqlite3) or ROS 1 bag; no ROS install needed."""
    from pathlib import Path

    from rosbags.highlevel import AnyReader, AnyReaderError
    from rosbags.typesys import Stores, get_typestore

    path, parts = Path(path), [Path(path)]
    if path.is_dir() and not (path / 'metadata.yaml').exists():  # only the recording's files
        parts = next((sorted(f) for e in ('mcap', 'db3', 'bag') if (f := [*path.glob(f'*.{e}')])), parts)
        # one recording split into files is called name_0, name_1, ...; anything else is several recordings
        if len({re.sub(r'_\d+$', '', p.stem) if p.suffix != '.bag' else p.stem for p in parts}) > 1:
            raise BagError(f'{path} holds several recordings, choose one of its files: ' + ', '.join(p.name for p in parts))
    try:
        r = AnyReader(parts, default_typestore=get_typestore(Stores.ROS2_JAZZY))
        r.open()
    except (AnyReaderError, FileNotFoundError) as e:
        raise BagError(
            f'cannot open the recording {path}: {e}\nIf the recording was cut off (power, full disk), its file is incomplete. '
            f'Repair an .mcap with "mcap recover" (github.com/foxglove/mcap), a ROS 1 .bag with "rosbag reindex".'
        ) from None
    return r


def topics(reader):
    """{topic: (msgtype, count)}"""
    out = {}
    for c in reader.connections:
        n, cnt = out.get(c.topic, (c.msgtype, 0))
        out[c.topic] = (c.msgtype, cnt + c.msgcount)
    return out


def messages(reader, topic, limit=None, clock='header'):
    """(time_s, msg) for one topic, in recording order; clock: the message's own time (header) or when it was recorded (bag)."""
    conns = [c for c in reader.connections if c.topic == topic]
    n = 0
    for c, t_bag, raw in reader.messages(connections=conns):
        msg = reader.deserialize(raw, c.msgtype)
        yield (t_bag * 1e-9 if clock == 'bag' else stamp(msg, c.msgtype)), msg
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


def camera_frames(reader, topic, msgtype, want=None, clock='header'):
    """(time_s, BGR image or None) for every frame of a camera topic, in order.

    Image and CompressedImage topics: one frame per message. Video topics (CompressedVideo):
    the stream is decoded in order, as a video needs, and each picture gets the time of the
    packet it came from. `want(t)` says whether the caller needs the picture; for the others
    None is yielded and the conversion skipped."""
    if msgtype != VIDEO_MSG:
        for t, msg in messages(reader, topic, clock=clock):
            yield t, (image(msg, msgtype) if want is None or want(t) else None)
        return
    import av

    codec, started, times = None, False, []

    def out(packet):
        nonlocal codec, started
        try:
            frames = codec.decode(packet)
            if not started:
                # Decoding on all cores is much faster, but reports a bad packet late and then loses good pictures. So
                # only from here on: a recording can start before the video's first full picture.
                started, codec = True, av.CodecContext.create(codec.name, 'r')
                codec.thread_type = 'AUTO'
                frames = codec.decode(packet)
        except av.error.InvalidDataError:
            return
        for f in frames:
            if f.pts is not None:
                t = times[f.pts]
                yield t, (f.to_ndarray(format='bgr24') if want is None or want(t) else None)

    for t, msg in messages(reader, topic, clock=clock):
        if codec is None:
            fmt = {'h264': 'h264', 'h265': 'hevc', 'hevc': 'hevc', 'av1': 'av1', 'vp9': 'vp9'}.get(msg.format.lower())
            if fmt is None:
                raise BagError(f'{topic}: video format {msg.format!r} is not supported (h264, h265, av1, vp9)')
            codec = av.CodecContext.create(fmt, 'r')
        packet = av.Packet(bytes(msg.data))  # one message = one frame (foxglove CompressedVideo), so no stream parser
        packet.pts = len(times)  # comes back on the picture, also when the decoder drops or delays some
        times.append(t)
        yield from out(packet)
    if codec is not None:
        yield from out(None)  # the frames still inside the decoder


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
            raise BagError(f'cannot decode a compressed image (format {msg.format!r})')
        return img
    enc = msg.encoding.lower()
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    if enc in ('bgr8', 'rgb8', '8uc3'):
        img = buf.reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        return img[..., ::-1].copy() if enc == 'rgb8' else img.copy()
    if enc in ('bgra8', 'rgba8', '8uc4'):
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
    raise BagError(f'image encoding {msg.encoding!r} is not supported yet')
