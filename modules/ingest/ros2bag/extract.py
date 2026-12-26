"""ros2bag -> image_set: frames from one camera topic (+ optional pinhole views of a 360 camera), imu.csv.

Generic on purpose: no topic names, extrinsics or masks of a particular rig.
Frame selection is time based (fps) with an optional sharpest-in-window pick.
"""

import json
import os
import sys
import numpy as np
from loom_cv import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loom
from baglib import IMAGE_TYPES, inventory, messages, stamp

E = os.environ
P = lambda k: E[f'LOOM_P_{k.upper()}']
BAG, OUT = E['LOOM_IN_BAG'], E['LOOM_OUT']
inv = inventory(BAG)
json.dump(inv, open(os.path.join(OUT, 'bag_manifest.json'), 'w'), indent=1)

cams = [t for t in inv['topics'] if t['type'] in IMAGE_TYPES]
if not cams:
    sys.exit('no image topic in this bag: ' + ', '.join(t['topic'] for t in inv['topics']))
topic = P('camera_topic')
if topic == 'auto':
    topic = max(cams, key=lambda t: t['count'])['topic']
cam = next((t for t in cams if t['topic'] == topic), None) or sys.exit(f'{topic} is not an image topic')
print(f'camera topic {topic} ({cam["type"]}, {cam["count"]} msgs); others: {[t["topic"] for t in cams if t is not cam]}')


class Decoder:
    """Image / CompressedImage / foxglove CompressedVideo -> BGR uint8."""

    def __init__(self):
        self.ctx = None

    def __call__(self, msg):
        name = type(msg).__name__
        if name == 'CompressedImage':
            return [cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)]
        if name == 'Image':
            a = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
            enc = msg.encoding.lower()
            ch = {'mono8': 1, '8uc1': 1, 'rgb8': 3, 'bgr8': 3, '8uc3': 3, 'rgba8': 4, 'bgra8': 4}.get(enc)
            if ch is None:
                sys.exit(f'unsupported Image encoding {msg.encoding}')
            a = a[:, : msg.width * ch].reshape(msg.height, msg.width, ch)
            conv = {
                'mono8': cv2.COLOR_GRAY2BGR,
                '8uc1': cv2.COLOR_GRAY2BGR,
                'rgb8': cv2.COLOR_RGB2BGR,
                'rgba8': cv2.COLOR_RGBA2BGR,
                'bgra8': cv2.COLOR_BGRA2BGR,
            }.get(enc)
            return [cv2.cvtColor(a, conv) if conv is not None else a.copy()]
        # foxglove CompressedVideo: a stream; one packet may give 0..n frames
        import av

        if self.ctx is None:
            self.ctx = av.CodecContext.create({'h265': 'hevc'}.get(msg.format, msg.format), 'r')
            self.ctx.thread_type = 'AUTO'
        try:
            return [f.to_ndarray(format='bgr24') for f in self.ctx.decode(av.Packet(bytes(msg.data)))]
        except av.error.InvalidDataError:  # stream starts before the first keyframe
            return []


def pinhole_views(W, H, n, fov, pitch, size):
    """Remap tables equirect -> n pinhole views evenly spaced in yaw. Camera: x right, y down, z forward."""
    if abs(W / H - 2) > 0.01:
        sys.exit(f'equirect_views needs a 2:1 equirectangular stream, got {W}x{H}')
    S = size or W // 4
    f = S / 2 / np.tan(np.radians(fov) / 2)
    jj, ii = np.meshgrid(np.arange(S) + 0.5, np.arange(S) + 0.5)
    rays = np.stack([(jj - S / 2) / f, (ii - S / 2) / f, np.ones_like(jj)], -1)
    views = []
    for k in range(n):
        y, p = 2 * np.pi * k / n, np.radians(pitch)
        fw = np.array([np.cos(p) * np.cos(y), np.cos(p) * np.sin(y), np.sin(p)])
        rt = np.array([np.sin(y), -np.cos(y), 0.0])
        d = rays @ np.column_stack([rt, np.cross(fw, rt), fw]).T
        az = np.arctan2(d[..., 1], d[..., 0])
        el = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))
        views.append(((((0.5 - az / (2 * np.pi)) * W - 0.5) % W).astype(np.float32), ((0.5 - el / np.pi) * H - 0.5).astype(np.float32)))
    return views, S, f


fps, sharp_pick = float(P('fps')), P('sharp_pick') == '1'
start, dur = float(P('start_s')), float(P('duration_s'))
n_views = int(P('equirect_views'))
os.makedirs(os.path.join(OUT, 'images'), exist_ok=True)
dec, views, rows, t0 = Decoder(), None, [], None
best = None  # (window, sharpness, time, frame) of the current window


def sharpness(img):
    g = cv2.cvtColor(cv2.resize(img, (img.shape[1] // 4, img.shape[0] // 4)), cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(g, cv2.CV_64F).var()


def write(t, img):
    global views
    i = len(rows) + 1
    if n_views:
        if views is None:
            views, S, f = pinhole_views(img.shape[1], img.shape[0], n_views, float(P('view_fov')), float(P('view_pitch')), int(P('view_size')))
            json.dump(
                {'model': 'PINHOLE', 'size': S, 'params': [f, f, S / 2, S / 2], 'n_views': n_views, 'pitch': float(P('view_pitch'))},
                open(os.path.join(OUT, 'views.json'), 'w'),
                indent=1,
            )
        for k, (mx, my) in enumerate(views):
            os.makedirs(os.path.join(OUT, 'images', f'v{k}'), exist_ok=True)
            cv2.imwrite(
                os.path.join(OUT, 'images', f'v{k}', f'{i:05d}.jpg'),
                cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP),
                [cv2.IMWRITE_JPEG_QUALITY, 95],
            )
    else:
        cv2.imwrite(os.path.join(OUT, 'images', f'frame_{i:05d}.jpg'), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    rows.append((f'{i:05d}', t))
    if i % 50 == 0:
        print(f'  {i} frames', flush=True)


for k_msg, (_, msg, tb) in enumerate(messages(BAG, [topic])):
    loom.progress(k_msg, cam['count'], 'messages')
    ts = stamp(msg) if P('time_source') == 'header' else tb
    ts = tb if ts is None else ts
    for img in dec(msg):
        t0 = ts if t0 is None else t0
        rel = ts - t0
        if rel < start:
            continue
        if dur and rel > start + dur:
            break
        if fps <= 0:
            write(ts, img)
            continue
        win = int((rel - start) * fps)
        if best is not None and win != best[0]:
            write(best[2], best[3])
            best = None
        s = sharpness(img) if sharp_pick else 0.0
        if best is None or s > best[1]:
            best = (win, s, ts, img)
    else:
        continue
    break
if best is not None:
    write(best[2], best[3])

with open(os.path.join(OUT, 'frames.csv'), 'w') as f:
    f.write('name,timestamp\n')
    f.writelines(f'{n},{t:.6f}\n' for n, t in rows)
print(f'{len(rows)} frames from {topic}' + (f' x {n_views} views' if n_views else ''))

imu = [t for t in inv['topics'] if t['kind'] == 'imu']
if P('export_imu') == '1' and imu:
    with open(os.path.join(OUT, 'imu.csv'), 'w') as f:
        f.write('timestamp,ax,ay,az,gx,gy,gz\n')
        for _, m, tb in messages(BAG, [imu[0]['topic']]):
            a, g = m.linear_acceleration, m.angular_velocity
            f.write(f'{stamp(m) or tb:.6f},{a.x},{a.y},{a.z},{g.x},{g.y},{g.z}\n')
    print(f'imu.csv from {imu[0]["topic"]}')
