"""Entry scan: what is in a recording, and a first guess at the rig -> scan.json.

Sensorloom Studio's New custom rig wizard starts from this: every topic with its type, rate and frame,
the static transforms, and a suggested sensor list (point clouds are LiDARs, Imu is an IMU,
colour images and video streams are cameras; depth images, camera_info and others are left out). Nothing is
decided here; the wizard shows it and the user changes it.
"""

import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import CAMERA_MSGS, IMU_MSG, INFO_MSG, LIDAR_MSG, TF_MSG, RigError, VIDEO_MSG, find_camera_info, first_image, frame_id, messages, open_bag, topics  # noqa: E402

E = os.environ
OUT = E['LOOM_OUT']


def slug(topic):
    """A short sensor id from a topic: /camera/front_left/image_raw -> front_left."""
    parts = [
        p
        for p in topic.strip('/').split('/')
        if p not in ('image_raw', 'image', 'compressed', 'image_color', 'image_rect', 'points', 'data', 'raw', 'compressed_video', 'video', 'h264', 'h265')
    ]
    for p in reversed(parts):
        if p not in ('camera', 'cameras', 'sensors', 'sensor', 'color'):
            return re.sub(r'[^a-z0-9_]', '_', p.lower()) or 'sensor'
    return re.sub(r'[^a-z0-9_]', '_', parts[-1].lower()) if parts else 'sensor'


def accel_size(reader, topic, n=200):
    """Median size of an IMU's first accelerations: about 9.8 when it reports m/s², about 1 when it reports g."""
    a = [[m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z] for _, m in messages(reader, topic, limit=n)]
    return float(np.median(np.linalg.norm(a, axis=1))) if a else 0.0


loom.stage('scan')
try:
    reader = open_bag(E['LOOM_IN_BAG'])
except RigError as e:
    sys.exit(str(e))
try:
    tp = topics(reader)
    span = (reader.end_time - reader.start_time) * 1e-9
    out = {'bag': os.path.abspath(E['LOOM_IN_BAG']), 'seconds': span, 'topics': [], 'tf_edges': [], 'sensors': []}
    for t, (ty, n) in sorted(tp.items()):
        row = {'topic': t, 'type': ty, 'messages': n, 'rate_hz': round(n / max(span, 1e-9), 2), 'frame': ''}
        if ty in (LIDAR_MSG, IMU_MSG, INFO_MSG) or ty in CAMERA_MSGS:
            _, msg = next(messages(reader, t, limit=1), (None, None))
            if msg is not None:
                row['frame'] = frame_id(msg)
                if ty in CAMERA_MSGS:
                    row['encoding'] = getattr(msg, 'encoding', getattr(msg, 'format', ''))
                    try:
                        img = first_image(reader, t, ty)
                        row['width'], row['height'] = int(img.shape[1]), int(img.shape[0])
                    except Exception as e:  # unsupported encoding: still listed, flagged
                        row['problem'] = str(e)
                if ty == INFO_MSG:
                    row['distortion_model'] = msg.distortion_model
                    row['has_intrinsics'] = bool(msg.k[0] > 0)
                if ty == IMU_MSG:
                    row['accel_size'] = round(accel_size(reader, t), 3)
                if ty == LIDAR_MSG:
                    row['fields'] = [f.name for f in msg.fields]
        if ty == TF_MSG and t.endswith('tf_static'):
            for _, m in messages(reader, t):
                for tr in m.transforms:
                    e = [tr.header.frame_id.lstrip('/'), tr.child_frame_id.lstrip('/')]
                    if e not in out['tf_edges']:
                        out['tf_edges'].append(e)
        out['topics'].append(row)

    # first guess at the sensors
    seen = set()

    def new_id(base):
        k, i = base, 2
        while k in seen:
            k, i = f'{base}_{i}', i + 1
        seen.add(k)
        return k

    rows = {r['topic']: r for r in out['topics']}
    infos = {r['topic']: r for r in out['topics'] if r['type'] == INFO_MSG}
    for r in out['topics']:
        if r['type'] == LIDAR_MSG:
            out['sensors'].append(
                {'id': new_id('lidar' if not any(s['type'] == 'lidar' for s in out['sensors']) else slug(r['topic'])), 'type': 'lidar', 'topic': r['topic']}
            )
    lidar_topic = next((s['topic'] for s in out['sensors']), '')

    def shared(t):  # leading topic parts in common with the LiDAR (/ouster/imu next to /ouster/points)
        a, b = t.strip('/').split('/'), lidar_topic.strip('/').split('/')
        n = 0
        while n < min(len(a), len(b)) and a[n] == b[n]:
            n += 1
        return n

    for r in sorted(out['topics'], key=lambda r: -shared(r['topic'])):  # the LiDAR's own IMU first
        if r['type'] == IMU_MSG:
            out['sensors'].append(
                {'id': new_id('imu' if not any(s['type'] == 'imu' for s in out['sensors']) else slug(r['topic'])), 'type': 'imu', 'topic': r['topic']}
            )
    for r in out['topics']:
        if r['type'] not in CAMERA_MSGS:
            continue
        enc = str(r.get('encoding', '')).lower()
        if 'depth' in r['topic'] or enc in ('16uc1', 'mono16', '32fc1') or 'problem' in r:
            continue  # depth and unreadable images are not cameras for colour
        parent = r['topic'].rsplit('/', 1)[0]
        if r['type'] != VIDEO_MSG and r['type'].endswith('CompressedImage') and parent in rows and rows[parent]['type'] in CAMERA_MSGS:
            continue  # .../image_raw/compressed next to .../image_raw: one camera
        info = find_camera_info(tp, r['topic'])
        w, h = r.get('width', 0), r.get('height', 0)
        model = 'pinhole'
        if w and abs(w - 2 * h) <= 2 and (not info or not infos[info].get('has_intrinsics')):
            model = 'equirect'
        elif info and infos[info].get('distortion_model') in ('equidistant', 'fisheye', 'kannala_brandt'):
            model = 'fisheye'
        s = {'id': new_id(slug(r['topic'])), 'type': 'camera', 'topic': r['topic'], 'model': model, 'width': w, 'height': h}
        if info and infos[info].get('has_intrinsics'):
            s['camera_info_topic'] = info
        out['sensors'].append(s)
    for s in out['sensors']:
        s['frame'] = rows[s['topic']]['frame']
        if s['type'] == 'imu':
            s['accel_size'] = rows[s['topic']].get('accel_size', 0.0)
finally:
    reader.close()

with open(os.path.join(OUT, 'scan.json'), 'w') as f:
    json.dump(out, f, indent=1)
print(f'{span:.1f} s, {len(out["topics"])} topics, {len(out["tf_edges"])} static transforms')
for s in out['sensors']:
    print(f'  {s["type"]:<7}{s["id"]:<16}{s["topic"]}' + (f'  ({s["model"]})' if s['type'] == 'camera' else ''))
json.dump({'topics': len(out['topics']), 'sensors': len(out['sensors'])}, open(os.path.join(OUT, 'summary.json'), 'w'))
