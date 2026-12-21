"""Entry map: LiDAR scans placed with the trajectory -> map.ply (world frame, voxel filtered).

Each point is moved with the pose at its own time (deskew) when the scan has a per-point time
field; otherwise with the pose at the scan time. Colours are added later by `views`.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import Trajectory, cloud, load_resolved, messages, open_bag, sensors_of, write_ply  # noqa: E402

E = os.environ
OUT = E['LOOM_OUT']
P = lambda k: E['LOOM_P_' + k.upper()]  # noqa: E731
VOX, EVERY, STEP = float(P('map_voxel')), int(P('scan_every')), int(P('point_step'))
rj = load_resolved(E['LOOM_IN_RIG'])
traj = Trajectory(E['LOOM_IN_TRAJECTORY'])
lidar = sensors_of(rj, 'lidar')[0]
T_base_lidar = lidar['T_base_sensor']


def place(xyz, t):
    """Sensor points -> world, each with the base pose at its time (times bucketed to 1 ms)."""
    tb = np.round(t, 3)
    u, inv = np.unique(tb, return_inverse=True)
    T = traj.poses(u) @ T_base_lidar
    return np.einsum('nij,nj->ni', T[inv, :3, :3], xyz) + T[inv, :3, 3]


def voxel_keep(pts):
    """One point per voxel (the first)."""
    k = np.floor(pts / VOX).astype(np.int64)
    _, idx = np.unique(k, axis=0, return_index=True)
    return pts[np.sort(idx)]


loom.stage('scans')
reader = open_bag(E['LOOM_IN_BAG'])
chunks, buf, n_in = [], [], 0
try:
    for n, (t_msg, msg) in enumerate(messages(reader, lidar['topic']), 1):
        if t_msg > traj.t[-1] + 1.0:  # past the end of the trajectory (a shortened test run)
            break
        loom.progress(n, lidar['messages'], 'scans')
        if (n - 1) % EVERY:
            continue
        xyz, t = cloud(msg, STEP)
        t = t + lidar['time_offset_s']
        r = np.linalg.norm(xyz, axis=1)
        k = (r > lidar['min_range']) & (r < lidar['max_range']) & traj.covers(t)
        if k.sum() < 10:
            continue
        n_in += int(k.sum())
        buf.append(voxel_keep(place(xyz[k], t[k])))
        if len(buf) >= 50:
            chunks.append(voxel_keep(np.vstack(buf)))
            buf = []
finally:
    reader.close()
if buf:
    chunks.append(voxel_keep(np.vstack(buf)))
if not chunks:
    sys.exit('map: no LiDAR points inside the trajectory time range')
pts = voxel_keep(np.vstack(chunks)).astype(np.float32)

write_ply(os.path.join(OUT, 'map.ply'), pts, np.full((len(pts), 3), 128, np.uint8))
lo, hi = pts.min(0), pts.max(0)
print(f'{n_in:,} points in, {len(pts):,} in the map ({VOX * 100:.0f} cm voxels), extent {np.round(hi - lo, 1)} m')
json.dump({'points': len(pts), 'voxel_m': VOX, 'extent_m': (hi - lo).tolist()}, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
loom.metric('map_points', len(pts))
