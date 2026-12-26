"""Entry odometry: trajectory of the rig's base frame -> trajectory.tum (world <- base).

method = lio    LiDAR + IMU with rko-lio (needs an imu sensor)
method = lidar  LiDAR only with KISS-ICP
method = auto   lio when the rig has an IMU, else lidar
duration_s > 0  only the first seconds of the recording (a quick test)
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import cloud, from_xyz_quat, inv, load_resolved, messages, open_bag, sensors_of, to_xyz_quat, write_tum  # noqa: E402

E = os.environ
OUT = E['LOOM_OUT']
P = lambda k: E['LOOM_P_' + k.upper()]  # noqa: E731
rj = load_resolved(E['LOOM_IN_RIG'])
bag = E['LOOM_IN_BAG']
lidar = sensors_of(rj, 'lidar')[0]
imus = sensors_of(rj, 'imu')
method = P('method')
DURATION = float(P('duration_s'))
if method == 'auto':
    method = 'lio' if imus else 'lidar'
if method == 'lio' and not imus:
    sys.exit('odometry: method = lio needs an imu sensor in the rig file (or use method = lidar)')
print(f'odometry: {method}' + (f' (LiDAR {lidar["id"]} + IMU {imus[0]["id"]})' if method == 'lio' else f' (LiDAR {lidar["id"]} only)'))


def quat_xyz(T):
    x, q = to_xyz_quat(T)
    return [float(v) for v in [*q, *x]]


def run_lio():
    """rko-lio fed from here (not its own bag reader), so IMU units and the time limit apply."""
    from rko_lio.config import PipelineConfig
    from rko_lio.dataloaders.sequencer import LidarIMUSequencer
    from rko_lio.lio_pipeline import LIOPipeline

    imu = imus[0]
    deskew = lidar['time_field'] is not None
    if not deskew:
        print('odometry: the LiDAR has no per-point time: scans are not deskewed (fine when walking slowly)')
    cfg = PipelineConfig.from_dict(
        {
            'extrinsic_imu2base_quat_xyzw_xyz': quat_xyz(imu['T_base_sensor']),
            'extrinsic_lidar2base_quat_xyzw_xyz': quat_xyz(lidar['T_base_sensor']),
            'lio': {'min_range': lidar['min_range'], 'max_range': lidar['max_range'], 'voxel_size': float(P('voxel_size')), 'deskew': deskew},
            'log_dir': os.path.join(OUT, 'rko_lio'),
        }
    )
    pipe = LIOPipeline(cfg)
    scale, lag = imu['accel_scale'], imu['time_offset_s'] - lidar['time_offset_s']

    class Data:
        """IMU and LiDAR messages in recording order, as rko-lio's sequencer wants them."""

        def __len__(self):
            return lidar['messages'] + imu['messages']

        def __iter__(self):
            reader = open_bag(bag)
            conns = [c for c in reader.connections if c.topic in (lidar['topic'], imu['topic'])]
            t_end = None
            try:
                for c, _, raw in reader.messages(connections=conns):
                    msg = reader.deserialize(raw, c.msgtype)
                    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
                    if DURATION > 0:
                        t_end = t_end or t + DURATION
                        if t > t_end:
                            return
                    if c.topic == imu['topic']:
                        a, g = msg.linear_acceleration, msg.angular_velocity
                        yield (
                            'imu',
                            {
                                'time': int(round((t + lag) * 1e9)),
                                'acceleration': np.array([a.x, a.y, a.z]) * scale,
                                'angular_velocity': np.array([g.x, g.y, g.z]),
                            },
                        )
                    else:
                        xyz, tp = cloud(msg)
                        if len(xyz) < 100:
                            continue
                        ns = np.round(tp * 1e9).astype(np.int64)
                        yield 'lidar', {'start_time_ns': int(ns.min()), 'end_time_ns': int(ns.max()), 'scan': xyz, 'timestamps': ns}
            finally:
                reader.close()

    n = 0
    for kind, d in LidarIMUSequencer(Data()):
        if kind == 'imu':
            pipe.add_imu(time=d['time'], acceleration=d['acceleration'], angular_velocity=d['angular_velocity'])
        else:
            n += 1
            loom.progress(n, lidar['messages'], 'scans')
            pipe.register_scan(**d)
    ts, poses = pipe.lio.poses_with_timestamps()
    poses = np.asarray(poses)
    return np.column_stack([np.asarray(ts) * 1e-9, poses]) if len(poses) else np.zeros((0, 8))  # t x y z qx qy qz qw


def run_lidar():
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP

    cfg = KISSConfig()
    cfg.data.min_range, cfg.data.max_range = lidar['min_range'], lidar['max_range']
    cfg.data.deskew = lidar['time_field'] is not None
    cfg.mapping.voxel_size = float(P('voxel_size'))
    odo = KissICP(cfg)
    T_base_lidar = lidar['T_base_sensor']
    T_lidar_base = inv(T_base_lidar)
    reader = open_bag(bag)
    times, poses = [], []
    try:
        t_end = None
        for n, (t_msg, msg) in enumerate(messages(reader, lidar['topic']), 1):
            if DURATION > 0:
                t_end = t_end or t_msg + DURATION
                if t_msg > t_end:
                    break
            loom.progress(n, lidar['messages'], 'scans')
            xyz, t = cloud(msg)
            r = np.linalg.norm(xyz, axis=1)
            k = (r > lidar['min_range']) & (r < lidar['max_range'])
            xyz, t = xyz[k], t[k]
            if len(xyz) < 100:
                continue
            span = t.max() - t.min()
            ts = (t - t.min()) / span if span > 0 else np.full(len(t), 0.5)
            odo.register_frame(xyz, ts)
            times.append(float(t.min() + span / 2))  # KISS-ICP reports the pose at mid scan
            poses.append(T_base_lidar @ odo.last_pose @ T_lidar_base)  # world = base frame of the first scan
    finally:
        reader.close()
    return np.array(times), np.array(poses)


loom.stage(method)
if method == 'lio':
    a = run_lio()
    t = a[:, 0]
    T = np.array([from_xyz_quat(r[1:4], r[4:8]) for r in a])
else:
    t, T = run_lidar()
if len(t) < 2:
    sys.exit('odometry: no trajectory (fewer than two poses)')
t = t + lidar['time_offset_s']  # the same clock as the points and pictures of the next steps
write_tum(os.path.join(OUT, 'trajectory.tum'), t, T)
path_m = float(np.linalg.norm(np.diff(T[:, :3, 3], axis=0), axis=1).sum())
print(f'{len(t)} poses over {t[-1] - t[0]:.1f} s, {path_m:.1f} m travelled')
json.dump({'method': method, 'poses': len(t), 'seconds': float(t[-1] - t[0]), 'path_m': path_m}, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
loom.metric('path_m', round(path_m, 1))
