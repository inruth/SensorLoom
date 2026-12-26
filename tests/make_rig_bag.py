"""An artificial recording of a sensor rig, to run the rig pipelines without real data.

    python tests/make_rig_bag.py OUT_DIR                      writes OUT_DIR/bag (mcap), rig.toml, truth.tum
    python tests/make_rig_bag.py OUT_DIR --check TRAJECTORY   compares a .tum trajectory with OUT_DIR/truth.tum

A rig (IMU as its base, a LiDAR and a camera mounted off centre and turned) is carried once around a
furnished room, about 10 m in 24 s, and stands still at both ends. All sensors see the same room by ray
casting; the IMU values are the derivatives of the same path. Same output every time.
"""

import argparse
import math
import os
import sys

import cv2
import numpy as np

T0 = 1_700_000_000  # s, a wall clock time as real recordings have
SECONDS = 24.0
IMU_HZ, SCAN_HZ, CAM_HZ = 200, 10, 5
G = 9.81

# where the sensors sit on the rig: xyz (m) and roll, pitch, yaw (degrees) in the IMU's frame
LIDAR = ([0.25, -0.15, 0.20], [6.0, -4.0, 70.0])
CAMERA = ([-0.10, 0.12, 0.08], [-95.0, 0.0, -125.0])  # looks ahead and to the outside of the loop
BEAMS, COLUMNS = np.radians(np.linspace(-40, 40, 32)), 300
W, H, F, DIST = 320, 240, 190.0, [-0.08, 0.01, 0.0, 0.0, 0.0]

ROOM = np.array([[-4.0, -3.0, 0.0], [4.0, 3.0, 2.7]])
BOXES = np.array(
    [
        [[-0.6, -0.4, 0.0], [0.6, 0.4, 0.8]],  # block in the middle
        [[-4.0, -1.0, 0.0], [-3.5, 0.9, 2.0]],  # cupboard
        [[-1.2, 2.6, 0.0], [1.4, 3.0, 1.2]],  # sideboard
        [[2.9, 2.0, 0.0], [3.3, 2.4, 2.7]],  # pillar
        [[-2.9, -2.8, 0.0], [-2.2, -2.2, 0.6]],  # crate
        [[2.6, -2.7, 0.7], [3.8, -1.4, 0.8]],  # table top
        [[3.1, -2.2, 0.0], [3.3, -2.0, 0.7]],  # its leg
        [[0.2, -3.0, 0.9], [1.4, -2.8, 1.9]],  # wall cabinet
    ]
)

# --check: the worst values accepted. Measured with the default settings: 2.0 to 2.3 cm and 0.6 degrees with four
# different noises; at least 11.8 cm when the odometry or the loop closure gets a wrong place for the LiDAR
MAX_RMSE_M, MAX_RMSE_DEG, MIN_COVER = 0.07, 3.0, 0.9


# ---------------------------------------------------------------- the path
def quat(rpy):
    """x y z w of roll, pitch, yaw (rad, N x 3), turned about x, then y, then z as in a rig file."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(np.asarray(rpy) / 2).T, np.sin(np.asarray(rpy) / 2).T
    return np.stack([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy, cr * cp * cy + sr * sp * sy], -1)


def matrix(q):
    x, y, z, w = np.moveaxis(np.asarray(q, float), -1, 0)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]
    rows += [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]
    rows += [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return np.stack(rows, -1).reshape(*x.shape, 3, 3)


def walk(t):
    """Position (N x 3) and orientation (x y z w) of the rig's base, t in seconds from the start."""

    def ramp(x):  # integral of a smooth step from 0 to 1
        c = np.clip(x, 0, 1)
        return c**6 - 3 * c**5 + 2.5 * c**4 + np.maximum(x - 1, 0)

    t = np.asarray(t, float)
    a = 2 * np.pi * (ramp((t - 2) / 3) - ramp((t - 19) / 3)) / (17 / 3)  # stands until 2 s and from 22 s
    p = np.stack([2.0 * np.cos(a), 1.3 * np.sin(a), 1.2 + 0.03 * np.sin(8 * a) + 0.01 * np.sin(20 * a)], -1)
    rpy = np.stack([np.radians(3) * np.sin(5 * a), np.radians(4 + 2 * np.sin(7 * a)), a + np.pi / 2], -1)
    return p, quat(rpy)


def imu(t, h=1e-3):
    """Acceleration with gravity (m/s²) and turn rate (rad/s) in the IMU's own frame."""
    (p0, q0), (p1, q1), (p2, q2) = walk(t - h), walk(t), walk(t + h)
    R = matrix(q1)
    acc = np.einsum('nji,nj->ni', R, (p0 - 2 * p1 + p2) / h**2 + [0, 0, G])
    S = np.einsum('nji,njk->nik', R, (matrix(q2) - matrix(q0)) / (2 * h))
    return acc, np.stack([S[:, 2, 1], S[:, 0, 2], S[:, 1, 0]], -1)


def sensor_pose(t, mount):
    p, q = walk(t)
    R = matrix(q)
    return p + R @ np.array(mount[0]), R @ matrix(quat(np.radians(mount[1])))


# ---------------------------------------------------------------- the room
def cast(o, d):
    """Distance along each ray (origins o, directions d, N x 3) to the first surface, the box hit (-1 = room), the axis its face looks along."""
    with np.errstate(divide='ignore', invalid='ignore'):
        inv = 1 / np.where(np.abs(d) < 1e-12, 1e-12, d)
        far = np.maximum((ROOM[0] - o) * inv, (ROOM[1] - o) * inv)
        axis = far.argmin(1)
        dist, box = far.min(1), np.full(len(d), -1)
        for k, (lo, hi) in enumerate(BOXES):
            a, b = (lo - o) * inv, (hi - o) * inv
            near = np.minimum(a, b)
            enter = near.max(1)
            hit = (enter > 0) & (enter < np.maximum(a, b).min(1)) & (enter < dist)
            dist[hit], box[hit], axis[hit] = enter[hit], k, near[hit].argmax(1)
    return dist, box, axis


def pattern():
    """1024 x 1024 BGR picture with coarse and fine spots, 1 cm per pixel."""
    rng = np.random.default_rng(1)
    img = sum(w * cv2.resize(rng.random((n, n, 3), np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC) for n, w in ((8, 0.8), (32, 0.7), (128, 0.5)))
    return np.clip((0.35 * img + 0.65 * img.mean(2, keepdims=True)) * 220 - 90, 0, 255).astype(np.float32)


def picture(t, rays, spots, tint):
    o, R = sensor_pose(t, CAMERA)
    d = rays @ R.T
    dist, box, axis = cast(o, d)
    hit = o + d * dist[:, None]
    uv = hit[np.arange(len(hit))[:, None], np.array([[1, 2], [0, 2], [0, 1]])[axis]] * 100
    side = d[np.arange(len(d)), axis] > 0  # opposite walls look different
    uv = np.mod(uv + 137 * ((box + 1) * 3 + axis)[:, None] + 411 * side[:, None], 1023).astype(np.float32)
    look = cv2.remap(spots, uv[:, 0].reshape(H, W), uv[:, 1].reshape(H, W), cv2.INTER_LINEAR)
    return np.clip(look * tint[box + 1, axis].reshape(H, W, 3), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- the recording
def write_recording(path):
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    M = ts.types
    V3, Q = M['geometry_msgs/msg/Vector3'], M['geometry_msgs/msg/Quaternion']
    rng = np.random.default_rng(0)
    out = []  # (time of recording in ns, topic, type, data)

    def head(ns, frame):
        return M['std_msgs/msg/Header'](stamp=M['builtin_interfaces/msg/Time'](sec=T0 + ns // 10**9, nanosec=ns % 10**9), frame_id=frame)

    def put(topic, ns, msgtype, late=0, **fields):
        out.append((T0 * 10**9 + ns + late, topic, msgtype, ts.serialize_cdr(M[msgtype](**fields), msgtype)))

    # the camera's place is in the recording, the LiDAR's in the rig file
    x, y, z, w = map(float, quat(np.radians(CAMERA[1])))
    place = M['geometry_msgs/msg/Transform'](translation=V3(**dict(zip('xyz', CAMERA[0]))), rotation=Q(x=x, y=y, z=z, w=w))
    tf = M['geometry_msgs/msg/TransformStamped'](header=head(0, 'imu_link'), child_frame_id='camera_optical', transform=place)
    put('/tf_static', 0, 'tf2_msgs/msg/TFMessage', transforms=[tf])

    stamps = np.arange(int(SECONDS * IMU_HZ)) * (10**9 // IMU_HZ)
    acc, gyro = imu(stamps * 1e-9)
    acc, gyro = acc + rng.normal(0, 0.02, acc.shape), gyro + rng.normal(0, 0.002, gyro.shape)
    for ns, a, g in zip(stamps.tolist(), acc.tolist(), gyro.tolist()):
        put(
            '/imu/data',
            ns,
            'sensor_msgs/msg/Imu',
            header=head(ns, 'imu_link'),
            orientation=Q(x=0.0, y=0.0, z=0.0, w=1.0),
            orientation_covariance=np.array([-1.0] + [0.0] * 8),  # -1: this IMU gives no orientation
            angular_velocity=V3(*g),
            angular_velocity_covariance=np.zeros(9),
            linear_acceleration=V3(*a),
            linear_acceleration_covariance=np.zeros(9),
        )

    # one turn per scan, all beams of a column at the same time
    turn = np.repeat(np.arange(COLUMNS), len(BEAMS))
    az, el = 2 * np.pi * turn / COLUMNS, np.tile(BEAMS, COLUMNS)
    rays = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], -1)
    late = 10**9 // SCAN_HZ
    offsets = np.arange(COLUMNS) * (late // COLUMNS)
    PF = M['sensor_msgs/msg/PointField']
    fields = [PF(name=n, offset=4 * k, datatype=7, count=1) for k, n in enumerate('xyz')] + [PF(name='t', offset=12, datatype=6, count=1)]
    for k in range(int(SECONDS * SCAN_HZ)):
        ns = k * late
        p, R = sensor_pose((ns + offsets) * 1e-9, LIDAR)
        dist, _, _ = cast(p[turn], np.einsum('nij,nj->ni', R[turn], rays))
        a = np.zeros(len(rays), dtype=[('xyz', '<f4', 3), ('t', '<u4')])
        a['xyz'], a['t'] = rays * (dist + rng.normal(0, 0.01, len(rays)))[:, None], offsets[turn]
        put(
            '/lidar/points',
            ns,
            'sensor_msgs/msg/PointCloud2',
            late=late,  # recorded when the turn is complete
            header=head(ns, 'lidar_link'),
            height=1,
            width=len(a),
            fields=fields,
            is_bigendian=False,
            point_step=16,
            row_step=16 * len(a),
            data=np.frombuffer(a.tobytes(), np.uint8),
            is_dense=True,
        )

    K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    xy = cv2.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, np.array(DIST)).reshape(-1, 2)
    rays = np.column_stack([xy, np.ones(len(xy))])
    spots, tint = pattern(), np.random.default_rng(2).uniform(0.6, 1.2, (len(BOXES) + 1, 3, 3))
    for k in range(int(SECONDS * CAM_HZ)):
        ns = k * (10**9 // CAM_HZ) + 7_000_000  # not at the times of the scans
        jpg = cv2.imencode('.jpg', picture(ns * 1e-9, rays, spots, tint), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].ravel()
        put('/camera/image/compressed', ns, 'sensor_msgs/msg/CompressedImage', late=20_000_000, header=head(ns, 'camera_optical'), format='jpeg', data=jpg)
        put(
            '/camera/camera_info',
            ns,
            'sensor_msgs/msg/CameraInfo',
            late=20_000_000,
            header=head(ns, 'camera_optical'),
            height=H,
            width=W,
            distortion_model='plumb_bob',
            d=np.array(DIST),
            k=K.ravel(),
            r=np.eye(3).ravel(),
            p=np.column_stack([K, np.zeros(3)]).ravel(),
            binning_x=0,
            binning_y=0,
            roi=M['sensor_msgs/msg/RegionOfInterest'](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
        )

    out.sort(key=lambda m: m[0])
    with Writer(path, version=8, storage_plugin=StoragePlugin.MCAP) as wr:
        conn = {}
        for ns, topic, msgtype, data in out:
            if topic not in conn:
                conn[topic] = wr.add_connection(topic, msgtype, typestore=ts)
            wr.write(conn[topic], ns, data)


RIG = f"""# the rig of tests/make_rig_bag.py
[rig]
name = "Artificial rig"
base = "imu"

[[sensor]]
id = "imu"
type = "imu"
topic = "/imu/data"

[[sensor]]
id = "lidar"
type = "lidar"
topic = "/lidar/points"
min_range = 0.3
max_range = 30.0
extrinsic = {{ xyz = {LIDAR[0]}, rpy_deg = {LIDAR[1]} }}

[[sensor]]
id = "front"
type = "camera"
topic = "/camera/image/compressed"
model = "pinhole"
intrinsics = "camera_info"
extrinsic = {{ from = "tf_static" }}
"""


def make(out):
    os.makedirs(out, exist_ok=True)
    write_recording(os.path.join(out, 'bag'))
    with open(os.path.join(out, 'rig.toml'), 'w', encoding='utf-8') as f:
        f.write(RIG)
    t = np.arange(0, SECONDS, 0.01)
    p, q = walk(t)
    with open(os.path.join(out, 'truth.tum'), 'w', encoding='utf-8') as f:
        for ti, row in zip(t, np.column_stack([p, q])):
            f.write(f'{T0 + ti:.6f} ' + ' '.join(f'{v:.9f}' for v in row) + '\n')


# ---------------------------------------------------------------- comparing a trajectory
def compare(truth, traj):
    """(RMSE in m, RMSE in degrees, share of the walk covered) of a trajectory (N x 8, as in a .tum file), after
    the one rigid turn and shift that fits its positions best. A trajectory of another sensor than the base fails:
    its positions swing around the base's when the rig turns, and its axes are turned."""
    inside = (traj[:, 0] >= truth[0, 0]) & (traj[:, 0] <= truth[-1, 0])
    a = traj[inside]
    if len(a) < 10:
        return math.inf, math.inf, 0.0
    want = np.column_stack([np.interp(a[:, 0], truth[:, 0], truth[:, k]) for k in (1, 2, 3)])
    q = truth[np.clip(np.searchsorted(truth[:, 0], a[:, 0]), 0, len(truth) - 1), 4:8]  # 10 ms steps: at most 0.3 degrees off
    ca, cw = a[:, 1:4].mean(0), want.mean(0)
    U, _, Vt = np.linalg.svd((want - cw).T @ (a[:, 1:4] - ca))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    err = (a[:, 1:4] - ca) @ R.T + cw - want
    rel = np.einsum('nji,njk->nik', matrix(q), R @ matrix(a[:, 4:8]))
    deg = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    cover = (a[-1, 0] - a[0, 0]) / (truth[-1, 0] - truth[0, 0])
    return float(np.sqrt((err**2).sum(1).mean())), float(np.sqrt((deg**2).mean())), float(cover)


def check(out, path):
    rmse, deg, cover = compare(np.loadtxt(os.path.join(out, 'truth.tum')), np.loadtxt(path, ndmin=2))
    print(f'{path}: {rmse * 100:.1f} cm and {deg:.2f} degrees off (RMSE), {cover:.0%} of the walk')
    if rmse > MAX_RMSE_M or deg > MAX_RMSE_DEG or cover < MIN_COVER:
        sys.exit(f'error: more than {MAX_RMSE_M * 100:.0f} cm or {MAX_RMSE_DEG:.0f} degrees off, or less than {MIN_COVER:.0%} of the walk')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out')
    ap.add_argument('--check', metavar='TRAJECTORY')
    args = ap.parse_args()
    if args.check:
        check(args.out, args.check)
    else:
        make(args.out)
