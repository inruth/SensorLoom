"""modules/fusion/rig: rig file checks, transforms, trajectory, camera models, and resolving a rig
against a small recording written here with rosbags (no ROS install, no download)."""

import math
import os
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, os.path.join(ROOT, 'modules', 'fusion', 'rig'))
import rigfile as rf  # noqa: E402

RIG = {
    'rig': {'base': 'lidar'},
    'sensor': [
        {'id': 'lidar', 'type': 'lidar', 'topic': '/lidar/points'},
        {'id': 'imu', 'type': 'imu', 'topic': '/imu', 'extrinsic': {'xyz': [0, 0, -0.05], 'rpy_deg': [0, 0, 0]}},
        {'id': 'cam', 'type': 'camera', 'topic': '/cam/image/compressed', 'model': 'pinhole'},
    ],
}


def test_good_rig_has_no_errors():
    assert rf.check_rig(RIG) == []


@pytest.mark.parametrize(
    'change, message',
    [
        (lambda r: r['sensor'].pop(0), 'needs a lidar sensor'),
        (lambda r: r['sensor'].pop(2), 'needs at least one camera'),
        (lambda r: r['sensor'][1].update(type='gps'), 'type must be one of'),
        (lambda r: r['sensor'][2].update(id='imu'), 'id used twice'),
        (lambda r: r['sensor'][1].update(extrinsic={'xyz': [0, 0]}), 'extrinsic must be'),
        (lambda r: r['sensor'][2].update(model='spherical'), 'model must be one of'),
        (lambda r: r['sensor'][2].update(intrinsics={'fx': 500}), 'intrinsics must be'),
        (lambda r: r['rig'].update(base='gps'), 'is not a sensor id'),
    ],
)
def test_rig_mistakes_are_named(change, message):
    import copy

    r = copy.deepcopy(RIG)
    change(r)
    assert any(message in e for e in rf.check_rig(r)), rf.check_rig(r)


def test_load_rig_reports_file_and_toml_errors(tmp_path):
    with pytest.raises(rf.RigError, match='not found'):
        rf.load_rig(str(tmp_path / 'none.toml'))
    (tmp_path / 'bad.toml').write_text('[[sensor]\n')
    with pytest.raises(rf.RigError, match='not valid TOML'):
        rf.load_rig(str(tmp_path / 'bad.toml'))


def test_tf_chain():
    a_b = rf.from_xyz_rpy([1, 0, 0], [0, 0, 90])
    b_c = rf.from_xyz_rpy([0, 2, 0], [0, 0, 0])
    edges = {('a', 'b'): a_b, ('b', 'c'): b_c}
    assert np.allclose(rf.tf_chain(edges, 'a', 'c'), a_b @ b_c)
    assert np.allclose(rf.tf_chain(edges, 'c', 'a'), rf.inv(a_b @ b_c))
    assert rf.tf_chain(edges, 'a', 'x') is None
    assert np.allclose(rf.tf_chain(edges, 'b', 'b'), np.eye(4))


def test_trajectory_interpolates(tmp_path):
    T0, T1 = np.eye(4), rf.from_xyz_rpy([2, 0, 0], [0, 0, 90])
    rf.write_tum(tmp_path / 't.tum', [10.0, 12.0], [T0, T1])
    tr = rf.Trajectory(tmp_path / 't.tum')
    mid = tr.poses(11.0)[0]
    assert np.allclose(mid[:3, 3], [1, 0, 0])
    assert np.allclose(mid[:3, :3], rf.from_xyz_rpy([0, 0, 0], [0, 0, 45])[:3, :3])
    assert list(tr.covers(np.array([9.0, 11.0, 13.0]))) == [False, True, False]


def test_moments_are_shared_by_all_cameras(tmp_path):
    """Two fisheyes and a 360 (4 views) at different rates: a held-out moment is held out in all of them."""
    from collections import Counter

    t = np.arange(0, 60, 0.1)
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, 0, 3] = t  # walking at 1 m/s
    rf.write_tum(str(tmp_path / 't.tum'), t, T)
    m = rf.Moments(rf.Trajectory(str(tmp_path / 't.tum')), 0.3, 10.0)
    assert len(m) == pytest.approx(60 / 0.3, abs=15)
    assert m.number(-1.0) is None and m.number(0.0) == 1 and m.number(99.0) is None
    kept = {}
    for cam, hz, shift, views in (('left', 30, 0.0, 1), ('right', 20, 0.013, 1), ('pano', 10, 0.031, 4)):
        kept[cam] = {m.number(x) for x in np.arange(shift, 59.8, 1 / hz)}
    assert kept['left'] == kept['right'] == kept['pano']
    names = [(f'{c}_v{v}', k) for c, views in (('left', 1), ('right', 1), ('pano', 4)) for k in kept[c] for v in range(views)]
    held = set(sorted({k for _, k in names})[::8])
    per_view = Counter(c for c, k in names if k in held)
    assert len(per_view) == 6 and len(set(per_view.values())) == 1

    turn = np.tile(np.eye(4), (len(t), 1, 1))
    turn[:, :3, :3] = [rf.from_xyz_rpy([0, 0, 0], [0, 0, 5 * x])[:3, :3] for x in t]  # 300 degrees on the spot
    rf.write_tum(str(tmp_path / 'r.tum'), t, turn)
    assert len(rf.Moments(rf.Trajectory(str(tmp_path / 'r.tum')), 0.3, 10.0)) == pytest.approx(30, abs=1)


def test_equirect_views_look_where_they_should():
    s = {'model': 'equirect', 'width': 2000, 'height': 1000}
    views = rf.pinhole_views(s, fov_deg=90, views=4, out_width=200)
    assert len(views) == 4
    _, K, size, mx, my, T = views[0]
    c = size[0] // 2  # centre of view 0 = equirect centre (forward)
    assert abs(mx[c, c] - 1000) < 2 and abs(my[c, c] - 500) < 2
    _, _, _, mx1, _, T1 = views[1]  # next view turned 90 degrees: a quarter of the panorama over
    assert abs((mx1[c, c] - mx[c, c]) % 2000 - 500) < 2
    assert np.allclose(T1[:3, :3] @ [0, 0, 1], [1, 0, 0], atol=1e-9)  # its forward is the camera's right


def test_fisheye_view_keeps_the_centre():
    s = {'model': 'fisheye', 'width': 1280, 'height': 960, 'fx': 400, 'fy': 400, 'cx': 640, 'cy': 480, 'dist': [0.01, 0, 0, 0]}
    ((_, K, size, m1, m2, _),) = rf.pinhole_views(s, fov_deg=100, out_width=800)
    assert size == (800, 600)
    assert abs(m1[300, 400] - 640) < 1 and abs(m2[300, 400] - 480) < 1


def write_bag(path):
    """3 s recording: LiDAR (with per-point time), IMU, camera + camera_info, /tf_static."""
    import cv2
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    M = ts.types
    Time = M['builtin_interfaces/msg/Time']
    Header = M['std_msgs/msg/Header']
    hdr = lambda t, frame: Header(stamp=Time(sec=int(t), nanosec=int((t % 1) * 1e9)), frame_id=frame)  # noqa: E731
    with Writer(path, version=8, storage_plugin=StoragePlugin.MCAP) as w:
        conn = {
            '/tf_static': w.add_connection('/tf_static', 'tf2_msgs/msg/TFMessage', typestore=ts),
            '/lidar/points': w.add_connection('/lidar/points', 'sensor_msgs/msg/PointCloud2', typestore=ts),
            '/imu': w.add_connection('/imu', 'sensor_msgs/msg/Imu', typestore=ts),
            '/cam/image/compressed': w.add_connection('/cam/image/compressed', 'sensor_msgs/msg/CompressedImage', typestore=ts),
            '/cam/camera_info': w.add_connection('/cam/camera_info', 'sensor_msgs/msg/CameraInfo', typestore=ts),
        }

        def put(topic, t, msg, msgtype):
            w.write(conn[topic], int(t * 1e9), ts.serialize_cdr(msg, msgtype))

        V3, Q = M['geometry_msgs/msg/Vector3'], M['geometry_msgs/msg/Quaternion']
        q = [math.sin(math.radians(-45)), 0, 0, math.cos(math.radians(-45))]  # optical frame: x right, y down, z forward
        tf = M['geometry_msgs/msg/TransformStamped'](
            header=hdr(100, 'lidar_link'),
            child_frame_id='cam_optical',
            transform=M['geometry_msgs/msg/Transform'](translation=V3(x=0.1, y=0.0, z=-0.2), rotation=Q(x=q[0], y=q[1], z=q[2], w=q[3])),
        )
        put('/tf_static', 100, M['tf2_msgs/msg/TFMessage'](transforms=[tf]), 'tf2_msgs/msg/TFMessage')
        PF = M['sensor_msgs/msg/PointField']
        fields = [PF(name=n, offset=4 * k, datatype=7, count=1) for k, n in enumerate('xyz')] + [PF(name='t', offset=12, datatype=6, count=1)]
        for k in range(30):
            t = 100 + k * 0.1
            n = 2000
            a = np.zeros(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('t', '<u4')])
            ang = np.linspace(0, 2 * np.pi, n)
            a['x'], a['y'], a['z'] = 5 * np.cos(ang), 5 * np.sin(ang), np.linspace(-1, 1, n)
            a['t'] = np.linspace(0, 0.1e9, n).astype(np.uint32)
            msg = M['sensor_msgs/msg/PointCloud2'](
                header=hdr(t, 'lidar_link'),
                height=1,
                width=n,
                fields=fields,
                is_bigendian=False,
                point_step=16,
                row_step=16 * n,
                data=np.frombuffer(a.tobytes(), np.uint8),
                is_dense=True,
            )
            put('/lidar/points', t, msg, 'sensor_msgs/msg/PointCloud2')
        for k in range(300):
            t = 100 + k * 0.01
            msg = M['sensor_msgs/msg/Imu'](
                header=hdr(t, 'imu_link'),
                orientation=Q(x=0, y=0, z=0, w=1),
                orientation_covariance=np.zeros(9),
                angular_velocity=V3(x=0, y=0, z=0),
                angular_velocity_covariance=np.zeros(9),
                linear_acceleration=V3(x=0, y=0, z=9.81),
                linear_acceleration_covariance=np.zeros(9),
            )
            put('/imu', t, msg, 'sensor_msgs/msg/Imu')
        jpg = cv2.imencode('.jpg', np.full((480, 640, 3), 90, np.uint8))[1]
        for k in range(10):
            t = 100.05 + k * 0.3
            put(
                '/cam/image/compressed',
                t,
                M['sensor_msgs/msg/CompressedImage'](header=hdr(t, 'cam_optical'), format='jpeg', data=jpg.ravel()),
                'sensor_msgs/msg/CompressedImage',
            )
            info = M['sensor_msgs/msg/CameraInfo'](
                header=hdr(t, 'cam_optical'),
                height=480,
                width=640,
                distortion_model='plumb_bob',
                d=np.zeros(5),
                k=np.array([500.0, 0, 320, 0, 500, 240, 0, 0, 1]),
                r=np.eye(3).ravel(),
                p=np.zeros(12),
                binning_x=0,
                binning_y=0,
                roi=M['sensor_msgs/msg/RegionOfInterest'](x_offset=0, y_offset=0, height=0, width=0, do_rectify=False),
            )
            put('/cam/camera_info', t, info, 'sensor_msgs/msg/CameraInfo')


def test_resolve_against_a_recording(tmp_path):
    bag = tmp_path / 'bag'
    write_bag(bag)
    rj = rf.resolve(RIG, str(bag), log=lambda *a: None)
    s = {x['id']: x for x in rj['sensors']}
    assert rj['end'] - rj['start'] == pytest.approx(2.95, abs=0.1)
    assert s['lidar']['extrinsic_from'] == 'base' and s['lidar']['time_field'] == 't'
    assert s['imu']['extrinsic_from'] == 'rig file'
    cam = s['cam']
    assert cam['extrinsic_from'] == 'tf_static' and cam['intrinsics_from'] == '/cam/camera_info'
    assert np.allclose(np.array(cam['T_base_sensor'])[:3, 3], [0.1, 0, -0.2])
    assert (cam['width'], cam['height'], cam['fx']) == (640, 480, 500)
    msgs = list(rf.messages(rf.open_bag(str(bag)), '/lidar/points', limit=1))
    xyz, t = rf.cloud(msgs[0][1])
    assert len(xyz) == 2000 and t[-1] - t[0] == pytest.approx(0.1, abs=1e-6) and t[0] == pytest.approx(100.0)


def test_resolve_names_missing_topics(tmp_path):
    import copy

    bag = tmp_path / 'bag'
    write_bag(bag)
    r = copy.deepcopy(RIG)
    r['sensor'][2]['topic'] = '/front/image'
    with pytest.raises(rf.RigError, match='/front/image is not in the recording'):
        rf.resolve(r, str(bag))
    r = copy.deepcopy(RIG)
    r['sensor'][1]['extrinsic'] = {'from': 'tf_static'}
    with pytest.raises(rf.RigError, match="no /tf_static path from 'lidar_link' to 'imu_link'"):
        rf.resolve(r, str(bag))


@pytest.mark.parametrize(
    'raw, t0, last',
    [
        ([0, 5e7, 1.003e8], 292.6, 292.7003),  # relative ns, scan a little over 0.1 s
        ([292.6, 292.7], 292.6, 292.7),  # absolute s
        ([292.6e9, 292.7e9], 292.6, 292.7),  # absolute ns
        ([0, 0.1], 292.6, 292.7),  # relative s
        ([0, 1e5], 1.7e9, 1.7e9 + 0.1),  # relative us
        ([1.7e18, 1.7e18 + 1e8], 1.7e9, 1.7e9 + 0.1),  # absolute ns, wall clock
    ],
)
def test_point_times(raw, t0, last):
    assert rf.point_times(np.array(raw, float), t0)[-1] == pytest.approx(last, abs=1e-6)


def test_scan_suggests_the_sensors(tmp_path):
    """fusion.rig:scan as the New custom rig wizard runs it: topics, static transforms, a first guess."""
    import json
    import subprocess

    bag, out = tmp_path / 'bag', tmp_path / 'out'
    write_bag(bag)
    out.mkdir()
    env = dict(os.environ, LOOM_ROOT=ROOT, LOOM_IN_BAG=str(bag), LOOM_OUT=str(out))
    r = subprocess.run([sys.executable, os.path.join(ROOT, 'modules', 'fusion', 'rig', 'scan_bag.py')], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    scan = json.loads((out / 'scan.json').read_text())
    assert scan['tf_edges'] == [['lidar_link', 'cam_optical']]
    got = {s['type']: s for s in scan['sensors']}
    assert [s['type'] for s in scan['sensors']] == ['lidar', 'imu', 'camera']
    assert got['lidar']['frame'] == 'lidar_link'
    assert got['imu']['accel_size'] == pytest.approx(9.81)  # m/s²; about 1 would mean g
    assert got['camera']['camera_info_topic'] == '/cam/camera_info' and got['camera']['model'] == 'pinhole'
    assert (got['camera']['width'], got['camera']['height']) == (640, 480)


FOXGLOVE_VIDEO = """builtin_interfaces/Time timestamp
string frame_id
uint8[] data
string format
"""


def write_video_bag(path, n=12, w=128, h=64):
    """A recording with one H.264 CompressedVideo topic (foxglove_msgs), frames getting brighter."""
    import av
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore, get_types_from_msg

    ts = get_typestore(Stores.ROS2_JAZZY)
    ts.register(get_types_from_msg(FOXGLOVE_VIDEO, 'foxglove_msgs/msg/CompressedVideo'))
    M = ts.types
    enc = av.CodecContext.create('libx264', 'w')
    enc.width, enc.height, enc.pix_fmt = w, h, 'yuv420p'
    enc.options = {'tune': 'zerolatency', 'bf': '0'}
    packets = []
    for k in range(n):
        f = av.VideoFrame.from_ndarray(np.full((h, w, 3), 20 * k, np.uint8), format='bgr24')
        packets += [bytes(p) for p in enc.encode(f)]
    packets += [bytes(p) for p in enc.encode(None)]
    with Writer(path, version=8, storage_plugin=StoragePlugin.MCAP) as wr:
        c = wr.add_connection('/cam360/video', 'foxglove_msgs/msg/CompressedVideo', typestore=ts)
        for k, data in enumerate(packets):
            t = 50 + k * 0.1
            msg = M['foxglove_msgs/msg/CompressedVideo'](
                timestamp=M['builtin_interfaces/msg/Time'](sec=int(t), nanosec=int(round((t % 1) * 1e9))),
                frame_id='cam360',
                data=np.frombuffer(data, np.uint8),
                format='h264',
            )
            wr.write(c, int(t * 1e9), ts.serialize_cdr(msg, 'foxglove_msgs/msg/CompressedVideo'))
    return len(packets)


def test_video_topic_frames(tmp_path):
    n = write_video_bag(tmp_path / 'bag')
    r = rf.open_bag(str(tmp_path / 'bag'))
    frames = list(rf.camera_frames(r, '/cam360/video', rf.VIDEO_MSG))
    assert len(frames) == n == 12
    assert [round(t, 3) for t, _ in frames[:3]] == [50.0, 50.1, 50.2]  # each picture keeps its packet's time
    means = [img.mean() for _, img in frames]
    assert frames[0][1].shape == (64, 128, 3) and means == sorted(means) and means[-1] - means[0] > 150
    skipped = list(rf.camera_frames(r, '/cam360/video', rf.VIDEO_MSG, want=lambda t: t > 50.95))
    assert sum(img is not None for _, img in skipped) == 2
    assert rf.frame_id(next(rf.messages(r, '/cam360/video'))[1]) == 'cam360'


def test_imu_scale_and_camera_axes(tmp_path):
    import copy

    bag = tmp_path / 'bag'
    write_bag(bag)
    r = copy.deepcopy(RIG)
    r['sensor'][1]['accel_scale'] = 9.80665
    r['sensor'][2]['axes'] = 'ros'
    r['sensor'][2]['extrinsic'] = {'xyz': [0.1, 0, -0.2], 'rpy_deg': [0, 0, 0]}  # camera looking along the LiDAR's x
    rj = rf.resolve(r, str(bag), log=lambda *a: None)
    s = {x['id']: x for x in rj['sensors']}
    assert s['imu']['accel_scale'] == pytest.approx(9.80665)
    T = np.array(s['cam']['T_base_sensor'])
    assert np.allclose(T[:3, :3] @ [0, 0, 1], [1, 0, 0])  # optical forward = the LiDAR's x
    assert np.allclose(T[:3, :3] @ [0, 1, 0], [0, 0, -1])  # optical down = the LiDAR's -z
    r['sensor'][1]['accel_scale'] = 0
    r['sensor'][2]['axes'] = 'flu'
    errs = rf.check_rig(r)
    assert any('accel_scale' in e for e in errs) and any('axes must be' in e for e in errs)
