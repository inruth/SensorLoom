"""What is in a recording: every topic with type, count, rate and kind of sensor."""

import os
from loom_bag import CAMERA_MSGS, open_bag, topics

KINDS = {
    **dict.fromkeys(CAMERA_MSGS, 'camera'),
    'sensor_msgs/msg/PointCloud2': 'lidar',
    'sensor_msgs/msg/LaserScan': 'lidar_2d',
    'sensor_msgs/msg/Imu': 'imu',
    'sensor_msgs/msg/NavSatFix': 'gnss',
    'nav_msgs/msg/Odometry': 'odometry',
    'sensor_msgs/msg/CameraInfo': 'camera_info',
    'tf2_msgs/msg/TFMessage': 'tf',
}


def inventory(bag):
    r = open_bag(bag)
    try:
        dur = r.duration * 1e-9
        rows = [
            {'topic': t, 'type': ty, 'count': n, 'kind': KINDS.get(ty, 'other'), 'rate_hz': round(n / dur, 2) if dur > 0 else None}
            for t, (ty, n) in topics(r).items()
        ]
    finally:
        r.close()
    rows.sort(key=lambda t: (t['kind'], t['topic']))
    files = os.listdir(bag) if os.path.isdir(bag) else [bag]
    storage = next((s for end, s in (('.mcap', 'mcap'), ('.db3', 'sqlite3')) if any(f.endswith(end) for f in files)), 'rosbag1')
    return {'bag': os.path.abspath(bag), 'storage': storage, 'duration_s': round(dur, 3), 'message_count': sum(t['count'] for t in rows), 'topics': rows}
