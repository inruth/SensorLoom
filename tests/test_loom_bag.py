"""lib/loom_bag: recordings read without ROS, on small ones written here with rosbags."""

import dataclasses
import os
from contextlib import closing

import numpy as np
import pytest

import loom_bag as lb
from test_rig import write_bag, write_video_bag

IMAGE = 'sensor_msgs/msg/Image'


def write_images(path, encoding='bgr8', n=5, late=0.25):
    """n pictures 4 x 6, one every 0.1 s from 100 s on, each recorded `late` seconds after its own time."""
    from rosbags.rosbag2 import StoragePlugin, Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_JAZZY)
    M = ts.types
    with Writer(path, version=8, storage_plugin=StoragePlugin.MCAP) as w:
        c = w.add_connection('/cam/image', IMAGE, typestore=ts)
        for k in range(n):
            ns = 100 * 10**9 + k * 10**8
            stamp = M['builtin_interfaces/msg/Time'](sec=ns // 10**9, nanosec=ns % 10**9)
            msg = M[IMAGE](
                header=M['std_msgs/msg/Header'](stamp=stamp, frame_id='cam'),
                height=4,
                width=6,
                encoding=encoding,
                is_bigendian=0,
                step=18,
                data=np.full(4 * 18, 10 * k, np.uint8),
            )
            w.write(c, ns + int(late * 1e9), ts.serialize_cdr(msg, IMAGE))


def test_folder_without_metadata(tmp_path):
    bag = tmp_path / 'bag'
    write_bag(bag)
    with closing(lb.open_bag(bag)) as r:
        whole = lb.topics(r)
    os.remove(bag / 'metadata.yaml')
    with closing(lb.open_bag(str(bag))) as r:
        assert lb.topics(r) == whole and whole['/lidar/points'] == (lb.LIDAR_MSG, 30)
        scans = [lb.cloud(m) for _, m in lb.messages(r, '/lidar/points')]
    assert len(scans) == 30 and all(len(xyz) == 2000 for xyz, _ in scans)


def test_clock_of_the_message_or_of_the_recording(tmp_path):
    write_images(tmp_path / 'bag')
    want = 100 + 0.1 * np.arange(5)
    with closing(lb.open_bag(tmp_path / 'bag')) as r:
        for clock, late in (('header', 0.0), ('bag', 0.25)):
            assert [t for t, _ in lb.messages(r, '/cam/image', clock=clock)] == pytest.approx(want + late, abs=1e-6)
            frames = list(lb.camera_frames(r, '/cam/image', IMAGE, clock=clock))
            assert [t for t, _ in frames] == pytest.approx(want + late, abs=1e-6)
            assert [int(img[0, 0, 0]) for _, img in frames] == [0, 10, 20, 30, 40]


def test_video_that_starts_before_a_full_picture(tmp_path):
    """The packets 4 .. 11 of one video (its full picture is lost), then a whole video 5 s later."""
    from rosbags.rosbag2 import StoragePlugin, Writer

    write_video_bag(tmp_path / 'video')
    with closing(lb.open_bag(tmp_path / 'video')) as r, Writer(tmp_path / 'cut', version=8, storage_plugin=StoragePlugin.MCAP) as w:
        c = w.add_connection('/cam360/video', lb.VIDEO_MSG, typestore=r.typestore)
        packets = [m for _, m in lb.messages(r, '/cam360/video')]
        for shift, part in ((0, packets[4:]), (5, packets)):
            for m in part:
                m = dataclasses.replace(m, timestamp=dataclasses.replace(m.timestamp, sec=m.timestamp.sec + shift))
                w.write(c, m.timestamp.sec * 10**9 + m.timestamp.nanosec + 10**9, r.typestore.serialize_cdr(m, lb.VIDEO_MSG))
    with closing(lb.open_bag(tmp_path / 'cut')) as r:
        assert lb.topics(r)['/cam360/video'] == (lb.VIDEO_MSG, 20)
        for clock, late in (('header', 0), ('bag', 1)):
            frames = list(lb.camera_frames(r, '/cam360/video', lb.VIDEO_MSG, clock=clock))
            assert [t for t, _ in frames] == pytest.approx(55 + late + 0.1 * np.arange(12), abs=1e-6)
            assert [img.mean() for _, img in frames] == pytest.approx(20 * np.arange(12), abs=4)  # and the right pictures


def test_unknown_image_encoding_is_named(tmp_path):
    write_images(tmp_path / 'bag', encoding='32FC1')
    with closing(lb.open_bag(tmp_path / 'bag')) as r, pytest.raises(lb.BagError, match="'32FC1' is not supported"):
        list(lb.camera_frames(r, '/cam/image', IMAGE))


def test_which_files_are_one_recording(tmp_path):
    write_bag(tmp_path / 'bag')
    whole = next((tmp_path / 'bag').glob('*.mcap')).read_bytes()
    d = tmp_path / 'two'
    d.mkdir()
    (d / 'a.mcap').write_bytes(whole)
    (d / 'b.mcap').write_bytes(whole)
    with pytest.raises(lb.BagError, match='several recordings.*a.mcap, b.mcap'):
        lb.open_bag(d)
    (d / 'b.mcap').unlink()
    lb.open_bag(d).close()
    (d / 'a.mcap').write_bytes(whole[: len(whole) // 2])
    with pytest.raises(lb.BagError, match='mcap recover'):
        lb.open_bag(d)
