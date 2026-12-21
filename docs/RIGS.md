# Sensor rigs

A rig is described in a **rig file**: which sensors it has, their topics, their intrinsics and
where each sits on the rig. No code. `pipelines/rig_to_splat.toml` takes the rig file and one
recording and makes a splat:

```bash
./setup.sh --rig        # once: the rig environment (no ROS install needed)
bin/loom pipeline pipelines/rig_to_splat.toml \
    --input bag=data/in/<recording> --input rig=local/rigs/<my rig>.toml
```

or in Sensorloom Studio: New run, From *Sensor rig recording (rig file)*.

Recordings: ROS 2 bags (mcap or sqlite3) and ROS 1 bags. Sensors: 3D LiDAR (required), cameras
(pinhole, fisheye or 360), IMU. A worked example is `rigs/examples/smapper-light.toml`.

## The rig file

```toml
[rig]
name = "My rig"
base = "lidar"                       # poses are reported for this sensor (default: the LiDAR)

[[sensor]]
id = "lidar"
type = "lidar"
topic = "/ouster/points"             # sensor_msgs/PointCloud2
min_range = 0.6                      # closer points are the rig or the person carrying it
max_range = 60.0

[[sensor]]
id = "imu"
type = "imu"
topic = "/ouster/imu"                # sensor_msgs/Imu
extrinsic = { from = "tf_static" }

[[sensor]]
id = "front"
type = "camera"
topic = "/front/image_raw/compressed" # sensor_msgs/Image or CompressedImage
model = "pinhole"                    # pinhole | fisheye | equirect (360)
intrinsics = "camera_info"           # or { fx = ..., fy = ..., cx = ..., cy = ..., dist = [k1, k2, p1, p2, k3] }
extrinsic = { xyz = [0.10, 0.0, -0.05], rpy_deg = [-90, 0, -90] }
time_offset_s = 0.0                  # camera clock minus LiDAR clock, if they differ
mask = "masks/front.png"             # optional: white = keep, black = rig parts in view (relative to this file)
```

| Key | Meaning |
|---|---|
| `id` | your name for the sensor; image folders are named after it |
| `type` | `lidar`, `camera` or `imu` |
| `topic` | the topic in the recording |
| `frame` | optional: the sensor's frame name, if the messages' `frame_id` is not the one in `/tf_static` |
| `extrinsic` | where the sensor is on the rig, relative to the base sensor: `{ from = "tf_static" }` (default) reads it from the recording; `{ xyz, rpy_deg }` gives it (metres; roll, pitch, yaw in degrees, applied x then y then z) |
| `model` | cameras: `pinhole`, `fisheye` (equidistant) or `equirect` (360, 2:1) |
| `intrinsics` | cameras: `"camera_info"` (default, from the recording; the topic next to the image topic is found by itself, or set `camera_info_topic`) or the numbers; not needed for `equirect` |

**Camera frames** use the optical convention, as ROS camera topics do: x right, y down,
z forward. For a 360 camera, z is the centre of the panorama.

**Extrinsic** means: the transform that takes a point measured by this sensor into the base
sensor's frame. `/tf_static` already stores it this way (parent = towards the base).

## What the pipeline does

| Node | Does | Look at |
|---|---|---|
| `rig_inspect` | checks the rig file against the recording, finds transforms and intrinsics | its log: a table of sensors, rates, positions |
| `rig_odometry` | trajectory: rko-lio (LiDAR + IMU) or KISS-ICP (LiDAR only, `--set rig_odometry.method=lidar`) | `summary.json`: path length |
| `rig_map` | every scan placed with the trajectory, one point per 3 cm | `map.ply` in SuperSplat |
| `rig_views` | camera frames every 0.3 m or 10 degrees, undistorted, posed; the map coloured from them | `dataset/images` |
| `rig_check` | the map drawn over a few frames of every camera | `check.jpg` |
| `split`, `train`, `render`, `eval`, `cleanup` | as in the other pipelines | Runs tab |

Options (checkboxes in the app, `--enable` on the command line):

| Option | Command line | Does |
|---|---|---|
| Mask people | `--enable people` | cuts people out of the views, including whoever carries the rig; recommended when side or rear cameras see the operator |
| Score on held-out views | `--enable split --enable render --enable eval` | every 8th view is kept out of training and compared with its render |
| LiDAR depth loss | `--enable depth` | the trainer also matches the LiDAR depth in every view |
| Remove floaters | `--enable cleanup` | deletes Gaussians floating in front of the LiDAR surface |

## Checking the calibration

Open `data/out/<run>/rig_check/check.jpg`. The map is drawn from each camera as dots coloured by
distance (blue near, red far). With the right calibration the colour changes sit on the edges in
the photo: door and window frames, table edges, a wall corner.

- Everything shifted or turned the same way in every frame of one camera: that camera's
  `extrinsic` is off (or its `frame` is not the optical frame).
- Right when the rig stands still, off when it moves: `time_offset_s`.
- Right in the middle, off towards the corners: intrinsics or `model`.

Fix the rig file and run again; the trajectory and map are reused.

## Messages you may see

`rig_inspect` stops the run before anything slow starts, and says what to change:

- *topic ... is not in the recording*, with the list of topics it does have
- *topic ... has sensor_msgs/msg/Imu, a camera needs sensor_msgs/msg/Image or CompressedImage*
- *no /tf_static path from 'os_sensor' to 'cam0'*: give `extrinsic = { xyz, rpy_deg }`
- *no CameraInfo topic found next to ...*: set `camera_info_topic` or give `intrinsics`

## Rigs that need code

Something the rig file cannot express (a sensor type it does not know, a bag that needs fixing
first, your own odometry) goes in a module of your own: `docs/templates/README.md`.
