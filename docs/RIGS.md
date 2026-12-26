# Sensor rigs

A rig is described in a **rig file**: which sensors it has, their topics, their intrinsics and
where each sits on the rig. No code. `pipelines/rig_to_splat.toml` takes the rig file and one
recording and makes a splat:

```bash
./setup.sh --rig        # once: the rig environment (Windows: setup.ps1 -Rig); no ROS install needed
bin/loom pipeline pipelines/rig_to_splat.toml \
    --input bag=data/in/<recording> --input rig=local/rigs/<my rig>.toml
```

or in Sensorloom Studio: New run, From *Sensor rig*, then choose a saved rig or *New custom rig…*.

Recordings: ROS 2 bags (mcap or sqlite3) and ROS 1 bags. Sensors: 3D LiDAR (required), cameras
(pinhole, fisheye or 360; image topics or H.264 / H.265 video streams), IMU. A worked example is `rigs/examples/smapper-light.toml`.

## Adding a rig in the app

Sensorloom Studio, **Rigs**, **New custom rig** (or New run, From *Sensor rig*, the **rig** input,
*New custom rig…*):

1. **A recording of the rig.** Choose a recording and press *Read recording*. The app lists its
   topics and suggests the sensors: point clouds are LiDARs, `Imu` topics IMUs (the LiDAR's own
   IMU first), colour images cameras (depth images are left out).
2. **Sensors and their models.** Tick the ones to use, name them and pick each one's model. The
   model fills in the settings next to it; *Generic* works for any sensor, and *Add my own…*
   saves a new model (see *Sensor models* below). Lens data comes from the recording's
   `camera_info` where it has it. Whether an IMU reports g or m/s² is read from the recording.
3. **Positions on the rig.** From the recording's `/tf_static` where it has them (green);
   otherwise measure them. *How to find a position* explains how (also below).
4. **Test and save.** *Save and test* writes `local/rigs/<name>.toml`, and a
   short run (`pipelines/rig_check.toml`, about 20 s) works out the trajectory and map of the
   first 30 s and draws the map over a few frames of every camera, right in the window (see
   *Checking the calibration* below). If a camera is off, correct it and test again. When it
   looks right, *Use this rig in New run*.

The trajectory method is chosen for you: LiDAR + IMU when the rig has an IMU, else LiDAR alone.
To force one: New run, *Advanced*, `rig_odometry`, `method`.

The file it writes is a plain rig file: edit it by hand any time.

`bin/loom pipeline pipelines/rig_check.toml --input bag=<recording> --input rig=<rig file>` is the
same quick test from the command line.

## Measuring positions

No sensor model can know where a sensor sits on your rig. If `/tf_static` does not say:

1. Find the LiDAR's own centre and axes in its datasheet drawing. The centre is usually inside
   the housing, not at its base.
2. Measure from there to the camera lens or the IMU, in metres, along the LiDAR's axes. Behind,
   right of or below the LiDAR is negative (x forward, y left, z up).
3. Set the angles. For a level camera with `axes = "optical"`, `rpy_deg` is `[-90, 0, -90]`
   looking forward, `[-90, 0, 0]` left, `[-90, 0, 90]` back and `[-90, 0, 180]` right; with
   `axes = "ros"` it is `[0, 0, yaw]` with yaw 0, 90, 180 and -90. The app's *looks…* menu fills
   these in. Then add the tilt.
4. Test, look at the check picture and correct until edges line up.

## Sensor models

A sensor model holds what is the same for every unit of a sensor. Shipped ones are in
`rigs/sensors/`, yours in `local/sensors/` (*Add my own…* writes them there). One file each:

```toml
[sensor_model]
name      = "Ouster OS0"
type      = "lidar"                  # lidar | imu | camera
min_range = 0.5                      # lidar: useful range (m)
max_range = 35.0
# accel_scale = 9.80665              # imu: factor to m/s² (1.0 = already m/s²)
# model = "equirect"                 # camera: pinhole | fisheye | equirect
# axes  = "ros"                      # camera: optical | ros
source    = "datasheet: 35 m at 10 % reflectivity"
```

- **LiDAR range:** as the farthest distance take the datasheet's range at 10 % reflectivity, not
  the larger maximum. As the nearest, about 0.5 m leaves out the rig and whoever carries it.
- **IMU unit:** at rest the acceleration reads about 9.8 (m/s²) or about 1 (g). In the app, what
  the recording reads wins over the model.
- **Camera:** only lens type and axes. `fx, fy, cx, cy` differ from unit to unit, so they stay in
  the rig file.

The values are copied into the rig file, so changing a model later does not change saved rigs. To
share a model, open a pull request that adds its file to `rigs/sensors/` with a `source`.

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
topic = "/front/image_raw/compressed" # sensor_msgs/Image, CompressedImage, or a foxglove CompressedVideo stream
model = "pinhole"                    # pinhole | fisheye | equirect (360)
intrinsics = "camera_info"           # or { fx = ..., fy = ..., cx = ..., cy = ..., dist = [k1, k2, p1, p2, k3] }
extrinsic = { xyz = [0.10, 0.0, -0.05], rpy_deg = [-90, 0, -90] }
time_offset_s = 0.0                  # added to this sensor's times: LiDAR clock minus camera clock, if they differ
mask = "masks/front.png"             # optional: white = keep, black = rig parts in view (relative to this file)
```

| Key | Meaning |
|---|---|
| `id` | your name for the sensor; image folders are named after it |
| `type` | `lidar`, `camera` or `imu` |
| `topic` | the topic in the recording |
| `product` | optional: the sensor model its settings came from (a note, not read by the pipeline) |
| `min_range`, `max_range` | LiDARs: use points between these distances (m; default 0.5 and 80) |
| `frame` | optional: the sensor's frame name, if the messages' `frame_id` is not the one in `/tf_static` |
| `extrinsic` | where the sensor is on the rig, relative to the base sensor: `{ from = "tf_static" }` (default) reads it from the recording; `{ xyz, rpy_deg }` gives it (metres; roll, pitch, yaw in degrees, applied x then y then z) |
| `model` | cameras: `pinhole`, `fisheye` (equidistant) or `equirect` (360, 2:1) |
| `axes` | cameras: `optical` (default: x right, y down, z forward) or `ros` (x forward, y left, z up), the axes the `extrinsic` refers to |
| `accel_scale` | IMUs: multiplies the acceleration; `9.80665` for an IMU that reports g instead of m/s² (Livox and others) |
| `intrinsics` | cameras: `"camera_info"` (default, from the recording; the topic next to the image topic is found by itself, or set `camera_info_topic`) or the numbers; not needed for `equirect` |

**Camera frames** use the optical convention by default, as ROS camera topics do: x right, y
down, z forward. For a 360 camera, z is the centre of the panorama. Many 360 cameras publish
in ROS body axes instead (x = centre of the panorama, y left, z up): set `axes = "ros"`, and
give the `extrinsic` in those axes.

**Video topics** (`foxglove_msgs/CompressedVideo`, one encoded frame per message, as Foxglove and
many camera drivers record) are decoded in order; each picture gets its message's time.

**Extrinsic** means: the transform that takes a point measured by this sensor into the base
sensor's frame. `/tf_static` already stores it this way (parent = towards the base).

## What the pipeline does

| Node | Does | Look at |
|---|---|---|
| `rig_inspect` | checks the rig file against the recording, finds transforms and intrinsics | its log: a table of sensors, rates, positions |
| `rig_odometry` | trajectory: rko-lio (LiDAR + IMU) or KISS-ICP (LiDAR only, `--set rig_odometry.method=lidar`) | `summary.json`: path length |
| `loop` | only with the option *Close loops*: corrects the drift of the trajectory | `plan.png`: the walls from above, before and after |
| `rig_map` | every scan placed with the trajectory, one point per 3 cm | `map.ply` in SuperSplat |
| `rig_views` | one frame of every camera per capture moment (a new one every 0.3 m or 10 degrees), undistorted, posed; the map coloured from them | `dataset/images` |
| `rig_check` | the map drawn over a few frames of every camera | `check.jpg` |
| `split`, `train`, `render`, `eval`, `cleanup` | as in the other pipelines | Runs tab |

Options (checkboxes in the app, `--enable` on the command line):

| Option | Command line | Does |
|---|---|---|
| Mask people | `--enable people` | cuts people out of the views, including whoever carries the rig; recommended when side or rear cameras see the operator |
| Score on held-out views (on by default) | off: `--disable split --disable render --disable eval` | every 8th capture moment, in all cameras and directions, is kept out of training and compared with its render |
| Close loops (one level floor) | `--enable loop` | straightens a trajectory that drifts on longer walks, by matching walls seen again; only for one floor without ramps or stairs |
| LiDAR depth loss | `--enable depth` | the trainer also matches the LiDAR depth in every view |
| Remove floaters | `--enable cleanup` | deletes Gaussians floating in front of the LiDAR surface |

## Prepare now, train later or elsewhere

`pipelines/rig_to_dataset.toml` (in the app: To *Dataset (train later)*) does everything up to the
training: trajectory, LiDAR map, posed views. Its result is an ordinary COLMAP folder:

```bash
bin/loom pipeline pipelines/rig_to_dataset.toml \
    --input bag=data/in/<recording> --input rig=local/rigs/<my rig>.toml --name my_scan
bin/loom pipeline pipelines/colmap_to_splat.toml --input dataset=data/out/my_scan/upright/dataset
```

With `--enable people` the folder is `people/dataset`; with `--disable upright` and no people option,
`rig_views/dataset`. To train on another computer, copy that folder there (with the files its links point to:
`cp -rL`) and choose it under From *Photos with camera poses (COLMAP)*. That computer needs neither the
recording nor the rig environment.

## Comparing trainers

Run the pipeline once per trainer with the same recording and rig file, changing only the trainer.
The second run reuses the first one's trajectory, map, views and hold-out split and starts at
training, so all of them are scored on the very same photos. Then *Runs*, *Compare*: scores and the
held-out pictures side by side, with a warning when the runs do not match.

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
