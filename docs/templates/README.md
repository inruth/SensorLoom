# Adding your own rig (with code)

Most rigs need no code: describe the sensors in a rig file and use `pipelines/rig_to_splat.toml`
(`docs/RIGS.md`). Use this template when a rig file is not enough: a sensor type it does not
know, a recording that needs fixing first, or your own odometry.

A rig gets one `fusion/<rig>` module (everything specific to its sensors) and one pipeline that
hands its output to the generic modules. Keep both in `local/`, which git ignores, so your rig's
extrinsics, topics and recordings never end up in this repo:

```bash
mkdir -p local/modules/fusion local/pipelines
cp -r docs/templates/fusion/myrig local/modules/fusion/myrig
cp docs/templates/pipelines/myrig.toml local/pipelines/myrig.toml
```

1. Rename `myrig` (folder, `id` in `module.toml`, `fusion = ...` in the pipeline) if you like.
2. Fill in `frames()` and `map_points()` in `main.py`: images with world -> camera poses, and a
   point cloud if you have one. Anything rig-specific (topics, extrinsics, masks, IMU fixes)
   becomes a param or a file in the module folder. The template runs in the `rig` runtime
   (`./setup.sh --rig`, Windows `setup.ps1 -Rig`) and shows how to read the recording with
   `lib/loom_bag.py`, without ROS. Set `runtime = "ros"` only if your code imports `rosbag2_py` or
   runs ROS nodes: that needs Linux, ROS 2 in `/opt/ros` and `./setup.sh --ros`.
3. Check the wiring without running anything:

   ```bash
   bin/loom pipeline local/pipelines/myrig.toml --input bag=data/in/<your bag> --dry-run
   ```

4. Run it, or pick "My rig" in Sensorloom Studio (New run, From "LiDAR + IMU + camera bag").

A fusion module can have several entries (fix the bag, run LIO, mask the rig, export views...);
each becomes a pipeline node with `slot = "fusion"` and `entry = "<name>"`. See
`docs/MODULES.md` for the full contract and "Local overlay" for how `local/` is read.

`local/` can be its own (private) git repository.
