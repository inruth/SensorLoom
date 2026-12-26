# fusion.rig: any sensor rig from a rig file

Turns one recording of a LiDAR + camera (+ IMU) rig into a posed COLMAP dataset and a coloured
LiDAR map, from a rig file instead of code. Used by `pipelines/rig_to_splat.toml`; the rig file
format and a walk-through are in `docs/RIGS.md`.

| Entry | In | Out |
|---|---|---|
| `scan` | `bag` | `scan.json`: topics, static transforms, suggested sensors (the app's New custom rig) |
| `inspect` | `bag`, `rig` (rig file) | `rig.json` (everything resolved) |
| `odometry` | `bag`, `rig.json` | `trajectory.tum` (base frame) |
| `map` | `bag`, `rig.json`, `trajectory` | `map.ply` |
| `views` | `bag`, `rig.json`, `trajectory`, `map` | `dataset/`, coloured `map.ply` |
| `check` | `dataset`, `map` | `check.jpg` |

Runs in the `rig` runtime (`./setup.sh --rig`, Windows `setup.ps1 -Rig`): rosbags reads ROS 1 and
ROS 2 bags without a ROS install; rko-lio (MIT) and KISS-ICP (MIT) come from PyPI. `rigfile.py` holds
the shared code (rig file checks, transforms, trajectory interpolation, camera models);
`lib/loom_bag.py` reads the recordings.

Tested on SMapper Light `IN_SMALL_01` (Ouster OS0-64 + IMU, four 640 x 480 cameras; 89 s
indoors, 27 m walked): odometry 22 s, trajectory within 17 cm RMS of the dataset's ground truth;
map 0.8 M points; 161 views. gsplat, 30k iterations, 21 held-out views: PSNR 20.75 / SSIM 0.785
/ LPIPS 0.406, and with the people option (the side cameras see the operator) 22.28 / 0.798 /
0.366. The whole run takes 25 minutes on an RTX 4060 Laptop GPU.
