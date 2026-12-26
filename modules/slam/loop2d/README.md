# slam.loop2d: 2D loop closure

Corrects heading / position drift of a LiDAR trajectory on **one level floor**. Generic: any
ros2bag with a `PointCloud2` topic plus a TUM trajectory of that LiDAR, or of the rig it sits on; no
rig numbers. Runs in the `rig` runtime (`./setup.sh --rig`, Windows `setup.ps1 -Rig`), without ROS.
In `pipelines/rig_to_splat.toml` it is the option *Close loops* (`--enable loop`).

| | |
|---|---|
| in | `bag` (ros2bag), `trajectory` (TUM), optional `rig` (json: `rig.json` of `fusion.rig`). Without `rig` the trajectory must be the LiDAR's own; with it, it is that of the rig's base, and the LiDAR's topic, place and time offset come from the file |
| out | `trajectory.tum` (same frame and timestamps; x, y, heading corrected; height, roll, pitch kept), `plan.png`, `plan_before.png`, `plan_after.png`, `report.json` |
| metrics | `wall_cells_ratio` (after / before, < 1 = duplicate walls merged), `loop_edges`, `heading_correction_deg_max` |

## How

1. **Level.** Gravity axis from the data (`up = planes`: the direction most flat patches face,
   refined until floor and ceiling heights are sharpest), or given as `x,y,z`.
2. **Slice.** Every scan deskewed with the input trajectory; points between floor + `band_margin`
   and ceiling − `band_margin`, seen from above.
3. **Submaps** of `submap_s` seconds: the input trajectory is consistent over a few seconds.
4. **Place** submaps one by one against everything placed so far (blurred wall image, FFT
   correlation; heading ± `max_rot` around the previous correction, position ± `max_shift`).
5. **Pose graph** (x, y, heading): neighbours tied loosely, every matching pair tied tightly,
   Cauchy loss so wrong matches are outvoted. A pair is only matched when enough of one
   submap's walls lie near the other's to reach `min_score` (checked on a 1 m grid), and the
   correlation covers only the area the submap can move into, so time grows about linearly with
   the length of the walk instead of with its square.
6. Correction interpolated in time per trajectory pose.

## Check

Open `plan.png`: before | after, slice from above, path in blue. Duplicate, rotated copies of the
walls should collapse into one room. If they don't, try a longer `submap_s` or a wider `max_rot`.

## Limits

- One floor. Ramps / stairs / several storeys need a 3D version.
- Placement is sequential: a long stretch with nothing to match (corridor, open field) keeps the
  previous correction (printed per submap).
- Tested on an indoor 360 + LiDAR walk: LIO heading drifted up to 47°; after solving 52 of 63
  loop matches agreed and duplicate wall cells fell 23 %.
