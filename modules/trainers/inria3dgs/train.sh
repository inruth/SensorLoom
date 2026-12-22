#!/usr/bin/env bash
# colmap_dataset (+ init point cloud) -> Inria 3DGS model + splat.ply
set -euo pipefail
source "$LOOM_ROOT/lib/loom.sh"
GS="$LOOM_VENDOR/gaussian-splatting"
WORK="$LOOM_OUT/work"; MODEL="$LOOM_OUT/model"
loom_stage prepare
R="$("$LOOM_PY_GS" "$LOOM_MODULE_DIR/prepare.py" "$WORK")"      # prints the -r value
ARGS=(-s "$WORK" -m "$MODEL" -r "$R" --data_device "$LOOM_P_DATA_DEVICE" --sh_degree "$LOOM_P_SH_DEGREE"
      --iterations "$LOOM_P_ITERATIONS" --save_iterations "$LOOM_P_ITERATIONS"
      --densify_until_iter "$LOOM_P_DENSIFY_UNTIL_ITER" --densification_interval "$LOOM_P_DENSIFICATION_INTERVAL"
      --densify_grad_threshold "$LOOM_P_DENSIFY_GRAD_THRESHOLD" --disable_viewer)
[[ "$LOOM_P_EXPOSURE" == 1 ]] && ARGS+=(--train_test_exp)          # per-image 3x4 colour transform
if [[ -L "$WORK/depths" ]]; then                                  # prepare linked dataset depths/
  ARGS+=(-d depths --depth_l1_weight_init "$LOOM_P_DEPTH_WEIGHT"
         --depth_l1_weight_final "$(python3 -c "print($LOOM_P_DEPTH_WEIGHT / 100)")")
elif python3 -c "import sys; sys.exit(not float('$LOOM_P_DEPTH_WEIGHT') > 0)"; then
  echo "depth_weight $LOOM_P_DEPTH_WEIGHT but the dataset has no depths/ (enable the depth step); no depth loss"
fi
if python3 -c "import sys; sys.exit(not float('$LOOM_P_FREESPACE_WEIGHT') > 0)"; then   # LiDAR free space
  PTS="${LOOM_IN_INIT:-$LOOM_IN_DATASET/sparse/0/points3D.ply}"
  if [[ -d "$LOOM_IN_DATASET/depths" && -f "$PTS" ]]; then
    loom_stage freespace
    "$LOOM_PY_GS" "$LOOM_ROOT/lib/loom_freespace.py" "$LOOM_IN_DATASET" "$PTS" "$WORK/freespace.pt" \
      "$LOOM_P_FREESPACE_VOXEL" "$LOOM_P_FREESPACE_MARGIN" "$LOOM_P_FREESPACE_MIN_HITS"
    ARGS+=(--freespace_grid "$WORK/freespace.pt" --freespace_weight "$LOOM_P_FREESPACE_WEIGHT")
  else
    echo "freespace_weight $LOOM_P_FREESPACE_WEIGHT but the dataset has no depths/ (enable the depth step) or no points; no free-space loss"
  fi
fi
if [[ -n "$LOOM_P_START_CHECKPOINT" ]]; then
  ARGS+=(--start_checkpoint "$LOOM_P_START_CHECKPOINT")         # retry: continue, keep older checkpoints
else
  rm -f "$MODEL"/chkpnt*.pth
fi
if (( LOOM_P_CHECKPOINT_EVERY > 0 && LOOM_P_CHECKPOINT_EVERY < LOOM_P_ITERATIONS )); then
  ARGS+=(--checkpoint_iterations $(seq "$LOOM_P_CHECKPOINT_EVERY" "$LOOM_P_CHECKPOINT_EVERY" $((LOOM_P_ITERATIONS - 1))))
fi
# shellcheck disable=SC2206
[[ -n "$LOOM_P_EXTRA_ARGS" ]] && ARGS+=($LOOM_P_EXTRA_ARGS)
mkdir -p "$MODEL" && echo "{\"max_width\": $LOOM_P_MAX_WIDTH}" > "$MODEL/loom_train.json"   # render uses the trained width
echo "train.py ${ARGS[*]}"
loom_stage train
# big image buffers via mmap, so decoded PNGs are returned to the OS when freed (glibc would keep them)
export MALLOC_MMAP_THRESHOLD_=1048576
"$LOOM_PY_GS" "$GS/train.py" "${ARGS[@]}"
cp "$MODEL/point_cloud/iteration_${LOOM_P_ITERATIONS}/point_cloud.ply" "$LOOM_OUT/splat.ply"
rm -f "$MODEL"/chkpnt*.pth                                      # only needed to resume a failed run
ls -lh "$LOOM_OUT/splat.ply"
