#!/usr/bin/env bash
# colmap_dataset (+ init point cloud) -> 3DGUT checkpoint + splat.ply (standard 3DGS layout)
set -euo pipefail
source "$LOOM_ROOT/lib/loom.sh"
[[ -d "$THREEDGRUT_DIR" ]] || { echo "THREEDGRUT_DIR=$THREEDGRUT_DIR not found (set it in config/local.toml)" >&2; exit 1; }
WORK="$LOOM_OUT/work"; MODEL="$LOOM_OUT/model"
loom_stage prepare
F="$(python "$LOOM_MODULE_DIR/prepare.py" "$WORK")"
ARGS=(--config-name "apps/${LOOM_P_CONFIG}.yaml" path="$WORK" out_dir="$MODEL" experiment_name=gut
      n_iterations="$LOOM_P_ITERATIONS" dataset.test_split_interval="$LOOM_P_TEST_SPLIT_INTERVAL"
      dataset.downsample_factor="$F" with_gui=false)
if [[ "$LOOM_P_CONFIG" == colmap_3dgut ]]; then
  ARGS+=(strategy.densify.end_iteration="$LOOM_P_DENSIFY_UNTIL_ITER" strategy.prune.end_iteration="$LOOM_P_DENSIFY_UNTIL_ITER")
fi
if [[ -n "${LOOM_IN_INIT:-}" ]]; then
  ARGS+=(initialization=fused_point_cloud initialization.fused_point_cloud_path="$LOOM_IN_INIT")
fi
# 3dgrut starts 24 loader processes whatever the processor: too many for most computers
cores="$(nproc)"; ARGS+=(num_workers="$((cores < 8 ? cores : 8))")
# shellcheck disable=SC2206
[[ -n "$LOOM_P_EXTRA_ARGS" ]] && ARGS+=($LOOM_P_EXTRA_ARGS)
echo "train.py ${ARGS[*]}"
export MALLOC_MMAP_THRESHOLD_=1048576   # return freed image buffers to the OS
(cd "$THREEDGRUT_DIR" && python "$LOOM_MODULE_DIR/progress_shim.py" "${ARGS[@]}")
CKPT="$(find "$MODEL" -name 'ckpt_*.pt' -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)"
[[ -n "$CKPT" ]] || { echo "no checkpoint under $MODEL" >&2; exit 1; }
ln -sfn "$CKPT" "$MODEL/ckpt.pt"
loom_stage export
python "$LOOM_MODULE_DIR/export_ply.py" "$CKPT" "$LOOM_OUT/splat.ply"
