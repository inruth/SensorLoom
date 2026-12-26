# vendor/

`gaussian-splatting/` is graphdeco-inria/gaussian-splatting (with its `dr_aa` rasterizer branch,
`simple-knn`, `fused-ssim`) with these changes:

- `SIBR_viewers/` removed (not used; models are viewed in SuperSplat).
- Only one copy of the rasterizer is kept: `submodules/diff-gaussian-rasterization` now holds the
  former `diff_gaussian_rasterization` copy, whose `cuda_rasterizer/rasterizer_impl.h` adds
  `#include <cstdint>` / `<cstddef>` so it builds with CUDA 13 / recent GCC.
- `scene/cameras.py`: with `--data_device cpu` the training images and alpha masks are kept in
  RAM as uint8 and converted to float on access (lossless for 8-bit PNGs, 4x less RAM; 1400
  images at 960 px no longer exhaust a 16 GB laptop).
- `scene/cameras.py`, `utils/camera_utils.py`: depth maps (`-d`) are kept as read (uint16, at the
  file's size) and scaled / resized (nearest) on access, and `depth_mask` is 0 where the map is 0.
  Upstream assumed dense monocular depth: a full-size float map per image and a mask of ones,
  which with sparse LiDAR depth pulled every pixel without a point to infinity.
- `scene/gaussian_model.py`, `train.py`: the per-image exposure (`--train_test_exp`) uses row-sparse
  Adam, and after each step the mean exposure is reset to identity. Upstream's dense Adam moved every
  image's exposure on every step from stale momentum, and nothing fixed the scene-colour / exposure
  gain ambiguity, so the scene drifted dark (held-out PSNR fell to 13 dB on an indoor capture).

- `train.py`: `--freespace_grid` / `--freespace_weight` add the LiDAR free-space penalty (opacity of
  drawn Gaussians centred in free space; grid from `lib/loom_freespace.py`, built by
  `modules/trainers/inria3dgs/train.sh`), same as gsplat's `freespace_weight`.
- `scene/gaussian_model.py`: `save_ply` writes the values as they are instead of through a list of tuples, which took
  gigabytes of RAM for a large splat. The file is the same.

Licence: see `gaussian-splatting/LICENSE.md` (Inria, non-commercial research use).
It is used by `modules/trainers/inria3dgs` only.
