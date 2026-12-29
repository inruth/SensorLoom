# trainers.gsplat

[nerfstudio gsplat](https://github.com/nerfstudio-project/gsplat) (Apache-2.0) as a trainer. gsplat
ships the rasterizer and densification strategies; `train.py` here is a compact trainer on top of
them that follows the module contract (no viewer, no extra deps).

**Install** (once, in the `gs` runtime): `uv pip install --python ~/venvs/3dgs/bin/python gsplat==1.5.3`.
The CUDA kernels compile on first use (~100 s, cached in `~/.cache/torch_extensions`); to do it
ahead, import gsplat and render once with `CUDA_HOME=/usr/local/cuda-13.1 TORCH_CUDA_ARCH_LIST=8.9`.

| | |
|---|---|
| Loss | (1 − `ssim_lambda`) · L1 + `ssim_lambda` · (1 − SSIM) on unmasked pixels (Inria's SSIM) |
| Images | uint8 RGB + mask, in RAM (`data_device=cpu`) or VRAM; in RAM as JPEG when they would not fit otherwise (`pack_pictures`) |
| `strategy=default` | classic clone / split / prune (like Inria), `grow_grad2d` threshold |
| `split_rule`, `near_share` | with `strategy=default`: from which size a Gaussian is split instead of copied. `extent` (default): 1 % of the scene's extent. `near`: `near_share` of the distance to the nearest surfaces in front of the cameras (from the reconstructed points in each picture, hidden ones too, so it is less fine in very large scenes), never more than `extent`; for recordings of narrow places, where 1 % of the extent is coarse. More Gaussians, more memory; where nothing is that near, the same as `extent`. The log says which size it took |
| `strategy=mcmc` (experimental) | relocation up to `cap_max` (bounded VRAM, `fit` lowers the cap). On a masked indoor capture mean opacity collapsed to ~0.01 by 3k iterations, Gaussians grew to ~2 m and it ended at PSNR 19.3; needs tuning (init scale, noise) before use |
| `antialiased` | Mip-Splatting style rasterization |
| Outputs | `splat.ply` in Inria's layout (eval, cleanup, viewers work unchanged), `model/ckpt.pt`, with `exposure` `model/exposure.json` (Inria layout) |
| `exposure`, `depth_weight`, `pose_opt` | Reconstruction options (pipeline `[[option]]`, docs/MODULES.md); render borrows exposure for non-training views (`render_exposure`) |
| `freespace_weight` | (also in inria3dgs) LiDAR free space (option "LiDAR free space"): a voxel grid (`freespace_voxel`, 5 cm) of space the depth maps' rays passed through, at least `freespace_min_hits` views, up to `freespace_margin` (+3 %) before the surface, never next to a LiDAR point (`lib/loom_freespace.py`, ~20 s for 1.4k views). Each step adds `freespace_weight` · Σ opacity of the Gaussians that view draws whose centre is free, so the same view's photometric gradient decides what stays. Metrics `freespace_gaussians_frac` / `freespace_opacity_frac`. `LOOM_DEBUG=1` prints its gradient against the photometric one (indoor capture: 1e-5 ≈ the photometric gradient on those Gaussians, 1e-4 ≈ 10x) |
| Checkpoints | `model/ckpt_<it>.pt` every `checkpoint_every`; a VRAM retry continues from the newest |

Not used yet: fisheye / 3DGUT (`with_ut`) cameras.
