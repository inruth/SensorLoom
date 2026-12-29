"""colmap_dataset (+ init point cloud) -> gsplat model (model/ckpt.pt) + Inria-layout splat.ply.

Compact trainer on gsplat's rasterizer and strategies: images kept as uint8 (CPU or GPU), loss
(1 - ssim_lambda) * L1 + ssim_lambda * (1 - SSIM) on unmasked pixels, SH degree raised every 1000
iterations, means lr decayed 100x, MCMC (hard cap) or classic densification.
Options: exposure (per-image 3x4 colour transform), depth_weight (L1 on inverse depth where the
dataset has depths/, like Inria's), pose_opt (one rigid correction per capture moment),
freespace_weight (opacity penalty on Gaussians in LiDAR free space, lib/loom_freespace.py).
"""

import ctypes
import glob
import json
import math
import os
import re
import sys
import time

# big buffers via mmap, so decoded images are returned to the OS when freed (glibc keeps them otherwise)
if sys.platform == 'linux':
    ctypes.CDLL('libc.so.6').mallopt(-3, 1 << 20)  # M_MMAP_THRESHOLD
import numpy as np

if sys.platform == 'linux':  # the arrays grow all the time: without it, gigabytes end up in unusable pieces
    os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
import torch
import loom

E = os.environ
sys.path.insert(0, os.path.join(E['LOOM_ROOT'], 'lib'))
sys.path.insert(0, E['LOOM_MODULE_DIR'])
from common import load_cameras, load_image, nearest_surfaces, save_ply, SH_C0, SKY, MOVER
from colmap_io import read_ply_points
from loom_raster import DEVICE as dev, knn_dist2, rasterization, ssim
from gsplat.strategy import MCMCStrategy, DefaultStrategy
from gsplat.strategy.ops import remove
import loom_fog
import loom_movers
from loom_pictures import Pictures

P = lambda k: E[f'LOOM_P_{k.upper()}']
ITERS, MW = int(P('iterations')), int(P('max_width'))
DEV = P('data_device') if dev == 'cuda' else 'cpu'
if P('strategy') == 'mcmc' and dev == 'cpu':
    raise SystemExit('strategy mcmc needs a GPU (gsplat relocates Gaussians with CUDA code); use strategy default')
if P('split_rule') == 'near' and P('strategy') == 'mcmc':
    print('split_rule near is ignored: strategy mcmc does not split Gaussians by their size')
elif P('split_rule') == 'near' and float(P('near_share')) <= 0:
    raise SystemExit(f'near_share must be above 0 (it is {P("near_share")}): at 0 every growing Gaussian would be split')
STRAT, SH_DEG, LAM = P('strategy'), int(P('sh_degree')), float(P('ssim_lambda'))
UNTIL, MAX_N = int(P('densify_until_iter')), int(P('max_gaussians'))
DS, OUT = E['LOOM_IN_DATASET'], E['LOOM_OUT']
MODEL = os.path.join(OUT, 'model')
CK_EVERY, START = int(P('checkpoint_every')), P('start_checkpoint')
EXPO, POSE, DEPTH_W = P('exposure') == '1', P('pose_opt') == '1', float(P('depth_weight'))
FREE_W = float(P('freespace_weight'))
VOTES = (ITERS // 4, ITERS // 2) if os.path.isdir(os.path.join(DS, 'movers')) else ()
SKY_W = float(P('sky_weight')) if os.path.isdir(os.path.join(DS, 'sky')) else 0.0
FOG, fogged = P('remove_fog') == '1', 0
torch.manual_seed(0)
np.random.seed(0)

# ---- data
loom.stage('load')
cams = load_cameras(DS, MW)
PACK = P('pack_pictures') == 'yes' and DEV == 'cpu'
imgs = Pictures(dev if DEV == 'cuda' else 'cpu', PACK)
for name, V, K, W, H in loom.track(cams, label='images'):
    imgs.add(load_image(DS, name, W, H))
Vs = torch.tensor(np.stack([c[1] for c in cams]), device=dev)
Ks = torch.tensor(np.stack([c[2] for c in cams]), device=dev)
centers = torch.linalg.inv(Vs)[:, :3, 3]
scene_scale = float((centers - centers.mean(0)).norm(dim=1).max()) * 1.1
print(f'{len(cams)} images at {cams[0][3]}x{cams[0][4]} on {DEV}{f" (packed, {imgs.megabytes():.0f} MB)" if PACK else ""}, scene scale {scene_scale:.2f}')

# ---- options
depths = None
if (DEPTH_W > 0 or FREE_W > 0) and not os.path.isdir(os.path.join(DS, 'depths')):
    print(f'depth_weight {DEPTH_W} / freespace_weight {FREE_W} but the dataset has no depths/ (enable the depth step); no depth or free-space loss')
    DEPTH_W = FREE_W = 0.0
if DEPTH_W > 0:
    dd = os.path.join(DS, 'depths')
    from loom_cv import cv2

    dunit = json.load(open(os.path.join(dd, 'depth_params.json')))['scale'] / 65536.0
    depths = [cv2.imread(os.path.join(dd, os.path.splitext(c[0])[0] + '.png'), cv2.IMREAD_UNCHANGED) for c in cams]
    print(
        f'depth maps {depths[0].shape[1]}x{depths[0].shape[0]}, weight {DEPTH_W} -> {DEPTH_W / 100}, {np.mean([(d > 0).mean() for d in depths]):.1%} of pixels'
    )
if EXPO:
    exposure = torch.nn.Parameter(torch.eye(3, 4, device=dev)[None].repeat(len(cams), 1, 1))
    opt_exp = torch.optim.SparseAdam([exposure], lr=1e-2)  # row-sparse: dense Adam drifts every image's
    # transform on every step from stale momentum (each image is seen once per ~N steps) and diverged
if POSE:
    rx = re.compile(P('pose_group_regex'))
    keys = [(m.group(1) if (m := rx.search(os.path.basename(c[0]))) else c[0]) for c in cams]
    gid = {k: j for j, k in enumerate(dict.fromkeys(keys))}
    cam_group = torch.tensor([gid[k] for k in keys], device=dev)
    c2w = torch.linalg.inv(Vs)
    g_center = torch.zeros(len(gid), 3, device=dev).index_add_(0, cam_group, c2w[:, :3, 3]) / torch.bincount(cam_group, minlength=len(gid))[:, None]
    pose = torch.nn.Parameter(torch.zeros(len(gid), 6, device=dev))  # rotation vector, translation
    opt_pose = torch.optim.SparseAdam([pose], lr=float(P('pose_lr')))  # row-sparse, see exposure
    print(f'pose refinement: {len(gid)} groups ({len(cams) / len(gid):.1f} images each), lr {P("pose_lr")}')


def skew(v):
    z = torch.zeros((), device=v.device)
    return torch.stack([torch.stack([z, -v[2], v[1]]), torch.stack([v[2], z, -v[0]]), torch.stack([-v[1], v[0], z])])


def viewmat(i):
    """world->camera of image i, with its group's rigid correction (about the group centre)."""
    if not POSE:
        return Vs[i : i + 1]
    g = cam_group[i]
    R = torch.linalg.matrix_exp(skew(pose[g, :3]))
    Rc, C = c2w[i, :3, :3], c2w[i, :3, 3]
    Rc2, C2 = R @ Rc, g_center[g] + R @ (C - g_center[g]) + pose[g, 3:]
    top = torch.cat([Rc2.T, (-Rc2.T @ C2)[:, None]], 1)
    return torch.cat([top, torch.tensor([[0.0, 0, 0, 1]], device=dev)], 0)[None]


# ---- init
if 'LOOM_IN_INIT' in E:
    xyz, rgb = read_ply_points(E['LOOM_IN_INIT'])
else:
    from colmap_io import read_model

    _, _, pts = read_model(os.path.join(DS, 'sparse/0'))
    xyz, rgb = pts[:, :3], pts[:, 3:6]
xyz = torch.tensor(np.asarray(xyz), dtype=torch.float32, device=dev)
split_at = 0.01  # of scene_scale: larger Gaussians are split, smaller ones copied, as in gsplat and the original 3DGS
if STRAT == 'default' and P('split_rule') == 'near':
    near = nearest_surfaces(xyz, cams)
    if near and scene_scale:
        split_at = min(split_at, float(P('near_share')) * near / scene_scale)
        print(f'nearest surfaces about {near:.3g} from the cameras: Gaussians larger than {split_at * scene_scale:.3g} are split')
    else:
        print(
            'split_rule near: cannot tell how near the surfaces are (too few reconstructed points in the pictures, or all pictures from one place); splitting as with extent'
        )
freespace = None
if FREE_W > 0:
    import loom_freespace

    loom.stage('freespace')
    freespace = loom_freespace.build(
        DS, cams, xyz, voxel=float(P('freespace_voxel')), margin=float(P('freespace_margin')), min_hits=int(P('freespace_min_hits'))
    )
rgb = torch.tensor(np.asarray(rgb), dtype=torch.float32, device=dev)
rgb = rgb / 255.0 if rgb.max() > 1.5 else rgb
known = xyz  # reconstructed points: what fog is told from (lib/loom_fog.py)
if FOG:
    fog_reach = loom_fog.reach(xyz.cpu().numpy().astype(np.float64), cams)
    print(f'fog: removed while training within {fog_reach:.2f} of the cameras')
if STRAT == 'default' and MAX_N and len(xyz) > MAX_N and not START:  # a dense point cloud: an even part of it
    keep = torch.randperm(len(xyz), device=dev)[:MAX_N]
    print(f'starting from {MAX_N:,} of the {len(xyz):,} points (max_gaussians)')
    xyz, rgb = xyz[keep], rgb[keep]
d2 = knn_dist2(xyz).clamp_min(1e-7)
N = len(xyz)
K_SH = (SH_DEG + 1) ** 2
init = {
    'means': xyz,
    'scales': torch.log(torch.sqrt(d2))[:, None].repeat(1, 3),
    'quats': torch.nn.functional.normalize(torch.rand(N, 4, device=dev), dim=-1) if STRAT == 'mcmc' else torch.tensor([1.0, 0, 0, 0], device=dev).repeat(N, 1),
    'opacities': torch.logit(torch.full((N,), 0.5 if STRAT == 'mcmc' else 0.1, device=dev)),
    'sh0': ((rgb - 0.5) / SH_C0)[:, None, :],
    'shN': torch.zeros(N, K_SH - 1, 3, device=dev),
}
first = 0
if START:
    ck = torch.load(START, map_location=dev)
    init, first = ck['splats'], ck['step']
    most = int(P('cap_max')) if STRAT == 'mcmc' else MAX_N
    if most and len(init['means']) > most:  # VRAM retry with a lower cap
        keep = torch.topk(init['opacities'], most).indices
        init = {k: v[keep] for k, v in init.items()}
    print(f'continuing from {START} (iteration {first}, {len(init["means"]):,} Gaussians)')
if START:  # a retry continues the options' state too
    with torch.no_grad():
        if EXPO and ck.get('exposure') is not None:
            exposure.copy_(ck['exposure'])
        if POSE and ck.get('pose') is not None:
            pose.copy_(ck['pose'])
splats = torch.nn.ParameterDict({k: torch.nn.Parameter(v.contiguous()) for k, v in init.items()})
lrs = {'means': 1.6e-4 * scene_scale, 'scales': 5e-3, 'quats': 1e-3, 'opacities': 5e-2, 'sh0': 2.5e-3, 'shN': 2.5e-3 / 20}
opt = {k: torch.optim.Adam([{'params': splats[k], 'lr': lr, 'name': k}], eps=1e-15) for k, lr in lrs.items()}
decay = 0.01 ** (1.0 / ITERS)
for g in opt['means'].param_groups:
    g['lr'] = lrs['means'] * decay**first

if STRAT == 'mcmc':
    strategy = MCMCStrategy(cap_max=int(P('cap_max')), refine_stop_iter=UNTIL)
    state = strategy.initialize_state()
else:
    strategy = DefaultStrategy(grow_scale3d=split_at, grow_grad2d=float(P('grow_grad2d')), refine_stop_iter=UNTIL)
    state = strategy.initialize_state(scene_scale=scene_scale)
strategy.check_sanity(splats, opt)
mode = 'antialiased' if P('antialiased') == '1' else 'classic'
bg = torch.zeros(1, 3, device=dev)

left_out = {}  # image -> (height, width, packed bits): movers the vote found, for a later start from a checkpoint


def leave_out(c, m):
    """Ignore the pixels m (H x W bool) of image c from now on."""
    ch = imgs.codes(c)
    ch[m.to(ch.device) & (ch == 255)] = MOVER
    imgs.set_codes(c, ch)
    left_out[cams[c][0]] = (*ch.shape, torch.from_numpy(np.packbits((ch == MOVER).cpu().numpy())))


if START and VOTES:
    for c, cam in enumerate(cams):
        if cam[0] in ck.get('left_out', {}):  # a retry may train on smaller pictures
            h, w, bits = ck['left_out'][cam[0]]
            m = torch.from_numpy(np.unpackbits(bits.cpu().numpy(), count=h * w).reshape(1, 1, h, w)).float()
            leave_out(c, torch.nn.functional.interpolate(m, size=(cam[4], cam[3]), mode='nearest')[0, 0] > 0)
    print(f'people and vehicles: the vote\'s masks are back in {len(left_out)} images')

# ---- train
os.makedirs(MODEL, exist_ok=True)
if not START:
    for f in glob.glob(os.path.join(MODEL, 'ckpt_*.pt')):
        os.remove(f)
loom.stage('train')
order = np.random.permutation(len(cams))
t0, last = time.time(), first
for step in range(first, ITERS):
    at = step % len(order)
    i = int(order[at])
    imgs.ahead(order[at : at + 5].tolist())
    if step % len(order) == len(order) - 1:
        order = np.random.permutation(len(cams))
    W, H = cams[i][3], cams[i][4]
    gt = imgs[i].to(dev, non_blocking=True)  # H W 4
    rgb_gt, mask, sky = gt[..., :3].float() / 255.0, (gt[..., 3:4] == 255).float(), gt[..., 3:4] == SKY
    sh = min(step // 1000, SH_DEG)
    colors = torch.cat([splats['sh0'], splats['shN']], 1)
    out, alpha, info = rasterization(
        splats['means'],
        splats['quats'],
        torch.exp(splats['scales']),
        torch.sigmoid(splats['opacities']),
        colors,
        viewmat(i),
        Ks[i : i + 1],
        W,
        H,
        sh_degree=sh,
        packed=False,
        backgrounds=bg,
        absgrad=False,
        rasterize_mode=mode,
        render_mode='RGB+ED' if DEPTH_W else 'RGB',
    )
    img = out[0, ..., :3]
    if EXPO:
        img = img @ exposure[i, :, :3].T + exposure[i, :, 3]
    if MAX_N and STRAT == 'default':  # at the limit: no new Gaussians, pruning goes on
        strategy.grow_grad2d = float(P('grow_grad2d')) if len(splats['means']) < MAX_N else math.inf
    if dev == 'cuda' and STRAT == 'default' and step % 100 == 0 and step < UNTIL:
        torch.cuda.empty_cache()  # whole arrays are copied when Gaussians are added: give back the old pieces
    strategy.step_pre_backward(splats, opt, state, step, info)
    n = mask.sum().clamp_min(1.0)
    l1 = ((img - rgb_gt).abs() * mask).sum() / (n * 3)
    s = ssim((img * mask).permute(2, 0, 1)[None], (rgb_gt * mask).permute(2, 0, 1)[None])
    loss = (1 - LAM) * l1 + LAM * (1 - s)
    if SKY_W:
        loss = loss + SKY_W * (alpha[0] * sky).mean()  # nothing may stand in front of the sky
    if DEPTH_W:
        # inverse depth like Inria's renderer (alpha-weighted, 0 where empty) vs LiDAR, on pixels with depth
        inv_r = alpha[0] / out[0, ..., 3:4].clamp_min(1e-2)
        dg = torch.from_numpy(depths[i].astype(np.float32)).to(dev)[None, None]
        dg = torch.nn.functional.interpolate(dg, size=(H, W), mode='nearest')[0, 0, ..., None]
        valid = (dg > 0).float() * mask
        loss = loss + DEPTH_W * 0.01 ** (step / ITERS) * ((inv_r - dg * dunit).abs() * valid).mean()
    if FREE_W:
        # opacity of the Gaussians this view draws whose centre is in LiDAR free space (ghosts); the
        # photometric gradient of the same view decides whether a Gaussian there is worth keeping
        r = info['radii'][0]
        vis = (r > 0).all(-1) if r.dim() > 1 else r > 0
        ghost = vis & freespace.lookup(splats['means'].detach())
        loss = loss + FREE_W * torch.sigmoid(splats['opacities'][ghost]).sum()
    if STRAT == 'mcmc':
        loss = loss + float(P('opacity_reg')) * torch.sigmoid(splats['opacities']).mean() + float(P('scale_reg')) * torch.exp(splats['scales']).mean()
    loss.backward()
    if FREE_W and E.get('LOOM_DEBUG') and step % 250 == 0:
        with torch.no_grad():  # photometric vs free-space gradient on the ghosts' opacity logits
            g, x = splats['opacities'].grad, splats['opacities']
            gp = g - FREE_W * torch.sigmoid(x) * (1 - torch.sigmoid(x)) * ghost.float()
            print(
                f'dbg free {step}: {int(ghost.sum())} ghosts of {int(vis.sum())} drawn; |photo grad| median '
                f'ghost {gp[ghost].abs().median().item() if ghost.any() else 0:.2e} drawn {gp[vis].abs().median().item():.2e}; '
                f'free grad median {(FREE_W * torch.sigmoid(x) * (1 - torch.sigmoid(x)))[ghost].median().item() if ghost.any() else 0:.2e}',
                flush=True,
            )
    for o in opt.values():
        o.step()
        o.zero_grad(set_to_none=True)
    if EXPO:
        opt_exp.param_groups[0]['lr'] = 1e-2 * 0.1 ** (step / ITERS)  # Inria: 0.01 -> 0.001
        exposure.grad = exposure.grad.to_sparse(1)
        opt_exp.step()
        opt_exp.zero_grad(set_to_none=True)
        with torch.no_grad():  # gauge fix: mean exposure = identity, so the scene keeps the cameras' own colours
            exposure -= exposure.mean(0, keepdim=True) - torch.eye(3, 4, device=dev)
    if POSE:
        pose.grad = pose.grad.to_sparse(1)
        opt_pose.step()
        opt_pose.zero_grad(set_to_none=True)
    for g in opt['means'].param_groups:
        g['lr'] *= decay
    if STRAT == 'mcmc':
        strategy.step_post_backward(splats, opt, state, step, info, lr=opt['means'].param_groups[0]['lr'])
    else:
        strategy.step_post_backward(splats, opt, state, step, info, packed=False)
    # not in the last fifth: what fog stood in for has to be learned where it belongs
    if FOG and step >= 500 and step % 250 == 0 and step < 0.8 * ITERS:
        with torch.no_grad():
            fog = loom_fog.is_fog(splats['means'], torch.exp(splats['scales']).max(-1).values, centers, known, fog_reach)
        if fog.any():
            fogged += int(fog.sum())
            remove(params=splats, optimizers=opt, state=state if STRAT == 'default' else {}, mask=fog)  # mcmc keeps nothing per Gaussian
    if step in VOTES:
        with torch.no_grad():
            gone = loom_movers.vote(splats, cams, lambda c: viewmat(c)[0], lambda c: (imgs.codes(c) == MOVER).to(dev), leave_out)
        print(f'people and vehicles: {int(gone.sum()):,} Gaussians removed at step {step}', flush=True)
        if gone.any():
            remove(params=splats, optimizers=opt, state=state if STRAT == 'default' else {}, mask=gone)
    if step % 100 == 0 or step == ITERS - 1:
        loom.progress(step + 1, ITERS, 'it')
    if E.get('LOOM_DEBUG') and step % 250 == 0:
        with torch.no_grad():
            sc = torch.exp(splats['scales']).max(-1).values
            print(
                f'dbg {step}: loss {loss.item():.4f} l1 {l1.item():.4f} ssim {s.item():.3f} n {len(sc)} scale max {sc.max().item():.3f} p99 {sc.quantile(0.99).item() if len(sc) < 16_000_000 else 0:.4f} opa mean {torch.sigmoid(splats["opacities"]).mean().item():.3f} lr {opt["means"].param_groups[0]["lr"]:.2e}',
                flush=True,
            )
    if step % 1000 == 0:
        print(f'it {step}: loss {loss.item():.4f}, {len(splats["means"]):,} Gaussians, {(step - last) / max(time.time() - t0, 1e-6):.1f} it/s', flush=True)
        t0, last = time.time(), step
    if CK_EVERY and step and step % CK_EVERY == 0:
        torch.save(
            {
                'splats': {k: v.detach() for k, v in splats.items()},
                'step': step + 1,
                'exposure': exposure.detach() if EXPO else None,
                'pose': pose.detach() if POSE else None,
                'left_out': left_out,
            },
            os.path.join(MODEL, f'ckpt_{step}.pt'),
        )

loom.stage('export')
if FOG:
    loom.metric('fog_removed', fogged)
sp = {k: v.detach() for k, v in splats.items()}
torch.save({'splats': sp, 'step': ITERS, 'sh_degree': SH_DEG, 'max_width': MW}, os.path.join(MODEL, 'ckpt.pt'))
save_ply(os.path.join(OUT, 'splat.ply'), sp, mip=mode == 'antialiased')
if POSE:
    with torch.no_grad():
        rot = pose.detach()[:, :3].norm(dim=1) * 180 / math.pi
    json.dump({'groups': {k: pose[j].detach().tolist() for k, j in gid.items()}}, open(os.path.join(MODEL, 'pose_corrections.json'), 'w'))
    loom.metric('pose_shift_cm_mean', round(float(pose.detach()[:, 3:].norm(dim=1).mean()) * 100, 2))
    loom.metric('pose_shift_cm_max', round(float(pose.detach()[:, 3:].norm(dim=1).max()) * 100, 2))
    loom.metric('pose_rot_deg_max', round(float(rot.max()), 3))
if EXPO:
    # model/exposure.json in Inria's layout (img @ M[:, :3] + M[:, 3]); here img @ E[:, :3].T + E[:, 3]
    import loom_exposure

    ex = exposure.detach().cpu().numpy()
    loom_exposure.save(MODEL, {c[0]: np.concatenate([ex[i, :, :3].T, ex[i, :, 3:]], 1) for i, c in enumerate(cams)})
    loom.metric('exposure_gain_spread', round(float(exposure.detach()[:, :, :3].diagonal(dim1=1, dim2=2).mean(1).std()), 4))
for f in glob.glob(os.path.join(MODEL, 'ckpt_*.pt')):
    os.remove(f)
loom.metric('gaussians', len(sp['means']))
if freespace is not None:
    with torch.no_grad():
        f = freespace.lookup(sp['means'])
        o = torch.sigmoid(sp['opacities'])
    loom.metric('freespace_gaussians_frac', round(float(f.float().mean()), 4))
    loom.metric('freespace_opacity_frac', round(float(o[f].sum() / o.sum()), 4))
    print(f'Gaussians in LiDAR free space: {f.float().mean():.1%} ({o[f].sum() / o.sum():.1%} of the opacity)')
print(f'{len(sp["means"]):,} Gaussians -> {os.path.join(OUT, "splat.ply")}')
