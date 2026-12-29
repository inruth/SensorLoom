"""gsplat's `rasterization` for the device at hand.

With a CUDA GPU it is gsplat's own. Without one, the same maths runs on the CPU: projection and
spherical harmonics in PyTorch, drawing and its gradients in loom_raster (Rust, app/raster), so
gsplat's densification strategies and everything after training work unchanged.

    from loom_raster import DEVICE, rasterization
"""

import ctypes
import os
import sys
import torch

ABI = 1  # loom_raster_abi() of the library this file is written for
MIN_ALPHA = 1.0 / 255.0


def _device():
    want = os.environ.get('LOOM_DEVICE', '')  # set by the platform module; empty = what is there
    if want == 'cuda' and not torch.cuda.is_available():
        if torch.version.cuda:  # made for the GPU, so what is missing is the driver
            raise SystemExit(
                'PyTorch cannot use the NVIDIA graphics card. Usually its driver is too old: update it to 580 or newer and restart the computer '
                '(nvidia-smi shows the version). To go on without the card, choose Run on: CPU (--platform cpu).'
            )
        raise SystemExit(
            'this run is set to the GPU, but PyTorch sees none. Choose Run on: CPU (--platform cpu), or, if this machine has an NVIDIA GPU, '
            'run the setup (or the Windows installer) again: it may have been set up without one.'
        )
    return want or ('cuda' if torch.cuda.is_available() else 'cpu')


DEVICE = _device()


def _library():
    name = {'win32': 'loom_raster.dll', 'darwin': 'libloom_raster.dylib'}.get(sys.platform, 'libloom_raster.so')
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for d in ('bin', os.path.join('app', 'target', 'release')):  # release bundle, git checkout
        p = os.path.join(root, d, name)
        if os.path.exists(p):
            lib = ctypes.CDLL(p)
            if lib.loom_raster_abi() == ABI:
                return lib
    raise SystemExit(f'{name} is missing or from another version: build it with "cargo build --release -p loom-raster" in app/')


_lib = None


def _call(name, sizes, tensors):
    global _lib
    _lib = _lib or _library()
    rc = getattr(_lib, name)(*(ctypes.c_size_t(int(x)) for x in sizes), *(ctypes.c_void_p(t.data_ptr()) for t in tensors))
    if rc:
        raise RuntimeError(f'{name} failed ({rc})')


class _Draw(torch.autograd.Function):
    """means2d n x 2, conics n x 3, colors n x C, opacities n -> image H x W x C, alpha H x W."""

    @staticmethod
    def forward(ctx, means, conics, colors, opacities, radii, order, W, H):
        inputs = [t.detach().contiguous() for t in (means, conics, colors, opacities, radii, order)]
        ctx.sizes = (len(means), len(order), colors.shape[1], W, H, torch.get_num_threads())
        ctx.save_for_backward(*inputs)
        img, alpha = torch.empty(H, W, colors.shape[1]), torch.empty(H, W)
        _call('loom_raster_forward', ctx.sizes, [*inputs, img, alpha])
        return img, alpha

    @staticmethod
    def backward(ctx, v_img, v_alpha):
        inputs = ctx.saved_tensors
        grads = [torch.empty_like(t) for t in inputs[:4]]
        _call('loom_raster_backward', ctx.sizes, [*inputs, v_img.contiguous(), v_alpha.contiguous(), *grads])
        return (*grads, None, None, None, None)


def _sh_basis(degree, d):
    """Real spherical harmonics (3DGS sign convention) of unit directions n x 3 -> n x (degree + 1)^2."""
    x, y, z = d.unbind(1)
    b = [torch.full_like(x, 0.28209479177387814)]
    if degree >= 1:
        b += [-0.4886025119029199 * y, 0.4886025119029199 * z, -0.4886025119029199 * x]
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        b += [
            1.0925484305920792 * x * y,
            -1.0925484305920792 * y * z,
            0.31539156525252005 * (2 * zz - xx - yy),
            -1.0925484305920792 * x * z,
            0.5462742152960396 * (xx - yy),
        ]
    if degree >= 3:
        b += [
            -0.5900435899266435 * y * (3 * xx - yy),
            2.890611442640554 * x * y * z,
            -0.4570457994644658 * y * (4 * zz - xx - yy),
            0.3731763325901154 * z * (2 * zz - 3 * xx - 3 * yy),
            -0.4570457994644658 * x * (4 * zz - xx - yy),
            1.445305721320277 * z * (xx - yy),
            -0.5900435899266435 * x * (xx - 3 * yy),
        ]
    if degree >= 4:
        raise ValueError('sh_degree up to 3 on the CPU')
    return torch.stack(b, 1)


def _in_view(means, scales, opacities, V, K, W, H):
    """Indices of the Gaussians that may touch the image: a quick, generous test before the real one."""
    with torch.no_grad():
        c = means @ V[:3, :3].T + V[:3, 3]
        z = c[:, 2]
        reach = 3.4 * scales.max(1).values
        zc = z.clamp_min(1e-6)
        # projection stretches sideways towards the image edge; the bound of gsplat's clamp is 1.3 x the field of view
        ax = 1 + max(float(K[0, 2]), W - float(K[0, 2])) / float(K[0, 0]) * 1.3
        ay = 1 + max(float(K[1, 2]), H - float(K[1, 2])) / float(K[1, 1]) * 1.3
        rx, ry = float(K[0, 0]) * reach * ax / zc + 4, float(K[1, 1]) * reach * ay / zc + 4
        x, y = K[0, 0] * c[:, 0] / zc + K[0, 2], K[1, 1] * c[:, 1] / zc + K[1, 2]
        ok = (z >= 0.01) & (opacities >= MIN_ALPHA) & (x + rx > 0) & (x - rx < W) & (y + ry > 0) & (y - ry < H)
        return ok.nonzero()[:, 0]


def _rasterize_cpu(
    means,
    quats,
    scales,
    opacities,
    colors,
    viewmats,
    Ks,
    width,
    height,
    sh_degree=None,
    packed=False,
    backgrounds=None,
    absgrad=False,
    rasterize_mode='classic',
    render_mode='RGB',
    eps2d=0.3,
):
    """The part of gsplat's `rasterization` the modules use: one pinhole view, packed=False."""
    if len(viewmats) != 1 or packed or absgrad or render_mode not in ('RGB', 'RGB+ED', 'ED'):
        raise NotImplementedError('CPU rasterizer: one view, packed=False, absgrad=False, render_mode RGB, ED or RGB+ED')
    V, K, W, H = viewmats[0], Ks[0], int(width), int(height)
    n = len(means)
    ids = _in_view(means, scales, opacities, V, K, W, H)
    # the strategies read the gradient of every Gaussian's 2D position here
    means2d = torch.zeros(1, n, 2, requires_grad=torch.is_grad_enabled())
    m, q, s, op, col = (t.index_select(0, ids) for t in (means, quats, scales, opacities, colors))

    # covariance in camera space: M M^T with M = R_view R(q) S
    R = V[:3, :3]
    cam = m @ R.T + V[:3, 3]
    w, x, y, z = torch.nn.functional.normalize(q, dim=1).unbind(1)
    rot = torch.stack(
        [
            1 - 2 * (y * y + z * z),
            2 * (x * y - w * z),
            2 * (x * z + w * y),
            2 * (x * y + w * z),
            1 - 2 * (x * x + z * z),
            2 * (y * z - w * x),
            2 * (x * z - w * y),
            2 * (y * z + w * x),
            1 - 2 * (x * x + y * y),
        ],
        1,
    ).view(-1, 3, 3)
    M = torch.matmul(R, rot * s[:, None, :])

    # perspective projection, its Jacobian taken at most 1.3 x the field of view off axis
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    tx, ty, tz = cam.unbind(1)
    u, v = tx / tz, ty / tz
    uc = u.clamp(float(-cx / fx - 0.15 * W / fx), float((W - cx) / fx + 0.15 * W / fx))
    vc = v.clamp(float(-cy / fy - 0.15 * H / fy), float((H - cy) / fy + 0.15 * H / fy))
    a = (M[:, 0] - uc[:, None] * M[:, 2]) * (fx / tz)[:, None]
    b = (M[:, 1] - vc[:, None] * M[:, 2]) * (fy / tz)[:, None]
    sxx, sxy, syy = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1)
    det0 = sxx * syy - sxy * sxy
    sxx, syy = sxx + eps2d, syy + eps2d
    det = (sxx * syy - sxy * sxy).clamp_min(1e-10)
    conics = torch.stack([syy / det, -sxy / det, sxx / det], 1)
    if rasterize_mode == 'antialiased':
        op = op * torch.sqrt((det0 / det).clamp_min(0))
    xy = torch.stack([fx * u + cx, fy * v + cy], 1) + means2d[0].index_select(0, ids)

    with torch.no_grad():
        ext = torch.sqrt(2 * torch.log((op / MIN_ALPHA).clamp_min(1))).clamp_max(3.33)
        rad = torch.ceil(ext[:, None] * torch.sqrt(torch.stack([sxx, syy], 1)))
        size = torch.tensor([W, H])
        drawn = (tz >= 0.01) & (op >= MIN_ALPHA) & (xy + rad > 0).all(1) & (xy - rad < size).all(1)
        rad = (rad * drawn[:, None]).clamp_max(1e6).int()
        radii = torch.zeros(1, n, 2, dtype=torch.int32)
        radii[0, ids] = rad
        front = drawn.nonzero()[:, 0]
        order = front[torch.argsort(tz.detach()[front], stable=True)]

    parts = []
    if render_mode != 'ED':
        if sh_degree is not None:
            k = (sh_degree + 1) ** 2
            d = torch.nn.functional.normalize(m - (-R.T @ V[:3, 3]), dim=1)
            col = (_sh_basis(sh_degree, d)[:, None] @ col[:, :k])[:, 0] + 0.5
            col = col.clamp_min(0)
        parts.append(col)
    if render_mode != 'RGB':
        parts.append(tz[:, None])
    img, alpha = _Draw.apply(xy, conics, torch.cat(parts, 1), op, rad, order, W, H)
    alpha = alpha[..., None]
    rgb = img[..., : colors.shape[-1] if sh_degree is None else 3] if render_mode != 'ED' else None  # any channels, as in gsplat
    if rgb is not None and backgrounds is not None:
        rgb = rgb + (1 - alpha) * backgrounds[0]
    out = [] if rgb is None else [rgb]
    if render_mode != 'RGB':
        out.append(img[..., -1:] / alpha.clamp_min(1e-10))
    info = {'means2d': means2d, 'radii': radii, 'width': W, 'height': H, 'n_cameras': 1, 'gaussian_ids': None}
    return torch.cat(out, -1)[None], alpha[None], info


if DEVICE == 'cuda':
    from gsplat import rasterization
else:
    rasterization = _rasterize_cpu


class _Ssim(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b):
        a, b = a.detach().contiguous(), b.detach().contiguous()
        grad, value = torch.empty_like(a), torch.empty(())
        _call('loom_raster_ssim', (*a.shape[0:1], a.shape[2], a.shape[1], torch.get_num_threads()), [a, b, grad, value])
        ctx.save_for_backward(grad)
        return value

    @staticmethod
    def backward(ctx, v):
        return ctx.saved_tensors[0] * v, None


def ssim_cpu(a, b):
    """Mean SSIM of two 1 x C x H x W images as in the 3DGS loss; gradient for `a` only."""
    return _Ssim.apply(a[0], b[0])


def ssim_torch(a, b):
    """The same in PyTorch, on any device: 11 x 11 Gaussian window (sigma 1.5), zero padding."""
    c = a.shape[1]
    x = torch.arange(11, device=a.device, dtype=a.dtype) - 5
    g = torch.exp(-x * x / (2 * 1.5**2))
    g = (g / g.sum()).expand(c, 1, 11)

    def blur(t):  # the window is separable: rows, then columns
        t = torch.nn.functional.conv2d(t, g[:, :, None, :], padding=(0, 5), groups=c)
        return torch.nn.functional.conv2d(t, g[:, :, :, None], padding=(5, 0), groups=c)

    ma, mb = blur(a), blur(b)
    va, vb, cov = blur(a * a) - ma * ma, blur(b * b) - mb * mb, blur(a * b) - ma * mb
    c1, c2 = 0.01**2, 0.03**2
    return ((2 * ma * mb + c1) * (2 * cov + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).mean()


ssim = ssim_torch if DEVICE == 'cuda' else ssim_cpu


def knn_dist2(xyz):
    """Mean squared distance of each point to its 3 nearest others (simple-knn's distCUDA2)."""
    if xyz.is_cuda:
        try:
            from simple_knn._C import distCUDA2

            return distCUDA2(xyz)
        except ImportError:
            pass
    from scipy.spatial import cKDTree

    p = xyz.detach().cpu().numpy()
    d, _ = cKDTree(p).query(p, k=min(4, len(p)), workers=-1)
    return torch.tensor((d[:, 1:] ** 2).mean(1), dtype=torch.float32, device=xyz.device)
