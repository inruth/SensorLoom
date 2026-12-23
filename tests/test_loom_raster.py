"""lib/loom_raster.py on the CPU: the picture and its gradients, through the Rust library."""

import math
import os
import sys
import pytest

torch = pytest.importorskip('torch')  # large, so only installed in the CPU job of the CI
os.environ['LOOM_DEVICE'] = 'cpu'

import loom_raster as lr  # noqa: E402

name = {'win32': 'loom_raster.dll'}.get(sys.platform, 'libloom_raster.so')
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if not any(os.path.exists(os.path.join(root, d, name)) for d in ('bin', 'app/target/release')):
    pytest.skip('loom-raster is not built', allow_module_level=True)

W, H, F = 48, 32, 40.0
K = torch.tensor([[[F, 0, W / 2], [0, F, H / 2], [0, 0, 1.0]]])
VIEW = torch.eye(4)[None]


def draw(means, scales, opacities, colors, mode='RGB+ED'):
    quats = torch.zeros(len(means), 4)
    quats[:, 0] = 1
    return lr.rasterization(means, quats, scales, opacities, colors, VIEW, K, W, H, packed=False, render_mode=mode)


def test_one_gaussian():
    m = torch.tensor([[0.0, 0.0, 2.0]])
    img, alpha, info = draw(m, torch.full((1, 3), 0.2), torch.tensor([0.8]), torch.tensor([[1.0, 0.5, 0.0]]))
    assert img.shape == (1, H, W, 4) and alpha.shape == (1, H, W, 1)
    a = alpha[0, H // 2, W // 2, 0].item()
    assert 0.75 < a <= 0.8
    r, g, b, depth = img[0, H // 2, W // 2].tolist()
    assert r == pytest.approx(a, abs=1e-4) and g == pytest.approx(a / 2, abs=1e-4) and b == pytest.approx(0, abs=1e-5)
    assert depth == pytest.approx(2, abs=1e-3)
    assert alpha[0, 0, 0, 0].item() < 1e-3


def test_nearer_hides_farther():
    m = torch.tensor([[0.0, 0.0, 4.0], [0.0, 0.0, 2.0]])
    c = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    img, _, _ = draw(m, torch.full((2, 3), 0.3), torch.tensor([0.99, 0.99]), c, 'RGB')
    r, g, _ = img[0, H // 2, W // 2].tolist()
    assert g > 0.9 and r < 0.1


def test_fits_a_target():
    torch.manual_seed(0)
    n = 30
    m = torch.rand(n, 3) * torch.tensor([1.6, 1.0, 1.0]) + torch.tensor([-0.8, -0.5, 2.0])
    c, s, o = torch.rand(n, 3), torch.full((n, 3), 0.1), torch.full((n,), 0.7)
    with torch.no_grad():
        target = draw(m, s, o, c, 'RGB')[0]
    p = [(m + 0.02 * torch.randn_like(m)).requires_grad_(), torch.full_like(c, 0.5).requires_grad_()]
    opt = torch.optim.Adam(p, lr=0.01)
    losses = []
    for _ in range(80):
        loss = ((draw(p[0], s, o, p[1], 'RGB')[0] - target) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 * losses[0]


def test_ssim():
    a = torch.rand(1, 3, 40, 50)
    assert float(lr.ssim_cpu(a, a)) == pytest.approx(1, abs=1e-5)
    b = (a * 0.5).requires_grad_()
    v = lr.ssim_cpu(b, a)
    v.backward()
    assert v.item() < 0.95 and math.isfinite(b.grad.abs().sum().item()) and b.grad.abs().sum() > 0


def test_ssim_torch_is_the_same():
    torch.manual_seed(0)
    a = torch.rand(1, 3, 40, 50)
    b = (a + 0.2 * torch.rand_like(a)) / 1.2
    x, y = b.clone().requires_grad_(), b.clone().requires_grad_()
    v, w = lr.ssim_cpu(x, a), lr.ssim_torch(y, a)
    v.backward()
    w.backward()
    assert v.item() == pytest.approx(w.item(), abs=1e-5)
    assert torch.allclose(x.grad, y.grad, atol=1e-6)


def test_knn():
    x = torch.tensor([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [5, 5, 5]])
    assert lr.knn_dist2(x)[0].item() == pytest.approx(1)
