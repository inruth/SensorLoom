"""Sanity check of the CPU platform: torch, the rasterizer library, and a small image with gradients."""

import os
import sys
import time
import torch

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
from loom_raster import DEVICE, rasterization

n = 20000
torch.manual_seed(0)
means = (torch.rand(n, 3) * 4 - 2 + torch.tensor([0, 0, 4.0])).requires_grad_()
K = torch.tensor([[[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]])
t = time.time()
img, _, _ = rasterization(means, torch.rand(n, 4), torch.full((n, 3), 0.02), torch.full((n,), 0.5), torch.rand(n, 3), torch.eye(4)[None], K, 640, 480)
img.mean().backward()
assert img.max() > 0 and means.grad.abs().sum() > 0
print(f'torch {torch.__version__}, device {DEVICE}, {torch.get_num_threads()} threads; 640x480 with {n:,} Gaussians in {(time.time() - t) * 1000:.0f} ms')
