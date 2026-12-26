"""Fit Inria 3DGS to the memory budget (entry `main`, docs/MODULES.md "Memory").

Estimate: images are uint8 RGBA (4 B/px) in RAM with data_device=cpu, float32 (16 B/px) in VRAM
with cuda; the Gaussians of a detailed scene (F.expected_gaussians) at ~BYTES_PER_GAUSSIAN of VRAM
(params, grads, Adam state, rasterizer buffers). Order of changes: data_device cuda -> cpu, then max_width
down the ladder. After an out-of-memory retry: RAM -> one more width step; VRAM -> stop
densifying earlier, coarser threshold, continue from the newest checkpoint.
"""

import glob
import os
import re
import sys
import loom_fit as F

BASE_RAM = 2600  # MiB: python, torch, CUDA context, PIL while loading (measured)
BASE_VRAM = 300  # MiB: CUDA context, rasterizer workspace
FULL = 1_700_000  # Gaussians of a detailed scene (measured: 1.37 M, densifying until 12000)
BYTES_PER_GAUSSIAN = 2100  # peak (measured: 0.3 M 716 MiB, 0.5 M 1230 MiB, 1.37 M 2906 MiB)

n, W, H = F.dataset_images(F.E['LOOM_IN_DATASET'])
init = F.ply_points(F.E.get('LOOM_IN_INIT', '')) or 100_000
mw, dev = F.param('max_width', int), F.param('data_device')
until, grad = F.param('densify_until_iter', int), F.param('densify_grad_threshold', float)
bram, bvram = F.budget()
attempt, reason = F.attempt()


def estimate(mw, dev):
    w, h = F.capped(W, H, mw)
    img = n * w * h * 4 / F.MiB if dev == 'cpu' else n * w * h * 16 / F.MiB
    ram = BASE_RAM + (img if dev == 'cpu' else 0)
    gauss = F.expected_gaussians(FULL, init, until, 0.0002 / grad)
    vram = BASE_VRAM + gauss * BYTES_PER_GAUSSIAN / F.MiB + (img if dev == 'cuda' else 0) + w * h * 64 / F.MiB
    return ram, vram, w


if reason == 'ram':
    w = F.capped(W, H, mw)[0]
    nw = F.next_width(w)
    if nw:
        mw = nw
elif reason == 'vram':
    if dev == 'cuda':
        dev = 'cpu'
    else:
        until = max(3000, int(until * 0.75) // 100 * 100)
        grad = round(grad * 1.5, 6)
    ckpts = sorted(glob.glob(os.path.join(F.E['LOOM_OUT'], 'model', 'chkpnt*.pth')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    if ckpts:
        F.set_param('start_checkpoint', ckpts[-1])

ram, vram, w = estimate(mw, dev)
if dev == 'cuda' and vram > bvram:
    dev = 'cpu'
    ram, vram, w = estimate(mw, dev)
while ram > bram and F.next_width(w):
    mw = F.next_width(w)
    ram, vram, w = estimate(mw, dev)

print(
    f'{n} images {W}x{H} -> train width {w}, data_device {dev}; estimate RAM {ram:.0f} MiB '
    f'(budget {bram}), VRAM {vram:.0f} MiB (budget {bvram}); attempt {attempt}{" after " + reason if reason else ""}'
)
if ram > bram:
    print(f'warning: even at {w}px the estimate is over the RAM budget; trying anyway', file=sys.stderr)
F.need('ram', ram)
F.need('vram', vram)
F.set_param('max_width', mw)
F.set_param('data_device', dev)
F.set_param('densify_until_iter', until)
F.set_param('densify_grad_threshold', grad)
