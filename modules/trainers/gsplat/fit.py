"""Fit gsplat to the memory budget (entry `main`, docs/MODULES.md "Memory").

Images are uint8 RGBA (4 B/px) in RAM (cpu) or VRAM (cuda). With mcmc the Gaussian count never
exceeds cap_max, so VRAM is ~BASE_VRAM + cap_max * BYTES_PER_GAUSSIAN (+ images on cuda): the cap
is lowered to fit, then images move to the CPU, then max_width steps down. Retry after RAM -> one
width step; after VRAM -> cap x0.7 (mcmc) or earlier densify stop (default), from the newest checkpoint.
"""

import glob
import os
import re
import sys
import loom_fit as F

BASE_RAM = 3100  # measured: 7979 MiB peak for 1400 x 960 px (2026-12-09)
BASE_VRAM = 900
BYTES_PER_GAUSSIAN = 1000  # params 59 floats + grads + 2 Adam moments, + strategy state
MIN_CAP = 200_000

CPU = F.E.get('LOOM_DEVICE') == 'cpu'
n, W, H = F.dataset_images(F.E['LOOM_IN_DATASET'])
init = F.ply_points(F.E.get('LOOM_IN_INIT', '')) or 100_000
mw, dev, strat = F.param('max_width', int), 'cpu' if CPU else F.param('data_device'), F.param('strategy')
cap, until = F.param('cap_max', int), F.param('densify_until_iter', int)
bram, bvram = F.budget()
attempt, reason = F.attempt()


def estimate(mw, dev, cap):
    w, h = F.capped(W, H, mw)
    img = n * w * h * 4 / F.MiB
    gauss = cap if strat == 'mcmc' else F.param('max_gaussians', int) or init * 3
    if CPU:  # model and optimizer are in RAM too
        return BASE_RAM + img + gauss * BYTES_PER_GAUSSIAN / F.MiB, 0, w
    vram = BASE_VRAM + gauss * BYTES_PER_GAUSSIAN / F.MiB + w * h * 64 / F.MiB + (img if dev == 'cuda' else 0)
    return BASE_RAM + (img if dev == 'cpu' else 0), vram, w


if reason == 'ram':
    nw = F.next_width(F.capped(W, H, mw)[0])
    mw = nw or mw
elif reason == 'vram':
    if strat == 'mcmc':
        cap = max(MIN_CAP, int(cap * 0.7) // 10000 * 10000)
    else:
        until = max(3000, int(until * 0.75) // 100 * 100)
    ck = sorted(glob.glob(os.path.join(F.E['LOOM_OUT'], 'model', 'ckpt_*.pt')), key=lambda p: int(re.findall(r'\d+', os.path.basename(p))[0]))
    if ck:
        F.set_param('start_checkpoint', ck[-1])

ram, vram, w = estimate(mw, dev, cap)
while strat == 'mcmc' and vram > bvram and cap > MIN_CAP:
    cap = max(MIN_CAP, int(cap * 0.8) // 10000 * 10000)
    ram, vram, w = estimate(mw, dev, cap)
if dev == 'cuda' and vram > bvram:
    dev = 'cpu'
    ram, vram, w = estimate(mw, dev, cap)
while ram > bram and F.next_width(w):
    mw = F.next_width(w)
    ram, vram, w = estimate(mw, dev, cap)
print(
    f'{n} images {W}x{H} -> width {w}, {dev}, {strat}{f" cap {cap:,}" if strat == "mcmc" else ""}; '
    f'estimate RAM {ram:.0f} MiB (budget {bram}), VRAM {vram:.0f} MiB (budget {bvram}); attempt {attempt}{" after " + reason if reason else ""}'
)
if ram > bram or vram > bvram:
    print('warning: estimate over budget even after fitting; trying anyway', file=sys.stderr)
F.need('ram', ram)
F.need('vram', vram)
F.set_param('max_width', mw)
F.set_param('data_device', dev)
F.set_param('cap_max', cap)
F.set_param('densify_until_iter', until)
