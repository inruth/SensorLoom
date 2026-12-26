"""Fit gsplat to the memory budget (entry `main`, docs/MODULES.md "Memory").

Images are uint8 RGBA (4 B/px) in RAM (cpu) or VRAM (cuda). With mcmc the Gaussian count never
exceeds cap_max, so VRAM is ~BASE_VRAM + cap_max * BYTES_PER_GAUSSIAN (+ images on cuda): the cap
is lowered to fit, then images move to the CPU, then they are packed as JPEG, then max_width steps down.
Retry after RAM -> packed, then one width step; after VRAM -> cap x0.7 (mcmc) or earlier densify stop (default), from the newest checkpoint.
The default strategy has no cap of its own: max_gaussians is set to what the VRAM budget holds.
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
# default strategy: 0.9 M Gaussians after 7k iterations, 2.0 to 2.2 M after 30k (8 GB, 960 px, 2026-12)
FULL = 2_200_000
# default strategy, peak while densifying (copies, fragmentation): 2.2 M Gaussians took 4.8 GB, 3.0 M 6.5 GB
PEAK_BYTES_PER_GAUSSIAN = 2200

PACKED = 1.5  # bytes per pixel as JPEG; measured 0.4 to 0.8 at 960 px, up to 1.5 with strong noise (2026-12-27)

CPU = F.E.get('LOOM_DEVICE') == 'cpu'
n, W, H = F.dataset_images(F.E['LOOM_IN_DATASET'])
init = F.ply_points(F.E.get('LOOM_IN_INIT', '')) or 100_000
mw, dev, strat = F.param('max_width', int), 'cpu' if CPU else F.param('data_device'), F.param('strategy')
cap, until = F.param('cap_max', int), F.param('densify_until_iter', int)
pack = F.param('pack_pictures')  # auto | yes | no
bram, bvram = F.budget()
attempt, reason = F.attempt()


def estimate(mw, dev, cap):
    w, h = F.capped(W, H, mw)
    img = n * w * h * (PACKED if pack == 'yes' and dev == 'cpu' else 4) / F.MiB
    if strat == 'mcmc' or CPU:
        gauss = cap if strat == 'mcmc' else F.param('max_gaussians', int) or init * 3
    else:
        gauss = F.expected_gaussians(FULL, init, until, 0.0002 / F.param('grow_grad2d', float))
        gauss = min(gauss, F.param('max_gaussians', int) or gauss)
    if CPU:  # model and optimizer are in RAM too
        return BASE_RAM + img + gauss * BYTES_PER_GAUSSIAN / F.MiB, 0, w
    each = BYTES_PER_GAUSSIAN if strat == 'mcmc' else PEAK_BYTES_PER_GAUSSIAN
    vram = (BASE_VRAM if strat == 'mcmc' else 300) + gauss * each / F.MiB + w * h * 64 / F.MiB + (img if dev == 'cuda' else 0)
    return BASE_RAM + (img if dev == 'cpu' else 0), vram, w


can_pack = pack == 'auto' and dev == 'cpu'
if reason == 'ram' and can_pack:
    pack = 'yes'
elif reason == 'ram':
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
if ram > bram and pack == 'auto' and dev == 'cpu' and not ('data_device' in F.PINNED and F.param('data_device') == 'cuda'):  # rather packed than smaller
    pack = 'yes'
    ram, vram, w = estimate(mw, dev, cap)
while ram > bram and F.next_width(w):
    mw = F.next_width(w)
    ram, vram, w = estimate(mw, dev, cap)
limit = F.param('max_gaussians', int)
if strat == 'default' and not CPU and bvram > 0:  # 0: not known

    def held(dev):
        w, h = F.capped(W, H, mw)
        room = bvram - BASE_VRAM - w * h * 64 / F.MiB - (n * w * h * 4 / F.MiB if dev == 'cuda' else 0)
        return max(MIN_CAP, int(room * F.MiB / PEAK_BYTES_PER_GAUSSIAN) // 10000 * 10000)

    # rather the pictures in RAM than fewer Gaussians
    if dev == 'cuda' and held(dev) < F.expected_gaussians(FULL, init, until, 0.0002 / F.param('grow_grad2d', float)) and estimate(mw, 'cpu', cap)[0] <= bram:
        dev = 'cpu'
        ram, vram, w = estimate(mw, dev, cap)
    holds = held(dev)
    if reason == 'vram':
        holds = max(MIN_CAP, int(holds * 0.7) // 10000 * 10000)
    limit = min(limit, holds) if limit else holds
print(
    f'{n} images {W}x{H} -> width {w}, {dev}{" packed" if pack == "yes" and dev == "cpu" else ""}, {strat}{f" cap {cap:,}" if strat == "mcmc" else ""}; '
    f'estimate RAM {ram:.0f} MiB (budget {bram}), VRAM {vram:.0f} MiB (budget {bvram}); attempt {attempt}{" after " + reason if reason else ""}'
)
if ram <= bram and vram > bvram and strat == 'default' and limit:
    print(f'the graphics memory holds about {limit:,} Gaussians: a detailed scene may come out with less detail', file=sys.stderr)
elif ram > bram or vram > bvram:
    print('warning: estimate over budget even after fitting; trying anyway', file=sys.stderr)
F.need('ram', ram)
F.need('vram', vram)
F.set_param('max_width', mw)
F.set_param('data_device', dev)
F.set_param('pack_pictures', pack)
F.set_param('cap_max', cap)
F.set_param('max_gaussians', limit)
F.set_param('densify_until_iter', until)
