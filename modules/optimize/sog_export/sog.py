"""splat_ply -> splat.sog, the compressed web format of PlayCanvas and SuperSplat (lib/loom_sog.py)."""

import os

import loom
import loom_sog
from loom_raster import DEVICE

E = os.environ
src, out = E['LOOM_IN_SPLAT'], os.path.join(E['LOOM_OUT'], 'splat.sog')

if os.path.exists(out + '.part'):  # of a run that was killed
    os.remove(out + '.part')

loom.stage('load')
splat = loom_sog.read_ply(src, int(E['LOOM_P_SH_DEGREE']))
n = len(splat.xyz)
print(f'{n:,} Gaussians, SH degree {splat.degree}, on {DEVICE}')
if splat.dropped:
    loom.warn(f'{splat.dropped:,} of {n + splat.dropped:,} Gaussians had values that are not finite numbers and were left out')

loom.stage('compress')
loom_sog.write_sog(out, splat, DEVICE, int(E['LOOM_P_VERSION']))
size, before = os.path.getsize(out), os.path.getsize(src)
loom.metric('gaussians', n)
loom.metric('megabytes', round(size / 1e6, 2))
loom.metric('percent_of_ply', round(100 * size / before, 1))
print(f'{before / 1e6:.1f} MB -> {size / 1e6:.1f} MB, {before / size:.1f} times smaller -> sog')
