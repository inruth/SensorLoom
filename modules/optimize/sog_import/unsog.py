"""splat_sog -> splat.ply, a standard 3DGS file (lib/loom_sog.py)."""

import os

import loom
import loom_sog

E = os.environ
src, out = E['LOOM_IN_SOG'], os.path.join(E['LOOM_OUT'], 'splat.ply')

if os.path.exists(out + '.part'):  # of a run that was killed
    os.remove(out + '.part')

try:
    loom.stage('load')
    splat, meta = loom_sog.open_sog(src)
    n = len(splat.xyz)
    print(f'{n:,} Gaussians, SH degree {splat.degree}, .sog version {meta["version"]}')
    loom.stage('write')
    loom_sog.write_ply(out, splat)
except ValueError as e:
    raise SystemExit(str(e)) from None
except MemoryError:
    raise SystemExit(f'{os.path.basename(src)}: not enough memory for a splat of this size (MemoryError)') from None
size, before = os.path.getsize(out), os.path.getsize(src)
loom.metric('gaussians', n)
loom.metric('megabytes', round(size / 1e6, 1))
print(f'{before / 1e6:.1f} MB -> {size / 1e6:.1f} MB -> splat')
