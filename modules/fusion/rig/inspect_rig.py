"""Entry inspect: check the rig file against the recording and resolve it -> rig.json.

Every later entry reads rig.json, so a wrong topic, a missing transform or missing intrinsics
stops the run here, with a message that says what to change in the rig file.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.environ['LOOM_ROOT'], 'lib'))
import loom  # noqa: E402
from rigfile import RigError, load_rig, resolve  # noqa: E402

E = os.environ
OUT = E['LOOM_OUT']

loom.stage('check')
try:
    rig = load_rig(E['LOOM_IN_RIG'])
    rj = resolve(rig, E['LOOM_IN_BAG'])
    rj['rig_file'] = os.path.abspath(E['LOOM_IN_RIG'])
    rj['rig_dir'] = os.path.dirname(rj['rig_file'])  # masks are relative to the rig file
except RigError as e:
    sys.exit(f'rig: {e}')

with open(os.path.join(OUT, 'rig.json'), 'w') as f:
    json.dump(rj, f, indent=1)

print(f'recording: {rj["end"] - rj["start"]:.1f} s')
print(f'{"sensor":<14}{"type":<8}{"rate":>8}  {"position on the rig (m)":<26}{"from":<12}topic')
for s in rj['sensors']:
    t = np.array(s['T_base_sensor'])[:3, 3]
    print(f'{s["id"]:<14}{s["type"]:<8}{s["rate_hz"]:>6.1f}Hz  {np.array2string(t, precision=3, suppress_small=True):<26}{s["extrinsic_from"]:<12}{s["topic"]}')
    if s['type'] == 'camera':
        how = s.get('intrinsics_from', 'model')
        print(
            f'{"":<22}{s["model"]} {s["width"]} x {s["height"]}'
            + (f', f {s["fx"]:.1f}, distortion {s.get("distortion_model", "")} from {how}' if 'fx' in s else '')
        )
    if s['type'] == 'lidar' and not s['time_field']:
        print(f'{"":<22}note: no per-point time field ({", ".join(s["fields"])}): scans are not deskewed')
summary = {
    'seconds': rj['end'] - rj['start'],
    'sensors': {s['id']: s['type'] for s in rj['sensors']},
    'cameras': len([s for s in rj['sensors'] if s['type'] == 'camera']),
    'has_imu': any(s['type'] == 'imu' for s in rj['sensors']),
}
json.dump(summary, open(os.path.join(OUT, 'summary.json'), 'w'), indent=1)
loom.metric('cameras', summary['cameras'])
loom.metric('seconds', round(summary['seconds'], 1))
