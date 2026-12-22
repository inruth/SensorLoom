"""video -> image_set (images/frame_NNNNN.jpg + frames.csv: name, seconds from the start of the video)."""

import os
import shutil
import subprocess
import sys
import loom

E = os.environ
FPS, N, OUT = float(E['LOOM_P_FPS']), int(E['LOOM_P_SHARP_PICK']), E['LOOM_OUT']
IMAGES, CAND = os.path.join(OUT, 'images'), os.path.join(OUT, '_candidates')
ffmpeg = shutil.which('ffmpeg') or sys.exit('ffmpeg not found')


def extract(fps, pattern):
    subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', '-i', E['LOOM_IN_VIDEO'], '-vf', f'fps={fps:g}', '-q:v', '1', pattern], check=True)


os.makedirs(IMAGES, exist_ok=True)
loom.stage('extract frames')
if N == 1:
    extract(FPS, os.path.join(IMAGES, 'frame_%05d.jpg'))
else:
    from sharp_pick import pick

    shutil.rmtree(CAND, ignore_errors=True)
    os.makedirs(CAND)
    extract(FPS * N, os.path.join(CAND, 'c_%06d.jpg'))
    loom.stage('sharpest pick')
    pick(CAND, IMAGES, N)
    shutil.rmtree(CAND)
names = sorted(os.listdir(IMAGES))
with open(os.path.join(OUT, 'frames.csv'), 'w', newline='\n') as f:
    f.write('name,timestamp\n')
    f.writelines(f'{n},{i / FPS:.4f}\n' for i, n in enumerate(names))
print(f'{len(names)} frames')
