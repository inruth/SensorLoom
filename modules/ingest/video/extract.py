"""video -> image_set (images/frame_NNNNN.jpg + frames.csv: name, seconds from the start of the video).

A 360 video gives flat views instead, images/v0/frame_NNNNN.jpg to v7/, and rig.json, which tells sfm.colmap how the
views of one moment are turned against each other (lib/loom_pano.py)."""

import glob
import os
import re
import shutil
import subprocess
import sys
import loom
import loom_pano
from loom_cv import cv2

E = os.environ
FPS, N, OUT = float(E['LOOM_P_FPS']), int(E['LOOM_P_SHARP_PICK']), E['LOOM_OUT']
IMAGES, CAND = os.path.join(OUT, 'images'), os.path.join(OUT, '_candidates')
ffmpeg = shutil.which('ffmpeg') or sys.exit('ffmpeg not found')


def extract(fps, pattern):
    subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', '-i', E['LOOM_IN_VIDEO'], '-vf', f'fps={fps:g}', '-q:v', '1', pattern], check=True)


def is_pano():
    if E['LOOM_P_PANORAMA'] != 'auto':
        return E['LOOM_P_PANORAMA'] == 'yes'
    if loom_pano.says_equirect(info):
        return True
    if not video or abs(video[1] / video[2] - 2) > 0.01:
        return False
    # pictures from all over it: it may open with a title or fade in
    d = re.search(r'Duration: (\d+):(\d+):([\d.]+)', info)
    seconds = int(d[1]) * 3600 + int(d[2]) * 60 + float(d[3]) if d else 0.0
    probe, answers = os.path.join(OUT, '_probe.jpg'), []
    for k in range(8):
        at = f'{seconds * (k + 0.5) / 8:.2f}'
        subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', '-y', '-ss', at, '-i', E['LOOM_IN_VIDEO'], '-frames:v', '1', probe])
        img = cv2.imread(probe) if os.path.exists(probe) else None
        if img is not None:
            answers.append(loom_pano.looks_equirect(img))
            os.remove(probe)
    return loom_pano.agree(answers)


# an earlier run may have been cut into other views; only what this step writes goes
for f in glob.glob(os.path.join(glob.escape(IMAGES), 'frame_*.jpg')) + glob.glob(os.path.join(glob.escape(IMAGES), 'v[0-9]', 'frame_*.jpg')):
    os.remove(f)
for d in glob.glob(os.path.join(glob.escape(IMAGES), 'v[0-9]')):
    if not os.listdir(d):
        os.rmdir(d)
os.makedirs(IMAGES, exist_ok=True)
rig = os.path.join(OUT, 'rig.json')
if os.path.exists(rig):
    os.remove(rig)
info = subprocess.run([ffmpeg, '-nostdin', '-hide_banner', '-i', E['LOOM_IN_VIDEO']], capture_output=True, text=True, encoding='utf-8', errors='replace').stderr
video = loom_pano.best_video(info)
pano = is_pano()
loom.stage('extract frames')
if pano:
    print('360 video: cut into flat views, which COLMAP places together')
    shutil.rmtree(CAND, ignore_errors=True)
    stream = '0:v'
    if N == 1:
        source, stream = ['-i', E['LOOM_IN_VIDEO']], video[0] if video else stream
    else:
        from sharp_pick import pick

        whole = os.path.join(CAND, 'whole')
        os.makedirs(whole)
        extract(FPS * N, os.path.join(CAND, 'c_%06d.jpg'))
        loom.stage('sharpest pick')
        pick(CAND, whole, N)
        source = ['-framerate', f'{FPS:g}', '-i', os.path.join(whole, 'frame_%05d.jpg')]
    loom.stage('cut into views')
    probe = os.path.join(OUT, '_probe.jpg')
    subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', '-y', *source, '-frames:v', '1', probe], check=True)
    size = loom_pano.view_size(probe, int(E['LOOM_P_VIEW_SIZE']))
    os.remove(probe)
    for v in range(loom_pano.VIEWS):
        os.makedirs(os.path.join(IMAGES, f'v{v}'), exist_ok=True)
    graph, outputs = loom_pano.ffmpeg_graph(size, FPS, stream)
    files = [x for v, o in enumerate(outputs) for x in ('-map', o, '-q:v', '2', os.path.join(IMAGES, f'v{v}', 'frame_%05d.jpg'))]
    subprocess.run([ffmpeg, '-nostdin', '-loglevel', 'error', *source, '-filter_complex', graph, *files], check=True)
    shutil.rmtree(CAND, ignore_errors=True)
    loom_pano.write_rig(rig, size)
elif N == 1:
    extract(FPS, os.path.join(IMAGES, 'frame_%05d.jpg'))
else:
    from sharp_pick import pick

    shutil.rmtree(CAND, ignore_errors=True)
    os.makedirs(CAND)
    extract(FPS * N, os.path.join(CAND, 'c_%06d.jpg'))
    loom.stage('sharpest pick')
    pick(CAND, IMAGES, N)
    shutil.rmtree(CAND)
names = sorted(os.listdir(os.path.join(IMAGES, 'v0') if pano else IMAGES))
with open(os.path.join(OUT, 'frames.csv'), 'w', newline='\n') as f:
    f.write('name,timestamp\n')
    for v in [f'v{k}/' for k in range(loom_pano.VIEWS)] if pano else ['']:
        f.writelines(f'{v}{n},{i / FPS:.4f}\n' for i, n in enumerate(names))
print(f'{len(names)} frames' + (f', {loom_pano.VIEWS} views of {size} x {size} each' if pano else ''))
