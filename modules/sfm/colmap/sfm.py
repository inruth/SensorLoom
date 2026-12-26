"""image_set -> colmap_dataset with the colmap CLI.

1. feature_extractor (masks/ used if present), 2. sequential or exhaustive matcher,
   A focal prior (params fov_deg / camera_params) is passed as --ImageReader.camera_params;
   COLMAP >= 4 needs one for fisheye models, else every pair is marked degenerate.
   With a rig.json (COLMAP's format; from ingest.video for a 360 video) the lenses and the angles between the
   views of one moment are known: they stay fixed, and each moment is placed as a whole.
3. mapper, 4. keep the sub-model with the most registered images,
5. image_undistorter for the images and, if present, for the masks too.
"""

import glob
import json
import math
import os
import shutil
import subprocess
import sys
import pycolmap
from PIL import Image
import loom
import loom_colmap

E = os.environ
P = lambda k: E[f'LOOM_P_{k.upper()}']
IMG = os.path.join(E['LOOM_IN_IMAGES'], 'images')
MSK = os.path.join(E['LOOM_IN_IMAGES'], 'masks')
OUT = E['LOOM_OUT']
WORK, DS = os.path.join(OUT, 'work'), os.path.join(OUT, 'dataset')
DB = os.path.join(WORK, 'database.db')
gpu = P('use_gpu')
COLMAP = shutil.which('colmap') or sys.exit('colmap not found')  # colmap.bat on Windows


def colmap(*args):
    print('$ colmap', ' '.join(args), flush=True)
    subprocess.run([COLMAP, *args], check=True)


def mapper(*args):
    print('$ colmap mapper', ' '.join(args), flush=True)
    p = subprocess.Popen([COLMAP, 'mapper', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
    for line in loom_colmap.mapper_log(p.stdout, *((n_img // len(rig), 'moments') if rig else (n_img,))):
        print(line, flush=True)
    if p.wait():
        raise subprocess.CalledProcessError(p.returncode, [COLMAP, 'mapper'])


for d in (WORK, DS):
    shutil.rmtree(d, ignore_errors=True)
os.makedirs(os.path.join(WORK, 'sparse'))
n_img = sum(len(f) for _, _, f in os.walk(IMG))
has_masks = os.path.isdir(MSK)
print(f'{n_img} images, masks: {has_masks}')
RIG = os.path.join(E['LOOM_IN_IMAGES'], 'rig.json')
rig = json.load(open(RIG, encoding='utf-8'))[0]['cameras'] if os.path.exists(RIG) else None


def focal_prior(model, fov_deg):
    """Initial COLMAP camera params from a horizontal FOV, principal point at the centre and
    zero distortion. All images must share one size."""
    sizes = set()
    for root, _, files in os.walk(IMG):
        for f in files:
            with Image.open(os.path.join(root, f)) as im:
                sizes.add(im.size)
    if len(sizes) != 1:
        sys.exit(f'fov_deg needs images of one size, found {sorted(sizes)}; use camera_params or no prior')
    ((w, h),) = sizes
    half = math.radians(fov_deg) / 2
    fisheye = 'FISHEYE' in model
    f = (w / 2) / (half if fisheye else math.tan(half))  # equidistant fisheye: r = f * theta
    cx, cy = w / 2, h / 2
    n_dist = {'OPENCV_FISHEYE': 4, 'OPENCV': 4, 'PINHOLE': 0, 'SIMPLE_PINHOLE': 0, 'SIMPLE_RADIAL': 1, 'RADIAL': 2}[model]
    head = [f, f, cx, cy] if model in ('OPENCV_FISHEYE', 'OPENCV', 'PINHOLE') else [f, cx, cy]
    print(f'focal prior: {model}, {w}x{h}, hfov {fov_deg} deg -> f = {f:.1f} px')
    return ','.join(f'{v:.4f}'.rstrip('0').rstrip('.') for v in head + [0] * n_dist)


model = P('camera_model')
cam_params = P('camera_params').strip() or (focal_prior(model, float(P('fov_deg'))) if float(P('fov_deg')) > 0 else '')
if rig:  # one lens model for all, known exactly
    model, cam_params = rig[0]['camera_model_name'], ','.join(f'{v:g}' for v in rig[0]['camera_params'])
    print(f'rig of {len(rig)} views per moment: lens and angles are known')
if 'FISHEYE' in model and not cam_params:
    sys.exit(
        f'{model} needs a focal prior (COLMAP >= 4 rejects fisheye pairs without one): set sfm.colmap param fov_deg (horizontal field of view) or camera_params'
    )

loom.stage('features')
colmap(
    'feature_extractor',
    '--database_path',
    DB,
    '--image_path',
    IMG,
    *(['--ImageReader.single_camera_per_folder', '1'] if rig else ['--ImageReader.single_camera', P('single_camera')]),
    '--ImageReader.camera_model',
    model,
    *(['--ImageReader.camera_params', cam_params] if cam_params else []),
    '--FeatureExtraction.use_gpu',
    gpu,
    *(['--ImageReader.mask_path', MSK] if has_masks else []),
)
if rig:
    colmap('rig_configurator', '--database_path', DB, '--rig_config_path', RIG)

matcher = P('matcher')
if matcher == 'auto':
    matcher = 'exhaustive' if n_img <= int(P('exhaustive_max')) else 'sequential'
    print(f'matcher auto -> {matcher}')
loom.stage(f'matching ({matcher})')
# views of one moment have no distance between them: nothing to measure depth from
same = ['--FeatureMatching.skip_image_pairs_in_same_frame', '1'] if rig else []
if matcher == 'sequential':
    # with a rig every neighbour is a whole moment, all its views against all
    overlap = str(max(5, int(P('overlap')) // 3)) if rig else P('overlap')
    colmap('sequential_matcher', '--database_path', DB, *same, '--SequentialMatching.overlap', overlap, '--FeatureMatching.use_gpu', gpu)
else:
    colmap('exhaustive_matcher', '--database_path', DB, *same, '--FeatureMatching.use_gpu', gpu)

loom.stage('mapping')
mapper(
    '--database_path',
    DB,
    '--image_path',
    IMG,
    '--output_path',
    os.path.join(WORK, 'sparse'),
    '--Mapper.ba_global_function_tolerance=0.000001',
    *(loom_colmap.FIXED_RIG if rig else []),
    *(loom_colmap.FAST_MAPPING if P('mapping') == 'fast' else []),
)

models = []
for p in sorted(glob.glob(os.path.join(WORK, 'sparse', '*'))):
    r = pycolmap.Reconstruction(p)
    models.append((r.num_reg_images(), len(r.points3D), p))
    print(f'model {os.path.basename(p)}: {models[-1][0]} images, {models[-1][1]} points')
if not models:
    sys.exit('COLMAP produced no model')
reg, _, best = max(models)
for problem in loom_colmap.doubts(pycolmap.Reconstruction(best), n_img, len(rig) if rig else 1):
    loom.warn(problem)
loom.metric('registered', reg)
loom.metric('images', n_img)
loom.metric('models', len(models))
loom.stage('undistort')
print(f'using {os.path.basename(best)}: {reg} of {n_img} images registered ({len(models)} model(s))')
if reg < int(P('min_registered')):
    sys.exit(f'only {reg} images registered')

colmap('image_undistorter', '--image_path', IMG, '--input_path', best, '--output_path', DS, '--output_type', 'COLMAP')
os.makedirs(os.path.join(DS, 'sparse/0'))
for f in glob.glob(os.path.join(DS, 'sparse', '*.bin')):
    shutil.move(f, os.path.join(DS, 'sparse/0'))

if has_masks:
    # undistort the masks with the same model: give them the image names, undistort, rename back
    tmp_in, tmp_out = os.path.join(WORK, 'mask_as_images'), os.path.join(WORK, 'mask_undist')
    for root, _, files in os.walk(IMG):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), IMG)
            os.makedirs(os.path.dirname(os.path.join(tmp_in, rel)), exist_ok=True)
            loom.link(os.path.join(MSK, rel + '.png'), os.path.join(tmp_in, rel))
    colmap('image_undistorter', '--image_path', tmp_in, '--input_path', best, '--output_path', tmp_out, '--output_type', 'COLMAP')
    for root, _, files in os.walk(os.path.join(tmp_out, 'images')):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), os.path.join(tmp_out, 'images'))
            dst = os.path.join(DS, 'masks', rel + '.png')
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.move(os.path.join(root, f), dst)  # undistorter pads with black = masked, as wanted
    shutil.rmtree(tmp_in)
    shutil.rmtree(tmp_out)
print(f'dataset -> {DS}')
