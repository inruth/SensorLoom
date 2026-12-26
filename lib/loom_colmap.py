"""Running COLMAP's mapper: its faster settings, and its log made readable (sfm.colmap)."""

import re

import loom

# The whole model is refined after every 30% more pictures or points instead of 10%, with fewer rounds each time.
# Measured on 114 to 575 video frames: 38 to 46% less time, every picture placed, same reprojection error.
FAST_MAPPING = [
    '--Mapper.ba_global_frames_ratio=1.3',
    '--Mapper.ba_global_points_ratio=1.3',
    '--Mapper.ba_global_max_refinements=2',
    '--Mapper.ba_global_max_num_iterations=30',
]
# lens and angles between the views are known exactly
FIXED_RIG = [
    '--Mapper.ba_refine_focal_length=0',
    '--Mapper.ba_refine_extra_params=0',
    '--Mapper.ba_refine_sensor_from_rig=0',
]
_PLACED = re.compile(r'Registering image #\d+ \((?:num_reg_frames=)?(\d+)\)')


def mapper_log(lines, total, unit='pictures'):
    """Yield the lines to show from the mapper's output, and report how many pictures are placed.

    COLMAP warns, often hundreds of times, when one try of its solver fails; it then tries again with
    a safer step. That is normal, so it is said once, with the count at the end."""
    failed, after = 0, False
    for line in lines:
        line = line.rstrip('\r\n')
        if 'Linear solver failure' in line:
            if not failed:
                yield 'note: COLMAP repeats some solver steps. This is normal; its warnings about it are left out here.'
            failed, after = failed + 1, True
            continue
        if after and 'Matrix not positive definite' in line:  # the reason, on a line of its own
            continue
        after = False
        yield line
        m = _PLACED.search(line)
        if m:
            loom.progress(min(int(m[1]), total), total, f'{unit} placed')
    if failed:
        yield f'COLMAP repeated {failed} solver steps'


def doubts(rec, total, views=1):
    """Why the solved cameras may be wrong although COLMAP finished: a list of sentences, empty if nothing looks odd.

    `views`: pictures taken at one moment (360 video). The limits lie between right results (oblong pixels up to
    1.46; tangential distortion up to 0.004; 200 to 1300 points per picture) and 360 videos solved as normal
    ones (1.8; 0.18; 95)."""
    out = []
    lenses = sorted((c.focal_length_x / c.focal_length_y, c.focal_length_x, c.focal_length_y) for c in rec.cameras.values())
    bent = sorted(max(abs(float(p)) for p in c.params[6:8]) for c in rec.cameras.values() if c.model.name == 'OPENCV')
    advice = 'If this is a 360 video, set panorama = yes in the frames step; for a very wide lens choose its camera preset.'
    ratio, fx, fy = lenses[len(lenses) // 2]  # one odd camera among many says little
    if not 0.66 < ratio < 1.5:
        out.append(f'the lens came out stretched ({fx:.0f} by {fy:.0f} px), so the scene is probably wrong. {advice}')
    elif bent and bent[len(bent) // 2] > 0.05:
        out.append(f'the lens came out bent to one side, as no real one is, so the scene is probably wrong. {advice}')
    points = sorted(im.num_points3D for im in rec.images.values() if im.has_pose)
    if points and points[len(points) // 2] * views < 120:
        out.append(
            f'the pictures hold together by few points (about {points[len(points) // 2]} each), so parts may be wrong. '
            'Blur, bare walls and moving things cause this; so does a lens that does not fit the camera model.'
        )
    reg = rec.num_reg_images()
    if reg < 0.6 * total:
        out.append(f'only {reg} of {total} pictures could be placed; the splat shows only that part. More pictures per second or steadier footage helps.')
    return out
