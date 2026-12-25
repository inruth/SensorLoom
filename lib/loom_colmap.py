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
_PLACED = re.compile(r'Registering image #\d+ \((?:num_reg_frames=)?(\d+)\)')


def mapper_log(lines, total):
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
            loom.progress(min(int(m[1]), total), total, 'pictures placed')
    if failed:
        yield f'COLMAP repeated {failed} solver steps'
