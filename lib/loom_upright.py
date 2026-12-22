"""Which way is up in a reconstruction, and the rotation that stands it upright.

COLMAP worlds have any orientation and a LiDAR trajectory starts in the tilt of its first scan.
Upright here is what COLMAP cameras and splat viewers use: x right, y down, z forward.
"""

import numpy as np

CONE = 15.0  # how far (deg) floors and ceilings may correct the direction the cameras give
CLEAR = 0.1  # how much sharper (nats) the layers must be than in a typical direction to count


def about(axis, deg):
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float) / np.linalg.norm(axis)).as_matrix()


def turn_onto(a, b):
    """Shortest rotation that turns direction a onto b."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.clip(a @ b, -1, 1))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else about(np.cross(a, np.eye(3)[np.argmin(abs(a))]), 180)
    return about(v, np.degrees(np.arccos(c)))


def spread(h, cell):
    """Entropy of points along a direction: low when they pile up in few layers."""
    n = np.bincount(((h - h.min()) / cell).astype(int)) / len(h)
    n = n[n > 0]
    return float(-(n * np.log(n)).sum())


def up_from_cameras(Rwc):
    """Up from N x 3 x 3 camera -> world rotations: people hold cameras level, so the image rows
    are horizontal; the mean image-up says which side is up and stands in when the rows do not tell."""
    up = -Rwc[:, :, 1].mean(0)
    up = up / max(np.linalg.norm(up), 1e-9)
    w, v = np.linalg.eigh(np.einsum('ni,nj->ij', Rwc[:, :, 0], Rwc[:, :, 0]) / len(Rwc))
    level = v[:, 0] * (np.sign(v[:, 0] @ up) or 1)
    return level if w[1] > 4 * w[0] + 0.02 and level @ up > np.cos(np.radians(45)) else up


def sample(xyz, n=60000):
    """At most n points without the far outliers, and the layer thickness to look for. By distance,
    not by a box, so the answer does not depend on how the world was turned."""
    p = xyz[np.random.default_rng(0).permutation(len(xyz))[: 2 * n]]
    d = np.linalg.norm(p - np.median(p, 0), axis=1)
    reach = np.percentile(d, 97)
    return p[d <= reach][:n], float(reach) / 200


def up_from_layers(xyz, up):
    """`up` corrected so floor, ceiling and table tops are level: (direction, found)."""
    if len(xyz) < 2000:
        return up, False
    p, cell = sample(xyz)
    side = np.cross(up, np.eye(3)[np.argmin(abs(up))])
    side /= np.linalg.norm(side)
    other = np.cross(up, side)

    def direction(a, b):
        d = up + np.tan(np.radians(a)) * side + np.tan(np.radians(b)) * other
        return d / np.linalg.norm(d)

    best, first = (0.0, 0.0), None
    for reach, step in ((CONE, 1.5), (1.5, 0.3), (0.3, 0.05)):
        g = np.arange(-reach, reach + step / 2, step)
        tries = [(best[0] + a, best[1] + b) for a in g for b in g if np.hypot(a, b) <= reach * 1.01]
        e = [spread(p @ direction(*t), cell) for t in tries]
        best = tries[int(np.argmin(e))]
        first = first or (float(np.median(e)), min(e))
    if first[0] - first[1] < CLEAR or np.hypot(*best) > CONE - 1:
        return up, False
    return direction(*best), True


def square_walls(xyz):
    """Rotation about y that turns walls parallel to the x and z axes: (3x3, found)."""
    if len(xyz) < 2000:
        return np.eye(3), False
    lo, hi = np.percentile(xyz[:, 1], [2, 98])
    wall = xyz[(xyz[:, 1] > lo + 0.1 * (hi - lo)) & (xyz[:, 1] < hi - 0.1 * (hi - lo))]  # no floor, no ceiling
    if len(wall) < 2000:
        return np.eye(3), False
    p, cell = sample(wall)

    def cost(deg):
        q = p @ about([0, 1, 0], deg).T
        return spread(q[:, 0], cell) + spread(q[:, 2], cell)

    g = np.arange(-45, 45, 1.0)
    e = [cost(d) for d in g]
    best = g[int(np.argmin(e))]
    if np.median(e) - min(e) < CLEAR:
        return np.eye(3), False
    return about([0, 1, 0], min(np.arange(best - 1, best + 1.01, 0.1), key=cost)), True


def upright(Rwc, centres, xyz, up=None):
    """(R, t, how): new = R @ old + t. `up`: the world's up direction where the source knows it."""
    how = []
    if up is None:
        up, found = up_from_layers(xyz, up_from_cameras(Rwc))
        how.append('up from floor / ceiling' if found else 'up from the cameras')
    else:
        how.append('up from the recording')
    R = turn_onto(up, [0, -1, 0])
    yaw, found = square_walls(xyz @ R.T)
    R = yaw @ R
    how.append('walls square to the axes' if found else 'no clear walls')
    c = np.median(centres @ R.T, 0)
    floor = np.percentile((xyz @ R.T)[:, 1], 99) if len(xyz) else c[1]
    return R, -np.array([c[0], floor, c[2]]), ', '.join(how)
