"""2D loop closure for a LiDAR trajectory on one level floor (entry main).

1. Find the gravity axis in the trajectory frame (param `up`; `planes`: the axis most flat surfaces
   face, i.e. floor and ceiling) and level the frame. Its sign does not matter here.
2. Read every scan, deskew with the input trajectory, keep the slice between floor and ceiling
   (walls, furniture) as 2D points.
3. Cut the walk into submaps of `submap_s` seconds: over a few seconds the input trajectory is
   consistent, so each submap is a sharp 2D floor plan.
4. Place the submaps one by one: match each one's walls against everything placed so far
   (heading +-max_rot around the previous correction, position +-max_shift; FFT correlation of
   a blurred wall image), so drift is removed as it builds up.
5. Pose graph over the submap corrections (x, y, heading): neighbours tied loosely (the input
   is right locally), every pair of submaps whose walls match tied tightly, robust loss so a
   wrong match is outvoted. Solved with least squares. Only pairs whose placed walls come close
   enough to reach `min_score` are matched, so long recordings stay close to linear in time.
6. Correction per trajectory pose, interpolated in time between submap centres -> corrected
   TUM trajectory in the input frame (height, roll, pitch unchanged).

Writes plan_before.png / plan_after.png / plan.png (slice from above + path) and report.json.
Occupied cells of the plan (fewer = thinner walls) before / after are the quick check.
"""

import json
import math
import os
import numpy as np
from loom_cv import cv2
import rosbag2_py
from rclpy.serialization import deserialize_message
from sensor_msgs.msg import PointCloud2
from scipy.spatial.transform import Rotation as Rot, Slerp
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
import loom

E = os.environ
P = lambda k: E[f'LOOM_P_{k.upper()}']
OUT, BAG = E['LOOM_OUT'], E['LOOM_IN_BAG']
SUB_S, RES, BM = float(P('submap_s')), float(P('res')), float(P('band_margin'))
MAX_ROT, MAX_SHIFT, MIN_SCORE = float(P('max_rot')), float(P('max_shift')), float(P('min_score'))
STEP, RMIN, RMAX = int(P('point_step')), float(P('min_range')), float(P('max_range'))

# ---------------------------------------------------------------- input
tr = np.loadtxt(E['LOOM_IN_TRAJECTORY'], comments='#')
tt, pos = tr[:, 0], tr[:, 1:4]
rot = Rot.from_quat(tr[:, 4:8])
slerp = Slerp(tt, rot)


def open_bag(topics=None):
    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=BAG, storage_id=''), rosbag2_py.ConverterOptions('', ''))
    if topics:
        r.set_filter(rosbag2_py.StorageFilter(topics=topics))
    return r


meta = {t.topic_metadata.name: (t.topic_metadata.type, t.message_count) for t in open_bag().get_metadata().topics_with_message_count}
TOPIC = P('lidar_topic') or next((n for n, (ty, _) in meta.items() if ty == 'sensor_msgs/msg/PointCloud2'), None)
if TOPIC not in meta:
    raise SystemExit(f'no PointCloud2 topic {TOPIC!r} in the bag (topics: {list(meta)})')
N_SCANS = meta[TOPIC][1]
FT = {1: 'i1', 2: 'u1', 3: '<i2', 4: '<u2', 5: '<i4', 6: '<u4', 7: '<f4', 8: '<f8'}


def cloud(m):
    """xyz (sensor frame) and absolute time (s) per point; per-point time field if there is one."""
    dt = np.dtype(
        {'names': [f.name for f in m.fields], 'formats': [FT[f.datatype] for f in m.fields], 'offsets': [f.offset for f in m.fields], 'itemsize': m.point_step}
    )
    a = np.frombuffer(m.data, dtype=dt)[::STEP]
    stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
    xyz = np.column_stack([a['x'], a['y'], a['z']]).astype(np.float64)
    tf = next((n for n in ('timestamp', 'time', 't', 'offset_time', 'time_offset') if n in a.dtype.names), None)
    if tf is None:
        t = np.full(len(a), stamp)
    else:
        t = a[tf].astype(np.float64)
        mx = np.nanmax(t) if len(t) else 0
        if mx > 1e15:
            t = t * 1e-9  # absolute ns
        elif mx > 1e8:
            pass  # absolute s
        else:
            t = stamp + (t * 1e-9 if np.nanmax(t) - np.nanmin(t) > 1e3 else t)  # relative ns / s
    rr = np.linalg.norm(xyz, axis=1)
    k = np.isfinite(rr) & (rr > RMIN) & (rr < RMAX) & (t >= tt[0]) & (t <= tt[-1])
    return xyz[k], t[k]


def to_world(xyz, t):
    u, inv = np.unique(t, return_inverse=True)
    R = slerp(u).as_matrix()[inv]
    p = np.column_stack([np.interp(u, tt, pos[:, a]) for a in range(3)])[inv]
    return np.einsum('nij,nj->ni', R, xyz) + p


def scans(limit=None):
    r = open_bag([TOPIC])
    n = 0
    while r.has_next() and (limit is None or n < limit):
        _, data, _ = r.read_next()
        n += 1
        xyz, t = cloud(deserialize_message(data, PointCloud2))
        if len(t):
            yield n, t, to_world(xyz, t)


# ---------------------------------------------------------------- 1. gravity axis, height band
loom.stage('level')
first = np.vstack([w for _, _, w in scans(60)])
if P('up') == 'planes':
    v = np.unique(np.floor(first / 0.05), axis=0) * 0.05 + 0.025
    idx = cKDTree(v).query(v, k=20)[1]
    nb = v[idx] - v[idx].mean(1, keepdims=True)
    ev, U = np.linalg.eigh(np.einsum('nki,nkj->nij', nb, nb))
    n = U[:, :, 0][ev[:, 0] < 0.2 * ev[:, 1]]  # normals of flat neighbourhoods
    cands = np.linalg.eigh(n.T @ n)[1].T
    hits = [int((np.abs(n @ c) > math.cos(math.radians(10))).sum()) for c in cands]
    up = cands[int(np.argmax(hits))]
    near = n[np.abs(n @ up) > math.cos(math.radians(10))]
    up = (near * np.sign(near @ up)[:, None]).mean(0)
    up /= np.linalg.norm(up)
    print(f'up from {len(n):,} flat normals: {up.round(3)} (normals within 10 deg per axis: {hits})')
    # refine: level means floor and ceiling heights collapse into sharp histogram spikes
    sub = first[:: max(1, len(first) // 400_000)]

    def sharp(u):
        z = sub @ u
        h = np.bincount(((z - z.min()) / 0.02).astype(int)).astype(float)
        return (h**2).sum() / h.sum() ** 2

    e1 = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    base = up.copy()
    for span, step in ((10.0, 0.5), (0.6, 0.05)):
        best = (sharp(up), up)
        for a in np.arange(-span, span + 1e-9, step):
            for b in np.arange(-span, span + 1e-9, step):
                u = base + math.tan(math.radians(a)) * e1 + math.tan(math.radians(b)) * e2
                u /= np.linalg.norm(u)
                sc = sharp(u)
                if sc > best[0]:
                    best = (sc, u)
        up = base = best[1]
    print(f'up refined by levelling: {up.round(4)}')
else:
    up = np.array([float(x) for x in P('up').split(',')])
    up /= np.linalg.norm(up)
L = Rot.align_vectors([[0, 0, 1.0]], [up])[0].as_matrix()  # trajectory frame -> leveled
zs = first @ L.T
floor, ceil = np.percentile(zs[:, 2], [2, 98])
BAND = (floor + BM, ceil - BM)
print(f'floor {floor:.2f} m, ceiling {ceil:.2f} m -> slice {BAND[0]:.2f} .. {BAND[1]:.2f} (leveled frame)')
del first, zs

# ---------------------------------------------------------------- 2. slice of every scan
loom.stage('read')
scan_t, scan_xy = [], []
for n, t, w in scans():
    loom.progress(n, N_SCANS, 'scans')
    q = w @ L.T
    k = (q[:, 2] > BAND[0]) & (q[:, 2] < BAND[1])
    scan_t.append(float(np.median(t)))
    scan_xy.append(q[k, :2].astype(np.float32))
scan_t = np.array(scan_t)
sensor = (pos @ L.T)[:, :2]  # leveled path
print(f'{len(scan_t)} scans, {sum(len(x) for x in scan_xy):,} slice points')


# ---------------------------------------------------------------- SE(2) helpers (x, y, heading)
def mat(T):
    c, s = math.cos(T[2]), math.sin(T[2])
    return np.array([[c, -s, T[0]], [s, c, T[1]], [0, 0, 1.0]])


def vec(M):
    return np.array([M[0, 2], M[1, 2], math.atan2(M[1, 0], M[0, 0])])


def apply(T, xy):
    M = mat(T)
    return xy @ M[:2, :2].T + M[:2, 2]


# ---------------------------------------------------------------- 3. submaps, grid
sid = np.floor((scan_t - scan_t[0]) / SUB_S).astype(int)
subs = [np.vstack([scan_xy[i] for i in np.where(sid == k)[0]]) for k in range(sid.max() + 1)]
sub_tc = np.array([scan_t[sid == k].mean() for k in range(len(subs))])
allxy = np.vstack(subs)
LO = allxy.min(0) - 3.0
HI = allxy.max(0) + 3.0
GW, GH = (np.ceil((HI - LO) / RES).astype(int) + 31) // 32 * 32
print(f'{len(subs)} submaps of {SUB_S:.0f} s, grid {GW}x{GH} at {RES * 100:.0f} cm')


def raster(xy, min_count=3, x0=0, y0=0, w=None, h=None):
    """Point count per cell (or 0/1 for >= min_count) of the grid window starting at cell (x0, y0)."""
    w, h = w or GW, h or GH
    ij = np.floor((xy - LO) / RES).astype(np.int64) - (x0, y0)
    k = (ij[:, 0] >= 0) & (ij[:, 0] < w) & (ij[:, 1] >= 0) & (ij[:, 1] < h)
    img = np.bincount(ij[k, 1] * w + ij[k, 0], minlength=w * h).reshape(h, w).astype(np.float32)
    return img if min_count is None else (img >= min_count).astype(np.float32)


def crop(img, x0, y0, w, h, ox=0, oy=0):
    """Window (x0, y0, w, h) in grid cells of an image whose cell (0, 0) is grid cell (ox, oy); zero outside."""
    out = np.zeros((h, w), img.dtype)
    a0, b0 = max(x0 - ox, 0), max(y0 - oy, 0)
    a1, b1 = min(x0 - ox + w, img.shape[1]), min(y0 - oy + h, img.shape[0])
    if a1 > a0 and b1 > b0:
        out[b0 - (y0 - oy) : b1 - (y0 - oy), a0 - (x0 - ox) : a1 - (x0 - ox)] = img[b0:b1, a0:a1]
    return out


def field(img):
    """Blurred wall image: a match close to a wall still scores."""
    f = cv2.GaussianBlur(img, (0, 0), 1.2)
    return f / max(f.max(), 1e-6)


def match(A, xy, guess, rot_win, shift_win, rot_step, ox=0, oy=0):
    """Best T near `guess` placing points xy onto field A (cell (0, 0) = grid cell (ox, oy)): (score, T).
    Correlates only the window the rotated, shifted submap can reach, not the whole grid."""
    p = apply(guess, xy)
    c = p.mean(0)
    S = int(round(shift_win / RES))
    best = (-1.0, guess)
    r = np.sqrt(((p - c) ** 2).sum(1).max()) if len(p) else 0.0  # rotating about c stays inside r
    x0, y0 = np.floor((c - r - LO) / RES).astype(int) - S - 2
    w = h = (int(math.ceil(2 * r / RES)) + 2 * S + 6 + 31) // 32 * 32
    Aw = crop(A, x0, y0, w, h, ox, oy)
    FA = np.fft.rfft2(Aw)
    for d in np.arange(-rot_win, rot_win + 1e-9, rot_step):
        th = math.radians(d)
        Rd = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
        q = (p - c) @ Rd.T + c
        B = raster(q, 3, x0, y0, w, h)
        nB = B.sum()
        if nB < 50:
            continue
        corr = np.fft.irfft2(FA * np.conj(np.fft.rfft2(B)), s=Aw.shape)
        win = np.roll(np.roll(corr, S, 0), S, 1)[: 2 * S + 1, : 2 * S + 1]
        iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
        sc = win[iy, ix] / nB
        if sc > best[0]:
            dx, dy = (ix - S) * RES, (iy - S) * RES
            M = np.eye(3)
            M[:2, :2] = Rd
            M[:2, 2] = c - Rd @ c + [dx, dy]
            best = (float(sc), vec(M @ mat(guess)))
    return best


# ---------------------------------------------------------------- 4. place submaps one by one
loom.stage('place')
T = [np.zeros(3)]
place_score = [1.0]
ref = raster(subs[0], None)
for k in loom.track(range(1, len(subs)), label='submaps'):
    A = field((ref >= 3).astype(np.float32))
    sc, Tk = match(A, subs[k], T[-1], MAX_ROT, MAX_SHIFT, 0.5)
    sc2, Tk2 = match(A, subs[k], Tk, 0.5, 0.15, 0.1)  # refine
    if sc2 >= sc:
        sc, Tk = sc2, Tk2
    if sc < MIN_SCORE:
        print(f'  submap {k}: best score {sc:.2f} < {MIN_SCORE}, kept the previous correction')
        Tk = T[-1].copy()
    T.append(Tk)
    place_score.append(sc)
    ref += raster(apply(Tk, subs[k]), None)
T = np.array(T)
print('placement: heading correction ' + ' '.join(f'{math.degrees(x):+.1f}' for x in T[:, 2]))

# ---------------------------------------------------------------- 5. pose graph
loom.stage('graph')
G_ROT, G_SHIFT, G_STEP = 2.0, 0.3, 0.25  # loop search around the placement
COARSE = max(1, int(round(1.0 / RES)))  # 1 m cells for the pair test


def local_field(xy, margin=1.0):
    """Blurred wall image of one placed submap over its own bounding box (+ margin): (img, x0, y0)."""
    m = int(math.ceil(margin / RES))
    x0, y0 = np.floor((xy.min(0) - LO) / RES).astype(int) - m
    x1, y1 = np.floor((xy.max(0) - LO) / RES).astype(int) + m + 1
    return field(raster(xy, 3, x0, y0, x1 - x0, y1 - y0)), x0, y0


placed = [apply(T[i], subs[i]) for i in range(len(subs))]
fields = [local_field(p) for p in placed]
# Which 1 m cells hold each submap's walls. Turning a submap by up to G_ROT about its centre and
# shifting it by up to G_SHIFT moves a point by at most reach; the blur adds a few cells. A wall
# cell of j can only score if some wall of i lies within that distance, so the share of j's wall
# cells near i's walls is an upper bound of the match score: pairs below min_score are skipped.
cells, reach = [], []
for p in placed:
    occ = raster(p) > 0
    yy, xx = np.nonzero(occ)
    cells.append(np.column_stack([xx, yy]))
    r = np.sqrt(((p - p.mean(0)) ** 2).sum(1).max()) if len(p) else 0.0
    reach.append(r * math.radians(G_ROT) + G_SHIFT + 6 * RES)
CW, CH = GW // COARSE + 1, GH // COARSE + 1
edges, tried = [], 0
for i in range(len(subs)):
    free = np.ones((CH, CW), np.uint8)
    ci = cells[i] // COARSE
    free[ci[:, 1], ci[:, 0]] = 0
    dist = cv2.distanceTransform(free, cv2.DIST_C, 3)  # 1 m cells to i's nearest wall
    for j in range(i + 2, len(subs)):
        if not len(cells[j]) or not len(ci):
            continue
        cj = cells[j] // COARSE
        bound = (dist[cj[:, 1], cj[:, 0]] <= math.ceil(reach[j] / (COARSE * RES))).mean()
        if bound < MIN_SCORE:
            continue
        tried += 1
        A, ox, oy = fields[i]
        sc, Tj = match(A, subs[j], T[j], G_ROT, G_SHIFT, G_STEP, ox, oy)
        if sc >= MIN_SCORE:
            edges.append((i, j, vec(np.linalg.inv(mat(T[i])) @ mat(Tj)), sc))
n_pairs = len(subs) * (len(subs) - 1) // 2 - (len(subs) - 1)
print(f'loop edges: {len(edges)} matched; {tried} of {n_pairs} pairs close enough to try')
SO, SL = np.array([0.10, 0.10, math.radians(1.5)]), np.array([0.05, 0.05, math.radians(0.3)])


def rel(a, b):
    return vec(np.linalg.inv(mat(a)) @ mat(b))


def wrap(r):
    r[2] = (r[2] + math.pi) % (2 * math.pi) - math.pi
    return r


def resid(x):
    X = np.vstack([np.zeros(3), x.reshape(-1, 3)])
    out = []
    for k in range(1, len(X)):
        out.append(wrap(rel(X[k - 1], X[k])) / SO)
    for i, j, Z, _ in edges:
        out.append(wrap(vec(np.linalg.inv(mat(Z)) @ mat(rel(X[i], X[j])))) / SL)
    return np.concatenate(out)


sol = least_squares(resid, T[1:].ravel(), loss='cauchy', f_scale=3.0)
X = np.vstack([np.zeros(3), sol.x.reshape(-1, 3)])
r_loop = resid(sol.x)[3 * (len(X) - 1) :].reshape(-1, 3) * SL if edges else np.zeros((0, 3))
inl = (np.abs(r_loop[:, 2]) < math.radians(1.0)) & (np.hypot(r_loop[:, 0], r_loop[:, 1]) < 0.15) if edges else []
print(
    f'graph: {int(np.sum(inl))}/{len(edges)} loop edges agree (< 1 deg, < 15 cm); '
    f'heading correction {math.degrees(X[:, 2].min()):+.1f} .. {math.degrees(X[:, 2].max()):+.1f} deg'
)

# ---------------------------------------------------------------- 6. corrected trajectory
th_u = np.unwrap(X[:, 2])


def corr_at(t):
    return np.column_stack([np.interp(t, sub_tc, X[:, 0]), np.interp(t, sub_tc, X[:, 1]), np.interp(t, sub_tc, th_u)])


C = corr_at(tt)
Rz = Rot.from_euler('z', C[:, 2]).as_matrix()
pl = pos @ L.T
pl2 = np.einsum('nij,nj->ni', Rz, pl) + np.column_stack([C[:, 0], C[:, 1], np.zeros(len(C))])
R2 = L.T @ Rz @ L @ rot.as_matrix()  # leveled correction, back in the input frame
p2 = pl2 @ L
with open(os.path.join(OUT, 'trajectory.tum'), 'w') as f:
    for t, p, q in zip(tt, p2, Rot.from_matrix(R2).as_quat()):
        f.write(f'{t:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {q[0]:.9f} {q[1]:.9f} {q[2]:.9f} {q[3]:.9f}\n')

# ---------------------------------------------------------------- plans, report
loom.stage('report')
Cs = corr_at(scan_t)
after = np.vstack([apply(Cs[i], scan_xy[i]) for i in range(len(scan_xy)) if len(scan_xy[i])])
before = np.vstack([x for x in scan_xy if len(x)])
occ_b, occ_a = int(raster(before).sum()), int(raster(after).sum())


def plan(xy, path, title):
    img = np.full((GH, GW, 3), 255, np.uint8)
    cnt = raster(xy, None)
    img[cnt >= 3] = (90, 90, 90)
    ij = np.floor((path - LO) / RES).astype(int)
    for a, b in zip(ij[:-1], ij[1:]):
        cv2.line(img, tuple(map(int, a)), tuple(map(int, b)), (230, 120, 0), 1)
    img = img[::-1].copy()  # y up
    cv2.putText(img, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return img


path_after = pl2[:, :2]
pb = plan(before, sensor, f'before: {occ_b:,} wall cells')
pa = plan(after, path_after, f'after: {occ_a:,} wall cells')
cv2.imwrite(os.path.join(OUT, 'plan_before.png'), pb)
cv2.imwrite(os.path.join(OUT, 'plan_after.png'), pa)
cv2.imwrite(os.path.join(OUT, 'plan.png'), np.hstack([pb, np.zeros((GH, 8, 3), np.uint8), pa]))
rep = {
    'topic': TOPIC,
    'up': up.tolist(),
    'band_m': list(map(float, BAND)),
    'submaps': len(subs),
    'placement_scores': [round(s, 3) for s in place_score],
    'correction': [{'t': float(t), 'x': float(x[0]), 'y': float(x[1]), 'heading_deg': math.degrees(x[2])} for t, x in zip(sub_tc, X)],
    'loop_edges': len(edges),
    'loop_edges_agree': int(np.sum(inl)),
    'wall_cells_before': occ_b,
    'wall_cells_after': occ_a,
    'summary': 'plan.png',
}
json.dump(rep, open(os.path.join(OUT, 'report.json'), 'w'), indent=1)
json.dump({'wall_cells_before': occ_b, 'wall_cells_after': occ_a, 'loop_edges': len(edges)}, open(os.path.join(OUT, 'summary.json'), 'w'))
loom.metric('wall_cells_ratio', round(occ_a / max(occ_b, 1), 3))
loom.metric('loop_edges', len(edges))
loom.metric('heading_correction_deg_max', round(float(np.degrees(np.abs(X[:, 2]).max())), 2))
print(f'wall cells {occ_b:,} -> {occ_a:,} ({occ_a / max(occ_b, 1):.0%}); plans in {OUT}')
