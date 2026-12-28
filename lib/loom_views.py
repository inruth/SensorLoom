"""Viewpoints for a splat whose cameras are not known, found from the splat alone.

What 3DGS says about a scene is only right as seen from where its cameras were, so a good viewpoint is one like theirs.
Three kinds of places are tried, and those are taken from which most of the detail can be seen:

  inside   empty places with something in most directions, as in a room
  open     empty places above some ground, with things around them, as in a street or a garden
  around   a sphere around everything, looking at its middle, as for one object

From inside a room its furniture is seen too, from outside only the walls; of an object with several parts more is seen from
outside. A closed shell, such as a vase or an empty room, looks the same either way: it is taken as a room, and whoever calls
`find` can tell from the shares, which are then about equal.
y points down, as our splats stand; only `open` depends on it.
"""

import numpy as np
import torch

RAYS = 256  # directions in which a place looks to see how good it is
PLACES = 3000  # empty places that are looked at
TRY = 50, 200  # of these so many are taken to compare the kinds: places that look all around, and places on the sphere
NEAR = 0.9  # of what the most enclosed places have around them, a good place has at least this much
KINDS = ('inside', 'open', 'around')


def spread_rays(n, device):
    """n directions evenly over the sphere."""
    i = np.arange(n) + 0.5
    y, a = 1 - 2 * i / n, np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - y * y)
    return torch.tensor(np.stack([r * np.cos(a), y, r * np.sin(a)], 1), dtype=torch.float32, device=device)


def _sides(quats):
    w, x, y, z = torch.nn.functional.normalize(quats, dim=1).unbind(1)
    rows = [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]
    rows += [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]
    rows += [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]
    return torch.stack(rows, 1).view(-1, 3, 3)


class Space:
    """The middle of a splat as a grid: how much each cell hides of what is behind it (1: nearly all), and how many Gaussians are in it."""

    def __init__(self, means, quats, scales, opacity, cells=1e6):
        self.device = means.device
        size = scales.sort(1).values
        solid = opacity > 0.5
        if int(solid.sum()) < 10:
            raise SystemExit('the splat has almost nothing solid in it, so there is no surface to find')
        p = means[solid]
        # training makes small Gaussians near the cameras and large ones far away: the middle is where the small ones are,
        # and stray ones far off, or a wide background, hardly count
        wide = (size[solid, 1] * size[solid, 2]).sqrt().clamp_min(1e-12)
        weight = 1 / wide.clamp_min(wide.kthvalue(len(wide) // 4 + 1).values)  # a clump of tiny ones is not the middle
        self.middle = torch.stack([self._half(p[:, k], weight) for k in range(3)])
        away = (p - self.middle).norm(dim=1)
        self.radius = max(2 * float(self._half(away, weight)), 1e-6)
        near = p[away <= self.radius].cpu().numpy()
        lo, hi = np.percentile(near, 0.5, axis=0), np.percentile(near, 99.5, axis=0)
        pad = 0.05 * (hi - lo).max() + 1e-6
        lo, hi = lo - pad, hi + pad
        self.cell = float((np.prod(hi - lo) / cells) ** (1 / 3))
        self.shape = tuple(int(n) for n in np.ceil((hi - lo) / self.cell) + 1)
        self.lo = torch.tensor(lo, dtype=torch.float32, device=self.device)
        self.size = torch.tensor(self.shape, device=self.device)
        at, inside = self._flat((p - self.lo) / self.cell)
        self.detail = torch.bincount(at[inside], minlength=int(np.prod(self.shape))).float()
        self.hides = torch.zeros(int(np.prod(self.shape)), device=self.device)
        self._fill(means, quats, scales, opacity, size)

    @staticmethod
    def _half(v, weight):
        """Weighted median."""
        order = v.argsort()
        total = weight[order].double().cumsum(0)
        return v[order[int(torch.searchsorted(total, total[-1] / 2).clamp_max(len(v) - 1))]]

    def _flat(self, p):
        """Number of the cell of places given in cells, and whether they are in the grid."""
        c = p.round().long()
        inside = ((c >= 0) & (c < self.size)).all(-1)
        return ((c[..., 0] * self.shape[1] + c[..., 1]) * self.shape[2] + c[..., 2]).clamp(0, int(np.prod(self.shape)) - 1), inside

    def _fill(self, means, quats, scales, opacity, size):
        """Every Gaussian as random points of its own shape, which share out the area it covers."""
        reach = 3 * scales.max(1).values[:, None]
        hi = self.lo + self.cell * self.size
        ok = ((means + reach > self.lo) & (means - reach < hi)).all(1) & (opacity > 0.05)
        means, quats, scales, opacity, size = means[ok], quats[ok], scales[ok], opacity[ok], size[ok]
        points = (48 * (size[:, 1] / self.cell).clamp_max(20) * (size[:, 2] / self.cell).clamp_max(20)).ceil().clamp(1, 400).long()
        share = 2 * np.pi * size[:, 1] * size[:, 2] * opacity / points / self.cell**2
        make = torch.Generator(self.device).manual_seed(0)
        for part in torch.arange(len(means), device=self.device).split(1 << 17):
            for i in torch.repeat_interleave(part, points[part]).split(1 << 21):
                p = torch.randn(len(i), 3, 1, device=self.device, generator=make) * scales[i, :, None]
                at, inside = self._flat((means[i] + (_sides(quats[i]) @ p)[..., 0] - self.lo) / self.cell)
                self.hides.index_add_(0, at[inside], share[i][inside])

    def look(self, places, rays):
        """places n x 3 in cells, rays n x m x 3 or m x 3 -> n x m: the cell each ray ends in, -1 where it leaves the grid."""
        rays = rays.expand(len(places), *rays.shape[-2:])
        end = torch.full(rays.shape[:2], -1, device=self.device)
        passed, going = torch.zeros(rays.shape[:2], device=self.device), torch.ones(rays.shape[:2], dtype=torch.bool, device=self.device)
        far = places + 0.0
        # a place outside the grid first has to come to it
        start = int(max(0, ((far - self.size / 2).norm(dim=1) - self.size.float().norm() / 2).min())) + 1
        stop = int((far - self.size / 2).norm(dim=1).max() + self.size.float().norm() / 2) + 1
        for k in range(start, stop):
            at, inside = self._flat(places[:, None] + k * rays)
            passed += torch.where(inside, self.hides[at], 0.0)
            new = going & inside & (passed >= 1)
            end[new] = at[new]
            going &= ~new
            if k % 16 == 0 and not going.any():
                break
        return end


def _choose(space, ends, most):
    """Take the place that adds most, again and again: what was seen before counts half as much each time."""
    a, b, c = (int(n) for n in (torch.as_tensor(space.shape) + 3) // 4)
    n = int(np.prod(space.shape))
    cells = torch.arange(n, device=space.device)
    z, y, x = cells % space.shape[2] // 4, cells // space.shape[2] % space.shape[1] // 4, cells // (space.shape[1] * space.shape[2]) // 4
    block = (x * b + y) * c + z  # 4 x 4 x 4 cells: finer than that the few rays do not tell
    worth = torch.zeros(a * b * c + 1, device=space.device).index_add_(0, block, space.detail.sqrt())
    worth[-1] = 0
    seen = torch.where(ends >= 0, block[ends.clamp_min(0)], a * b * c)
    taken, first = [], None
    for _ in range(min(most, len(ends))):
        gain = worth[seen].sum(1)
        gain[taken] = -1
        best = int(gain.argmax())
        first = first or float(gain[best])
        if gain[best] <= 0.001 * first:
            break
        taken.append(best)
        worth[seen[best].unique()] *= 0.5
    return taken


def _faces(turn, device):
    """Six cameras that look in all directions, as rows of world -> camera rotations; y down."""
    a, b = np.cos(turn), np.sin(turn)
    x, z = np.array([a, 0, b]), np.array([-b, 0, a])
    y = np.array([0.0, 1, 0])
    looks = [(x, y, z), (-z, y, x), (-x, y, -z), (z, y, -x), (x, -z, y), (x, z, -y)]
    return torch.tensor(np.array(looks), dtype=torch.float32, device=device)


def _towards(places, middle):
    """World -> camera rotations of cameras that look at the middle."""
    z = torch.nn.functional.normalize(middle - places, dim=1)
    down = torch.tensor([0.0, 1.0, 0.0], device=places.device).expand_as(z)
    down = torch.where(z[:, 1:2].abs() > 0.99, torch.tensor([0.0, 0.0, 1.0], device=places.device), down)
    x = torch.nn.functional.normalize(torch.linalg.cross(down, z), dim=1)
    return torch.stack([x, torch.linalg.cross(z, x), z], 1)


def _rays(n, tan, device):
    """n x n rays of a square picture, camera coordinates."""
    g = (torch.arange(n, device=device) + 0.5) / n * 2 - 1
    v, u = torch.meshgrid(g * tan, g * tan, indexing='ij')
    return torch.nn.functional.normalize(torch.stack([u, v, torch.ones_like(u)], -1).view(-1, 3), dim=1)


def find(means, quats, scales, opacity, views=300, kind='auto', width=640):
    """-> [(world -> camera 4 x 4, K 3 x 3, W, H)], the kind that was taken, and {kind: share of the detail seen from it}."""
    space = Space(means, quats, scales, opacity)
    device, rays = space.device, spread_rays(RAYS, means.device)
    tried = {}

    def add(name, places, turns, tan):
        """places in cells, one rotation each."""
        ends, small = [], _rays(33, tan, device)  # odd: one ray goes through the middle, where a thin object is
        for p, R in zip(places.split(64), turns.split(64)):
            ends.append(space.look(p, small @ R))
        ends = torch.cat(ends)
        use = (ends >= 0).float().mean(1) > 0.1  # nothing but sky: only floaters could be seen there
        if name == 'around':  # a thin object fills little of any picture
            use = (ends >= 0).any(1)
        if not use.any():
            return
        mark = torch.zeros(len(space.hides), device=device)
        mark[ends[use][ends[use] >= 0]] = 1
        mark = torch.nn.functional.max_pool3d(mark.view(1, 1, *space.shape), 3, 1, 1).view(-1)  # a surface is some cells thick
        share = float((mark * space.detail).sum() / space.detail.sum())
        tried[name] = share, places[use], turns[use], tan

    if kind != 'around':
        from scipy.ndimage import distance_transform_edt, label

        hides = space.hides.view(space.shape).cpu().numpy()
        room = torch.from_numpy(distance_transform_edt(hides <= 0.5)).to(device)  # cells to the nearest solid one
        joined = torch.from_numpy(label(hides < 0.05)[0]).to(device)  # the number of the space it belongs to: walls part them
        empty = torch.nonzero((space.hides.view(space.shape) < 0.05) & (room > 2.5))
        empty = empty[torch.randperm(len(empty), generator=torch.Generator().manual_seed(0))[:PLACES].to(device)]
        if len(empty):
            places = empty.float()
            ends = torch.cat([space.look(p, rays) for p in places.split(256)])
            hit = (ends >= 0).float()
            closed, below = hit.mean(1), hit[:, rays[:, 1] > 0.7].mean(1)
            room, joined = room[tuple(empty.T)], joined[tuple(empty.T)]
            groups = {'inside': closed >= 0.7, 'open': (closed >= 0.4) & (closed < 0.7) & (below > 0.3)}
            for name, ok in groups.items():
                if ok.any():  # one space only: nobody walks through walls, and the parts of a hollow object are many small ones
                    ok &= joined == joined[ok].mode().values
                if kind not in ('auto', name) or ok.sum() < max(3, 0.01 * len(places)):
                    continue
                ok &= closed >= NEAR * closed[ok].quantile(0.95)
                ok &= room >= room[ok].quantile(0.25)  # not right in front of something
                at = torch.nonzero(ok)[:, 0]
                at = at[_choose(space, ends[at], max(TRY[0], views // 6))]
                turns = torch.cat([_faces(0.7 * i, device) for i in range(len(at))])
                add(name, places[at].repeat_interleave(6, 0), turns, 1.0)
    if kind in ('auto', 'around') or not tried:
        ball = (space.size - 1) / 2.0
        p = means[(opacity > 0.5) & ((means - space.middle).norm(dim=1) <= space.radius)]
        reach = float(((p - space.lo) / space.cell - ball).norm(dim=1).quantile(0.99)) * 1.06 if len(p) < 1 << 24 else float(ball.norm())
        places = ball - 2.5 * reach * spread_rays(max(TRY[1], views), device)
        add('around', places, _towards(places, ball), float(np.tan(np.arcsin(1 / 2.5))) * 1.15)
    if not tried:
        raise SystemExit('no place was found from which anything solid in the splat can be seen')
    # the first kind that sees about as much as the others; from all around, walls with holes in them hide too little to go by
    share = {k: v[0] for k, v in tried.items()}
    enough = lambda k: all(share[k] >= (0.9 if other == 'around' else 0.95) * s for other, s in share.items())
    name = next((k for k in KINDS if k in share and enough(k)), max(share, key=share.get))
    _, places, turns, tan = tried[name]
    if name == 'around':  # evenly, whatever their number
        pick = torch.linspace(0, len(places) - 1, min(views, len(places)), device=device).round().long()
        places, turns = places[pick], turns[pick]
    else:  # the best came first
        places, turns = places[:views], turns[:views]
    out, f = [], width / 2 / tan
    K = torch.tensor([[f, 0, width / 2], [0, f, width / 2], [0, 0, 1]], dtype=torch.float32, device=device)
    for p, R in zip(places * space.cell + space.lo, turns):
        V = torch.eye(4, device=device)
        V[:3, :3], V[:3, 3] = R, -R @ p
        out.append((V, K, width, width))
    return out, name, {k: round(v[0], 3) for k, v in tried.items()}
