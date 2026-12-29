// Walking on a mesh: a person who stands on its floors and is stopped by its walls; and where a ray meets it. Only the maths,
// without the engine or the page, so that node can test it (walk.test.mjs). y is up. Both sides of a triangle count.

const LEAF = 4;
/// steeper than about 50 degrees is a wall and not a floor
const GENTLE = 0.64;

/// The triangles of a mesh, in a tree of boxes that finds those near a place quickly.
export class Solid {
  /// parts: [{ xyz, index }] with three numbers per corner and three corners per triangle, all in the same frame
  constructor(parts) {
    const all = new Float32Array(parts.reduce((n, p) => n + p.index.length * 3, 0));
    let n = 0;
    for (const { xyz, index } of parts) {
      for (let i = 0; i + 2 < index.length; i += 3) {
        for (let c = 0; c < 3; c++) for (let k = 0; k < 3; k++) all[n + c * 3 + k] = xyz[index[i + c] * 3 + k];
        if (area(all, n) > 0) n += 9; // also leaves out what is not a number
      }
    }
    this.count = n / 9;
    this.#build(all);
  }

  #build(all) {
    const count = this.count;
    const order = Uint32Array.from({ length: count }, (_, i) => i);
    const mid = new Float32Array(count * 3);
    for (let i = 0; i < count; i++) for (let k = 0; k < 3; k++) mid[i * 3 + k] = (all[i * 9 + k] + all[i * 9 + 3 + k] + all[i * 9 + 6 + k]) / 3;
    const boxes = new Float32Array(Math.max(1, count * 2) * 6);
    // of a box: its first triangle and how many, or its first child (the second follows) and 0
    const first = new Uint32Array(boxes.length / 6);
    const size = new Uint32Array(first.length);
    size[0] = count;
    let used = 1;
    const todo = count ? [0] : [];
    while (todo.length) {
      const b = todo.pop();
      const [from, to] = [first[b], first[b] + size[b]];
      const box = [Infinity, Infinity, Infinity, -Infinity, -Infinity, -Infinity];
      const low = [Infinity, Infinity, Infinity];
      const high = [-Infinity, -Infinity, -Infinity];
      const sum = [0, 0, 0];
      for (let i = from; i < to; i++) {
        const t = order[i];
        for (let k = 0; k < 3; k++) {
          for (let c = k; c < 9; c += 3) {
            const v = all[t * 9 + c];
            if (v < box[k]) box[k] = v;
            if (v > box[k + 3]) box[k + 3] = v;
          }
          const m = mid[t * 3 + k];
          if (m < low[k]) low[k] = m;
          if (m > high[k]) high[k] = m;
          sum[k] += m;
        }
      }
      boxes.set(box, b * 6);
      if (to - from <= LEAF) continue;
      const wide = [0, 1, 2].map((k) => high[k] - low[k]);
      const k = wide.indexOf(Math.max(...wide));
      const cut = sum[k] / (to - from);
      let at = from;
      for (let i = from; i < to; i++) {
        if (mid[order[i] * 3 + k] < cut) {
          [order[i], order[at]] = [order[at], order[i]];
          at++;
        }
      }
      if (at === from || at === to) at = (from + to) >> 1; // all in one place
      first[used] = from;
      size[used] = at - from;
      first[used + 1] = at;
      size[used + 1] = to - at;
      first[b] = used;
      size[b] = 0;
      todo.push(used, used + 1);
      used += 2;
    }
    this.xyz = new Float32Array(count * 9);
    for (let i = 0; i < count; i++) this.xyz.set(all.subarray(order[i] * 9, order[i] * 9 + 9), i * 9);
    this.boxes = boxes.slice(0, used * 6);
    this.first = first.slice(0, used);
    this.size = size.slice(0, used);
  }

  /// Where the triangles whose own box touches this one start in xyz.
  near(x0, y0, z0, x1, y1, z1) {
    const { boxes, first, size, xyz: t } = this;
    const out = [];
    const todo = this.count ? [0] : [];
    while (todo.length) {
      const b = todo.pop();
      const o = b * 6;
      if (boxes[o] > x1 || boxes[o + 3] < x0 || boxes[o + 1] > y1 || boxes[o + 4] < y0 || boxes[o + 2] > z1 || boxes[o + 5] < z0) continue;
      if (!size[b]) {
        todo.push(first[b], first[b] + 1);
        continue;
      }
      for (let i = first[b] * 9, end = i + size[b] * 9; i < end; i += 9) {
        if (Math.min(t[i], t[i + 3], t[i + 6]) <= x1 && Math.max(t[i], t[i + 3], t[i + 6]) >= x0
          && Math.min(t[i + 1], t[i + 4], t[i + 7]) <= y1 && Math.max(t[i + 1], t[i + 4], t[i + 7]) >= y0
          && Math.min(t[i + 2], t[i + 5], t[i + 8]) <= z1 && Math.max(t[i + 2], t[i + 5], t[i + 8]) >= z0) out.push(i);
      }
    }
    return out;
  }

  /// The first place where a ray from o along d (of any length) meets a triangle, from either side: { t, point }, or null.
  ray(o, d) {
    const { boxes, first, size, xyz } = this;
    let best = Infinity;
    /// how far along the ray a box begins; Infinity when the ray misses it or something nearer was hit
    const enter = (b) => {
      let [from, to] = [0, best];
      for (let k = 0; k < 3; k++) {
        const [low, high] = [boxes[b * 6 + k], boxes[b * 6 + k + 3]];
        if (d[k] === 0) {
          if (o[k] < low || o[k] > high) return Infinity;
          continue;
        }
        const [p, q] = [(low - o[k]) / d[k], (high - o[k]) / d[k]];
        from = Math.max(from, Math.min(p, q));
        to = Math.min(to, Math.max(p, q));
      }
      return from <= to * (1 + 1e-6) + 1e-12 ? from : Infinity;
    };
    const todo = this.count ? [0] : [];
    while (todo.length) {
      const b = todo.pop();
      if (enter(b) === Infinity) continue;
      if (!size[b]) {
        const [p, q] = [first[b], first[b] + 1];
        todo.push(...(enter(p) < enter(q) ? [q, p] : [p, q])); // the nearer one is looked at first
        continue;
      }
      for (let i = first[b] * 9, end = i + size[b] * 9; i < end; i += 9) best = Math.min(best, meet(xyz, i, o, d));
    }
    return best < Infinity ? { t: best, point: o.map((v, k) => v + d[k] * best) } : null;
  }
}

/// The direction a triangle faces, as long as twice its area.
function facing(t, i) {
  const [ax, ay, az] = [t[i + 3] - t[i], t[i + 4] - t[i + 1], t[i + 5] - t[i + 2]];
  const [bx, by, bz] = [t[i + 6] - t[i], t[i + 7] - t[i + 1], t[i + 8] - t[i + 2]];
  return [ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx];
}
const area = (t, i) => Math.hypot(...facing(t, i));

/// How many times d it is from o to triangle i (Möller and Trumbore); Infinity when the ray misses it.
function meet(t, i, o, d) {
  const [ex, ey, ez] = [t[i + 3] - t[i], t[i + 4] - t[i + 1], t[i + 5] - t[i + 2]];
  const [fx, fy, fz] = [t[i + 6] - t[i], t[i + 7] - t[i + 1], t[i + 8] - t[i + 2]];
  const [px, py, pz] = [d[1] * fz - d[2] * fy, d[2] * fx - d[0] * fz, d[0] * fy - d[1] * fx];
  const det = ex * px + ey * py + ez * pz;
  if (det === 0) return Infinity;
  const [sx, sy, sz] = [o[0] - t[i], o[1] - t[i + 1], o[2] - t[i + 2]];
  const u = (sx * px + sy * py + sz * pz) / det;
  const [qx, qy, qz] = [sy * ez - sz * ey, sz * ex - sx * ez, sx * ey - sy * ex];
  const v = (d[0] * qx + d[1] * qy + d[2] * qz) / det;
  const far = (fx * qx + fy * qy + fz * qz) / det;
  // a hair wider, so that nothing slips through between two triangles
  return u >= -1e-9 && v >= -1e-9 && u + v <= 1 + 1e-9 && far > 0 ? far : Infinity;
}

function inside(t, i, n, x, y, z) {
  for (let c = 0; c < 9; c += 3) {
    const [a, b] = [i + c, i + ((c + 3) % 9)];
    const [ex, ey, ez] = [t[b] - t[a], t[b + 1] - t[a + 1], t[b + 2] - t[a + 2]];
    const [px, py, pz] = [x - t[a], y - t[a + 1], z - t[a + 2]];
    if (n[0] * (ey * pz - ez * py) + n[1] * (ez * px - ex * pz) + n[2] * (ex * py - ey * px) < 0) return false;
  }
  return true;
}

/// Where a ball that comes down at x, z touches triangle i first: the height of its middle and of the place it touches.
function touch(t, i, x, z, r) {
  let best = null;
  const take = (y, at) => { if (!best || y > best.y) best = { y, at }; };
  const n = facing(t, i);
  const long = Math.hypot(...n) * (n[1] < 0 ? -1 : 1);
  const [nx, ny, nz] = [n[0] / long, n[1] / long, n[2] / long];
  if (ny > 1e-6) {
    const y = (nx * (t[i] - x) + ny * t[i + 1] + nz * (t[i + 2] - z) + r) / ny;
    if (inside(t, i, n, x - nx * r, y - ny * r, z - nz * r)) take(y, y - ny * r);
  }
  for (let c = 0; c < 9; c += 3) {
    const [a, b] = [i + c, i + ((c + 3) % 9)];
    const [hx, hz] = [x - t[a], z - t[a + 2]];
    const hh = hx * hx + hz * hz;
    if (hh <= r * r) take(t[a + 1] + Math.sqrt(r * r - hh), t[a + 1]);
    const [ex, ey, ez] = [t[b] - t[a], t[b + 1] - t[a + 1], t[b + 2] - t[a + 2]];
    const flat = ex * ex + ez * ez;
    const ee = flat + ey * ey;
    if (flat < ee * 1e-9) continue; // upright: its ends are enough
    // the height u above corner a where the distance to the edge is r: q u^2 - 2 p u + s = 0
    const k = hx * ex + hz * ez;
    const [q, p, s] = [flat / ee, (k * ey) / ee, hh - (k * k) / ee - r * r];
    const root = p * p - q * s;
    if (root < 0) continue;
    const u = (p + Math.sqrt(root)) / q;
    const part = (k + u * ey) / ee;
    if (part >= 0 && part <= 1) take(t[a + 1] + u, t[a + 1] + part * ey);
  }
  return best && { ...best, ny, nx, nz };
}

/// The shortest way from triangle i to the upright line at x, z from y0 to y1: [across x, up, across z].
function away(t, i, x, y0, y1, z) {
  let best = null;
  let least = Infinity;
  const take = (dx, dy, dz) => {
    const d = dx * dx + dy * dy + dz * dz;
    if (d < least) [least, best] = [d, [dx, dy, dz]];
  };
  const n = facing(t, i);
  const nn = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
  const above = (y) => n[0] * (x - t[i]) + n[1] * (y - t[i + 1]) + n[2] * (z - t[i + 2]);
  const [low, high] = [above(y0), above(y1)];
  if (low * high < 0) {
    const y = y0 + ((y1 - y0) * low) / (low - high);
    if (inside(t, i, n, x, y, z)) return [0, 0, 0]; // the line goes through
  }
  for (const [y, s] of [[y0, low / nn], [y1, high / nn]]) {
    if (inside(t, i, n, x - n[0] * s, y - n[1] * s, z - n[2] * s)) take(n[0] * s, n[1] * s, n[2] * s);
  }
  for (let c = 0; c < 9; c += 3) {
    const [a, b] = [i + c, i + ((c + 3) % 9)];
    const [ex, ey, ez] = [t[b] - t[a], t[b + 1] - t[a + 1], t[b + 2] - t[a + 2]];
    const [px, pz] = [x - t[a], z - t[a + 2]];
    const [flat, ee] = [ex * ex + ez * ez, ex * ex + ey * ey + ez * ez];
    const clamp = (v) => Math.min(1, Math.max(0, v));
    // the nearest place on the edge for an endless line, then for the nearest end of the real one
    let s = flat > ee * 1e-9 ? clamp((px * ex + pz * ez) / flat) : 0;
    let y = Math.min(y1, Math.max(y0, t[a + 1] + s * ey));
    s = clamp((px * ex + (y - t[a + 1]) * ey + pz * ez) / ee);
    y = Math.min(y1, Math.max(y0, t[a + 1] + s * ey));
    take(px - s * ex, y - t[a + 1] - s * ey, pz - s * ez);
  }
  return best;
}

/// A person in metres; `size` makes the person larger in scenes that are not in metres.
export const PERSON = { eye: 1.6, tall: 1.75, radius: 0.25, step: 0.3 };
const GRAVITY = 9.81;
const FASTEST = 15; // falling, m/s
const JUMP = 3; // m/s: about half a metre high
const WALK = 1.8;
const RUN = 4.5;
const TICK = 1 / 120;
/// falling this far without a floor below is a hole
const HOLE = 3;
/// a floor further down than this does not count
const DEEP = 10;

export class Walker {
  constructor(solid, size = 1) {
    Object.assign(this, { solid, size, x: 0, y: 0, z: 0, vx: 0, vy: 0, vz: 0, ground: false, eye: 0, falls: 0 });
    this.base = 0; // the last height with a floor, for how far a steep place may be climbed
    this.slid = 0;
    this.trail = []; // the last firm places
    this.rest = 0; // time not used yet
  }

  /// What a person at this place touches first when coming down: y is the height of the feet. Things higher than a step do
  /// not count, they are walls.
  floor(x, y, z, deep = PERSON.step * this.size, r = PERSON.radius * this.size) {
    const t = this.solid.xyz;
    const top = y + PERSON.step * this.size;
    const same = 0.002 * this.size;
    let best = null;
    for (const i of this.solid.near(x - r, y - deep - r, z - r, x + r, top, z + r)) {
      const c = touch(t, i, x, z, r);
      if (!c || c.at > top || c.y - r < y - deep) continue;
      const gentle = c.ny >= GENTLE;
      const up = c.y - r;
      // where a floor and a wall meet, the floor carries
      if (!best || up > best.y + same || (up > best.y - same && gentle && !best.gentle)) best = { y: up, at: c.at, gentle, nx: c.nx, nz: c.nz };
    }
    return best;
  }

  /// Moves a body out of the walls. Gives where it ends and how deep it still is in something.
  #free(x, y, z, push = true) {
    const m = this.size;
    const r = PERSON.radius * m;
    const [y0, y1] = [y + PERSON.step * m + r, y + PERSON.tall * m - r];
    const list = this.solid.near(x - 2 * r, y0 - r, z - 2 * r, x + 2 * r, y1 + r, z + 2 * r);
    let [deep, nx, nz] = [0, 0, 0];
    for (let round = 0; round < 6; round++) {
      deep = 0;
      let [mx, mz] = [0, 0];
      for (const i of list) {
        const [dx, dy, dz] = away(this.solid.xyz, i, x, y0, y1, z);
        const d = r - Math.hypot(dx, dy, dz);
        if (d <= deep) continue;
        deep = d;
        const flat = Math.hypot(dx, dz);
        // sideways only: up and down belong to floor() and gravity
        const go = flat > r * 1e-4 ? (Math.sqrt(r * r - dy * dy) - flat) / flat : 0;
        [mx, mz] = [dx * go, dz * go];
      }
      if (!push || deep < r * 1e-4 || (!mx && !mz)) break;
      x += mx;
      z += mz;
      const long = Math.hypot(mx, mz);
      [nx, nz] = [mx / long, mz / long];
    }
    return { x, z, deep, nx, nz };
  }

  #deep(x, y, z) {
    return this.#free(x, y, z, false).deep;
  }

  /// One small step sideways; false when something is in the way, and then `wall` is the direction away from it.
  #go(dx, dz) {
    const m = this.size;
    const slack = 0.002 * m;
    const had = this.#deep(this.x, this.y, this.z);
    const to = this.#free(this.x + dx, this.y, this.z + dz);
    this.wall = [to.nx, to.nz];
    // a gap too narrow for the body, or a jump to the other side of something
    if (to.deep > had + slack || (had <= slack && Math.hypot(to.x - this.x, to.z - this.z) > PERSON.radius * m)) return false;
    let y = this.y;
    if (this.ground) {
      const f = this.floor(to.x, this.y, to.z);
      if (f) {
        // over something steep one gets as high as a step above the last floor, not further
        if (f.y > this.y && (f.gentle ? f.at : f.y) > this.base + PERSON.step * m) {
          const long = Math.hypot(f.nx, f.nz) || 1;
          this.wall = [f.nx / long, f.nz / long];
          return false;
        }
        if (f.y > this.y && this.#deep(to.x, f.y, to.z) > Math.max(had, to.deep) + slack) return false; // no room for the head
        y = f.y;
        if (f.gentle) this.base = y;
      } else this.#leave();
    }
    [this.x, this.y, this.z] = [to.x, y, to.z];
    return true;
  }

  #leave() {
    this.ground = false;
    this.vy = 0;
  }

  /// Puts the person on the first floor below this height of the feet, there or close by. false: there is none.
  land(x, y, z, deep = HOLE * this.size) {
    const m = this.size;
    for (const ring of [0, 0.3, 0.6, 0.9]) {
      for (let k = 0; k < (ring ? 8 : 1); k++) {
        const [px, pz] = [x + ring * m * Math.cos((k * Math.PI) / 4), z + ring * m * Math.sin((k * Math.PI) / 4)];
        const f = this.floor(px, y, pz, deep);
        if (!f?.gentle || this.#deep(px, f.y, pz) > 0.02 * m) continue;
        this.#stand(px, f.y, pz);
        return true;
      }
    }
    return false;
  }

  #stand(x, y, z) {
    Object.assign(this, { x, y, z, base: y, ground: true, vx: 0, vy: 0, vz: 0, slid: 0, rest: 0, eye: y + PERSON.eye * this.size });
    this.trail = [[x, y, z]];
  }

  /// Another mesh or another size of the person, at the same place if there is a floor. false: nowhere to stand here.
  change(solid, size) {
    const [x, y, z] = [this.x, this.y, this.z];
    const old = this.size;
    const eye = this.eye;
    Object.assign(this, { solid, size });
    // the same floor can be a little higher or lower; then from the eyes down
    const ok = this.land(x, y, z, size) || this.land(x, y + (PERSON.eye - PERSON.step) * size, z);
    if (ok && old === size) this.eye = eye; // glides to the new height
    return ok;
  }

  /// `side` and `ahead` from -1 to 1, `yaw` in degrees as the camera turns. Gives what happened: moved, fell.
  move(dt, { side = 0, ahead = 0, yaw = 0, run = false, jump = false }) {
    const before = [this.x, this.y, this.z, this.eye];
    let fell = false;
    if (jump && this.ground) {
      this.ground = false;
      this.vy = JUMP * this.size;
    }
    const speed = ((run ? RUN : WALK) * this.size) / Math.max(1, Math.hypot(side, ahead));
    const a = (yaw * Math.PI) / 180;
    const want = [(side * Math.cos(a) - ahead * Math.sin(a)) * speed, (-side * Math.sin(a) - ahead * Math.cos(a)) * speed];
    const idle = !side && !ahead && !this.vx && !this.vz && this.ground;
    this.rest = Math.min(this.rest + dt, 0.25); // a page that hangs does not jump ahead
    while (this.rest >= TICK && !fell) {
      this.rest -= TICK;
      if (!idle) fell = this.#tick(want);
      const eye = this.y + PERSON.eye * this.size;
      this.eye += (eye - this.eye) * (this.ground ? 0.12 : 0.5);
      if (Math.abs(eye - this.eye) < 1e-3 * this.size) this.eye = eye;
    }
    return { moved: [this.x, this.y, this.z, this.eye].some((v, i) => v !== before[i]), fell };
  }

  #tick(want) {
    const m = this.size;
    const grip = this.ground ? 0.12 : 0.02;
    this.vx += (want[0] - this.vx) * grip;
    this.vz += (want[1] - this.vz) * grip;
    if (Math.hypot(this.vx, this.vz) < 0.01 * m && !want[0] && !want[1]) this.vx = this.vz = 0;

    if (!this.ground) {
      this.vy = Math.max(this.vy - GRAVITY * m * TICK, -FASTEST * m);
      const y = this.y + this.vy * TICK;
      // the head against a ceiling
      if (this.vy > 0 && this.#deep(this.x, y, this.z) > this.#deep(this.x, this.y, this.z) + 1e-6 * m) this.vy = 0;
      else this.y = y;
      this.base = Math.min(this.base, this.y);
    }

    let [dx, dz] = [this.vx * TICK, this.vz * TICK];
    for (let again = 0; again < 3 && (dx || dz); again++) {
      if (this.#go(dx, dz)) break;
      // along what is in the way
      const into = dx * this.wall[0] + dz * this.wall[1];
      if (into >= 0) break;
      dx -= this.wall[0] * into * 1.001;
      dz -= this.wall[1] * into * 1.001;
    }

    if (!this.ground && this.vy <= 0) {
      const f = this.floor(this.x, this.y, this.z, 0);
      if (f) this.#touchDown(f);
      else if (this.#lost()) return true;
    }
    if (this.ground) {
      this.slid = 0;
      const [x, y, z] = this.trail.at(-1) ?? [Infinity, 0, 0];
      if (this.base === this.y && Math.hypot(this.x - x, this.y - y, this.z - z) > 0.4 * m) {
        this.trail.push([this.x, this.y, this.z]);
        if (this.trail.length > 3) this.trail.shift();
      }
    }
    return false;
  }

  #touchDown(f) {
    const m = this.size;
    this.y = f.y;
    this.vy = 0;
    // too steep to stand on: slide down, but not forever in a place without a way out
    if (!f.gentle && f.y > this.base + PERSON.step * m && this.slid < 1) {
      this.slid += TICK;
      const long = Math.hypot(f.nx, f.nz) || 1;
      this.vx = (f.nx / long) * 2 * m;
      this.vz = (f.nz / long) * 2 * m;
      return;
    }
    this.ground = true;
    this.base = f.y;
  }

  /// Fell through a hole: back to a firm place a little before it.
  #lost() {
    const m = this.size;
    const last = this.trail.at(-1);
    if (!last) return false;
    const down = last[1] - this.y;
    if (down < HOLE * m || (down < DEEP * m && this.floor(this.x, this.y, this.z, DEEP * m - down))) return false;
    this.falls++;
    this.#stand(...this.trail[0]);
    return true;
  }
}

const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];

/// How high above the floor of the mesh the pictures were taken, in the middle; null without a floor below any.
export function height(solid, eyes) {
  const w = new Walker(solid);
  const up = eyes.map(([x, y, z]) => [y, w.floor(x, y - PERSON.step, z, Infinity, 0)]).filter(([, f]) => f).map(([y, f]) => y - f.y);
  return up.length ? middle(up) : null;
}

/// The size of the person for pictures taken this high: 1 when that can be metres, else as if held at the eyes.
export const personSize = (up) => (up === null || (up > 0.7 && up < 2.5) ? 1 : Math.max(up, 1e-4) / PERSON.eye);

/// Starts below one of these places, the first that is about as high as most (`up`), else any. Gives its number, or -1.
export function begin(walker, eyes, up) {
  for (const least of up === null ? [0] : [up * 0.6, 0]) {
    for (const [i, [x, y, z]] of eyes.entries()) {
      if (walker.land(x, y - PERSON.step * walker.size, z, Infinity) && y - walker.y >= least) return i;
    }
  }
  return -1;
}
