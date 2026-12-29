// Tests of walk.js: node --test app/gui/viewer/walk.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PERSON, Solid, Walker, begin, height, personSize } from './walk.js';

/// Four corners in order as two triangles; `flip` turns them around.
const quad = (a, b, c, d, flip = false) => ({ xyz: [...a, ...b, ...c, ...d], index: flip ? [0, 2, 1, 0, 3, 2] : [0, 1, 2, 0, 2, 3] });
const floor = (x0, z0, x1, z1, y = 0, flip = false) => quad([x0, y, z0], [x0, y, z1], [x1, y, z1], [x1, y, z0], flip);
/// upright, across the way along -z
const wall = (z, y0 = 0, y1 = 3, x0 = -10, x1 = 10, flip = false) => quad([x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z], flip);
const block = (x0, z0, x1, z1, y) => [
  floor(x0, z0, x1, z1, y), wall(z0, 0, y, x0, x1), wall(z1, 0, y, x0, x1),
  quad([x0, 0, z0], [x0, 0, z1], [x0, y, z1], [x0, y, z0]), quad([x1, 0, z0], [x1, 0, z1], [x1, y, z1], [x1, y, z0]),
];
const ground = floor(-10, -10, 10, 10);

function person(parts, x = 0, y = 0.5, z = 0, size = 1) {
  const w = new Walker(new Solid(parts), size);
  assert.ok(w.land(x, y, z), 'there is a floor');
  return w;
}
/// Walks for some seconds at a frame rate. ahead is towards -z.
function go(w, seconds, how = {}, rate = 60) {
  let fell = 0;
  for (let i = 0; i < Math.round(seconds * rate); i++) fell += w.move(1 / rate, { ahead: 1, ...how }).fell;
  return fell;
}
const near = (a, b, by = 0.02) => assert.ok(Math.abs(a - b) <= by, `${a} is not about ${b}`);

test('flat floor, both ways round, at any frame rate', () => {
  for (const flip of [false, true]) {
    for (const rate of [5, 30, 60, 144]) {
      const w = person([floor(-10, -10, 10, 10, 0, flip)]);
      go(w, 2, {}, rate);
      near(w.y, 0, 1e-6);
      near(w.eye, PERSON.eye, 1e-6);
      near(w.z, -3.6, 0.2);
      near(w.x, 0, 1e-6);
      go(w, 1, { ahead: 0 }, rate);
      assert.equal(w.move(0.1, {}).moved, false, 'standing still draws nothing');
    }
  }
});

test('directions follow the camera', () => {
  for (const [yaw, how, x, z] of [[0, {}, 0, -1], [90, {}, -1, 0], [0, { ahead: 0, side: 1 }, 1, 0], [90, { ahead: 0, side: 1 }, 0, -1]]) {
    const w = person([ground]);
    go(w, 1, { yaw, ...how });
    const far = Math.hypot(w.x, w.z);
    near(w.x / far, x, 1e-3);
    near(w.z / far, z, 1e-3);
  }
});

test('a wall stops, and one slides along it', () => {
  for (const flip of [false, true]) {
    const w = person([ground, wall(-2, 0, 3, -10, 10, flip)]);
    go(w, 3, { run: true });
    near(w.z, -2 + PERSON.radius);
    near(w.x, 0, 1e-3);
    go(w, 2, { yaw: 45 });
    near(w.z, -2 + PERSON.radius);
    assert.ok(w.x < -1.5, `slid to ${w.x}`);
  }
  // into a corner
  const w = person([ground, wall(-2), quad([-1, 0, -5], [-1, 0, 5], [-1, 3, 5], [-1, 3, -5])]);
  go(w, 4, { yaw: 45, run: true });
  near(w.x, -1 + PERSON.radius);
  near(w.z, -2 + PERSON.radius);
});

test('nobody gets through a thin wall, however slow the page', () => {
  for (const rate of [2, 5, 10, 60]) {
    for (const yaw of [0, 20, 60, 85]) {
      for (const size of [0.1, 1, 8]) {
        const parts = [floor(-400, -400, 400, 400), wall(-2 * size, 0, 3 * size, -400, 400)];
        const w = person(parts, 0, 0.5 * size, 0, size);
        go(w, 6, { yaw, run: true, jump: true }, rate);
        assert.ok(w.z > -2 * size, `rate ${rate}, yaw ${yaw}, size ${size}: ${w.z}`);
      }
    }
  }
});

test('steps up to 0.3 m, not a table', () => {
  let w = person([ground, ...block(-2, -4, 2, -2, 0.28)]);
  go(w, 1.8);
  near(w.y, 0.28, 1e-3);
  go(w, 2);
  near(w.y, 0, 1e-3); // and down again
  for (const high of [0.36, 0.45, 0.75, 1.5]) {
    w = person([ground, ...block(-2, -4, 2, -2, high)]);
    go(w, 4, { run: true });
    assert.ok(w.z > -2 && w.y < 0.3, `${high}: ${w.z}, ${w.y}`); // the side may carry a little, the top is not reached
  }
  // stairs
  const stairs = Array.from({ length: 10 }, (_, i) => block(-2, -20, 2, -1 - i * 0.3, (i + 1) * 0.18)).flat();
  w = person([ground, ...stairs]);
  go(w, 4);
  near(w.y, 1.8, 1e-3);
  // onto a block with a jump
  w = person([ground, ...block(-2, -4, 2, -2, 0.45)]);
  go(w, 1.6, { jump: true });
  assert.ok(w.z < -2 && w.y > 0.44, `${w.z}, ${w.y}`);
});

test('slopes: up a ramp, not up a steep one, however it is cut', () => {
  const ramp = (deg, cuts) => {
    const rise = Math.tan((deg * Math.PI) / 180);
    return Array.from({ length: cuts }, (_, i) => {
      const [a, b] = [(i * 4) / cuts, ((i + 1) * 4) / cuts];
      return quad([-5, a * rise, -1 - a], [5, a * rise, -1 - a], [5, b * rise, -1 - b], [-5, b * rise, -1 - b]);
    });
  };
  for (const cuts of [1, 7, 40]) {
    let w = person([ground, ...ramp(35, cuts)]);
    go(w, 2);
    assert.ok(w.y > 1.5, `35 degrees, ${cuts} parts: ${w.y}`);
    const y = w.y;
    go(w, 1, { ahead: 0 });
    near(w.y, y, 0.15); // stays
    go(w, 3, { ahead: -1 });
    near(w.y, 0, 1e-3);
    w = person([ground, ...ramp(65, cuts)]);
    go(w, 4, { run: true });
    assert.ok(w.y < 0.35, `65 degrees, ${cuts} parts: ${w.y}`);
  }
});

test('a hole: the fall ends, is counted, and one stands before it', () => {
  const holed = [floor(-10, -3, 10, 10), floor(-10, -10, 10, -5)];
  const w = person(holed);
  assert.equal(go(w, 2.8), 1);
  assert.equal(w.falls, 1);
  near(w.y, 0, 1e-6);
  assert.ok(w.z > -3 && w.z < 0, `${w.z}`);
  assert.equal(go(w, 1, { ahead: 0 }), 0, 'and stays there');
  // a crack narrower than the body carries
  assert.equal(go(person([floor(-10, -3, 10, 10), floor(-10, -10, 10, -3.2)]), 3), 0);
  // a floor below is no hole, however slow the page
  for (const rate of [3, 60]) {
    const down = person([...holed, floor(-20, -20, 20, 20, -6)]);
    assert.equal(go(down, 4, {}, rate), 0);
    near(down.y, -6, 1e-3);
  }
});

test('a low ceiling stops the head, also in a jump', () => {
  const low = floor(-5, -5, 5, -2, 1.5);
  const w = person([ground, low]);
  go(w, 3);
  assert.ok(w.z > -2.01, `${w.z}`);
  const under = person([ground, floor(-5, -5, 5, 5, 1.9)]);
  let top = 0;
  for (let i = 0; i < 60; i++) {
    under.move(1 / 60, { jump: true });
    top = Math.max(top, under.y);
  }
  assert.ok(top > 0.05 && top < 0.16, `${top}`);
  near(under.x, 0, 1e-3);
});

test('another mesh at the same place', () => {
  const w = person([ground]);
  go(w, 1);
  const { x, z } = w;
  assert.ok(w.change(new Solid([floor(-10, -10, 10, 10, 0.15)]), 1), 'a floor a little higher');
  near(w.y, 0.15, 1e-6);
  assert.deepEqual([w.x, w.z], [x, z]);
  assert.ok(w.change(new Solid([floor(-10, -10, 10, 10, -0.4)]), 1), 'and lower');
  near(w.y, -0.4, 1e-6);
  assert.equal(w.change(new Solid([floor(5, 5, 10, 10)]), 1), false);
});

test('start and size from the places of the pictures', () => {
  const solid = new Solid([ground, floor(-1, -1, 1, 1, 0.9)]);
  const eyes = [[0, 1.5, 0], [50, 1.5, 0], [4, 1.6, 4], [5, 1.4, -4], [-5, 1.5, 0]];
  const up = height(solid, eyes);
  near(up, 1.5, 0.11);
  assert.equal(personSize(up), 1);
  near(personSize(0.16), 0.1, 1e-6);
  assert.equal(personSize(null), 1);
  const w = new Walker(solid);
  assert.equal(begin(w, eyes, up), 2, 'not on the table, not outside');
  near(w.y, 0, 1e-6);
  assert.equal(begin(w, [[50, 1, 0]], up), -1);
  assert.equal(height(solid, []), null);
});

test('empty and broken meshes', () => {
  for (const parts of [[], [{ xyz: [], index: [] }], [{ xyz: [NaN, 0, 0, 1, 0, 0, 0, 0, 1], index: [0, 1, 2] }], [{ xyz: [0, 0, 0], index: [0, 0, 0] }]]) {
    const s = new Solid(parts);
    assert.equal(s.count, 0);
    assert.equal(new Walker(s).land(0, 1, 0), false);
  }
});

test('500,000 triangles: built in a moment, walked on smoothly', () => {
  const side = 500;
  const xyz = new Float32Array((side + 1) ** 2 * 3);
  const index = new Uint32Array(side * side * 6);
  for (let i = 0, n = 0; i <= side; i++) for (let j = 0; j <= side; j++, n += 3) xyz.set([(j / side - 0.5) * 20, Math.sin(i * 0.9) * Math.cos(j * 0.7) * 0.02, (i / side - 0.5) * 20], n);
  for (let i = 0, n = 0; i < side; i++) for (let j = 0; j < side; j++, n += 6) {
    const a = i * (side + 1) + j;
    index.set([a, a + side + 1, a + 1, a + 1, a + side + 1, a + side + 2], n);
  }
  let t = performance.now();
  const solid = new Solid([{ xyz, index }, wall(-9)]);
  const built = performance.now() - t;
  const w = new Walker(solid);
  assert.ok(w.land(0, 1, 0));
  t = performance.now();
  go(w, 5, { run: true });
  const each = (performance.now() - t) / 300;
  console.log(`# ${solid.count} triangles: built in ${built.toFixed(0)} ms, ${each.toFixed(2)} ms per picture at 60 pictures/s`);
  near(w.z, -9 + PERSON.radius);
  assert.ok(built < 4000 && each < 8, 'much slower than expected');
});

test('a ray meets the nearest triangle, from both sides', () => {
  const s = new Solid([ground, wall(-2), wall(-5, 0, 3, -10, 10, true)]);
  const hit = s.ray([0, 1, 0], [0.5, 0, -1]); // not of length 1
  near(hit.t, 2, 1e-6);
  hit.point.forEach((v, k) => near(v, [1, 1, -2][k], 1e-6));
  near(s.ray([0, 1, -8], [0, 0, 1]).point[2], -5, 1e-6);
  near(s.ray([0, 1, -3], [0, 0, -1]).t, 2, 1e-6);
  near(s.ray([0.5, 1, 0.5], [0, -1, 0]).t, 1, 1e-6);
  assert.equal(s.ray([0, 1, 0], [0, 1, 0]), null, 'nothing above');
  assert.equal(s.ray([0, 4, 0], [0, 0, -1]), null, 'over the walls');
  assert.equal(new Solid([]).ray([0, 0, 0], [1, 0, 0]), null);
});

test('a ray through many triangles finds the same as trying each', () => {
  let seed = 1;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const parts = Array.from({ length: 2000 }, () => {
    const at = [random() * 10, random() * 10, random() * 10];
    return { xyz: [0, 1, 2].flatMap(() => at.map((v) => v + random())), index: [0, 1, 2] };
  });
  const s = new Solid(parts);
  const single = parts.map((p) => new Solid([p]));
  let met = 0;
  for (let i = 0; i < 100; i++) {
    const o = [random() * 10, random() * 10, random() * 10];
    const d = [random() - 0.5, random() - 0.5, random() - 0.5];
    const best = Math.min(...single.map((p) => p.ray(o, d)?.t ?? Infinity));
    const got = s.ray(o, d)?.t ?? Infinity;
    assert.ok(got === best || Math.abs(got - best) < 1e-9, `${got} is not ${best}`);
    if (best < Infinity) met++;
  }
  assert.ok(met > 30, `${met}`);
});
