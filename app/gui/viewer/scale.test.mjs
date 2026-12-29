// Tests of scale.js: node --test app/gui/viewer/scale.test.mjs
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Sizing, distance, fit, fromPage, inFront, length, toPage } from './scale.js';
import { Solid } from './walk.js';

const near = (a, b, by = 1e-9) => assert.ok(Math.abs(a - b) <= by, `${a} is not about ${b}`);
const line = (units, metres = null, z = 0) => ({ a: [0, 0, z], b: [units, 0, z], metres });

test('one known length gives the scale, several the best fit and how well they agree', () => {
  assert.deepEqual(fit([line(2, 5)]), { scale: 2.5, off: null });
  const same = fit([line(2, 5), line(4, 10), line(1, 2.5)]);
  near(same.scale, 2.5);
  near(same.off, 0, 1e-6);
  const { scale, off } = fit([line(10, 20), line(1, 2.2)]);
  near(scale, (200 + 2.2) / 101); // the long one counts more
  assert.ok(off > 0.5 && off < 5, `${off}`);
  assert.equal(fit([]), null);
  assert.equal(fit([line(0, 3)]), null);
});

test('units until a scale is known, then metres', () => {
  assert.deepEqual([length(1.23456, null), length(1.23456, 2), length(45.678, 1), length(456.78, 1), length(0.012345, 1), length(0, 1)],
    ['1.235 units', '2.469 m', '45.68 m', '456.8 m', '0.0123 m', '0.000 m']);
});

test('lengths, slider, undo and clear', () => {
  const s = new Sizing();
  s.add([0, 0, 0], [2, 0, 0]);
  s.add([0, 0, 0], [0, 4, 0]);
  assert.equal(s.scale, null);
  for (const v of [1, 10]) s.know(0, v); // typed digit by digit
  s.done();
  assert.equal(s.scale, 5);
  assert.equal(s.miss(s.lines[1]), null);
  s.know(1, 21);
  s.done();
  near(s.scale, (20 + 84) / 20);
  assert.ok(s.off > 0 && !s.byHand);
  near(s.miss(s.lines[0]), 4);
  for (const v of [5.3, 5.4, 6]) s.set(v);
  s.done();
  assert.deepEqual([s.scale, s.byHand, s.off], [6, true, null]);
  near(s.miss(s.lines[0]), 20);
  s.undo(); // the whole drag
  near(s.scale, 5.2);
  s.undo();
  assert.deepEqual([s.scale, s.lines[1].metres], [5, null]);
  s.undo(); // both digits
  assert.deepEqual([s.scale, s.lines[0].metres, s.lines.length], [null, null, 2]);
  s.set(3);
  for (const bad of [0, -1, NaN, Infinity]) s.set(bad);
  assert.equal(s.scale, 3);
  s.clear();
  assert.deepEqual([s.scale, s.lines.length], [null, 2]);
  s.undo();
  assert.equal(s.scale, 3);
});

test('a length taken back takes its scale with it, a removed line does not', () => {
  const s = new Sizing();
  s.add([0, 0, 0], [2, 0, 0]);
  s.know(0, 4);
  s.know(0, NaN);
  assert.equal(s.scale, null);
  s.know(0, 4);
  s.remove(0);
  assert.deepEqual([s.scale, s.byHand, s.lines.length], [2, true, 0]);
  // of several, the others decide again
  const t = new Sizing({ metres_per_unit: 1, uncertainty_pct: null, lengths: [] });
  t.add([0, 0, 0], [1, 0, 0]);
  t.add([0, 0, 0], [1, 0, 0]);
  t.know(0, 2);
  t.know(1, 4);
  near(t.scale, 3);
  t.remove(1);
  assert.deepEqual([t.scale, t.off], [2, null]);
});

test('saved and opened again', () => {
  const s = new Sizing();
  s.add([0, 1, 2], [3, 5, 2]);
  s.add([0, 0, 0], [1, 0, 0]); // of no known length: not kept
  s.know(0, 10);
  const again = (x) => new Sizing(JSON.parse(JSON.stringify(x.file())));
  assert.deepEqual(s.file(), { schema: 1, metres_per_unit: 2, source: 'manual', uncertainty_pct: null, lengths: [{ a: [0, 1, 2], b: [3, 5, 2], metres: 10 }] });
  assert.deepEqual(again(s).file(), s.file());
  assert.equal(again(s).byHand, false);
  s.set(2.1);
  assert.deepEqual([again(s).scale, again(s).byHand, again(s).lines[0].metres], [2.1, true, 10], 'the scale moved by hand counts');
});

test('moved by hand to just what the lengths say, saved and opened again', () => {
  const s = new Sizing();
  s.add([0, 0, 0], [2, 0, 0]);
  s.add([0, 0, 0], [0, 4, 0]);
  s.know(0, 4);
  s.know(1, 8.4);
  const { scale, off } = s;
  s.set(scale); // the slider out and back
  assert.deepEqual([s.byHand, s.file().uncertainty_pct], [true, null]);
  const again = new Sizing(JSON.parse(JSON.stringify(s.file())));
  assert.deepEqual([again.scale, again.byHand, again.off], [scale, false, off]);
  assert.ok(off > 0);
});

test('the same two points give the same length on every file of a run', () => {
  // a wall in the frame of the .ply (y down); the .glb is y up and larger, and the page can show both at any size
  const corners = [[-3, -2, 4], [3, -2, 4], [3, 2, 4], [-3, 2, 4]];
  const index = [0, 1, 2, 0, 2, 3];
  const want = [[-1, 0.5, 4], [2, -1, 4]];
  for (const mesh of [1, 2.5, 0.04]) { // splat_to_mesh in mesh.json
    for (const shown of [1, mesh, 7]) { // how large the page shows a unit
      const glb = corners.map((p) => toPage(p, mesh)); // what is in the .glb
      const scale = shown / mesh; // scale of the file in scene.json
      const solid = new Solid([{ xyz: glb.flat().map((v) => v * scale), index }]);
      const eye = toPage([0.3, 0.1, 0], shown);
      const got = want.map((p) => fromPage(solid.ray(eye, toPage(p, shown).map((v, k) => v - eye[k])).point, shown));
      got.forEach((p, i) => p.forEach((v, k) => near(v, want[i][k], 1e-5)));
      near(distance(...got), distance(...want), 1e-5);
    }
  }
});

test('a line that goes behind the camera is cut', () => {
  const depth = (p) => -p[2];
  assert.equal(inFront([0, 0, 1], [1, 0, 2], depth, 0.1), null);
  assert.deepEqual(inFront([0, 0, -1], [1, 0, -2], depth, 0.1), [[0, 0, -1], [1, 0, -2]]);
  for (const flip of [false, true]) {
    const ends = [[0, 0, -2], [2, 0, 2]];
    const [a, b] = inFront(...(flip ? ends.reverse() : ends), depth, 0.5);
    const cut = flip ? a : b;
    near(cut[0], 0.75);
    near(cut[2], -0.5);
  }
});
