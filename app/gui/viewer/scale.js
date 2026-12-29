// The real size of the scene: one number, metres per unit of the reconstruction. Everything else stays in units and is turned
// into metres when it is shown, so all of it follows when the number changes. Only the maths, without the engine or the page, so
// that node can test it (scale.test.mjs).

/// A reconstruction (its .ply) has y down and the page y up, and the page shows it `unit` times as large: a point of one in the
/// other. The same turn both ways.
export const toPage = ([x, y, z], unit) => [-x * unit, -y * unit, z * unit];
export const fromPage = ([x, y, z], unit) => [-x / unit, -y / unit, z / unit];

export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const positive = (v) => typeof v === 'number' && Number.isFinite(v) && v > 0;

/// The scale that fits known lengths best, [{ a, b, metres }]: least squares, long ones count more. `off` is how well they agree
/// in percent (about 95 % of cases); null for a single one, which says nothing about that.
export function fit(known) {
  let [top, below] = [0, 0];
  for (const { a, b, metres } of known) {
    top += distance(a, b) * metres;
    below += distance(a, b) ** 2;
  }
  const scale = top / below;
  if (!positive(scale)) return null;
  const rest = known.reduce((s, { a, b, metres }) => s + (metres - scale * distance(a, b)) ** 2, 0);
  return { scale, off: known.length > 1 ? (200 * Math.sqrt(rest / (known.length - 1) / below)) / scale : null };
}

/// A length for people: units, or metres once the scale is known.
export function length(units, scale) {
  const v = units * (scale ?? 1);
  const digits = v >= 100 ? 1 : v >= 10 ? 2 : 3;
  return `${v >= 0.1 || v === 0 ? v.toFixed(digits) : Number(v.toPrecision(3))} ${scale === null ? 'units' : 'm'}`;
}

/// The measured lines, those with a known length, and the scale, with undo.
export class Sizing {
  /// `saved` is what file() gave earlier, or null
  constructor(saved = null) {
    this.lines = (saved?.lengths ?? []).map(({ a, b, metres }) => ({ a, b, metres }));
    this.scale = saved?.metres_per_unit ?? null;
    this.past = [];
    this.doing = null;
    // as the lengths say, or moved by hand after that
    const best = fit(this.known());
    this.byHand = !(best && Math.abs(best.scale / this.scale - 1) < 1e-6);
    this.off = this.byHand ? saved?.uncertainty_pct ?? null : best.off;
  }

  known() {
    return this.lines.filter((l) => l.metres !== null);
  }

  /// Before a change. Changes of the same kind in a row, while typing or dragging, are undone together, until done().
  #before(what = null) {
    if (what !== null && what === this.doing) return;
    this.doing = what;
    this.past.push({ lines: this.lines.map((l) => ({ ...l })), scale: this.scale, byHand: this.byHand, off: this.off });
    if (this.past.length > 100) this.past.shift();
  }

  done() {
    this.doing = null;
  }

  undo() {
    Object.assign(this, this.past.pop());
    this.done();
  }

  #fit() {
    const best = fit(this.known());
    if (best) Object.assign(this, { ...best, byHand: false });
    return !!best;
  }

  add(a, b) {
    this.#before();
    this.lines.push({ a, b, metres: null });
  }

  /// The scale stays when the last known length goes: the line may just be in the way.
  remove(i) {
    this.#before();
    const [line] = this.lines.splice(i, 1);
    if (line.metres === null || this.byHand) return;
    if (!this.#fit()) Object.assign(this, { byHand: true, off: null });
  }

  /// The real length of a line, or null for unknown: the scale follows all known lengths.
  know(i, metres) {
    const to = positive(metres) ? metres : null;
    if (to === this.lines[i].metres) return;
    this.#before(`length ${i}`);
    this.lines[i].metres = to;
    if (!this.#fit() && !this.byHand) Object.assign(this, { scale: null, off: null, byHand: true });
  }

  /// The scale itself. What is no positive number changes nothing.
  set(scale) {
    if (!positive(scale)) return;
    this.#before('scale');
    Object.assign(this, { scale, off: null, byHand: true });
  }

  /// Back to units. The lines stay, their lengths are unknown again.
  clear() {
    this.#before();
    for (const l of this.lines) l.metres = null;
    Object.assign(this, { scale: null, off: null, byHand: true });
  }

  /// How far the known length of a line is from the scale, in percent; null when there is none.
  miss({ a, b, metres }) {
    return metres === null || this.scale === null ? null : ((distance(a, b) * this.scale) / metres - 1) * 100;
  }

  /// scale.json of the run
  file() {
    return {
      schema: 1, metres_per_unit: this.scale, source: 'manual', uncertainty_pct: this.off,
      lengths: this.known().map(({ a, b, metres }) => ({ a, b, metres })),
    };
  }
}

/// The part of a line in front of the camera, from `near` on: both ends, or null. `depth` says how far in front a point is.
export function inFront(a, b, depth, near) {
  const [p, q] = [depth(a) - near, depth(b) - near];
  if (p < 0 && q < 0) return null;
  const cut = (from, to, s) => from.map((v, k) => v + (to[k] - v) * s);
  return [p < 0 ? cut(a, b, p / (p - q)) : a, q < 0 ? cut(b, a, q / (q - p)) : b];
}
