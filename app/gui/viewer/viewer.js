// Sensorloom Studio's own viewer: shows splats (.ply, .sog) and meshes (.glb) in the browser. The app serves this page, the
// engine (vendor/playcanvas) and the chosen files from this computer (../src/viewer.rs); nothing comes from the internet.
import * as pc from './playcanvas.mjs';
import { Sizing, distance, fromPage, inFront, length, toPage } from './scale.js';
import { PERSON, Solid, Walker, begin, height, personSize } from './walk.js';

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');

// ---- messages
function status(text, part = null, error = false) {
  $('status').hidden = !text;
  $('status').classList.toggle('error', error);
  $('text').textContent = text;
  $('bar').hidden = part === null;
  if (part !== null) $('bar').value = part;
}
const fail = (text) => status(text, null, true);

// ---- the view: a point looked at, a direction and a distance. Orbit keeps the point when turning, fly keeps the camera.
const FOV = 60;
const view = { target: new pc.Vec3(), yaw: 0, pitch: 0, dist: 5, size: 5 };
let home = null;
let flying = false;
let walk = null; // set while walking, see below
let app, camera;

const redraw = () => { app.renderNextFrame = true; };

function place() {
  camera.setEulerAngles(view.pitch, view.yaw, 0);
  camera.setPosition(camera.forward.clone().mulScalar(-view.dist).add(view.target));
  // walking brings the eyes as close to a wall as the body is wide
  camera.camera.nearClip = Math.max(walk?.person ? walk.person.size * 0.05 : Math.min(view.dist, view.size) * 0.005, 1e-4);
  camera.camera.farClip = (view.dist + view.size) * 100;
  drawLines();
  redraw();
}

function turn(dx, dy) {
  const eye = camera.getPosition().clone();
  view.yaw -= dx * 0.25;
  view.pitch = pc.math.clamp(view.pitch - dy * 0.25, -89, 89);
  if (flying || walk) {
    camera.setEulerAngles(view.pitch, view.yaw, 0);
    view.target.copy(camera.forward).mulScalar(view.dist).add(eye);
  }
  place();
}

function pan(dx, dy) {
  const step = (2 * view.dist * Math.tan((FOV * Math.PI) / 360)) / canvas.clientHeight;
  view.target.add(camera.right.clone().mulScalar(-dx * step)).add(camera.up.clone().mulScalar(dy * step));
  place();
}

function zoom(factor) {
  if (flying) {
    view.target.add(camera.forward.clone().mulScalar(-Math.log(factor) * view.size * 0.5));
  } else {
    view.dist = pc.math.clamp(view.dist * factor, view.size * 0.002, view.size * 50);
  }
  place();
}

function setFlying(on) {
  stopWalking();
  flying = on;
  buttons();
}

function buttons() {
  for (const [id, on] of [['walk', walk], ['fly', !walk && flying], ['orbit', !walk && !flying]]) $(id).setAttribute('aria-pressed', !!on);
  $('walking').hidden = !walk && !(stuck && $('mesh').options.length > 1); // to choose another mesh
  $('walkhelp').hidden = !walk;
  $('viewhelp').hidden = !!walk;
}

function reset() {
  if (!home) return;
  if (walk?.person) return toStart();
  if (!walk) setFlying(false);
  Object.assign(view, home, { target: home.target.clone() });
  place();
}

// ---- mouse, touch and keys
const MOVES = { KeyW: [0, 0, 1], KeyS: [0, 0, -1], KeyA: [-1, 0, 0], KeyD: [1, 0, 0], KeyQ: [0, -1, 0], KeyE: [0, 1, 0] };
const keys = new Set();
const pointers = new Map();

function listen() {
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => {
    if (e.button === 1) e.preventDefault();
    if (document.pointerLockElement) return;
    dragged = 0;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  });
  for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, (e) => pointers.delete(e.pointerId));
  canvas.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p || !home) return;
    const [dx, dy] = [e.clientX - p.x, e.clientY - p.y];
    dragged += Math.abs(dx) + Math.abs(dy);
    const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
    if (walk) turn(dx, dy);
    else if (other) {
      // two fingers: apart zooms, together moves
      const before = Math.hypot(p.x - other.x, p.y - other.y);
      const after = Math.hypot(e.clientX - other.x, e.clientY - other.y);
      if (before > 0 && after > 0) zoom(before / after);
      pan(dx / 2, dy / 2);
    } else if (e.buttons & 6 || e.shiftKey) pan(dx, dy);
    else turn(dx, dy);
    p.x = e.clientX;
    p.y = e.clientY;
  });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    // some browsers count lines instead of pixels
    if (home && !walk) zoom(Math.exp(pc.math.clamp(e.deltaY * (e.deltaMode ? 30 : 1), -300, 300) * 0.001));
  }, { passive: false });
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || !home || e.target.type === 'number') return;
    if (e.code === 'Escape' && measuring) return stopPoint();
    if (e.code === 'KeyR') reset();
    if (walk) return walkKey(e);
    if (!MOVES[e.code]) return;
    keys.add(e.code);
    setFlying(true);
  });
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());
  $('orbit').onclick = () => setFlying(false);
  $('fly').onclick = () => setFlying(true);
  $('reset').onclick = reset;
  listenWalking();
  listenMeasuring();
  $('wireframe').onchange = () => { files.forEach(wireframe); redraw(); };
  app.on('update', (dt) => {
    if (walk) return walkOn(dt);
    if (!keys.size) return;
    const go = [0, 0, 0];
    for (const k of keys) MOVES[k].forEach((v, i) => { go[i] += v; });
    const step = dt * view.size * (shift ? 1.5 : 0.4);
    view.target.add(camera.right.clone().mulScalar(go[0] * step)).add(new pc.Vec3(0, go[1] * step, 0)).add(camera.forward.clone().mulScalar(go[2] * step));
    place();
  });
}
let shift = false;
for (const t of ['keydown', 'keyup']) addEventListener(t, (e) => { shift = e.shiftKey; });

// ---- framing: where most of the content is. Single far points of a splat do not count.
function points(file) {
  const out = [];
  const add = (xyz, m) => {
    const every = Math.max(1, Math.floor(xyz.length / 3 / 50000));
    for (let i = 0; i + 2 < xyz.length; i += 3 * every) {
      const p = m.transformPoint(new pc.Vec3(xyz[i], xyz[i + 1], xyz[i + 2]));
      if (Number.isFinite(p.x + p.y + p.z)) out.push(p);
    }
  };
  if (file.kind !== 'glb') add(file.asset.resource.centers ?? [], file.entity.getWorldTransform());
  for (const mi of meshes(file)) {
    const xyz = [];
    mi.mesh.getPositions(xyz);
    add(xyz, mi.node.getWorldTransform());
  }
  return out;
}

function frame(file) {
  const p = points(file);
  if (!p.length) return;
  const at = (list, part) => list.sort((a, b) => a - b)[Math.floor((list.length - 1) * part)];
  // a mesh has no far points: the middle of its box
  const mid = file.kind === 'glb'
    ? (k) => (at(p.map((v) => v[k]), 0) + at(p.map((v) => v[k]), 1)) / 2
    : (k) => at(p.map((v) => v[k]), 0.5);
  const target = new pc.Vec3(mid('x'), mid('y'), mid('z'));
  const far = p.map((v) => v.distance(target));
  const size = Math.max(at(far, file.kind === 'glb' ? 1 : 0.8), 1e-3);
  const wide = Math.min(1, canvas.clientWidth / canvas.clientHeight);
  home = fromCamera(p, size) ?? { target, yaw: 30, pitch: -20, size, dist: size / Math.sin((FOV * Math.PI) / 360) / wide };
  reset();
}

// Start where one of the pictures was taken, the one that sees most: a room looks like nothing from outside.
function fromCamera(p, size) {
  let best = null;
  for (const c of scene.cameras) {
    // the frame of the .ply, turned and scaled like the file
    const eye = new pc.Vec3(-c[0], -c[1], c[2]).mulScalar(scene.scale);
    const ahead = new pc.Vec3(-c[3], -c[4], c[5]);
    const seen = [];
    for (const v of p) {
      const to = v.clone().sub(eye);
      const depth = to.dot(ahead);
      if (depth > 0 && depth > to.length() * 0.87) seen.push(depth); // 30 degrees around the middle
    }
    if (seen.length > (best?.seen.length ?? 0)) best = { eye, ahead, seen };
  }
  if (!best) return null;
  const { eye, ahead, seen } = best;
  const dist = Math.max(seen.sort((a, b) => a - b)[seen.length >> 2], size * 0.05);
  return {
    target: ahead.clone().mulScalar(dist).add(eye),
    yaw: (Math.atan2(-ahead.x, -ahead.z) * 180) / Math.PI,
    pitch: pc.math.clamp((Math.asin(pc.math.clamp(ahead.y, -1, 1)) * 180) / Math.PI, -89, 89),
    size,
    dist,
  };
}

// ---- files
let files = [];
let scene;
const NO_SPLAT = 'This .ply holds no splat, maybe a point cloud or a mesh.';
const meshes = (file) => (file.kind === 'glb' && file.entity ? file.entity.findComponents('render').flatMap((r) => r.meshInstances) : []);

function wireframe(file) {
  if (file.kind !== 'glb' || !file.entity) return;
  const style = $('wireframe').checked ? pc.RENDERSTYLE_WIREFRAME : pc.RENDERSTYLE_SOLID;
  for (const r of file.entity.findComponents('render')) r.renderStyle = style;
}

async function load(file) {
  status(`Loading ${file.name}`, 0);
  const there = await fetch(file.url, { method: 'HEAD' }).catch(() => null);
  if (!there) throw new Error('Sensorloom Studio does not answer. The app has to stay open while a file loads.');
  if (!there.ok) throw new Error('The file is not there any more.');
  const asset = new pc.Asset(file.name, file.kind === 'glb' ? 'container' : 'gsplat', { url: file.url, filename: file.url.split('/').pop() });
  asset.on('progress', (got, all) => {
    if (all && !asset.loaded) status(got < all ? `Loading ${file.name}` : `Preparing ${file.name}`, got / all);
  });
  asset.on('load:data', (data) => {
    if (!data.isCompressed && !data.getProp('f_dc_0')) throw new Error(NO_SPLAT);
  });
  await new Promise((done, broken) => {
    asset.once('load', done);
    asset.once('error', (e) => {
      app.assets.remove(asset);
      const why = e?.message ?? String(e);
      broken(new Error(why === NO_SPLAT ? why : `The file is damaged or incomplete, or of a kind the viewer does not know (${why}).`));
    });
    app.assets.add(asset);
    app.assets.load(asset);
  });
  if (!asset.resource) throw new Error('The file is empty or damaged.');
  file.asset = asset;
  if (file.kind === 'glb') {
    file.entity = new pc.Entity(file.name);
    file.entity.addChild(asset.resource.instantiateRenderEntity());
  } else {
    // our splats are y down: half a turn about z stands them up, as in SuperSplat
    file.entity = new pc.Entity(file.name);
    file.entity.addComponent('gsplat', { asset });
    file.entity.setLocalEulerAngles(0, 0, 180);
  }
  // the mesh of a run can be larger than its splat (mesh.json): the app works out what makes the listed files fit together
  file.entity.setLocalScale(file.scale, file.scale, file.scale);
  app.root.addChild(file.entity);
}

// one after the other: two large files at once would need twice the memory
let queue = Promise.resolve();
function show(file) {
  queue = queue.then(async () => {
    if (file.box.checked && !file.entity) {
      try {
        await load(file);
        status('');
        if (!home) frame(file);
      } catch (e) {
        console.warn(e);
        file.box.checked = false;
        fail(`Cannot show ${file.name}: ${e.message}`);
      }
    }
    if (file.entity) file.entity.enabled = file.box.checked;
    wireframe(file);
    $('wire').hidden = !files.some((f) => f.kind === 'glb' && f.box.checked);
    redraw();
  });
}

// ---- walking: a person in the scene, with one of the meshes as floor and walls, shown or not (the maths is in walk.js)
let ground = null; // the mesh walked on, always one that is ready
let stuck = false; // the last try to walk found nothing to stand on
let up = null; // how high above its floor the pictures were taken
let normal = 0; // the size of the person the page chose
let dragged = 0; // how far the mouse went while its button was down

/// The triangles of a mesh, made once.
function solid(file) {
  if (file.solid) return file.solid;
  const parts = [];
  for (const mi of meshes(file)) {
    const kind = mi.mesh.primitive[0]; // also in the wireframe this is the surface
    if (kind.type !== pc.PRIMITIVE_TRIANGLES) continue;
    const xyz = [];
    const index = [];
    mi.mesh.getPositions(xyz);
    if (!mi.mesh.getIndices(index)) for (let i = 0; i < xyz.length / 3; i++) index.push(i);
    const m = mi.node.getWorldTransform();
    const p = new pc.Vec3();
    for (let i = 0; i + 2 < xyz.length; i += 3) {
      m.transformPoint(p.set(xyz[i], xyz[i + 1], xyz[i + 2]), p);
      [xyz[i], xyz[i + 1], xyz[i + 2]] = [p.x, p.y, p.z];
    }
    parts.push({ xyz, index });
  }
  file.solid = new Solid(parts);
  if (!file.solid.count) {
    file.solid = null;
    throw new Error('it holds no surface');
  }
  return file.solid;
}

/// The mesh to use when nobody chose one. One that failed is the last resort.
const usual = () => {
  const all = files.filter((f) => f.kind === 'glb');
  return ground ?? all.find((f) => f.box.checked && !f.failed) ?? all.find((f) => !f.failed) ?? all[0];
};

function startWalking(file = usual()) {
  if (walk) return;
  setMeasuring(false);
  walk = { person: null, mesh: null };
  keys.clear();
  buttons();
  walkOnMesh(file);
}

function stopWalking() {
  if (!walk) return;
  walk = null;
  keys.clear();
  note('');
  if (document.pointerLockElement) document.exitPointerLock();
  buttons();
  if (home) place();
}

function walkOnMesh(file) {
  const mine = walk;
  mine.mesh = file; // `ground` stays the old one until this one is ready
  $('mesh').value = files.indexOf(file);
  queue = queue.then(async () => {
    if (walk !== mine || mine.mesh !== file) return; // changed meanwhile
    try {
      if (!file.entity) {
        await load(file);
        file.entity.enabled = file.box.checked;
        wireframe(file);
      }
      if (!home) frame(file);
      if (!file.solid) {
        status(`Preparing ${file.name} for walking`);
        await new Promise((done) => setTimeout(done, 50)); // lets the page show it
        solid(file);
      }
      status('');
    } catch (e) {
      console.warn(e);
      file.failed = true;
      fail(`Cannot walk on ${file.name}: ${e.message}`);
      if (walk !== mine || mine.mesh !== file) return;
      if (mine.person) {
        mine.mesh = ground;
        $('mesh').value = files.indexOf(ground);
      } else {
        stuck = true;
        setFlying(false);
      }
      return;
    }
    if (walk !== mine || mine.mesh !== file) return;
    ground = file;
    file.falls ??= 0;
    if (mine.person) {
      if (!mine.person.change(file.solid, mine.person.size)) {
        note(`No floor here in ${file.name}: back to the start`);
        toStart();
      }
    } else {
      const all = places();
      up = height(file.solid, all.slice(0, scene.cameras.length || all.length).map((p) => p.eye));
      if (!normal) {
        normal = personSize(up);
        // no pictures and tiny: surely not in metres
        if (up === null && view.size < 1) normal = view.size / 4;
      }
      mine.person = new Walker(file.solid, tall());
      toStart();
    }
    falls();
    walkView();
  });
}

/// The size the person should have: 1.7 m once the scale is known, else as chosen above, and what the slider makes of it.
function tall() {
  const real = sizing.scale === null ? normal : (1.7 / PERSON.tall / sizing.scale) * scene.unit;
  // a giant touches the whole mesh at every step, and nobody can walk there anyway
  return pc.math.clamp(real * 2 ** $('size').value, view.size * 1e-4, Math.max(view.size * 2, normal * 4));
}

function resize() {
  const { person } = walk ?? {};
  const size = tall();
  if (!person || person.size === size) return;
  if (!person.change(ground.solid, size)) toStart();
  walkView();
}

/// Where one can start: where the pictures were taken, the one of the first view first, then the view as it was before.
function places() {
  const all = scene.cameras.map((c) => ({
    eye: [-c[0] * scene.scale, -c[1] * scene.scale, c[2] * scene.scale],
    yaw: (Math.atan2(c[3], -c[5]) * 180) / Math.PI,
  }));
  walk.from ??= [camera.getPosition().clone(), view.target.clone()];
  const now = walk.from.map((v) => ({ eye: [v.x, v.y, v.z], yaw: view.yaw }));
  if (all.length) {
    const first = home.target.clone().sub(ahead(home).mulScalar(home.dist));
    const far = (p) => Math.hypot(p.eye[0] - first.x, p.eye[1] - first.y, p.eye[2] - first.z);
    const best = all.reduce((a, b) => (far(b) < far(a) ? b : a));
    all.sort((a, b) => (b === best) - (a === best));
  }
  return [...all, ...now];
}

const ahead = (v) => new pc.Quat().setFromEulerAngles(v.pitch, v.yaw, 0).transformVector(new pc.Vec3(0, 0, -1));

function toStart() {
  const { person } = walk;
  if (!person) return;
  const from = places();
  const i = begin(person, from.map((p) => p.eye), up);
  if (i < 0) {
    stuck = true;
    setFlying(true);
    return note(`Found no floor to stand on in ${ground.name}. Fly to a place above a floor and press Walk again.`);
  }
  stuck = false;
  view.yaw = from[i].yaw;
  view.pitch = 0;
  walkView();
}

/// The camera at the eyes of the person.
function walkView() {
  const { person } = walk ?? {};
  if (!person) return;
  view.target.copy(ahead(view)).mulScalar(view.dist).add(new pc.Vec3(person.x, person.eye, person.z));
  $('tall').textContent = length((person.size * PERSON.tall) / scene.unit, sizing.scale);
  place();
}

function walkOn(dt) {
  if (!walk.person) return;
  const is = (k) => (keys.has(k) ? 1 : 0);
  const { moved, fell } = walk.person.move(dt, {
    side: is('KeyD') - is('KeyA'), ahead: is('KeyW') - is('KeyS'), yaw: view.yaw, run: shift, jump: keys.has('Space'),
  });
  if (fell) {
    ground.falls++;
    falls();
    keys.clear(); // or the next step leads into the same hole
    note(`You fell through a hole in ${ground.name}`);
  }
  if (moved) walkView();
}

function walkKey(e) {
  if (e.code === 'Space') {
    if (e.target !== document.body) return; // presses the button that has the focus
    e.preventDefault();
  } else if (!MOVES[e.code]) return;
  if (!e.repeat) keys.add(e.code);
}

let noted;
function note(text) {
  clearTimeout(noted);
  $('note').textContent = text;
  $('note').hidden = !text;
  if (text) noted = setTimeout(() => { $('note').hidden = true; }, 5000);
}

function falls() {
  const lines = files.filter((f) => f.falls !== undefined).map((f) => {
    const line = document.createElement('div');
    line.textContent = `${f.name}: ${f.falls} ${f.falls === 1 ? 'fall' : 'falls'}`;
    return line;
  });
  $('falls').replaceChildren(...lines);
}

function listenWalking() {
  $('walk').onclick = () => startWalking();
  $('mesh').onchange = () => (walk ? walkOnMesh : startWalking)(files[$('mesh').value]);
  $('size').oninput = resize;
  // the keys belong to the walk again after a click in the panel
  $('panel').addEventListener('click', (e) => { if (walk && e.detail && !e.target.closest('select, [type="number"]')) document.activeElement?.blur(); });
  $('mesh').addEventListener('change', () => $('mesh').blur());
  // a click takes the mouse, dragging works without
  canvas.addEventListener('click', () => {
    if (!walk || dragged > 4 || document.pointerLockElement) return;
    try {
      canvas.requestPointerLock()?.catch?.(() => {});
    } catch { /* not allowed here */ }
  });
  document.addEventListener('pointerlockchange', () => {
    pointers.clear();
    if (document.pointerLockElement && !walk) document.exitPointerLock();
  });
  document.addEventListener('mousemove', (e) => {
    if (walk && document.pointerLockElement === canvas) turn(e.movementX * 0.5, e.movementY * 0.5);
  });
}

// ---- measuring: lines between points of a mesh, and the scale that makes metres of them (the maths is in scale.js). Points are
// kept as in the .ply of the run, so they do not depend on which files are listed or how large the page shows them.
let sizing;
let measuring = false;
let first = null; // one end of the next line
let saved = null; // what is in the run, as text
let unread = false; // the run has a scale.json that says nothing useful

const text = () => (sizing.scale === null ? null : JSON.stringify(sizing.file()));

function setMeasuring(on) {
  measuring = on;
  first = null;
  canvas.classList.toggle('aim', on);
  $('measure').setAttribute('aria-pressed', on);
  if (on && walk) setFlying(true);
  if (on) prepare();
  sized();
}

function stopPoint() {
  if (!first) return setMeasuring(false);
  first = null;
  sized();
}

/// The meshes a click can meet: those shown, or without one that which one would walk on.
function targets() {
  const all = files.filter((f) => f.kind === 'glb');
  const seen = all.filter((f) => f.box.checked && f.entity);
  return seen.length ? seen : [usual()].filter(Boolean);
}

/// Loads what a click needs. A splat has no surface: the engine only tells the depth of single blobs, so a mesh is needed.
function prepare() {
  queue = queue.then(async () => {
    if (!measuring) return;
    for (const file of targets()) {
      if (file.solid) continue;
      try {
        if (!file.entity) {
          await load(file);
          file.entity.enabled = file.box.checked;
          wireframe(file);
        }
        status(`Preparing ${file.name} for measuring`);
        await new Promise((done) => setTimeout(done, 50)); // lets the page show it
        solid(file);
        status('');
      } catch (e) {
        console.warn(e);
        file.failed = true;
        fail(`Cannot measure on ${file.name}: ${e.message}`);
        return setMeasuring(false);
      }
    }
    sized();
  });
  return queue;
}

async function measureAt(x, y) {
  const eye = camera.getPosition().clone();
  const to = camera.camera.screenToWorld(x, y, 1).sub(eye).normalize();
  if (!targets().length) return;
  if (targets().some((f) => !f.solid)) await prepare(); // ticked meanwhile
  if (!measuring) return;
  const hits = targets().map((f) => f.solid?.ray([eye.x, eye.y, eye.z], [to.x, to.y, to.z])).filter(Boolean);
  if (!hits.length) return note('There is no mesh at this place. Tick the mesh to see where it is.');
  const point = fromPage(hits.reduce((a, b) => (b.t < a.t ? b : a)).point, scene.unit);
  if (!first) first = point;
  else if (distance(first, point) > 0) {
    sizing.add(first, point);
    first = null;
  }
  sized();
  if (!first) $('lines').lastChild?.querySelector('input').focus();
}

/// Shows the lines and the scale again after any change.
function sized() {
  const { lines, scale } = sizing;
  const mesh = files.some((f) => f.kind === 'glb');
  $('sizing').hidden = !measuring && !lines.length && scale === null;
  const on = targets().map((f) => f.name).join(', ');
  $('how').textContent = !mesh ? 'Measuring needs a mesh (.glb) of the scene, and there is none here. The scale can still be typed.'
    : !measuring ? '' : first ? 'Click the second point (Esc: not this one)' : `Click two points. They are taken from ${on}.`;
  while ($('lines').childElementCount > lines.length) $('lines').lastChild.remove();
  while ($('lines').childElementCount < lines.length) $('lines').append(row($('lines').childElementCount));
  lines.forEach((l, i) => {
    const [, real, , now, miss] = $('lines').children[i].children;
    if (document.activeElement !== real) real.value = l.metres ?? ''; // else half a number would be lost while typing
    now.textContent = length(distance(l.a, l.b), scale);
    const off = sizing.miss(l);
    miss.textContent = off === null || Math.abs(off) < 0.05 ? '' : `${off > 0 ? '+' : '\u2212'}${Math.abs(off).toFixed(1)} %`;
  });
  if (document.activeElement !== $('metres')) $('metres').value = scale === null ? '' : Number(scale.toPrecision(6));
  const known = sizing.known().length;
  $('agree').textContent = scale === null ? 'No real size yet: type the real length of a line, or the scale.'
    : sizing.byHand ? 'Scale set by hand.'
      : known === 1 ? 'Scale from 1 known length. A second one shows how well it fits.'
        : `Scale from ${known} known lengths${sizing.off === null ? '' : `, which agree to about \u00b1${Number(sizing.off.toPrecision(2))} %`}.`;
  $('undo').disabled = !sizing.past.length;
  $('clear').disabled = scale === null;
  $('save').disabled = !scene.run || scale === null || text() === saved;
  $('forget').hidden = saved === null && !unread;
  $('kept').textContent = !scene.run ? 'This file belongs to no run, so the scale cannot be saved.'
    : unread ? 'The run has a scale.json that cannot be read here. Save replaces it.'
      : scale === null ? '' : text() === saved ? 'Saved with the run.' : 'Not saved yet.';
  drawLines();
  clearTimeout(resizing);
  if (walk) resizing = setTimeout(resize, 100); // not at every digit typed
}
let resizing;

/// One line in the panel: number, real length, length now, how far off, remove.
function row(i) {
  const line = document.createElement('div');
  line.className = 'line';
  const number = document.createElement('span');
  number.textContent = i + 1;
  const real = document.createElement('input');
  Object.assign(real, { type: 'number', min: 0, step: 'any', placeholder: 'real length', title: 'The length measured on site, in metres. The scale follows.' });
  real.oninput = () => { sizing.know(i, real.valueAsNumber); sized(); };
  real.onchange = () => { sizing.done(); sized(); };
  const unit = document.createElement('span');
  unit.textContent = 'm';
  const now = document.createElement('span');
  now.className = 'now';
  const miss = document.createElement('span');
  miss.className = 'miss';
  miss.title = 'How far this length is from the real one';
  const gone = document.createElement('button');
  gone.textContent = '\u00d7';
  gone.title = 'Remove this line';
  gone.onclick = () => { sizing.remove(i); sized(); };
  line.append(number, real, unit, now, miss, gone);
  return line;
}

const svg = (tag, props, words = '') => {
  const e = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  e.textContent = words;
  return e;
};

function drawLines() {
  if (!sizing || (!sizing.lines.length && !first && !$('over').childElementCount)) return;
  const eye = camera.getPosition();
  const [ahead, right, up] = [camera.forward, camera.right, camera.up];
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  const at = (p) => new pc.Vec3(...p).sub(eye);
  const depth = (p) => at(p).dot(ahead);
  const near = view.size * 1e-4;
  const zoomed = h / 2 / Math.tan((FOV * Math.PI) / 360);
  const flat = (p) => [w / 2 + (at(p).dot(right) / depth(p)) * zoomed, h / 2 - (at(p).dot(up) / depth(p)) * zoomed];
  const out = [];
  const dot = (p) => {
    if (depth(p) <= near) return;
    const [cx, cy] = flat(p);
    out.push(svg('circle', { cx, cy, r: 4 }));
  };
  sizing.lines.forEach((l, i) => {
    const [a, b] = [toPage(l.a, scene.unit), toPage(l.b, scene.unit)];
    const seen = inFront(a, b, depth, near);
    if (!seen) return;
    const [[x1, y1], [x2, y2]] = seen.map(flat);
    out.push(svg('line', { x1, y1, x2, y2 }));
    dot(a);
    dot(b);
    out.push(svg('text', { x: (x1 + x2) / 2, y: (y1 + y2) / 2 - 8 }, `${i + 1}: ${length(distance(l.a, l.b), sizing.scale)}`));
  });
  if (first) dot(toPage(first, scene.unit));
  $('over').replaceChildren(...out);
}

/// Writes scale.json into the folder of the run, or removes it.
async function keep(what) {
  const how = what === null ? { method: 'DELETE' } : { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: what };
  const answer = await fetch('scale.json', how).catch(() => null);
  if (answer?.ok) [saved, unread] = [what, false];
  sized();
  if (!answer) note('Sensorloom Studio does not answer. The app has to stay open to save.');
  else if (!answer.ok) note(`The scale could not be ${what === null ? 'removed' : 'saved'}.`);
}

function listenMeasuring() {
  $('measure').onclick = () => setMeasuring(!measuring);
  canvas.addEventListener('click', (e) => { if (measuring && home && dragged <= 4) measureAt(e.clientX, e.clientY); });
  $('metres').oninput = () => { sizing.set($('metres').valueAsNumber); sized(); };
  $('metres').onchange = () => { sizing.done(); $('metres').blur(); sized(); };
  let from = null; // the scale when the slider was taken
  $('adjust').oninput = () => {
    from ??= sizing.scale ?? 1;
    sizing.set(from * 2 ** $('adjust').value);
    sized();
  };
  $('adjust').onchange = () => {
    from = null;
    $('adjust').value = 0;
    sizing.done();
  };
  $('undo').onclick = () => { sizing.undo(); sized(); };
  $('clear').onclick = () => { sizing.clear(); sized(); };
  $('save').onclick = () => keep(text());
  $('forget').onclick = () => keep(null);
  // Enter ends typing, and the keys move the camera again
  $('sizing').addEventListener('keydown', (e) => { if (e.key === 'Enter' && e.target.type === 'number') e.target.blur(); });
  // whatever is wrong with a saved scale, the files can still be looked at
  try {
    sizing = new Sizing(scene.real);
    unread = scene.damaged;
    if (scene.real) saved = text();
    sized();
  } catch (e) {
    console.warn(e);
    [sizing, saved, unread] = [new Sizing(), null, true];
    sized();
  }
}

function list() {
  for (const file of files) {
    const row = document.createElement('label');
    file.box = document.createElement('input');
    file.box.type = 'checkbox';
    file.box.onchange = () => { show(file); if (measuring) prepare(); };
    const name = document.createElement('span');
    name.textContent = file.name;
    const size = document.createElement('span');
    size.className = 'size';
    size.textContent = `${file.mb < 10 ? file.mb.toFixed(1) : Math.round(file.mb)} MB`;
    row.append(file.box, name, size);
    $('files').append(row);
    if (file.kind !== 'glb') continue;
    $('mesh').append(new Option(file.name, files.indexOf(file)));
    $('walk').hidden = false;
  }
}

async function start() {
  const answer = await fetch('scene.json').catch(() => null);
  if (!answer?.ok) return fail('Sensorloom Studio does not answer. Open the viewer from the app again.');
  scene = await answer.json();
  files = scene.files;
  document.title = `${files[0].name} - Sensorloom viewer`;
  list();
  let device;
  try {
    // smooth edges only help meshes and slow splats down
    device = await pc.createGraphicsDevice(canvas, { deviceTypes: [pc.DEVICETYPE_WEBGL2], antialias: files[0].kind === 'glb' });
  } catch (e) {
    console.warn(e);
    $('panel').hidden = true;
    return fail('This browser cannot draw 3D here (WebGL 2 is missing). Turn on hardware acceleration in its settings, update the graphics driver or try another browser.');
  }
  device.maxPixelRatio = Math.min(devicePixelRatio, 1.5);
  app = new pc.Application(canvas, { graphicsDevice: device });
  app.setCanvasFillMode(pc.FILLMODE_NONE);
  app.setCanvasResolution(pc.RESOLUTION_AUTO);
  // draw only when something changed, so an open page leaves the graphics card to a training
  app.autoRender = false;
  app.systems.gsplat.on('frame:request', redraw);
  app.scene.ambientLight = new pc.Color(0.55, 0.55, 0.55);
  camera = new pc.Entity('camera');
  camera.addComponent('camera', { fov: FOV, clearColor: new pc.Color(0.11, 0.114, 0.125), toneMapping: pc.TONEMAP_NONE });
  // a lamp above the viewer's shoulder, so a mesh is lit from every side
  const lamp = new pc.Entity('lamp');
  lamp.addComponent('light', { type: 'directional', intensity: 1 });
  lamp.setLocalEulerAngles(65, 20, 0);
  camera.addChild(lamp);
  app.root.addChild(camera);
  app.start();
  new ResizeObserver(() => { app.resizeCanvas(canvas.clientWidth, canvas.clientHeight); drawLines(); redraw(); }).observe(canvas);
  canvas.addEventListener('webglcontextlost', () => fail('The graphics card stopped drawing, maybe out of memory. Reload the page, or open the smaller .sog file.'));
  listen();
  files[0].box.checked = true;
  show(files[0]);
}

start().catch((e) => { console.error(e); fail(`The viewer could not start: ${e.message}`); });
