// Sensorloom Studio's own viewer: shows splats (.ply, .sog) and meshes (.glb) in the browser. The app serves this page, the
// engine (vendor/playcanvas) and the chosen files from this computer (../src/viewer.rs); nothing comes from the internet.
import * as pc from './playcanvas.mjs';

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
let app, camera;

const redraw = () => { app.renderNextFrame = true; };

function place() {
  camera.setEulerAngles(view.pitch, view.yaw, 0);
  camera.setPosition(camera.forward.clone().mulScalar(-view.dist).add(view.target));
  camera.camera.nearClip = Math.max(Math.min(view.dist, view.size) * 0.005, 1e-4);
  camera.camera.farClip = (view.dist + view.size) * 100;
  redraw();
}

function turn(dx, dy) {
  const eye = camera.getPosition().clone();
  view.yaw -= dx * 0.25;
  view.pitch = pc.math.clamp(view.pitch - dy * 0.25, -89, 89);
  if (flying) {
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
  flying = on;
  $('fly').setAttribute('aria-pressed', on);
  $('orbit').setAttribute('aria-pressed', !on);
}

function reset() {
  if (!home) return;
  setFlying(false);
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
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
  });
  for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, (e) => pointers.delete(e.pointerId));
  canvas.addEventListener('pointermove', (e) => {
    const p = pointers.get(e.pointerId);
    if (!p || !home) return;
    const [dx, dy] = [e.clientX - p.x, e.clientY - p.y];
    const other = [...pointers].find(([id]) => id !== e.pointerId)?.[1];
    if (other) {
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
    if (home) zoom(Math.exp(pc.math.clamp(e.deltaY * (e.deltaMode ? 30 : 1), -300, 300) * 0.001));
  }, { passive: false });
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey || e.altKey || !home) return;
    if (e.code === 'KeyR') reset();
    if (!MOVES[e.code]) return;
    keys.add(e.code);
    setFlying(true);
  });
  addEventListener('keyup', (e) => keys.delete(e.code));
  addEventListener('blur', () => keys.clear());
  $('orbit').onclick = () => setFlying(false);
  $('fly').onclick = () => setFlying(true);
  $('reset').onclick = reset;
  $('wireframe').onchange = () => { files.forEach(wireframe); redraw(); };
  app.on('update', (dt) => {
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

function list() {
  for (const file of files) {
    const row = document.createElement('label');
    file.box = document.createElement('input');
    file.box.type = 'checkbox';
    file.box.onchange = () => show(file);
    const name = document.createElement('span');
    name.textContent = file.name;
    const size = document.createElement('span');
    size.className = 'size';
    size.textContent = `${file.mb < 10 ? file.mb.toFixed(1) : Math.round(file.mb)} MB`;
    row.append(file.box, name, size);
    $('files').append(row);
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
  new ResizeObserver(() => { app.resizeCanvas(canvas.clientWidth, canvas.clientHeight); redraw(); }).observe(canvas);
  canvas.addEventListener('webglcontextlost', () => fail('The graphics card stopped drawing, maybe out of memory. Reload the page, or open the smaller .sog file.'));
  listen();
  files[0].box.checked = true;
  show(files[0]);
}

start().catch((e) => { console.error(e); fail(`The viewer could not start: ${e.message}`); });
