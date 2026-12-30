// Fixture, CT and robot transforms are expressed in millimetres.
import { L, tissues } from "./locales.js";
import { $, show, select } from "./ui.js";
import { cutaway } from "./planes.js";
import { look, onLook } from "./appearance.js";
import { setNet, hasNet, porous } from "./struts.js";
import { setCloud, drawCloud } from "./plume.js";
import { furnish, shadows } from "./lamps.js";

const V = (x, y, z) => new THREE.Vector3(x, y, z);
const unpack = (str, T) => {
  const chars = atob(str),
    bytes = new Uint8Array(chars.length);
  for (let i = 0; i < bytes.length; i++) bytes[i] = chars.charCodeAt(i);
  return new T(bytes.buffer);
};

const scene = new THREE.Scene();
let renderer;
try {
  renderer = new THREE.WebGLRenderer({
    canvas: $("gl"),
    antialias: true,
    stencil: true,
    alpha: true,
    preserveDrawingBuffer: true,
  });
} catch (e) {
  throw new Error(
    L(
      "WebGL을 사용할 수 없습니다. 그래픽 가속을 확인하세요.",
      "WebGL unavailable. Check graphics acceleration.",
    ),
  );
}
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.localClippingEnabled = true;
renderer.setClearColor(0x000000, 0);
furnish(renderer, scene);
const material = (color, opts = {}) =>
  new THREE.MeshStandardMaterial({ color, roughness: 0.68, metalness: 0.05, ...opts });
// Lights, robot and bench take their colours by name, so a change of look repaints them in place.
const painted = [];
function paint(name, target) {
  target.color.setHex(look()[name]);
  painted.push([name, target]);
  return target;
}
const finish = (name, opts) => paint(name, material(0xffffff, opts));
const metal = (name, roughness) => finish(name, { metalness: 1, roughness });
function object(geo, mat, parent = scene) {
  const o = new THREE.Mesh(geo, mat);
  o.castShadow = o.receiveShadow = !!mat.isMeshStandardMaterial;
  parent.add(o);
  return o;
}
function geometry(pos, idx) {
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
  g.setIndex(new THREE.BufferAttribute(idx, 1));
  g.computeVertexNormals();
  return g;
}
function decode(m, unit = 0.01) {
  const geo = geometry(
    Float32Array.from(unpack(m.v, Int16Array), (x) => x * unit),
    unpack(m.f, Uint16Array),
  );
  if (m.ao) {
    const shade = unpack(m.ao, Uint8Array);
    geo.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(
        Float32Array.from({ length: shade.length * 3 }, (_, i) => shade[Math.floor(i / 3)] / 255),
        3,
      ),
    );
    geo.setAttribute(
      "normal",
      new THREE.Float32BufferAttribute(
        Float32Array.from(unpack(m.normal, Int8Array), (x) => x / 127),
        3,
      ),
    );
  }
  return geo;
}
const fitShadow = shadows(renderer, scene, paint("key", new THREE.DirectionalLight(0xffffff, 2.1)));

const armLinks = Array.from({ length: 8 }, () => {
  const g = new THREE.Group();
  scene.add(g);
  return g;
});
const mats = [
  finish("housing"),
  finish("grip"),
  material(0xcdd9de, { metalness: 0.85, roughness: 0.42 }),
  finish("collar"),
];
world.arm.forEach((g) => object(decode(g, 0.02), mats[g.mat], armLinks[g.link]));
const tool = armLinks[7],
  steel = metal("steel", 0.24);
function part(r1, r2, z1, z2, mat) {
  const o = object(new THREE.CylinderGeometry(r2, r1, z2 - z1, 40), mat, tool);
  o.rotation.x = Math.PI / 2;
  o.position.z = (z1 + z2) * 0.5;
  return o;
}
part(32, 32, 0, 12, mats[0]);
part(31, 18, 12, 32, steel);
part(18, 18, 32, 120, mats[1]);
part(18, 12, 120, 141, steel);
part(12, 8, 141, 152, mats[0]);
part(8, 4, 152, 164, steel);
for (let z of [36, 108, 142]) part(z === 142 ? 12 : 18.4, z === 142 ? 12 : 18.4, z, z + 5, mats[3]);
part(3.9, 2.3, 164, 178, steel);
const shaft = part(1, 1, 178, world.tcp, steel);
// Turning, a burr is seen as the sphere its edges sweep. Its highlights are
// drawn out along the motion, around the tool axis.
const swept = new THREE.SphereGeometry(1, 56, 40).rotateX(Math.PI / 2);
swept.computeTangents();
const blurred = paint(
  "steel",
  new THREE.MeshPhysicalMaterial({ metalness: 1, roughness: 0.36, anisotropy: 1 }),
);
const ball = object(swept, steel, tool);
let fluted = null;
const blade = object(new THREE.BoxGeometry(0.42, 1.7, 1.6), steel, tool);
blade.position.z = ball.position.z = world.tcp;
const stand = new THREE.Group();
scene.add(stand);
function block(x, y, z, w, h, d, name) {
  const piece = object(new THREE.BoxGeometry(w, h, d), finish(name), stand);
  piece.position.set(x, y, z);
  return piece;
}
const bench = new THREE.Group();
stand.add(bench);
for (const part of [
  block(55, -197, -79, 474, 886, 42, "deck"),
  block(55, -197, -104, 461, 870, 8, "apron"),
  ...[-163, 273].flatMap((x) => [-611, 211].map((y) => block(x, y, -192, 23, 26, 170, "leg"))),
  ...[-177, 287].map((x) => block(x, -197, -58, 7, 853, 4, "rail")),
])
  bench.add(part);
const fixturePost = block(0, 38, -58, 139, 207, 1, "post");
const mount = block(134, -492, -56.5, 170, 170, 3, "flange");
const support = block(134, -492, -56.5, 130, 130, 1, "riser");

block(0, 38, -52, 160, 236, 12, "vise");
// The vertebrae lie on five jaws. The bone sample stands on a post.
const jaws = [-32, 1, 34, 68, 100].map((y) => block(0, y, -37, 29, 12, 18, "jaw"));
const [sampleX, sampleY, sampleZ] = [-5, -8, 29.5];
const post = object(new THREE.CylinderGeometry(6, 9, 58, 40), metal("steel", 0.34), stand);
post.rotation.x = Math.PI / 2;
post.position.set(sampleX, sampleY, sampleZ - 46.5);
const holder = [
  post,
  block(sampleX, sampleY, sampleZ - 15, 30, 26, 5, "flange"),
  block(sampleX, sampleY, sampleZ - 6.25, 8, 10, 12.5, "flange"),
  ...[-6, 6].map((x) => block(sampleX + x, sampleY, sampleZ - 5, 4, 8, 16, "vise")),
];

// Tissue colours belong to the anatomy and stay the same in both looks.
const pigments = {
  22: 0xb1b6bd,
  23: 0xe9e1d3,
  24: 0xb1b6bd,
  25: 0x9a4a40,
  26: 0xc79482,
  93: 0xfff7dc,
  50: 0x599dc6,
  53: 0xffc94c,
  63: 0xab9243,
  71: 0xb75445,
};
let fixed = [],
  moving = [],
  loaded = null;
const plane = new THREE.Plane(V(0, 1, 0), 8);
const slices = cutaway(scene, plane, renderer);
// The server sends the shape of a fluted burr once with the trial. Its flutes
// are there to be seen when it is at rest.
export function fitBurr(part) {
  ball.geometry = swept;
  fluted?.dispose();
  fluted = part ? pieceGeometry(part) : null;
}
export function fitNet(net) {
  gl.dataset.net = setNet(net) ? "on" : "off";
}
function pieceGeometry(a) {
  const pos = Float32Array.from(unpack(a.v, Int16Array), (x) => x * 0.01);
  const g = geometry(pos, unpack(a.f, a.large ? Uint32Array : Uint16Array));
  if (a.ao) {
    const weights = unpack(a.ao, Uint8Array);
    const pigment = a.pigment && unpack(a.pigment, Uint8Array);
    g.setAttribute(
      "color",
      new THREE.Float32BufferAttribute(
        Float32Array.from(
          { length: pos.length },
          (_, i) => (weights[Math.floor(i / 3)] / 255) * (pigment ? pigment[i] / 255 : 1),
        ),
        3,
      ),
    );
    g.setAttribute(
      "normal",
      new THREE.Float32BufferAttribute(
        Float32Array.from(unpack(a.normal, Int8Array), (x) => x / 127),
        3,
      ),
    );
  }
  return g;
}
function meshPiece(a) {
  const net = a.pigment && hasNet();
  const geo = pieceGeometry(a);
  const mat = material(a.pigment ? 0xffffff : a.tag === 94 ? look().collar : pigments[a.tag], {
    side: THREE.DoubleSide,
    vertexColors: !!a.ao && !net,
    metalness: a.tag === 94 ? 1 : 0,
    roughness: a.tag === 94 ? 0.28 : 0.82,
    envMapIntensity: a.tag === 94 ? 1 : 0.7,
    clipShadows: true,
  });
  if (net) {
    const shade = unpack(a.ao, Uint8Array);
    const cover = a.cover ? unpack(a.cover, Uint8Array) : new Uint8Array(shade.length);
    geo.setAttribute("shade", new THREE.BufferAttribute(shade, 1, true));
    geo.setAttribute("cover", new THREE.BufferAttribute(cover, 1, true));
    porous(mat);
  }
  const mesh = object(geo, mat);
  mesh.userData.tag = a.tag;
  return mesh;
}
let dots, trails;
function setTrails(frame) {
  if (trails) {
    removeParts([trails]);
    trails = undefined;
  }
  const segments = [];
  for (const path of frame.trails ?? []) {
    for (let i = 1; i < path.length; i++) segments.push(...path[i - 1], ...path[i]);
  }
  if (segments.length) {
    const lines = new THREE.BufferGeometry();
    lines.setAttribute("position", new THREE.Float32BufferAttribute(segments, 3));
    trails = new THREE.LineSegments(lines, new THREE.LineBasicMaterial({ color: look().fill }));
    scene.add(trails);
  }
  gl.dataset.arrivals = String(frame.trails?.length ?? 0);
  gl.dataset.mouth = frame.mouth?.join(",") ?? "";
  gl.dataset.sediment = String(frame.sediment_vertices ?? 0);
}
function setDots(grains) {
  if (!dots || dots.instanceMatrix.count < grains.length) {
    if (dots) {
      dots.removeFromParent();
      dots.dispose();
      dots.geometry.dispose();
      dots.material.dispose();
    }
    dots = new THREE.InstancedMesh(
      new THREE.SphereGeometry(0.5, 8, 6),
      new THREE.MeshStandardMaterial({ roughness: 0.96, metalness: 0 }),
      Math.max(256, grains.length),
    );
    dots.frustumCulled = false;
    scene.add(dots);
  }
  const matrix = new THREE.Matrix4();
  const phase = new THREE.Color();
  grains.forEach(([x, y, z, d, medium], i) => {
    dots.setMatrixAt(i, matrix.makeScale(d, d, d).setPosition(x, y, z));
    dots.setColorAt(i, phase.setHex(pigments[medium === 1 ? 26 : 93]));
  });
  if (dots.instanceColor) dots.instanceColor.needsUpdate = true;
  dots.count = grains.length;
  dots.instanceMatrix.needsUpdate = true;
  gl.dataset.grains = String(grains.length);
}
function removeParts(items) {
  for (const item of items) {
    scene.remove(item);
    item.geometry.dispose();
    item.material.dispose();
  }
}
const views = {
  interface: [[-3.8, -8, 19], [-0.12, -1, 0.08], 13],
  cut: [[-5, -8, 27], [-0.27, -1, 0.13], 34],
  response: [[-5, -8, 24], [-0.16, -1, 0.09], 14],
  detail: [[-5, -8, 31], [-0.64, -0.42, 1], 32],
  spine: [[0, 0, 15], [-0.95, 0.42, 1.16], 135],
  arm: [[60, -197, 195], [-1.6, -1, 0.91], 913],
};
const cam = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 4600),
  pan = V(0, 0, 0);
const box = $("box"),
  gl = $("gl");
let mode,
  yaw,
  pitch,
  zoom,
  drag = null,
  dirty = true,
  heightMM = 1;

let hasPose = true;
const hiddenLayers = new Set();
for (const btn of document.querySelectorAll("[data-layer]")) {
  const tag = Number(btn.dataset.layer);
  btn.style.setProperty("--color", "#" + (pigments[tag] ?? 0xc9ccd2).toString(16));
  btn.setAttribute("aria-pressed", "true");
  btn.onclick = () => {
    if (hiddenLayers.has(tag)) hiddenLayers.delete(tag);
    else hiddenLayers.add(tag);
    btn.classList.toggle("off", hiddenLayers.has(tag));
    btn.setAttribute("aria-pressed", !hiddenLayers.has(tag));
    configure();
    draw();
  };
}
function configure() {
  stand.visible = mode === "arm";
  for (const part of jaws) part.visible = !currentFrame?.milling;
  for (const part of holder) part.visible = !!currentFrame?.milling;
  armLinks.forEach(
    (g, i) => (g.visible = hasPose && (mode === "arm" || i === 7) && !hiddenLayers.has(91)),
  );
  for (const obj of fixed.concat(moving)) {
    const tag = obj.userData.tag;
    obj.visible = !hiddenLayers.has(tag < 50 ? 23 : tag === 94 ? 91 : tag);
    obj.material.clippingPlanes = ["cut", "interface", "response"].includes(mode) ? [plane] : [];
  }
  if (dots) {
    dots.visible = !!currentFrame?.milling && !hiddenLayers.has(93);
    dots.material.clippingPlanes = mode === "cut" ? [plane] : [];
  }
  if (trails) {
    trails.visible = !!currentFrame?.wet && !hiddenLayers.has(93);
    trails.material.clippingPlanes = mode === "cut" ? [plane] : [];
  }
  slices.showMode(mode, hiddenLayers, visiblePlan || currentFrame?.preview);
  if (overlay) overlay.visible = !!(visiblePlan || currentFrame?.preview) && mode !== "arm";
  dirty = true;
}
export function changeView(name) {
  mode = name;
  yaw = pitch = 0;
  zoom = 1;
  pan.set(0, 0, 0);
  select(document, "data-cam", mode);
  configure();
  draw();
}
let overlay = null,
  visiblePlan = false,
  showLabels = true,
  currentFrame;
export const viewName = () => mode;
export function refreshScene() {
  dirty = true;
  draw();
}
let seq = 0;
export async function displayScene(frame) {
  const request = ++seq;
  if (frame.milling) {
    if (loaded !== frame.case) {
      removeParts(fixed);
      fixed = [];
      loaded = frame.case;
    }
    setDots(frame.grains);
    gl.dataset.cloud = setCloud(frame.cloud) ? "on" : "off";
    setTrails(frame);
  } else if (loaded !== frame.case) {
    const response = await fetch("/" + frame.case + ".json");
    if (!response.ok) throw new Error(L("척추 형상을 불러올 수 없습니다.", "Could not load anatomy."));
    const geo = await response.json();
    if (request !== seq) return;

    removeParts(fixed);
    fixed = geo.map(meshPiece);
    loaded = frame.case;
  }
  removeParts(moving);
  moving = frame.geo.map(meshPiece);
  currentFrame = frame;
  if (frame.fields?.vessels) {
    const [x, y, z] = frame.fields.vessels[0];
    views.response[0] = [x, y, z + 0.58];
  } else if (mode === "response") changeView("cut");
  const cfg = frame.project?.rig || world.defaults;
  hasPose = !!frame.pose;
  frame.pose?.forEach((v, i) => {
    armLinks[i].position.fromArray(v);
    armLinks[i].quaternion.fromArray(v, 3).normalize();
  });
  if (frame.pose) {
    const [baseX, baseY, baseZ] = frame.pose[0];
    mount.position.set(baseX, baseY, baseZ - 1.5);
    // Adapt only the illustrative bench to the physical base pose. It is not a collider.
    const x1 = Math.min(-182, baseX - 110),
      x2 = Math.max(292, baseX + 110);
    const y1 = Math.min(-640, baseY - 110),
      y2 = 246,
      top = Math.min(-58, baseZ - 3);
    bench.scale.set((x2 - x1) / 474, (y2 - y1) / 886, 1);
    bench.position.set(x1 + 182 * bench.scale.x, y1 + 640 * bench.scale.y, top + 58);
    fixturePost.visible = top < -58;
    fixturePost.position.z = (top - 58) / 2;
    fixturePost.scale.z = Math.max(0.01, -58 - top);
    support.visible = baseZ - 3 > top;
    support.position.set(baseX, baseY, (baseZ - 3 + top) / 2);
    support.scale.z = Math.max(0.01, baseZ - 3 - top);
    const eye = V(...views.arm[1]).normalize();
    const right = V(0, 0, 1).cross(eye).normalize(),
      up = eye.clone().cross(right);
    const bounds = new THREE.Box2();
    function extent(p, radius) {
      const h = p.dot(right),
        v = p.dot(up);
      for (const d of [-radius, radius]) bounds.expandByPoint(new THREE.Vector2(h + d, v + d));
    }
    for (const v of frame.pose) extent(V(...v), 89);
    extent(V(0, 0, 0), 104);
    for (const x of [x1, x2])
      for (const y of [y1, y2]) for (const z of [top - 219, top]) extent(V(x, y, z), 0);
    const center = bounds.getCenter(new THREE.Vector2()),
      size = bounds.getSize(new THREE.Vector2());
    views.arm[0] = right.multiplyScalar(center.x).addScaledVector(up, center.y).toArray();
    views.arm[2] = 1.14 * Math.max(size.y, size.x / 1.2);
  }
  const toolName = frame.stats.tool,
    r = frame.stats.tool_radius ?? { drill: 1.65, probe: 0.73, blade: 0.45 }[toolName];
  const still = fluted && frame.stats.rpm < 1000;
  ball.geometry = still ? fluted : swept;
  ball.material = !still && frame.stats.rpm ? blurred : steel;
  if (still) ball.scale.setScalar(1);
  else ball.scale.set(r, r, r * (frame.stats.tool_aspect || 1));
  blade.visible = toolName === "blade";
  ball.visible = !blade.visible;
  shaft.scale.x = shaft.scale.z = Math.min(r * 0.75, 1.08);
  blade.position.z = ball.position.z = cfg.tcp;
  shaft.scale.y = (cfg.tcp - 178) / (world.tcp - 178);
  shaft.position.z = (cfg.tcp + 178) / 2;
  if (frame.layer_center != null) views.interface[0] = [-3.8, -8, frame.layer_center - 1.3];
  plane.constant = -(frame.fields?.y_mm ?? frame.stats.y);
  slices.set(frame, fixed.concat(moving));
  tipPoint = hasPose ? V(frame.stats.x, frame.stats.y, frame.stats.z) : null;
  updateOverlay(frame);
  configure();
  draw();
}
let tipPoint;
const laboratory = {
  cut: [[-5, -8, 32.5], [-0.23, -1, 0.16], 11.5],
  detail: [[-5, -8, 32.5], [-0.68, -0.53, 1.64], 15.6],
  spine: [[-5, -8, 32.5], [0, 0, 1], 14],
};
function draw() {
  if (!dirty || !box.clientWidth || !box.clientHeight) return;
  const w = box.clientWidth,
    h = box.clientHeight,
    aspect = w / h;
  if (
    gl.width !== Math.floor(w * renderer.getPixelRatio()) ||
    gl.height !== Math.floor(h * renderer.getPixelRatio())
  )
    renderer.setSize(w, h, false);
  const [aim, eye, height] = (currentFrame?.milling && laboratory[mode]) || views[mode],
    center = V(...aim).add(pan);
  const alongZ = ["cut", "arm", "interface", "response"].includes(mode),
    up = alongZ ? V(0, 0, 1) : V(0, 1, 0);
  const v = V(...eye)
    .normalize()
    .applyAxisAngle(up, yaw);
  v.applyAxisAngle(v.clone().cross(up).normalize(), pitch);
  heightMM = height * zoom * Math.max(1, (mode === "arm" ? 1.2 : 0.92) / aspect);
  cam.left = (-heightMM * aspect) / 2;
  cam.right = -cam.left;
  cam.top = heightMM / 2;
  cam.bottom = -cam.top;
  cam.up.copy(up);
  cam.position.copy(center).addScaledVector(v, 1400);
  cam.lookAt(center);
  cam.updateProjectionMatrix();
  fitShadow(center, 0.75 * heightMM * Math.max(1, aspect));
  renderer.render(scene, cam);
  if (currentFrame?.wet && mode !== "arm" && !hiddenLayers.has(93))
    drawCloud(renderer, scene, cam, mode === "cut" ? plane : null);
  const mm =
    [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000].find((x) => (h * x) / heightMM >= 48) ||
    1000;
  $("scale").style.width = (h * mm) / heightMM + "px";
  $("scale").textContent = mm + " mm";
  const projected = tipPoint?.clone().project(cam);
  $("tipOffscreen").hidden =
    mode !== "interface" ||
    !projected ||
    (Math.abs(projected.y) <= 0.95 && Math.abs(projected.x) <= 0.95);
  markWorld(w, h);
  axes(w, h);
  dirty = false;
}
function markWorld(w, h) {
  if (!showLabels) {
    $("marks").innerHTML = "";
    return;
  }
  let out = "";
  if (currentFrame?.milling) {
    if (mode === "cut" && !hiddenLayers.has(23)) {
      for (const [z, name] of [
        [34.85, L("피질골", "Cortex")],
        [32.5, L("해면골", "Trabeculae")],
        [30.15, L("피질골", "Cortex")],
      ]) {
        const p = V(-8.0, -plane.constant, z).project(cam);
        const x = ((p.x + 1) * w) / 2,
          y = ((1 - p.y) * h) / 2;
        if (x < 62 || x > w - 40 || y < 32 || y > h - 38) continue;
        const tx = Math.max(10, x - 135);
        out += `<g fill="var(--text)"><path d="M${tx + name.length * 6 + 10} ${y} H${x}" stroke="var(--text)"/><circle cx="${x}" cy="${y}" r="2.6"/><text x="${tx}" y="${y + 4}">${name}</text></g>`;
      }
    }
    if (currentFrame.mouth && !hiddenLayers.has(91) && mode !== "arm") {
      const p = V(...currentFrame.mouth).project(cam),
        x = ((p.x + 1) * w) / 2,
        y = ((1 - p.y) * h) / 2;
      if (
        x > 16 &&
        x < w - 128 &&
        y > 52 &&
        y < h - 32 &&
        (mode !== "cut" || currentFrame.mouth[1] >= -plane.constant)
      ) {
        out += `<g fill="var(--text)"><path d="M${x} ${y} l24 -24 h8" stroke="var(--text)" fill="none"/><text x="${x + 36}" y="${y - 20}">${L("석션 끝", "Suction tip")}</text></g>`;
      }
    }
    $("marks").innerHTML = out;
    return;
  }
  if (mode === "interface" && tipPoint) {
    // Anchor leaders on currently visible vertices of the deformed mesh.
    const labels = [
      [63, tissues[63], "#f9dc95", 0.34],
      [53, tissues[53], "#ffd459", 0.59],
      [50, tissues[50], "#86d1fc", 0.79],
    ];
    if (tipPoint && !hiddenLayers.has(91))
      labels.push([0, L("공구 끝", "Tool tip"), "var(--accent)", 0.24]);
    for (const [tag, label, color, ty] of labels) {
      let point = tipPoint;
      if (tag) {
        const m = moving.find((o) => o.userData.tag === tag);
        if (!m?.visible) continue;
        const pos = m.geometry.attributes.position;
        let distance = Infinity;
        for (let i = 0; i < pos.count; i++) {
          const y = pos.getY(i) + plane.constant;
          if (y < 0) continue;
          const d = y * 4 + Math.abs(pos.getX(i) - (tag === 63 ? -2.6 : tag === 53 ? -4 : -1.3));
          if (d < distance) {
            distance = d;
            point = V(pos.getX(i), pos.getY(i), pos.getZ(i));
          }
        }
        if (!isFinite(distance)) continue;
      }
      const v = point.clone().project(cam);
      if (Math.abs(v.x) > 0.92 || Math.abs(v.y) > 0.95) continue;
      const x = ((v.x + 1) * w) / 2,
        y = ((1 - v.y) * h) / 2;
      const end = tag === 53 || !tag ? Math.min(98, w * 0.19) : w - Math.min(140, w * 0.215),
        dir = end < x ? -1 : 1;
      if (Math.abs(x - end) < 30) continue;
      out +=
        '<g stroke="' +
        color +
        '" fill="' +
        color +
        '"><path d="M' +
        x +
        " " +
        y +
        " L" +
        (end - 18 * dir) +
        " " +
        ty * h +
        " H" +
        end +
        '" fill="none" opacity=".86"/><circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="2.8"/><text x="' +
        (end + dir * 5) +
        '" y="' +
        (ty * h + 4) +
        '" text-anchor="' +
        (dir < 0 ? "end" : "start") +
        '">' +
        label +
        "</text></g>";
    }
    $("marks").innerHTML = out;
    return;
  }
  if (tipPoint && !["detail", "response"].includes(mode) && zoom > 0.46 && zoom < 1.7) {
    const labels =
      mode === "spine" && !hiddenLayers.has(23)
        ? [
            ...fixed.map((m) => {
              const tag = m.userData.tag;
              if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
              const pt = m.geometry.boundingBox.getCenter(V(0, 0, 0));
              return [pt, "L" + (tag - 19), -1, tag === 23 ? "var(--text)" : "var(--muted)"];
            }),
            [tipPoint, L("공구 끝", "Tool tip"), 1, "var(--accent)"],
          ]
        : [
            [
              tipPoint,
              mode === "arm" ? L("L4 작업점", "L4 fixture") : L("공구 끝", "Tool tip"),
              1,
              "var(--accent)",
            ],
          ];
    for (const [point, label, side, color] of labels) {
      if (point === tipPoint && hiddenLayers.has(91)) continue;
      const ndc = point.clone().project(cam);
      const x = ((ndc.x + 1) * w) / 2,
        y = ((1 - ndc.y) * h) / 2;
      const tx = side < 0 ? Math.max(26, x - w * 0.236) : Math.min(w - 55, x + w * 0.215);
      const ty = y + (side < 0 ? 4 : -0.148 * h);
      if ((tx - x) * side < 28 || ty < 22 || ty > h - 34 || y < 0 || y > h || x < 0 || x > w) continue;
      out +=
        '<g stroke="' +
        color +
        '" fill="' +
        color +
        '"><path d="M' +
        x +
        " " +
        y +
        " L" +
        (x + side * 20) +
        " " +
        ty +
        " H" +
        tx +
        '" fill="none" opacity=".74"/><circle cx="' +
        x +
        '" cy="' +
        y +
        '" r="3"/><text x="' +
        (tx + side * 6) +
        '" y="' +
        (ty + 4) +
        '" text-anchor="' +
        (side < 0 ? "end" : "start") +
        '">' +
        label +
        "</text></g>";
    }
  }
  $("marks").innerHTML = out;
}
document.querySelectorAll("[data-cam]").forEach((b) => (b.onclick = () => changeView(b.dataset.cam)));
$("tipOffscreen").onclick = () => changeView("cut");
$("reset").onclick = () => changeView(mode);
gl.oncontextmenu = (e) => e.preventDefault();
gl.onpointerdown = (e) => {
  gl.setPointerCapture(e.pointerId);
  drag = e;
};
gl.onlostpointercapture = () => {
  drag = null;
};
gl.onpointermove = (e) => {
  if (!drag) return;
  const dx = e.clientX - drag.clientX,
    dy = e.clientY - drag.clientY;
  if (e.buttons === 2 || e.shiftKey) {
    pan.addScaledVector(V(-dx, dy, 0).applyQuaternion(cam.quaternion), heightMM / box.clientHeight);
  } else {
    yaw -= dx * 0.007;
    pitch = Math.max(-1.25, Math.min(1.25, pitch + dy * 0.007));
  }
  drag = e;
  dirty = true;
};
gl.addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    zoom = Math.min(3, Math.max(0.23, zoom * Math.exp(e.deltaY * 0.0012)));
    dirty = true;
  },
  { passive: false },
);

new ResizeObserver(() => {
  dirty = true;
  draw();
}).observe(box);

function refresh() {
  if (dirty && box.offsetWidth) draw();
  requestAnimationFrame(refresh);
}
requestAnimationFrame(refresh);

function axes() {
  $("compass").style.opacity = mode === "interface" ? "0" : "1";
  const origin = V(0, 0, 0).project(cam);
  const vectors = [
    ["R", V(1, 0, 0), "var(--axis-r)"],
    ["S", V(0, 1, 0), "var(--axis-s)"],
    ["P", V(0, 0, 1), "var(--axis-p)"],
  ];
  $("compass").innerHTML = vectors
    .map(([label, v, color]) => {
      v.project(cam).sub(origin);
      const x = (((v.x * heightMM) / 2) * cam.right) / cam.top,
        y = (-v.y * heightMM) / 2;
      if (Math.hypot(x, y) < 0.28) return "";
      return `<g stroke="${color}" fill="${color}"><path d="M32 32 l${x * 19} ${y * 19}" stroke-width="1.6"/><text stroke="none" text-anchor="middle" x="${32 + x * 27}" y="${35 + y * 27}">${label}</text></g>`;
    })
    .join("");
}
function plotLine(points, color, dashed = false) {
  const g = new THREE.BufferGeometry().setFromPoints(points);
  const attrs = { color, depthTest: false, transparent: true, opacity: 0.9 };
  const mat = dashed
    ? new THREE.LineDashedMaterial({ ...attrs, dashSize: 0.58, gapSize: 0.43 })
    : new THREE.LineBasicMaterial(attrs);
  const obj = new THREE.Line(g, mat);
  obj.computeLineDistances();
  obj.renderOrder = 8;
  overlay.add(obj);
}
function updateOverlay(f) {
  if (overlay) {
    overlay.traverse((o) => {
      o.geometry?.dispose();
      o.material?.dispose();
    });
    scene.remove(overlay);
  }
  overlay = new THREE.Group();
  scene.add(overlay);
  const offset = f.project?.rig?.bias || 0;
  const z = f.limit;
  const border = (h) =>
    [
      [-8, -10],
      [-2, -10],
      [-2, -6],
      [-8, -6],
      [-8, -10],
    ].map(([x, y]) => V(x, y, h));
  if (!f.milling) plotLine(border(z), look().limit, true);
  if (offset) plotLine(border(z + offset), look().path, true);
  if (f.plan) {
    plotLine(
      f.plan.map((p) => V(...p)),
      f.pose ? look().path : look().blocked,
      true,
    );
  } else if (f.trace) {
    plotLine(
      f.trace.map((p) => V(p.x, p.y, p.z)),
      look().path,
      true,
    );
  }
  if (f.other) {
    const r = f.other[f.tick],
      self = f.trace[f.tick];
    const samePose = r.tool === self.tool && Math.hypot(r.x - self.x, r.y - self.y, r.z - self.z) < 0.01;
    if (!samePose) {
      const proxy = object(
        new THREE.SphereGeometry(r.tool_radius ?? (r.tool === "probe" ? 0.73 : 1.65), 24, 16),
        new THREE.MeshBasicMaterial({
          color: look().limit,
          wireframe: true,
          transparent: true,
          opacity: 0.38,
          depthTest: false,
        }),
        overlay,
      );
      proxy.position.set(r.x, r.y, r.z);
      proxy.renderOrder = 9;
      proxy.scale.z = r.tool_aspect ?? 1;
      if (f.pose) proxy.quaternion.copy(tool.quaternion);
    }
    if (
      f.other.every(
        (r, i) => Math.hypot(r.x - f.trace[i].x, r.y - f.trace[i].y, r.z - f.trace[i].z) < 0.01,
      )
    )
      return;
    plotLine(
      f.other.map((p) => V(p.x, p.y, p.z)),
      look().limit,
      true,
    );
  }
}
onLook(() => {
  for (const [name, target] of painted) target.color.setHex(look()[name]);
  for (const mesh of moving) if (mesh.userData.tag === 94) mesh.material.color.setHex(look().collar);
  if (trails) trails.material.color.setHex(look().fill);
  if (currentFrame) updateOverlay(currentFrame);
  configure();
  draw();
});
export function overlayOn(on) {
  visiblePlan = !!on;
  $("overlayToggle").setAttribute("aria-pressed", visiblePlan);
  $("overlayToggle").classList.toggle("on", visiblePlan);
  configure();
  draw();
}
$("overlayToggle").onclick = () => overlayOn(!visiblePlan);
$("labels").onclick = () => {
  showLabels = !showLabels;
  $("labels").setAttribute("aria-pressed", showLabels);
  $("labels").classList.toggle("on", showLabels);
  refreshScene();
};
$("full").onclick = async () => {
  try {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await $("scenePanel").requestFullscreen();
  } catch {
    $("scenePanel").classList.toggle("expanded");
  }
};
$("zoomin").onclick = () => {
  zoom = Math.max(0.23, zoom / 1.25);
  refreshScene();
};
$("zoomout").onclick = () => {
  zoom = Math.min(3, zoom * 1.25);
  refreshScene();
};
gl.onkeydown = (e) => {
  const key = e.key;
  if (!["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "-", "+", "=", "Home"].includes(key)) return;
  e.preventDefault();
  e.stopPropagation();
  if (key === "Home") return changeView(mode);
  if (key.startsWith("Arrow")) {
    const dx = (key === "ArrowLeft") - (key === "ArrowRight"),
      dy = (key === "ArrowDown") - (key === "ArrowUp");
    if (e.shiftKey) pan.addScaledVector(V(-dx, -dy, 0).applyQuaternion(cam.quaternion), heightMM * 0.06);
    else {
      yaw += dx * 0.105;
      pitch = Math.max(-1.25, Math.min(1.25, pitch + dy * 0.09));
    }
  } else zoom = Math.max(0.23, Math.min(3, zoom * (key === "-" ? 1.25 : 0.8)));
  refreshScene();
};
gl.addEventListener("webglcontextlost", (event) => {
  event.preventDefault();
  show("lost", true);
});
gl.addEventListener("webglcontextrestored", () => {
  show("lost", false);
  refreshScene();
});
const pointers = new Map();
let pinch;
gl.addEventListener("pointerdown", (e) => {
  pointers.set(e.pointerId, e);
  if (pointers.size === 2) {
    pinch = distance();
    drag = null;
  }
});
function distance() {
  const [a, b] = [...pointers.values()];
  return Math.max(1, Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY));
}
gl.addEventListener("pointermove", (e) => {
  if (!pointers.has(e.pointerId)) return;
  pointers.set(e.pointerId, e);
  if (pointers.size === 2) {
    const d = distance();
    zoom = Math.max(0.23, Math.min(3, (zoom * pinch) / d));
    pinch = d;
    dirty = true;
  }
});
for (const t of ["pointercancel", "pointerup", "lostpointercapture"])
  gl.addEventListener(t, (e) => pointers.delete(e.pointerId));
changeView("spine");
