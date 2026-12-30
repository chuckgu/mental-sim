// The caps reuse each live mesh as a stencil. This includes both L4 pieces
// and the cut faces, so a removed voxel cannot reappear as bone on the plane.
import { L } from "./locales.js";
import { $, show, fmt } from "./ui.js";
import { look, onLook } from "./appearance.js";
import { hasNet, porous } from "./struts.js";

const V = (x, y, z) => new THREE.Vector3(x, y, z);
function decode(s, Type = Uint8Array) {
  return new Type(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer);
}
function dispose(group) {
  for (const o of [...group.children]) {
    o.removeFromParent();
    if (!o.userData.borrowed) {
      o.geometry.dispose();
      o.material.map?.dispose();
      o.material.dispose();
      if (o.isInstancedMesh) o.dispose();
    }
  }
}
function slice(data, y, color, heat = false) {
  const {
    width: w,
    height: h,
    origin_mm: [x0, z0],
    step_mm: s,
  } = data;
  const geo = new THREE.PlaneGeometry(w * s, h * s);
  const mat = new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide });
  if (color === 0xffffff) {
    const pixels = decode(data.pixels, heat ? Float32Array : Uint8Array);
    const rgba = new Uint8Array(4 * w * h);
    for (let i = 0; i < pixels.length; i++) {
      if (heat) {
        const t = Math.min(1, pixels[i] / 2.4);
        rgba[4 * i] = 255;
        rgba[4 * i + 1] = Math.round(47 + 202 * t * t);
        rgba[4 * i + 2] = Math.round(14 + 80 * t * t * t);
        rgba[4 * i + 3] = Math.round(185 * Math.min(1, t * 1.9));
      } else {
        // Windowed attenuation is illustrative. No material class is inferred.
        const a = Math.pow(pixels[i] / 255, 0.73);
        rgba[4 * i] = Math.round(120 + 134 * a);
        rgba[4 * i + 1] = Math.round(87 + 150 * a);
        rgba[4 * i + 2] = Math.round(68 + 142 * a);
        rgba[4 * i + 3] = 255;
      }
    }
    const map = new THREE.DataTexture(rgba, w, h, THREE.RGBAFormat);
    map.colorSpace = THREE.SRGBColorSpace;
    map.minFilter = map.magFilter = THREE.LinearFilter;
    map.needsUpdate = true;
    mat.map = map;
  }
  const mesh = new THREE.Mesh(geo, mat);
  mesh.rotation.x = Math.PI / 2;
  mesh.position.set(x0 + ((w - 1) * s) / 2, y, z0 + ((h - 1) * s) / 2);
  mesh.frustumCulled = false;
  return mesh;
}

export function cutaway(scene, plane, renderer) {
  const caps = new THREE.Group(),
    goal = new THREE.Group(),
    fluid = new THREE.Group();
  scene.add(caps, goal, fluid);
  const stencil = renderer.getContext().getContextAttributes().stencil;
  const stenciler = (side, op) =>
    new THREE.MeshBasicMaterial({
      side,
      depthWrite: false,
      depthTest: false,
      colorWrite: false,
      clippingPlanes: [plane],
      stencilWrite: true,
      stencilFunc: THREE.AlwaysStencilFunc,
      stencilFail: op,
      stencilZFail: op,
      stencilZPass: op,
    });
  const front = stenciler(THREE.FrontSide, THREE.DecrementWrapStencilOp);
  const back = stenciler(THREE.BackSide, THREE.IncrementWrapStencilOp);
  onLook(() => goal.children.forEach((voxels) => voxels.material.color.setHex(look().path)));
  let frame = null,
    meshSet = null;
  function rebuildCaps() {
    const d = frame.fields;
    let order = -130;
    for (const [label, color] of [
      [23, 0xffffff],
      [71, 0xad5245],
      [63, 0xc9ac59],
      [50, 0x64add8],
      [53, 0xffcc5a],
    ]) {
      const parts = meshSet.filter((o) => (o.userData.tag < 50 ? 23 : o.userData.tag) === label);
      if (!parts.length) continue;
      for (const material of [back, front]) {
        for (const part of parts) {
          const m = new THREE.Mesh(part.geometry, material);
          m.renderOrder = order;
          m.userData = { borrowed: true, label };
          caps.add(m);
        }
        order++;
      }
      const cap = slice(d.ct, d.y_mm, color);
      if (label === 23 && frame.milling && hasNet()) porous(cap.material, true);
      Object.assign(cap.material, {
        stencilWrite: true,
        stencilRef: 0,
        stencilFunc: THREE.NotEqualStencilFunc,
        stencilFail: THREE.ReplaceStencilOp,
        stencilZFail: THREE.ReplaceStencilOp,
        stencilZPass: THREE.ReplaceStencilOp,
      });
      cap.renderOrder = order++;
      cap.userData.label = label;
      cap.onAfterRender = (r) => r.clearStencil();
      caps.add(cap);
    }
  }
  function set(next, parts) {
    frame = next;
    meshSet = parts;
    [caps, goal, fluid].forEach(dispose);
    const data = frame.fields;
    $("response").hidden = !data?.vessels;
    $("gl").dataset.sectionY = String(data?.y_mm ?? "");
  }
  function showMode(mode, hidden, plan) {
    const data = frame?.fields;
    const section = ["cut", "interface", "response"].includes(mode);
    caps.visible = section && !!data?.ct && stencil;
    if (caps.visible && !caps.children.length) rebuildCaps();
    caps.children.forEach((o) => (o.visible = !hidden.has(o.userData.label)));
    const trace = !!data?.vessels && mode === "response";
    fluid.visible = trace;
    if (trace && !fluid.children.length) buildFlow(fluid, data);
    show("flowKey", trace);
    goal.visible = !!(data?.goal && plan && !hidden.has(23) && ["detail", "cut"].includes(mode));
    if (goal.visible && !goal.children.length) buildGoal(goal, data.goal);
    show("goalKey", goal.visible);
    $("gl").dataset.caps = caps.visible ? "on" : "off";
    $("gl").dataset.flow = trace ? "on" : "off";
  }
  return { set, showMode };
}
function buildGoal(group, { origin_mm: origin, step_mm: s, ijk_live: encoded }) {
  const points = decode(encoded);
  let remaining = 0;
  for (let i = 3; i < points.length; i += 4) remaining += points[i];
  const n = points.length / 4;
  $("goalKey").textContent = L("남은 목표 골 ", "Target remaining ") + remaining + " / " + n;
  if (remaining === 0) return;
  const geom = new THREE.BoxGeometry(s * 0.76, s * 0.76, s * 0.76);
  const m = new THREE.MeshBasicMaterial({
    color: look().path,
    opacity: 0.19,
    depthWrite: false,
    depthTest: false,
    transparent: true,
    side: THREE.FrontSide,
  });
  const voxels = new THREE.InstancedMesh(geom, m, remaining);
  const transform = new THREE.Matrix4();
  let j = 0;
  for (let i = 0; i < points.length; i += 4) {
    if (!points[i + 3]) continue;
    transform.makeTranslation(
      origin[0] + points[i] * s,
      origin[1] + points[i + 1] * s,
      origin[2] + points[i + 2] * s,
    );
    voxels.setMatrixAt(j++, transform);
  }
  voxels.renderOrder = 6;
  group.add(voxels);
}

function buildFlow(group, data) {
  // Show the pressure graph through the cut face, even where a branch runs
  // behind the sample plane. Only particles and temperature use local depth.
  const overlay = (t = 1) =>
    new THREE.MeshBasicMaterial({ transparent: true, opacity: t, depthWrite: false, depthTest: false });
  const nodes = data.vessels;
  const edges = data.edges;
  const links = new THREE.InstancedMesh(
    new THREE.CylinderGeometry(0.052, 0.052, 1, 10),
    overlay(0.9),
    edges.length,
  );
  const beads = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 10), overlay(), nodes.length);
  const unit = V(0, 1, 0);
  const matrix = new THREE.Matrix4(),
    q = new THREE.Quaternion();
  const states = nodes.map((v, i) => {
    const [x, y, z, open, seal, p] = v;
    const color = new THREE.Color(0x923449).lerp(new THREE.Color(0xe66a71), Math.min(1, p));
    if (open) color.setHex(seal >= 0.8 ? 0x67ecd3 : 0xff383f);
    const radius = open ? 0.117 : 0.073;
    const point = V(x, y, z);
    matrix.compose(point, q, V(radius, radius, radius));
    beads.setMatrixAt(i, matrix);
    beads.setColorAt(i, color);
    return { point, color };
  });
  edges.forEach(([a, b], i) => {
    const source = states[a].point,
      tip = states[b].point;
    const delta = tip.clone().sub(source),
      length = delta.length();
    q.setFromUnitVectors(unit, delta.normalize());
    matrix.compose(source.clone().lerp(tip, 0.5), q, V(1, length, 1));
    links.setMatrixAt(i, matrix);
    links.setColorAt(i, states[b].color);
  });
  links.renderOrder = 4;
  beads.renderOrder = 5;
  group.add(links, beads);
  const parcels = decode(data.xyz_mass_kind_radius, Float32Array);
  if (parcels.length) {
    const grains = new THREE.InstancedMesh(
      new THREE.IcosahedronGeometry(1, 0),
      overlay(0.49),
      parcels.length / 6,
    );
    grains.material.depthTest = true;
    const debris = new THREE.Color(0xfbe3b9),
      dye = new THREE.Color(0xe7484f);
    q.identity();
    for (let i = 0; i < parcels.length; i += 6) {
      const [x, y, z, mass, kind, r] = parcels.subarray(i, i + 6);
      const size = r * Math.min(0.16, 0.45 * Math.cbrt(Math.max(0, mass)));
      matrix.compose(V(x, y, z), q, V(size, size, size));
      grains.setMatrixAt(i / 6, matrix);
      grains.setColorAt(i / 6, kind ? dye : debris);
    }
    grains.renderOrder = 2;
    group.add(grains);
  }
  if (data.heat) {
    const heat = slice(data.heat, data.y_mm, 0xffffff, true);
    Object.assign(heat.material, {
      transparent: true,
      depthWrite: false,
      polygonOffset: true,
      polygonOffsetFactor: -1,
      polygonOffsetUnits: -1,
    });
    heat.renderOrder = 3;
    group.add(heat);
  }
  const open = nodes.filter((v) => v[3]);
  $("flowOpen").textContent = String(open.filter((v) => v[4] < 0.8).length);
  $("flowSeal").textContent = String(open.filter((v) => v[4] >= 0.8).length);
  $("flowRate").textContent = fmt(data.flow_au_s, 2);
  $("gl").dataset.particles = String(parcels.length / 6);
}
