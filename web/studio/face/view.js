// A face with everything under its skin. The file is made by scripts/build_studio_face.py.
import { onLook } from "./appearance.js";
import { furnish } from "./lamps.js";

const T = window.THREE;
const KINDS = {
  int16: Int16Array,
  int8: Int8Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
};
const CENTRE = [0, -62, -128]; // mm from the top of the head
const VIEW = 20; // degrees from the top to the bottom of the picture
// The face is opened to the person's left of the midline and in front of a slanting plane
// that runs from the neck up behind the ear. Each layer ends a little further in, mm.
const STEP = { skin: [0, 0], fat: [11, 6], smas: [24, 13] };
const BACK = [0, -0.7, 0.714, 112]; // the plane: a direction and how far behind the origin
const COLOURS = {
  skin: "#d9a487",
  dermis: "#d98c86",
  epidermis: "#a8694f",
  fat: "#eec05f",
  smas: "#d9cfc6",
  muscle: "#a8382f",
  artery: "#c4161c",
  vein: "#3457a6",
  nerve: "#f2d14e",
  gland: "#d79a6b",
  bone: "#e9dcc0",
  cartilage: "#a9c3d8",
  tooth: "#f4f0e6",
  eye: "#f4f4f5",
  loose: "#f5dda0",
};
export const colour = (name) => COLOURS[name];
/** What is shown on the opened side, from the outside to the bone. */
export const LAYERS = ["skin", "fat", "smas", "muscle", "vessel", "bone"];

function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  if (head.format !== "mental-sim.face/1") throw new Error("Unknown face");
  const open = (x) => new KINDS[x.type](buffer, 4 + size + x.at, x.n);
  const fill = (o) => Object.fromEntries(Object.entries(o).map(([k, v]) => [k, v?.type ? open(v) : v]));
  head.shared = fill(head.shared);
  head.people = head.people.map(fill);
  return head;
}

// One look for all tissue: the light of the room, its own grain, and the shade between parts.
// "window" is where the face is opened. A layer is gone there, what lies under it shows
// only there. The neck fades out.
function tissue(options, { grain = false, lips = false, window, under = false, wet = 0.35 } = {}) {
  const m = new T.MeshPhysicalMaterial({
    roughness: 0.55,
    clearcoat: wet,
    clearcoatRoughness: 0.42,
    envMapIntensity: 0.55,
    ...options,
  });
  m.onBeforeCompile = (s) => {
    s.uniforms.window = window;
    s.vertexShader = s.vertexShader
      .replace(
        "#include <common>",
        `#include <common>
        attribute float open;
        ${grain ? "attribute float grain;" : ""} ${lips ? "attribute float lips;" : ""}
        varying float vOpen, vGrain; varying vec3 vAt;`,
      )
      .replace(
        "#include <begin_vertex>",
        `#include <begin_vertex>
        vOpen = open; vAt = position * 0.01; vGrain = ${grain ? "grain" : lips ? "lips" : "0.0"};`,
      );
    s.fragmentShader = s.fragmentShader
      .replace(
        "#include <common>",
        `#include <common>
        uniform vec2 window;
        varying float vOpen, vGrain; varying vec3 vAt;
        float hash(vec3 p) { return fract(sin(dot(p, vec3(12.99, 78.23, 37.72))) * 43758.55); }
        float noise(vec3 p) {
          vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
          vec2 e = vec2(0.0, 1.0);
          return mix(mix(mix(hash(i), hash(i + e.yxx), f.x), mix(hash(i + e.xyx), hash(i + e.yyx), f.x), f.y),
            mix(mix(hash(i + e.xxy), hash(i + e.yxy), f.x), mix(hash(i + e.xyy), hash(i + e.yyy), f.x), f.y), f.z);
        }`,
      )
      .replace(
        "#include <clipping_planes_fragment>",
        `float inside = min(vAt.x - window.x, dot(vAt, vec3(${BACK.slice(0, 3).join(", ")})) + ${BACK[3].toFixed(1)} - window.y);
        float fade = smoothstep(-256.0, -214.0, vAt.z);
        if (inside ${under ? "<" : ">"} 0.0 || fade == 0.0) discard;`,
      )
      .replace("#include <dithering_fragment>", "#include <dithering_fragment>\ngl_FragColor *= fade;")
      .replace(
        "#include <color_fragment>",
        `#include <color_fragment>
        float mottle = noise(vAt * 0.35) * 0.6 + noise(vAt * 1.3) * 0.4;
        ${
          grain
            ? `float fibre = noise(vec3(vGrain * 46.0, dot(vAt, vec3(0.05)), 1.0)) * 0.6 + noise(vec3(vGrain * 120.0, dot(vAt, vec3(0.09)), 5.0)) * 0.4;
        diffuseColor.rgb *= mix(0.62, 1.22, fibre);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.86, 0.70, 0.64), 0.16 * smoothstep(0.62, 0.9, fibre));`
            : "diffuseColor.rgb *= mix(0.93, 1.06, mottle);"
        }
        ${lips ? "diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.86, 0.60, 0.60), vGrain);" : ""}
        diffuseColor.rgb *= mix(vec3(0.34, 0.20, 0.18), vec3(1.0), pow(vOpen, 0.9));
        if (!gl_FrontFacing) diffuseColor.rgb ${under ? "= diffuse * 0.8" : "*= 0.22"};`,
      );
  };
  m.customProgramCacheKey = () => `${grain}|${lips}|${under}`;
  return m;
}

export class Face {
  static async load(canvas, url) {
    const answer = await fetch(url);
    if (!answer.ok) throw new Error("No face");
    return new Face(canvas, unpack(await answer.arrayBuffer()));
  }

  constructor(canvas, data) {
    this.data = data;
    this.canvas = canvas;
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.scene = new T.Scene();
    furnish(this.renderer, this.scene);
    const key = new T.DirectionalLight(0xfff3e6, 2.1);
    key.position.set(-260, -420, 420);
    const fill = new T.DirectionalLight(0xdfe8ff, 0.5);
    fill.position.set(420, -260, 40);
    this.scene.add(key, fill);
    this.camera = new T.PerspectiveCamera(VIEW, 1, 20, 4000);
    this.camera.up.set(0, 0, 1);
    this.windows = Object.fromEntries(
      Object.keys(STEP).map((k) => [k, { value: new T.Vector2(1e6, 1e6) }]),
    );
    this.head = new T.Group();
    this.head.scale.setScalar(data.unit_mm);
    this.scene.add(this.head);
    const mesh = (name, faces, material, extra = {}) => {
      const g = new T.BufferGeometry();
      g.setIndex(new T.BufferAttribute(faces, 1));
      for (const [k, v] of Object.entries(extra)) g.setAttribute(k, new T.BufferAttribute(v, 1, true));
      const m = new T.Mesh(g, material);
      m.name = name;
      m.frustumCulled = false;
      this.head.add(m);
      return m;
    };
    const { shared } = data;
    const both = { side: T.DoubleSide };
    this.skin = mesh(
      "skin",
      shared.skin,
      tissue(
        {
          color: COLOURS.skin,
          roughness: 0.62,
          sheen: 0.35,
          sheenRoughness: 0.5,
          sheenColor: "#ff9d80",
        },
        { lips: true, window: this.windows.skin, wet: 0.16 },
      ),
      { lips: shared.lips },
    );
    this.fat = mesh(
      "fat",
      shared.skin,
      tissue({ color: COLOURS.fat, ...both }, { window: this.windows.fat }),
    );
    this.smas = mesh(
      "smas",
      shared.skin,
      tissue({ color: COLOURS.smas, ...both }, { window: this.windows.smas, wet: 0.5 }),
    );
    // The bodies stay one mesh per kind, so that a kind can be hidden.
    this.bodies = {};
    for (const group of ["muscle", "gland", "fat", "artery", "vein", "nerve"]) {
      const parts = data.structures.filter((s) => s.group === group);
      const faces = new Uint16Array(
        parts.reduce((n, s) => n + 3 * (s.triangles[1] - s.triangles[0]), 0),
      );
      let at = 0;
      for (const s of parts) {
        const piece = shared.bodies.subarray(3 * s.triangles[0], 3 * s.triangles[1]);
        faces.set(piece, at);
        at += piece.length;
      }
      this.bodies[group] = mesh(
        group,
        faces,
        tissue(
          { color: COLOURS[group], ...both },
          {
            grain: group === "muscle",
            window: ["muscle", "gland", "fat"].includes(group) ? this.windows.smas : this.windows.fat,
            under: true,
            wet: 0.6,
          },
        ),
        group === "muscle" ? { grain: shared.grain } : {},
      );
    }
    const bone = tissue(
      { vertexColors: true, roughness: 0.7, ...both },
      { window: this.windows.smas, under: true, wet: 0.1 },
    );
    this.hard = mesh("hard", shared.hard, bone);
    const tints = ["bone", "cartilage", "eye", "tooth"].map((k) => new T.Color(COLOURS[k]));
    const tone = new Float32Array(3 * shared.kind.length);
    shared.kind.forEach((k, i) => tints[Math.min(k, 3)].toArray(tone, 3 * i));
    this.hard.geometry.setAttribute("color", new T.BufferAttribute(tone, 3));
    // The cut itself: skin and fat in their own thickness.
    this.walls = { skin: "dermis", fat: "fat" };
    for (const [k, tone] of Object.entries(this.walls)) {
      const m = new T.Mesh(
        new T.BufferGeometry(),
        tissue({ color: COLOURS[tone], ...both }, { window: this.windows[k], under: true, wet: 0.5 }),
      );
      m.frustumCulled = false;
      this.head.add(m);
      this.walls[k] = m;
    }
    this.needle = new T.Group();
    const pin = (colour, opacity) =>
      new T.MeshBasicMaterial({ color: colour, transparent: true, opacity, depthTest: false });
    this.ring = new T.Mesh(new T.RingGeometry(1.9, 2.6, 40), pin(0xffffff, 0.95));
    this.shaft = new T.Mesh(new T.CylinderGeometry(0.28, 0.28, 1, 10), pin(0xffffff, 0.8));
    this.needle.add(this.ring, this.shaft);
    this.needle.renderOrder = 9;
    this.needle.visible = false;
    this.scene.add(this.needle);
    this.yaw = { now: 28, goal: 28 };
    this.pitch = { now: 2, goal: 2 };
    this.far = { now: 700, goal: 700 };
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    this.tick = this.tick.bind(this);
    onLook(() => this.wake());
    this.person(0);
    this.show("muscle", false);
  }

  /** Another face with the same anatomy. */
  person(i) {
    const p = (this.who = this.data.people[i]);
    const { skin_mm } = this.data.shared,
      n = p.skin.length / 3,
      u = this.data.unit_mm;
    const under = (mm) => {
      const out = new Float32Array(3 * n);
      for (let i = 0; i < n; i++)
        for (let k = 0; k < 3; k++)
          out[3 * i + k] = p.skin[3 * i + k] + (p.down[3 * i + k] / 127) * mm[i];
      return out;
    };
    this.surfaces = { skin: p.skin, fat: under(skin_mm), smas: under(p.smas_mm) };
    const give = (m, at, open) => {
      m.geometry.setAttribute("position", new T.BufferAttribute(at, 3));
      m.geometry.setAttribute("open", new T.BufferAttribute(open, 1, true));
      m.geometry.deleteAttribute("normal");
      m.geometry.computeVertexNormals();
    };
    give(this.skin, p.skin, p.skin_open);
    give(this.fat, this.surfaces.fat, p.skin_open);
    give(this.smas, this.surfaces.smas, p.skin_open);
    for (const m of Object.values(this.bodies)) give(m, p.bodies, p.bodies_open);
    give(this.hard, p.hard, p.hard_open);
    this.unit = u;
    if (this.layer) this.show(this.layer, this.whole);
    this.wake();
  }

  /** Opens the left half, or the whole face, down to a layer. */
  show(layer, whole) {
    this.layer = layer;
    this.whole = whole;
    const depth = LAYERS.indexOf(layer);
    ["skin", "fat", "smas"].forEach((k, i) => {
      const [side, back] = STEP[k];
      if (depth > i) this.windows[k].value.set(whole ? -1e6 : side, back);
      else this.windows[k].value.set(1e6, 1e6);
    });
    this.fat.visible = this.smas.visible = depth > 0;
    for (const k of ["muscle", "gland", "fat"]) this.bodies[k].visible = depth === 3;
    for (const k of ["artery", "vein", "nerve"]) this.bodies[k].visible = depth === 3 || depth === 4;
    this.hard.visible = depth > 2;
    this.wall("skin", depth > 0, "skin", "fat");
    this.wall("fat", depth > 1, "fat", "smas");
    this.wake();
  }

  /** The face of a cut: where its two planes cross the skin, from one layer down to the next. */
  wall(k, on, above, below) {
    const m = this.walls[k];
    m.visible = on;
    if (!on) return;
    const f = this.data.shared.skin,
      a = this.surfaces[above],
      b = this.surfaces[below],
      at = [];
    const planes = [
      [1, 0, 0, -STEP[k][0] - 0.05],
      [...BACK.slice(0, 3), BACK[3] - STEP[k][1] - 0.05],
    ];
    for (const n of this.whole ? planes.slice(1) : planes) {
      const off = new Float32Array(a.length / 3);
      for (let i = 0; i < off.length; i++)
        off[i] = (n[0] * a[3 * i] + n[1] * a[3 * i + 1] + n[2] * a[3 * i + 2]) * this.unit + n[3];
      for (let t = 0; t < f.length; t += 3) {
        const ends = [];
        for (let c = 0; c < 3; c++) {
          const i = f[t + c],
            j = f[t + ((c + 1) % 3)];
          if (off[i] > 0 === off[j] > 0) continue;
          const w = off[i] / (off[i] - off[j]);
          ends.push([a, b].map((v) => [0, 1, 2].map((x) => v[3 * i + x] * (1 - w) + v[3 * j + x] * w)));
        }
        if (ends.length < 2) continue;
        const [[p, q], [r, u]] = ends;
        at.push(...p, ...q, ...u, ...p, ...u, ...r);
      }
    }
    m.geometry.dispose();
    m.geometry = new T.BufferGeometry();
    m.geometry.setAttribute("position", new T.Float32BufferAttribute(at, 3));
    m.geometry.setAttribute(
      "open",
      new T.Float32BufferAttribute(new Float32Array(at.length / 3).fill(1), 1),
    );
    m.geometry.computeVertexNormals();
  }

  resize(wide, high) {
    this.size = { wide, high };
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(wide, high, false);
    this.camera.aspect = wide / high;
    this.camera.updateProjectionMatrix();
    this.wake();
  }

  turn(yaw, pitch) {
    this.yaw.goal += yaw;
    this.pitch.goal = Math.max(-45, Math.min(50, this.pitch.goal + pitch));
    this.wake();
  }

  /** Turns so that a place looks at the eye. */
  face(place) {
    const n = place.down.map((x) => -x);
    const yaw = (Math.atan2(n[0], -n[1]) * 180) / Math.PI;
    this.yaw.goal += yaw - this.yaw.goal - 360 * Math.round((yaw - this.yaw.goal) / 360);
    this.pitch.goal = Math.max(-12, Math.min(24, (Math.asin(n[2]) * 180) / Math.PI));
    this.wake();
  }

  closer(factor) {
    this.far.goal = Math.max(210, Math.min(1000, this.far.goal * factor));
    this.wake();
  }

  wake() {
    if (this.size && !this.waiting) this.waiting = requestAnimationFrame(this.tick);
  }

  tick(now) {
    this.waiting = 0;
    const dt = Math.min((now - (this.last ?? now - 16)) / 1000, 0.05);
    this.last = now;
    const follow = this.still ? 1 : 1 - Math.exp(-dt / 0.12);
    let moving = false;
    for (const v of [this.yaw, this.pitch, this.far]) {
      if (Math.abs(v.goal - v.now) < 0.02) v.now = v.goal;
      else {
        v.now += (v.goal - v.now) * follow;
        moving = true;
      }
    }
    this.draw();
    if (moving) this.wake();
    else this.last = null;
  }

  draw() {
    const a = (this.yaw.now * Math.PI) / 180,
      b = (this.pitch.now * Math.PI) / 180;
    // Nearer than a whole head, the picture follows the place that was chosen.
    const near = Math.max(0, Math.min(1, (620 - this.far.now) / 320));
    const to = new T.Vector3(...CENTRE);
    if (this.place) to.lerp(new T.Vector3(...this.place.at), near);
    const narrow = Math.max(1, 0.8 / this.camera.aspect);
    const off = new T.Vector3(Math.sin(a) * Math.cos(b), -Math.cos(a) * Math.cos(b), Math.sin(b));
    this.camera.position.copy(to).addScaledVector(off, this.far.now * narrow);
    this.camera.lookAt(to);
    this.renderer.render(this.scene, this.camera);
  }

  /** The place of the skin under a point of the picture, also where the skin is taken away. */
  pick(x, y) {
    const { wide, high } = this.size;
    const ray = new T.Raycaster();
    ray.setFromCamera(new T.Vector2((2 * x) / wide - 1, 1 - (2 * y) / high), this.camera);
    const hit = this.cross(ray.ray.origin.toArray(), ray.ray.direction.toArray(), this.skin.geometry);
    if (!hit.length) return null;
    const { t, face } = hit.reduce((a, b) => (a.t < b.t ? a : b));
    const at = ray.ray.at(t, new T.Vector3()).toArray();
    const corners = [0, 1, 2].map((k) => this.data.shared.skin[3 * face + k]);
    return this.at(corners, this.shares(corners, at));
  }

  shares(corners, at) {
    const p = corners.map(
      (i) => new T.Vector3(...[0, 1, 2].map((k) => this.who.skin[3 * i + k] * this.unit)),
    );
    const w = new T.Triangle(...p).getBarycoord(new T.Vector3(...at), new T.Vector3());
    return w.toArray();
  }

  /** A place on the skin of whoever is shown. */
  at(corners, share) {
    const { who, unit } = this,
      s = this.data.shared;
    const mix = (a, n = 1) =>
      Array.from({ length: n }, (_, k) =>
        corners.reduce((sum, i, j) => sum + share[j] * a[n * i + k], 0),
      );
    const d = mix(who.down, 3),
      size = Math.hypot(...d);
    return {
      corners,
      share,
      at: mix(who.skin, 3).map((x) => x * unit),
      down: d.map((x) => x / size),
      epidermis: mix(s.epidermis_um)[0] / 1000,
      skin: mix(s.skin_mm)[0] * unit,
      smas: mix(who.smas_mm)[0] * unit,
      bridged: mix(who.hard_mm)[0] * unit,
    };
  }

  /** Every crossing of a ray with a mesh: distance in mm and number of the triangle. */
  cross(from, way, geometry, first = 0, last = Infinity) {
    const v = geometry.attributes.position.array,
      f = geometry.index.array,
      u = this.unit,
      out = [];
    const o = from.map((x) => x / u);
    for (let t = 3 * first; t < Math.min(f.length, 3 * last); t += 3) {
      const a = 3 * f[t],
        b = 3 * f[t + 1],
        c = 3 * f[t + 2];
      const ux = v[b] - v[a],
        uy = v[b + 1] - v[a + 1],
        uz = v[b + 2] - v[a + 2],
        wx = v[c] - v[a],
        wy = v[c + 1] - v[a + 1],
        wz = v[c + 2] - v[a + 2];
      const px = way[1] * wz - way[2] * wy,
        py = way[2] * wx - way[0] * wz,
        pz = way[0] * wy - way[1] * wx;
      const det = ux * px + uy * py + uz * pz;
      if (Math.abs(det) < 1e-9) continue;
      const sx = o[0] - v[a],
        sy = o[1] - v[a + 1],
        sz = o[2] - v[a + 2];
      const p = (sx * px + sy * py + sz * pz) / det;
      if (p < 0 || p > 1) continue;
      const qx = sy * uz - sz * uy,
        qy = sz * ux - sx * uz,
        qz = sx * uy - sy * ux;
      const q = (way[0] * qx + way[1] * qy + way[2] * qz) / det;
      if (q < 0 || p + q > 1) continue;
      const r = ((wx * qx + wy * qy + wz * qz) / det) * u;
      if (r > 0) out.push({ t: r, face: t / 3 });
    }
    return out;
  }

  /** What a needle would pass at a place, from the surface to the first hard part. */
  stack(place) {
    const { at, down } = place;
    const out = [
      { kind: "epidermis", from: 0, to: place.epidermis },
      { kind: "dermis", from: place.epidermis, to: place.skin },
      { kind: "fat", from: place.skin, to: place.smas },
      { kind: "smas", from: place.smas, to: place.smas },
    ];
    const hits = this.cross(at, down, this.hard.geometry).filter((h) => h.t < 42);
    const end = hits.length ? hits.reduce((a, b) => (a.t < b.t ? a : b)) : null;
    const kind = end && this.data.shared.kind[this.data.shared.hard[3 * end.face]];
    const floor = end && end.t < place.bridged + 8 ? end.t : place.bridged;
    const all = new T.BufferGeometry();
    all.setAttribute("position", this.bodies.muscle.geometry.attributes.position);
    all.setIndex(new T.BufferAttribute(this.data.shared.bodies, 1));
    const found = [];
    for (const s of this.data.structures) {
      const t = this.cross(at, down, all, ...s.triangles).map((h) => h.t);
      t.sort((a, b) => a - b);
      if (t.length < 2 || t[0] > floor) continue;
      found.push({ kind: s.group, body: s, from: t[0], to: Math.min(t[t.length - 1], floor) });
    }
    found.sort((a, b) => a.from - b.from);
    out.push({ kind: "loose", from: place.smas, to: Math.max(floor, place.smas) }, ...found);
    out.push({
      kind: end && floor === end.t ? ["bone", "cartilage", "eye", "tooth"][Math.min(kind, 3)] : "none",
      from: floor,
      to: floor,
    });
    return out;
  }

  /** Vessels and nerves beside a place: how far aside and how deep, mm. The nearest first. */
  beside(place, reach = 12) {
    const v = this.who.bodies,
      u = this.unit,
      out = [];
    for (const s of this.data.structures) {
      if (!["artery", "vein", "nerve"].includes(s.group)) continue;
      let best = null;
      for (let i = s.points[0]; i < s.points[1]; i++) {
        const d = [0, 1, 2].map((k) => v[3 * i + k] * u - place.at[k]);
        const deep = d.reduce((sum, x, k) => sum + x * place.down[k], 0);
        const aside = Math.hypot(...d.map((x, k) => x - deep * place.down[k]));
        const here = deep > -3 && deep < place.bridged + 8; // not on the far side of the head
        if (here && (!best || aside < best.aside)) best = { aside, deep };
      }
      if (best && best.aside < reach) out.push({ body: s, ...best });
    }
    return out.sort((a, b) => a.aside - b.aside);
  }

  /** Puts the needle at a place. */
  mark(place, deep) {
    this.place = place;
    const at = new T.Vector3(...place.at),
      down = new T.Vector3(...place.down);
    this.ring.position.copy(at).addScaledVector(down, -0.6);
    this.ring.quaternion.setFromUnitVectors(new T.Vector3(0, 0, 1), down.clone().negate());
    this.shaft.scale.y = deep + 14;
    this.shaft.position.copy(at).addScaledVector(down, (deep - 14) / 2);
    this.shaft.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), down);
    this.needle.visible = true;
    this.wake();
  }
}
