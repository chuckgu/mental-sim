// The body of the first page: a skin of glass around the skeleton, with the parts that
// have a bench lit. The mesh is made by scripts/build_studio_body.py.
const T = window.THREE;
const KINDS = { int16: Int16Array, int8: Int8Array, uint8: Uint8Array, uint32: Uint32Array };
const VIEW = 21; // degrees from the top to the bottom of the picture
const TALL = 1.98; // m, the body with some air around it
// Where the body turns to show a region, and how much of it answers to the pointer.
export const REGIONS = {
  lumbar: { yaw: 152, wide: 0.085, high: 0.13, near: 0.52 },
  face: { yaw: 22, wide: 0.085, high: 0.125, near: 0.62 },
};
const LOOKS = {
  light: { bone: "#f4e8d2", disc: "#93a5bb", dim: "#7f8aa0", rim: "#c3cfe6", glass: "#b9c6e2" },
  dark: { bone: "#f4e6ca", disc: "#a39c8c", dim: "#8a8377", rim: "#d8ccb4", glass: "#d2c6ae" },
};
const GLOW = "#ffcf96";
const FLESH = "#d8a78d";

function unpack(buffer) {
  const size = new DataView(buffer).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, size)));
  if (head.format !== "mental-sim.body/1") throw new Error("Unknown body");
  const parts = {};
  for (const [name, arrays] of Object.entries(head.parts)) {
    const g = new T.BufferGeometry();
    const read = (k) => new KINDS[arrays[k].type](buffer, 4 + size + arrays[k].at, arrays[k].n);
    g.setAttribute("position", new T.BufferAttribute(read("at"), 3));
    g.setAttribute("normal", new T.BufferAttribute(read("normal"), 3, true));
    g.setAttribute("open", new T.BufferAttribute(read("open"), 1, true));
    g.setAttribute("region", new T.BufferAttribute(read("region"), 1));
    g.setIndex(new T.BufferAttribute(read("face"), 1));
    parts[name] = g;
  }
  // In the archive x is to the left of the person, y to the back and z up, in mm.
  const at = (p) => p.map((v, i) => (v - head.middle[i]) / 1000);
  const regions = Object.fromEntries(
    Object.entries(head.regions).map(([k, p]) => [k, (([x, y, z]) => new T.Vector3(x, z, -y))(at(p))]),
  );
  return { parts, regions, scale: head.scale_mm / 1000 };
}

const SHARED = `
  uniform vec3 key, fill, lamp, glow;
  varying vec3 vN, vV, vL;
  varying float vOpen, vRegion;
  // What the region that is chosen gives to its surroundings, as if a lamp were in it.
  float lent(vec3 n) {
    float r = length(vL);
    return exp(-r * r * 46.0) * (0.45 + 0.55 * max(dot(n, vL / max(r, 1e-4)), 0.0));
  }
`;
const VERTEX = `
  attribute float open, region;
  ${SHARED}
  void main() {
    vec4 p = modelViewMatrix * vec4(position, 1.0);
    vN = normalize(normalMatrix * normal);
    vV = normalize(-p.xyz);
    vL = lamp - p.xyz;
    vOpen = open;
    vRegion = region;
    gl_Position = projectionMatrix * p;
  }
`;
// Bone in its own colour where a bench is. The rest of the skeleton stays in the shade.
const BONE = `
  ${SHARED}
  uniform vec3 bone, disc, dim, rim;
  uniform float lumbar, rest;
  void main() {
    vec3 n = normalize(vN), v = normalize(vV);
    float kind = vRegion;
    float gristle = step(31.5, kind);
    kind -= 32.0 * gristle;
    float disk = step(15.5, kind);
    kind -= 16.0 * disk;
    float on = step(0.5, kind) * lumbar;
    float shade = pow(vOpen, 1.5);
    float a = max(dot(n, key), 0.0), b = max(dot(n, fill), 0.0);
    float sky = 0.5 + 0.5 * n.y;
    float edge = pow(1.0 - max(dot(n, v), 0.0), 3.5);
    float gloss = pow(max(dot(n, normalize(key + v)), 0.0), 36.0);
    vec3 own = mix(bone, disc, disk);
    vec3 lit = own * (0.10 + 0.16 * sky + 1.15 * a + 0.30 * b + 0.14 * gloss) * shade;
    vec3 quiet = dim * (0.022 + 0.050 * sky + 0.235 * a + 0.075 * b) * shade + rim * edge * 0.12 * shade;
    quiet += glow * lent(n) * 0.30 * shade;
    gl_FragColor = vec4(mix(quiet * rest * (1.0 - 0.3 * gristle), lit, on), 1.0);
    #include <colorspace_fragment>
  }
`;
// The skin shows where it turns away from the eye, as glass does.
const SKIN = `
  ${SHARED}
  uniform vec3 glass, flesh;
  uniform float face, strength;
  void main() {
    vec3 n = normalize(vN);
    float edge = pow(1.0 - abs(dot(n, normalize(vV))), 2.6);
    float a = max(dot(n, key), 0.0), b = max(dot(n, fill), 0.0);
    float shape = (0.15 + 0.85 * a + 0.4 * b) * (0.3 + 0.7 * vOpen);
    float on = face * vRegion / 255.0;
    float warm = lent(-n) * (1.0 - face);
    vec3 colour = mix(glass * (0.25 + 0.75 * shape), flesh * (0.10 + 0.75 * shape), on);
    colour = mix(colour, glow, 0.8 * warm);
    float alpha = strength * (0.045 + 0.11 * shape + 0.64 * edge * (0.35 + 0.65 * vOpen) + 0.07 * warm);
    gl_FragColor = vec4(colour, mix(alpha, 0.94, on));
    #include <colorspace_fragment>
  }
`;
const POOL = `
  varying vec2 vAt;
  uniform vec3 glass;
  uniform float strength;
  void main() {
    float r = length(vAt);
    float foot = smoothstep(0.34, 0.05, length(vAt * vec2(1.0, 1.35)));
    float light = pow(max(1.0 - r, 0.0), 2.2) * 0.16;
    gl_FragColor = vec4(mix(glass * 0.6, vec3(0.0), foot), strength * mix(light, 0.55, foot * 0.8));
    #include <colorspace_fragment>
  }
`;

export class Body {
  static async load(canvas, url) {
    const answer = await fetch(url);
    if (!answer.ok) throw new Error("No body");
    return new Body(canvas, unpack(await answer.arrayBuffer()));
  }

  constructor(canvas, { parts, regions, scale }) {
    this.canvas = canvas;
    this.regions = regions;
    this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.camera = new T.PerspectiveCamera(VIEW, 1, 0.05, 30);
    this.still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    const colour = () => ({ value: new T.Color() });
    this.u = {
      key: { value: new T.Vector3(-0.5, 0.62, 0.6).normalize() },
      fill: { value: new T.Vector3(0.86, 0.05, 0.28).normalize() },
      bone: colour(),
      disc: colour(),
      dim: colour(),
      rim: colour(),
      glass: colour(),
      flesh: { value: new T.Color(FLESH) },
      glow: { value: new T.Color(GLOW) },
      lamp: { value: new T.Vector3() },
      lumbar: { value: 1 },
      face: { value: 0 },
      rest: { value: 1 },
      strength: { value: 1 },
    };
    const shade = (fragmentShader, more = {}) =>
      new T.ShaderMaterial({ uniforms: this.u, vertexShader: VERTEX, fragmentShader, ...more });
    const figure = new T.Group();
    figure.matrixAutoUpdate = false;
    figure.matrix.set(scale, 0, 0, 0, 0, 0, scale, 0, 0, -scale, 0, 0, 0, 0, 0, 1);
    const add = (geometry, material, order) => {
      const mesh = new T.Mesh(geometry, material);
      mesh.renderOrder = order;
      mesh.frustumCulled = false;
      figure.add(mesh);
      return mesh;
    };
    add(parts.bones, shade(BONE), 0);
    // First only its depth, so that the nearest layer of the skin alone is drawn.
    const veil = shade("void main() { gl_FragColor = vec4(0.0); }", { colorWrite: false });
    this.skin = [
      add(parts.skin, veil, 2),
      add(parts.skin, shade(SKIN, { transparent: true, depthWrite: false }), 3),
    ];
    this.turned = new T.Group();
    this.turned.add(figure);
    const pool = new T.Mesh(
      new T.PlaneGeometry(1.5, 1.5),
      new T.ShaderMaterial({
        uniforms: this.u,
        vertexShader:
          "varying vec2 vAt; void main() { vAt = uv * 2.0 - 1.0; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
        fragmentShader: POOL,
        transparent: true,
        depthWrite: false,
      }),
    );
    pool.rotation.x = -Math.PI / 2;
    pool.position.y = -0.861;
    pool.renderOrder = 1;
    this.scene = new T.Scene();
    this.scene.add(this.turned, pool);
    this.yaw = { now: REGIONS.lumbar.yaw, goal: REGIONS.lumbar.yaw };
    this.lit = { lumbar: 1, face: 0 };
    this.zoom = 0; // from the whole body to the region that is entered
    this.aimed = "lumbar";
    this.watcher = () => {};
    this.tick = this.tick.bind(this);
  }

  look(theme) {
    for (const [k, v] of Object.entries(LOOKS[theme])) this.u[k].value.set(v);
    this.wake();
  }

  /** `edge` is what the labels leave free on the right, px. */
  resize(wide, high, edge = 0) {
    this.size = { wide, high, edge };
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(wide, high, false);
    this.camera.aspect = wide / high;
    this.wake();
  }

  aim(region) {
    this.aimed = region;
    const turn = REGIONS[region].yaw - this.yaw.goal;
    this.yaw.goal += turn - 360 * Math.round(turn / 360);
    this.lit = { lumbar: region === "lumbar" ? 1 : 0.34, face: region === "face" ? 0.9 : 0 };
    this.wake();
  }

  turn(degrees) {
    this.yaw.goal += degrees;
    this.wake();
  }

  /** Flies to the region. Resolves when it has arrived. */
  enter(region) {
    this.aim(region);
    if (this.still) return Promise.resolve();
    return new Promise((done) => {
      this.flight = { from: performance.now(), done };
      this.wake();
    });
  }

  reset() {
    this.zoom = 0;
    this.flight = null;
    this.wake();
  }

  wake() {
    if (!this.size || this.waiting) return;
    this.waiting = requestAnimationFrame(this.tick);
  }

  tick(now) {
    this.waiting = 0;
    const dt = Math.min((now - (this.last ?? now - 16)) / 1000, 0.05);
    this.last = now;
    const follow = this.still ? 1 : 1 - Math.exp(-dt / 0.16);
    let moving = false;
    const near = (from, to, eps) => {
      if (Math.abs(to - from) < eps) return to;
      moving = true;
      return from + (to - from) * follow;
    };
    this.yaw.now = near(this.yaw.now, this.yaw.goal, 0.02);
    for (const k of ["lumbar", "face"]) this.u[k].value = near(this.u[k].value, this.lit[k], 0.004);
    if (this.flight) {
      const t = Math.min((now - this.flight.from) / 1150, 1);
      this.zoom = t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2;
      moving = t < 1;
    }
    this.draw();
    if (moving) this.wake();
    else this.last = null;
    if (this.flight && this.zoom === 1) {
      const { done } = this.flight;
      this.flight = null;
      done();
    }
  }

  draw() {
    const { wide, high, edge } = this.size,
      half = Math.tan((VIEW * Math.PI) / 360);
    this.turned.rotation.y = (this.yaw.now * Math.PI) / 180;
    this.turned.updateMatrixWorld();
    const there = this.regions[this.aimed].clone().applyMatrix4(this.turned.matrixWorld);
    const far = Math.max(TALL / 2 / half, 0.5 / half / Math.min(this.camera.aspect, 1));
    const z = this.zoom;
    // Evenly in the size of the picture, not in metres.
    const away = far ** (1 - z) * (REGIONS[this.aimed].near * 1.6) ** z;
    const target = new T.Vector3().lerp(there, z);
    this.camera.position.set(target.x, target.y + 0.06 * (1 - z) * away * 0.2, target.z + away);
    this.camera.lookAt(target);
    this.camera.setViewOffset(wide, high, (edge / 2) * (1 - z), 0, wide, high);
    this.u.strength.value = Math.max(1 - 1.5 * z, 0);
    this.skin.forEach((m) => (m.visible = z < 0.66));
    this.u.rest.value = 1 - 0.55 * z;
    this.camera.updateMatrixWorld();
    this.u.lamp.value.copy(there).applyMatrix4(this.camera.matrixWorldInverse);
    this.renderer.render(this.scene, this.camera);
    this.watcher(z);
  }

  /** Where a region is in the picture, px, with the size of what answers there. */
  place(region) {
    const at = this.regions[region].clone().applyMatrix4(this.turned.matrixWorld);
    const p = at.clone().project(this.camera),
      { wide, high } = this.size;
    const unit = high / (2 * Math.tan((VIEW * Math.PI) / 360) * at.distanceTo(this.camera.position));
    return {
      x: ((p.x + 1) / 2) * wide,
      y: ((1 - p.y) / 2) * high,
      wide: REGIONS[region].wide * unit,
      high: REGIONS[region].high * unit,
    };
  }

  /** The region under a point of the picture. */
  under(x, y) {
    return Object.keys(this.regions).find((k) => {
      const p = this.place(k);
      return ((x - p.x) / p.wide) ** 2 + ((y - p.y) / p.high) ** 2 < 1;
    });
  }
}
