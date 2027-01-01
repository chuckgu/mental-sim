// The sac, the ligament and the punch as they were computed, cut open in the row of the
// punch. The film comes from flavectomy_film.py. Lengths are mm, x goes across, y to the
// back of the patient and z along the spine.
const AWAY = -32768; // the punch is above everything
const FINER = 3; // points drawn for each node round the sac
const FAR = 12.5; // the ligament is not drawn further out than this
const LOOK = {
  dura: "#e9dfe2",
  rim: "#fff6f4",
  caught: "#ff4b34",
  liquor: "#7fb6d8",
  root: "#f0dfae",
  ligament: "#e2bd62",
  cut: "#f0cf7e",
  band: "#fffaf0",
  bone: "#e6d6b4",
  boneCut: "#f3e7cb",
  bed: "#8f5a50",
  bedCut: "#a8685c",
  steel: "#9aa3ad",
  steelCut: "#c3cad2",
  push: "#ffb347",
};

let library;
function three() {
  library ??= new Promise((done, fail) => {
    if (window.THREE) return done(window.THREE);
    const script = document.createElement("script");
    script.src = "/three.min.js";
    script.onload = () => done(window.THREE);
    script.onerror = () => fail(new Error("three.min.js"));
    document.head.append(script);
  });
  return library;
}

/** All moments of an episode, each as one row of whole numbers. */
export async function read(url) {
  const answer = await fetch(url);
  if (!answer.ok) throw new Error(`${answer.status} ${url}`);
  const raw = await answer.arrayBuffer();
  const size = new DataView(raw).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, size)));
  // The second kind adds where the lens was. That does not matter here.
  if (!/^drillbench\.flavectomy-film\/[12]$/.test(head.format)) throw new Error("Unknown film");
  const packed = new Blob([new Uint8Array(raw, 4 + size)]).stream();
  const halves = new Uint8Array(
    await new Response(packed.pipeThrough(new DecompressionStream("deflate"))).arrayBuffer(),
  );
  const count = halves.length / 2,
    width = count / head.stills,
    values = new Int16Array(count);
  for (let i = 0; i < count; ++i)
    values[i] = (i < width ? 0 : values[i - width]) + (halves[i] | (halves[count + i] << 8));
  return { ...head, values, width, planes: planes(head, values, width) };
}

/** Where the sac is cut open at every moment: through the band of this row, if it has one. */
function planes(head, values, width) {
  const { slices: m, z_mm: z, stills: n, step_mm: mm } = head;
  const hangs = z.filter((_, i) => values[5 + 3 * m + i]);
  const middle = head.band?.at_mm ?? 0;
  const near = (list, to) => list.reduce((a, b) => (Math.abs(b - to) < Math.abs(a - to) ? b : a));
  const through = (row) => {
    const here = hangs.filter((v) => Math.abs(v - row) < head.punch.wide_mm / 2);
    return here.length ? near(here, middle) : row;
  };
  const at = new Float32Array(n);
  let row = null;
  for (let k = 0; k < n; ++k) {
    if (values[k * width] !== AWAY) row = values[k * width] * mm;
    at[k] = row ?? NaN;
  }
  const first = at.find((v) => !Number.isNaN(v)) ?? 0;
  const plain = Array.from(at, (v) => through(Number.isNaN(v) ? first : v));
  // From one row to the next it glides, over the same steps every time.
  return plain.map((_, k) => {
    const part = plain.slice(Math.max(0, k - 4), k + 5);
    return part.reduce((a, b) => a + b, 0) / part.length;
  });
}

/** Noise that repeats at the edges, drawn once as a picture. */
function texture(T, paint, size = 512) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  let seed = 7;
  const random = () => ((seed = (seed * 16807) % 2147483647) - 1) / 2147483646;
  paint(canvas.getContext("2d"), size, random);
  const map = new T.CanvasTexture(canvas);
  map.wrapS = map.wrapT = T.RepeatWrapping;
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  return map;
}
/** Bundles of elastic fibres along the spine, with pale seams between them. */
const fibres = (c, size, random) => {
  c.fillStyle = "#fff";
  c.fillRect(0, 0, size, size);
  for (let i = 0; i < 4200; ++i) {
    const [x, y, long] = [random() * size, random() * size, (0.03 + 0.11 * random()) * size];
    const bend = 5 * (random() - 0.5);
    c.strokeStyle =
      random() < 0.55 ? `rgba(168,112,34,${0.13 * random()})` : `rgba(255,252,235,${0.3 * random()})`;
    c.lineWidth = 0.5 + 1.1 * random();
    for (const dx of [0, -size, size])
      for (const dy of [0, -size]) {
        c.beginPath();
        c.moveTo(x + dx, y + dy);
        c.quadraticCurveTo(x + dx + bend, y + dy + long / 2, x + dx, y + dy + long);
        c.stroke();
      }
  }
};
/** The same bundles cut across: many small ends. */
const bundles = (c, size, random) => {
  c.fillStyle = "#fff";
  c.fillRect(0, 0, size, size);
  for (let i = 0; i < 9000; ++i) {
    const [x, y, r] = [random() * size, random() * size, 0.8 + 2.6 * random() ** 2];
    c.fillStyle =
      random() < 0.5 ? `rgba(160,104,30,${0.1 * random()})` : `rgba(255,253,240,${0.3 * random()})`;
    c.beginPath();
    c.ellipse(x, y, r, (0.6 + 0.4 * random()) * r, 3 * random(), 0, 2 * Math.PI);
    c.fill();
  }
};
const vessels = (c, size, random) => {
  c.fillStyle = "#fff";
  c.fillRect(0, 0, size, size);
  const branch = (x, y, way, wide, left) => {
    if (left < 1 || wide < 0.5) return;
    for (let i = 0; i < left; ++i) {
      const [u, v] = [x + 9 * Math.cos(way), y + 9 * Math.sin(way)];
      c.strokeStyle = `rgba(176,44,40,${0.16 + 0.1 * wide})`;
      c.lineWidth = wide;
      for (const dx of [-size, 0, size])
        for (const dy of [-size, 0, size]) {
          c.beginPath();
          c.moveTo(x + dx, y + dy);
          c.lineTo(u + dx, v + dy);
          c.stroke();
        }
      [x, y, way] = [(u + size) % size, (v + size) % size, way + 0.7 * (random() - 0.5)];
      if (random() < 0.09) branch(x, y, way + (random() < 0.5 ? 0.8 : -0.8), 0.68 * wide, left - i - 3);
    }
  };
  for (let i = 0; i < 7; ++i)
    branch(random() * size, random() * size, 1.57 + 0.8 * (random() - 0.5), 1.2 + 1.5 * random(), 46);
};

/** Points through the nodes of a closed ring, FINER for each of them. */
function rounder(ring, n, out, at) {
  for (let j = 0; j < n; ++j) {
    const [a, b, c, d] = [-1, 0, 1, 2].map((s) => 3 * ((j + s + n) % n));
    for (let q = 0; q < FINER; ++q) {
      const t = q / FINER;
      for (let i = 0; i < 3; ++i) {
        const [p0, p1, p2, p3] = [ring[a + i], ring[b + i], ring[c + i], ring[d + i]];
        out[at++] =
          p1 + 0.5 * t * (p2 - p0 + t * (2 * p0 - 5 * p1 + 4 * p2 - p3 + t * (3 * (p1 - p2) + p3 - p0)));
      }
    }
  }
  return at;
}

class Mesh {
  /** A surface that is written again for every moment. */
  constructor(T, material, points, corners, extras = {}) {
    this.at = new Float32Array(3 * points);
    this.uv = new Float32Array(2 * points);
    this.index = new Uint32Array(corners);
    const g = (this.geometry = new T.BufferGeometry());
    g.setAttribute("position", new T.BufferAttribute(this.at, 3));
    g.setAttribute("uv", new T.BufferAttribute(this.uv, 2));
    if (extras.colour) {
      this.colour = new Float32Array(3 * points);
      g.setAttribute("color", new T.BufferAttribute(this.colour, 3));
    }
    g.setIndex(new T.BufferAttribute(this.index, 1));
    this.object = new T.Mesh(g, material);
    this.object.frustumCulled = false;
    this.clear();
  }
  clear() {
    this.points = this.corners = 0;
  }
  point(x, y, z, u = 0, v = 0) {
    const i = this.points++;
    this.at.set([x, y, z], 3 * i);
    this.uv.set([u, v], 2 * i);
    return i;
  }
  quad(a, b, c, d) {
    this.index.set([a, b, c, a, c, d], this.corners);
    this.corners += 6;
  }
  /** A flat piece with four corners of its own. `map` gives their places in the texture. */
  plate(corners, map = ([x, y, z]) => [x, z]) {
    this.quad(...corners.map((p) => this.point(...p, ...map(p).map((v) => v / 24))));
  }
  done(smooth = true) {
    const g = this.geometry;
    for (const a of Object.values(g.attributes)) a.needsUpdate = true;
    g.index.needsUpdate = true;
    g.setDrawRange(0, this.corners);
    if (smooth) g.computeVertexNormals();
  }
}

export const open = async (canvas, names) => new Sac(await three(), canvas, names);

class Sac {
  constructor(T, canvas, names) {
    this.T = T;
    this.canvas = canvas;
    this.tags = Object.entries(names).map(([part, name]) => {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = name;
      canvas.after(tag);
      return { part, tag };
    });
    const r = (this.renderer = new T.WebGLRenderer({ canvas, antialias: true, alpha: true }));
    r.setPixelRatio(Math.min(devicePixelRatio, 2));
    r.toneMapping = T.ACESFilmicToneMapping;
    r.toneMappingExposure = 1.05;
    r.shadowMap.enabled = true;
    r.shadowMap.type = T.PCFSoftShadowMap;
    this.scene = new T.Scene();
    this.scene.environment = this.surroundings();
    this.camera = new T.PerspectiveCamera(26, 1, 1, 400);
    this.light();
    this.turn = this.home = { yaw: -26, pitch: 15, far: 43 };
    this.bind();
  }

  /** Bright panels above and beside, so that wet surfaces have something to reflect. */
  surroundings() {
    const T = this.T,
      room = new T.Scene(),
      maker = new T.PMREMGenerator(this.renderer);
    room.background = new T.Color("#1b2026");
    const panel = (wide, high, x, y, z, glow) => {
      const m = new T.MeshBasicMaterial({ color: new T.Color(glow, glow, glow), side: T.DoubleSide });
      const p = new T.Mesh(new T.PlaneGeometry(wide, high), m);
      p.position.set(x, y, z);
      p.lookAt(0, 0, 0);
      room.add(p);
    };
    panel(9, 5, -2, 9, 4, 9);
    panel(4, 9, -10, 2, 3, 3);
    panel(3, 9, 10, 3, 1, 1.6);
    panel(12, 2, 0, 1, 11, 1.2);
    const map = maker.fromScene(room, 0.03).texture;
    maker.dispose();
    return map;
  }

  light() {
    const T = this.T;
    const key = (this.key = new T.DirectionalLight("#fff4e4", 2.1));
    key.castShadow = true;
    key.shadow.mapSize.set(1536, 1536);
    Object.assign(key.shadow.camera, { left: -16, right: 16, top: 18, bottom: -18, near: 1, far: 90 });
    key.shadow.bias = -0.0012;
    key.shadow.normalBias = 0.08;
    key.shadow.radius = 5;
    this.scene.add(key, key.target, new T.HemisphereLight("#dfe9ff", "#5b3c36", 0.55));
  }

  bind() {
    const c = this.canvas;
    let from = null;
    c.style.touchAction = "pan-y";
    c.addEventListener("pointerdown", (e) => {
      from = { x: e.clientX, y: e.clientY, ...this.turn };
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!from) return;
      const between = (v, low, high) => Math.min(high, Math.max(low, v));
      this.turn = {
        ...this.turn,
        yaw: between(from.yaw - 0.35 * (e.clientX - from.x), -80, 80),
        pitch: between(from.pitch + 0.3 * (e.clientY - from.y), -8, 78),
      };
      this.paint();
    });
    for (const end of ["pointerup", "pointercancel"]) c.addEventListener(end, () => (from = null));
    c.addEventListener("dblclick", () => {
      this.turn = this.home;
      this.paint();
    });
  }

  /** Takes over a film. The meshes are as large as it needs. */
  load(film) {
    const T = this.T,
      { slices: m, nodes: n, roots } = film;
    if (this.parts) {
      this.scene.remove(this.parts);
      this.parts.traverse((o) => o.geometry?.dispose());
    }
    this.film = film;
    this.parts = new T.Group();
    this.scene.add(this.parts);
    const wet = (color, more = {}) =>
      new T.MeshPhysicalMaterial({
        color,
        roughness: 0.42,
        clearcoat: 0.55,
        clearcoatRoughness: 0.22,
        side: T.DoubleSide,
        envMapIntensity: 0.7,
        ...more,
      });
    const flat = (color, more = {}) => new T.MeshBasicMaterial({ color, side: T.DoubleSide, ...more });
    this.skins ??= {
      fibres: texture(T, fibres),
      bundles: texture(T, bundles),
      vessels: texture(T, vessels),
    };
    const { fibres: fibre, bundles: bundle, vessels: vessel } = this.skins;
    const round = FINER * n;
    this.m = {
      dura: new Mesh(T, wet(LOOK.dura, { map: vessel }), (m + 1) * (round + 1), 6 * m * round),
      rim: new Mesh(T, flat("#ffffff", { vertexColors: true }), 2 * (round + 1), 6 * round, {
        colour: true,
      }),
      liquor: new Mesh(
        T,
        flat(LOOK.liquor, { transparent: true, opacity: 0.2, depthWrite: false }),
        round,
        3 * round,
      ),
      roots: new Mesh(T, wet(LOOK.root, { roughness: 0.5 }), roots * (m + 1) * 11, 60 * roots * m),
      ends: new Mesh(T, wet("#fbf0cd", { roughness: 0.6, clearcoat: 0.2 }), roots * 21, 60 * roots),
      ligament: new Mesh(
        T,
        wet(LOOK.ligament, { map: fibre, bumpMap: fibre, bumpScale: 1.6, clearcoat: 0.8 }),
        24 * m,
        36 * m,
      ),
      face: new Mesh(
        T,
        wet(LOOK.cut, { map: bundle, bumpMap: bundle, bumpScale: 1.2, roughness: 0.5 }),
        4,
        6,
      ),
      band: new Mesh(T, wet(LOOK.band, { roughness: 0.35 }), 26 * m, 72 * m),
      bone: new Mesh(T, wet(LOOK.bone, { roughness: 0.8, clearcoat: 0.1 }), 12, 18),
      boneCut: new Mesh(
        T,
        wet(LOOK.boneCut, { map: bundle, bumpMap: bundle, bumpScale: 4, roughness: 0.85, clearcoat: 0 }),
        4,
        6,
      ),
      bed: new Mesh(T, wet(LOOK.bed, { roughness: 0.6 }), 4, 6),
      bedCut: new Mesh(T, wet(LOOK.bedCut, { roughness: 0.8, clearcoat: 0.1 }), 4, 6),
    };
    for (const [name, part] of Object.entries(this.m)) {
      const lit = !["rim", "liquor"].includes(name);
      part.object.castShadow = lit && !["bed", "bedCut"].includes(name);
      part.object.receiveShadow = lit;
      this.parts.add(part.object);
    }
    this.m.liquor.object.renderOrder = 2;
    this.m.rim.object.renderOrder = 3;
    this.parts.add(this.tool(), this.arrow());
    this.k = null;
  }

  /** The punch: footplate with the shaft on its back, and the blade that comes down. */
  tool() {
    const T = this.T,
      p = this.film.punch,
      steel = { metalness: 0.85, roughness: 0.3, envMapIntensity: 1.1 };
    const long = p.rim_mm + p.bite_mm + p.shaft_mm,
      r = p.edge_mm,
      high = 24;
    const outline = new T.Shape();
    // The front end of the upper face is at zero.
    outline.moveTo(-long, high);
    outline.lineTo(-long, -p.plate_mm + r);
    outline.absarc(-long + r, -p.plate_mm + r, r, Math.PI, 1.5 * Math.PI, false);
    outline.lineTo(-r, -p.plate_mm);
    outline.absarc(-r, -p.plate_mm + r, r, 1.5 * Math.PI, 2 * Math.PI, false);
    outline.lineTo(0, -r);
    outline.absarc(-r, -r, r, 0, 0.5 * Math.PI, false);
    outline.lineTo(-p.rim_mm - p.bite_mm, 0);
    outline.lineTo(-p.rim_mm - p.bite_mm, high);
    const extrude = { depth: 1, bevelEnabled: false, curveSegments: 8 };
    const skins = [
      new T.MeshStandardMaterial({ color: LOOK.steelCut, ...steel, roughness: 0.5, metalness: 0.4 }),
      new T.MeshStandardMaterial({ color: LOOK.steel, ...steel }),
    ];
    const body = new T.Mesh(new T.ExtrudeGeometry(outline, extrude), skins);
    const edge = new T.Shape();
    edge.moveTo(0, high);
    edge.lineTo(0, 0);
    edge.lineTo(-p.bite_mm + 0.06, 0.55);
    edge.lineTo(-p.bite_mm + 0.06, high);
    const blade = (this.blade = new T.Mesh(new T.ExtrudeGeometry(edge, extrude), skins));
    blade.position.x = -p.rim_mm;
    this.punch = new T.Group();
    this.punch.add(body, blade);
    for (const part of [body, blade]) part.castShadow = part.receiveShadow = true;
    return this.punch;
  }

  /** The force on the footplate, 1 mm long for every 70 mN. */
  arrow() {
    const T = this.T,
      skin = new T.MeshBasicMaterial({ color: LOOK.push, depthTest: false, transparent: true });
    const shaft = new T.Mesh(new T.CylinderGeometry(0.13, 0.13, 1, 12), skin);
    const head = new T.Mesh(new T.ConeGeometry(0.42, 1, 16), skin);
    shaft.renderOrder = head.renderOrder = 5;
    this.push = new T.Group();
    this.push.add(shaft, head);
    this.push.point = (x, y) => {
      const long = Math.hypot(x, y) / 70;
      this.push.visible = long > 1.2;
      shaft.scale.y = Math.max(long - 0.9, 0.01);
      shaft.position.y = shaft.scale.y / 2;
      head.position.y = long - 0.5;
      this.push.rotation.z = Math.atan2(y, x) - Math.PI / 2;
    };
    return this.push;
  }

  /** The moment k. `pose` tells where the punch is while it is above everything. */
  show(k, pose, force = [0, 0]) {
    if (!this.film) return;
    const f = this.film,
      { slices: m, nodes: n, roots, step_mm: mm, z_mm: z, roof_mm: roof, thick_mm: thick } = f;
    k = Math.max(0, Math.min(k, f.stills - 1));
    const v = f.values.subarray(k * f.width, (k + 1) * f.width),
      plane = f.planes[k],
      part = (i) => v.subarray(5 + i * m, 5 + (i + 1) * m);
    const [cut, rise, held, hangs] = [0, 1, 2, 3].map(part);
    const wall = v.subarray(5 + 4 * m, 5 + 4 * m + 3 * m * n),
      core = v.subarray(5 + 4 * m + 3 * m * n);
    // Slices behind the plane, and how far it stands between the last of them and the next.
    let last = 0;
    while (last < m - 1 && z[last + 1] < plane + 1e-6) ++last;
    const next = Math.min(last + 1, m - 1),
      share = next > last ? (plane - z[last]) / (z[next] - z[last]) : 0;
    const exact = share < 1e-3;
    const mix = (list, i, j) => mm * (list[i] + share * (list[j] - list[i]));
    const rings = exact ? last + 1 : last + 2;
    const level = (q) => (q > last ? plane : z[q]);

    const top = v[0] === AWAY ? null : v[2] * mm;
    const tip = v[0] === AWAY ? null : v[1] * mm;
    this.drawDura(wall, rings, last, next, mix, level, plane, tip, top);
    this.drawRoots(core, rings, last, next, mix, level, plane);
    this.drawLigament(cut, rise, last, plane, roof, thick);
    this.drawBand(hangs, held, wall, last, plane, v);
    this.drawBone(roof, thick, plane);

    const p = f.punch,
      row = v[0] === AWAY ? pose.row : v[0] * mm,
      x = tip ?? pose.x,
      y = top ?? roof + pose.up,
      near = Math.min(plane, row + p.wide_mm / 2),
      deep = near - (row - p.wide_mm / 2);
    this.punch.visible = deep > 0.02;
    this.punch.position.set(x, y, near - deep);
    this.punch.scale.z = Math.max(deep, 0.02);
    this.blade.position.y = v[3] === 1 ? 0.1 : thick + 1.5;
    this.push.position.set(x, y - p.plate_mm / 2, plane + 0.4);
    this.push.point(...force);
    this.middle = { x: 0.2, y: 0.52 * (roof + thick), z: plane };
    this.anchors = this.places(wall, core, hangs, held, cut, last, plane);
    this.k = k;
    this.paint();
  }

  /** Where the names of the parts stand: on what is seen of them in this moment. */
  places(wall, core, hangs, held, cut, last, plane) {
    const { nodes: n, roots, step_mm: mm, roof_mm: roof, thick_mm: thick, band } = this.film;
    const from = 3 * n * last;
    // The outer side of the sac at the height of the nerve roots, left of the cut.
    let [x, y, lowest] = [0, 0, Infinity];
    for (let q = 0; q < roots; ++q) {
      const [u, v] = [mm * core[2 * (last * roots + q)], mm * core[2 * (last * roots + q) + 1]];
      if (v < lowest) [x, y, lowest] = [u, v, v];
    }
    let left = Infinity;
    for (let a = 0; a < n; ++a) {
      const [u, v] = [mm * wall[from + 3 * a], mm * wall[from + 3 * a + 1]];
      if (Math.abs(v - 2.5) < 1) left = Math.min(left, u);
    }
    const open = Math.min(mm * cut[last], FAR);
    return {
      ligament: open < FAR - 2 ? [(Math.max(open, 2) + FAR) / 2, roof + 0.55 * thick, plane] : null,
      roots: [x, y, plane],
      dura: [left + 0.6, 2.5, plane - 4.5],
      band: hangs[last] ? [band.x_mm + 0.4, roof + mm * held[last] - 0.2, plane] : null,
    };
  }

  name() {
    const { clientWidth: wide, clientHeight: high } = this.canvas,
      small = wide < 260;
    for (const { part, tag } of this.tags) {
      const at = this.anchors[part];
      tag.hidden = small || !at;
      if (tag.hidden) continue;
      const p = new this.T.Vector3(...at).project(this.camera);
      tag.style.left = `${((p.x + 1) / 2) * wide}px`;
      tag.style.top = `${((1 - p.y) / 2) * high}px`;
    }
  }

  drawDura(wall, rings, last, next, mix, level, plane, tip, top) {
    const { nodes: n, step_mm: mm, wall_mm: thick, punch: p } = this.film,
      { dura, rim, liquor } = this.m,
      round = FINER * n,
      ring = new Float32Array(3 * n);
    dura.clear();
    let at = 0;
    for (let q = 0; q < rings; ++q) {
      const [i, j] = q > last ? [3 * n * last, 3 * n * next] : [3 * n * q, 3 * n * q];
      for (let a = 0; a < 3 * n; ++a) ring[a] = q > last ? mix(wall, i + a, j + a) : mm * wall[i + a];
      if (q > last) for (let a = 2; a < 3 * n; a += 3) ring[a] = plane;
      rounder(ring, n, dura.at, at);
      // The first point stands at the end once more, with its own place in the texture.
      dura.at.copyWithin(at + 3 * round, at, at + 3);
      for (let a = 0; a <= round; ++a) dura.uv.set([a / round, level(q) / 32], (2 * at) / 3 + 2 * a);
      at += 3 * (round + 1);
    }
    for (let q = 0; q + 1 < rings; ++q)
      for (let a = 0; a < round; ++a) {
        const s = q * (round + 1) + a;
        dura.quad(s, s + 1, s + round + 2, s + round + 1);
      }
    dura.done();
    // The cut edge with its real thickness. What lies in the jaws is lit up.
    const edge = dura.at.subarray(at - 3 * (round + 1), at);
    rim.clear();
    const [pale, red] = [LOOK.rim, LOOK.caught].map((c) => new this.T.Color(c));
    const front = tip == null ? 0 : tip - p.rim_mm;
    for (let a = 0; a <= round; ++a) {
      const b = 3 * ((a - 1 + round) % round),
        c = 3 * ((a + 1) % round),
        x = edge[3 * a],
        y = edge[3 * a + 1],
        dx = edge[c] - edge[b],
        dy = edge[c + 1] - edge[b + 1],
        s = thick / 2 / Math.max(Math.hypot(dx, dy), 1e-6);
      const caught = tip != null && x > front - p.bite_mm && x < front && y > top;
      for (const side of [1, -1]) {
        const i = rim.point(x - side * s * dy, y + side * s * dx, plane + 0.03);
        const colour = caught ? red : pale;
        rim.colour.set([colour.r, colour.g, colour.b], 3 * i);
      }
      if (a < round) rim.quad(2 * a, 2 * a + 1, 2 * a + 3, 2 * a + 2);
    }
    rim.done(false);
    const outline = [];
    liquor.clear();
    for (let a = 0; a < round; ++a) {
      outline.push(new this.T.Vector2(edge[3 * a], edge[3 * a + 1]));
      liquor.point(edge[3 * a], edge[3 * a + 1], plane);
    }
    for (const face of this.T.ShapeUtils.triangulateShape(outline, [])) {
      liquor.index.set(face, liquor.corners);
      liquor.corners += 3;
    }
    liquor.done(false);
  }

  drawRoots(core, rings, last, next, mix, level, plane) {
    const { roots, step_mm: mm, root_mm: wide } = this.film,
      { roots: body, ends } = this.m,
      sides = 10,
      r = wide / 2;
    body.clear();
    ends.clear();
    for (let q = 0; q < roots; ++q) {
      let x, y;
      for (let i = 0; i < rings; ++i) {
        const a = 2 * (Math.min(i, last) * roots + q),
          b = 2 * (next * roots + q);
        [x, y] = [0, 1].map((c) => (i > last ? mix(core, a + c, b + c) : mm * core[a + c]));
        for (let s = 0; s <= sides; ++s) {
          const t = (2 * Math.PI * s) / sides;
          const p = body.point(x + r * Math.cos(t), y + r * Math.sin(t), level(i), s / sides, 0);
          if (i && s) body.quad(p - sides - 2, p - sides - 1, p, p - 1);
        }
      }
      const middle = ends.point(x, y, plane + 0.015);
      for (let s = 0; s < 20; ++s) {
        const t = (2 * Math.PI * s) / 20;
        ends.point(x + 0.94 * r * Math.cos(t), y + 0.94 * r * Math.sin(t), plane + 0.015);
        ends.index.set([middle, middle + 1 + s, middle + 1 + ((s + 1) % 20)], ends.corners);
        ends.corners += 3;
      }
    }
    body.done();
    ends.done();
  }

  drawLigament(cut, rise, last, plane, roof, thick) {
    const { step_mm: mm, z_mm: z, along_mm: step } = this.film,
      { ligament, face } = this.m;
    ligament.clear();
    face.clear();
    const height = (i) =>
      (mm * (rise[Math.max(i - 1, 0)] + rise[Math.min(Math.max(i, 0), rise.length - 1)])) / 2;
    let before = null;
    for (let i = 0; i <= Math.min(last + 1, z.length - 1); ++i) {
      const a = z[i] - step / 2,
        b = Math.min(z[i] + step / 2, plane),
        x = Math.min(mm * cut[i], FAR);
      if (b <= a + 1e-6) break;
      const t = (b - a) / step,
        y = [height(i), height(i) + t * (height(i + 1) - height(i))].map((v) => roof + v);
      const [p, q] = y.map((v) => v + thick);
      const side = ([, h, w]) => [h, w];
      if (x < FAR) {
        ligament.plate([
          [x, p, a],
          [x, q, b],
          [FAR, q, b],
          [FAR, p, a],
        ]);
        ligament.plate([
          [x, y[0], a],
          [FAR, y[0], a],
          [FAR, y[1], b],
          [x, y[1], b],
        ]);
        ligament.plate(
          [
            [x, y[0], a],
            [x, y[1], b],
            [x, q, b],
            [x, p, a],
          ],
          side,
        );
      }
      if (before != null && Math.abs(before - x) > 1e-3) {
        const [low, high] = [Math.min(before, x), Math.max(before, x)];
        ligament.plate(
          [
            [low, y[0], a],
            [high, y[0], a],
            [high, p, a],
            [low, p, a],
          ],
          ([u, h]) => [u, h],
        );
      }
      before = x;
      if (b >= plane - 1e-6 && x < FAR)
        face.plate(
          [
            [x, y[1], b + 0.02],
            [FAR, y[1], b + 0.02],
            [FAR, q, b + 0.02],
            [x, q, b + 0.02],
          ],
          ([u, h]) => [1.6 * u, 1.6 * h],
        );
    }
    ligament.done();
    face.done();
  }

  /** Every string runs from the ligament round the footplate to the midline of the sac. */
  drawBand(hangs, held, wall, last, plane, v) {
    const { step_mm: mm, z_mm: z, along_mm: step, nodes: n, band, punch: p, roof_mm: roof } = this.film,
      part = this.m.band,
      count = 12;
    part.clear();
    for (let i = 0; i <= Math.min(last + 1, z.length - 1); ++i) {
      const a = z[i] - step / 2,
        b = Math.min(z[i] + step / 2, plane + 0.03);
      if (!hangs[i] || b <= a + 1e-6) continue;
      const start = [band.x_mm, roof + mm * held[i]],
        end = [mm * wall[3 * n * i], mm * wall[3 * n * i + 1]],
        way = [start, end];
      if (v[0] !== AWAY && Math.abs(z[i] - v[0] * mm) < p.wide_mm / 2) {
        const [x, y] = [v[1] * mm + 0.05, v[2] * mm];
        if (x > Math.min(start[0], end[0]) && end[1] <= y) way.splice(1, 0, [x, y], [x, y - p.plate_mm]);
      }
      const far = (p, q) => Math.hypot(q[0] - p[0], q[1] - p[1]);
      const reach = way.slice(1).reduce((sum, q, j) => sum + far(way[j], q), 0);
      const sag = Math.sqrt(Math.max(band.long_mm ** 2 - reach ** 2, 0)) / 2;
      for (let s = 0; s <= count; ++s) {
        const t = ((way.length - 1) * s) / count,
          j = Math.min(Math.floor(t), way.length - 2);
        const [x, y] = [0, 1].map((c) => way[j][c] + (t - j) * (way[j + 1][c] - way[j][c]));
        const loose = sag * Math.sin((Math.PI * s) / count);
        part.point(x + loose, y, a);
        const q = part.point(x + loose, y, b);
        if (s) part.quad(q - 3, q - 2, q, q - 1);
      }
    }
    part.done();
  }

  drawBone(roof, thick, plane) {
    const { bone, boneCut, bed, bedCut } = this.m,
      [far, near] = [-20.5, plane],
      [left, edge] = [-16, -10],
      [low, high] = [roof - 2, roof + thick + 1];
    for (const part of [bone, boneCut, bed, bedCut]) part.clear();
    bone.plate([
      [edge, low, far],
      [edge, low, near],
      [edge, high, near],
      [edge, high, far],
    ]);
    bone.plate([
      [edge, high, far],
      [edge, high, near],
      [left, high + 1, near],
      [left, high + 1, far],
    ]);
    bone.plate([
      [left, low, far],
      [left, low, near],
      [edge, low, near],
      [edge, low, far],
    ]);
    boneCut.plate(
      [
        [left, low, near],
        [edge, low, near],
        [edge, high, near],
        [left, high + 1, near],
      ],
      ([u, h]) => [u, h],
    );
    bed.plate([
      [-16, -0.5, far],
      [-16, -0.5, near],
      [16, -0.5, near],
      [16, -0.5, far],
    ]);
    bedCut.plate([
      [-16, -4, near],
      [16, -4, near],
      [16, -0.5, near],
      [-16, -0.5, near],
    ]);
    for (const part of [bone, boneCut, bed, bedCut]) part.done();
  }

  resize() {
    const box = this.canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    this.renderer.setSize(box.width, box.height, false);
    this.camera.aspect = box.width / box.height;
    this.camera.updateProjectionMatrix();
    this.paint();
  }

  paint() {
    if (this.k == null || !this.canvas.clientWidth) return;
    const { x, y, z } = this.middle,
      { yaw, pitch, far } = this.turn,
      [a, b] = [yaw, pitch].map((v) => (v * Math.PI) / 180);
    // A narrow picture needs more distance to show the same width.
    const back = far * Math.max(1, 1.1 / this.camera.aspect);
    this.camera.position.set(
      x + back * Math.sin(a) * Math.cos(b),
      y + back * Math.sin(b),
      z + back * Math.cos(a) * Math.cos(b),
    );
    this.camera.lookAt(x, y, z);
    this.key.position.set(x - 13, y + 30, z + 24);
    this.key.target.position.set(x, y, z - 4);
    this.renderer.render(this.scene, this.camera);
    this.name();
  }
}
