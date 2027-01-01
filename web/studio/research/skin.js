// A cut through the cheek at the last pulse. Distances in this file are mm.
// x to the right, y towards the viewer, z into the skin. Only the rendering
// stretches z. The colours of the surface come from the three recorded lamps.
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

const types = { "|u1": Uint8Array, "<i2": Int16Array, "<u2": Uint16Array };

/** cheek_film.Film. Offsets are relative to the end of the padded JSON, not
 * the start of the file. Keep views into a single buffer for both players. */
export async function read(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  const stream = response.body.pipeThrough(new DecompressionStream("deflate"));
  const raw = await new Response(stream).arrayBuffer();
  const n = new DataView(raw).getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(new Uint8Array(raw, 4, n)));
  if (head.format !== "mental-sim.cheek-film/1") throw new Error("Unknown cheek film");
  const arrays = Object.create(null),
    shapes = Object.create(null);
  for (const [name, kind, shape, at] of head.arrays) {
    const length = shape.reduce((a, b) => a * b, 1);
    // An unrequested camera is an empty NumPy array, sometimes with dtype f8.
    const Type = length ? types[kind] : Uint8Array;
    if (!Type || !Number.isSafeInteger(length) || length < 0 || !Number.isSafeInteger(at) || at < 0)
      throw new Error(`Invalid array ${name}`);
    arrays[name] = new Type(raw, 4 + n + at, length);
    shapes[name] = shape;
  }
  return { head, arrays, shapes };
}

const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
const milliseconds = (s) => Math.round(s * 1e9) / 1e6;
const Z = 3;
const last = (times, t) => {
  let i = 0,
    j = times.length;
  while (i < j) {
    const m = (i + j) >>> 1;
    if (times[m] <= t + 1e-9) i = m + 1;
    else j = m;
  }
  return i - 1;
};

function bracket(times, ms) {
  const i = Math.max(0, last(times, ms)),
    j = Math.min(times.length - 1, i + 1);
  return [i, j, i === j ? 0 : clamp((ms - times[i]) / (times[j] - times[i]))];
}

function pulses(head) {
  const rows = head.trace.filter((row) => row.shot && row.given_j_cm2 != null);
  if (rows.length !== head.shots.length) throw new Error("Shot count differs from the trace");
  return head.shots.map((record, n) => {
    const { shot, at_mm, wet, cooled } = rows[n];
    // The skin clock gives delivery, including an empty canister (null).
    // Earlier recordings reported it only in the trace, relative to light-off.
    const again = record.again_s;
    const after = (record.cooled ?? cooled) ? (record.after_ms ?? shot.after_ms) : 0;
    return {
      ...shot,
      ...record,
      n,
      at: at_mm,
      wet,
      after_ms: again ? milliseconds(again[1] - again[0]) : again === null ? 0 : after || 0,
      after_start_ms: again ? milliseconds(again[0] - record.lit_s) : shot.pulse_ms + 150,
    };
  });
}

// Same wet area and surface film lifetime as Spray.width and Cheek._fire.
function frost(elapsed, duration) {
  if (!duration || elapsed < 1e-6 || elapsed >= duration + 200 - 1e-6) return 0;
  return 11.5 * Math.sqrt(Math.min(elapsed, duration, 70) / 70);
}

function spray(u, shot, ms) {
  const first = shot?.wet ? shot.spray_ms : 0;
  const second = shot?.after_ms ?? 0;
  const t = ms + first + (shot?.delay_ms ?? 0),
    t2 = ms - (shot?.after_start_ms ?? 0);
  const a = frost(t, first),
    b = frost(t2, second);
  // A fresh deposit covers part of an earlier film without removing its rim.
  u.wet.value = Math.max(a, b);
  u.spreading.value = b && t2 < second ? b : t < first ? a : 0;
}

function field(T, data, width, height, linear = true) {
  const tex = new T.DataTexture(data, width, height);
  if (linear) tex.minFilter = tex.magFilter = T.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

// Keep the two measured fields together. The GPU reads two neighbouring
// frames for a sub-millisecond still without making a new bitmap per frame.
function section(T, film, n) {
  const { arrays: a, shapes: s } = film,
    heat = a["heat" + n],
    damage = a["cooked" + n],
    tissue = a["tissue" + n];
  const [frames, h, w] = s["heat" + n],
    data = new Uint8Array(heat.length * 4);
  for (let i = 0; i < heat.length; i++) {
    data[4 * i] = heat[i];
    data[4 * i + 1] = damage[i];
    data[4 * i + 2] = tissue[i % tissue.length];
  }
  return field(T, data, w, h * frames);
}

// Illustrative fine structure only. Independent of the random numbers in the
// recording. A single tile supplies surface grain, fibres and lobules.
let tile;
function detail(T) {
  if (!tile) {
    tile = document.createElement("canvas");
    tile.width = 1024;
    tile.height = 512;
    const ctx = tile.getContext("2d");
    let seed = 53;
    const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
    const disk = (x, y, w, h, a, b) => {
      ctx.save();
      ctx.translate(x, y);
      ctx.scale(w, h);
      const color = ctx.createRadialGradient(-0.3, -0.4, 0.1, 0, 0, 1);
      color.addColorStop(0, a);
      color.addColorStop(1, b);
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(0, 0, 1, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    };
    // Only grey height / grain samples. The shaders colour each type of tissue.
    function grey(g, a = 1) {
      return `rgba(${g},${g},${g},${a})`;
    }
    ctx.fillStyle = grey(136);
    ctx.fillRect(0, 0, 1024, 256);
    for (let i = 0; i < 5800; ++i) {
      const x = random() * 1024,
        y = random() * 240,
        r = 1 + 3 * random();
      disk(x, y, r, r * 0.85, grey(23, 0.67), grey(136, 0));
      ctx.fillStyle = grey(250, 0.48);
      ctx.fillRect(x, y + r * 0.5, r * 0.45, 0.8);
    }
    ctx.fillStyle = grey(124);
    ctx.fillRect(0, 256, 1024, 144);
    for (let i = 0; i < 3100; ++i) {
      const x = random() * 1160 - 136,
        y = 256 + random() * 144;
      ctx.beginPath();
      ctx.moveTo(x, y);
      ctx.bezierCurveTo(
        x + 40,
        y + random() * 52 - 26,
        x + 72,
        y + random() * 42 - 21,
        x + 128,
        y + random() * 30 - 15,
      );
      ctx.strokeStyle = i % 3 ? grey(236, 0.13) : grey(19, 0.16);
      ctx.lineWidth = 0.5 + random() ** 3 * 3;
      ctx.stroke();
    }
    ctx.fillStyle = grey(22);
    ctx.fillRect(0, 400, 1024, 112);
    for (let i = 0; i < 9; ++i)
      for (let j = -1; j < 97; ++j) {
        const x = j * 11 + (i % 2) * 5 + random() * 6,
          y = 403 + i * 13 + random() * 6;
        disk(x, y, 6 + random() * 6, 7 + random() * 5, grey(195 + random() * 60), grey(31));
      }
  }
  const texture = new T.CanvasTexture(tile);
  texture.flipY = false;
  return texture;
}

const project = `
  varying vec3 p;
  uniform float stretch;
  vec4 project(vec3 a) {
    p=a;
    return projectionMatrix*modelViewMatrix*vec4(a.x,-a.z*stretch,a.y,1.);
  }
`;

const thermal = `
  vec3 heat(vec3 base, float c) {
    vec3 warm = mix(vec3(1.,.68,.13),vec3(1.,.245,.07), smoothstep(45.,72.,c));
    warm = mix(warm,vec3(.72,.028,.16),smoothstep(72.,97.,c));
    base = mix(base, vec3(.27,.84,1.),.88*(1.-smoothstep(-10.,31.,c)));
    return mix(base, warm, .94*smoothstep(36.,50.,c));
  }
`;

const faceVertex =
  project +
  `
  attribute float side;
  varying float face;
  uniform float cut;
  void main() {
    vec3 a=position;
    if(a.y>0.) a.y=cut;
    face=side;
    gl_Position=project(a);
  }
`;

const faceFragment =
  thermal +
  `
  varying vec3 p;
  varying float face;
  uniform sampler2D photo, detail, slice, burns;
  uniform float wide, depth, epi, fat, wet, spreading, radius, light, marked, measured, white, limit, stepC;
  uniform vec2 spot, scale, pixel, hand;
  uniform vec3 frames, zone;

  vec3 surface() {
    vec2 uv=p.xy/wide+.5;
    vec4 img=texture2D(photo,uv);
    vec3 skin=1.055*pow(img.rgb*(255./white),vec3(1./2.4))-.055;
    float grain = texture2D(detail,vec2(uv.x,uv.y*.46)).r-.53;
    skin *= 1.015+.24*grain-.066*uv.y;
    float r=length(p.xy-spot);
    if(r<wet){
      float crystal=texture2D(detail,vec2(uv.y,uv.x*.46)).g;
      skin=mix(skin,vec3(.67,.91,1.)+(grain+crystal-.52)*.45,
               .36+.28*smoothstep(wet-.75,wet,r));
      if(r<spreading) skin=mix(skin,vec3(.86,.97,1.),.15+.5*smoothstep(spreading-.45,spreading,r));
    }
    if(marked>.5) {
      float edge=abs(r-radius),aa=max(.009,fwidth(r));
      float line=1.-smoothstep(.02,.02+aa,edge);
      float glow=exp(-edge*4.);
      if(light>.5) skin=mix(skin,vec3(1.,.76,.21),.28*(1.-smoothstep(radius,radius+.1,r))+.32*glow);
      else skin*=1.-.36*smoothstep(.02,.045,edge)*(1.-smoothstep(.05,.05+aa,edge));
      skin=mix(skin,vec3(1.,.95,.73),line);
    }
    if(light<.5 && wet==0.){
      vec2 q=p.xy-hand;
      float a=length(q);
      if(abs(a-.18)<.036 || (a<.38 && min(abs(q.x),abs(q.y))<.023)) skin=vec3(.12,.18,.19);
    }
    if(texture2D(burns,uv).r >= limit) {
      vec2 cell=abs(fract(p.xy+wide*.5)-.5);
      float stripe=step(.55,fract(3.*(p.x-p.y)));
      skin=mix(skin, mix(vec3(.38,.045,.025),vec3(1.,.75,.12),stripe),.85);
      if(max(cell.x,cell.y)>.43) skin=vec3(1.,.92,.7);
    }
    return skin;
  }

  vec3 section() {
    float d=p.z, x=(face<1.5?p.x:p.y)/wide+.5;
    float depthRatio=clamp((d-epi)/(fat-epi),.025,.975);
    float u=texture2D(detail,vec2(x,.5+depthRatio*.275)).r;
    float border=fat+.035*sin(x*46.)+.024*sin(x*87.)+.045*(u-.5);
    vec3 flesh=mix(vec3(.73,.39,.31),vec3(1.06,.91,.78),u);
    float lobe=texture2D(detail,vec2(x,.792+.192*clamp((d-border)/(depth-border),0.,1.))).r;
    vec3 lobes=mix(vec3(.75,.381,.143),vec3(1.1,.99,.7),lobe);
    float ub=epi+.012*sin(174.*x)+.009*sin(61.*x);
    float kind=d<ub?0.:1.;
    vec3 sampleCut=vec3(0.);
    vec2 uv=vec2((p.x-zone.x)/zone.y,d/zone.z);
    bool valid=face<1.5 && measured>.5 && uv.x>=0. && uv.x<=1. && uv.y<=1.;
    if(valid) {
      vec2 at=clamp(uv,.5*pixel,1.-.5*pixel);
      sampleCut=mix(texture2D(slice,vec2(at.x,at.y*scale.x+frames.x)).rgb,
                    texture2D(slice,vec2(at.x,at.y*scale.x+frames.y)).rgb,frames.z);
      // Interpolating categorical tissue IDs would create bogus blood between
      // a wall (4) and the dermis (1). Look up the cell, not a mixture.
      vec2 cell=(floor(at/pixel)+.5)*pixel;
      kind=floor(texture2D(slice,vec2(cell.x,cell.y*scale.x+frames.x)).b*255.+.5);
    }
    float adipose=valid ? float(kind==2.) : smoothstep(border-.02,border+.02,d);
    vec3 base=mix(flesh*vec3(.98,.91,.91),lobes,adipose);
    base*=.89+.12*sin(3.14*d/depth);
    if(kind==0.) base=mix(vec3(.52,.22,.135),vec3(.98,.79,.64),1.-smoothstep(.0,epi,d));
    if(kind>2.5) base=kind>3.5?vec3(.65,.09,.09):vec3(.49,.015,.035);
    if(valid && measured>1.5){
      float c=scale.y + sampleCut.r*255.*stepC;
      base=heat(base,c);
      base=mix(base,vec3(1.,.977,.87),sampleCut.g*.82);
      if(kind==3. && c>=100.) base=mix(vec3(1.,1.,.91),vec3(.43,.018,.105),
        .87*step(.69,fract(6.*p.x+15.*p.z)));
    }
    if(face>1.5) base*=.64+.125*x;
    base*=1.-.19*smoothstep(.82,1.,d/depth);
    return base;
  }

  void main() {
    gl_FragColor=vec4(face<.5?surface():section(),1.);
  }
`;

// The rings are *samples of the wall* at eight azimuths, already in order
// along each centreline. Never join two ends just because they share a pixel.
function vessels(T, film) {
  const {
    head,
    arrays: { rings, ring_segment: pieces },
  } = film;
  const position = [],
    normal = [],
    index = [],
    site = [];
  let distance = 0,
    prev;
  for (let j = 0; j < pieces.length; ++j) {
    const same = j > 0 && head.segments[pieces[j]][0] === head.segments[pieces[j - 1]][0];
    const c = [0, 0, 0];
    for (let i = 0; i < 24; ++i) c[i % 3] += rings[j * 24 + i] / 8000;
    distance = same ? distance + Math.hypot(...c.map((v, k) => v - prev[k])) : 0;
    for (let i = 0; i < 8; ++i) {
      const k = 8 * j + i,
        next = 8 * j + ((i + 1) % 8);
      for (let a = 0; a < 3; a++) {
        const x = rings[k * 3 + a] / 1000;
        position.push(x);
        normal.push(x - c[a]);
      }
      site.push(distance);
      if (same) index.push(k - 8, k, next, next, next - 8, k - 8);
    }
    prev = c;
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(position, 3));
  geometry.setAttribute("normal", new T.Float32BufferAttribute(normal, 3));
  geometry.setAttribute("site", new T.Float32BufferAttribute(site, 1));
  geometry.setAttribute(
    "state",
    new T.BufferAttribute(new Float32Array(pieces.length * 16), 2).setUsage(T.DynamicDrawUsage),
  );
  geometry.setIndex(index);
  return geometry;
}

const vesselVertex =
  project +
  `
  attribute float site;
  attribute vec2 state;
  varying vec3 N;
  varying vec4 reading;
  void main(){
    gl_Position=project(position);
    N=normalize(vec3(normal.x,-normal.z/stretch,normal.y));
    // Interpolate temperature but keep the two labels separate. An open to
    // closed boundary must never show a false pale band between the two.
    reading=vec4(site,state.x,float(state.y==1.),float(state.y==2.));
  }
`;

const vesselFragment =
  thermal +
  `
  varying vec3 p, N;
  varying vec4 reading;
  uniform float cut,wide;
  void main(){
    if (p.y>cut || max(abs(p.x),abs(p.y))>wide*.5 || p.z<0.) discard;
    vec3 n=normalize(N);
    float along=reading.x,t=reading.y;
    float lit=max(0.,dot(n,normalize(vec3(-.42,.74,.52))));
    float shine=pow(max(0.,dot(n,normalize(vec3(-.1,.84,.54)))),9.);
    vec3 blood=vec3(.84,.055,.098);
    if(reading.w>=.5) {
      float band=1.-smoothstep(.22,.36,abs(fract(along*2.2+.22*n.x)-.5));
      blood=mix(vec3(.42,1.,.90),vec3(.005,.215,.235),band);
    } else if(reading.z>=.5) {
      float mark=step(.77,fract(along*2.15));
      blood=mix(vec3(1.,.97,.84),vec3(.66,.425,.35),mark);
    } else if(t>36.) {
      blood=heat(blood,t);
    }
    vec3 color=blood*(.48+.56*lit)+vec3(.33,.25,.23)*shine;
    color*=.79+.21*smoothstep(0.,.37,abs(dot(n,normalize(vec3(.17,.68,.75)))));
    color=mix(color,vec3(.91,.61,.49),.09*clamp(p.z,0.,1.));
    gl_FragColor=vec4(color,1.);
  }
`;

// A transparent cylinder traces the incoming light only while the source is on.
const beamVertex =
  project +
  `
  uniform vec2 spot;
  uniform float radius;
  varying vec2 v;
  void main() {
    v=uv;
    gl_Position=project(vec3(spot+position.xz*radius,-(position.y+.5)*5.));
  }
`;
const beamFragment = `
  varying vec3 p;
  varying vec2 v;
  uniform vec2 spot;
  uniform float radius;
  void main(){
    float height=v.y;
    float rim=smoothstep(.85,1.,abs((p.x-spot.x)/radius));
    float fade=(1.-smoothstep(.06,.9,height));
    float shine=pow(1.-height,22.);
    vec3 c=mix(vec3(1.,.60,.085),vec3(1.,1.,.8),shine);
    gl_FragColor=vec4(c,fade*(.1+.43*rim)+.46*shine);
  }
`;

function block(T, half, depth, top) {
  const positions = [],
    sides = [];
  function face(side, a, b, c, d) {
    for (const p of [a, b, d, b, c, d]) {
      positions.push(...p);
      sides.push(side);
    }
  }
  const a = [-half, -half, 0],
    b = [half, -half, 0],
    c = [half, half, 0],
    d = [-half, half, 0];
  const down = ([x, y]) => [x, y, depth];
  if (top) face(0, a, b, c, d);
  else {
    face(1, c, d, down(d), down(c));
    face(2, d, a, down(a), down(d));
    face(2, b, c, down(c), down(b));
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(positions, 3));
  geometry.setAttribute("side", new T.Float32BufferAttribute(sides, 1));
  return geometry;
}

function uniformSet(T, film) {
  const { head: h, shapes: s } = film;
  const [, ny, nx] = s.pictures;
  const [, by, bx] = s.burnt;
  const values = {
    stretch: Z,
    wide: h.size_mm,
    depth: h.layers_mm.reduce((a, b) => a + b, 0),
    epi: h.epidermis_mm,
    fat: h.epidermis_mm + h.layers_mm[1],
    white: h.white,
    limit: h.burnt,
    radius: h.beam_mm / 2,
    light: 0,
    wet: 0,
    spreading: 0,
    marked: 0,
    cut: 0,
    measured: 0,
    stepC: h.step_c,
    spot: new T.Vector2(),
    hand: new T.Vector2(),
    frames: new T.Vector3(),
    zone: new T.Vector3(0, ...h.cut_mm),
    scale: new T.Vector2(1, h.low_c),
    pixel: new T.Vector2(1, 1),
    photo: field(T, new Uint8Array(nx * ny * 4), nx, ny),
    burns: field(T, new Uint8Array(bx * by * 4), bx, by, false),
    slice: null,
    detail: detail(T),
  };
  return Object.fromEntries(Object.entries(values).map(([key, value]) => [key, { value }]));
}

function putPhoto(u, { arrays: a }, scene) {
  const tex = u.photo.value,
    pixels = tex.image.data,
    base = ((scene * pixels.length) / 4) * 3;
  for (let i = 0, j = base; i < pixels.length; i += 4, j += 3) {
    pixels[i] = a.pictures[j + 2];
    pixels[i + 1] = a.pictures[j + 1];
    pixels[i + 2] = a.pictures[j];
    pixels[i + 3] = 255;
  }
  tex.needsUpdate = true;
}

function putBurns(u, { arrays: a }, state) {
  const burns = u.burns.value,
    bytes = burns.image.data;
  const cells = bytes.length / 4;
  const mask = a.burnt.subarray(state * cells, (state + 1) * cells);
  for (let i = 0; i < cells; ++i) bytes[4 * i] = mask[i];
  burns.needsUpdate = true;
  return mask.some((x) => x / 255 >= u.limit.value);
}

function putWalls(state, { head: h, arrays: a }, scene, shot, ms) {
  const pieces = a.ring_segment,
    base = scene * h.segments.length;
  const have = shot && ms >= shot.walls_ms[0] - 1e-6;
  const [i, j, f] = have ? bracket(shot.walls_ms, ms) : [0, 0, 0];
  const samples = have && a["walls" + shot.n],
    size = pieces.length * 8;
  for (let k = 0; k < size; ++k) {
    const index = base + pieces[k >> 3];
    const t = have ? samples[i * size + k] * (1 - f) + samples[j * size + k] * f : 0;
    state.array[2 * k] = have ? h.low_c + h.step_c * t : 0;
    state.array[2 * k + 1] = a.around[index] / 255 >= h.round ? 2 : a.pale[index];
  }
  state.needsUpdate = true;
}

/** Animation time is deliberately not uniform. Give the 6–40 ms pulse a
 * full third of the replay. Time coordinates inside the film never change. */
function elapsed(shot, f, end) {
  const before = Math.max(120, shot.spray_ms + shot.delay_ms);
  if (f < 0.25) return (4 * f - 1) * before;
  if (f < 0.58) return (shot.pulse_ms * (f - 0.25)) / 0.33;
  return shot.pulse_ms + ((Math.min(end, 100) - shot.pulse_ms) * (f - 0.58)) / 0.42;
}

// Both the light and the second spray can straddle a 100 ms tick. Replay
// only the part crossed by this update. Never reveal a later photo or burn.
function clips(shots, from, to, reduced) {
  const result = [];
  for (const shot of shots) {
    const a = (from - shot.lit_s) * 1000,
      b = (to - shot.lit_s) * 1000;
    if (b < -1e-6 || a > shot.after_start_ms + shot.after_ms) continue;
    if (reduced) {
      if (a < -1e-6) result.push({ shot, duration: 440, at: (f) => elapsed(shot, f, b) });
      continue;
    }
    function portion(phase, duration, at) {
      const start = phase(a),
        span = phase(b) - start;
      if (span > 1e-6)
        result.push({ shot, duration: duration * span, at: (f) => at(start + f * span) });
    }
    portion(
      (ms) =>
        ms < -1e-6 ? 0 : ms > shot.pulse_ms + 1e-6 ? 1 : 0.25 + 0.33 * clamp(ms / shot.pulse_ms),
      shot.after_ms ? 2000 : 2500,
      (f) => elapsed(shot, f, b),
    );
    if (shot.after_ms) {
      const start = shot.after_start_ms;
      portion(
        (ms) => clamp((ms - start) / shot.after_ms),
        500,
        (f) => start + shot.after_ms * f,
      );
    }
  }
  return result;
}

// Only quote a temperature where both the material and the two adjacent
// samples are known. These are cut maxima, not the thermometer on the handle.
function peakText(film, shot, ms, en) {
  if (!shot || ms < -1e-6 || ms > shot.ms.at(-1) + 1e-6) return "";
  const { head, arrays } = film;
  const heat = arrays["heat" + shot.n],
    mat = arrays["tissue" + shot.n];
  const [a, b, f] = bracket(shot.ms, ms);
  let skin = -Infinity,
    blood = -Infinity;
  for (let k = 0; k < mat.length; k++) {
    if (mat[k] !== 0 && mat[k] !== 3) continue;
    const u = heat[a * mat.length + k] * (1 - f) + heat[b * mat.length + k] * f;
    if (mat[k] === 0) skin = Math.max(skin, u);
    else blood = Math.max(blood, u);
  }
  const degree = (v) => Math.round(head.low_c + head.step_c * v) + " °C";
  return [
    isFinite(skin) && (en ? "Epidermis " : "표피 ") + degree(skin),
    isFinite(blood) && (en ? "Blood " : "피 ") + degree(blood),
  ]
    .filter(Boolean)
    .join("   ·   ");
}

function key(parent, en) {
  const types = [
    [en ? "Flow" : "혈류", "var(--flow-open)"],
    [
      en ? "Pale" : "창백",
      "repeating-linear-gradient(90deg,var(--screen-text) 0 5px,var(--screen-muted) 5px 7px)",
    ],
    [
      en ? "Closed" : "막힘",
      "repeating-linear-gradient(65deg,var(--screen-line) 0 3px,var(--flow-sealed) 3px 6px)",
    ],
    [
      en ? "Burn" : "화상",
      "repeating-linear-gradient(-45deg,var(--heat-mid) 0 2px,var(--heat-high) 2px 4px)",
    ],
  ];
  parent.style.cssText =
    "top:auto;bottom:10px;left:10px;transform:none;line-height:1.7;padding:2px 9px";
  for (const [name, color] of types) {
    const label = document.createElement("span"),
      swatch = document.createElement("i");
    swatch.style.cssText =
      "display:inline-block;width:17px;height:7px;border-radius:5px;vertical-align:1px;margin-right:4px;background:" +
      color;
    if (parent.childElementCount) label.style.marginLeft = "11px";
    label.append(swatch, name);
    parent.append(label);
  }
}

export const open = async (canvas, names) => new Skin(await three(), canvas, names);

class Skin {
  constructor(T, canvas, names) {
    this.T = T;
    this.canvas = canvas;
    this.scene = new T.Scene();
    this.camera = new T.OrthographicCamera(-10, 10, 10, -10, 0.1, 120);
    this.renderer = new T.WebGLRenderer({ canvas, alpha: true, antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.motion = window.matchMedia("(prefers-reduced-motion: reduce)");
    this.tags = new Map();
    for (const [key, text] of Object.entries(names)) this.tag(key, text);
    this.tag("clock", "");
    this.tag("scale", document.documentElement.lang === "en" ? `Depth ×${Z}` : `깊이 ×${Z}`);
    this.en = document.documentElement.lang === "en";
    this.tag("peak", "").title = this.en
      ? "Highest temperatures in this section"
      : "이 단면의 최고 온도";
    key(this.tag("key", ""), this.en);
    this.yaw = 0.23;
    this.pitch = 0.75;
    this.bind();
    this.resize();
  }

  tag(key, text) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = text;
    tag.hidden = true;
    this.canvas.after(tag);
    this.tags.set(key, tag);
    return tag;
  }

  bind() {
    const c = this.canvas;
    let start = null;
    c.style.touchAction = "pan-y";
    c.addEventListener("pointerdown", (e) => {
      start = [e.clientX, e.clientY, this.yaw, this.pitch];
      c.setPointerCapture(e.pointerId);
    });
    c.addEventListener("pointermove", (e) => {
      if (!start) return;
      this.yaw = clamp(start[2] - (e.clientX - start[0]) * 0.007, -1.13, 1.13);
      this.pitch = clamp(start[3] + (e.clientY - start[1]) * 0.007, 0.08, 1.4);
      this.paint();
    });
    for (const kind of ["pointerup", "pointercancel"])
      c.addEventListener(kind, () => (start = null));
    c.addEventListener("dblclick", () => {
      this.yaw = 0.23;
      this.pitch = 0.75;
      this.paint();
    });
  }

  load(film) {
    this.stop();
    for (const mesh of this.scene.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.scene.clear();
    if (this.u)
      for (const { value } of Object.values(this.u)) if (value?.isTexture) value.dispose();
    this.film = film;
    this.k = this.view = null;
    if (!film) return;
    const { T } = this,
      u = (this.u = uniformSet(T, film));
    this.shots = pulses(film.head);
    this.fireTimes = this.shots.map((s) => s.lit_s);
    this.textured = -1;
    this.sceneIndex = this.stateIndex = -1;
    const add = (geo, vertexShader, fragmentShader, options = {}) => {
      const mat = new T.ShaderMaterial({
        uniforms: u,
        vertexShader,
        fragmentShader,
        side: T.DoubleSide,
        ...options,
      });
      const mesh = new T.Mesh(geo, mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = this.scene.children.length;
      this.scene.add(mesh);
      return mesh;
    };
    // The cut face masks the vessels behind it. The upper skin lets the wall
    // samples show through, while keeping the actual reflectance underneath.
    const half = u.wide.value / 2,
      depth = u.depth.value;
    add(block(T, half, depth, true), faceVertex, faceFragment, { depthWrite: false });
    add(block(T, half, depth, false), faceVertex, faceFragment, { side: T.FrontSide });
    this.tubes = add(vessels(T, film), vesselVertex, vesselFragment);
    this.beam = add(new T.CylinderGeometry(1, 1, 1, 80, 1, true), beamVertex, beamFragment, {
      transparent: true,
      depthWrite: false,
    });
    this.show(0);
  }

  stop() {
    if (this.pending) {
      cancelAnimationFrame(this.request);
      this.pending();
      this.pending = null;
    }
  }

  show(k, place, how = {}) {
    if (!this.film) return;
    const from = (this.k ?? 0) / 10,
      to = k / 10;
    this.k = k;
    this.stop();
    if (how.playing && to > from) {
      const crossed = clips(this.shots, from, to, this.motion.matches);
      if (crossed.length) return this.slow(crossed, to, how.rate > 0 ? how.rate : 1, place);
    }
    this.at(to, place);
  }

  slow(parts, to, rate, place) {
    return new Promise((done) => {
      this.pending = done;
      const reduced = this.motion.matches;
      let start = null,
        i = 0;
      const draw = (now) => {
        start ??= now;
        const { shot, at, duration } = parts[i];
        const f = clamp(((now - start) * rate) / duration);
        if (!reduced || f === 0) this.frame(shot, at(f));
        if (f === 1) {
          if (++i === parts.length) {
            this.pending = null;
            this.at(to, place);
            done();
            return;
          }
          if (reduced) this.frame(shot, at(1));
          start = null;
        }
        this.request = requestAnimationFrame(draw);
      };
      this.request = requestAnimationFrame(draw);
    });
  }

  at(t, place) {
    // The last point of the board includes the referee's later observation.
    // Before that point the two clocks must advance independently.
    const h = this.film.head,
      end = h.result?.time_s;
    if (t + 1e-9 >= end) t = Math.max(end, h.scenes_s.at(-1), h.states_s?.at(-1) ?? 0);
    let n = last(this.fireTimes, t);
    const next = this.shots[n + 1];
    if (next && t >= next.lit_s - (next.spray_ms + next.delay_ms) / 1000 - 1e-8) n++;
    const shot = this.shots[n];
    this.frame(shot, shot ? milliseconds(t - shot.lit_s) : 0, place, t);
  }

  frame(shot, ms, place, t = shot.lit_s + ms / 1000) {
    const { u, film } = this,
      h = film.head;
    // A burn or closure can appear as heat spreads between pictures.
    // Earlier films stored both on the photo clock. Never look ahead.
    const scene = Math.max(0, last(h.scenes_s, t));
    const state = Math.max(0, last(h.states_s ?? h.scenes_s, t));
    if (scene !== this.sceneIndex) {
      putPhoto(u, film, scene);
      this.sceneIndex = scene;
    }
    if (state !== this.stateIndex) {
      this.tags.get("key").lastChild.hidden = !putBurns(u, film, state);
      this.stateIndex = state;
    }
    if (shot && this.textured !== shot.n) {
      this.textured = shot.n;
      u.slice.value?.dispose();
      u.slice.value = section(this.T, film, shot.n);
      const [n, rows, columns] = film.shapes["heat" + shot.n];
      u.pixel.value.set(1 / columns, 1 / rows);
      u.scale.value.x = 1 / n;
      u.zone.value.x = shot.line[0][0];
    }
    if (shot) {
      const [i, j, a] = bracket(shot.ms, ms);
      u.frames.value.set(i / shot.ms.length, j / shot.ms.length, a);
    }
    u.measured.value = !shot ? 0 : ms >= -1e-6 ? 2 : 1;
    spray(u, shot, ms);
    u.light.value = shot && ms >= -1e-6 && ms < shot.pulse_ms - 1e-6 ? 1 : 0;
    u.spot.value.set(...(shot?.at ?? [0, 0]));
    u.hand.value.set(place?.x ?? -100, place?.y ?? -100);
    u.marked.value = shot ? 1 : 0;
    u.cut.value = shot?.line[0][1] ?? 0;
    this.beam.visible = Boolean(u.light.value);
    putWalls(this.tubes.geometry.attributes.state, film, state, shot, ms);
    this.view = { shot, ms, place };
    this.paint();
  }

  resize() {
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
    this.paint();
  }

  paint() {
    if (!this.view || !this.width) return;
    const {
      camera: c,
      u,
      view: { shot, ms },
      width: w,
      height: h,
    } = this;
    const half = u.wide.value / 2,
      cut = u.cut.value,
      depth = u.depth.value * Z;
    const a = this.yaw,
      b = this.pitch,
      center = (cut - half) * 0.5;
    const across = half * 2 * Math.cos(a) + (half + cut) * Math.abs(Math.sin(a));
    const high =
      (half * 2 * Math.abs(Math.sin(a)) + (half + cut) * Math.cos(a)) * Math.sin(b) +
      depth * Math.cos(b);
    const scale = Math.min((0.9 * w) / across, (0.76 * h) / high);
    c.right = -(c.left = (-0.5 * w) / scale);
    c.top = -(c.bottom = (-0.5 * h) / scale);
    c.position.set(
      50 * Math.sin(a) * Math.cos(b),
      50 * Math.sin(b) - depth * 0.5,
      center + 50 * Math.cos(a) * Math.cos(b),
    );
    c.lookAt(0, -depth * 0.5, center);
    c.updateProjectionMatrix();
    this.renderer.render(this.scene, c);
    this.labels(shot, ms);
  }

  labels(shot, ms) {
    const { width: w, height: h, u, T } = this;
    const cut = u.cut.value,
      h2 = u.wide.value / 2,
      small = w < 240;
    function show(tag, x, y) {
      tag.hidden = x == null || small;
      if (!tag.hidden) {
        tag.style.left = x + "px";
        tag.style.top = y + "px";
      }
    }
    for (const [name, tag] of this.tags) {
      if (name === "key") tag.hidden = small;
      else if (name === "peak") {
        tag.textContent = peakText(this.film, shot, ms, this.en);
        show(tag, tag.textContent && w >= (this.en ? 374 : 295) ? w / 2 : null, 19);
      } else if (name === "scale") show(tag, w - 42, 19);
      else if (name === "clock") {
        tag.textContent = (ms > 0 ? "+" : "") + Math.round(ms) + " ms";
        show(tag, shot ? 48 : null, 19);
      } else {
        const x = (shot && shot.at[0] < 0 ? 1 : -1) * (h2 - 1);
        const at = {
          epidermis: [x, cut, 0.03],
          dermis: [x, cut, u.fat.value * 0.53],
          fat: [x, cut, (u.depth.value + u.fat.value) / 2],
          coolant: u.wet.value && [shot.at[0], Math.max(-h2, cut - u.wet.value * 0.65), 0],
          vessel: this.film.head.vessels
            .map((v) => v.points[Math.floor(v.points.length / 2)])
            .find((p) => p[1] < cut - 0.75),
        }[name];
        if (!at) {
          show(tag, null);
          continue;
        }
        const p = new T.Vector3(at[0], -at[2] * Z, at[1]).project(this.camera);
        show(tag, clamp((1 + p.x) * w * 0.5, 29, w - 29), clamp((1 - p.y) * h * 0.5, 16, h - 16));
      }
    }
  }
}
