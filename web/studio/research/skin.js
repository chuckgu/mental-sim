// A cut through the cheek at the last pulse. Distances in this file are mm.
// x to the right, y towards the viewer, z into the skin. Only the rendering
// stretches z. The colours of the surface come from the three recorded lamps.
import { Zoom, Microscope, clamp, field, project, thermal, thermogram, frost } from "./micro.js";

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

const milliseconds = (s) => Math.round(s * 1e9) / 1e6;
const Z = 3;
// Display colours shared by the vessel material and its legend, in sRGB.
const blood = [
  [252, 48, 40],
  [255, 249, 217],
  [45, 14, 6],
];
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

// Interpolate the recorded radius, or invert a playback clock. For repeated
// samples at the same time use the last (most recent) value.
function sample(curve, t, axis = 0) {
  const other = 1 - axis;
  let i = 0;
  while (i + 1 < curve.length && curve[i + 1][axis] <= t) i++;
  const a = curve[i],
    b = curve[i + 1];
  if (!b || t <= a[axis]) return a[other];
  return a[other] + ((t - a[axis]) / (b[axis] - a[axis])) * (b[other] - a[other]);
}

function pulses(head, en) {
  const rows = head.trace.filter((row) => row.shot && row.given_j_cm2 != null);
  if (rows.length !== head.shots.length) throw new Error("Shot count differs from the trace");
  return head.shots.map((record, n) => {
    const {
      shot: { pulse_ms },
      at_mm,
    } = rows[n];
    // Only delivered sprays count. A command can request both with an empty
    // canister. The two endpoints are absolute, wet times are already relative.
    const sprays = record.sprays_s.map((pair) => pair.map((t) => milliseconds(t - record.lit_s)));
    const first = sprays[0]?.[0] ?? 0;
    const wet = record.wet.slice();
    // The first recorded area is at the end of a thermal step.
    if (wet.length && wet[0][0] > first) wet.unshift([first, 0]);
    const begin = Math.min(0, first, wet[0]?.[0] ?? 0);
    const off = Math.max(pulse_ms, sprays.at(-1)?.[1] ?? 0);
    const end = Math.max(100, off, wet.at(-1)?.[0] ?? 0);
    // One continuous clip per shot. Keep even the shortest pulse and spray
    // visible. Each knot pairs film milliseconds with a fraction of the clip.
    const pace = [[begin, 0]];
    if (begin < 0) pace.push([0, 0.25]);
    pace.push([pulse_ms, 0.58]);
    if (off > pulse_ms) pace.push([off, 0.78]);
    if (end > off) pace.push([end, 1]);
    else pace.at(-1)[1] = 1;
    // The film already locates the comparison, even when only the safe
    // robot is visible. Pick an actual square, never a gap between two.
    const through = record.through === "injury";
    const sites = through ? [...new Set(record.injured_mm)] : [];
    const site = sites[Math.floor(sites.length / 2)];
    const comparison =
      through && head.result?.hurt_mm?.length === 0
        ? en
          ? "Site of the other robot’s burn"
          : "다른 로봇이 화상을 낸 자리"
        : "";
    return { ...record, n, at: at_mm, pulse_ms, wet, sprays, pace, site, comparison };
  });
}

function spray(u, shot, ms) {
  const active = shot?.sprays.find(([a, b]) => ms >= a && ms < b);
  const wet = shot?.wet;
  const radius = wet?.length && ms >= wet[0][0] && ms <= wet.at(-1)[0] ? sample(wet, ms) : 0;
  u.wet.value = radius;
  u.spreading.value = active ? radius : 0;
  u.sprayTime.value = active ? ms - active[0] : 0;
  return Boolean(active);
}

// Interleave temperature, heat damage, material and cumulative cold exposure.
// The alpha byte is zero for recordings made without a minimum-temperature field.
function section(T, film, n) {
  const { arrays: a, shapes: s } = film,
    heat = a["heat" + n],
    damage = a["cooked" + n],
    frozen = a["frozen" + n],
    tissue = a["tissue" + n];
  const [frames, h, w] = s["heat" + n],
    data = new Uint8Array(heat.length * 4);
  if (frozen && s["frozen" + n].some((v, i) => v !== s["heat" + n][i]))
    throw Error("Frozen and temperature grids differ");
  for (let i = 0; i < heat.length; i++) {
    data[4 * i] = heat[i];
    data[4 * i + 1] = damage[i];
    data[4 * i + 2] = tissue[i % tissue.length];
    if (frozen) data[4 * i + 3] = frozen[i];
  }
  // Interpolate explicitly in the shaders after checking material IDs.
  return field(T, data, w, h * frames, false);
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
  uniform float wide, depth, epi, fat, wet, spreading, radius, light, measured, white, limit, stepC;
  uniform vec3 tone, bed;
  uniform vec2 spot, scale, pixel;
  uniform vec2 texel;
  uniform vec3 frames, zone;

  ${thermogram}
  ${frost}
  vec4 surface() {
    vec2 uv=p.xy/wide+.5;
    // Suppress pixel noise before increasing the contrast lost by looking
    // through the sheet. The reference is fixed from the first photograph.
    vec2 d=texel*.54;
    vec3 img=(texture2D(photo,uv-d).rgb + texture2D(photo,uv+d).rgb +
              texture2D(photo,uv+vec2(-d.x,d.y)).rgb + texture2D(photo,uv+vec2(d.x,-d.y)).rgb)*.25;
    vec3 measuredRGB=1.055*pow(img*(255./white),vec3(1./2.4))-.055;
    vec3 skin=clamp(tone+2.25*(measuredRGB-tone),0.,1.);
    float grain = texture2D(detail,vec2(uv.x,uv.y*.46)).r-.53;
    skin *= 1.015+.12*grain-.04*uv.y;
    float opacity=.47;
    float r=length(p.xy-spot);
    if(r<wet){
      float crystal=texture2D(detail,vec2(uv.y,uv.x*.46)).g;
      skin=mix(skin,vec3(.67,.91,1.)+(grain+crystal-.52)*.45,
               .32+.38*smoothstep(wet-.75,wet,r));
      if(r<spreading) skin=mix(skin,vec3(.86,.97,1.),.15+.5*smoothstep(spreading-.45,spreading,r));
    }
    if(light>.5) {
      float glow=exp(-abs(r-radius)*4.);
      skin=mix(skin,vec3(1.,.75,.24),.6*(1.-smoothstep(radius,radius+.1,r))+.34*glow);
    }
    // One nearest sample per square mm. The ashen tint is continuous, but
    // only a cell that meets the referee's limit gets a fine outline.
    vec2 flags=texture2D(burns,uv).rg;
    float injury=flags.r;
    skin=mix(skin,vec3(.94,.935,.91),injury);
    opacity=mix(opacity,.96,injury);
    vec2 cell=abs(fract(p.xy+wide*.5)-.5);
    vec2 px=max(fwidth(p.xy),vec2(.0001));
    vec2 edge=(.5-cell)/px;
    float stroke=step(limit,injury)*(1.-smoothstep(.45,1.35,min(edge.x,edge.y)));
    skin=mix(skin,vec3(.25,.155,.115),stroke);
    opacity=mix(opacity,1.,stroke);
    // A cold injury is a separate decision. Inset the diamond so a burn
    // still has a visible square border, even in a monochrome screenshot.
    if (flags.g>.5) {
      float d=(cell.x+cell.y-.37)/max(px.x,px.y);
      float ice=1.-smoothstep(-.6,.6,d);
      float rim=1.-smoothstep(.55,1.45,abs(d));
      skin=mix(skin,vec3(.43,.81,1.),.84*ice);
      skin=mix(skin,vec3(.025,.19,.44),rim);
      opacity=max(opacity,max(.94*ice,rim));
    }
    return vec4(skin,opacity);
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
    vec2 uv=vec2((p.x-zone.x)/zone.y,d/zone.z);
    bool valid=face<1.5 && measured>.5 && uv.x>=0. && uv.x<=1. && uv.y<=1.;
    if(valid) {
      vec2 at=clamp(uv,.5*pixel,1.-.5*pixel);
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
      vec4 sampleCut=thermogram(uv,kind);
      float c=scale.y + sampleCut.r*255.*stepC;
      base=heat(base,c);
      base=mix(base,vec3(1.,.977,.87),sampleCut.g*.82);
      base=frozenCells(base,p.xz,sampleCut.a);
      if(kind==3. && c>=100.) base=mix(vec3(1.,1.,.91),vec3(.43,.018,.105),
        .87*step(.69,fract(6.*p.x+15.*p.z)));
    }
    if(face>1.5) base*=.64+.125*x;
    base*=1.-.19*smoothstep(.82,1.,d/depth);
    return base;
  }

  void main() {
    if(face<.5) gl_FragColor=surface();
    else if(face>2.5 || !gl_FrontFacing) gl_FragColor=vec4(bed,1.);
    else gl_FragColor=vec4(section(),1.);
  }
`;

// The rings are *samples of the wall* at eight azimuths, already in order
// along each centreline. Never join two ends just because they share a pixel.
function vessels(T, film) {
  const {
    head,
    arrays: { rings, ring_segment: pieces },
  } = film;
  const centres = [],
    position = [],
    normal = [],
    index = [];
  for (let j = 0; j < pieces.length; ++j) {
    const same = j > 0 && head.segments[pieces[j]][0] === head.segments[pieces[j - 1]][0];
    const c = [0, 0, 0];
    for (let i = 0; i < 24; ++i) c[i % 3] += rings[j * 24 + i] / 8000;
    centres.push(c);
    for (let i = 0; i < 8; ++i) {
      const k = 8 * j + i,
        next = 8 * j + ((i + 1) % 8);
      for (let a = 0; a < 3; a++) {
        const x = rings[k * 3 + a] / 1000;
        position.push(x);
        normal.push(x - c[a]);
      }
      if (same) index.push(k - 8, k, next, next, next - 8, k - 8);
    }
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(position, 3));
  geometry.setAttribute("normal", new T.Float32BufferAttribute(normal, 3));
  geometry.setAttribute(
    "state",
    new T.BufferAttribute(new Float32Array(pieces.length * 16), 2).setUsage(T.DynamicDrawUsage),
  );
  geometry.setIndex(index);
  return { geometry, centres };
}

const vesselVertex =
  project +
  `
  attribute vec2 state;
  varying vec3 N;
  varying vec3 reading;
  void main(){
    gl_Position=project(position);
    N=normalize(vec3(normal.x,-normal.z/stretch,normal.y));
    // Interpolate temperature but keep the two labels separate. An open to
    // closed boundary must never show a false pale band between the two.
    reading=vec3(state.x,float(state.y==1.),float(state.y==2.));
  }
`;

const vesselFragment =
  thermal +
  `
  varying vec3 p, N;
  varying vec3 reading;
  uniform float cut,wide;
  uniform vec3 flow, pale, closed, bed;
  void main(){
    if (p.y>cut || max(abs(p.x),abs(p.y))>wide*.5 || p.z<0.) discard;
    vec3 n=normalize(N);
    vec3 incident=normalize(vec3(-.42,.74,.52));
    float lit=max(0.,dot(n,incident));
    vec3 color;
    if(reading.z>=.5) color=closed*(.55+.68*lit);
    else if(reading.y>=.5) color=pale*(.91+.13*lit);
    else {
      vec3 halfway=normalize(incident+normalize(cameraPosition));
      float shine=pow(max(0.,dot(n,halfway)),10.);
      color=flow*(.78+.28*lit)+vec3(.56,.41,.34)*shine;
      if(reading.x>36.) color=mix(color,heat(color,reading.x),.6);
    }
    color=mix(color,bed,.025+.31*smoothstep(.12,.84,p.z));
    gl_FragColor=vec4(color,1.);
  }
`;

// The cuff is a visual guide, not a tissue measurement. Its inner diameter
// is the beam diameter. The standoff above the surface is in display units.
function cuff(T, radius) {
  const shape = [
    [0, 0.03],
    [0.03, 0],
    [0.21, 0],
    [0.26, 0.05],
    [0.26, 0.36],
    [0.21, 0.4],
    [0.03, 0.4],
    [0, 0.36],
    [0, 0.03],
  ];
  return new T.LatheGeometry(
    shape.map(([x, y]) => new T.Vector2(radius + x, y)),
    112,
  );
}

const cuffVertex =
  project +
  `
  uniform vec2 hand;
  uniform float height;
  varying vec3 N;
  varying float rim;
  void main(){
    gl_Position=project(vec3(hand+position.xz,-(height+position.y)/stretch));
    N=normal;
    rim=position.y;
  }
`;
const cuffFragment = `
  varying vec3 N,p;
  varying float rim;
  uniform vec2 hand;
  uniform float light;
  void main(){
    vec3 n=normalize(N);
    vec2 outward=normalize(p.xy-hand);
    vec3 ray=reflect(-normalize(cameraPosition),n);
    float face=dot(outward,vec2(-.8,.6));
    float bar=.5+.5*sin(15.*ray.x+3.*ray.z+5.*face);
    float side=smoothstep(.025,.06,rim)*(1.-smoothstep(.324,.365,rim));
    vec3 steel=mix(vec3(.28,.32,.35),vec3(.95,.98,1.),.47+.22*n.y+.26*bar);
    steel*= .78+.21*face+.2*bar*bar;
    steel+=vec3(.27)*(1.-side)*smoothstep(.4,1.,n.y);
    steel+=light*vec3(.64,.36,.08)*max(0.,-dot(n.xz,outward));
    gl_FragColor=vec4(steel,mix(.82,.62,side));
  }
`;

// Fine jets leaving the rim during an actual spray. Their envelope follows
// the recorded wet radius. Nothing is emitted while only the deposited film remains.
function jets(T) {
  const data = [];
  for (let i = 0; i < 240; i++) data.push(i, 0, 0, i, 1, 0);
  const geometry = new T.BufferGeometry();
  geometry.setAttribute("position", new T.Float32BufferAttribute(data, 3));
  return geometry;
}
const jetVertex =
  project +
  `
  uniform vec2 spot;
  uniform float height, sprayTime, spreading, radius, cut, wide;
  varying float visibility;
  void main(){
    float i=position.x;
    float turn=i*2.39996;
    float d=sqrt(fract(i*.371+ .319));
    float t=fract(i*.731+sprayTime*.049);
    float progress=max(0.,t-.083*position.y);
    vec2 source=radius*vec2(cos(turn),sin(turn));
    // A line in front of the beam axis exposes part of the near half, too.
    // Fold only the streams that would end on the removed side.
    vec2 dest=spreading*d*vec2(cos(turn),sin(turn));
    if(spot.y+dest.y>cut)dest.y=-dest.y;
    vec2 point=spot+mix(source,dest,progress);
    vec2 end=spot+dest;
    visibility=max(abs(end.x),abs(end.y))<=wide*.5 && end.y<=cut ?
                (.18+.5*d)*(1.-.92*position.y) : 0.;
    gl_Position=project(vec3(point,-height*(1.-progress)/stretch));
  }
`;
const jetFragment = `
  varying float visibility;
  void main(){gl_FragColor=vec4(.86,.96,1.,visibility);}
`;

// A transparent cylinder traces the incoming light only while the source is on.
const beamVertex =
  project +
  `
  uniform vec2 spot;
  uniform float radius, height;
  varying vec2 v;
  void main() {
    v=uv;
    gl_Position=project(vec3(spot+position.xz*radius,-(position.y+.5)*height/stretch));
  }
`;
const beamFragment = `
  varying vec3 p;
  varying vec2 v;
  uniform vec2 spot;
  uniform float radius,beamHalf;
  void main(){
    if(beamHalf>=0.&&abs(p.x-spot.x)>=beamHalf)discard;
    float height=v.y;
    float rim=smoothstep(.72,1.,1.-abs(dot((p.xy-spot)/radius,normalize(cameraPosition.xz))));
    float shine=pow(1.-height,22.);
    vec3 c=mix(vec3(1.,.60,.085),vec3(1.,1.,.8),shine);
    float visible=mix(1.,smoothstep(0.,.8,height),smoothstep(0.,.65,p.y-spot.y));
    gl_FragColor=vec4(c,visible*(.13+.4*rim+.32*shine+.21*pow(height,20.)));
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
  if (top) face(0, d, c, b, a);
  else {
    face(1, c, d, down(d), down(c));
    face(2, d, a, down(a), down(d));
    face(2, b, c, down(c), down(b));
    face(3, a, b, down(b), down(a));
    face(3, down(d), down(c), down(b), down(a));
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
  const sums = [0, 0, 0];
  for (let k = 0; k < nx * ny * 3; k++) sums[2 - (k % 3)] += film.arrays.pictures[k];
  const tone = new T.Vector3(
    ...sums.map((sum) => 1.055 * (sum / (nx * ny * h.white)) ** (1 / 2.4) - 0.055),
  );
  const [flow, pale, closed] = blood.map((rgb) => new T.Vector3(...rgb).divideScalar(255));
  const values = {
    stretch: Z,
    wide: h.size_mm,
    depth: h.layers_mm.reduce((a, b) => a + b, 0),
    epi: h.epidermis_mm,
    fat: h.epidermis_mm + h.layers_mm[1],
    white: h.white,
    flow,
    pale,
    closed,
    tone,
    bed: tone.clone().lerp(new T.Vector3(0.89, 0.59, 0.48), 0.55),
    texel: new T.Vector2(1 / nx, 1 / ny),
    limit: h.burnt,
    radius: h.beam_mm / 2,
    beamHalf: -1,
    light: 0,
    fluence: h.light_step > 0 ? 255 / h.light_step : 0,
    wet: 0,
    spreading: 0,
    sprayTime: 0,
    height: 3.6,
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

// Both masks share the 1 mm² grid. Only burns have a visible tint below
// the threshold. A pixel can count towards both areas at the same time.
function putInjuries(u, { head, arrays }, state) {
  const field = u.burns.value;
  const { data, width, height } = field.image;
  const offset = state * width * height;
  const burns = [],
    frozen = [];
  for (let i = 0; i < width * height; ++i) {
    const hot = arrays.burnt[offset + i],
      cold = arrays.frozen[offset + i];
    const x = (i % width) + 0.5 - width / 2,
      y = Math.floor(i / width) - height / 2;
    data[4 * i] = hot;
    data[4 * i + 1] = cold / 255 >= head.frozen ? 255 : 0;
    if (hot / 255 >= head.burnt) burns.push({ x, y, injury: hot });
    if (data[4 * i + 1]) frozen.push({ x, y, injury: cold });
  }
  field.needsUpdate = true;
  const strongest = (a, b) => b.injury - a.injury;
  return { burns: burns.sort(strongest), frozen: frozen.sort(strongest) };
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

// Map both ends of a board update to the same playback clock. Crossing a
// tick inside a spray splits it without replaying the earlier part or
// looking ahead to a later state. Short pulses still get time on screen.
function clips(shots, from, to) {
  const result = [];
  for (const shot of shots) {
    const start = sample(shot.pace, milliseconds(from - shot.lit_s));
    const stop = sample(shot.pace, milliseconds(to - shot.lit_s));
    if (stop <= start) continue;
    result.push({
      shot,
      duration: 2500 * (stop - start),
      at: (f) => sample(shot.pace, start + f * (stop - start), 1),
    });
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
  const swatches = blood.map((rgb) => "rgb(" + rgb.join(",") + ")");
  const types = [
    [en ? "Flowing" : "피가 흐름", swatches[0]],
    [en ? "Looks pale" : "하얘짐", swatches[1]],
    [en ? "Closed" : "닫힘", swatches[2]],
  ];
  parent.style.cssText =
    "display:flex;flex-wrap:wrap;gap:0 8px;top:auto;bottom:10px;left:10px;transform:none;line-height:1.65;padding:2px 7px;width:max-content";
  for (const [name, color] of types) {
    const label = document.createElement("span"),
      swatch = document.createElement("i");
    swatch.style.cssText =
      "display:inline-block;width:14px;height:7px;border-radius:5px;vertical-align:1px;margin-right:4px;box-shadow:0 0 0 1px var(--screen-muted);background:" +
      color;
    label.append(swatch, name);
    parent.append(label);
  }
}

function clock(ms, en) {
  const t = Math.round(ms);
  if (t < 0 && t >= -1) return en ? "Just before" : "쏘기 직전";
  if (t >= 1000) return Math.round(t / 100) / 10 + (en ? " s later" : "초 뒤");
  return (t > 0 ? "+" : "") + t + " ms";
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
    this.en = document.documentElement.lang === "en";
    this.events = new AbortController();
    this.tags = new Map();
    for (const [key, text] of Object.entries(names)) this.tag(key, text);
    this.tag("burn", this.en ? "Burn" : "화상");
    this.tag("frostbite", this.en ? "Frostbite" : "냉동 손상");
    for (const name of ["vessel", "burn", "frostbite"]) {
      const line = document.createElement("i");
      line.style.cssText =
        "position:absolute;top:100%;left:50%;height:1px;transform-origin:0 50%;background:var(--screen-text);box-shadow:0 1px 1px var(--screen-line);opacity:.8";
      this.tags.get(name)?.append(line);
    }
    this.tag("clock", "");
    this.tag("comparison", "");
    this.tag("scale", this.en ? `Depth ×${Z}` : `깊이 ×${Z}`);
    this.tag("peak", "").title = this.en
      ? "Highest temperatures in this section"
      : "이 단면의 최고 온도";
    key(this.tag("key", ""), this.en);
    canvas.setAttribute("role", "img");
    if (!canvas.hasAttribute("aria-label"))
      canvas.setAttribute("aria-label", this.en ? "Skin cross-section" : "피부 단면");
    this.yaw = 0.23;
    this.pitch = 0.75;
    this.bind();
    this.resize();
  }

  tag(key, text) {
    const tag = document.createElement("span");
    tag.className = "tag";
    tag.textContent = text;
    tag.setAttribute("aria-hidden", "true");
    tag.hidden = true;
    this.canvas.after(tag);
    this.tags.set(key, tag);
    return tag;
  }

  bind() {
    const c = this.canvas;
    const on = (source, type, fn) => source.addEventListener(type, fn, { signal: this.events.signal });
    this.zoom = new Zoom(this, on);
    // A taller verdict column can stretch the canvas without resizing the
    // timeline. Reproject the leaders with the new height of the skin.
    this.sizeChanges = new ResizeObserver(([{ contentRect: r }]) => {
      if (r.width !== this.width || r.height !== this.height) this.resize();
    });
    this.sizeChanges.observe(c);
    // The comparison page hides an empty side and reuses its canvas later.
    // Watch only its ancestor chain, not every text update in the timeline.
    this.removal = new MutationObserver(() => {
      if (!c.isConnected) this.dispose();
      else if (c.hidden && this.film) this.load(null);
    });
    this.removal.observe(c, { attributeFilter: ["hidden"] });
    for (let parent = c.parentNode; parent; parent = parent.parentNode)
      this.removal.observe(parent, { childList: true });
    on(window, "pagehide", (e) => {
      if (!e.persisted) return this.dispose();
      // A page cached for Back can be shown again without another open().
      const { film, k, view } = this;
      this.load(null);
      window.addEventListener(
        "pageshow",
        () => {
          this.resize();
          this.load(film);
          if (film) this.show(k, view?.place);
        },
        { once: true, signal: this.events.signal },
      );
    });
  }

  load(film) {
    if (this.disposed) return;
    this.stop();
    this.lens?.node.remove();
    this.lens = null;
    this.zoom.reset();
    for (const mesh of this.scene.children) {
      mesh.geometry.dispose();
      mesh.material.dispose();
    }
    this.scene.clear();
    if (this.u) {
      for (const { value } of Object.values(this.u)) if (value?.isTexture) value.dispose();
      this.u = this.surface = this.tubes = this.beam = this.guide = this.spray = null;
      this.shots = this.centres = this.beginTimes = this.burns = this.frozen = null;
      this.renderer.renderLists.dispose();
    }
    this.film = film;
    this.zoom.sync();
    this.k = this.view = null;
    if (!film) {
      for (const tag of this.tags.values()) tag.hidden = true;
      this.canvas.removeAttribute("aria-description");
      this.renderer.clear();
      return;
    }
    const { T } = this,
      u = (this.u = uniformSet(T, film));
    this.shots = pulses(film.head, this.en);
    this.frostName = this.en ? "Frostbite" : film.arrays.frozen0 ? "동상" : "냉동 손상";
    this.beginTimes = this.shots.map((s) => s.lit_s + s.pace[0][0] / 1000);
    this.textured = -1;
    this.sceneIndex = this.stateIndex = -1;
    const add = (geo, vertexShader, fragmentShader, options = {}, Kind = T.Mesh) => {
      const mat = new T.ShaderMaterial({
        uniforms: u,
        vertexShader,
        fragmentShader,
        side: T.DoubleSide,
        ...options,
      });
      const mesh = new Kind(geo, mat);
      mesh.frustumCulled = false;
      mesh.renderOrder = this.scene.children.length;
      this.scene.add(mesh);
      return mesh;
    };
    // Opaque tissue behind the rings, then the photograph in front of them.
    const half = u.wide.value / 2,
      depth = u.depth.value;
    add(block(T, half, depth, false), faceVertex, faceFragment);
    const tubes = vessels(T, film);
    this.centres = tubes.centres;
    this.tubes = add(tubes.geometry, vesselVertex, vesselFragment);
    this.surface = add(block(T, half, depth, true), faceVertex, faceFragment, {
      side: T.FrontSide,
      transparent: true,
      depthWrite: false,
    });
    this.beam = add(new T.CylinderGeometry(1, 1, 1, 80, 1, true), beamVertex, beamFragment, {
      transparent: true,
      depthWrite: false,
    });
    const clear = { transparent: true, depthWrite: false, side: T.FrontSide };
    this.spray = add(jets(T), jetVertex, jetFragment, clear, T.LineSegments);
    this.guide = add(cuff(T, u.radius.value), cuffVertex, cuffFragment, clear);
    this.show(0);
  }

  dispose() {
    if (this.disposed) return;
    this.events.abort();
    this.sizeChanges.disconnect();
    this.removal.disconnect();
    this.load(null);
    for (const tag of this.tags.values()) tag.remove();
    this.tags.clear();
    this.zoom.root.remove();
    this.renderer.dispose();
    this.renderer.forceContextLoss();
    this.disposed = true;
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
    if (how.playing && to > from && !this.motion.matches) {
      const crossed = clips(this.shots, from, to);
      if (crossed.length) return this.slow(crossed, to, how.rate > 0 ? how.rate : 1, place);
    }
    this.at(to, place);
  }

  slow(parts, to, rate, place) {
    return new Promise((done) => {
      this.pending = done;
      let start = null,
        i = 0;
      const draw = (now) => {
        if (this.motion.matches) {
          this.pending = null;
          this.at(to, place);
          done();
          return;
        }
        start ??= now;
        const { shot, at, duration } = parts[i];
        const f = clamp(((now - start) * rate) / duration);
        this.frame(shot, at(f));
        if (f === 1) {
          if (++i === parts.length) {
            this.pending = null;
            this.at(to, place);
            done();
            return;
          }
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
    if (t + 1e-9 >= end) t = Math.max(end, h.scenes_s.at(-1), h.states_s.at(-1));
    const shot = this.shots[last(this.beginTimes, t)];
    this.frame(shot, shot ? milliseconds(t - shot.lit_s) : 0, place, t);
  }

  frame(shot, ms, place, t = shot.lit_s + ms / 1000) {
    const { u, film } = this,
      h = film.head;
    // Burns, frostbite and vessel closure can change between photographs.
    const scene = Math.max(0, last(h.scenes_s, t));
    const state = Math.max(0, last(h.states_s, t));
    if (scene !== this.sceneIndex) {
      putPhoto(u, film, scene);
      this.sceneIndex = scene;
    }
    if (state !== this.stateIndex) {
      ({ burns: this.burns, frozen: this.frozen } = putInjuries(u, film, state));
      this.summary = this.describe(state);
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
    const frames = shot ? bracket(shot.ms, ms) : null;
    if (shot) {
      const [i, j, a] = frames;
      u.frames.value.set(i / shot.ms.length, j / shot.ms.length, a);
    }
    u.measured.value = !shot ? 0 : ms >= -1e-6 ? 2 : 1;
    this.spray.visible = spray(u, shot, ms);
    u.light.value = shot && ms >= -1e-6 && ms < shot.pulse_ms - 1e-6 ? 1 : 0;
    u.spot.value.set(...(shot?.at ?? [0, 0]));
    // The policy reports a hand position between shots. During delivery
    // the recorded impact can differ from it by the placement error.
    if (shot && (!place || u.light.value || this.spray.visible || ms <= 0))
      u.hand.value.copy(u.spot.value);
    else u.hand.value.set(place?.x ?? 0, place?.y ?? 0);
    u.cut.value = shot?.line[0][1] ?? 0;
    putWalls(this.tubes.geometry.attributes.state, film, state, shot, ms);
    this.view = {
      shot,
      ms,
      place,
      frames,
      wallIndex: shot ? last(shot.walls_ms, ms) : -1,
      time: shot ? clock(ms, this.en) : "",
      peak: peakText(film, shot, ms, this.en),
    };
    this.paint();
  }

  resize() {
    if (this.disposed) return;
    const { width, height } = this.canvas.getBoundingClientRect();
    if (!width || !height) return;
    const panel = this.canvas.closest(".view.pair");
    this.small = width < 240 || panel?.classList.contains("swapped");
    const inset = panel?.querySelector("img:not([hidden])");
    this.inset = inset?.offsetWidth || 0;
    this.insetHeight = inset?.offsetHeight || 0;
    this.zoom.sync();
    const mode = panel?.querySelector(".mode:not([hidden])");
    this.footer = mode ? mode.offsetHeight + 16 : 9;
    const legend = this.tags.get("key");
    legend.style.bottom = mode ? `${mode.offsetHeight + 15}px` : "10px";
    legend.style.maxWidth = `${Math.max(0, width - this.inset - 28)}px`;
    this.width = width;
    this.height = height;
    this.renderer.setSize(width, height, false);
    this.paint();
  }

  paint() {
    if (!this.view || !this.width) return;
    // The complete patch always shows the delivered beam. Its section
    // can miss the source even when coolant reaches the chosen injury.
    this.beam.visible = Boolean(this.u.light.value);
    if (this.zoom.level && !this.small) this.lens ??= new Microscope(this);
    if (this.zoom.level >= 1 && !this.small) return this.lens.draw(this.zoom.level);
    if (this.lens) {
      this.lens.node.hidden = true;
      this.lens.mesh.visible = false;
      this.u.stretch.value = Z;
      this.u.beamHalf.value = -1;
    }
    const {
      camera: c,
      u,
      view: { shot },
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
    if (this.zoom.level && !this.small)
      return this.lens.draw(this.zoom.level, { a, b, center, span: w / scale, stretch: Z });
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
    this.labels(shot);
  }

  describe(state) {
    const { head: h, arrays: a } = this.film;
    const n = h.segments.length;
    let closed = 0,
      pale = 0;
    for (let i = state * n; i < (state + 1) * n; i++) {
      if (a.around[i] / 255 >= h.round) closed++;
      else if (a.pale[i]) pale++;
    }
    const flowing = n - closed - pale;
    return this.en
      ? `Depth ×${Z}. Vessel segments. ${flowing} flowing, ${pale} pale but open, ${closed} closed. Burn area ${this.burns.length} mm². Frostbite area ${this.frozen.length} mm².`
      : `깊이 ${Z}배. 혈관 조각 중 ${flowing}개에 피가 흐르고, ${pale}개는 하얗지만 열려 있고, ${closed}개는 닫혔습니다. 화상 면적 ${this.burns.length} mm². ${this.frostName} 면적 ${this.frozen.length} mm².`;
  }

  labels(shot) {
    const { width: w, height: h, u, T, tags, en } = this;
    const { time, peak } = this.view;
    const coolant = u.wet.value || this.spray.visible ? tags.get("coolant")?.textContent : "";
    // Let the reader query the current image without announcing each frame.
    this.canvas.setAttribute(
      "aria-description",
      [time, coolant, peak, shot?.comparison, this.summary].filter(Boolean).join(" "),
    );
    if (this.small) {
      for (const tag of tags.values()) tag.hidden = true;
      return;
    }
    const cut = u.cut.value,
      half = u.wide.value / 2;
    const point = new T.Vector3();
    const project = (x, y, z) => {
      point.set(x, -z * Z, y).project(this.camera);
      return [(1 + point.x) * w * 0.5, (1 - point.y) * h * 0.5];
    };
    // Use the highest visible vessel and the most injured visible square.
    // An injury in front of the section must not point into healthy skin.
    let vessel,
      best = Infinity;
    // The tube has to be visible through the transparent top, not behind
    // the opaque face of the cut or a side wall.
    const dx = (Z * Math.sin(this.yaw)) / Math.tan(this.pitch),
      dy = (Z * Math.cos(this.yaw)) / Math.tan(this.pitch);
    for (const [x, y, z] of this.centres) {
      if (y > cut || Math.max(Math.abs(x), Math.abs(y)) > half) continue;
      if (y + z * dy > cut - 0.1 || Math.abs(x + z * dx) > half - 0.1) continue;
      // Prefer a ring whose projection is clear of the applicator rim.
      const zHand = z + u.height.value / Z;
      const radial = Math.hypot(x + zHand * dx - u.hand.value.x, y + zHand * dy - u.hand.value.y);
      const p = project(x, y, z);
      const score = p[1] + (Math.abs(radial - u.radius.value) < 0.55 ? h : 0);
      if (score < best) {
        best = score;
        vessel = p;
      }
    }
    const anchor = (cells) => {
      const cell = cells.find((c) => c.y < cut);
      return cell && project(cell.x, cell.y + Math.min(1, cut - cell.y) * 0.5, 0);
    };
    const burn = anchor(this.burns),
      cold = anchor(this.frozen);
    const set = (key, shown, text) => {
      const tag = tags.get(key);
      if (!tag) return;
      if (text && tag.firstChild?.nodeValue !== text) {
        if (tag.firstChild) tag.firstChild.nodeValue = text;
        else tag.textContent = text;
      }
      tag.hidden = !shown;
    };
    set("clock", shot, time);
    set("scale", true, en ? `Depth ×${Z}` : `깊이 ×${Z}`);
    set("key", true);
    set("peak", peak, peak);
    set("vessel", vessel);
    const suffix = en ? " in cutaway" : " · 잘라낸 쪽";
    set("burn", this.burns.length, (en ? "Burn" : "화상") + (burn ? "" : suffix));
    set("frostbite", this.frozen.length, this.frostName + (cold ? "" : suffix));
    set("comparison", shot?.comparison, shot?.comparison);
    const [sx, sy] = shot?.at ?? [0, 0];
    const wet = u.wet.value;
    // A cap behind the cut can be narrower than the recorded wet disk.
    const visibleWet = coolant && sy - wet <= cut;
    set("coolant", visibleWet);
    for (const name of ["epidermis", "dermis", "fat"]) set(name, true);
    const place = layout(this);
    place("clock", 48, 19);
    place("scale", w - 42, 19);
    place("peak", w / 2, 19);
    place("comparison", w / 2, 49);

    const x = (shot && shot.at[0] < 0 && !this.inset ? 1 : -1) * (half - 1);
    place("epidermis", ...project(x, cut, 0.03));
    place("dermis", ...project(x, cut, u.fat.value * 0.53));
    place("fat", ...project(x, cut, (u.depth.value + u.fat.value) / 2));
    if (vessel) place("vessel", vessel[0] + (vessel[0] > w / 2 ? 40 : -40), vessel[1] - 38, vessel);
    if (burn) place("burn", burn[0] + (burn[0] > w / 2 ? -39 : 39), burn[1] - 37, burn);
    else if (this.burns.length) place("burn", w - 72, 48);
    if (cold) place("frostbite", cold[0] + (cold[0] > w / 2 ? 54 : -54), cold[1] - 39, cold);
    else if (this.frozen.length) place("frostbite", 80, 48);
    if (visibleWet) {
      const front = Math.min(sy, cut);
      const py = Math.max(-half + 0.7, front - Math.min(7.6, 0.7 * (front - sy + wet)));
      const reach = Math.sqrt(Math.max(0, wet * wet - (py - sy) ** 2));
      const px = clamp(sx + Math.sign(sx || 1) * Math.min(3.6, wet * 0.6, reach), -half + 1, half - 1);
      place("coolant", ...project(px, py, 0));
    }
  }
}

// Place a tag by its anchor or on the nearest free edge of an existing
// label. Measure in the page font, including the English two-word labels.
// Read the boxes in one pass, before writing any of their positions.
function layout({ width: w, height: h, inset, tags, zoom }) {
  const boxes = zoom.box ? [zoom.box] : [];
  const sizes = new Map();
  for (const [name, tag] of tags) {
    if (tag.hidden) continue;
    const a = tag.offsetWidth / 2,
      b = tag.offsetHeight / 2;
    if (name === "key") boxes.push([0, 10 + 2 * a, tag.offsetTop, h]);
    else sizes.set(name, [a, b]);
  }
  if (inset) boxes.push([w - inset - 12, w, h - inset - 12, h]);
  return (name, x, y, anchor) => {
    if (!sizes.has(name)) return;
    const [a, b] = sizes.get(name),
      tag = tags.get(name);
    const xs = [clamp(x, a + 4, w - a - 4)],
      ys = [clamp(y, b + 4, h - b - 4)];
    for (const [l, r, t, d] of boxes) {
      xs.push(l - a - 4, r + a + 4);
      ys.push(t - b - 4, d + b + 4);
    }
    let score = Infinity,
      cx = xs[0],
      cy = ys[0];
    for (const i of xs)
      for (const j of ys) {
        if (i < a + 3 || i > w - a - 3 || j < b + 3 || j > h - b - 3) continue;
        const cost = (x - i) ** 2 + (y - j) ** 2;
        if (
          cost >= score ||
          boxes.some(([l, r, t, d]) => i + a + 3 > l && i - a - 3 < r && j + b + 3 > t && j - b - 3 < d)
        )
          continue;
        cx = i;
        cy = j;
        score = cost;
      }
    boxes.push([cx - a, cx + a, cy - b, cy + b]);
    tag.style.left = cx + "px";
    tag.style.top = cy + "px";
    const line = tag.firstElementChild;
    if (!line) return;
    line.hidden = !anchor;
    if (!anchor) return;
    const down = anchor[1] >= cy;
    const dx = anchor[0] - cx,
      dy = anchor[1] - cy + (down ? -b : b);
    line.style.top = down ? "100%" : "0";
    line.style.width = Math.max(0, Math.hypot(dx, dy) - 5) + "px";
    line.style.transform = "rotate(" + Math.atan2(dy, dx) + "rad)";
  };
}
