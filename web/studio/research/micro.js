// The two views share the clipping plane, thermal colour scale, and
// interpolation inside a single tissue. This module owns the zoom UI
// and the illustrative microscopic structures. All lengths are in mm.

export const clamp = (x, a = 0, b = 1) => Math.max(a, Math.min(b, x));
export function field(T, data, width, height, linear = true) {
  const tex = new T.DataTexture(data, width, height);
  if (linear) tex.minFilter = tex.magFilter = T.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

export const project = `
  varying vec3 p;
  uniform float stretch;
  vec4 project(vec3 a) {
    p=a;
    return projectionMatrix*modelViewMatrix*vec4(a.x,-a.z*stretch,a.y,1.);
  }
`;

export const thermal = `
  vec3 heat(vec3 base, float c) {
    vec3 warm = mix(vec3(1.,.68,.13),vec3(1.,.245,.07), smoothstep(45.,72.,c));
    warm = mix(warm,vec3(.72,.028,.16),smoothstep(72.,97.,c));
    base = mix(base, vec3(.27,.84,1.),.88*(1.-smoothstep(-10.,31.,c)));
    return mix(base, warm, .94*smoothstep(36.,50.,c));
  }
`;

// A frozen fraction is cumulative. A cool colour alone would disappear
// when the pulse reheats the skin. Draw hollow diamonds over the original
// tissue, even when the same place is also damaged by heat.
export const frost = `
  vec3 frozenCells(vec3 base, vec2 q, float fraction) {
    float dx=max(fwidth(q.x),.00001);
    if(fraction<=0.)return base;
    float pitch=max(.010,dx*10.);
    vec2 local=abs(fract(q/pitch)-.5);
    float edge=abs(local.x+local.y-.32);
    float border=1.-smoothstep(.085,.145,edge);
    float rim=1.-smoothstep(.025,.07,edge);
    vec3 fill=mix(base,vec3(.54,.82,.93),.46);
    vec3 ice=mix(mix(fill,vec3(.93,.985,1.),border),vec3(.018,.155,.29),rim);
    return mix(base,ice,fraction);
  }
`;

export const thermogram = `
 // A bilinear sample can span four different materials. Reject mismatches
 // before normalization. Never give blood the temperature of a fibre.
 vec4 thermogram(vec2 uv,float kind){
   vec2 p0=uv/pixel-.5;
   vec2 f=fract(p0),i=floor(p0);
   vec4 sum=vec4(0.);
   for(int k=0;k<2;k++)for(int l=0;l<2;l++){
     vec2 dp=vec2(float(l),float(k));
     vec2 q=clamp((i+dp+.5)*pixel,.5*pixel,1.-.5*pixel);
     vec2 factors=mix(1.-f,f,dp);
     float w=factors.x*factors.y;
     vec4 v0=texture2D(slice,vec2(q.x,q.y*scale.x+frames.x));
     vec4 v1=texture2D(slice,vec2(q.x,q.y*scale.x+frames.y));
     float part=w*float(abs(v0.b*255.-kind)<.5);
     sum+=vec4(mix(v0.rg,v1.rg,frames.z),1.,v0.a)*part;
   }
   sum.rga/=max(sum.b,.000001);
   return sum;
 }
`;

// Four optical stops. Between stops the field of view changes geometrically,
// so the same wheel or pinch motion makes the same relative change in scale.
const stops = [16, 4, 0.6, 0.15];
const smooth = (x) => x * x * (3 - 2 * x);
const lerp = (a, b, t) => a + (b - a) * t;
const magnify = (a, b, t) => a * Math.pow(b / a, t);
const unit = (d) => (d >= 1 ? d.toFixed(1) + " mm" : Math.round(d * 1000) + " µm");
const px = (v) => Math.round(v) + "px";
const tr = (el, name, css = "") => {
  const child = document.createElement(name);
  if (css) child.style.cssText = css;
  el.append(child);
  return child;
};

export class Zoom {
  constructor(view, listen) {
    this.view = view;
    const { canvas: c, en } = view;
    this.help = en
      ? "Zoom with + or −, the wheel or pinch. Drag or use arrows to move. Home resets. Clotted blood can look pale in the surface photograph."
      : "+/− 키, 휠, 두 손가락으로 확대합니다. 끌거나 방향키로 이동하고 Home으로 돌아갑니다. 굳은 피는 표면 사진에서 하얗게 보일 수 있습니다.";
    this.root = document.createElement("div");
    this.root.style.cssText =
      "position:absolute;z-index:2;top:7px;left:50%;transform:translateX(-50%);display:flex;gap:2px;padding:3px;border-radius:9px;background:var(--screen-veil);box-shadow:0 0 0 1px var(--screen-line);max-width:calc(100% - 12px)";
    this.root.setAttribute("role", "group");
    this.root.setAttribute("aria-label", en ? "Zoom into skin" : "피부 확대");
    this.root.title = this.help;
    c.after(this.root);
    this.buttons = (
      en ? ["Whole", "Section", "Vessel", "Epidermis"] : ["전체", "단면", "혈관", "표피"]
    ).map((name, i) => {
      const b = tr(
        this.root,
        "button",
        "border:0;border-radius:6px;background:transparent;padding:0 9px;font-size:12px;height:27px;font-weight:600;color:var(--screen-text);min-width:38px;",
      );
      b.type = "button";
      b.textContent = name;
      b.title = name + " · " + unit(stops[i]);
      listen(b, "click", () => this.go(i));
      return b;
    });
    this.reset();
    this.bind(c, listen);
  }

  reset() {
    cancelAnimationFrame(this.frame);
    this.level = this.target = 0;
    this.pan = [0, 0];
    this.active = -1;
    this.pointers = new Map();
    this.sync();
  }

  sync() {
    const { canvas, small, film } = this.view;
    const enabled = film && !small;
    this.root.hidden = !enabled;
    canvas.tabIndex = enabled ? 0 : -1;
    // The shared focus rule raises a control above its neighbours. Keep
    // this one behind its own labels and buttons when it has focus.
    canvas.style.zIndex = enabled ? "0" : "";
    canvas.style.outlineOffset = "-3px";
    canvas.style.touchAction = enabled ? "none" : "pan-y";
    this.panelWidth = enabled ? this.root.offsetWidth : 0;
    this.box = enabled
      ? [this.root.offsetLeft - this.panelWidth / 2, this.root.offsetLeft + this.panelWidth / 2, 4, 43]
      : null;
    this.select();
  }

  select() {
    const n = Math.round(this.target);
    if (n === this.active) return;
    this.active = n;
    for (const [i, b] of this.buttons.entries()) {
      b.setAttribute("aria-pressed", String(i === n));
      b.style.backgroundColor = i === n ? "var(--screen-text)" : "transparent";
      b.style.color = i === n ? "var(--screen)" : "var(--screen-text)";
    }
  }

  go(level, animate = true, reset = true) {
    const to = clamp(level, 0, 3),
      from = this.level;
    const { view: v } = this;
    if (!v.film || v.small) return;
    cancelAnimationFrame(this.frame);
    if (reset || !to) this.pan = [0, 0];
    this.target = to;
    this.select();
    if (!animate || v.motion.matches || Math.abs(to - from) < 0.005) {
      this.level = to;
      v.paint();
      return;
    }
    let start;
    const duration = Math.min(930, 185 + Math.abs(to - from) * 265);
    const step = (now) => {
      // Build and upload the two procedural textures before starting the
      // camera clock. On a cold WebGL context this can take several frames.
      if (!v.lens && v.view && v.width && to > 0) {
        v.lens = new Microscope(v);
        v.lens.prepare();
        this.frame = requestAnimationFrame(step);
        return;
      }
      start ??= now;
      const t = v.motion.matches ? 1 : clamp((now - start) / duration);
      this.level = t === 1 ? to : lerp(from, to, smooth(t));
      v.paint();
      if (t < 1) this.frame = requestAnimationFrame(step);
    };
    this.frame = requestAnimationFrame(step);
  }

  shift(dx, dy) {
    const v = this.view;
    if (this.level < 1 || !v.lens) return;
    const { span } = v.lens;
    this.pan[0] += (dx * span) / v.width;
    this.pan[1] += (dy * span) / v.width;
    v.paint();
  }

  bind(c, on) {
    const v = this.view;
    const reset = () => {
      v.yaw = 0.23;
      v.pitch = 0.75;
      this.go(0);
    };
    on(c, "dblclick", reset);
    on(c, "keydown", (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || !v.film || v.small) return;
      const d = v.width * 0.09;
      switch (e.key) {
        case "+":
        case "=":
          this.go(Math.floor(this.target + 0.001) + 1);
          break;
        case "-":
        case "_":
          this.go(Math.ceil(this.target - 0.001) - 1);
          break;
        case "Home":
        case "Escape":
          reset();
          break;
        case "End":
          this.go(3);
          break;
        case "ArrowLeft":
          if (this.level < 1) return;
          this.shift(-d, 0);
          break;
        case "ArrowRight":
          if (this.level < 1) return;
          this.shift(d, 0);
          break;
        case "ArrowUp":
          if (this.level < 1) return;
          this.shift(0, -d);
          break;
        case "ArrowDown":
          if (this.level < 1) return;
          this.shift(0, d);
          break;
        default:
          return;
      }
      e.preventDefault();
      e.stopPropagation();
    });
    on(c, "wheel", (e) => {
      if (!v.film || v.small || e.metaKey || e.ctrlKey || !e.deltaY) return;
      const amount = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? v.height : 1);
      const target = clamp(this.target - clamp(amount / 270, -1, 1), 0, 3);
      if (target !== this.target) {
        e.preventDefault();
        this.go(target, true, false);
      }
    });
    const gap = () => {
      const [p, q] = this.pointers.values();
      return q ? Math.hypot(q[0] - p[0], q[1] - p[1]) : 0;
    };
    on(c, "pointerdown", (e) => {
      if (v.small || !v.film || e.button !== 0) return;
      this.pointers.set(e.pointerId, [e.clientX, e.clientY]);
      c.setPointerCapture(e.pointerId);
    });
    on(c, "pointermove", (e) => {
      const p = this.pointers.get(e.pointerId);
      if (!p) return;
      const before = gap();
      const [x, y] = [e.clientX, e.clientY];
      this.pointers.set(e.pointerId, [x, y]);
      if (this.pointers.size > 1) {
        if (before > 2 && gap() > 2)
          this.go(this.level + Math.log(gap() / before) / Math.log(4), false, false);
      } else if (this.level >= 1) this.shift(p[0] - x, p[1] - y);
      else {
        v.yaw = clamp(v.yaw - (x - p[0]) * 0.007, -1.13, 1.13);
        v.pitch = clamp(v.pitch + (y - p[1]) * 0.007, 0.08, 1.4);
        v.paint();
      }
    });
    for (const event of ["pointerup", "pointercancel", "lostpointercapture"])
      on(c, event, (e) => this.pointers.delete(e.pointerId));
  }
}

// The cross-section uses millimetres in both axes. Only the large vessels,
// measured fields and time-dependent state come from the film. The static
// microanatomy below is an illustration at physical scale (SKIN_VIEW.md).
let plates;
function illustrations(T) {
  if (!plates) {
    let seed = 12979;
    const rand = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
    const plate = (width, height) => {
      const el = document.createElement("canvas");
      el.width = width;
      el.height = height;
      return el.getContext("2d");
    };
    // Paint long, crimped collagen bundles with fine strands running
    // along them. Redraw over the edge so the field has no tile seams.
    const derm = plate(2048, 1536);
    derm.fillStyle = "#814040";
    derm.fillRect(0, 0, 2048, 1536);
    derm.lineCap = "round";
    for (let i = 0; i < 1240; i++) {
      const x = rand() * 2048,
        y = rand() * 1536;
      const angle = (rand() - 0.5) * 1.18 + Math.sin(x * 0.007 + y * 0.004) * 0.21,
        length = 200 + rand() * 570,
        r = 3.5 + rand() ** 1.85 * 12,
        bend = (rand() - 0.5) * 130,
        curl = (rand() - 0.5) * 180,
        tone = rand();
      const fibre = new Path2D();
      fibre.moveTo(-length * 0.5, 0);
      fibre.bezierCurveTo(-length * 0.21, bend, length * 0.17, curl, length * 0.5, 0);
      const fringe = Array.from({ length: 6 }, () => [rand() - 0.5, rand()]);
      for (const sx of [0, x < 490 ? 2048 : x > 1558 ? -2048 : null]) {
        if (sx === null) continue;
        for (const sy of [0, y < 425 ? 1536 : y > 1111 ? -1536 : null]) {
          if (sy === null) continue;
          derm.save();
          derm.translate(x + sx, y + sy);
          derm.rotate(angle);
          const stroke = (offset, width, color) => {
            derm.translate(0, offset);
            derm.lineWidth = width;
            derm.strokeStyle = color;
            derm.stroke(fibre);
            derm.translate(0, -offset);
          };
          stroke(3, r * 2.7, "#46112528");
          stroke(2, r * 2.18, "#57233068");
          stroke(0, r * 2, `hsl(${5 + tone * 9} 49% ${46 + tone * 17}%)`);
          stroke(-r * 0.18, r * 1.57, `hsl(${7 + tone * 8} 65% ${63 + tone * 14}%)`);
          stroke(-r * 0.23, r, `hsl(${9 + tone * 6} 73% ${74 + tone * 9}%)`);
          stroke(-r * 0.48, r * 0.27, "#ffe3cd88");
          for (const [d, k] of fringe)
            stroke(d * 1.65 * r, 0.65 + k * 0.9, k > 0.55 ? "#fff2d555" : "#942b3c39");
          derm.restore();
        }
      }
    }
    // A small field of biconcave erythrocytes. Random inclination changes the
    // silhouette and the reflected crescent. There is no simulated movement.
    const red = plate(768, 768);
    red.fillStyle = "#63091a";
    red.fillRect(0, 0, 768, 768);
    for (let row = 0; row < 37; row++)
      for (let i = 0; i < 27; i++) {
        const x = ((i + (row % 2) * 0.5 + rand() * 0.51) * 768) / 27,
          y = ((row + rand() * 0.68) * 768) / 37;
        const r = 14.2 + rand() * 2.1,
          angle = rand() * Math.PI,
          inclination = 0.34 + rand() * 0.65;
        const shade = rand();
        for (const sx of [0, x < 21 ? 768 : x > 747 ? -768 : null]) {
          if (sx === null) continue;
          for (const sy of [0, y < 21 ? 768 : y > 747 ? -768 : null]) {
            if (sy === null) continue;
            red.save();
            red.translate(x + sx, y + sy);
            red.rotate(angle);
            red.scale(1, inclination);
            const colour = red.createRadialGradient(-r * 0.08, -r * 0.09, r * 0.06, 0, 0, r);
            for (const [at, color] of [
              [0, "#8c0515"],
              [0.33, "#be0b13"],
              [0.66, "#ff4938"],
              [0.8, "#f42e26"],
              [1, "#8c0611"],
            ])
              colour.addColorStop(at, color);
            red.beginPath();
            red.arc(0, 0, r, 0, Math.PI * 2);
            red.fillStyle = colour;
            red.fill();
            red.fillStyle = "rgba(72,4,12," + shade * 0.41 + ")";
            red.fill();
            red.lineWidth = 1.45;
            red.strokeStyle = "#520819b3";
            red.stroke();
            red.beginPath();
            red.arc(0, 0, r * 0.73, 3.72 - angle, 4.99 - angle);
            red.strokeStyle = "#ffc2a798";
            red.lineWidth = 1.8;
            red.stroke();
            red.restore();
          }
        }
      }
    plates = [derm.canvas, red.canvas];
  }
  return plates.map((img) => {
    const tex = new T.CanvasTexture(img);
    tex.wrapS = tex.wrapT = T.RepeatWrapping;
    return tex;
  });
}

// A ring records eight positions, at even azimuths. Opposite points
// define its local axes. Upload these once, in the original ring order.
function ringFrames(T, { head, arrays: a }, centres) {
  const frames = head.vessels.map(() => []);
  const height = Math.max(1, centres.length);
  const axes = field(T, new Float32Array(12 * height), 3, height, false);
  axes.type = T.FloatType;
  for (const [i, c] of centres.entries()) {
    const axis = (dir) => {
      const j = (i * 8 + dir) * 3;
      const vec = [0, 1, 2].map((k) => a.rings[j + k] - a.rings[j + k + 12]);
      const length = Math.hypot(...vec) || 1;
      return vec.map((x) => x / length);
    };
    const seg = a.ring_segment[i];
    const owner = head.segments[seg][0];
    frames[owner].push({ i, c });
    axes.image.data.set([...c, owner, ...axis(0), 0, ...axis(2), 0], 12 * i);
  }
  return { frames, axes };
}

function nearest(frames, x, y, z) {
  let near,
    best = Infinity;
  for (const frame of frames) {
    const c = frame.c;
    const d = (x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2;
    if (d < best) {
      best = d;
      near = frame;
    }
  }
  return near;
}

// Exclude rings that cannot be nearest anywhere in the segment's slice.
// A ring farther from the box than another ring's farthest corner cannot
// win. This bound keeps the per-pixel search local on long vessels.
function possibleRings(frames, y, x0, x1, z0, z1, r) {
  if (frames.length < 8) return frames;
  const mx = (x0 + x1) * 0.5,
    mz = (z0 + z1) * 0.5;
  const rx = Math.abs(x1 - x0) * 0.5 + r,
    rz = Math.abs(z1 - z0) * 0.5 + r;
  const centre = nearest(frames, mx, y, mz).c;
  const far =
    (Math.abs(centre[0] - mx) + rx) ** 2 + (centre[1] - y) ** 2 + (Math.abs(centre[2] - mz) + rz) ** 2;
  return frames.filter(({ c }) => {
    const dx = Math.max(0, Math.abs(c[0] - mx) - rx),
      dz = Math.max(0, Math.abs(c[2] - mz) - rz);
    return dx * dx + (c[1] - y) ** 2 + dz * dz <= far;
  });
}

// Intersect each segment's swept sphere with the recorded cutting plane.
// Its oblique section can be much longer than a diameter. The atlas stores
// signed distance to the lumen, and a reference to the nearest wall sensor.
// It is built only at a new cut and never from a thresholded temperature.
function sectionMap(T, film, y, rings) {
  const { head: h, arrays: a } = film,
    width = h.size_mm,
    depth = h.layers_mm.reduce((m, v) => m + v, 0);
  const nx = 4096,
    ny = Math.round((depth * nx) / width),
    dx = width / nx,
    dz = depth / ny;
  const data = new Uint8Array(nx * ny * 4);
  const crossings = [];
  for (const [owner, vessel] of h.vessels.entries()) {
    const radius = vessel.mm * 0.5,
      list = rings[owner];
    for (let k = 1; k < vessel.points.length; k++) {
      const [x0, y0, z0] = vessel.points[k - 1],
        [x1, y1, z1] = vessel.points[k];
      const vx = x1 - x0,
        vy = y1 - y0,
        vz = z1 - z0,
        vsq = vx * vx + vy * vy + vz * vz;
      const pad = radius + 0.095,
        ry = y - y0;
      if (!vsq || Math.min(y0, y1) > y + pad || Math.max(y0, y1) < y - pad) continue;
      const local = possibleRings(list, y, x0, x1, z0, z1, pad);
      const t = vy ? clamp(ry / vy) : 0.5,
        sectionRadius = Math.sqrt(Math.max(0, radius * radius - (ry - vy * t) ** 2));
      if (sectionRadius > 0)
        crossings.push({
          x: x0 + vx * t,
          z: z0 + vz * t,
          owner,
          r: sectionRadius,
          mm: vessel.mm,
          through: y0 > y != y1 > y,
        });
      const xl = Math.max(0, Math.floor((Math.min(x0, x1) + width / 2 - pad) / dx)),
        xr = Math.min(nx, Math.ceil((Math.max(x0, x1) + width / 2 + pad) / dx)),
        zl = Math.max(0, Math.floor((Math.min(z0, z1) - pad) / dz)),
        zr = Math.min(ny, Math.ceil((Math.max(z0, z1) + pad) / dz));
      for (let iz = zl; iz < zr; iz++)
        for (let ix = xl; ix < xr; ix++) {
          const x = (ix + 0.5) * dx - width / 2,
            z = (iz + 0.5) * dz,
            rx = x - x0,
            rz = z - z0;
          const along = clamp((rx * vx + ry * vy + rz * vz) / vsq);
          const ds = (rx - vx * along) ** 2 + (ry - vy * along) ** 2 + (rz - vz * along) ** 2;
          if (ds > pad * pad) continue;
          const d = radius - Math.sqrt(ds),
            pos = 4 * (iz * nx + ix),
            code = Math.round(72 + d * 750);
          if (code <= data[pos]) continue;
          data[pos] = Math.min(255, code);
          const frame = nearest(local, x, y, z);
          if (!frame) continue;
          const sample = 1 + frame.i;
          data[pos + 1] = sample % 256;
          data[pos + 2] = sample >> 8;
          data[pos + 3] = Math.round(radius * 1000);
        }
    }
  }
  return { map: field(T, data, nx, ny), crossings };
}

// At a confluence two centrelines may cross the cut inside the same
// lumen. Read back which ring actually owns the displayed point. A
// slanted vessel needs a leader on its ellipse, not on a nominal circle.
function probeCut(map, film, rings, y) {
  const { data, width, height } = map.image;
  const { head: h, arrays: a } = film;
  const dx = h.size_mm / width,
    dz = h.layers_mm.reduce((x, y) => x + y, 0) / height;
  return (x, z) => {
    const col = Math.floor(x / dx + width * 0.5),
      row = Math.floor(z / dz);
    if (col < 0 || col >= width || row < 0 || row >= height) return;
    const p = 4 * (row * width + col);
    const initial = (data[p + 1] | (data[p + 2] << 8)) - 1;
    if (initial < 0) return;
    const owner = h.segments[a.ring_segment[initial]][0];
    const ring = nearest(rings[owner], x, y, z).i;
    return { x, z, ring, seg: a.ring_segment[ring], owner, d: (data[p] - 72) / 750 };
  };
}

function wallPoint(f, probe, dir) {
  for (const angle of [0.39, 0.63, 0.86, 1.15, 1.37, 0.15, -0.18, -0.54, -0.86, -1.13]) {
    const dx = dir * Math.cos(angle),
      dz = -Math.sin(angle);
    for (let d = f.r; d < 0.285; d += 0.003) {
      const hit = probe(f.x + d * dx, f.z + d * dz);
      if (!hit || hit.seg !== f.seg) break;
      if (hit.d < -0.003) return hit;
    }
  }
}

function focusAt(section, x) {
  const { crossings, probe } = section;
  const candidates = [];
  for (const c of crossings) {
    const at = probe(c.x, c.z);
    if (!at || at.d <= 0 || at.owner !== c.owner) continue;
    const distance = Math.abs(c.x - x) + (c.through ? 0 : 3) - c.r;
    candidates.push({ ...c, ring: at.ring, seg: at.seg, distance });
  }
  // A branch can lie wholly inside another lumen at this slice. Prefer
  // an exposed wall, and never point a leader at a neighbouring segment.
  candidates.sort((a, b) => a.distance - b.distance);
  for (const f of candidates) {
    f.right = wallPoint(f, probe, 1);
    f.left = wallPoint(f, probe, -1);
    if (f.right || f.left) return f;
  }
  return candidates[0] ?? { x, z: 0.28 };
}

function lumenPoint(f, probe, dir, section) {
  const dx = dir * (section ? 0.47 : 0.34) * f.r,
    dz = 0.33 * f.r;
  for (const t of [1, 0.7, 0.4]) {
    const q = probe(f.x + t * dx, f.z + t * dz);
    if (q && q.seg === f.seg && q.d > 0) return q;
  }
  return f;
}

// Keep the physical front face attached to the existing three-dimensional slab.
const microVertex =
  project +
  `
 uniform float cut,wide,depth;
 void main() {
   gl_Position=project(vec3(position.x*wide,cut+.0001,(.5-position.y)*depth));
 }`;

const microFragment =
  thermal +
  `
 varying vec3 p;
 uniform vec2 pixel,scale,grid;
 uniform vec3 frames,zone;
 ${frost}
 uniform float measured,stepC,epi,fat,wide,depth,wet,light,fluence,beamHalf;
 uniform vec2 spot;
 uniform sampler2D slice, fibres, cells, distanceMap, readings, burns;
 uniform float cut,limit;
 uniform vec2 sensors;
 uniform sampler2D ringAxes;
 uniform float ringCount;
 // Use the fragment position, not the nearest atlas pixel, to select the
 // actual direction bit. This also works on a slanting elliptical section.
 vec4 readRing(float ring,vec2 q){
   if(ring<0.)return vec4(0.);
   vec3 point=vec3(q.x,cut,q.y);
   vec4 centre=texture2D(ringAxes,vec2(1./6.,(ring+.5)/ringCount));
   vec3 delta=point-centre.xyz;
   // At a longitudinal seam the atlas texel centre and the visible
   // fragment can have different nearest rings. Resolve that choice in
   // millimetres on this vessel. Do not interpolate the two masks.
   float nearRing=ring;
   for(int i=0;i<2;i++){
     float j=ring+(i==0?-1.:1.);
     if(j<0.||j>=ringCount)continue;
     vec4 other=texture2D(ringAxes,vec2(1./6.,(j+.5)/ringCount));
     vec3 d=point-other.xyz;
     if(centre.w==other.w&&dot(d,d)<dot(delta,delta)){nearRing=j;delta=d;}
   }
   float y=(nearRing+.5)/ringCount;
   vec3 axis0=texture2D(ringAxes,vec2(.5,y)).xyz;
   vec3 axis4=texture2D(ringAxes,vec2(5./6.,y)).xyz;
   vec2 loc=vec2(dot(delta,axis0),dot(delta,axis4));
   float theta=dot(loc,loc)>1e-12?atan(loc.y,loc.x):0.;
   float sensor=16.*nearRing+mod(floor(8.*theta/3.14159265+.5),16.);
   vec2 pos=vec2(mod(sensor,sensors.x),floor(sensor/sensors.x));
   return texture2D(readings,(pos+.5)/sensors);
 }

 uniform float blend;
 float noise2(vec2 v){
  vec3 p3=fract(vec3(v.xyx)*vec3(.1031,.1030,.0973));
  p3+=dot(p3,p3.yzx+33.33);
  return fract((p3.x+p3.y)*p3.z);
 }
 // The texture noise below changes no measured values.
 float papilla(float x){
   float i=floor(x);
   return mix(noise2(vec2(i,3.3)),noise2(vec2(i+1.,3.3)),smoothstep(0.,1.,fract(x)))-.5;
 }
 // A lipid lobule is clipped by its closest neighbours.
 vec3 adipose(vec2 q){
  vec2 v=q/.092;
  vec2 id=floor(v);
  float best=8.,next=8.,rnd=.5;
  vec2 st=vec2(0.);
  for(int k=-1;k<=1;k++)for(int j=-1;j<=1;j++){
   vec2 b=id+vec2(float(k),float(j));
   vec2 dp=v-b-.13-.74*vec2(noise2(b),noise2(b+17.));
   float d=length(dp);
   if(d<best){next=best;best=d;st=dp;rnd=noise2(b+4.);}
   else if(d<next)next=d;
  }
  float edge=smoothstep(.00,.09,next-best);
  vec3 base=mix(vec3(.91,.57,.205),vec3(1.,.88,.525),.3+.55*rnd);
  base += vec3(.11,.10,.065)*exp(-length(st+.19)*3.8)-.11*st.y;
  return mix(vec3(.73,.435,.26),base,edge)+.085*exp(-abs(.14-next+best)*14.);
 }
 vec3 dermis(vec2 q,float z,vec3 fibresRGB,float dx){
  vec3 flesh=mix(fibresRGB,vec3(.955,.644,.566),.38);
  // Thin collagen bundles and wider interstices in the papillary dermis.
  vec3 fine=texture2D(fibres,q*vec2(2.8,3.1)).rgb;
  vec3 tissue=vec3(.99,.732,.631)+.35*(fine-.63);
  flesh=mix(tissue,flesh,smoothstep(.08,.215,z));
  flesh*=1.-.14*exp(-max(0.,z)*15.);
  // Model of the superficial plexus. It does not represent an extra
  // observed vessel, and never receives a patency score.
  if(z<.35){
   float n=floor(q.x/.211);
   float seed=noise2(vec2(n,1.));
   float height=.105+seed*.13;
   float offset=sin(z*28.+seed*19.)*.009;
   float x=q.x-(n+.5)*.211+offset+.064*(seed-.5);
   float dd=q.y-epi-.058-.031*noise2(vec2(n,6.));
   float a=.011+.008*seed;
   float path=abs(length(vec2(x,min(dd,0.)))-a);
   float d=path-.0047;
   float fade=(1.-smoothstep(.065,height,dd))*(1.-smoothstep(.003,.009,dx));
   flesh=mix(flesh,vec3(.61,.16,.15),(.33+.43*seed)*fade*(1.-smoothstep(-dx,dx,d)));
   flesh+=.1*fade*exp(-600.*abs(path-.003));
  }
  return flesh;
 }
 // The pigment and cutting line come from the film. Positions of cells,
 // papillae and supranuclear granules are fixed in tissue coordinates.
 uniform sampler2D pigment, profile;
 float junction(vec2 q){
   return texture2D(profile,vec2(q.x/wide+.5,.5)).r*.255;
 }
 // Approximate ellipsoids in projection. A fixed sampling lattice and a
 // linear admission probability keep the speck count proportional to the
 // pigment map without resampling it as the camera moves.
 float grains(vec2 q,float permille,float affinity,float dx){
   vec2 p=q/vec2(.00161,.00094);
   vec2 key=floor(p);
   if(noise2(key+6.)*255.>=permille*affinity)return 0.;
   vec2 g=fract(p)-.5+.12*(vec2(noise2(key),noise2(key+8.))-.5);
   g.y+=(noise2(key+2.)-.5)*.92*g.x;
   float d=length(g*vec2(2.68,6.3));
   float aa=clamp(dx/.00028,.07,.94);
   return (1.-smoothstep(1.-aa,1.+aa,d))*(1.-smoothstep(.00035,.0012,dx));
 }
 vec3 epidermis(vec2 q,float end,float dx){
   const float cornified=.0168;
   float per=texture2D(pigment,vec2(q.x,cut)/wide+.5).r*255.;
   float dark=clamp(per/170.,0.,1.);
   if(q.y<cornified){
     // Flattened, anucleate corneocytes.
     float bent=sin(q.x*111.+q.y*422.)+.6*sin(q.x*318.-q.y*542.);
     float row=(q.y+.00064*papilla(q.x*74.)+.00049*bent)/.00168;
     vec2 tile=vec2(q.x/.026+noise2(vec2(floor(row),7.))+.08*fract(row),row);
     vec2 edge=abs(fract(tile)-.5);
     float grain=noise2(floor(tile));
     float seam=smoothstep(.31,.50,edge.y)+smoothstep(.439,.51,edge.x);
     float crisp=1.-smoothstep(.0004,.0015,dx);
     vec3 base=mix(vec3(1.,.888,.76),vec3(.948,.652,.486),q.y/cornified);
     return base+crisp*(.1*(grain-.26)+.05*cos(6.28*row)-.14*seam)-.11*dark;
   }
   float basalDepth=.010;
   float bottom=end-basalDepth;
   bool basal=q.y>bottom;
   // Compress the outer viable cells as they approach the corneum.
   float u=clamp((q.y-cornified)/(bottom-cornified),0.,1.);
   float rowCount=max(2.,floor((epi-basalDepth-cornified)/.013+.5));
   vec2 v=basal?vec2(q.x/.0096,(q.y-bottom)/basalDepth):
       vec2(q.x/.018+papilla(q.y*18.)*.27,(1.22-.22*u)*u*rowCount);
   v.x+=.11*sin(123.*q.x+166.*q.y)+.045*sin(383.*q.x-359.*q.y);
   if(!basal)v.y+=.075*sin(185.*q.x-292.*q.y)+.06*cos(294.*q.x+130.*q.y);
   vec2 cell=floor(v),local=vec2(0.),centre=vec2(0.);
   float first=8.,next=8.;
   for(int j=-1;j<=1;j++)for(int i=-1;i<=1;i++){
     vec2 id=cell+vec2(float(i),float(j));
     if(id.y<0.||id.y>=(basal?1.:rowCount))continue;
     vec2 pos=id+.5+vec2(basal?.46:.64,basal?.2:.43)*(vec2(noise2(id+5.),noise2(id+12.))-.5);
     pos.x+=.14*(mod(id.y,2.)-.5);
     vec2 r=v-pos;
     float d=dot(r,r);
     if(d<first){next=first;first=d;local=r;centre=id;}
     else next=min(d,next);
   }
   float smoothness=clamp(dx/.01,.003,.09);
   float edge=smoothstep(.005,.088+smoothness,next-first);
   float shade=noise2(centre+4.8);
   vec3 body=mix(vec3(.998,.726,.511),vec3(.906,.478,.37),u);
   if(basal)body=mix(vec3(.85,.435,.29),vec3(.5,.24,.18),dark);
   body+=.15*(shade-.43)-.119*first-.063*local.y-.065*dark;
   body=mix(vec3(.575,.229,.172),body,.31+.69*edge);
   body+=.073*exp(-abs(.14-next+first)*20.);
   vec2 n=local+vec2(.085*(shade-.4),-.065);
   float nucleus=basal?length(n*vec2(4.08,3.25)):length(n*vec2(5.2,4.8));
   float rim=exp(-abs(1.04-nucleus)*14.);
   vec3 core=mix(vec3(.395,.131,.188),vec3(.848,.355,.33),
                 .42+.31*nucleus+.27*noise2(floor(q*6100.)));
   core-=.15*(1.-smoothstep(.012,.052,length(n+vec2(.035,.041))))*(1.-smoothstep(.00015,.001,dx));
   body=mix(body,core,1.-smoothstep(.79,1.+smoothness,nucleus))+.088*rim;
   float cap=smoothstep(-.16,.33,-local.y);
   float affinity=basal?.19+.81*cap:.05+.23*u*cap;
   float grain=grains(q,per,affinity,dx);
   body*=1.-.095*cap*(basal?1.:u)*(.25+dark);
   body=mix(body,vec3(.19,.063,.026),.94*grain);
   return body+.035*(noise2(floor(q*4800.))-.5);
 }
 // The four interpolation taps must all come from the material under the
 // fragment, even where the curved contour cuts across rectangular bins.
 uniform sampler2D nearestSample;
 uniform sampler2D radiance;
 uniform float blur, overlay;
 vec4 measuredFields(vec2 uv,float kind,out float frozen){
   frozen=0.;
   vec2 cell=uv/pixel-.5;
   vec2 f=fract(cell),i=floor(cell);
   vec4 total=vec4(0.);
   for(int k=0;k<2;k++)for(int j=0;j<2;j++){
     vec2 dp=vec2(float(j),float(k));
     vec2 bin=clamp((i+dp+.5)*pixel,.5*pixel,1.-.5*pixel);
     vec2 uvIndex=vec2(bin.x,(bin.y+kind)/5.);
     vec4 bytes=floor(texture2D(nearestSample,uvIndex)*255.+.5);
     vec2 index=bytes.xz+bytes.yw*256.;
     if(index.x>65534.)return vec4(0.); // no record of this material
     vec2 q=(index+.5)*pixel;
     vec4 t0=texture2D(slice,vec2(q.x,q.y*scale.x+frames.x));
     vec2 t1=texture2D(slice,vec2(q.x,q.y*scale.x+frames.y)).rg;
     float ratio=0.;
     if(light>.5&&overlay>.5){
       vec2 values=texture2D(radiance,q).rg;
       ratio=mix(values.x,values.y,blur)*fluence;
     }
     vec2 weights=mix(1.-f,f,dp);
     float w=weights.x*weights.y;
     total+=vec4(mix(t0.rg,t1,frames.z),1.,ratio)*w;
     // Do not reveal a freeze from the next recorded time.
     frozen+=t0.a*w;
   }
   return total;
 }
 void main(){
  vec2 q=p.xz;
  float dx=max(fwidth(q.x)*.6,.000055);
  vec2 fv=q*vec2(.95,1.26);
  vec3 weave=texture2D(fibres,fv+vec2(.031*sin(q.y*16.+q.x*2.),.023*sin(q.x*13.+q.y*5.))).rgb;
  weave*=.82+.24*texture2D(fibres,q*vec2(.76,-.92)).g+.07*(noise2(floor(q*1100.))-.5);
  float end=junction(q);
  float z=q.y-end;
  float lipid=fat+.042*sin(q.x*9.8)+.023*sin(q.x*31.)+.028*(weave.g-.5);
  vec3 base=dermis(q,z,weave,dx);
  if(q.y>lipid-.04)base=mix(base,adipose(q),smoothstep(lipid-.024,lipid+.014,q.y));
  if(z<0.)base=epidermis(q,end,dx);
  vec2 uv=vec2((p.x-zone.x)/zone.y,q.y/zone.z);
  bool valid=measured>1.5&&uv.x>=0.&&uv.x<=1.&&uv.y<=1.;
  vec2 v=vec2(q.x/wide+.5,q.y/depth);
  vec4 record=texture2D(distanceMap,v);
  float d=(record.r*255.-72.)/750.;
  float width=.010;
  bool blood=d>0.;
  bool inWall=d>=-width&&!blood;
  float kind=blood?3.:inWall?4.:z<0.?0.:q.y>lipid?2.:1.;
  vec4 data=vec4(0.);
  float frozen=0.;
  if(valid)data=measuredFields(uv,kind,frozen);
  float c=data.b>0.?scale.y+data.r*255.*stepC:33.;
  float damage=data.g;
  float wallDamage=0.;
  if(d>-.024){
   vec4 index=texture2D(distanceMap,(floor(v*grid)+.5)/grid);
   float ring=floor(index.g*255.+.5)+256.*floor(index.b*255.+.5)-1.;
   vec4 wall=readRing(ring,q);
   float rad=record.a*.255;
   vec3 tunic=mix(base*.91,vec3(.80,.38,.28),smoothstep(-.012,-.006,d));
   tunic*=.74+.39*weave.g;
   tunic+=vec3(.16,.13,.09)*exp(-pow(abs(d+.004)*830.,2.));
   vec3 red=texture2D(cells,q/.19+vec2(.24,.37)).rgb;
   vec3 lumen=red*(.25+.78*smoothstep(-.002,.018,d))*(.78+.26*weave.g);
   lumen*=1.-.32*smoothstep(.45,1.,d/max(.001,rad));
   // A clot has lost its discrete cell outlines. Its pale appearance in
   // the surface photograph does not mean it contains white blood cells.
   float coarse=texture2D(fibres,q*vec2(2.7,3.4),3.).g;
   float grain=texture2D(cells,q/.19+vec2(.24,.37),4.).r;
   float edge=smoothstep(.0,.25,d/max(.001,rad));
   float cloud=.4*papilla(q.x*38.+papilla(q.y*61.))+.33*papilla(q.y*48.+papilla(q.x*72.));
   float textureLight=.58+.3*grain+.25*coarse+cloud+.15*edge;
   if(ring>=0.){
     if(wall.g>.84) lumen=vec3(.27,.078,.044)*(.78+.21*textureLight);
     else if(wall.g>.15){
       float set=wall.g>.5 ? 1. : .22+.76*damage;
       lumen=mix(lumen,vec3(.574,.384,.306)*textureLight,set);
     }
     if(wall.b>.5&&inWall)c=scale.y+wall.r*255.*stepC;
     wallDamage=wall.a;
   }
   if(blood||inWall)damage=0.;
   float a=smoothstep(-width-dx-.003,-width+dx+.003,d);
   float b=smoothstep(-dx,dx,d);
   base=mix(base,mix(tunic,lumen,b),a);
   wallDamage*=a*(1.-b);
   if(c>=100.&&blood)base=mix(base,vec3(1.,.93,.8),.6*step(.75,fract((q.x+q.y)*68.)));
  }
  // The temperature overlay modulates the texture rather than replacing it.
  float tone=dot(base,vec3(.34,.46,.20));
  vec3 hot=heat(base,c);
  float strength=max(smoothstep(36.,48.,c),1.-smoothstep(-10.,32.,c));
  base=mix(base,hot*(.47+.88*tone),.61*strength);
  // The recorded cooked fraction mutes the colour of epidermal cells
  // without removing their outlines, including after the cut cools.
  if(kind==0.)base=mix(base,vec3(.995,.989,.972)*(.656+.412*tone),damage*.91);
  else base=mix(base,vec3(1.,.945,.823)*(.60+.55*tone),damage*.70);
  // Only the independent directional bit mask shows cooked wall sectors.
  base=mix(base,vec3(.998,.889,.682)*(.77+.32*weave.g),wallDamage);
  if(light>.5&&overlay>.5){
    float ratio=data.a;
    // A fixed exposure for the light overlay. No geometry-derived shadow:
    // only the local recorded ratio changes the two amber components.
    float level=clamp(ratio*.25,0.,1.);
    float amber=smoothstep(.60,2.28,ratio);
    base=base*.58+vec3(.98,.68,.14)*.41*amber+vec3(.47,.64,.57)*.47*level;
  }
  if(kind==0.&&data.b>0.&&c< -20.){
    base=mix(base,vec3(.32,.69,.985),.42);
    base+=.19*smoothstep(.8,.96,sin(510.*(q.x+q.y)));
  }
  vec2 offset=vec2(q.x,cut)-spot;
  if(dot(offset,offset)<wet*wet)base=mix(base,vec3(.84,.94,.99),.52*exp(-q.y*82.));
  // Only the incoming beam has a sharp edge. Keep scattered light below
  // that edge wherever the measured field extends beyond the beam.
  if(light>.5&&overlay>.5&&abs(offset.x)<beamHalf)
    base=mix(base,vec3(1.,.92,.62),.62*exp(-q.y*300.));
  base=frozenCells(base,q,frozen);
  // The 1 mm² verdict is separate from the fine, continuous field above.
  float edgeDepth=q.y/max(.00001,fwidth(q.y));
  if(edgeDepth<5.){
    vec2 flag=texture2D(burns,vec2(q.x,cut)/wide+.5).rg;
    if(flag.r>=limit&&edgeDepth<2.5)base=vec3(.47,.086,.042);
    if(flag.g>.5&&edgeDepth>=2.5&&fract(gl_FragCoord.x/10.)<.65)
      base=vec3(.045,.25,.49);
  }
  gl_FragColor=vec4(base,blend);
 }`;

// Cell centres are 40 × 10 µm apart in the detailed films. Rasterisation
// can put a sample drawn inside the lumen on the other side of its wall.
// For each material and bin, keep only an address of a real sample of that
// material. A separable Euclidean distance transform handles rectangular
// bins in linear time. Build once per cut, outside the animation loop.
function materialLookup(T, film, n) {
  const key = "tissue" + n,
    tissue = film.arrays[key],
    [h, w] = film.shapes[key];
  const [width, depth] = film.head.cut_mm;
  const ratio = (depth / h / (width / w)) ** 2;
  const size = w * h;
  const addresses = new Uint8Array(4 * 5 * size);
  const row = new Int32Array(size);
  const columns = new Int32Array(w),
    edges = new Float64Array(w),
    costs = new Float64Array(w);
  for (let kind = 0; kind < 5; kind++) {
    const start = 4 * kind * size;
    if (!tissue.includes(kind)) {
      addresses.fill(255, start, start + 4 * size);
      continue;
    }
    // Closest sample in the same column.
    for (let x = 0; x < w; x++) {
      let last = -1;
      for (let y = 0; y < h; y++) {
        const i = y * w + x;
        if (tissue[i] === kind) last = y;
        row[i] = last;
      }
      last = -1;
      for (let y = h - 1; y >= 0; y--) {
        const i = y * w + x;
        if (tissue[i] === kind) last = y;
        if (last >= 0 && (row[i] < 0 || last - y < y - row[i])) row[i] = last;
      }
    }
    for (let y = 0; y < h; y++) {
      // For each column j the squared distance at x is (x-j)² + cost[j].
      // Keep the columns that win somewhere and their crossover positions.
      let top = -1;
      for (let x = 0; x < w; x++) {
        const z = row[y * w + x];
        if (z < 0) continue;
        costs[x] = ratio * (z - y) ** 2;
        let edge = -Infinity;
        while (top >= 0) {
          const j = columns[top];
          edge = (x + j + (costs[x] - costs[j]) / (x - j)) / 2;
          if (edge > edges[top]) break;
          top--;
        }
        columns[++top] = x;
        edges[top] = edge;
      }
      let k = 0;
      for (let x = 0; x < w; x++) {
        while (k < top && edges[k + 1] < x) k++;
        const u = columns[k],
          v = row[y * w + u],
          j = start + 4 * (y * w + x);
        addresses[j] = u;
        addresses[j + 1] = u >> 8;
        addresses[j + 2] = v;
        addresses[j + 3] = v >> 8;
      }
    }
  }
  return field(T, addresses, w, h * 5, false);
}

// Display only. Keep the raw samples beside a small same-tissue box
// average. The blend depends on the visible width, never on the patient.
// Temperatures, clot fractions and the integrated energy ledger are untouched.
function opticalField(T, film, n) {
  const light = film.arrays["light" + n];
  if (!light || !(film.head.light_step > 0)) return null;
  const tissue = film.arrays["tissue" + n];
  const [height, width] = film.shapes["light" + n];
  if (light.length !== tissue.length || width !== film.shapes["tissue" + n][1])
    throw Error("Light and tissue grids differ");
  const data = new Uint8Array(light.length * 4);
  for (let y = 0; y < height; y++)
    for (let x = 0; x < width; x++) {
      const k = y * width + x;
      let amount = 0,
        count = 0;
      for (let row = Math.max(0, y - 1); row <= Math.min(y + 1, height - 1); row++) {
        for (let col = Math.max(0, x - 1); col <= Math.min(x + 1, width - 1); col++) {
          const j = row * width + col;
          if (tissue[j] === tissue[k]) {
            amount += light[j];
            count++;
          }
        }
      }
      data[k * 4] = light[k];
      data[k * 4 + 1] = Math.round(amount / count);
      data[k * 4 + 2] = tissue[k];
    }
  return field(T, data, width, height, false);
}

// Sample the recorded epidermal thickness on the true pitch, then give
// the illustrated dermal papillae an irregular rim. The shader and label
// leaders use the same rim. Temperature and the depth ruler never move.
function thickness(T, film, shot) {
  const { head: h } = film;
  let observed = () => h.epidermis_mm;
  if (shot) {
    const key = "tissue" + shot.n,
      mat = film.arrays[key];
    const [ny, nx] = film.shapes[key],
      dz = h.cut_mm[1] / ny;
    const heights = new Float32Array(nx);
    for (let x = 0; x < nx; x++) {
      let z = 0;
      while (z < ny && mat[x + z * nx] === 0) z++;
      heights[x] = z * dz || h.epidermis_mm;
    }
    observed = (x) => {
      const f = (x - shot.line[0][0]) / h.cut_mm[0];
      if (f < 0 || f > 1) return h.epidermis_mm;
      const i = clamp(f * nx - 0.5, 0, nx - 1),
        j = Math.floor(i);
      return lerp(heights[j], heights[Math.min(nx - 1, j + 1)], i - j);
    };
  }
  const noise = (x) => {
    let i = Math.imul(x, 0x9e3779b1);
    i = Math.imul(i ^ (i >>> 15), 0x7feb352d);
    return ((i ^ (i >>> 16)) >>> 0) / 4294967296 - 0.5;
  };
  const wave = (x) => {
    const i = Math.floor(x);
    return lerp(noise(i), noise(i + 1), smooth(x - i));
  };
  const width = 4096,
    bytes = new Uint8Array(4 * width);
  for (let i = 0; i < width; i++) {
    const x = ((i + 0.5) / width - 0.5) * h.size_mm;
    const folds = 22 * wave(x * 10 + 3.3) + 11 * wave(x * 19.3 + 27) + 4 * wave(x * 36);
    bytes[4 * i] = clamp(Math.round(1000 * observed(x) + folds), 36, 255);
  }
  return field(T, bytes, width, 1);
}

function rimAt(u, x) {
  const { width, data } = u.profile.value.image;
  const i = clamp((x / u.wide.value + 0.5) * width - 0.5, 0, width - 1),
    j = Math.floor(i);
  return 0.001 * lerp(data[4 * j], data[4 * Math.min(width - 1, j + 1)], i - j);
}

// Before the next referee read, the previous segment flag says nothing
// about freshly coagulating blood. Match just the anatomical blood bins in
// this cut to the nearest wall ring. Neither the wall nor the surrounding
// dermis counts towards a lumen's cooked share.
function lumenSamples(film, shot, probe) {
  const groups = new Map();
  if (!shot) return groups;
  const { arrays: a, head: h } = film,
    [ny, nx] = film.shapes["tissue" + shot.n];
  const tissue = a["tissue" + shot.n],
    [w, d] = h.cut_mm;
  for (let j = 0; j < tissue.length; j++) {
    if (tissue[j] !== 3) continue;
    const x = shot.line[0][0] + (((j % nx) + 0.5) * w) / nx;
    const z = ((Math.floor(j / nx) + 0.5) * d) / ny;
    const entry = probe(x, z);
    if (!entry) continue;
    const { seg } = entry;
    if (!groups.has(seg)) groups.set(seg, []);
    groups.get(seg).push(j);
  }
  return groups;
}

const FLOW = 0,
  SETTING = 1,
  CLOT = 2,
  CLOSED = 3;
function cutState(view, groups, states) {
  const {
    film: { head: h, arrays: a },
    view: { shot, ms },
    stateIndex,
  } = view;
  const base = stateIndex * states.length;
  for (let j = 0; j < states.length; j++) {
    states[j] = a.around[base + j] / 255 >= h.round ? CLOSED : a.pale[base + j] ? CLOT : FLOW;
  }
  if (!shot || ms < 0 || h.states_s[stateIndex] > shot.lit_s + 1e-9) return;
  const [i, j, f] = view.view.frames;
  const cooked = a["cooked" + shot.n],
    length = a["tissue" + shot.n].length;
  for (const [seg, bins] of groups) {
    if (states[seg] !== FLOW) continue;
    let sum = 0;
    for (const k of bins) sum += (1 - f) * cooked[i * length + k] + f * cooked[j * length + k];
    const fraction = sum / (255 * bins.length);
    if (fraction > 0) states[seg] = fraction >= 0.5 ? CLOT : SETTING;
  }
}

function wallReadings(view, states, data) {
  const {
    film: { head: h, arrays: a },
    view: { shot, wallIndex: at },
  } = view;
  const state = view.tubes.geometry.attributes.state.array;
  // Wall injury persists before the first ring sample of the next shot.
  // Never interpolate a bit from a future reading or infer it from colour.
  const sample = at >= 0 ? shot : shot && view.shots[shot.n - 1];
  const bits = sample && a["cooked_walls" + sample.n];
  const index = at >= 0 ? at : (sample?.walls_ms.length ?? 0) - 1;
  const flagsAt =
    bits && index >= 0
      ? bits.subarray(index * a.ring_segment.length, (index + 1) * a.ring_segment.length)
      : null;
  for (let i = 0; i < a.ring_segment.length; i++) {
    const flags = flagsAt?.[i] ?? 0;
    for (let d = 0; d < 16; d++) {
      const j = 4 * (16 * i + d);
      const before = 16 * i + (d & 14),
        after = 16 * i + ((d + 1) & 14);
      const c = (state[before] + state[after]) * 0.5;
      data[j] = clamp(Math.round((c - h.low_c) / h.step_c), 0, 255);
      data[j + 1] = states[a.ring_segment[i]] * 85;
      data[j + 2] = at >= 0 ? 255 : 0;
      data[j + 3] = ((flags >> d) & 1) * 255;
    }
  }
  return flagsAt;
}

// The injury grid uses the referee's clock, independent of the
// temperature samples and the last colour photograph. Only intersected
// 1 mm² squares receive an edge on this cut.
function surfaceLabels(view, left, right) {
  const { en, burns, frozen, u } = view;
  const y = u.cut.value;
  const spans = (p) => p.y <= y && y < p.y + 1;
  const where = (items, name) => {
    if (!items.length) return "";
    if (items.some((p) => spans(p) && p.x + 0.5 > left && p.x - 0.5 < right)) return name;
    // A later burn can lie entirely in front of the clipping plane.
    if (!items.some(spans)) return name + (en ? " outside cut" : " · 단면 밖");
    return name + (en ? " out of view" : " · 시야 밖");
  };
  return [where(burns, en ? "Burn" : "화상"), where(frozen, view.frostName)].filter(Boolean).join(" · ");
}

// The deepest recorded epidermal bin below −20 °C in the visible span.
// The fraction of a bin damaged by heat is independent of that isotherm.
function surfaceData({ film, view: { shot, ms, frames } }, left, right) {
  if (!shot || ms < 0) return { cold: 0, exposed: false };
  const { head: h, arrays: a } = film;
  const key = String(shot.n),
    mask = a["tissue" + key],
    t = a["heat" + key],
    damage = a["cooked" + key],
    frozen = a["frozen" + key];
  const [nz, nx] = film.shapes["tissue" + key];
  const dx = h.cut_mm[0] / nx,
    dz = h.cut_mm[1] / nz;
  const [i, j, w] = frames;
  const lo = Math.max(0, Math.floor((left - shot.line[0][0]) / dx));
  const hi = Math.min(nx, Math.ceil((right - shot.line[0][0]) / dx));
  let deep = 0,
    ever = 0,
    exposed = false,
    injured = false;
  for (let x = lo; x < hi; x++)
    for (let z = 0; z < nz; z++) {
      const k = z * nx + x;
      if (mask[k] !== 0) break;
      exposed = true;
      const a = k + i * mask.length,
        b = k + j * mask.length;
      if (h.low_c + h.step_c * lerp(t[a], t[b], w) < -20) deep = Math.max(deep, z + 1);
      if (frozen?.[a] > 0) ever = Math.max(ever, z + 1);
      if (lerp(damage[a], damage[b], w) > 0) injured = true;
    }
  return { cold: ms <= shot.ms.at(-1) ? deep * dz : 0, ever: ever * dz, exposed, injured };
}

const noteStyle =
  "position:absolute;white-space:nowrap;color:var(--screen-text);font-size:11.5px;font-weight:550;line-height:16px;font-variant-numeric:tabular-nums;pointer-events:none;";
const chipStyle = noteStyle + "padding:4px 8px;border-radius:6px;background:var(--screen-veil);";

function write(el, text) {
  if (el.textContent !== text) el.textContent = text;
}

// Keep the energy ledger local to each canvas and reveal exact percentages
// on demand. Missing optical data never become a row of measured zeros.
class LightBar {
  constructor(parent, view) {
    const { en } = view;
    const root = (this.root = tr(
      parent,
      "div",
      "position:absolute;left:0;bottom:calc(100% + 5px);width:100%;border-radius:6px;background:var(--screen-veil);color:var(--screen-text);pointer-events:auto;z-index:2;",
    ));
    const box = (this.box = tr(
      root,
      "label",
      "position:absolute;top:1px;right:3px;display:flex;gap:4px;align-items:center;min-height:24px;padding:1px 4px;cursor:pointer",
    ));
    const toggle = (this.toggle = tr(
      box,
      "input",
      "margin:0;width:13px;height:13px;accent-color:#ffc66a;cursor:pointer;",
    ));
    toggle.type = "checkbox";
    toggle.checked = true;
    box.title = en
      ? "Show recorded light during the pulse. The temperature stays visible."
      : "펄스 동안의 빛을 겹쳐 봅니다. 꺼도 온도는 그대로 보입니다.";
    tr(box, "span").textContent = en ? "Light" : "빛";
    toggle.setAttribute("aria-label", en ? "Light during pulse" : "빛 겹쳐 보기");
    toggle.addEventListener("change", () => view.paint());
    const details = (this.details = tr(
      root,
      "details",
      "width:100%;background:transparent;border:0;border-radius:0;padding:0;margin:0;",
    ));
    details.addEventListener("toggle", () => {
      if (view.lens?.notes.light === this && view.zoom.level >= 1) view.paint();
    });
    const heading = tr(
      details,
      "summary",
      "cursor:pointer;list-style:revert;padding:5px 8px;line-height:16px;",
    );
    heading.textContent = en ? "Energy" : "빛이 간 곳";
    const bar = tr(
      heading,
      "span",
      "display:flex;overflow:hidden;border-radius:2px;height:5px;margin:3px 0 1px",
    );
    bar.setAttribute("aria-hidden", "true");
    const keys = ["reflected", "epidermis", "dermis", "vessels", "fat", "deeper"];
    const names = en
      ? ["Reflected", "Epidermis", "Dermis", "Vessels", "Fat", "Deeper"]
      : ["반사", "표피", "진피", "혈관", "지방", "더 깊이"];
    const fills = ["#c0dfff", "#b78456", "#f9ab94", "#e34b50", "#ffe18d", "#a595bf"];
    const list = tr(details, "div", "padding:0 8px 5px;font-size:11px;");
    this.items = keys.map((key, i) => {
      const colour = "background:" + fills[i];
      const block = tr(bar, "i", colour + ";height:100%");
      const line = tr(list, "div", "display:flex;gap:4px;align-items:center;line-height:17px;");
      tr(line, "i", colour + ";display:inline-block;width:7px;height:7px;border-radius:2px");
      tr(line, "span").textContent = names[i];
      return { block, key, name: names[i], number: tr(line, "span", "margin-left:auto;") };
    });
    root.addEventListener("keydown", (e) => {
      if (e.code === "Space") e.stopPropagation();
      if (e.key === "Escape" && details.open) {
        e.stopPropagation();
        details.open = false;
        heading.focus();
      }
    });
  }
  set(where, light) {
    if (this.where === where && this.light === light) return;
    this.where = where;
    this.light = light;
    this.root.hidden = !where && !light;
    this.box.hidden = !light;
    this.box.style.position = where ? "absolute" : "static";
    this.details.hidden = !where;
    if (!where) {
      this.details.open = false;
      this.label = "";
      return;
    }
    this.label = this.items
      .map(({ block, key, name, number }) => {
        const pct = where[key] * 100;
        block.style.width = pct + "%";
        const s = pct.toFixed(1) + "%";
        number.textContent = s;
        return name + " " + s;
      })
      .join(", ");
    this.details.title = this.label;
  }
}

// Reuse all the time-varying notes and ruler ticks. No live region speaks
// on every frame; the canvas description can be read at the current instant.
class CutNotes {
  constructor(v) {
    const { canvas, en } = v;
    this.root = document.createElement("div");
    this.root.style.cssText = noteStyle + "inset:0;overflow:hidden;";
    canvas.after(this.root);
    this.overlay = tr(this.root, "div", "position:absolute;inset:0");
    this.overlay.setAttribute("aria-hidden", "true");
    this.rule = tr(
      this.overlay,
      "div",
      "position:absolute;left:0;top:0;bottom:0;width:53px;background:linear-gradient(90deg,#180b11a6,transparent);",
    );
    this.ticks = [];
    this.rows = [];
    this.marks = [];
    const legend = (this.legend = tr(
      this.root,
      "div",
      chipStyle + "left:9px;width:max-content;line-height:15px;font-size:11px;padding:6px 8px;",
    ));
    const panel = tr(legend, "div");
    panel.setAttribute("aria-hidden", "true");
    const scale = tr(
      panel,
      "div",
      "display:flex;align-items:center;gap:7px;line-height:14px;font-weight:650",
    );
    this.tick = tr(
      scale,
      "i",
      "height:7px;box-sizing:border-box;border:solid white;border-width:0 1px 2px",
    );
    this.interval = tr(scale, "span");
    const heat = tr(
      panel,
      "div",
      "display:flex;align-items:center;justify-content:space-between;gap:4px;font-size:10.5px",
    );
    for (const val of ["−20", "33", "70", "100 °C"]) tr(heat, "span").textContent = val;
    tr(
      panel,
      "div",
      "height:4px;border-radius:2px;background:linear-gradient(90deg,#4ad7ff,#fac3ac 38%,#ffac29 54%,#fc521c 73%,#cb1936);margin:0 0 4px",
    );
    this.pitch = tr(panel, "div");
    this.model = tr(panel, "div");
    this.model.textContent = en ? "Model · cells, fibres, folds" : "모형 · 세포, 섬유, 경계 굴곡";
    this.light = new LightBar(legend, v);
    this.light.set(null, false);
  }

  chip(i, text, x, y, align = 0) {
    let el = this.rows[i];
    if (!el) el = this.rows[i] = tr(this.overlay, "span", chipStyle);
    el.hidden = !text;
    if (text) {
      write(el, text);
      el.style.left = px(x);
      el.style.top = px(y);
      el.style.transform = "translateX(" + -100 * align + "%)";
    }
  }

  ruler(sy, scale, depth, top, bottom) {
    const bar = [1, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01].find((x) => x * scale <= 90) ?? 0.01;
    this.tick.style.width = px(bar * scale);
    write(this.interval, unit(bar));
    const step = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5].find((x) => x * scale >= 10) ?? 0.5;
    const major = 5 * step;
    const start = Math.max(0, Math.ceil((top - sy(0)) / (scale * step)));
    let used = 0;
    for (let i = start; i * step <= depth + 0.0001; i++) {
      const y = sy(i * step);
      if (y > bottom) break;
      let t = this.ticks[used];
      if (!t) {
        t = this.ticks[used] = tr(
          this.rule,
          "span",
          noteStyle +
            "display:flex;gap:4px;align-items:center;text-shadow:0 1px 3px black;font-size:10.5px",
        );
        tr(t, "i", "height:1px;background:var(--screen-text)");
        tr(t, "span", "background:var(--screen-veil);border-radius:3px;padding:0 2px;");
      }
      t.hidden = false;
      const majorTick = i % 5 === 0;
      t.firstElementChild.style.width = majorTick ? "13px" : "5px";
      t.lastElementChild.hidden = !majorTick;
      write(
        t.lastElementChild,
        majorTick
          ? major >= 0.5
            ? (i * step).toFixed(1) + " mm"
            : Math.round(i * step * 1000) + " µm"
          : "",
      );
      t.style.top = px(y - 8);
      used++;
    }
    for (let i = used; i < this.ticks.length; i++) this.ticks[i].hidden = true;
  }

  clearPoint(x, y) {
    const { w, h, top, bottom, inset, obstruction, panelWidth } = this;
    return (
      x >= 0 &&
      x < w - 3 &&
      y >= top - 12 &&
      y < h - 14 &&
      (x > panelWidth + 14 || y < bottom - 4) &&
      (x < w - inset - 13 || y < h - obstruction - 12)
    );
  }

  mark(text, tx, ty, ax, ay) {
    const { w, h, top, bottom, inset, obstruction } = this;
    if (!text || !this.clearPoint(ax, ay)) return;
    const i = this.shown;
    let item = this.marks[i];
    if (!item) {
      const label = tr(this.overlay, "span", chipStyle + "padding:3px 7px;");
      const name = tr(label, "span");
      const lead = tr(
        label,
        "i",
        "position:absolute;top:50%;background:white;height:1px;transform-origin:left center;box-shadow:0 1px 2px #38190e93",
      );
      tr(
        lead,
        "i",
        "position:absolute;right:-3px;top:-2px;width:5px;height:5px;border-radius:50%;background:white;box-shadow:0 0 0 1.5px #292421cf",
      );
      item = this.marks[i] = { label, name, lead };
    }
    const { label, name, lead } = item;
    label.hidden = false;
    if (text !== name.textContent) {
      name.textContent = text;
      item.width = label.offsetWidth + 1;
    }
    // Choose a free side and do not write over the robot's own inset.
    const width = item.width;
    const left = tx < ax;
    for (const dy of [0, -27, 27, -53, 53, -80, 80]) {
      const y = clamp(ty + dy, top + 13, h - 17);
      const xmax = y > h - obstruction - 26 ? w - inset - 19 : w - 8;
      const xmin = y > bottom - 15 ? this.panelWidth + 16 : 47;
      if (xmax - xmin < width) continue;
      const x = clamp(tx - (left ? width : 0), xmin, xmax - width);
      if (this.boxes.some(([l, r, b]) => Math.abs(b - y) < 26 && x + width + 4 > l && x - 4 < r))
        continue;
      if (ax > x - 4 && ax < x + width + 4 && Math.abs(ay - y) < 15) continue;
      const origin = clamp(ax - x, 0, width);
      const dx = ax - x - origin,
        by = clamp(ay - y, -11, 11),
        distance = ay - y - by;
      label.style.left = px(x);
      label.style.top = px(y - 11);
      lead.style.left = px(origin);
      lead.style.top = px(11 + by);
      lead.style.width = px(Math.hypot(dx, distance));
      lead.style.transform = "rotate(" + Math.atan2(distance, dx) + "rad)";
      this.boxes.push([x, x + width, y]);
      this.shown++;
      return;
    }
    label.hidden = true;
  }

  update(scope, scale, x, z) {
    const { view: v, span, focus, states } = scope;
    // Keep the camera tied to the original target. After a pan, the
    // labels follow the vessel in view rather than a hidden branch.
    const close = span > 0.32 && span < 1.26;
    const f = close && Math.abs(x - focus.x) > span * 0.4 ? focusAt(scope, x) : focus;
    const {
      width: w,
      height: h,
      en,
      view: { shot, peak },
      u,
      film,
      canvas,
    } = v;
    const sx = (xx) => w * 0.5 + (xx - x) * scale,
      sy = (zz) => h * 0.5 + (zz - z) * scale;
    const time = shot ? (en ? "Pulse " : "발사 ") + (shot.n + 1) + " / " + v.view.time : "";
    const width = (en ? "Width " : "폭 ") + unit(span);
    const roomy = w >= v.zoom.panelWidth + 327;
    const middle = !roomy && w >= v.zoom.panelWidth + 210;
    const clockLine = roomy ? 12 : 46;
    const heatLine = roomy || middle ? 46 : 74;
    const { cold, ever, exposed, injured } = surfaceData(v, x - span / 2, x + span / 2);
    const harm = surfaceLabels(v, x - span / 2, x + span / 2);
    const coldNote = cold ? (en ? "Below −20 °C to " : "−20 °C 미만 깊이 ") + unit(cold) : "";
    const history = ever ? (en ? "Frozen to " : "언 깊이 ") + unit(ever) : "";
    this.chip(0, width, 9, middle ? 12 : clockLine);
    this.chip(1, time ? (en ? "Record · " : "기록 · ") + time : "", w - 9, clockLine, 1);
    this.chip(
      2,
      peak ? (en ? "Peak · " : "단면 최고 · ") + peak : "",
      middle ? 9 : w / 2,
      heatLine,
      middle ? 0 : 0.5,
    );
    const status = [coldNote, harm].filter(Boolean).join(" · ");
    const statusLine = peak ? heatLine + 27 : clockLine + 27;
    this.chip(3, status, w / 2, statusLine, 0.5);
    const context = [shot?.comparison, history].filter(Boolean).join(" · ");
    const contextLine = statusLine + (status ? 27 : 0);
    this.chip(5, context, w / 2, contextLine, 0.5);
    this.legend.style.bottom = px(v.footer);
    this.light.set(shot?.where ?? null, Boolean(u.radiance.value));
    const col = Math.round(u.zone.value.y * u.pixel.value.x * 1000),
      row = Math.round(u.zone.value.z * u.pixel.value.y * 1000);
    const pitch = shot ? (en ? "Grid " : "격자 ") + col + " × " + row + " µm" : "";
    const calc = (en ? "Calculated" : "계산") + (pitch ? " · " + pitch : "");
    write(this.pitch, calc);
    this.panelWidth = this.legend.offsetWidth;
    let top = contextLine + (context ? 26 : 0);
    const noVessel =
      close && !scope.crossings.length
        ? en
          ? "No recorded vessel in this section"
          : "단면에 기록된 혈관 없음"
        : "";
    this.chip(4, noVessel, w / 2, top + 1, 0.5);
    if (noVessel) top += 27;
    const bottom =
      h -
      v.footer -
      this.legend.offsetHeight -
      (this.light.root.hidden ? 0 : this.light.root.offsetHeight + 6);
    this.ruler(sy, scale, u.depth.value, top + 6, bottom - 8);
    this.shown = 0;
    this.boxes = [];
    Object.assign(this, { top, bottom, w, h, inset: v.inset, obstruction: v.insetHeight });
    const dx = clamp(w * 0.18, 55, 165);
    const id = v.stateIndex * film.head.segments.length + (f.seg ?? 0);
    const fraction = f.mm ? film.arrays.around[id] / 255 : 0;
    const state = states[f.seg];
    const type = (
      en ? ["Flowing", "Clotting", "Clotted", "Closed"] : ["피가 흐름", "굳는 중", "굳음", "닫힘"]
    )[state];
    const wall = sx(f.x) < w * 0.55 ? (f.right ?? f.left) : (f.left ?? f.right);
    const flags = scope.flags?.[wall?.ring ?? f.ring];
    const around =
      flags === undefined
        ? Math.round(fraction * 100) + "%"
        : flags.toString(2).replaceAll("0", "").length + "/16";
    const injury = (en ? "Wall injury " : "벽 손상 ") + around;
    const label = en ? "Vessel " : "혈관 ";
    const bx = sx(f.x),
      by = sy(f.z),
      r = f.r * scale;
    const right = bx < w * 0.55;
    const lumen = f.mm && lumenPoint(f, scope.probe, right ? 1 : -1, span >= 1.26);
    if (span >= 1.26) {
      const contact = right ? 1 : -1;
      if (f.mm)
        this.mark(
          label + unit(f.mm) + (type ? " · " + type : ""),
          bx + contact * (r + dx * 0.67),
          by + Math.min(h * 0.105, 74),
          sx(lumen.x),
          sy(lumen.z),
        );
      const farRight = Math.abs(bx - w * 0.5) > 0.24 * w ? right : !right;
      const ax = farRight ? w * 0.9 : Math.max(62, w * 0.1);
      const tx = farRight ? ax - dx * 0.72 : ax + dx * 0.72;
      this.mark(
        en ? "Epidermis" : "표피",
        tx,
        sy(0) - 24,
        ax,
        sy(rimAt(u, x + (ax - w / 2) / scale) * 0.52),
      );
      this.mark(en ? "Dermis" : "진피", tx, sy(0.9), ax, sy(0.76));
      this.mark(en ? "Fat" : "지방", tx, sy(1.76), ax, sy(1.63));
    } else if (span > 0.32) {
      if (f.mm) {
        const dir = right ? 1 : -1;
        const side = bx + dir * (r + dx * 0.43);
        if (wall)
          this.mark(
            injury,
            wall.x > f.x ? bx + r + dx * 0.43 : bx - r - dx * 0.43,
            by - 0.5 * r,
            sx(wall.x),
            sy(wall.z),
          );
        this.mark(type || label + unit(f.mm), side, by + 0.43 * r, sx(lumen.x), sy(lumen.z));
      }
    } else {
      const tags = en
        ? ["Stratum corneum", "Living cells", "Basal layer", "Melanin"]
        : ["각질층", "살아 있는 세포", "기저층", "멜라닌"];
      const edge = (pos) => rimAt(u, x + (pos - 0.5) * span);
      const middle = (edge(0.51) + 0.0068) * 0.5;
      const shift = Math.min(h * 0.065, 32);
      this.mark(tags[0], 0.46 * w, sy(0.008) - shift, 0.26 * w, sy(0.008));
      const layer = exposed && !injured && !ever ? tags[1] : en ? "Epidermal cells" : "표피 세포";
      this.mark(layer, 0.69 * w, sy(middle) - shift, 0.51 * w, sy(middle));
      // An open energy ledger and the inset can both cover the basal
      // layer. Find an exposed anchor on the same interface, or omit it.
      const free = (candidates, d) => candidates.find((at) => this.clearPoint(w * at, sy(edge(at) - d)));
      const basal = free([0.27, 0.39, 0.5, 0.54, 0.62, 0.75], 0.005);
      if (basal != null)
        this.mark(
          tags[2],
          0.43 * w,
          Math.min(sy(edge(basal)) + shift, bottom - 18),
          basal * w,
          sy(edge(basal) - 0.005),
        );
      const { image } = u.pigment.value;
      const spot = free(
        [0.62, 0.74, 0.47, 0.53, 0.87].filter((at) => basal == null || Math.abs(at - basal) * w >= 14),
        0.008,
      );
      const mx = w * (spot ?? 0.62);
      const col = clamp(
        Math.floor(((x + (mx / w - 0.5) * span) / u.wide.value + 0.5) * image.width),
        0,
        image.width - 1,
      );
      const row = clamp(
        Math.floor((u.cut.value / u.wide.value + 0.5) * image.height),
        0,
        image.height - 1,
      );
      const pigment = image.data[4 * (col + row * image.width)] / 10;
      if (spot != null && pigment)
        this.mark(
          tags[3] + " " + pigment.toFixed(1) + "%",
          0.74 * w,
          Math.min(sy(edge(mx / w)) - 1.3 * shift, h - v.insetHeight - 29),
          mx,
          sy(edge(mx / w) - 0.008),
        );
    }
    for (let i = this.shown; i < this.marks.length; ++i) this.marks[i].label.hidden = true;
    // An injury square may be some distance from the vessel used at the
    // previous stop. Describe the cells in the new field, not that vessel.
    let brief = "";
    if (span <= 0.32) {
      if (exposed) {
        brief = en
          ? injured
            ? "Heat damage in this strip of epidermis."
            : "No recorded heat damage in this strip of epidermis."
          : injured
            ? "이 구간의 표피에 열 손상이 있습니다."
            : "이 구간의 표피에 기록된 열 손상이 없습니다.";
      }
      for (let i = 0; i < this.shown; i++) brief += " " + this.marks[i].name.textContent;
    } else if (f.mm && type && bx + r > 0 && bx - r < w && by + r > 0 && by - r < h) {
      brief = [label + unit(f.mm), injury, type].join(" ");
    }
    const lightReading =
      u.radiance.value && u.light.value
        ? this.light.toggle.checked
          ? en
            ? "Light overlay on"
            : "빛 겹침"
          : en
            ? "Light overlay off"
            : "빛 끔"
        : "";
    const words = [
      width,
      time,
      peak,
      status,
      context,
      noVessel,
      calc,
      this.model.textContent,
      brief,
      lightReading,
      this.light.label,
      (en ? "Whole patch at the last reading. " : "피부 전체의 마지막 측정값. ") +
        v.summary.split(". ").slice(1).join(". "),
      v.zoom.help,
    ].filter(Boolean);
    canvas.setAttribute("aria-description", words.join(" "));
  }
}

// Magnified views use the same clipping plane, camera and film clock.
export class Microscope {
  constructor(view) {
    const { T, u, film, canvas } = view;
    this.view = view;
    this.cut = NaN;
    const [fibres, cells] = illustrations(T);
    const { frames, axes } = ringFrames(T, film, view.centres);
    this.rings = frames;
    this.states = new Uint8Array(film.head.segments.length);
    const width = 256,
      height = Math.max(1, Math.ceil((film.arrays.ring_segment.length * 16) / width));
    this.readings = new Uint8Array(width * height * 4);
    const [ny, nx] = film.shapes.pigment;
    // Each pigment texel is in per mille. Use a separate texture since
    // this map and the surface image need not have the same resolution.
    const pigment = new Uint8Array(nx * ny * 4);
    for (let k = 0; k < nx * ny; k++) pigment[k * 4] = film.arrays.pigment[k];
    Object.assign(u, {
      fibres: { value: fibres },
      cells: { value: cells },
      pigment: { value: field(T, pigment, nx, ny, false) },
      profile: { value: null },
      distanceMap: { value: null },
      grid: { value: new T.Vector2() },
      sensors: { value: new T.Vector2(width, height) },
      ringAxes: { value: axes },
      ringCount: { value: axes.image.height },
      readings: { value: field(T, this.readings, width, height, false) },
    });
    u.blend = { value: 1 };
    u.overlay = { value: 0 };
    u.radiance = { value: null };
    u.nearestSample = { value: null };
    u.blur = { value: 0 };
    const mat = new T.ShaderMaterial({
      uniforms: u,
      vertexShader: microVertex,
      fragmentShader: microFragment,
      transparent: true,
      depthWrite: false,
    });
    this.mesh = new T.Mesh(new T.PlaneGeometry(1, 1), mat);
    this.mesh.frustumCulled = false;
    this.mesh.renderOrder = -1;
    view.scene.add(this.mesh);
    this.notes = new CutNotes(view);
    this.node = this.notes.root;
  }

  prepare() {
    const v = this.view;
    this.node.hidden = true;
    this.update();
    // Warm up this material at zero opacity. The recorded state and the
    // original camera stay put until the first frame of the transition.
    v.u.blend.value = 0;
    v.renderer.render(v.scene, v.camera);
    this.mesh.visible = false;
  }

  update() {
    const { view: v } = this,
      {
        u,
        film,
        view: { shot },
      } = v;
    const cut = u.cut.value;
    if (cut !== this.cut) {
      this.cut = cut;
      const { map, crossings } = sectionMap(v.T, film, cut, this.rings);
      u.distanceMap.value?.dispose();
      u.distanceMap.value = map;
      this.probe = probeCut(map, film, this.rings, cut);
      u.grid.value.set(map.image.width, map.image.height);
      this.crossings = crossings.filter((c) => Math.abs(c.x) <= u.wide.value / 2);
    }
    if (!this.focus || this.shot !== shot) {
      this.shot = shot;
      u.profile.value?.dispose();
      u.profile.value = thickness(v.T, film, shot);
      u.nearestSample.value?.dispose();
      u.nearestSample.value = shot ? materialLookup(v.T, film, shot.n) : null;
      u.radiance.value?.dispose();
      u.radiance.value = shot ? opticalField(v.T, film, shot.n) : null;
      this.groups = lumenSamples(film, shot, this.probe);
      this.focus = focusAt(this, shot?.site ?? u.spot.value.x);
    }
    cutState(v, this.groups, this.states);
    this.flags = wallReadings(v, this.states, this.readings);
    u.readings.value.needsUpdate = true;
  }

  draw(level, start) {
    this.update();
    const { view: v, focus: f } = this,
      { camera: c, u, width: w, height: h, zoom } = v;
    const t = smooth(clamp(level));
    const i = Math.min(2, Math.floor(level));
    const span = (this.span = magnify(start?.span ?? stops[i], stops[i + 1], level - i));
    const half = u.wide.value / 2;
    const pan = zoom.pan;
    const coarse = clamp((span - 0.6) / 3.4);
    const towardSkin = smooth(clamp(level - 2));
    const scale = w / span;
    const stretch = lerp(start?.stretch ?? 1, 1, t);
    // A coolant injury can be at either end of the 8 mm recorded strip.
    // Frame the entire 4 mm view within that strip, then go back to the
    // exact square at cell scale. Manual panning remains independent.
    const site = this.shot?.site;
    const edge = Math.min(stops[1], span) / 2;
    let aim = f.x + clamp(u.spot.value.x - f.x, -1.36, 1.36) * coarse;
    if (site != null) {
      const [a, b] = this.shot.line;
      const section = clamp(site, a[0] + edge, b[0] - edge);
      aim = lerp(f.x, section, Math.max(coarse, towardSkin));
    }
    const target = clamp(aim, -half + edge, half - edge);
    const middle = lerp(lerp(f.z, 0.95, coarse), rimAt(u, target) * 0.5, towardSkin);
    // Leave the surface below the read-outs even when a comparison panel
    // is almost square. Keep this padding constant through the pulse.
    const clearance = Math.min(v.insetHeight * 0.39, h * 0.105) * clamp((h - 345) / 90);
    const top = w >= zoom.panelWidth + 210 ? 89 : 113;
    const margin = Math.min(top, (h - 24) * 0.325);
    const offset = Math.min(clearance, h * 0.5 - margin - (middle - 0.005 * towardSkin) * scale);
    const base = middle + lerp(clearance, offset, Math.max(coarse, towardSkin)) / scale;
    const center = lerp(0, clamp(target + pan[0], -half + edge, half - edge), t);
    const depth = lerp(u.depth.value * 0.5, clamp(base + pan[1], 0.01, u.depth.value - 0.01), t);
    if (level >= 1) {
      pan[0] = center - target;
      pan[1] = depth - base;
    }
    const yaw = (start?.a || 0) * (1 - t),
      pitch = (start?.b || 0) * (1 - t);
    const z = lerp(start?.center ?? this.cut, this.cut, t);
    u.stretch.value = stretch;
    u.blend.value = smooth(clamp((t - 0.36) / 0.64));
    u.blur.value = lerp(0.28, 1, smooth(clamp(span / 1.45)));
    const lightOn = !u.radiance.value || this.notes.light.toggle.checked;
    u.overlay.value = u.light.value && u.radiance.value && lightOn ? 1 : 0;
    // A plane displaced by dy intersects a circular beam in a chord.
    // The entry point, including the placement error, is independent of
    // the line chosen for replay. Keep the full cylinder in the overview.
    const dy = this.cut - u.spot.value.y;
    const halfChord = Math.sqrt(Math.max(0, u.radius.value ** 2 - dy * dy));
    u.beamHalf.value = lerp(u.radius.value, lightOn ? halfChord : 0, t);
    v.beam.visible = Boolean(u.light.value && u.beamHalf.value > 0);
    this.mesh.visible = u.blend.value > 0;
    c.left = -(c.right = span * 0.5);
    c.bottom = -(c.top = (h * 0.5) / scale);
    c.position.set(
      center + 50 * Math.sin(yaw) * Math.cos(pitch),
      50 * Math.sin(pitch) - depth * stretch,
      z + 50 * Math.cos(yaw) * Math.cos(pitch),
    );
    c.lookAt(center, -depth * stretch, z);
    c.updateProjectionMatrix();
    v.renderer.render(v.scene, c);
    this.node.hidden = level < 1;
    if (level < 1) {
      v.labels(v.view.shot);
      v.tags.get("scale").textContent = (v.en ? "Depth ×" : "깊이 ×") + stretch.toFixed(1);
      return;
    }
    for (const tag of v.tags.values()) tag.hidden = true;
    this.notes.update(this, scale, center, depth);
  }
}
