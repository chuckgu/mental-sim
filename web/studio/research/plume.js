// Powder and blood that hang in the water, as a volume in the 3D view.
// Display only. The fields come from the same packets and the same blood grid
// that the meter reads. The view shows them at a fixed share of their real
// optical depth, so that the bone stays in sight.
const SHOWN = 0.22;

const uniforms = {
  cloud: { value: null },
  deep: { value: null },
  toWorld: { value: new THREE.Matrix4() },
  low: { value: new THREE.Vector3() },
  size: { value: new THREE.Vector3(1, 1, 1) },
  full: { value: new THREE.Vector2() },
  cut: { value: -1e6 },
};
const veil = new THREE.ShaderMaterial({
  uniforms,
  transparent: true,
  depthTest: false,
  depthWrite: false,
  blending: THREE.CustomBlending,
  blendSrc: THREE.OneFactor,
  blendDst: THREE.OneMinusSrcAlphaFactor,
  vertexShader: `
    varying vec2 at;
    void main() {
      at = position.xy * 0.5 + 0.5;
      gl_Position = vec4(position.xy, 0.0, 1.0);
    }`,
  fragmentShader: `
    precision highp sampler3D;
    uniform sampler3D cloud;
    uniform sampler2D deep;
    uniform mat4 toWorld;
    uniform vec3 low, size;
    uniform vec2 full;
    uniform float cut;
    varying vec2 at;
    void main() {
      vec4 a = toWorld * vec4(at * 2.0 - 1.0, -1.0, 1.0);
      vec4 b = toWorld * vec4(at * 2.0 - 1.0, texture2D(deep, at).r * 2.0 - 1.0, 1.0);
      vec3 eye = a.xyz / a.w;
      vec3 way = b.xyz / b.w - eye + 1e-7;
      vec3 floors = vec3(low.x, max(low.y, cut), low.z);
      vec3 p = (floors - eye) / way, q = (low + size - eye) / way;
      vec3 first = min(p, q), last = max(p, q);
      float s = max(max(first.x, first.y), max(first.z, 0.0));
      float e = min(min(last.x, last.y), min(last.z, 1.0));
      if (e <= s) discard;
      float span = length(way) * (e - s);
      float n = clamp(ceil(span / 0.22), 1.0, 110.0);
      vec3 light = vec3(0.0);
      float clear = 1.0;
      for (float i = 0.0; i < n; i++) {
        vec3 u = (eye + way * mix(s, e, (i + 0.5) / n) - low) / size;
        vec2 c = texture(cloud, u).rg;
        // The water ends in a flat wall. Fade towards it.
        vec3 rim = smoothstep(vec3(0.0), vec3(0.16), min(u, 1.0 - u));
        c = c * c * full * (${SHOWN.toFixed(2)} * span / n * rim.x * rim.y * rim.z);
        float both = c.x + c.y;
        if (both < 1e-5) continue;
        float stop = 1.0 - exp(-both);
        vec3 tone = (vec3(0.86, 0.83, 0.76) * c.x + vec3(0.66, 0.05, 0.045) * c.y) / both;
        light += clear * stop * tone;
        clear *= 1.0 - stop;
        if (clear < 0.01) break;
      }
      gl_FragColor = vec4(light, 1.0 - clear);
    }`,
});
const sheet = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), veil);
sheet.frustumCulled = false;
const overlay = new THREE.Scene();
overlay.add(sheet);
let target;

export function setCloud(cloud) {
  uniforms.cloud.value?.dispose();
  uniforms.cloud.value = null;
  if (!cloud) return false;
  const bytes = Uint8Array.from(atob(cloud.levels), (c) => c.charCodeAt(0));
  const map = new THREE.Data3DTexture(bytes, ...cloud.shape);
  map.format = THREE.RGFormat;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.unpackAlignment = 1;
  map.needsUpdate = true;
  uniforms.cloud.value = map;
  uniforms.low.value.fromArray(cloud.low_mm);
  uniforms.size.value.fromArray(cloud.shape).multiplyScalar(cloud.step_mm);
  uniforms.full.value.fromArray(cloud.full_per_mm);
  return true;
}

// Draw over the finished view. "plane" is the cut plane, if it is on.
export function drawCloud(renderer, scene, cam, plane) {
  if (!uniforms.cloud.value) return;
  const size = renderer.getDrawingBufferSize(new THREE.Vector2());
  if (!target) {
    const depth = new THREE.DepthTexture(size.x, size.y, THREE.UnsignedInt248Type);
    depth.format = THREE.DepthStencilFormat;
    target = new THREE.WebGLRenderTarget(size.x, size.y, {
      depthTexture: depth,
      stencilBuffer: true,
    });
    uniforms.deep.value = depth;
  }
  target.setSize(size.x, size.y);
  renderer.setRenderTarget(target);
  renderer.render(scene, cam);
  renderer.setRenderTarget(null);
  uniforms.toWorld.value.copy(cam.matrixWorld).multiply(cam.projectionMatrixInverse);
  uniforms.cut.value = plane ? -plane.constant : -1e6;
  renderer.autoClear = false;
  renderer.render(overlay, cam);
  renderer.autoClear = true;
}
