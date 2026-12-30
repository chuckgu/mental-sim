// Struts and marrow of the spongy layer in the 3D view. Display only.
// The server sends the distance to the nearest strut once per trial, from the
// same net that it draws in the endoscope picture.
const uniforms = {
  gaps: { value: null },
  gapLow: { value: new THREE.Vector3() },
  gapSize: { value: new THREE.Vector3(1, 1, 1) },
  gapRange: { value: new THREE.Vector2(0, 1) },
  layers: { value: new THREE.Vector4() },
};

export function setNet(net) {
  uniforms.gaps.value?.dispose();
  uniforms.gaps.value = null;
  if (!net) return false;
  const [nx, ny, nz] = net.shape;
  const map = new THREE.Data3DTexture(
    Uint8Array.from(atob(net.gaps), (c) => c.charCodeAt(0)),
    nx,
    ny,
    nz,
  );
  map.format = THREE.RedFormat;
  map.minFilter = map.magFilter = THREE.LinearFilter;
  map.unpackAlignment = 1;
  map.needsUpdate = true;
  uniforms.gaps.value = map;
  // Texel centres lie half a step inside the edges of the texture.
  const s = net.step_mm;
  uniforms.gapLow.value.fromArray(net.origin_mm).addScalar(-s / 2);
  uniforms.gapSize.value.set(nx * s, ny * s, nz * s);
  uniforms.gapRange.value.fromArray(net.range_mm);
  uniforms.layers.value.fromArray(net.layers_mm);
  return true;
}
export const hasNet = () => !!uniforms.gaps.value;

const vertex = `
varying vec3 vMm;
varying vec2 vLook;
#ifdef NET_SHADE
attribute float shade;
attribute float cover;
#endif
`;
const place = `
vMm = (modelMatrix * vec4(position, 1.0)).xyz;
#ifdef NET_SHADE
vLook = vec2(shade, cover);
#else
vLook = vec2(1.0, 0.0);
#endif
`;
const tissue = `
uniform highp sampler3D gaps;
uniform vec3 gapLow, gapSize;
uniform vec2 gapRange;
uniform vec4 layers; // top, thickness, shell, transition
varying vec3 vMm;
varying vec2 vLook;

float lot(vec3 p) {
  p = fract(p * 0.1031);
  p += dot(p, p.zyx + 31.32);
  return fract((p.x + p.y) * p.z);
}
float rough(vec3 p) {
  vec3 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  vec2 o = vec2(1.0, 0.0);
  vec4 near = vec4(lot(i), lot(i + o.xyy), lot(i + o.yxy), lot(i + o.xxy));
  vec4 far = vec4(lot(i + o.yyx), lot(i + o.xyx), lot(i + o.yxx), lot(i + o.xxx));
  vec4 v = mix(near, far, f.z);
  return 2.0 * mix(mix(v.x, v.y, f.x), mix(v.z, v.w, f.x), f.y) - 1.0;
}
float gapAt(vec3 p) {
  return mix(gapRange.x, gapRange.y, texture(gaps, (p - gapLow) / gapSize).r);
}
// Linear colour of bone at p. "slope" is the relief as a gradient, "damp" the
// share of wet marrow.
vec3 bone(vec3 p, out vec3 slope, out float damp) {
  float down = layers.x - p.z;
  float depth = min(down, layers.y - down);
  depth += 0.10 * rough(p * 0.9) + 0.05 * rough(p * 2.6);
  float spongy = smoothstep(layers.z, layers.z + layers.w, depth);
  float gap = gapAt(p) + 0.02 * rough(p * 7.0);
  float soft = 0.5 * fwidth(gap);
  float strut = 1.0 - smoothstep(-0.02 - soft, 0.09 + soft, gap);
  float fat = smoothstep(-0.35, 0.45, rough(p * 0.8 + 9.0));
  vec3 marrow = mix(vec3(0.275, 0.052, 0.040), vec3(0.43, 0.175, 0.095), fat);
  marrow *= 1.0 + 0.26 * rough(p * 4.3) + 0.16 * rough(p * 11.0);
  marrow *= 1.0 - 0.38 * exp(-max(0.0, gap) / 0.06);
  vec3 plate = vec3(0.80, 0.69, 0.55) * (1.0 + 0.12 * rough(p * 7.0));
  // Only a cut face has tool marks.
  float cut = smoothstep(0.02, 0.14, down);
  vec3 dense = vec3(0.815, 0.751, 0.660);
  dense *= 1.0 + 0.07 * rough(p * 1.9) + 0.05 * cut * rough(p * vec3(8.0, 1.0, 8.0));
  float e = 0.08;
  vec3 rise = vec3(
    gapAt(p + vec3(e, 0.0, 0.0)) - gapAt(p - vec3(e, 0.0, 0.0)),
    gapAt(p + vec3(0.0, e, 0.0)) - gapAt(p - vec3(0.0, e, 0.0)),
    gapAt(p + vec3(0.0, 0.0, e)) - gapAt(p - vec3(0.0, 0.0, e))
  ) / (2.0 * e);
  // Marrow lies 0.17 mm below the ends of the struts.
  float t = clamp((gap + 0.02) / 0.19, 0.0, 1.0);
  slope = -spongy * (0.17 * 6.0 * t * (1.0 - t) / 0.19) * rise;
  damp = spongy * (1.0 - strut);
  return mix(dense, mix(marrow, plate, strut), spongy);
}
`;

// Bone surfaces are lit by the scene. The flat cut plane is not, so its relief
// is shaded here.
export function porous(material, flat = false) {
  if (!hasNet()) return material;
  if (!flat) material.defines = { ...material.defines, NET_SHADE: "" };
  material.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, uniforms);
    shader.vertexShader = shader.vertexShader
      .replace("#include <common>", "#include <common>\n" + vertex)
      .replace("#include <begin_vertex>", "#include <begin_vertex>\n" + place);
    const paint = flat
      ? "diffuseColor.rgb *= 1.0 + 0.5 * dot(slope, vec3(0.42, 0.0, -0.62));"
      : `slope *= 1.0 - vLook.y;
         damp *= 1.0 - vLook.y;
         diffuseColor.rgb = vLook.x * mix(diffuseColor.rgb, vec3(0.925, 0.836, 0.674), vLook.y);`;
    shader.fragmentShader = shader.fragmentShader
      .replace("#include <common>", "#include <common>\n" + tissue)
      .replace(
        "#include <color_fragment>",
        `vec3 slope;
         float damp;
         diffuseColor.rgb = bone(vMm, slope, damp);
         ${paint}`,
      )
      .replace(
        "#include <roughnessmap_fragment>",
        "#include <roughnessmap_fragment>\nroughnessFactor = mix(roughnessFactor, 0.38, damp);",
      )
      .replace(
        "#include <normal_fragment_maps>",
        `#include <normal_fragment_maps>
         vec3 facing = inverseTransformDirection(normal, viewMatrix);
         facing -= slope - facing * dot(slope, facing);
         normal = normalize((viewMatrix * vec4(facing, 0.0)).xyz);`,
      );
  };
  material.customProgramCacheKey = () => (flat ? "net-flat" : "net");
  return material;
}
