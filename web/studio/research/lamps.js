// Light of the 3D view. Display only.
// Polished parts mirror a dark room with strips of light along its walls. One
// lamp throws shadows, and their frame follows the view from the whole arm down
// to the burr.
import { look, onLook } from "./appearance.js";

const V = (x, y, z) => new THREE.Vector3(x, y, z);

// Colours below 0.76 are shown as they are, so tissue keeps its tone. Only
// brighter light bends towards white and a highlight keeps its shape.
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace(
  "vec3 CustomToneMapping( vec3 color ) { return color; }",
  `vec3 CustomToneMapping( vec3 color ) {
    float peak = max( color.r, max( color.g, color.b ) );
    if ( peak < 0.76 ) return color;
    float bent = 1.0 - 0.0576 / ( peak - 0.52 );
    return mix( color * bent / peak, vec3( bent ), 1.0 - 1.0 / ( 0.15 * ( peak - bent ) + 1.0 ) );
  }`,
);

// Standing strips: direction in degrees from +x, width, strength, colour. They
// reach from the floor to the ceiling, because a shaft seen from above mirrors
// the floor and one seen from the side mirrors the walls.
const STRIPS = [
  [-130, 13, 3.0, "key"],
  [-28, 9, 2.4, "fill"],
  [168, 26, 1.3, "fill"],
  [42, 16, 1.8, "rim"],
];
const LAMP = V(-340, 350, 600).normalize();
// Rises from 0 at a to 1 at b. Either may be the larger one.
function ramp(a, b, x) {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}
function room() {
  const ball = new THREE.SphereGeometry(5, 360, 180).rotateX(Math.PI / 2);
  const place = ball.attributes.position,
    shade = new Float32Array(place.count * 3);
  const strips = STRIPS.map(([angle, width, strength, name]) => {
    const color = new THREE.Color(look()[name]).multiplyScalar(strength);
    return [angle * THREE.MathUtils.DEG2RAD, (width / 2) * THREE.MathUtils.DEG2RAD, color];
  });
  const way = V(0, 0, 0),
    sum = new THREE.Color(),
    tint = new THREE.Color();
  for (let i = 0; i < place.count; i++) {
    way.fromBufferAttribute(place, i).normalize();
    const high = 0.5 + way.z / 2;
    sum.setScalar(0.05 + 0.17 * high * high);
    const around = Math.atan2(way.y, way.x),
      ends = ramp(-0.99, -0.93, way.z) * ramp(0.86, 0.7, way.z);
    for (const [angle, half, color] of strips) {
      const off = Math.abs(Math.atan2(Math.sin(around - angle), Math.cos(around - angle)));
      const share = ends * ramp(1.25 * half, 0.85 * half, off);
      if (share) sum.add(tint.copy(color).multiplyScalar(share));
    }
    sum.toArray(shade, 3 * i);
  }
  ball.setAttribute("color", new THREE.BufferAttribute(shade, 3));
  const set = new THREE.Scene();
  set.add(
    new THREE.Mesh(ball, new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.BackSide })),
  );
  return set;
}

export function furnish(renderer, scene) {
  renderer.toneMapping = THREE.CustomToneMapping;
  const baker = new THREE.PMREMGenerator(renderer);
  let baked = null;
  function bake() {
    const set = room(),
      next = baker.fromScene(set, 0.015, 0.05, 20);
    set.traverse((o) => {
      o.geometry?.dispose();
      o.material?.dispose();
    });
    scene.environment = next.texture;
    baked?.dispose();
    baked = next;
  }
  onLook(bake);
  bake();
}

const FAR = 1500;
export function shadows(renderer, scene, lamp) {
  const { shadow } = lamp;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  renderer.shadowMap.autoUpdate = false;
  lamp.castShadow = true;
  scene.add(lamp, lamp.target);
  shadow.mapSize.set(2048, 2048);
  shadow.radius = 2.5;
  shadow.camera.near = 0;
  shadow.camera.far = 2 * FAR;
  // Fit the shadow to what the view shows. "reach" is half its width in mm.
  return (center, reach) => {
    lamp.target.position.copy(center);
    lamp.position.copy(center).addScaledVector(LAMP, FAR);
    Object.assign(shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach });
    shadow.camera.updateProjectionMatrix();
    // Blurring reads a few texels away, where a tilted face lies deeper.
    const texel = (2 * reach) / shadow.mapSize.x;
    shadow.normalBias = 6 * texel;
    shadow.bias = (-2 * texel) / shadow.camera.far;
    renderer.shadowMap.needsUpdate = true;
  };
}
