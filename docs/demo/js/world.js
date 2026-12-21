// The chart: renderer, camera, the relief sheet, graticule, water names, and the small kit the scenes draw with.
// Scene units are kilometres: x is east, z is south (north is -z), y is up. Heights are stretched by VEX.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/jsm/controls/OrbitControls.js';
import { EffectComposer } from '../vendor/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from '../vendor/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '../vendor/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '../vendor/jsm/postprocessing/OutputPass.js';
import { ShaderPass } from '../vendor/jsm/postprocessing/ShaderPass.js';
import { Line2 } from '../vendor/jsm/lines/Line2.js';
import { LineGeometry } from '../vendor/jsm/lines/LineGeometry.js';
import { LineMaterial } from '../vendor/jsm/lines/LineMaterial.js';

export const VEX = 5;                       // vertical exaggeration of land and of flight levels
export const HEX = { abyss: '#06122A', deep: '#0B1F3F', shelf: '#1B4F7C', bone: '#EAE3D2', magenta: '#FF3D9E', sodium: '#FFC53A', ice: '#BDEFFF' };
export const hdr = (hex, gain = 1) => new THREE.Color(hex).multiplyScalar(gain);
export const at = (e, n, hKm = 0) => new THREE.Vector3(e, hKm * VEX, -n);
// The same point on a sheet that is wrapped on a sphere about its centre: (e, n) km is a true distance and bearing from there,
// so it lies that many radians round the globe. 'up' is how many scene km above the surface (already stretched, if at all).
export const globe = (e, n, up = 0, R = 6371.0088) => {
  const d = Math.hypot(e, n), r = R + up, th = d / R, s = d > 1e-6 ? r * Math.sin(th) / d : 1;
  return new THREE.Vector3(e * s, r * Math.cos(th) - R, -n * s);
};
export const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * x * (x * (x * 6 - 15) + 10); };
export const lerp = (a, b, t) => a + (b - a) * t;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
// Flat things that lie on the sea are pulled a little toward the eye, so they never fight the surface for the same depth.
const LIFT = { polygonOffset: true, polygonOffsetFactor: -1.5, polygonOffsetUnits: -8 };

const TERRAIN_VERT = /* glsl */`
uniform sampler2D uH; uniform vec4 uWin; uniform float uVex, uRise, uCurve;
varying vec2 vUv;
void main() {
  vec3 p = position;
  vUv = vec2((p.x - uWin.x) * uWin.z, (uWin.y + p.z) * uWin.w);
  p.y = max(texture2D(uH, vUv).r, 0.0) * uVex * uRise;
  if (uCurve > 0.0) {                              // a wide sheet is wrapped on a sphere of this radius about its centre
    float d = length(p.xz), th = d / uCurve, r = uCurve + p.y, k = d > 1e-4 ? r * sin(th) / d : 1.0;
    p = vec3(p.x * k, r * cos(th) - uCurve, p.z * k);
  }
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;

const TERRAIN_FRAG = /* glsl */`
uniform sampler2D uH; uniform vec2 uTexel; uniform vec2 uSize; uniform float uStep;
uniform vec3 uBone, uLow, uShadow, uShelf, uDeep, uAbyss, uCoast;
uniform sampler2D uSar; uniform vec2 uSarBox; uniform float uSarFront, uSarMix, uSarSolid; uniform vec3 uSarTint;   // a picture laid over the sheet, south of a moving front
uniform sampler2D uFringe; uniform float uFringeFront, uFringeMix;                                                  // a phase, drawn as a turn of colour where it is not zero
varying vec2 vUv;
float land(vec2 uv) { return max(texture2D(uH, uv).r, 0.0); }
float isobath(float d, float level, float w) { return 1.0 - smoothstep(0.0, 1.3 * w, abs(d - level)); }
void main() {
  // Every derivative and texture lookup is taken here, before any branch: inside one they are undefined on some GPUs.
  vec2 toEdge = min(vUv, 1.0 - vUv) * uSize;
  float edge = min(toEdge.x, toEdge.y);
  float h = texture2D(uH, vUv).r;
  float wh = max(fwidth(h), 1e-5);                            // never zero: flat sea floor has no slope
  float de = (land(vUv + vec2(uTexel.x, 0.0)) - land(vUv - vec2(uTexel.x, 0.0))) / (2.0 * uStep);
  float dn = (land(vUv - vec2(0.0, uTexel.y)) - land(vUv + vec2(0.0, uTexel.y))) / (2.0 * uStep);
  vec3 n = normalize(vec3(-3.2 * de, 1.0, 3.2 * dn));
  float lit = max(dot(n, normalize(vec3(-0.62, 0.52, -0.58))), 0.0);
  float sky = 0.5 + 0.5 * n.y;
  float up = max(h, 0.0);
  vec3 ground = mix(uLow, uBone, smoothstep(0.0, 0.9, up)) * (0.16 + 0.22 * sky + 0.74 * lit) + uShadow * (1.0 - lit) * 0.10;
  float c = abs(fract(up / 0.5 - 0.5) - 0.5) / (2.0 * wh);
  ground *= 1.0 - 0.16 * (1.0 - smoothstep(0.0, 1.0, c)) * smoothstep(0.25, 0.5, up);
  float d = max(-h, 0.0);
  vec3 water = mix(uShelf, uDeep, smoothstep(0.0, 0.16, d));
  water = mix(water, uAbyss, smoothstep(0.16, 3.2, d));
  float iso = max(max(isobath(d, 0.05, wh), isobath(d, 0.2, wh)), max(max(isobath(d, 1.0, wh), isobath(d, 2.0, wh)), max(isobath(d, 3.0, wh), max(isobath(d, 4.0, wh), isobath(d, 5.0, wh)))));
  water += iso * vec3(0.045, 0.085, 0.13);
  vec3 col = mix(water, ground, step(0.0, h) * step(1e-6, up));
  float coast = (1.0 - smoothstep(0.0, 1.4 * wh, abs(h))) * step(abs(h), 0.03);
  col = mix(col, uCoast, 0.5 * coast);
  float echo = texture2D(uSar, vUv).r, swath = step(uSarBox.x, vUv.x) * step(vUv.x, uSarBox.y) * uSarMix;
  float shown = swath * step(uSarFront, vUv.y);
  col = mix(col, mix(vec3(0.006, 0.016, 0.040), vec3(0.80, 0.95, 1.0) * 1.08, echo * echo), 0.96 * shown * uSarSolid);   // a radar image replaces the chart
  col = mix(col, uSarTint, 0.46 * echo * shown * (1.0 - uSarSolid));                                                     // a footprint only tints it
  col += vec3(0.74, 0.93, 1.0) * 1.5 * swath * uSarSolid * (1.0 - smoothstep(0.0, 0.0035, abs(vUv.y - uSarFront)));
  float phase = texture2D(uFringe, vUv).r, inBox = step(uSarBox.x, vUv.x) * step(vUv.x, uSarBox.y) * uFringeMix;
  float turn = clamp((phase * 255.0 - 1.0) / 254.0, 0.0, 1.0) * 3.0;
  vec3 ice = vec3(0.50, 0.86, 1.0), rose = vec3(1.0, 0.05, 0.35), amber = vec3(1.0, 0.56, 0.04);
  vec3 wheel = mix(mix(ice, rose, clamp(turn, 0.0, 1.0)), mix(amber, ice, clamp(turn - 2.0, 0.0, 1.0)), step(2.0, turn));
  wheel = mix(wheel, mix(rose, amber, clamp(turn - 1.0, 0.0, 1.0)), step(1.0, turn) * (1.0 - step(2.0, turn)));
  col = mix(col, wheel * (0.30 + 0.80 * lit + 0.16 * sky), 0.93 * inBox * step(uFringeFront, vUv.y) * step(0.002, phase));
  col += vec3(1.0, 0.45, 0.75) * 1.3 * inBox * (1.0 - smoothstep(0.0, 0.0035, abs(vUv.y - uFringeFront)));
  float line = 1.0 - smoothstep(0.55, 0.95, edge);
  line = max(line, (1.0 - smoothstep(0.0, 0.25, abs(edge - 6.0))) * 0.55);
  col = mix(col, uBone * 0.72, line);
  gl_FragColor = vec4(clamp(col, 0.0, 8.0), 1.0);
}`;

const TABLE_FRAG = /* glsl */`
varying vec3 vPos;
void main() {
  float r = length(vPos.xz - vec2(6.0, -8.0));
  vec3 col = mix(vec3(0.016, 0.040, 0.094), vec3(0.004, 0.010, 0.030), smoothstep(250.0, 1500.0, r));
  gl_FragColor = vec4(col, 1.0);
}`;

// One shader for every rotating beam: a sweep with afterglow, or a steady stare, plus a jamming strobe and rings.
const SWEEP_FRAG = /* glsl */`
uniform float uR, uAz, uBw, uGlow, uStare, uStrobe, uStrobeAz, uBurn, uGain, uTime, uRing;
uniform vec3 uColor, uNoise;
varying vec2 vP;
const float TAU = 6.28318530718;
void main() {
  float r = length(vP), wr = max(fwidth(r), 1e-5), inside = step(r, uR);
  float az = r > 1e-4 ? atan(vP.x, vP.y) : 0.0;
  float behind = mod(uAz - az, TAU);
  float off = min(behind, TAU - behind) / uBw;
  float core = exp(-off * off);
  float glow = uGlow * exp(-behind / 0.9) * (1.0 - uStare);
  float reach = (1.0 - smoothstep(uR * 0.93, uR, r)) * smoothstep(0.0, uR * 0.03, r);
  float fall = mix(1.0, 0.42, min(r / uR, 1.0));
  float beam = (core * mix(1.0, 1.9, uStare) + glow) * reach * fall;
  float rim = (1.0 - smoothstep(0.0, 1.6 * wr, abs(r - uR * 0.985))) * 0.34;
  float rings = (1.0 - smoothstep(0.0, 1.4 * wr, abs(mod(r + uRing * 0.5, uRing) - uRing * 0.5))) * 0.07 * step(r, uR * 0.97);
  vec3 col = uColor * (beam * uGain + rim + rings);
  float soff = (mod(uStrobeAz - az + TAU * 0.5, TAU) - TAU * 0.5) / 0.022;
  float flick = 0.7 + 0.3 * sin(uTime * 23.0 - r * 1.3) * sin(uTime * 7.3 + r * 0.31);
  col += uNoise * uStrobe * exp(-soff * soff) * reach * flick * 1.15;
  float dash = step(0.5, fract(az / TAU * 36.0));
  col += uNoise * step(0.001, uBurn) * dash * (1.0 - smoothstep(0.0, 1.8 * wr, abs(r - uBurn))) * 0.7;
  col = clamp(col * inside, 0.0, 16.0);
  gl_FragColor = vec4(col, clamp(max(max(col.r, col.g), col.b), 0.0, 1.0));
}`;

const RIPPLE_FRAG = /* glsl */`
uniform float uR, uTime, uGap, uGain; uniform vec3 uColor;
varying vec2 vP;
void main() {
  float r = length(vP), wr = max(fwidth(r), 1e-5), inside = step(r, uR);
  float w = abs(fract((r - uTime) / uGap) - 0.5) * uGap;
  float ring = 1.0 - smoothstep(0.0, 1.5 * wr, w);
  float k = clamp(1.0 - r / uR, 0.0, 1.0);
  float fade = k * sqrt(k) * smoothstep(0.0, 4.0, r) * inside;
  gl_FragColor = vec4(clamp(uColor * ring * fade * uGain, 0.0, 16.0), ring * fade);
}`;

// Between the scene and the glow: one bad pixel (not a number, or negative) would otherwise be smeared into a dark block.
const CLEAN = { uniforms: { tDiffuse: { value: null } },
  vertexShader: /* glsl */`varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
  fragmentShader: /* glsl */`uniform sampler2D tDiffuse; varying vec2 vUv;
float fix(float x) { return x >= 0.0 ? min(x, 64.0) : 0.0; }
void main() { vec4 c = texture2D(tDiffuse, vUv); gl_FragColor = vec4(fix(c.r), fix(c.g), fix(c.b), 1.0); }` };

// A disc that lies on the relief: each vertex is lifted to the ground under it, so a beam is never drawn beneath the land.
const DRAPE_VERT = /* glsl */`
uniform sampler2D uH; uniform vec4 uWin; uniform float uVex, uLift;
varying vec2 vP; varying vec3 vPos;
void main() {
  vP = vec2(position.x, -position.z);
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vec2 uv = clamp(vec2((wp.x - uWin.x) * uWin.z, (uWin.y + wp.z) * uWin.w), 0.0, 1.0);
  wp.y = max(texture2D(uH, uv).r, 0.0) * uVex + uLift;
  vPos = wp.xyz;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;

const DISC_VERT = /* glsl */`
varying vec2 vP; varying vec3 vPos;
void main() { vP = vec2(position.x, -position.z); vPos = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

// A coverage dome: a thin shell, brighter where it is seen edge-on and along its lower edge.
const DOME_VERT = /* glsl */`
attribute float lat; varying float vLat; varying vec3 vN, vV;
void main() {
  vec4 wp = modelMatrix * vec4(position, 1.0);
  vN = normalize(position + vec3(0.0, 1e-4, 0.0)); vV = normalize(cameraPosition - wp.xyz); vLat = lat;
  gl_Position = projectionMatrix * viewMatrix * wp;
}`;
const DOME_FRAG = /* glsl */`
uniform vec3 uColor; uniform float uGain; varying float vLat; varying vec3 vN, vV;
void main() {
  float f = 1.0 - abs(dot(normalize(vN), normalize(vV)));
  float edge = 1.0 - smoothstep(0.0, 0.022, vLat);
  float band = (1.0 - smoothstep(0.0, 0.012, abs(fract(vLat * 4.0 + 0.5) - 0.5))) * 0.03;
  gl_FragColor = vec4(uColor * uGain * (0.018 + 0.20 * f * f * f + 0.85 * edge + band), 1.0);
}`;

export class World {
  constructor(canvas, labelsEl) {
    this.canvas = canvas; this.labelsEl = labelsEl; this.tags = []; this.sized = []; this.tween = null; this.clock = 0;
    const r = this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, powerPreference: 'high-performance' });
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color('#040B1C');
    this.camera = new THREE.PerspectiveCamera(30, 1, 2, 7000);
    const c = this.controls = new OrbitControls(this.camera, canvas);
    c.enableDamping = true; c.dampingFactor = 0.08; c.maxPolarAngle = 1.46; c.minDistance = 6; c.maxDistance = 1700;
    c.screenSpacePanning = false; c.zoomToCursor = true; c.rotateSpeed = 0.6;
    canvas.addEventListener('pointerdown', (ev) => { this.tween = null; this.down = { x: ev.clientX, y: ev.clientY, at: performance.now() }; });
    canvas.addEventListener('pointerup', (ev) => {                 // a click that was not a drag: let the scene say what was clicked
      const d = this.down; this.down = null;
      if (d && Math.hypot(ev.clientX - d.x, ev.clientY - d.y) >= 6) this.touched = true;       // the viewer has taken the camera: a scene leaves it alone until it is reset
      if (d && Math.hypot(ev.clientX - d.x, ev.clientY - d.y) < 6 && performance.now() - d.at < 500) { const r = canvas.getBoundingClientRect(); this.onPick?.(ev.clientX - r.left, ev.clientY - r.top); }
    });
    canvas.addEventListener('wheel', () => { this.tween = null; this.touched = true; }, { passive: true });
    const target = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(r, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.composer.addPass(new ShaderPass(CLEAN));
    this.bloom = new UnrealBloomPass(new THREE.Vector2(2, 2), 0.5, 0.45, 1.0);
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.resize();
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  // On a slow machine, give up the glow and the extra pixels rather than the frame rate.
  lighten() {
    if (this.light) return;
    this.light = true; this.bloom.enabled = false; this.renderer.setPixelRatio(1); this.composer.setPixelRatio(1);
    this.w = 0; this.resize();
  }

  resize() {
    const w = Math.max(2, this.canvas.clientWidth), h = Math.max(2, this.canvas.clientHeight);
    if (w === this.w && h === this.h) return;
    this.w = w; this.h = h;
    this.renderer.setSize(w, h, false); this.composer.setSize(w, h);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  // Load a sheet of relief with its grid and names. Several can be loaded; use(name) shows one of them.
  async loadSheet(geo, name = 'strait') {
    const bitmap = await createImageBitmap(await (await fetch(`data/${geo.terrain ?? 'terrain.png'}`)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const cv = document.createElement('canvas'); cv.width = bitmap.width; cv.height = bitmap.height;
    const g = cv.getContext('2d', { willReadFrequently: true }); g.drawImage(bitmap, 0, 0);
    const px = g.getImageData(0, 0, cv.width, cv.height).data, count = cv.width * cv.height;
    const km = new Float32Array(count), half = new Uint16Array(count);
    for (let i = 0; i < count; i++) { km[i] = (((px[4 * i] << 8) | px[4 * i + 1]) - geo.offset_m) / 1000; half[i] = THREE.DataUtils.toHalfFloat(km[i]); }
    const tex = new THREE.DataTexture(half, cv.width, cv.height, THREE.RedFormat, THREE.HalfFloatType);
    tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.needsUpdate = true;
    const win = geo.window, we = win.e1 - win.e0, hn = win.n1 - win.n0;
    const curve = geo.curve_km ?? 0, P = curve ? (e, n, h) => globe(e, n, h * VEX, curve) : at;
    const plane = new THREE.PlaneGeometry(we, hn, Math.min(Math.round(we), 640), Math.min(Math.round(hn), 640));
    plane.rotateX(-Math.PI / 2); plane.translate((win.e0 + win.e1) / 2, 0, -(win.n0 + win.n1) / 2);
    const lin = (hex, k = 1) => ({ value: hdr(hex, k) });
    const group = new THREE.Group(); group.visible = false; this.scene.add(group);
    const sheet = new THREE.Mesh(plane, new THREE.ShaderMaterial({
      vertexShader: TERRAIN_VERT, fragmentShader: TERRAIN_FRAG,
      uniforms: { uH: { value: tex }, uWin: { value: new THREE.Vector4(win.e0, win.n1, 1 / we, 1 / hn) }, uVex: { value: VEX },
        uTexel: { value: new THREE.Vector2(1 / win.w, 1 / win.h) }, uSize: { value: new THREE.Vector2(we, hn) }, uStep: { value: win.step },
        uBone: lin('#E6DFCD', 0.86), uLow: lin('#A9AD9F', 0.8), uShadow: lin('#1B3A6B'), uShelf: lin('#1A4C78'), uDeep: lin('#0C2548'),
        uAbyss: lin('#061229'), uCoast: lin('#F3EEDF'), uSar: { value: new THREE.DataTexture(new Uint8Array([0]), 1, 1, THREE.RedFormat) },
        uSarBox: { value: new THREE.Vector2(0, 0) }, uSarFront: { value: 2 }, uSarMix: { value: 0 }, uSarSolid: { value: 1 }, uSarTint: lin(HEX.sodium, 0.9),
        uRise: { value: 1 }, uCurve: { value: curve }, uFringe: { value: new THREE.DataTexture(new Uint8Array([0]), 1, 1, THREE.RedFormat) }, uFringeFront: { value: 2 }, uFringeMix: { value: 0 } } }));
    sheet.material.uniforms.uSar.value.needsUpdate = true; sheet.material.uniforms.uFringe.value.needsUpdate = true;
    sheet.frustumCulled = false; group.add(sheet);
    if (!this.table) {
      this.table = new THREE.Mesh(new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2).translate(0, -2.5, 0), new THREE.ShaderMaterial({ vertexShader: DISC_VERT, fragmentShader: TABLE_FRAG }));
      this.scene.add(this.table);
    }
    for (const set of [geo.meridians, geo.parallels]) for (const line of set) group.add(this.line(line.pts.map(([e, n]) => P(e, n, curve ? 0.3 : 0.004)), { color: HEX.bone, width: 1, opacity: curve ? 0.16 : 0.1 }));
    if (!curve) for (const m of geo.meridians) { const [e, n] = m.pts[0]; if (Math.abs(n - win.n0) < 3) this.tag(m.label ?? `${m.deg}°E`, 'deg', at(e, win.n0 - 9, 0), 'center').group = group; }
    if (!curve) for (const q of geo.parallels) { const [e, n] = q.pts[0]; if (Math.abs(e - win.e0) < 3) this.tag(q.label ?? `${q.deg}°N`, 'deg', at(win.e0 - 14, n, 0), 'center').group = group; }
    await document.fonts.load('italic 400 64px Newsreader');
    for (const lab of geo.labels) if (lab.kind === 'sea') group.add(this.waterName(lab));
    (this.sheets ??= {})[name] = { geo, heights: km, mesh: sheet, group };
    if (!this.geo) this.use(name);
  }

  use(name) {
    for (const [key, sh] of Object.entries(this.sheets)) sh.group.visible = key === name;
    const sh = this.sheets[name]; this.geo = sh.geo; this.heights = sh.heights; this.sheet = sh.mesh; this.sheetName = name;
    const wide = !!sh.geo.curve_km;                   // a sheet wrapped on the globe drops below the table, and needs a camera that can stand far back
    if (this.table) this.table.visible = !wide;
    this.controls.maxDistance = wide ? 15000 : 1700; this.camera.far = wide ? 42000 : 7000; this.camera.updateProjectionMatrix();
    for (const m of this.draped ?? []) this.drape(m);
  }

  // Point a draped material at the relief of the sheet now in use.
  drape(material) {
    const u = this.sheet.material.uniforms; material.uniforms.uH.value = u.uH.value; material.uniforms.uWin.value.copy(u.uWin.value);
  }

  // An 8-bit grey picture as a texture on the sheet's own grid (row 0 at the north edge), and as a bitmap for the panel.
  async gray(url, nearest = false) {
    const bitmap = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const cv = document.createElement('canvas'); cv.width = bitmap.width; cv.height = bitmap.height;
    const g = cv.getContext('2d', { willReadFrequently: true }); g.drawImage(bitmap, 0, 0);
    const px = g.getImageData(0, 0, cv.width, cv.height).data, red = new Uint8Array(cv.width * cv.height);
    for (let i = 0; i < red.length; i++) red[i] = px[4 * i];
    const tex = new THREE.DataTexture(red, cv.width, cv.height, THREE.RedFormat, THREE.UnsignedByteType);
    tex.minFilter = tex.magFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter; tex.needsUpdate = true;   // a phase must not be blended across its wrap
    return { tex, canvas: cv };
  }

  // Lay a picture over the sheet between two eastings, shown south of the line at northing 'front'. A radar image replaces the
  // chart there; with a tint colour the picture only tints it (a footprint). Call with no picture to remove it.
  radar(tex, e0 = 0, e1 = 0, front = 0, tint = null) {
    const u = this.sheet.material.uniforms, w = this.geo.window;
    u.uSarMix.value = tex ? 1 : 0; if (!tex) return;
    u.uSarSolid.value = tint ? 0 : 1; if (tint) u.uSarTint.value.copy(hdr(tint, 0.9));
    u.uSar.value = tex; u.uSarBox.value.set((e0 - w.e0) / (w.e1 - w.e0), (e1 - w.e0) / (w.e1 - w.e0)); u.uSarFront.value = (w.n1 - front) / (w.n1 - w.n0);
  }

  // Fringes over the picture's swath, south of 'front': a phase picture (0 where there is none). Call with no picture to remove them.
  fringes(tex, front = 0) {
    const u = this.sheet.material.uniforms, w = this.geo.window;
    u.uFringeMix.value = tex ? 1 : 0; if (!tex) return;
    u.uFringe.value = tex; u.uFringeFront.value = (w.n1 - front) / (w.n1 - w.n0);
  }

  rise(x) { this.sheet.material.uniforms.uRise.value = x; }   // 0 lays the relief flat, 1 stands it up

  heightAt(e, n) {                                   // land height in km at a point, 0 at sea
    const w = this.geo.window, x = clamp((e - w.e0) / w.step - 0.5, 0, w.w - 1.001), y = clamp((w.n1 - n) / w.step - 0.5, 0, w.h - 1.001);
    const i = Math.floor(x), j = Math.floor(y), fx = x - i, fy = y - j, H = this.heights, k = j * w.w + i;
    return Math.max(0, H[k] * (1 - fx) * (1 - fy) + H[k + 1] * fx * (1 - fy) + H[k + w.w] * (1 - fx) * fy + H[k + w.w + 1] * fx * fy);
  }

  waterName({ text, e, n, rot, size }) {
    const cv = document.createElement('canvas'), g = cv.getContext('2d'), px = 96, font = `italic 400 ${px}px Newsreader, Georgia, serif`;
    g.font = font; g.letterSpacing = '0.32em';
    const wide = Math.ceil(g.measureText(text).width) + 40;
    cv.width = wide; cv.height = px * 1.5;
    g.font = font; g.letterSpacing = '0.32em'; g.fillStyle = '#EAE3D2'; g.textBaseline = 'middle'; g.fillText(text, 20, cv.height / 2);
    const tex = new THREE.CanvasTexture(cv); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 8;
    const tall = 15 * size, mesh = new THREE.Mesh(new THREE.PlaneGeometry(tall * cv.width / cv.height, tall).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.34, depthWrite: false, ...LIFT }));
    mesh.position.copy(at(e, n, 0.006)); mesh.rotation.y = THREE.MathUtils.degToRad(rot);
    return mesh;
  }

  // ------------------------------------------------------------------------------------------- kit
  line(points, { color = HEX.ice, width = 2, opacity = 1, dashed = false, dash = 3, gap = 2, gain = 1, closed = false, depthTest = true } = {}) {
    const flat = []; for (const p of points) flat.push(p.x, p.y, p.z);
    if (closed && points.length) flat.push(points[0].x, points[0].y, points[0].z);
    const mat = new LineMaterial({ color: hdr(color, gain), linewidth: width, transparent: true, opacity, dashed, dashSize: dash, gapSize: gap,
      depthWrite: false, depthTest, polygonOffset: true, polygonOffsetFactor: 0, polygonOffsetUnits: -8 });
    const l = new Line2(new LineGeometry().setPositions(flat.length ? flat : [0, 0, 0, 0, 0, 0]), mat);
    if (dashed) l.computeLineDistances();
    l.frustumCulled = false; l.userData.gain = gain; l.userData.hex = color;
    return l;
  }

  setLine(l, points) {
    const flat = []; for (const p of points) flat.push(p.x, p.y, p.z);
    l.geometry.dispose(); l.geometry = new LineGeometry().setPositions(flat.length >= 6 ? flat : [0, 0, 0, 0, 0, 0]);
    if (l.material.dashed) l.computeLineDistances();
  }

  // A circle on the ground. It follows the relief of the sheet in use and is drawn over it, so it does not vanish under high ground.
  ring(e, n, r, opts = {}, seg = Math.round(clamp(r * 2.4, 96, 240))) {
    const pts = [];
    for (let i = 0; i < seg; i++) { const a = i / seg * Math.PI * 2, x = e + r * Math.sin(a), y = n + r * Math.cos(a); pts.push(at(x, y, this.heightAt(x, y) + (opts.h ?? 0.012))); }
    return this.line(pts, { closed: true, depthTest: false, ...opts });
  }

  // A disc of light on the ground (a radar's sweep, an emitter's ripple). It is draped over the relief of the sheet in use and
  // drawn over it: a flat disc at sea level would pass under any land it crossed.
  disc(e, n, r, fragmentShader, uniforms, h = 0.008) {
    const seg = Math.round(clamp(2 * r / 2.5, 12, 160));
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2 * r, 2 * r, seg, seg).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
      vertexShader: DRAPE_VERT, fragmentShader, transparent: true, depthWrite: false, depthTest: false, blending: THREE.AdditiveBlending,
      uniforms: { ...uniforms, uH: { value: null }, uWin: { value: new THREE.Vector4() }, uVex: { value: VEX }, uLift: { value: h * VEX + 0.03 } } }));
    mesh.position.copy(at(e, n, 0)); mesh.renderOrder = 2; mesh.frustumCulled = false;
    (this.draped ??= []).push(mesh.material); if (this.sheet) this.drape(mesh.material);
    return mesh;
  }

  // A coverage dome at (e, n). shape(r, floors, notch) sets it: r is the reach in km; floors, if given, is the lowest height the radar sees
  // on circles of range along compass bearings ({ rings_km, km }), and lifts the dome's lower edge; notch ({ deg, r, width }) pulls the reach in
  // around one bearing. The dome is as tall as it is wide on the chart, which stretches heights by VEX: its top is at r / VEX km.
  dome(e, n, { color = HEX.magenta, gain = 1, bearings = 144, bands = 14 } = {}) {
    const row = bands + 1, pos = new Float32Array((bearings + 1) * row * 3), lat = new Float32Array((bearings + 1) * row), idx = [];
    for (let i = 0; i <= bearings; i++) for (let j = 0; j <= bands; j++) lat[i * row + j] = j / bands;
    for (let i = 0; i < bearings; i++) for (let j = 0; j < bands; j++) { const a = i * row + j, b = a + row; idx.push(a, b, a + 1, b, b + 1, a + 1); }
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setAttribute('lat', new THREE.BufferAttribute(lat, 1)); geo.setIndex(idx);
    const mesh = new THREE.Mesh(geo, new THREE.ShaderMaterial({ vertexShader: DOME_VERT, fragmentShader: DOME_FRAG, transparent: true, depthWrite: false, side: THREE.DoubleSide,
      blending: THREE.AdditiveBlending, uniforms: { uColor: { value: hdr(color) }, uGain: { value: gain } } }));
    mesh.position.copy(at(e, n, 0)); mesh.frustumCulled = false; mesh.renderOrder = 2;
    let last = '';
    mesh.shape = (r, floors = null, notch = null) => {
      const key = `${r.toFixed(1)}|${notch ? `${notch.deg.toFixed(1)}|${notch.r.toFixed(1)}` : ''}`; if (key === last) return; last = key;
      const F = floors?.km, rings = floors?.rings_km;
      for (let i = 0; i <= bearings; i++) {
        const deg = (i % bearings) * 360 / bearings, az = deg * Math.PI / 180;
        let R = r, floor = 0;
        if (notch) { const off = ((deg - notch.deg + 540) % 360) - 180; R = r - (r - Math.min(r, notch.r)) * Math.exp(-((off / notch.width) ** 2)); }
        if (F) {
          const fb = deg / 360 * F.length, b0 = Math.floor(fb) % F.length, b1 = (b0 + 1) % F.length, tb = fb - Math.floor(fb);
          let q = rings.findIndex((x) => x >= R); if (q < 0) q = rings.length - 1;
          const r0 = q ? rings[q - 1] : 0, tr = clamp((R - r0) / (rings[q] - r0), 0, 1), val = (b) => lerp(q ? F[b][q - 1] : 0, F[b][q], tr);
          floor = lerp(val(b0), val(b1), tb);
        }
        const phi0 = Math.asin(Math.min(0.92, floor * VEX / Math.max(R, 1e-3)));
        for (let j = 0; j <= bands; j++) {
          const phi = phi0 + (Math.PI / 2 - phi0) * (j / bands), c = Math.cos(phi) * R, k = (i * row + j) * 3;
          pos[k] = c * Math.sin(az); pos[k + 1] = Math.sin(phi) * R; pos[k + 2] = -c * Math.cos(az);
        }
      }
      geo.attributes.position.needsUpdate = true;
    };
    return mesh;
  }

  sweep(e, n, r, { color = HEX.magenta, beamwidthDeg = 2, glow = 0.3, gain = 2.4, ring = 10 } = {}) {
    return this.disc(e, n, r, SWEEP_FRAG, { uR: { value: r }, uAz: { value: 0 }, uBw: { value: Math.max(beamwidthDeg, 1.1) * Math.PI / 180 * 0.6 },
      uGlow: { value: glow }, uStare: { value: 0 }, uStrobe: { value: 0 }, uStrobeAz: { value: 0 }, uBurn: { value: 0 }, uGain: { value: gain },
      uTime: { value: 0 }, uRing: { value: ring }, uColor: { value: hdr(color) }, uNoise: { value: hdr(HEX.sodium) } });
  }

  ripple(e, n, r, { color = HEX.magenta, gap = 16, gain = 0.5 } = {}) {
    return this.disc(e, n, r, RIPPLE_FRAG, { uR: { value: r }, uTime: { value: 0 }, uGap: { value: gap }, uGain: { value: gain }, uColor: { value: hdr(color) } }, 0.005);
  }

  // A marker that keeps its size on screen: 'aircraft' (an arrowhead), 'ship' (a hull), 'site' (a diamond), 'van' (a vehicle from above), 'stealth' (a flying wing), 'fighter' (swept wings, tailplanes), 'missile' (a dart), 'lost' (a cross), 'sat' (a body with two panels), 'fix' (a ring).
  marker(kind, color, px = 15, gain = 1.15) {
    const shapes = { aircraft: [[0, -1.7], [0.95, 1.1], [0, 0.55], [-0.95, 1.1]],
      fighter: [[0, -1.9], [0.16, -1.2], [0.22, -0.55], [0.5, -0.15], [1.45, 0.42], [1.45, 0.62], [0.42, 0.62], [0.3, 0.82], [0.85, 1.22], [0.85, 1.42], [0.22, 1.35], [0.14, 1.62], [-0.14, 1.62], [-0.22, 1.35], [-0.85, 1.42], [-0.85, 1.22], [-0.3, 0.82], [-0.42, 0.62], [-1.45, 0.62], [-1.45, 0.42], [-0.5, -0.15], [-0.22, -0.55], [-0.16, -1.2]],
      stealth: [[0, -1.25], [1.75, 0.5], [1.5, 0.85], [0.95, 0.3], [0.5, 0.8], [0, 0.3], [-0.5, 0.8], [-0.95, 0.3], [-1.5, 0.85], [-1.75, 0.5]], ship: [[0, -1.5], [0.55, -0.5], [0.55, 1.2], [-0.55, 1.2], [-0.55, -0.5]],
      site: [[0, -1], [1, 0], [0, 1], [-1, 0]], van: [[-0.5, -1.15], [0.5, -1.15], [0.6, -0.75], [0.6, 1.15], [-0.6, 1.15], [-0.6, -0.75]], missile: [[0, -1.9], [0.36, 0.5], [0.36, 1.2], [-0.36, 1.2], [-0.36, 0.5]],
      lost: [[-0.2, -1], [0.2, -1], [0.2, -0.2], [1, -0.2], [1, 0.2], [0.2, 0.2], [0.2, 1], [-0.2, 1], [-0.2, 0.2], [-1, 0.2], [-1, -0.2], [-0.2, -0.2]],
      sat: [[-0.32, -0.5], [0.32, -0.5], [0.32, -0.16], [1.7, -0.16], [1.7, 0.16], [0.32, 0.16], [0.32, 0.5], [-0.32, 0.5], [-0.32, 0.16], [-1.7, 0.16], [-1.7, -0.16], [-0.32, -0.16]] };
    const geom = kind === 'fix' ? new THREE.RingGeometry(0.74, 1, 44) : new THREE.ShapeGeometry(new THREE.Shape(shapes[kind].map(([x, z]) => new THREE.Vector2(x, -z))));
    const mesh = new THREE.Mesh(geom.rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: hdr(color, gain), side: THREE.DoubleSide, depthTest: false, transparent: true }));
    mesh.renderOrder = 6; this.sized.push({ obj: mesh, px });
    return mesh;
  }

  tag(html, cls = '', pos = new THREE.Vector3(), anchor = 'left') {
    const el = document.createElement('div'); el.className = `tag ${cls}`; el.innerHTML = html; this.labelsEl.appendChild(el);
    const tag = { el, pos: pos.clone(), anchor, show: true, group: null, dx: 0, dy: 0, set(h) { if (h !== this.html) { this.html = h; el.innerHTML = h; } } };
    tag.html = html; this.tags.push(tag);
    return tag;
  }

  // Where a point of the scene falls on the canvas, in CSS pixels; null when it is behind the camera.
  screen(p) { _v.copy(p).project(this.camera); return _v.z < 1 ? [(_v.x * 0.5 + 0.5) * this.w, (-_v.y * 0.5 + 0.5) * this.h] : null; }

  // ------------------------------------------------------------------------------------------- camera
  // A view was composed for a wide window. On a narrow one the camera backs away along its line of sight so the same width stays in frame.
  fit(v) {
    const target = new THREE.Vector3(...v.target), k = clamp(1.6 / (this.w / this.h), 1, 2.4);
    return { pos: new THREE.Vector3(...v.pos).sub(target).multiplyScalar(k).add(target), target };
  }

  view(v, seconds = 0) {
    const to = this.fit(v); this.touched = false;
    if (!seconds) { this.camera.position.copy(to.pos); this.controls.target.copy(to.target); this.tween = null; this.controls.update(); return; }
    this.tween = { from: { pos: this.camera.position.clone(), target: this.controls.target.clone() }, to, t: 0, seconds };
  }

  frame(dt) {
    this.clock += dt;
    if (!this.manual && dt > 0) { this.slow = 0.96 * (this.slow ?? dt) + 0.04 * dt; if (this.clock > 4 && this.slow > 0.034) this.lighten(); }
    if (this.tween) {
      const tw = this.tween; tw.t = Math.min(1, tw.t + dt / tw.seconds);
      const k = tw.ease === 'linear' ? tw.t : smooth(tw.t);
      this.camera.position.lerpVectors(tw.from.pos, tw.to.pos, k); this.controls.target.lerpVectors(tw.from.target, tw.to.target, k);
      if (tw.t >= 1) this.tween = null;
    }
    this.controls.update();
    const near = clamp(0.02 * this.camera.position.distanceTo(this.controls.target), 0.5, 30);
    if (Math.abs(near - this.camera.near) > 0.05 * this.camera.near) { this.camera.near = near; this.camera.updateProjectionMatrix(); }
    const perPx = 2 * Math.tan(THREE.MathUtils.degToRad(this.camera.fov / 2)) / this.h;
    for (const s of this.sized) if (s.obj.visible) s.obj.scale.setScalar(Math.max(0.02, s.obj.getWorldPosition(_v).distanceTo(this.camera.position) * perPx * s.px));
    this.composer.render();
    for (const t of this.tags) {
      const on = t.show && (!t.group || t.group.visible);
      if (on) { _v.copy(t.pos).project(this.camera); }
      const seen = on && _v.z < 1 && Math.abs(_v.x) < 1.05 && Math.abs(_v.y) < 1.05;
      if (seen !== t.seen) { t.el.style.display = seen ? '' : 'none'; t.seen = seen; }
      if (seen) {
        const x = (_v.x * 0.5 + 0.5) * this.w, y = (-_v.y * 0.5 + 0.5) * this.h;
        t.el.style.transform = t.anchor === 'center' ? `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px) translate(-50%, -50%)`
          : t.anchor === 'right' ? `translate(${(x - 12 + t.dx).toFixed(1)}px, ${(y - 9 + t.dy).toFixed(1)}px) translate(-100%, 0)`
          : `translate(${(x + 12 + t.dx).toFixed(1)}px, ${(y - 9 + t.dy).toFixed(1)}px)`;
      }
    }
  }
}
const _v = new THREE.Vector3();
