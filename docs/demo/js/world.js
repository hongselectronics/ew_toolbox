// The chart: renderer, camera, the relief sheet, graticule, water names, and the small kit the scenes draw with.
// Scene units are kilometres: x is east, z is south (north is -z), y is up. Heights are stretched by VEX.
import * as THREE from 'three';
import { OrbitControls } from '../vendor/jsm/controls/OrbitControls.js';
import { EffectComposer } from '../vendor/jsm/postprocessing/EffectComposer.js';
import { RenderPass } from '../vendor/jsm/postprocessing/RenderPass.js';
import { UnrealBloomPass } from '../vendor/jsm/postprocessing/UnrealBloomPass.js';
import { OutputPass } from '../vendor/jsm/postprocessing/OutputPass.js';
import { Line2 } from '../vendor/jsm/lines/Line2.js';
import { LineGeometry } from '../vendor/jsm/lines/LineGeometry.js';
import { LineMaterial } from '../vendor/jsm/lines/LineMaterial.js';

export const VEX = 5;                       // vertical exaggeration of land and of flight levels
export const HEX = { abyss: '#06122A', deep: '#0B1F3F', shelf: '#1B4F7C', bone: '#EAE3D2', magenta: '#FF3D9E', sodium: '#FFC53A', ice: '#BDEFFF' };
export const hdr = (hex, gain = 1) => new THREE.Color(hex).multiplyScalar(gain);
export const at = (e, n, hKm = 0) => new THREE.Vector3(e, hKm * VEX, -n);
export const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * x * (x * (x * 6 - 15) + 10); };
export const lerp = (a, b, t) => a + (b - a) * t;
export const clamp = (x, a, b) => Math.min(b, Math.max(a, x));

const TERRAIN_VERT = /* glsl */`
uniform sampler2D uH; uniform vec4 uWin; uniform float uVex;
varying vec2 vUv;
void main() {
  vec3 p = position;
  vUv = vec2((p.x - uWin.x) * uWin.z, (uWin.y + p.z) * uWin.w);
  p.y = max(texture2D(uH, vUv).r, 0.0) * uVex;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;

const TERRAIN_FRAG = /* glsl */`
uniform sampler2D uH; uniform vec2 uTexel; uniform vec2 uSize; uniform float uStep;
uniform vec3 uBone, uLow, uShadow, uShelf, uDeep, uAbyss, uCoast;
varying vec2 vUv;
float land(vec2 uv) { return max(texture2D(uH, uv).r, 0.0); }
float aa(float x) { return max(fwidth(x), 1e-5); }          // never zero: smoothstep with equal edges is undefined, and flat sea floor has no slope
float isobath(float d, float level) { return 1.0 - smoothstep(0.0, 1.3 * aa(d), abs(d - level)); }
void main() {
  vec2 toEdge = min(vUv, 1.0 - vUv) * uSize;
  float edge = min(toEdge.x, toEdge.y);
  float h = texture2D(uH, vUv).r;
  vec3 col;
  if (h > 0.0) {
    float de = (land(vUv + vec2(uTexel.x, 0.0)) - land(vUv - vec2(uTexel.x, 0.0))) / (2.0 * uStep);
    float dn = (land(vUv - vec2(0.0, uTexel.y)) - land(vUv + vec2(0.0, uTexel.y))) / (2.0 * uStep);
    vec3 n = normalize(vec3(-3.2 * de, 1.0, 3.2 * dn));
    float lit = max(dot(n, normalize(vec3(-0.62, 0.52, -0.58))), 0.0);
    float sky = 0.5 + 0.5 * n.y;
    vec3 albedo = mix(uLow, uBone, smoothstep(0.0, 0.9, h));
    col = albedo * (0.16 + 0.22 * sky + 0.74 * lit) + uShadow * (1.0 - lit) * 0.10;
    float c = abs(fract(h / 0.5 - 0.5) - 0.5) / aa(h / 0.5);
    col *= 1.0 - 0.16 * (1.0 - smoothstep(0.0, 1.0, c)) * smoothstep(0.25, 0.5, h);
  } else {
    float d = -h;
    col = mix(uShelf, uDeep, smoothstep(0.0, 0.16, d));
    col = mix(col, uAbyss, smoothstep(0.16, 3.2, d));
    float iso = max(max(isobath(d, 0.05), isobath(d, 0.2)), max(max(isobath(d, 1.0), isobath(d, 2.0)), max(isobath(d, 3.0), max(isobath(d, 4.0), isobath(d, 5.0)))));
    col += iso * vec3(0.045, 0.085, 0.13);
  }
  float coast = (1.0 - smoothstep(0.0, 1.4 * aa(h), abs(h))) * step(abs(h), 0.03);
  col = mix(col, uCoast, 0.5 * coast);
  float line = 1.0 - smoothstep(0.55, 0.95, edge);
  line = max(line, (1.0 - smoothstep(0.0, 0.25, abs(edge - 6.0))) * 0.55);
  col = mix(col, uBone * 0.72, line);
  gl_FragColor = vec4(col, 1.0);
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
  float r = length(vP);
  if (r > uR) discard;
  float az = atan(vP.x, vP.y);
  float behind = mod(uAz - az, TAU);
  float off = min(behind, TAU - behind);
  float core = exp(-pow(off / uBw, 2.0));
  float glow = uGlow * exp(-behind / 0.9) * (1.0 - uStare);
  float reach = smoothstep(uR, uR * 0.93, r) * smoothstep(0.0, uR * 0.03, r);
  float fall = mix(1.0, 0.42, r / uR);
  float beam = (core * mix(1.0, 1.9, uStare) + glow) * reach * fall;
  float rim = (1.0 - smoothstep(0.0, 1.6 * fwidth(r), abs(r - uR * 0.985))) * 0.34;
  float rings = (1.0 - smoothstep(0.0, 1.4 * fwidth(r), abs(mod(r + uRing * 0.5, uRing) - uRing * 0.5))) * 0.07 * step(r, uR * 0.97);
  vec3 col = uColor * (beam * uGain + rim + rings);
  float soff = mod(uStrobeAz - az + TAU * 0.5, TAU) - TAU * 0.5;
  float flick = 0.7 + 0.3 * sin(uTime * 23.0 - r * 1.3) * sin(uTime * 7.3 + r * 0.31);
  col += uNoise * uStrobe * exp(-pow(soff / 0.022, 2.0)) * reach * flick * 1.15;
  float dash = step(0.5, fract(az / TAU * 36.0));
  col += uNoise * step(0.001, uBurn) * dash * (1.0 - smoothstep(0.0, 1.8 * fwidth(r), abs(r - uBurn))) * 0.7;
  float a = clamp(max(max(col.r, col.g), col.b), 0.0, 1.0);
  gl_FragColor = vec4(col, a);
}`;

const RIPPLE_FRAG = /* glsl */`
uniform float uR, uTime, uGap, uGain; uniform vec3 uColor;
varying vec2 vP;
void main() {
  float r = length(vP);
  if (r > uR) discard;
  float w = abs(fract((r - uTime) / uGap) - 0.5) * uGap;
  float ring = 1.0 - smoothstep(0.0, 1.5 * fwidth(r), w - 0.0);
  float fade = pow(1.0 - r / uR, 1.6) * smoothstep(0.0, 4.0, r);
  gl_FragColor = vec4(uColor * ring * fade * uGain, ring * fade);
}`;

const DISC_VERT = /* glsl */`
varying vec2 vP; varying vec3 vPos;
void main() { vP = vec2(position.x, -position.z); vPos = (modelMatrix * vec4(position, 1.0)).xyz;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;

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
    canvas.addEventListener('pointerdown', () => { this.tween = null; });
    canvas.addEventListener('wheel', () => { this.tween = null; }, { passive: true });
    const target = new THREE.WebGLRenderTarget(2, 2, { type: THREE.HalfFloatType, samples: 4 });
    this.composer = new EffectComposer(r, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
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

  async loadSheet(geo) {
    this.geo = geo;
    const bitmap = await createImageBitmap(await (await fetch('data/terrain.png')).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const cv = document.createElement('canvas'); cv.width = bitmap.width; cv.height = bitmap.height;
    const g = cv.getContext('2d', { willReadFrequently: true }); g.drawImage(bitmap, 0, 0);
    const px = g.getImageData(0, 0, cv.width, cv.height).data, count = cv.width * cv.height;
    const km = this.heights = new Float32Array(count), half = new Uint16Array(count);
    for (let i = 0; i < count; i++) { km[i] = (((px[4 * i] << 8) | px[4 * i + 1]) - geo.offset_m) / 1000; half[i] = THREE.DataUtils.toHalfFloat(km[i]); }
    const tex = new THREE.DataTexture(half, cv.width, cv.height, THREE.RedFormat, THREE.HalfFloatType);
    tex.minFilter = tex.magFilter = THREE.LinearFilter; tex.needsUpdate = true;
    const win = geo.window, we = win.e1 - win.e0, hn = win.n1 - win.n0;
    const plane = new THREE.PlaneGeometry(we, hn, Math.round(we), Math.round(hn));
    plane.rotateX(-Math.PI / 2); plane.translate((win.e0 + win.e1) / 2, 0, -(win.n0 + win.n1) / 2);
    const lin = (hex, k = 1) => ({ value: hdr(hex, k) });
    const sheet = new THREE.Mesh(plane, new THREE.ShaderMaterial({
      vertexShader: TERRAIN_VERT, fragmentShader: TERRAIN_FRAG, polygonOffset: true, polygonOffsetFactor: 2, polygonOffsetUnits: 2,
      uniforms: { uH: { value: tex }, uWin: { value: new THREE.Vector4(win.e0, win.n1, 1 / we, 1 / hn) }, uVex: { value: VEX },
        uTexel: { value: new THREE.Vector2(1 / win.w, 1 / win.h) }, uSize: { value: new THREE.Vector2(we, hn) }, uStep: { value: win.step },
        uBone: lin('#E6DFCD', 0.86), uLow: lin('#A9AD9F', 0.8), uShadow: lin('#1B3A6B'), uShelf: lin('#1A4C78'), uDeep: lin('#0C2548'),
        uAbyss: lin('#061229'), uCoast: lin('#F3EEDF') } }));
    sheet.frustumCulled = false; this.scene.add(sheet);
    const table = new THREE.Mesh(new THREE.PlaneGeometry(9000, 9000).rotateX(-Math.PI / 2).translate(0, -0.6, 0),
      new THREE.ShaderMaterial({ vertexShader: DISC_VERT, fragmentShader: TABLE_FRAG }));
    this.scene.add(table);
    for (const set of [geo.meridians, geo.parallels]) for (const g of set) {
      this.scene.add(this.line(g.pts.map(([e, n]) => at(e, n, 0.004)), { color: HEX.bone, width: 1, opacity: 0.1 }));
    }
    for (const m of geo.meridians) { const [e, n] = m.pts[0]; if (Math.abs(n - win.n0) < 3) this.tag(`${m.deg}°E`, 'deg', at(e, win.n0 - 9, 0), 'center'); }
    for (const p of geo.parallels) { const [e, n] = p.pts[0]; if (Math.abs(e - win.e0) < 3) this.tag(`${p.deg}°N`, 'deg', at(win.e0 - 12, n, 0), 'center'); }
    await document.fonts.load('italic 400 64px Newsreader');
    for (const lab of geo.labels) if (lab.kind === 'sea') this.scene.add(this.waterName(lab));
  }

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
      new THREE.MeshBasicMaterial({ map: tex, transparent: true, opacity: 0.34, depthWrite: false }));
    mesh.position.copy(at(e, n, 0.006)); mesh.rotation.y = THREE.MathUtils.degToRad(rot);
    return mesh;
  }

  // ------------------------------------------------------------------------------------------- kit
  line(points, { color = HEX.ice, width = 2, opacity = 1, dashed = false, dash = 3, gap = 2, gain = 1, closed = false } = {}) {
    const flat = []; for (const p of points) flat.push(p.x, p.y, p.z);
    if (closed && points.length) flat.push(points[0].x, points[0].y, points[0].z);
    const mat = new LineMaterial({ color: hdr(color, gain), linewidth: width, transparent: true, opacity, dashed, dashSize: dash, gapSize: gap,
      depthWrite: false });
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

  ring(e, n, r, opts = {}, seg = 96) {
    const pts = []; for (let i = 0; i < seg; i++) { const a = i / seg * Math.PI * 2; pts.push(at(e + r * Math.sin(a), n + r * Math.cos(a), opts.h ?? 0.012)); }
    return this.line(pts, { closed: true, ...opts });
  }

  disc(e, n, r, fragmentShader, uniforms, h = 0.008) {
    const mesh = new THREE.Mesh(new THREE.PlaneGeometry(2 * r, 2 * r).rotateX(-Math.PI / 2), new THREE.ShaderMaterial({
      vertexShader: DISC_VERT, fragmentShader, uniforms, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending }));
    mesh.position.copy(at(e, n, h)); mesh.renderOrder = 2;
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

  // A marker that keeps its size on screen: 'aircraft' (an arrowhead), 'ship' (a hull), 'site' (a diamond), 'fix' (a ring).
  marker(kind, color, px = 15, gain = 1.15) {
    const shapes = { aircraft: [[0, -1.7], [0.95, 1.1], [0, 0.55], [-0.95, 1.1]], ship: [[0, -1.5], [0.55, -0.5], [0.55, 1.2], [-0.55, 1.2], [-0.55, -0.5]],
      site: [[0, -1], [1, 0], [0, 1], [-1, 0]] };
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

  // ------------------------------------------------------------------------------------------- camera
  view(v, seconds = 0) {
    const to = { pos: new THREE.Vector3(...v.pos), target: new THREE.Vector3(...v.target) };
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
          : `translate(${(x + 12 + t.dx).toFixed(1)}px, ${(y - 9 + t.dy).toFixed(1)}px)`;
      }
    }
  }
}
const _v = new THREE.Vector3();
