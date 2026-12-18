// Boot: load the chart and the three scenes, then run the clock, the timeline, the instrument panel and the film.
import { World, lerp, smooth } from './world.js';
import { Hunt, Scan, Run } from './scenes.js';

const $ = (id) => document.getElementById(id);
const world = new World($('scene'), $('labels'));
world.manual = location.hash === '#still';
const scope = $('scope'), ink = scope.getContext('2d');
const state = { scenes: {}, now: null, t: 0, playing: true, speed: 1, wall: 0, film: null, uiAt: 0, drag: false };
const WIDE = { pos: [-250, 360, 520], target: [14, 0, -8] };
const clockText = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

// The film: one pass through the three scenes. Times are seconds within each scene; cameras glide from 'a' to 'b'.
const FILM = [
  { scene: 'run', from: 0, to: 0, seconds: 5.5, a: { pos: [-330, 430, 640], target: [10, 0, -10] }, b: { pos: [-262, 345, 520], target: [14, 0, -8] },
    caption: ['Electronic warfare, worked out and drawn on a real chart.', 'Three scenes from ew_toolbox, an open-source Python package. The map is real. Every ship, radar, receiver and aircraft on it is invented.'] },
  { scene: 'hunt', from: 0, to: 62, seconds: 9, a: { pos: [-52, 205, 232], target: [10, 0, -10] }, b: { pos: [-32, 156, 176], target: [6, 0, -14] } },
  { scene: 'hunt', from: 62, to: 118, seconds: 8, a: { pos: [-32, 156, 176], target: [6, 0, -14] }, b: { pos: [-10, 60, 44], target: [5, 0, -20] } },
  { scene: 'scan', from: 0, to: 6, seconds: 6, a: { pos: [-20, 160, 215], target: [92, 0, -34] }, b: { pos: [6, 134, 176], target: [92, 0, -36] } },
  { scene: 'scan', from: 6, to: 20, seconds: 11, a: { pos: [6, 134, 176], target: [92, 0, -36] }, b: { pos: [66, 106, 112], target: [94, 0, -42] } },
  { scene: 'run', from: 160, to: 380, seconds: 10, a: { pos: [-290, 120, 250], target: [-100, 0, 100] }, b: { pos: [-215, 92, 156], target: [-82, 0, 72] } },
  { scene: 'run', from: 760, to: 990, seconds: 11, a: { pos: [-150, 110, 120], target: [0, 0, -20] }, b: { pos: [-74, 96, 84], target: [14, 0, -40] } },
  { scene: 'run', from: 1560, to: 1698, seconds: 7, a: { pos: [-60, 250, 290], target: [40, 0, -70] }, b: { pos: [-200, 320, 440], target: [18, 0, -20] } },
  { scene: 'run', from: 1698, to: 1698, seconds: 4.5, a: { pos: [-200, 320, 440], target: [18, 0, -20] }, b: { pos: [-250, 360, 520], target: [14, 0, -8] },
    caption: ['ew_toolbox', 'Open source, in Python. Every number in this film was computed by the package from a fixed seed. github.com/hongselectronics/ew_toolbox'] },
];

function go(id, keepView = false) {
  if (!state.scenes[id]) return;
  for (const s of Object.values(state.scenes)) s.show(false);
  const s = state.now = state.scenes[id]; s.show(true);
  state.t = 0; state.playing = true; state.speed = s.speed;
  document.querySelectorAll('#tabs a').forEach((a) => (a.dataset.chapter === id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  $('speed').innerHTML = s.speeds.map((v) => `<option value="${v}"${v === s.speed ? ' selected' : ''}>${v} ×</option>`).join('');
  $('ticks').innerHTML = s.ticks().map((k) => `<i class="${k.cls}" style="left:${(k.t / s.duration * 100).toFixed(2)}%"></i>`).join('');
  s.extra($('extra'), () => { state.uiAt = 0; });
  if (!keepView) world.view(s.home, state.seen ? 1.6 : 0);
  state.seen = true; state.uiAt = 0; state.caption = '';
}

function ui(force) {
  const s = state.now, t = state.t;
  const frac = s.duration ? t / s.duration : 0;
  $('fill').style.width = $('knob').style.left = `${(frac * 100).toFixed(2)}%`;
  if (!force && state.wall < state.uiAt) return;
  state.uiAt = state.wall + 0.12;
  $('clock').textContent = `${clockText(t)} / ${clockText(s.duration)}`;
  $('track').setAttribute('aria-valuenow', Math.round(frac * 100));
  $('play').textContent = state.playing ? 'Pause' : (t >= s.duration ? 'Replay' : 'Play'); $('play').setAttribute('aria-label', $('play').textContent);
  const cap = state.film?.shot.caption ?? s.caption(t), key = cap.join('|');
  if (key !== state.caption) { state.caption = key; $('caption-title').textContent = cap[0]; $('caption-body').innerHTML = cap[1]; }
  if ($('panel-title').textContent !== s.title) $('panel-title').textContent = s.title;
  const note = s.note(t); if ($('scope-note').textContent !== note) $('scope-note').textContent = note;
  const rows = s.readout(t).map(([k, v, c]) => `<dt>${k}</dt><dd class="${c ?? ''}">${v}</dd>`).join('');
  if (rows !== state.rows) { state.rows = rows; $('readout').innerHTML = rows; }
}

function setHash(id) { try { history.replaceState(null, '', `#${id}`); } catch { /* a sandboxed frame may refuse: the page works without it */ } }

function startFilm() {
  state.film = { i: -1, at: 0, shot: null }; document.body.classList.add('film'); nextShot();
  if (location.hash !== '#film') setHash('film');
}
function stopFilm() {
  if (!state.film) return;
  const id = state.now.id; state.film = null; document.body.classList.remove('film'); world.tween = null;
  setHash(id); go(id);
}
function nextShot() {
  const f = state.film; f.i += 1; f.at = 0;
  if (f.i >= FILM.length) { f.i = 0; }
  const shot = f.shot = FILM[f.i];
  if (state.now?.id !== shot.scene) go(shot.scene, true);
  state.playing = true; state.caption = '';
  if (shot.scene === 'scan') state.now.pick = 0;
  world.view(shot.a); world.tween = { from: { pos: world.camera.position.clone(), target: world.controls.target.clone() },
    to: { pos: { x: shot.b.pos[0], y: shot.b.pos[1], z: shot.b.pos[2] }, target: { x: shot.b.target[0], y: shot.b.target[1], z: shot.b.target[2] } }, t: 0, seconds: shot.seconds, ease: 'linear' };
}

function advance(dt) {
  state.wall += dt;
  const s = state.now;
  if (state.film) {
    const f = state.film; f.at += dt;
    state.t = lerp(f.shot.from, f.shot.to, Math.min(1, f.at / f.shot.seconds));
    if (f.at >= f.shot.seconds) nextShot();
  } else if (state.playing && !state.drag) {
    state.t += dt * state.speed;
    if (state.t >= s.duration) { if (s.loop) state.t %= s.duration; else { state.t = s.duration; state.playing = false; state.uiAt = 0; } }
  }
  state.now.update(state.t, state.wall);
  ui(false);
  state.now.draw(ink, scope.width, state.t);
  world.frame(dt);
}

function wire() {
  $('play').addEventListener('click', () => { if (state.t >= state.now.duration) state.t = 0; state.playing = !state.playing; state.uiAt = 0; });
  $('speed').addEventListener('change', (e) => { state.speed = +e.target.value; });
  $('home').addEventListener('click', () => world.view(state.now.home, 1.2));
  $('film').addEventListener('click', startFilm);
  const track = $('track'), seek = (ev) => { const r = track.getBoundingClientRect(); state.t = Math.min(1, Math.max(0, (ev.clientX - r.left) / r.width)) * state.now.duration; state.uiAt = 0; };
  track.addEventListener('pointerdown', (ev) => { state.drag = true; track.setPointerCapture(ev.pointerId); seek(ev); });
  track.addEventListener('pointermove', (ev) => { if (state.drag) seek(ev); });
  track.addEventListener('pointerup', () => { state.drag = false; });
  track.addEventListener('keydown', (ev) => {
    const step = state.now.duration / 50;
    if (ev.key === 'ArrowRight') state.t = Math.min(state.now.duration, state.t + step); else if (ev.key === 'ArrowLeft') state.t = Math.max(0, state.t - step); else return;
    ev.preventDefault(); state.uiAt = 0;
  });
  addEventListener('keydown', (ev) => {
    if (ev.key === 'Escape') stopFilm();
    if (ev.key === ' ' && ev.target === document.body) { ev.preventDefault(); $('play').click(); }
  });
  $('scene').addEventListener('pointerdown', stopFilm);
  addEventListener('hashchange', route);
}

function route() {
  const id = location.hash.slice(1);
  if (id === 'film') { if (!state.film) startFilm(); return; }
  if (state.film) { state.film = null; document.body.classList.remove('film'); }
  go(state.scenes[id] ? id : 'hunt');
}

async function boot() {
  const [geo, hunt, scan, run] = await Promise.all(['geo', 'hunt', 'scan', 'run'].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));
  await world.loadSheet(geo);
  await Promise.all(['500 20px "Barlow Condensed"', '600 20px "Barlow Condensed"', '500 14px "Barlow Semi Condensed"'].map((f) => document.fonts.load(f)));
  state.scenes = { hunt: new Hunt(world, hunt), scan: new Scan(world, scan), run: new Run(world, run) };
  $('credit').textContent = geo.attribution;
  wire(); world.view(WIDE); route();
  if (matchMedia('(prefers-reduced-motion: reduce)').matches && !state.film) { state.playing = false; state.t = state.now.duration * 0.6; }
  $('loading').classList.add('gone');
  if (!demo.manual) {
    let last = performance.now();
    const tick = (now) => { advance(Math.max(0, Math.min(0.1, (now - last) / 1000))); last = now; requestAnimationFrame(tick); };
    requestAnimationFrame(tick);
  }
}

// Hooks for tests and for filming frame by frame: demo.manual = true before boot stops the clock; step(dt) advances it.
const demo = window.demo = { world, state, go, startFilm, stopFilm, filmSeconds: FILM.reduce((sum, f) => sum + f.seconds, 0), manual: location.hash === '#still',
  seek(t) { state.t = t; state.uiAt = 0; }, pause() { state.playing = false; },
  step(dt = 1 / 30, n = 1) { for (let i = 0; i < n; i++) advance(dt); world.renderer.getContext().finish(); }, smooth };
demo.ready = boot().catch((err) => {
  $('loading').classList.remove('gone');
  $('loading').textContent = `The chart could not start (${err.message}). It needs a browser with WebGL 2.`;
  throw err;
});
