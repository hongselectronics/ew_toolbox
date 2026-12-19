// Boot: load the chart and the scenes, then run the clock, the timeline, the instrument panel and the film.
import { World, lerp, smooth } from './world.js';
import { Hunt, Scan, Sar, Run, Ops, readSeconds } from './scenes.js';

const $ = (id) => document.getElementById(id);
const world = (() => {                        // without WebGL there is nothing to draw: say so instead of waiting for ever
  try { return new World($('scene'), $('labels')); } catch (err) { $('loading').textContent = `The chart could not start (${err.message}). It needs a browser with WebGL 2.`; throw err; }
})();
world.manual = location.hash === '#still';
const scope = $('scope'), ink = scope.getContext('2d');
const state = { scenes: {}, now: null, t: 0, playing: true, speed: 1, wall: 0, film: null, uiAt: 0, drag: false };
const WIDE = { pos: [-250, 360, 520], target: [14, 0, -8] };
const clockText = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

// The film: one pass through the scenes. Times are seconds within each scene; cameras glide from 'a' to 'b'. Each shot carries
// one caption for its whole length (its own, or one of the scene's short film captions), and lasts long enough to read it.
const FILM = [
  { scene: 'run', from: 0, to: 0, seconds: 12, a: { pos: [-330, 430, 640], target: [10, 0, -10] }, b: { pos: [-262, 345, 520], target: [14, 0, -8] },
    caption: ['Electronic warfare, worked out and drawn on a chart.', 'Five scenes from an open-source Python package: four on a real map, one on an invented coast. Everything on them is invented.'] },
  { scene: 'hunt', from: 0, to: 58, seconds: 8.5, cap: 'listen', a: { pos: [-52, 205, 232], target: [10, 0, -10] }, b: { pos: [-32, 156, 176], target: [6, 0, -14] } },
  { scene: 'hunt', from: 58, to: 120, seconds: 12, cap: 'fix', a: { pos: [-32, 156, 176], target: [6, 0, -14] }, b: { pos: [-10, 60, 44], target: [5, 0, -20] } },
  { scene: 'scan', from: 0, to: 7, seconds: 10.5, cap: 'sweep', a: { pos: [-20, 160, 215], target: [92, 0, -34] }, b: { pos: [6, 134, 176], target: [92, 0, -36] } },
  { scene: 'scan', from: 7, to: 20, seconds: 10.5, cap: 'cross', a: { pos: [6, 134, 176], target: [92, 0, -36] }, b: { pos: [66, 106, 112], target: [94, 0, -42] } },
  { scene: 'sar', from: 4, to: 80, seconds: 10.5, cap: 'pass', a: { pos: [-1010, 840, 1240], target: [-80, 240, 0] }, b: { pos: [-960, 800, 1180], target: [-80, 232, 0] } },
  { scene: 'sar', from: 80, to: 134, seconds: 11.5, cap: 'focus', a: { pos: [-300, 330, 420], target: [20, 0, -30] }, b: { pos: [-40, 120, 110], target: [56, 0, -34] } },
  { scene: 'run', from: 770, to: 990, seconds: 10, cap: 'deny', a: { pos: [-150, 110, 120], target: [0, 0, -20] }, b: { pos: [-74, 96, 84], target: [14, 0, -40] } },
  { scene: 'run', from: 1500, to: 1698, seconds: 10.5, cap: 'score', a: { pos: [-60, 250, 290], target: [40, 0, -70] }, b: { pos: [-200, 320, 440], target: [18, 0, -20] } },
  { scene: 'ops', variant: 'jammed', from: 560, to: 1080, seconds: 11, cap: 'net', a: { pos: [30, 340, 215], target: [212, 0, -172] }, b: { pos: [86, 236, 84], target: [232, 0, -204] } },
  { scene: 'ops', variant: 'protected', from: 1040, to: 1380, seconds: 11.5, cap: 'shots', a: { pos: [200, 96, -160], target: [266, 0, -282] }, b: { pos: [236, 50, -226], target: [272, 0, -293] } },
  { scene: 'run', from: 1698, to: 1698, seconds: 9, a: { pos: [-200, 320, 440], target: [18, 0, -20] }, b: { pos: [-250, 360, 520], target: [14, 0, -8] },
    caption: ['ew_toolbox', 'Open source, in Python. Every number in this film was computed by the package from a fixed seed. github.com/hongselectronics/ew_toolbox'] },
];

function go(id, keepView = false) {
  if (!state.scenes[id]) return;
  for (const s of Object.values(state.scenes)) s.show(false);
  const s = state.now = state.scenes[id]; world.use(s.sheet); s.show(true);
  $('credit').textContent = world.geo.attribution;
  state.t = 0; state.playing = true; state.speed = s.speed;
  document.querySelectorAll('#tabs a').forEach((a) => (a.dataset.chapter === id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  $('speed').innerHTML = s.speeds.map((v) => `<option value="${v}"${v === s.speed ? ' selected' : ''}>${v} ×</option>`).join('');
  const ticks = () => { $('ticks').innerHTML = s.ticks().map((k) => `<i class="${k.cls}" style="left:${(k.t / s.duration * 100).toFixed(2)}%"></i>`).join(''); };
  ticks(); s.extra($('extra'), () => { state.uiAt = 0; state.caption = ''; ticks(); });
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
  const shot = state.film?.shot, cap = shot ? (shot.caption ?? s.film[shot.cap]) : s.caption(t), key = cap.join('|');
  if (key !== state.caption) { state.caption = key; $('caption-title').textContent = cap[0]; $('caption-body').innerHTML = cap[1]; }
  if ($('panel-title').textContent !== s.title) $('panel-title').textContent = s.title;
  const note = s.note(t); if ($('scope-note').textContent !== note) $('scope-note').textContent = note;
  const rows = s.readout(t).map(([k, v, c]) => `<dt>${k}</dt><dd class="${c ?? ''}">${v}</dd>`).join('');
  if (rows !== state.rows) { state.rows = rows; $('readout').innerHTML = rows; }
}

function setHash(id) { try { history.replaceState(null, '', `#${id}`); } catch { /* a sandboxed frame may refuse: the page works without it */ } }

function startFilm(first = 0) {
  state.film = { i: (Number.isInteger(first) ? first : 0) - 1, at: 0, shot: null }; document.body.classList.add('film'); nextShot();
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
  state.playing = true; state.caption = ''; state.uiAt = 0;            // the caption changes on the cut, not a moment after it
  if (shot.scene === 'scan') state.now.pick = 0;
  if (shot.variant) state.now.v = shot.variant;
  world.view(shot.a); world.tween = { from: { pos: world.camera.position.clone(), target: world.controls.target.clone() },
    to: world.fit(shot.b), t: 0, seconds: shot.seconds, ease: 'linear' };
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
  world.onPick = (x, y) => { if (state.now.choose?.(x, y)) state.uiAt = 0; };
  addEventListener('hashchange', route);
}

function route() {
  const id = location.hash.slice(1);
  if (id === 'film') { if (!state.film) startFilm(); return; }
  if (state.film) { state.film = null; document.body.classList.remove('film'); }
  go(state.scenes[id] ? id : 'hunt');
}

async function boot() {
  const [geo, hunt, scan, run, sar, coast, ops] = await Promise.all(['geo', 'hunt', 'scan', 'run', 'sar', 'coast_geo', 'ops'].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));
  await world.loadSheet(geo, 'strait'); await world.loadSheet(coast, 'coast');
  const [image, chip, gnss] = await Promise.all([world.gray(`data/${sar.file}`), world.gray(`data/${sar.chip.file}`), world.gray(`data/${ops.gnss_file}`)]);
  await Promise.all(['500 20px "Barlow Condensed"', '600 20px "Barlow Condensed"', '500 14px "Barlow Semi Condensed"'].map((f) => document.fonts.load(f)));
  state.scenes = { hunt: new Hunt(world, hunt), scan: new Scan(world, scan), sar: new Sar(world, sar, { image, chip }), run: new Run(world, run) };
  world.use('coast'); state.scenes.ops = new Ops(world, ops, coast, { gnss }); world.use('strait');     // rings are laid on the relief of the sheet in use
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
  FILM, readSeconds,
  step(dt = 1 / 30, n = 1) { for (let i = 0; i < n; i++) advance(dt); world.renderer.getContext().finish(); }, smooth };
demo.ready = boot().catch((err) => {
  $('loading').classList.remove('gone');
  $('loading').textContent = `The chart could not start (${err.message}). It needs a browser with WebGL 2.`;
  throw err;
});
