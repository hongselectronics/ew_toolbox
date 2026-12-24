// Boot: load the chart and the scenes, then run the clock, the timeline, the instrument panel and the film.
import { World, lerp, smooth } from './world.js';
import { Hunt, Scan, Sar, Stand, Form, Ops, Oth, Bearings, Gmti, Isar, Cover, readSeconds } from './scenes.js';
import { updateSpectrum } from './spectrum.js';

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
const MAIN = [
  { scene: 'stand', from: 40, to: 40, seconds: 12, a: { pos: [-470, 450, 590], target: [20, 0, 90] }, b: { pos: [-400, 380, 500], target: [20, 0, 95] },
    caption: ['Electronic warfare, worked out and drawn on a chart.', 'Eleven scenes from an open-source Python package: ten on real maps, one on an invented coast. Everything on them is invented.'] },
  { scene: 'hunt', variant: 0, from: 0, to: 58, seconds: 8.5, cap: 'listen', a: { pos: [-52, 205, 232], target: [10, 0, -10] }, b: { pos: [-32, 156, 176], target: [6, 0, -14] } },
  { scene: 'hunt', variant: 0, from: 58, to: 120, seconds: 12, cap: 'fix', a: { pos: [-32, 156, 176], target: [6, 0, -14] }, b: { pos: [-10, 60, 44], target: [5, 0, -20] } },
  { scene: 'scan', from: 0, to: 7, seconds: 10.5, cap: 'sweep', a: { pos: [-20, 160, 215], target: [92, 0, -34] }, b: { pos: [6, 134, 176], target: [92, 0, -36] } },
  { scene: 'scan', from: 7, to: 20, seconds: 10.5, cap: 'cross', a: { pos: [6, 134, 176], target: [92, 0, -36] }, b: { pos: [66, 106, 112], target: [94, 0, -42] } },
  { scene: 'sar', variant: 'pass', from: 4, to: 80, seconds: 10.5, cap: 'pass', a: { pos: [-1010, 840, 1240], target: [-80, 240, 0] }, b: { pos: [-960, 800, 1180], target: [-80, 232, 0] } },
  { scene: 'sar', variant: 'pass', from: 80, to: 134, seconds: 11.5, cap: 'focus', a: { pos: [-300, 330, 420], target: [20, 0, -30] }, b: { pos: [-40, 120, 110], target: [56, 0, -34] } },
  { scene: 'sar', variant: 'height', from: ['rise', -26], to: ['rise', 26], seconds: 12, cap: 'height', a: { pos: [-170, 190, 210], target: [100, 0, -10] }, b: { pos: [-70, 120, 160], target: [112, 8, -22] } },
  { scene: 'stand', from: 70, to: 330, seconds: 11, cap: 'noise', a: { pos: [-400, 380, 500], target: [20, 0, 95] }, b: { pos: [-300, 300, 440], target: [20, 0, 105] } },
  { scene: 'stand', from: 372, to: 520, seconds: 10, cap: 'walk', a: { pos: [10, 150, 345], target: [0, 20, 140] }, b: { pos: [16, 108, 300], target: [4, 22, 142] } },
  { scene: 'stand', from: 600, to: 1040, seconds: 10, cap: 'decoys', a: { pos: [-300, 300, 440], target: [20, 0, 105] }, b: { pos: [-400, 380, 500], target: [20, 0, 95] } },
  { scene: 'form', from: ['between', -0.4], to: ['between', 14.1], seconds: 14.5, cap: 'between', a: { pos: [-92, 30, 30], target: [-18, 9, 36] }, b: { pos: [-78, 24, 34], target: [-19, 9, 35] } },
  { scene: 'isar', from: 26, to: 34, seconds: 9, cap: 'isar', a: { pos: [12, 62, -21], target: [-38, 0, 22] }, b: { pos: [2, 52, -10], target: [-38, 0, 22] } },
  { scene: 'gmti', from: 24, to: 44, seconds: 11, cap: 'gmti', a: { pos: [-35, 150, 100], target: [45, 0, 97] }, b: { pos: [-5, 100, 104], target: [55, 0, 96] } },
  { scene: 'ops', variant: 'jammed', from: 0, to: 720, seconds: 12, cap: 'net', a: { pos: [30, 340, 215], target: [212, 0, -172] }, b: { pos: [86, 236, 84], target: [232, 0, -204] } },
  { scene: 'ops', variant: 'cut', from: 20, to: 330, seconds: 11.5, cap: 'links', a: { pos: [50, 330, 160], target: [226, 0, -215] }, b: { pos: [84, 286, 96], target: [222, 0, -236] } },
  { scene: 'ops', variant: 'protected', from: 1040, to: 1440, seconds: 13.5, cap: 'shots', a: { pos: [200, 96, -160], target: [266, 0, -282] }, b: { pos: [236, 50, -226], target: [272, 0, -293] } },
  { scene: 'oth', from: ['ladder', 0], to: ['ladder', 45], seconds: 13.5, cap: 'paint', a: { pos: [-1900, 3600, 5400], target: [2300, -500, 800] }, b: { pos: [-1500, 4400, 6200], target: [2700, -600, 900] } },
  { scene: 'cover', from: 54, to: 82, seconds: 10, cap: 'cover', a: { pos: [-900, 4200, 5600], target: [1800, -500, 600] }, b: { pos: [-1300, 4700, 6300], target: [2000, -600, 700] } },
  { scene: 'stand', from: 1040, to: 1040, seconds: 9, a: { pos: [-400, 380, 500], target: [20, 0, 95] }, b: { pos: [-470, 450, 590], target: [20, 0, 90] },
    caption: ['ew_toolbox', 'Open source, in Python. Every number in this film was computed by the package from a fixed seed. github.com/hongselectronics/ew_toolbox'] },
];
const SAR = [
  { scene: 'sar', variant: 'pass', from: 2, to: 28, seconds: 8.5, a: { pos: [-1010, 840, 1240], target: [-80, 240, 0] }, b: { pos: [-985, 820, 1210], target: [-80, 236, 0] },
    caption: ['A radar satellite makes its own light.', 'Five scenes, computed in Python on a real map. The ships are invented.'] },
  { scene: 'sar', variant: 'pass', from: 28, to: 80, seconds: 8, cap: 'pass1', a: { pos: [-985, 820, 1210], target: [-80, 236, 0] }, b: { pos: [-940, 780, 1150], target: [-80, 228, 0] } },
  { scene: 'sar', variant: 'spot', from: ['dwellAt', 30], to: ['dwellAt', 84], seconds: 8, cap: 'spot1', a: { pos: [-760, 610, 1150], target: [6, 150, 231] }, b: { pos: [-700, 560, 1080], target: [10, 140, 225] } },
  { scene: 'sar', variant: 'wake', from: ['abeam', 6], to: ['speed', 12], seconds: 8.5, cap: 'wake1', a: { pos: [-820, 640, 1040], target: [3, 150, 126] }, b: { pos: [-760, 590, 980], target: [8, 140, 120] } },
  { scene: 'sar', variant: 'fakes', from: ['noise', 0], to: ['noise', 26], seconds: 6, cap: 'noise1', a: { pos: [-960, 800, 1180], target: [40, 160, 90] }, b: { pos: [-930, 775, 1140], target: [40, 156, 88] } },
  { scene: 'sar', variant: 'fakes', from: ['repeater', 4], to: ['antenna', 34], seconds: 9.5, cap: 'fakes1', a: { pos: [-930, 775, 1140], target: [40, 156, 88] }, b: { pos: [-880, 735, 1080], target: [40, 150, 84] } },
  { scene: 'sar', variant: 'height', from: ['rise', -30], to: ['rise', 26], seconds: 10, cap: 'height1', a: { pos: [-170, 190, 210], target: [100, 0, -10] }, b: { pos: [-70, 120, 160], target: [112, 8, -22] } },
  { scene: 'sar', variant: 'height', from: ['rise', 26], to: ['rise', 26], seconds: 6, a: { pos: [-70, 120, 160], target: [112, 8, -22] }, b: { pos: [-40, 104, 150], target: [114, 10, -24] },
    caption: ['ew_toolbox', 'Open source, in Python. github.com/hongselectronics/ew_toolbox'] },
];
const FILMS = { main: MAIN, sar: SAR };
const FILM = FILMS.main;

function go(id, keepView = false) {
  if (!state.scenes[id]) return;
  for (const s of Object.values(state.scenes)) s.show(false);
  const s = state.now = state.scenes[id]; world.use(s.sheet); s.show(true);
  const where = { strait: 'the Taiwan Strait', coast: 'an invented coast', pacific: 'the western Pacific, drawn on a curved Earth' }[s.sheet] || 'the selected scene';
  const name = document.querySelector(`#tabs a[data-chapter="${id}"]`)?.textContent.trim();
  $('scene').setAttribute('aria-label', `3D chart of ${where}${name ? `: ${name}` : ''}`);   // read out by screen readers; names the chart on screen
  $('credit').textContent = world.geo.attribution;
  state.t = 0; state.playing = true; state.speed = s.speed;
  document.querySelectorAll('#tabs a').forEach((a) => (a.dataset.chapter === id ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
  $('speed').innerHTML = s.speeds.map((v) => `<option value="${v}"${v === s.speed ? ' selected' : ''}>${v} ×</option>`).join('');
  const ticks = () => { $('ticks').innerHTML = s.ticks().map((k) => `<i class="${k.cls}" style="left:${(k.t / s.duration * 100).toFixed(2)}%"></i>`).join(''); };
  ticks(); s.extra($('extra'), (restart) => { if (restart) { state.t = 0; state.playing = true; world.view(s.home, 1.2); } state.uiAt = 0; state.caption = ''; ticks(); });
  if (!keepView) world.view(s.home, state.seen ? 1.6 : 0);
  state.seen = true; state.uiAt = 0; state.caption = '';
}

function ui(force) {
  const s = state.now, t = state.t;
  updateSpectrum(s, t, !!state.film);
  const frac = s.duration ? t / s.duration : 0;
  $('fill').style.width = $('knob').style.left = `${(frac * 100).toFixed(2)}%`;
  if (!force && state.wall < state.uiAt) return;
  state.uiAt = state.wall + 0.12;
  $('clock').textContent = `${clockText(t)} / ${clockText(s.duration)}`;
  const slowed = !state.film && s.pace(t) < 0.99; $('pace').textContent = slowed ? '\u2153 of' : 'Speed'; document.body.classList.toggle('slowed', slowed);
  $('track').setAttribute('aria-valuenow', Math.round(frac * 100));
  $('play').textContent = state.playing ? 'Pause' : (t >= s.duration ? 'Replay' : 'Play'); $('play').setAttribute('aria-label', $('play').textContent);
  const shot = state.film?.shot, cap = shot ? (shot.caption ?? s.film[shot.cap]) : s.caption(t), key = cap.join('|');
  if (key !== state.caption) { state.caption = key; $('caption-title').textContent = cap[0]; $('caption-body').innerHTML = cap[1]; }
  if ($('panel-title').textContent !== s.title) $('panel-title').textContent = s.title;
  document.body.classList.toggle('big', !!s.big); document.body.classList.toggle('picktop', !!s.pickTop);
  const note = s.note(t); if ($('scope-note').textContent !== note) $('scope-note').textContent = note;
  const rows = s.readout(t).map(([k, v, c]) => `<dt>${k}</dt><dd class="${c ?? ''}">${v}</dd>`).join('');
  if (rows !== state.rows) { state.rows = rows; $('readout').innerHTML = rows; }
}

function setHash(id) { try { history.replaceState(null, '', `#${id}`); } catch { /* a sandboxed frame may refuse: the page works without it */ } }

function startFilm(first = 0, name = 'main') {
  const list = FILMS[name] ?? FILMS.main, hash = list === FILMS.main ? 'film' : `film-${name}`;
  state.film = { i: (Number.isInteger(first) ? first : 0) - 1, at: 0, shot: null, list }; document.body.classList.add('film'); nextShot();
  if (location.hash !== `#${hash}`) setHash(hash);
}
function stopFilm() {
  if (!state.film) return;
  const id = state.now.id; state.film = null; document.body.classList.remove('film'); world.tween = null;
  setHash(id); go(id);
}
function nextShot() {
  const f = state.film; f.i += 1; f.at = 0;
  if (f.i >= f.list.length) { f.i = 0; }
  const shot = f.shot = f.list[f.i];
  if (!state.scenes[shot.scene]) { f.list = f.list.filter((x) => state.scenes[x.scene]); f.i -= 1; return nextShot(); }   // a scene this build has no data for
  if (state.now?.id !== shot.scene) go(shot.scene, true);
  state.playing = true; state.caption = ''; state.uiAt = 0;            // the caption changes on the cut, not a moment after it
  if (shot.scene === 'scan') state.now.pick = 0;
  if (shot.variant !== undefined) state.now.v = shot.variant;
  const when = (x) => (Array.isArray(x) ? state.now.mark(x[0]) + x[1] : x);   // a time, or a named moment of the scene and an offset from it
  f.from = when(shot.from); f.to = when(shot.to); state.t = f.from;   // so nothing of the last shot shows in this one's first frame
  world.view(shot.a); world.tween = { from: { pos: world.camera.position.clone(), target: world.controls.target.clone() },
    to: world.fit(shot.b), t: 0, seconds: shot.seconds, ease: 'linear' };
}

function advance(dt) {
  state.wall += dt;
  const s = state.now;
  if (state.film) {
    const f = state.film; f.at += dt;
    state.t = lerp(f.from, f.to, Math.min(1, f.at / f.shot.seconds));
    if (f.at >= f.shot.seconds) nextShot();
  } else if (state.playing && !state.drag) {
    state.t += dt * state.speed * s.pace(state.t);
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
  if (id === 'film' || FILMS[id.slice(5)]) { if (!state.film) startFilm(0, id.slice(5) || 'main'); return; }
  if (state.film) { state.film = null; document.body.classList.remove('film'); }
  go(state.scenes[id] ? id : 'hunt');
}

async function boot() {
  const [geo, hunt, scan, stand, form, sar, coast, ops, pacific, oth] = await Promise.all(['geo', 'hunt', 'scan', 'standoff', 'formation', 'sar', 'coast_geo', 'ops', 'pacific_geo', 'oth'].map((n) => fetch(`data/${n}.json`).then((r) => r.json())));
  const [dfind, gmti, isar, cover] = await Promise.all(['df', 'gmti', 'isar', 'cover'].map((n) => fetch(`data/${n}.json`).then((r) => (r.ok ? r.json() : null)).catch(() => null)));   // written only when the relief is baked
  await world.loadSheet(geo, 'strait'); await world.loadSheet(coast, 'coast'); await world.loadSheet(pacific, 'pacific');
  const [image, chip, gnss] = await Promise.all([world.gray(`data/${sar.file}`), world.gray(`data/${sar.chip.file}`), world.gray(`data/${ops.gnss_file}`)]);
  await Promise.all(['500 20px "Barlow Condensed"', '600 20px "Barlow Condensed"', '500 14px "Barlow Semi Condensed"'].map((f) => document.fonts.load(f)));
  const more = {};                                                    // pictures for the extra radar scenarios: fetched once the page is up
  state.scenes = { hunt: new Hunt(world, hunt), scan: new Scan(world, scan), sar: new Sar(world, sar, { image, chip, more }), stand: new Stand(world, stand), form: new Form(world, form) };
  if (dfind) state.scenes.df = new Bearings(world, dfind); else document.querySelector('#tabs a[data-chapter="df"]')?.remove();
  if (gmti) state.scenes.gmti = new Gmti(world, gmti); else document.querySelector('#tabs a[data-chapter="gmti"]')?.remove();
  if (isar) state.scenes.isar = new Isar(world, isar); else document.querySelector('#tabs a[data-chapter="isar"]')?.remove();
  demo.extras = !sar.more ? Promise.resolve() : Promise.all([['spot', sar.more.spot.file], ['wake', sar.more.wake.file], ...(sar.more.ghosts ? [['ghosts', sar.more.ghosts.file]] : []), ['fakes', sar.more.fakes.file], ...(sar.more.locate ? [['locate', sar.more.locate.file]] : []), ['fringes', sar.more.height.file, true], ['clean', sar.clean_file]]
    .filter(([, file]) => file).map(([key, file, nearest]) => world.gray(`data/${file}`, nearest).then((a) => { more[key] = a; }))).catch(() => {});
  world.use('coast'); state.scenes.ops = new Ops(world, ops, coast, { gnss }); world.use('pacific'); state.scenes.oth = new Oth(world, oth, pacific);
  if (cover) state.scenes.cover = new Cover(world, cover, pacific); else document.querySelector('#tabs a[data-chapter="cover"]')?.remove();
  world.use('strait');     // rings are laid on the relief of the sheet in use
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
  FILM, FILMS, readSeconds,
  step(dt = 1 / 30, n = 1) { for (let i = 0; i < n; i++) advance(dt); world.renderer.getContext().finish(); }, smooth };
demo.ready = boot().then(() => (demo.manual ? demo.extras : undefined)).catch((err) => {
  $('loading').classList.remove('gone');
  $('loading').textContent = `The chart could not start (${err.message}). It needs a browser with WebGL 2.`;
  throw err;
});
