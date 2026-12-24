// The scenes. Each one draws what its JSON file says; nothing here invents a number.
import * as THREE from 'three';
import { VEX, HEX, at, globe, clamp, lerp, smooth } from './world.js';

const RAD = Math.PI / 180;
const fmt = (x, d = 1) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const metres = (km) => `${fmt(km * 1000, 0)} m`;
const bearing = (de, dn) => (Math.atan2(de, dn) / RAD + 360) % 360;
const clock = (t) => `${String(Math.floor(t / 60)).padStart(2, '0')}:${String(Math.floor(t % 60)).padStart(2, '0')}`;
const wrap = (deg) => ((deg + 540) % 360) - 180;

function setSeg(line, a, b) {                      // move a two-point Line2 without rebuilding it
  const arr = line.geometry.attributes.instanceStart.data.array;
  arr[0] = a.x; arr[1] = a.y; arr[2] = a.z; arr[3] = b.x; arr[4] = b.y; arr[5] = b.z;
  line.geometry.attributes.instanceStart.data.needsUpdate = true;
  if (line.material.dashed) line.computeLineDistances();
}

// Seconds a caption needs on screen: a moment to find it, then a little over three words a second.
export const readSeconds = (cap) => 2.5 + cap.join(' ').replace(/<[^>]+>/g, '').trim().split(/\s+/).length / 3.3;

class Scene {
  constructor(world, data) {
    this.world = world; this.d = data; this.id = data.id; this.duration = data.duration;
    this.group = new THREE.Group(); this.group.visible = false; world.scene.add(this.group); this.tags = [];
  }
  sheet = 'strait';                                 // which chart the scene is drawn on
  add(...objs) { for (const o of objs) this.group.add(o); return objs[0]; }
  tag(html, cls, pos, anchor) { const t = this.world.tag(html, cls, pos, anchor); t.group = this.group; this.tags.push(t); return t; }
  show(on) { this.group.visible = on; }
  ticks() { return []; }
  // Lay captions over the scene in order. Each starts no earlier than its own 'from' and no earlier than the one before
  // it has had time to be read at the default speed; the last one stays up to the end.
  which(t, caps) {                                  // which caption is up at time t
    let start = 0, now = 0;
    for (const [i, c] of caps.entries()) { start = Math.max(start, c.from ?? 0); if (t < start) break; now = i; start += readSeconds(c.cap) * this.speed; }
    return now;
  }
  lay(t, caps) { return caps[this.which(t, caps)].cap; }
  pace() { return 1; }                               // the share of the chosen speed the clock runs at just now
  read(cap) { return readSeconds(cap) * this.speed; }  // scene seconds a caption needs at the default speed
  extra(el) { el.innerHTML = ''; }
  frameCanvas(g, S) { g.clearRect(0, 0, S, S); g.fillStyle = '#081732'; g.fillRect(0, 0, S, S); }
}

// ================================================================================================ emitter hunt
class HuntOne extends Scene {
  speeds = [1, 2, 3, 5, 10]; speed = 3; loop = false;
  home = { pos: [-52, 205, 232], target: [26, 0, -10] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world;
    this.ship = this.add(w.marker(d.kind === 'site' ? 'site' : 'ship', HEX.magenta, 13, 1.5)); this.ship.position.copy(at(d.ship.e, d.ship.n, 0.02));
    this.ripple = this.add(w.ripple(d.ship.e, d.ship.n, 150, { gap: 18, gain: 0.42 }));
    this.tag(`${d.name ?? 'Ship'}<small>emitter, ${fmt(d.f0_mhz, 0)} MHz</small>`, 'magenta', at(d.ship.e, d.ship.n, 0.3));
    this.noun = d.noun ?? 'ship'; this.span = d.span_km ?? 3.2;
    if (d.kind === 'site') { const me = (d.ship.e + 0) / 2, mn = (d.ship.n - 50) / 2; this.home = { pos: [me - 60, 300, -mn + 330], target: [me, 0, -mn + 20] }; }   // a site ashore is farther off: stand back to keep it and the aircraft in view
    this.ac = d.aircraft.map((a) => {
      const end = [a.p0[0] + a.v_ms[0] * d.duration / 1000, a.p0[1] + a.v_ms[1] * d.duration / 1000];
      this.add(w.line([at(a.p0[0], a.p0[1], d.alt_km), at(end[0], end[1], d.alt_km)], { color: HEX.ice, width: 1.2, opacity: 0.3, dashed: true, dash: 1.2, gap: 1.2 }));
      const o = { a, mesh: this.add(w.marker('aircraft', HEX.ice, 15)), drop: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.35 })),
        ray: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.magenta, width: 1.2, opacity: 0.4 })),
        trail: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1.6, opacity: 0.85 })),
        tag: this.tag(`${a.name}<small>${fmt(d.alt_km * 1000, 0)} m</small>`, 'ice') };
      o.mesh.rotation.y = -Math.atan2(a.v_ms[0], a.v_ms[1]);
      return o;
    });
    this.curves = d.snaps.map((s) => ({
      tdoa: s.tdoa_curve.map((c) => this.add(w.line(c.map(([e, n]) => at(e, n, 0.014)), { color: HEX.ice, width: 2 }))),
      fdoa: s.fdoa_curve.map((c) => this.add(w.line(c.map(([e, n]) => at(e, n, 0.014)), { color: HEX.ice, width: 2, dashed: true, dash: 2.4, gap: 1.8 }))),
    }));
    this.fix = this.add(w.marker('fix', HEX.bone, 12, 1.5));
    this.fixTag = this.tag('Fix', '', undefined); this.fixTag.dy = 30;
    this.ice = new THREE.Color(HEX.ice);
  }

  looks(t) { let k = 0; for (const s of this.d.snaps) if (s.t <= t) k++; return k; }
  ticks() { return this.d.snaps.map((s) => ({ t: s.t, cls: 'look' })); }

  update(t, wall) {
    const d = this.d, k = this.looks(t);
    this.ripple.material.uniforms.uTime.value = wall * 26;
    for (const o of this.ac) {
      const e = o.a.p0[0] + o.a.v_ms[0] * t / 1000, n = o.a.p0[1] + o.a.v_ms[1] * t / 1000, p = at(e, n, d.alt_km);
      o.mesh.position.copy(p); o.tag.pos.copy(p);
      setSeg(o.drop, p, at(e, n, 0.01)); setSeg(o.ray, at(d.ship.e, d.ship.n, 0.03), p); setSeg(o.trail, at(o.a.p0[0], o.a.p0[1], d.alt_km), p);
    }
    this.curves.forEach((c, j) => {
      const on = j < k, age = k - 1 - j, since = t - d.snaps[j].t;
      const fresh = age === 0 ? Math.exp(-since / 1.8) : 0, opacity = age === 0 ? 0.95 : Math.max(0.12, 0.3 * Math.pow(0.8, age));
      for (const l of [...c.tdoa, ...c.fdoa]) {
        l.visible = on; l.material.opacity = opacity; l.material.linewidth = age === 0 ? 2 + 2 * fresh : 1.1;
        l.material.color.copy(this.ice).multiplyScalar(age === 0 ? 1.1 + 1.2 * fresh : 0.85);
      }
    });
    this.fix.visible = this.fixTag.show = k > 0;
    if (k) {
      const s = d.snaps[k - 1], p = at(s.fix[0], s.fix[1], 0.03);
      this.fix.position.copy(p); this.fixTag.pos.copy(p);
      this.fixTag.set(`Fix after ${k} look${k > 1 ? 's' : ''}<small>95 % ellipse ${metres(s.axes_km[0])} × ${metres(s.axes_km[1])}</small>`);
    }
  }

  caption(t) {
    const d = this.d, first = d.snaps[0], last = d.snaps[d.snaps.length - 1], gap = this.duration / d.snaps.length;
    return this.lay(t, [
      { cap: [`Two aircraft listen to one ${this.noun}.`, `${d.intro ?? `A ship in mid-strait transmits on ${fmt(d.f0_mhz, 0)} MHz.`} Each aircraft hears it at a slightly different moment and a slightly different frequency.`] },
      { from: 2 * gap, cap: [`Every look draws two curves through the ${this.noun}.`, `Solid: every place that gives this time difference. Dashed: every place that gives this Doppler difference. The ${this.noun} is where they cross.`] },
      { from: 6 * gap, cap: [`${d.snaps.length} looks put the ${this.noun} inside ${metres(last.axes_km[0])} by ${metres(last.axes_km[1])}.`,
        `The first look alone gave ${metres(first.axes_km[0])} by ${metres(first.axes_km[1])}. With timing good to <b>${fmt(d.sigma_tdoa_ns, 0)} ns</b> and frequency to <b>${d.sigma_fdoa_hz} Hz</b>, the last fix misses by <b>${fmt(last.miss_m, 0)} m</b>.`] }]);
  }
  get film() {
    const d = this.d, last = d.snaps[d.snaps.length - 1];
    return { listen: [`Two aircraft listen to one ${this.noun}.`, 'Each hears it at a slightly different moment and a slightly different frequency.'],
      fix: [`${d.snaps.length} looks put the ${this.noun} inside ${metres(last.axes_km[0])} by ${metres(last.axes_km[1])}.`, `Every look adds a curve of equal delay and one of equal Doppler. The ${this.noun} is where they cross.`] };
  }

  get title() { return `Close-up of the fix, ${fmt(this.span * 3 / 3.2, 0)} km across`; }
  note() { return `Each look adds a line of equal delay (solid) and one of equal Doppler (dashed). The ellipse holds the ${this.noun} 95 % of the time.`; }

  readout(t) {
    const k = this.looks(t), s = this.d.snaps[Math.max(0, k - 1)];
    if (!k) return [['Looks used', `0 of ${this.d.snaps.length}`], ['Time difference', 'waiting'], ['Doppler difference', 'waiting'], ['95 % ellipse', 'none yet'], ['Miss', 'none yet']];
    return [['Looks used', `${k} of ${this.d.snaps.length}`], ['Time difference', `${fmt(s.tdoa_us, 3)} µs`, 'ice'], ['Doppler difference', `${fmt(s.fdoa_hz, 2)} Hz`, 'ice'],
      ['95 % ellipse', `${metres(s.axes_km[0])} × ${metres(s.axes_km[1])}`], ['Miss', `${fmt(s.miss_m, 0)} m`]];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, k = this.looks(t), span = this.span, sc = S / span, unit = span / 3.2, X = (e) => S / 2 + (e - d.ship.e) * sc, Y = (n) => S / 2 - (n - d.ship.n) * sc;
    g.strokeStyle = 'rgba(234,227,210,.08)'; g.lineWidth = 1;
    for (let q = -3; q <= 3; q++) { const v = q * 0.5 * unit; g.beginPath(); g.moveTo(X(d.ship.e + v), 0); g.lineTo(X(d.ship.e + v), S); g.moveTo(0, Y(d.ship.n + v)); g.lineTo(S, Y(d.ship.n + v)); g.stroke(); }
    const path = (pts) => { g.beginPath(); pts.forEach(([e, n], i) => (i ? g.lineTo(X(e), Y(n)) : g.moveTo(X(e), Y(n)))); };
    for (let j = 0; j < k; j++) {
      const s = d.snaps[j], age = k - 1 - j, a = age === 0 ? 0.95 : Math.max(0.1, 0.4 * Math.pow(0.8, age));
      g.strokeStyle = `rgba(189,239,255,${a})`; g.lineWidth = age === 0 ? 3 : 1.5;
      g.setLineDash([]); for (const c of s.tdoa_near) { path(c); g.stroke(); }
      g.setLineDash([14, 10]); for (const c of s.fdoa_near) { path(c); g.stroke(); }
      g.setLineDash([]);
    }
    for (let j = 0; j < k; j++) {
      const s = d.snaps[j], latest = j === k - 1;
      path(s.ellipse); g.closePath();
      if (latest) { g.fillStyle = 'rgba(189,239,255,.16)'; g.fill(); }
      g.strokeStyle = latest ? '#EAE3D2' : 'rgba(234,227,210,.2)'; g.lineWidth = latest ? 2.5 : 1.2; g.stroke();
    }
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 3; g.beginPath(); g.moveTo(S / 2 - 13, S / 2); g.lineTo(S / 2 + 13, S / 2); g.moveTo(S / 2, S / 2 - 13); g.lineTo(S / 2, S / 2 + 13); g.stroke();
    if (k) { const s = d.snaps[k - 1]; g.fillStyle = '#BDEFFF'; g.beginPath(); g.arc(X(s.fix[0]), Y(s.fix[1]), 6, 0, 7); g.fill(); }
    g.strokeStyle = '#EAE3D2'; g.lineWidth = 2; const bar = sc * unit; g.beginPath(); g.moveTo(28, S - 30); g.lineTo(28 + bar, S - 30); g.moveTo(28, S - 38); g.lineTo(28, S - 22); g.moveTo(28 + bar, S - 38); g.lineTo(28 + bar, S - 22); g.stroke();
    g.fillStyle = '#EAE3D2'; g.font = '500 24px "Barlow Condensed", sans-serif'; g.fillText(`${fmt(unit, 0)} km`, 36 + bar, S - 22);
    g.fillStyle = '#FF8CC6'; g.fillText(this.noun, S / 2 + 18, S / 2 - 14);
  }
}

// The hunt, for each emitter the aircraft can be set to find: one scene apiece, and a picker between them.
export class Hunt {
  pickTop = true; k = 0;

  constructor(world, data) {
    this.world = world;
    this.all = [data, ...(data.more ?? [])].map((d) => new HuntOne(world, d));
    this.holder = new Scene(world, { duration: 0 });
    this.others = this.all.map((one) => {                                  // each emitter stays on the chart, dim, while another is hunted: click it to hunt it instead
      const d = one.d, m = this.holder.add(world.marker(d.kind === 'site' ? 'site' : 'ship', HEX.magenta, 10, 0.7)), p = at(d.ship.e, d.ship.n, 0.02);
      m.position.copy(p);
      return { m, p, tag: this.holder.tag(`${d.name ?? 'Ship'}<small>click to hunt</small>`, 'magenta', at(d.ship.e, d.ship.n, 0.3)) };
    });
  }

  get now() { return this.all[this.k]; }
  get d() { return this.now.d; }
  get sheet() { return this.now.sheet; }
  get speeds() { return this.now.speeds; }
  get speed() { return this.now.speed; }
  get loop() { return this.now.loop; }
  get home() { return this.now.home; }
  get duration() { return this.now.duration; }
  get title() { return this.now.title; }
  get film() { return this.all[0].film; }
  set v(x) { this.k = clamp(Number(x) || 0, 0, this.all.length - 1); if (this.on) this.show(true); }
  get v() { return this.k; }
  note() { return this.now.note(); }
  pace(t) { return this.now.pace(t); }
  ticks() { return this.now.ticks(); }
  caption(t) { return this.now.caption(t); }
  readout(t) { return this.now.readout(t); }
  draw(g, S, t) { this.now.draw(g, S, t); }
  show(on) { this.on = on; this.all.forEach((one, i) => one.show(on && i === this.k)); this.holder.show(on); }
  update(t, wall) {
    const filming = document.body.classList.contains('film');             // the film shows one hunt: nothing there to click
    this.others.forEach((o, i) => { o.m.visible = o.tag.show = i !== this.k && !filming; });
    this.now.update(t, wall);
  }

  extra(el, refresh) {
    if (this.all.length < 2) { el.innerHTML = ''; return; }
    el.innerHTML = `<div class="pick" role="group" aria-label="Which emitter to hunt">${this.all.map((one, i) => `<button type="button" data-k="${i}" aria-pressed="${i === this.k}">${one.d.name ?? 'Ship'}</button>`).join('')}</div>`;
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { this.k = Number(b.dataset.k); this.show(true); this.extra(el, refresh); refresh(true); }));
    this.refresh = () => { this.extra(el, refresh); refresh(true); };
  }

  choose(x, y) {                                                          // a click on another emitter starts its hunt
    let best = -1, near = 34;
    this.others.forEach((o, i) => { if (i === this.k) return; const s = this.world.screen(o.p); if (!s) return; const dist = Math.hypot(s[0] - x, s[1] - y); if (dist < near) { near = dist; best = i; } });
    if (best < 0) return false;
    this.k = best; this.show(true); this.refresh?.(); return true;
  }
}

// ================================================================================================ beam timing
export class Scan extends Scene {
  title = 'One turn of the antenna';
  speeds = [0.25, 0.5, 1]; speed = 0.5; loop = true;
  home = { pos: [-10, 150, 205], target: [100, 0, -34] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world; this.pick = 0;
    this.rx = d.receivers.map((r) => {
      const h = w.heightAt(r.e, r.n), top = Math.max(h, d.receiver_height_m / 1000), p = at(r.e, r.n, top);
      this.add(w.line([at(r.e, r.n, h), p], { color: HEX.ice, width: 1.5, opacity: 0.7 }));
      const mesh = this.add(w.marker('site', HEX.ice, 10)); mesh.position.copy(p);
      this.tag(`${r.name}<small>shore receiver</small>`, 'ice', p);
      return { r, p, mesh, top, flash: this.add(w.ring(0, 0, 1, { color: HEX.ice, width: 2, gain: 1.5, h: 0 })) };
    });
    this.ships = d.ships.map((s) => {
      const o = { s, mesh: this.add(w.marker('ship', HEX.magenta, 12, 1.5)), sweep: this.add(w.sweep(s.e, s.n, 118, { beamwidthDeg: s.beamwidth_deg, glow: 0.2, ring: 1e6 })),
        tag: this.tag(`Ship ${s.name}<small>${s.label}</small>`, 'magenta'),
        arcs: s.arcs.flatMap((a) => a.curve.map((c) => this.add(w.line(c.map(([e, n]) => at(e, n, 0.016)), { color: HEX.ice, width: 2, gain: 1.1, opacity: 0.9 })))),
        fix: this.add(w.marker('fix', HEX.bone, 12, 1.5)) };
      o.fix.position.copy(at(s.fix[0], s.fix[1], 0.03));
      return o;
    });
    this.fixTag = this.tag('Fix', ''); this.fixTag.dy = 30;
    this.ice = new THREE.Color(HEX.ice);
  }

  boresight(s, t) {                                // degrees clockwise from north, as the toolbox turns the antenna
    const mean = 360 * t / s.period_s + s.phase_deg;
    return mean + (s.ripple ? s.ripple / RAD * Math.sin((mean - s.ripple_deg) * RAD) : 0);
  }

  update(t, wall) {
    this.ships.forEach((o, i) => {
      const s = o.s, e = s.e + s.v_ms[0] * t / 1000, n = s.n + s.v_ms[1] * t / 1000, p = at(e, n, 0.02), on = i === this.pick, az = this.boresight(s, t);
      o.mesh.position.copy(p); o.tag.pos.copy(at(e, n, 0.4)); o.sweep.position.copy(at(e, n, 0.008));
      const u = o.sweep.material.uniforms; u.uAz.value = az * RAD; u.uGain.value = on ? 2.2 : 0.5; u.uTime.value = wall;
      for (const l of o.arcs) l.visible = on;
      o.fix.visible = on;
      if (on) {
        this.fixTag.pos.copy(at(s.fix[0], s.fix[1], 0.03)); this.fixTag.set(`Fix on ship ${s.name}<small>${fmt(s.error_m, 0)} m from the ship</small>`);
        for (const r of this.rx) {
          const off = wrap(az - bearing(r.r.e - e, r.r.n - n)), lit = Math.exp(-Math.pow(off / (s.beamwidth_deg * 0.8), 2));
          const since = (((off % 360) + 360) % 360) / 360 * s.period_s;          // time since the beam passed, seconds
          r.flash.scale.setScalar(1.5 + since * 22); r.flash.position.copy(at(r.r.e, r.r.n, r.top)); r.flash.material.opacity = Math.max(lit, Math.exp(-since / 0.28)) * 0.95;
          r.flash.visible = r.flash.material.opacity > 0.02;
          r.mesh.material.color.copy(this.ice).multiplyScalar(1.1 + 1.8 * lit);
        }
      }
    });
  }

  caption(t) {
    const d = this.d, s = d.ships[this.pick], a = s.arcs;
    return this.lay(t, [
      { cap: ['Three ships, three radars, each turning at its own rate.', `Three receivers on high ground hear a beam only as it sweeps past them, once a turn. At ${fmt(d.farthest_km, 0)} km that is all there is to work with.`] },
      { from: 0.3 * this.duration, cap: ['The gap between two sweeps is an angle.', `Ship ${s.name}'s antenna turns once every <b>${fmt(s.period_fit_s, 3)} s</b>. From RX${a[0].from} round to RX${a[0].to} is <b>${fmt(a[0].angle_deg, 1)}°</b> of that turn, and round to RX${a[1].to} is <b>${fmt(a[1].angle_deg, 1)}°</b>.`] },
      { from: 0.65 * this.duration, cap: ['Two angles, two arcs, one crossing.', `Every point on an arc sees a pair of receivers under the measured angle. The arcs cross <b>${fmt(s.error_m, 0)} m</b> from ship ${s.name}, with a 95 % ellipse ${metres(s.axes_km[0])} by ${metres(s.axes_km[1])}.`] }]);
  }
  get film() {
    const s = this.d.ships[this.pick];
    return { sweep: ['Three ships, three radars, each turning at its own rate.', 'Receivers on high ground hear a beam only as it sweeps past them, once a turn.'],
      cross: ['Two angles, two arcs, one crossing.', `The gap between two sweeps is an angle. The arcs cross <b>${fmt(s.error_m, 0)} m</b> from ship ${s.name}.`] };
  }

  note() { return `The dial is one turn of ship ${this.d.ships[this.pick].name}'s antenna, timed from the moment it sweeps RX0. Inset: the fix, 2 km across.`; }

  readout() {
    const s = this.d.ships[this.pick], a = s.arcs;
    return [['Turn time, measured', `${fmt(s.period_fit_s, 4)} s`, 'ice'], [`RX${a[0].from} round to RX${a[0].to}`, `${fmt(a[0].angle_deg, 2)}° ± ${fmt(a[0].sigma_deg, 2)}°`, 'ice'],
      [`RX${a[1].from} round to RX${a[1].to}`, `${fmt(a[1].angle_deg, 2)}° ± ${fmt(a[1].sigma_deg, 2)}°`, 'ice'], ['Turns timed', `${s.turns}`],
      ['95 % ellipse', `${metres(s.axes_km[0])} × ${metres(s.axes_km[1])}`], ['Fix error', `${fmt(s.error_m, 0)} m`]];
  }

  extra(el, refresh) {
    el.innerHTML = `<div class="pick" role="group" aria-label="Ship to follow">${this.d.ships.map((s, i) => `<button type="button" data-i="${i}" aria-pressed="${i === this.pick}">Ship ${s.name}</button>`).join('')}</div>
      <p>Receivers assumed at ${fmt(this.d.receiver_height_m, 0)} m, which puts a ship's mast above their horizon out to ${fmt(this.d.horizon_km, 0)} km. Rotation rates wobble by ${this.d.ripple_pct} % a turn; clocks agree to ${this.d.clock_ns} ns.</p>`;
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { this.pick = +b.dataset.i; this.extra(el, refresh); refresh(); }));
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const s = this.d.ships[this.pick], cx = S * 0.46, cy = S * 0.45, R = S * 0.34;
    const first = s.first_s, ref = first[0], marks = s.receivers.map((r, i) => ({ r, ang: ((first[i] - ref) / s.period_fit_s * 360 + 360) % 360 }));
    const pt = (deg, rad) => [cx + rad * Math.sin(deg * RAD), cy - rad * Math.cos(deg * RAD)];
    g.strokeStyle = 'rgba(234,227,210,.3)'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke();
    g.lineWidth = 1.5; for (let a = 0; a < 360; a += 30) { const [x0, y0] = pt(a, R), [x1, y1] = pt(a, R - (a % 90 ? 9 : 16)); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); }
    const now = ((((t - ref) / s.period_fit_s) % 1) + 1) % 1 * 360;
    const grad = g.createConicGradient((now - 90) * RAD, cx, cy); grad.addColorStop(0, 'rgba(255,61,158,0)'); grad.addColorStop(0.72, 'rgba(255,61,158,0)'); grad.addColorStop(1, 'rgba(255,61,158,.42)');
    g.fillStyle = grad; g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R - 2, 0, 7); g.fill();
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 3; g.beginPath(); g.moveTo(cx, cy); g.lineTo(...pt(now, R)); g.stroke();
    g.font = '500 25px "Barlow Condensed", sans-serif'; g.textBaseline = 'middle';
    for (const m of marks) {
      const hit = Math.exp(-Math.pow(((now - m.ang + 540) % 360 - 180) / 9, 2)), [x0, y0] = pt(m.ang, R - 20), [x1, y1] = pt(m.ang, R + 14), [tx, ty] = pt(m.ang, R + 44);
      g.strokeStyle = '#BDEFFF'; g.lineWidth = 3 + 4 * hit; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      g.fillStyle = '#BDEFFF'; g.textAlign = 'center'; g.fillText(`RX${m.r}`, tx, ty);
    }
    g.fillStyle = '#EAE3D2'; g.textAlign = 'center'; g.font = '500 23px "Barlow Condensed", sans-serif';
    g.fillText(`${fmt(now / 360 * s.period_fit_s, 2)} s of ${fmt(s.period_fit_s, 2)} s`, cx, cy + R + 84);
    // inset: the fix, 2 km across
    const w = S * 0.31, x0 = S - w - 10, y0 = S - w - 10, sc = w / 2, X = (e) => x0 + w / 2 + (e - s.mid_e) * sc, Y = (n) => y0 + w / 2 - (n - s.mid_n) * sc;
    g.fillStyle = '#050E21'; g.fillRect(x0, y0, w, w); g.strokeStyle = 'rgba(234,227,210,.3)'; g.lineWidth = 1.5; g.strokeRect(x0, y0, w, w);
    g.save(); g.beginPath(); g.rect(x0, y0, w, w); g.clip();
    g.beginPath(); s.ellipse.forEach(([e, n], i) => (i ? g.lineTo(X(e), Y(n)) : g.moveTo(X(e), Y(n)))); g.closePath(); g.fillStyle = 'rgba(189,239,255,.16)'; g.fill(); g.strokeStyle = '#EAE3D2'; g.lineWidth = 2; g.stroke();
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 3; const mx = X(s.mid_e), my = Y(s.mid_n); g.beginPath(); g.moveTo(mx - 9, my); g.lineTo(mx + 9, my); g.moveTo(mx, my - 9); g.lineTo(mx, my + 9); g.stroke();
    g.fillStyle = '#BDEFFF'; g.beginPath(); g.arc(X(s.fix[0]), Y(s.fix[1]), 5, 0, 7); g.fill(); g.restore();
    g.strokeStyle = '#EAE3D2'; g.lineWidth = 2; g.beginPath(); g.moveTo(x0 + 10, y0 + w - 12); g.lineTo(x0 + 10 + sc * 0.5, y0 + w - 12); g.stroke();
    g.fillStyle = '#EAE3D2'; g.textAlign = 'left'; g.font = '500 20px "Barlow Condensed", sans-serif'; g.fillText('500 m', x0 + 16 + sc * 0.5, y0 + w - 12);
  }
}

// ================================================================================================ radar image
const SAR_ORDER = ['pass', 'spot', 'wake', 'ghosts', 'fakes', 'locate', 'height'];
const SAR_NAMES = { pass: 'Pass', spot: 'Spot', wake: 'Wake', ghosts: 'Ghosts', fakes: 'Fakes', locate: 'Locate', height: 'Height' };
const WHEEL = [[128, 219, 255], [255, 13, 89], [255, 143, 10], [128, 219, 255]];      // the turn of colour the chart gives a phase
const wheel = (x) => { const t = (((x % 1) + 1) % 1) * 3, i = Math.min(2, Math.floor(t)), f = t - i; return `rgb(${WHEEL[i].map((c, k) => Math.round(c + (WHEEL[i + 1][k] - c) * f)).join(',')})`; };

export class Sar extends Scene {
  speeds = [1, 2, 3, 6]; speed = 3; loop = false; v = 'pass'; pickTop = true;

  constructor(world, data, assets) {
    super(world, data);
    const d = data, w = world, tr = d.track, sw = d.swath, M = d.more; this.assets = assets; this.plans = {}; this.labels = [];
    this.only = Object.fromEntries(SAR_ORDER.map((k) => [k, []]));
    const own = (keys, o) => { for (const k of keys) this.only[k].push(o); return o; };
    const label = (keys, html, cls, pos) => { const t = this.tag(html, cls, pos); this.labels.push([keys, t]); return t; };
    this.end = tr.n_start + d.pass_s * tr.speed_kms; this.jamAt = (d.jammer.n - tr.n_start) / tr.speed_kms;
    const strip = SAR_ORDER.filter((k) => k !== 'locate');            // the scenarios flown on the strait pass's own track
    own(strip, this.add(w.line([this.orbit(tr.n_start), this.orbit(this.end)], { color: HEX.ice, width: 1.1, opacity: 0.3 })));
    own(strip, this.add(w.line([at(tr.e, tr.n_start, 0.01), at(tr.e, this.end, 0.01)], { color: HEX.ice, width: 1, opacity: 0.22, dashed: true, dash: 7, gap: 7 })));
    for (const e of [sw.e0, sw.e1]) own(strip, this.add(w.line([at(e, tr.n_start + 20, 0.01), at(e, this.end - 20, 0.01)], { color: HEX.ice, width: 1, opacity: 0.16 })));
    this.sat = this.add(w.marker('sat', HEX.ice, 13, 1.5)); this.satTag = this.tag('Radar satellite', 'ice');
    this.plumb = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.25, dashed: true, dash: 5, gap: 5 }));
    this.front = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 2.2, gain: 1.6 }));
    this.rays = [0, 1].map(() => this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.5 })));
    this.fan = this.add(new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3)),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(HEX.ice), transparent: true, opacity: 0.075, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending })));
    this.fan.frustumCulled = false;
    d.ships.forEach((s) => {                                    // only the ships the captions speak of are named: at this scale the rest would overlap
      const m = own(['pass'], this.add(w.marker('ship', HEX.magenta, 8, 1.4))); m.position.copy(at(s.e, s.n, 0.03));
      if (s.name === d.chip.ship || d.jammer.ships_hidden.includes(s.name)) label(['pass'], `Ship ${s.name}`, 'magenta', at(s.e, s.n, 0.03)).dy = s.name === d.chip.ship ? 12 : -16;
    });
    const j = own(['pass', 'fakes', 'locate'], this.add(w.marker('site', HEX.sodium, 9, 1.6))); j.position.copy(at(d.jammer.e, d.jammer.n, 0.03));
    this.jamTag = label(['pass', 'fakes', 'locate'], '', 'sodium', at(d.jammer.e, d.jammer.n, 0.03)); this.jamTag.anchor = 'left'; this.jamTag.dx = -118; this.jamTag.dy = 4;
    own(['pass'], this.add(w.ring(d.chip.e, d.chip.n, 7, { color: HEX.ice, width: 1.6, opacity: 0.85 })));
    if (!M) return;
    const S = M.spot, n0 = S.n - S.aperture_km / 2;                     // where the spotlight dwell begins
    this.n0 = n0; this.mk = {};
    own(['spot'], this.add(w.ring(S.e, S.n, 4, { color: HEX.ice, width: 1.6, opacity: 0.9 })));
    label(['spot'], `Ships at anchor<small>${fmt(S.across_m, 0)} m of water</small>`, 'ice', at(S.e, S.n, 0.03)).dy = 14;
    this.hold = own(['spot'], this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1.8, gain: 1.6 })));
    this.began = own(['spot'], this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.5, dashed: true, dash: 5, gap: 5 })));
    const K = M.wake, kp = at(K.e, K.n, 0.03), hd = K.heading_deg * RAD;
    const km = own(['wake'], this.add(w.marker('ship', HEX.magenta, 10, 1.5))); km.position.copy(kp);
    own(['wake'], this.add(w.ring(K.e, K.n, 5, { color: HEX.ice, width: 1.6, opacity: 0.9 })));
    label(['wake'], `Ship under way<small>${fmt(K.speed_kn, 0)} knots, heading ${String(Math.round(K.heading_deg)).padStart(3, '0')}</small>`, 'magenta', kp).dy = 14;
    own(['wake'], this.add(w.line([kp, at(K.e + 30 * Math.sin(hd), K.n + 30 * Math.cos(hd), 0.02)], { color: HEX.magenta, width: 1.3, opacity: 0.7, dashed: true, dash: 3, gap: 3 })));
    const G = M.ghosts;
    if (G) {                                                            // a ship at anchor, and the copies its sidelobes draw up and down the track
      const gp = at(G.e, G.n, 0.03), gm = own(['ghosts'], this.add(w.marker('ship', HEX.magenta, 10, 1.5))); gm.position.copy(gp);
      own(['ghosts'], this.add(w.ring(G.e, G.n, 4, { color: HEX.ice, width: 1.6, opacity: 0.9 })));
      this.ghostTag = label(['ghosts'], '', 'magenta', gp); this.ghostTag.dy = 14;     // at this scale 5 km is a few pixels: one label speaks for all three
      this.ghostMarks = [-1, 1].map((s) => {
        const q = at(G.e, G.n + s * G.offset_km, 0.03), m = own(['ghosts'], this.add(w.marker('ship', HEX.ice, 7, 0.9))); m.position.copy(q);
        return [m, own(['ghosts'], this.add(w.line([gp, q], { color: HEX.ice, width: 1.1, opacity: 0.55 })))];
      });
    }
    const F = M.fakes;
    own(['fakes'], this.add(w.ring(F.e, F.n, 5, { color: HEX.ice, width: 1.6, opacity: 0.9 })));
    label(['fakes'], `Close-up<small>${fmt(F.across_m / 1000, 1)} km of open water</small>`, 'ice', at(F.e, F.n, 0.03)).dy = 16;
    const Lc = M.locate;
    if (Lc) {                                                           // two passes of another satellite, each with its stripe, and where they cross
      const g = (q, h = 0.02) => at(q[0], q[1], h), sky = (q) => new THREE.Vector3(q[0], Lc.alt_km, -q[1]);
      this.locs = Lc.passes.map((P) => {
        own(['locate'], this.add(w.line(P.track.map(sky), { color: HEX.ice, width: 1.1, opacity: 0.3 })));
        own(['locate'], this.add(w.line(P.corners.map((q) => g(q)), { color: HEX.ice, width: 1, opacity: 0.3, closed: true })));
        const [s0, s1] = P.stripe.map((q) => [q[0], q[1]]), dx = s1[0] - s0[0], dy = s1[1] - s0[1];
        const far = own(['locate'], this.add(w.line([g([s0[0] - 0.6 * dx, s0[1] - 0.6 * dy], 0.03), g([s1[0] + 0.6 * dx, s1[1] + 0.6 * dy], 0.03)], { color: HEX.sodium, width: 1.1, opacity: 0.55, dashed: true, dash: 4, gap: 4 })));
        const line = own(['locate'], this.add(w.line([g(s0, 0.04), g(s1, 0.04)], { color: HEX.sodium, width: 3, gain: 1.7 })));
        return { line, far };
      });
      this.found = own(['locate'], this.add(w.ring(Lc.found[0], Lc.found[1], 4, { color: HEX.ice, width: 1.8, opacity: 0.95 })));
    }
    const P = M.height.profile;
    if (P) own(['height'], this.add(w.line([at(P.e[0], P.n, 0.02), at(P.e[P.e.length - 1], P.n, 0.02)], { color: HEX.bone, width: 1.2, opacity: 0.5, dashed: true, dash: 4, gap: 4 })));
  }

  get M() { return this.d.more?.[this.v]; }
  get duration() { if (this.v === 'pass' || !this.d.more) return this.d.duration; this.plan(); return this.mk[this.v].end; }
  set duration(x) { /* each scenario has its own length */ }
  get big() { return ['spot', 'wake', 'ghosts', 'fakes', 'locate'].includes(this.v); }             // the close-up is the point: give it room
  get home() {
    return { pass: { pos: [-960, 800, 1180], target: [-80, 230, 0] }, spot: { pos: [-760, 610, 1150], target: [6, 150, 231] }, wake: { pos: [-820, 640, 1040], target: [3, 150, 126] },
      ghosts: { pos: [-790, 625, 1095], target: [5, 150, 180] },
      fakes: { pos: [-960, 800, 1180], target: [40, 160, 90] }, locate: { pos: [-760, 900, 900], target: [10, 220, -60] }, height: { pos: [-170, 190, 210], target: [100, 0, -10] } }[this.v];
  }

  orbit(n) { return new THREE.Vector3(this.d.track.e, this.d.track.alt_km, -n); }        // true height: the satellite is not stretched like the relief
  show(on) { super.show(on); if (!on) { this.world.radar(null); this.world.fringes(null); this.world.rise(1); } }
  mark(name) { this.plan(); return this.mk[this.v]?.[name] ?? 0; }      // a moment of the current scenario, by name: its captions set the pace
  ticks() { this.plan(); return this.v === 'pass' ? [{ t: this.jamAt, cls: 'jam' }, { t: this.d.pass_s, cls: 'track' }] : Object.entries(this.mk[this.v] ?? {}).filter(([k]) => k !== 'end' && k !== 'n0' && k !== 'dwell').map(([k, t]) => ({ t, cls: k === 'noise' ? 'jam' : 'track' })); }
  frameAt(t) { const d = this.d; return t < d.pass_s + 3 ? 0 : Math.min(d.chip.frames.length - 1, Math.floor((t - d.pass_s - 3) / 8.5)); }
  spotFrame(t) { const K = this.mk.spot, u = (t - K.dwellAt) / K.dwell; return u < 0.45 ? 0 : u < 0.72 ? 1 : 2; }

  update(t) {
    const d = this.d, v = this.v, tr = d.track, sw = d.swath, W = this.world, M = d.more, A = this.assets.more ?? {}, step = this.step(t);
    for (const list of Object.values(this.only)) for (const o of list) o.visible = false;
    for (const o of this.only[v]) o.visible = true;
    for (const [keys, tag] of this.labels) tag.show = keys.includes(v);
    if (v === 'locate') { this.locUpdate(t); return; }
    let n, over, front, image = this.assets.image.tex, dwell = false;
    const K = this.mk[v], kms = tr.speed_kms;
    if (v === 'spot') { dwell = t >= K.dwellAt; over = t < K.dwellAt + K.dwell; n = dwell ? this.n0 + M.spot.aperture_km * clamp((t - K.dwellAt) / K.dwell, 0, 1) : this.n0 - (K.dwellAt - t) * kms; front = n; }
    else if (v === 'height') { over = t >= K.second && t < K.second + d.pass_s; n = tr.n_start + clamp(t - K.second, 0, d.pass_s) * kms; front = 1e6; image = A.clean?.tex ?? image; }
    else if (v === 'wake' || v === 'fakes' || v === 'ghosts') { n = Math.min(K.n0 + t * kms, this.end); over = n < this.end; front = over ? n : 1e6; }
    else { over = t < d.pass_s; n = tr.n_start + Math.min(t, d.pass_s) * kms; front = over ? n : 1e6; }
    const p = this.orbit(n), a = at(sw.e0, n, 0.02), b = at(sw.e1, n, 0.02), fan = this.fan.geometry.attributes.position;
    this.sat.position.copy(p); this.satTag.pos.copy(p); setSeg(this.plumb, p, at(tr.e, n, 0.01));
    if (dwell) {
      const q = at(M.spot.e, M.spot.n, 0.03), p0 = this.orbit(this.n0); setSeg(this.hold, p, q); setSeg(this.began, p0, q);
      fan.setXYZ(0, q.x, q.y, q.z); fan.setXYZ(1, p0.x, p0.y, p0.z); fan.setXYZ(2, p.x, p.y, p.z);
    } else { setSeg(this.front, a, b); setSeg(this.rays[0], p, a); setSeg(this.rays[1], p, b); fan.setXYZ(0, p.x, p.y, p.z); fan.setXYZ(1, a.x, a.y, a.z); fan.setXYZ(2, b.x, b.y, b.z); }
    fan.needsUpdate = true;
    for (const o of [this.front, ...this.rays]) o.visible = over && !dwell;
    this.fan.visible = over || dwell;
    if (this.hold) this.hold.visible = this.began.visible = v === 'spot' && dwell;
    W.radar(image, sw.e0, sw.e1, front);
    if (v === 'height') { W.fringes(A.fringes?.tex ?? null, t < K.second ? -1e6 : t < K.second + d.pass_s ? n : 1e6); W.rise(smooth(clamp((t - K.rise) / 24, 0, 1))); } else { W.fringes(null); W.rise(1); }
    this.satTag.set(v === 'height' ? `Second pass<small>${fmt(M.height.baselines_m[M.height.baselines_m.length - 1], 1)} m to the side</small>` : v === 'spot' && dwell ? 'Radar satellite<small>holding its beam on the ships</small>' : 'Radar satellite');
    if (this.ghostMarks) {
      for (const [m, line] of this.ghostMarks) m.visible = line.visible = v === 'ghosts' && step >= 1;
      const G = M.ghosts; this.ghostTag.set(step >= 1 ? `Ship at anchor<small>and two copies, ${fmt(G.offset_km, 1)} km up and down the track</small>` : `Ship at anchor<small>${fmt(G.length_m, 0)} m long</small>`);
    }
    if (v === 'fakes') {
      const F = M.fakes;
      this.jamTag.set(step < 1 ? 'Jammer site<small>silent</small>' : step < 2 ? `Noise jammer<small>${fmt(F.noise_w / 1000, 0)} kW effective</small>` : `Repeater<small>${fmt(F.repeater_w * 1000, 0)} mW for each false ship</small>`);
    } else this.jamTag.set(`Jammer<small>${fmt(d.jammer.erp_w / 1000, 0)} kW effective</small>`);
  }

  locAt(t) {                                                          // which pass is flying, and how far along its strip
    const Lc = this.d.more.locate, K = this.mk.locate, k = t < K.second ? 0 : 1;
    return { k, s: clamp((t - (k ? K.second : 0) - 2) * Lc.speed_kms, 0, Lc.length_km) };
  }

  locUpdate(t) {
    const Lc = this.d.more.locate, K = this.mk.locate, W = this.world, { k, s } = this.locAt(t), P = Lc.passes[k], f = s / Lc.length_km;
    const mix = (q0, q1) => [q0[0] + (q1[0] - q0[0]) * f, q0[1] + (q1[1] - q0[1]) * f], C = P.corners;
    const tr = mix(P.track[0], P.track[1]), p = new THREE.Vector3(tr[0], Lc.alt_km, -tr[1]), na = mix(C[0], C[1]), fa = mix(C[3], C[2]);
    const a = at(na[0], na[1], 0.02), b = at(fa[0], fa[1], 0.02), fan = this.fan.geometry.attributes.position, over = s > 0 && s < Lc.length_km;
    this.sat.position.copy(p); this.satTag.pos.copy(p); setSeg(this.plumb, p, at(tr[0], tr[1], 0.01));
    setSeg(this.front, a, b); setSeg(this.rays[0], p, a); setSeg(this.rays[1], p, b);
    fan.setXYZ(0, p.x, p.y, p.z); fan.setXYZ(1, a.x, a.y, a.z); fan.setXYZ(2, b.x, b.y, b.z); fan.needsUpdate = true;
    for (const o of [this.front, ...this.rays]) o.visible = over;
    this.fan.visible = over; this.hold && (this.hold.visible = this.began.visible = false);
    W.radar(null); W.fringes(null); W.rise(1);
    const crossed = t >= K.cross;
    this.locs.forEach((L, i) => { L.line.visible = i < k || (i === k && s >= Lc.passes[i].centre_km); L.far.visible = crossed; });
    this.found.visible = crossed;
    this.satTag.set(`Radar satellite<small>${P.ascending ? 'flying north, looking east' : 'another day: flying south, looking west'}</small>`);
    this.jamTag.set(crossed ? `Noise jammer<small>the stripes cross ${fmt(Lc.miss_m, 0)} m from it</small>` : `Noise jammer<small>${fmt(Lc.erp_w / 1000, 0)} kW effective</small>`);
  }

  caps() {
    const d = this.d, c = d.chip, j = d.jammer, sw = d.swath, M = d.more, v = this.v;
    if (v === 'spot') {
      const S = M.spot, dwell = 84;
      const c0 = ['A strip pass gives every place the same short look.', `Here the beam\u2019s footprint is ${fmt(S.strip_km, 1)} km wide, so a ship is lit for ${fmt(S.strip_dwell_s, 2)} s. That fixes the detail at ${fmt(S.limit_m, 0)} m along the track. A ship is a blob.`];
      const c1 = ['A spotlight pass turns the beam to stay on one patch.', `The satellite holds its antenna on these ships for ${fmt(S.dwell_s, 1)} s while it flies ${fmt(S.aperture_km, 0)} km. Seen from the ships it swings through ${fmt(S.angle_deg, 1)}\u00b0. The dwell is shown slowed down.`];
      const c2 = [`${fmt(S.aperture_km, 0)} km of flight resolves ${fmt(S.detail_m, 1)} m.`, `With ${fmt(S.bandwidth_mhz, 0)} MHz of bandwidth the range detail is ${fmt(S.range_m, 1)} m. Measured on a mooring buoy: <b>${fmt(S.measured.along_m, 2)} m</b> along the track and <b>${fmt(S.measured.range_m, 2)} m</b> in range. Hatch covers, cranes and rows of containers come apart.`];
      const t1 = this.read(c0), t2 = t1 + dwell * 0.72;
      this.mk.spot = { dwellAt: t1, sharp: t2, dwell, end: Math.max(t1 + dwell, t2 + this.read(c2)) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }];
    }
    if (v === 'wake') {
      const K = M.wake, off = fmt(Math.abs(K.shift_m), 0);
      const c0 = ['The radar places each echo along its track by its Doppler shift.', 'A point on the ground closes on the satellite and then opens. Its echo is filed under the moment the shift crosses zero: the moment the point is abeam.'];
      const c1 = [`A ship making ${fmt(K.speed_kn, 0)} knots has a Doppler shift of its own.`, `Its range opens at ${fmt(K.range_rate_ms, 1)} m/s, so its echo crosses zero ${fmt(K.early_ms, 0)} ms early and the radar draws the ship <b>${off} m</b> back along the track. The wake is water, which is going nowhere, so it stays where it is.`];
      const c2 = ['The gap between a ship and its wake gives its speed.', `Measured in the picture: ${fmt(Math.abs(K.found_shift_m), 0)} m. Times the satellite\u2019s speed over the range, that is ${fmt(K.found_rate_ms, 2)} m/s along the line of sight, or <b>${fmt(K.found_speed_kn, 1)} knots</b> along the wake. The ship is making ${fmt(K.speed_kn, 0)}.`];
      const t1 = this.read(c0), t2 = t1 + this.read(c1);
      this.mk.wake = { abeam: t1, speed: t2, n0: K.n - (t1 + 3) * d.track.speed_kms, end: t2 + this.read(c2) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }];
    }
    if (v === 'ghosts') {
      const G = M.ghosts, T = G.tests;
      const c0 = ['A large ship lies at anchor in open water.', `The radar\u2019s beam spans ${fmt(G.band_hz, 0)} Hz of Doppler, and it samples that Doppler with every pulse, ${fmt(G.prf_hz, 0)} times a second. The antenna\u2019s sidelobes reach beyond that band.`];
      const c1 = ['Echoes beyond the sampled band fold back in as copies.', `They are drawn <b>${fmt(G.offset_km, 2)} km</b> up and down the track, ${fmt(-G.ghost_db, 0)} dB below the ship: the ${fmt(-G.aasr_db, 0)} dB the antenna\u2019s pattern predicts. A copy of a large ship is brighter than a small real one.`];
      const c2 = [`A real ship stays put from look to look. A copy walks.`, `Split the aperture into ${G.looks} looks. The ship stays within ${fmt(Math.abs(T.ship.drift_m), 0)} m in range. The copies are made from echoes at the wrong squint, so they move <b>${fmt(Math.abs(T['ghost-'].drift_m), 0)} and ${fmt(Math.abs(T['ghost+'].drift_m), 0)} m</b>, and both are called ghosts.`];
      const t1 = this.read(c0), t2 = t1 + this.read(c1);
      this.mk.ghosts = { ghosts: t1, looks: t2, n0: G.n - (t1 + 3) * d.track.speed_kms, end: t2 + this.read(c2) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }];
    }
    if (v === 'fakes') {
      const F = M.fakes, copies = F.blobs.filter((b) => !b.real), short = copies.map((b) => b.short_km);
      const c0 = ['Two ships lie off a coast as the radar comes over.', `The close-up is ${fmt(F.across_m / 1000, 1)} km across, in a wide mode with ${fmt(F.detail_m, 0)} m of detail. So far nothing interferes.`];
      const c1 = ['Noise hides ships, and says a jammer is here.', `${fmt(F.noise_w / 1000, 0)} kW of noise leaves a large ship only ${fmt(-F.noise_js_db, 1)} dB above the hiss, and paints a stripe across the whole swath that points straight back at its source.`];
      const c2 = ['A repeater hides nothing. It adds ships.', `On another pass the site answers each pulse ${fmt(F.delay_us[0], 0)} to ${fmt(F.delay_us[1], 0)} \u00b5s late, turning in phase, so the radar draws the copies ${fmt(F.east_km[0], 1)} to ${fmt(F.east_km[1], 1)} km farther out and up and down the track. A copy gets all the gain a real echo gets, so <b>${fmt(F.repeater_w * 1000, 0)} mW</b> passes for a ${fmt(F.rcs_m2, 0)} m\u00b2 ship.`];
      const c3 = ['A second antenna shows where each echo came from.', `Mounted ${fmt(F.baseline_m, 0)} m to the side, it finds each real ship arriving from where it is drawn. The ${copies.length} copies all arrive from the repeater\u2019s range, ${fmt(Math.min(...short), 1)} to ${fmt(Math.max(...short), 1)} km short of where they are drawn.`];
      const t1 = this.read(c0), t2 = t1 + this.read(c1), t3 = t2 + this.read(c2);
      this.mk.fakes = { noise: t1, repeater: t2, antenna: t3, n0: F.jammer.n - (t1 + 4) * d.track.speed_kms, end: t3 + this.read(c3) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }, { from: t3, cap: c3 }];
    }
    if (v === 'locate') {
      const L = M.locate, [A, B] = L.passes, run = L.length_km / L.speed_kms + 4;
      const c0 = ['A jammer\u2019s stripe says where it is along the track, but not across it.', `A C-band satellite comes over flying north and looking east. ${fmt(L.erp_w / 1000, 0)} kW of noise lands ${fmt(L.js_db, 0)} dB above the ground\u2019s echo and paints a stripe right across the ${fmt(L.swath_km, 0)} km swath. The stripe\u2019s centre is a line on the ground, and the jammer is somewhere on it.`];
      const c1 = ['A pass the other way draws a second line.', `On another day the satellite comes over flying south and looking west. Its track is turned ${fmt(L.cross_deg, 0)}\u00b0 from the first, so its stripe crosses the first one.`];
      const c2 = ['Where the stripes cross is the jammer.', `Each stripe\u2019s centre is found to ${fmt(Math.abs(A.error_m), 0)} and ${fmt(Math.abs(B.error_m), 0)} m. The crossing lands <b>${fmt(L.miss_m, 0)} m</b> from the jammer, inside a 95 % ellipse ${fmt(L.axes_m[0] * 2, 0)} by ${fmt(L.axes_m[1] * 2, 0)} m. It is long because at this latitude the two tracks are only ${fmt(L.cross_deg, 0)}\u00b0 apart.`];
      const t1 = Math.max(this.read(c0), run), t2 = t1 + Math.max(this.read(c1), run);
      this.mk.locate = { second: t1, cross: t2, end: t2 + this.read(c2) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }];
    }
    if (v === 'height') {
      const H = M.height, B = H.baselines_m;
      const c0 = ['A radar image is flat. It has no heights.', 'Each echo is filed by its range and its place along the track. A peak and a plain at the same range land on one spot.'];
      const c1 = [`A second pass, ${fmt(B[B.length - 1], 1)} m to the side, turns height into colour.`, `From two places a few metres apart, the path to each hill differs by a fraction of the ${fmt(H.wavelength_cm, 1)} cm wavelength. One turn of the colours is <b>${fmt(H.fringe_m, 0)} m</b> of height. The sea does not hold still between passes, so it shows none.`];
      const c2 = ['Counting the turns gives the relief.', H.rms_m === null ? 'This sheet has no land in the swath.' : `A closer pair of passes, ${fmt(B[0], 1)} m apart, says which turn is which. With ${H.looks} samples averaged in each cell the heights come back to within <b>${fmt(H.rms_m, 0)} m</b>, on mountains ${fmt(H.peak_m, 0)} m high.`];
      const t1 = this.read(c0), t2 = t1 + Math.max(this.read(c1), d.pass_s + 2);
      this.mk.height = { second: t1, rise: t2, end: t2 + Math.max(this.read(c2), 30) + 6 };
      return [{ cap: c0 }, { from: t1, cap: c1 }, { from: t2, cap: c2 }];
    }
    return [
      { cap: [`A radar satellite images the strait in ${fmt(d.pass_s, 0)} seconds.`, `From ${fmt(d.track.alt_km, 0)} km up it looks sideways across a ${fmt(sw.far_km - sw.near_km, 0)} km swath. The picture is computed from the real relief: slopes that face the radar are bright, and the sea is dark.`] },
      { from: this.jamAt - 3, cap: ['One small jammer paints a stripe from coast to coast.', `Its noise travels one way; the echoes go there and back. So ${fmt(j.erp_w / 1000, 0)} kW of effective power lands <b>${fmt(j.js_db, 0)} dB</b> above the echo from land${j.ships_hidden.length ? `, and ship ${j.ships_hidden.join(', ')} is lost in it` : ''}. But the stripe is only ${fmt(j.lobe_km, 1)} km wide: the beam passes the jammer in a moment.`] },
      { from: d.pass_s + 3, cap: ['One echo cannot say where along the track a ship is.', `At ${fmt(c.range_km, 0)} km the beam lights a footprint ${fmt(c.aperture_km, 1)} km wide. Every scatterer on ship ${c.ship} lands in the same blur.`] },
      { from: d.pass_s + 30, cap: [`${fmt(c.aperture_km, 1)} km of flight, added in phase, resolves ${fmt(c.limit_m, 0)} m.`, `That is ${c.pulses} echoes in ${fmt(c.dwell_s, 2)} s. Measured on a lone reflector: <b>${fmt(c.measured.along_m, 1)} m</b> along the track and <b>${fmt(c.measured.range_m, 1)} m</b> in range, against ${fmt(c.theory.along_m, 1)} m and ${fmt(c.theory.range_m, 1)} m in theory.`] }];
  }
  plan() { return this.plans[this.v] ??= this.caps(); }
  caption(t) { return this.lay(t, this.plan()); }
  step(t) { return this.which(t, this.plan()); }
  get film() {
    const d = this.d, c = d.chip, M = d.more ?? {}, S = M.spot, K = M.wake, F = M.fakes, H = M.height;
    const out = { pass: [`A radar satellite images the strait in ${fmt(d.pass_s, 0)} seconds.`, 'The picture is computed from the real relief. One small jammer paints a stripe from coast to coast.'],
      focus: [`${fmt(c.aperture_km, 1)} km of flight, added in phase, resolves ${fmt(c.limit_m, 0)} m.`, `One echo smears a ship across the whole footprint. ${c.pulses} of them, lined up in phase, draw its hull.`] };
    if (!S) return out;
    return { ...out,
      spot: [`Holding the beam on one patch resolves ${fmt(S.detail_m, 1)} m.`, `The strip pass lights each ship for ${fmt(S.strip_dwell_s, 1)} s. A spotlight dwell of ${fmt(S.dwell_s, 0)} s, over ${fmt(S.aperture_km, 0)} km of flight, pulls hatches and cranes apart.`],
      wake: [`A moving ship is drawn ${fmt(Math.abs(K.shift_m), 0)} m off its own wake.`, `Its motion shifts its echo in Doppler, and the radar places echoes by Doppler. The gap gives its speed: ${fmt(K.found_speed_kn, 0)} knots.`],
      noise: ['Noise hides ships, and says a jammer is here.', `${fmt(F.noise_w / 1000, 0)} kW of noise buries the small echoes and stripes the whole swath.`],
      fakes: [`${fmt(F.repeater_w * 1000, 0)} milliwatts each buys five ships that are not there.`, 'A repeater sends each pulse back late. A second antenna gives it away: every copy arrives from the repeater\u2019s range.'],
      height: ['Two passes a few metres apart turn height into colour.', H.rms_m === null ? '' : `One turn of the colours is ${fmt(H.fringe_m, 0)} m. Counting the turns stands the relief back up, to within ${fmt(H.rms_m, 0)} m.`],
      pass1: [`It images the strait in ${fmt(d.pass_s, 0)} seconds.`, 'One small jammer paints a stripe from coast to coast.'],
      spot1: [`Holding the beam on one patch resolves ${fmt(S.detail_m, 1)} m.`, 'Hatch covers and cranes come apart.'],
      wake1: [`A moving ship is drawn ${fmt(Math.abs(K.shift_m), 0)} m off its own wake.`, `The gap gives its speed: ${fmt(K.found_speed_kn, 0)} knots.`],
      noise1: ['Noise hides ships, and gives the jammer away.', ''],
      fakes1: [`${fmt(F.repeater_w * 1000, 0)} milliwatts each buys five ships that are not there.`, 'A second antenna gives them away: all five arrive from the repeater\u2019s range.'],
      height1: ['Two passes a few metres apart turn height into colour.', H.rms_m === null ? '' : `Counting the turns stands the relief back up, to within ${fmt(H.rms_m, 0)} m.`] };
  }

  get title() {
    const M = this.M;
    return { pass: `Ship ${this.d.chip.ship} from ${fmt(this.d.chip.range_km, 0)} km, as the aperture grows`, spot: M && `Ships at anchor from ${fmt(M.range_km, 0)} km`, wake: M && `A ship under way, from ${fmt(M.range_km, 0)} km`,
      ghosts: M && `A ship and its ghosts, from ${fmt(M.range_km, 0)} km`, fakes: 'Open water beyond the jammer site', locate: 'The jammer from two passes', height: 'A slice through the mountains' }[this.v];
  }
  note() {
    const M = this.M;
    return { pass: 'The picture is 400 m across. The track runs left to right, range runs up. The dot at upper left is a lone reflector.',
      spot: M && `North is up; ${fmt(M.across_m, 0)} m across. The satellite flies north, off the left edge. Invented ships.`,
      wake: M && `North is up; ${fmt(M.across_m / 1000, 2)} km across. The V is the wake. The bright mark below it is the ship.`,
      ghosts: M && `Three patches ${fmt(M.across_m, 0)} m across, north up, on one scale: ${fmt(M.offset_km, 1)} km south, the ship, ${fmt(M.offset_km, 1)} km north. Below: each one\u2019s range in each look.`,
      fakes: M && `North is up; ${fmt(M.across_m / 1000, 1)} km across. A ring\u2019s number is the angle a second antenna measures: near zero arrives from where it is drawn.`,
      locate: M && `Each picture is ${fmt(M.length_km, 0)} km along the track, flight direction up, by ${fmt(M.swath_km, 0)} km across, farther from the satellite to the right. Then the ground around the jammer, north up.`,
      height: 'The relief along the dashed line, coloured the way the fringes colour it. Dots: the heights worked back from the fringes.' }[this.v];
  }

  readout(t) {
    const d = this.d, c = d.chip, M = this.M, v = this.v;
    if (v === 'spot') { const f = M.frames[t < this.mk.spot.dwellAt ? 0 : this.spotFrame(t)]; return [['Aperture', `${fmt(f.aperture_km, 1)} km`], ['Time on the ships', `${fmt(f.dwell_s, 2)} s`], ['Detail along the track', `${fmt(f.detail_m, 1)} m`, 'ice'], ['Detail in range', `${fmt(f.range_m, 1)} m`], ['Measured on a buoy', `${fmt(M.measured.along_m, 2)} m by ${fmt(M.measured.range_m, 2)} m`]]; }
    if (v === 'wake') return [['Ship\u2019s speed', `${fmt(M.speed_kn, 0)} kn`], ['Its range opens at', `${fmt(M.range_rate_ms, 2)} m/s`], ['Drawn off its wake by', `${fmt(Math.abs(M.shift_m), 0)} m`, 'ice'], ['Measured in the picture', `${fmt(Math.abs(M.found_shift_m), 0)} m`], ['Speed from the picture', `${fmt(M.found_speed_kn, 1)} kn`, 'ice']];
    if (v === 'ghosts') { const T = M.tests; return [['Pulse rate', `${fmt(M.prf_hz, 0)} Hz`], ['Doppler of the beam', `${fmt(M.band_hz, 0)} Hz`], ['Copies along the track', `${fmt(M.offset_km, 2)} km`, 'ice'], ['Copies below the ship', `${fmt(-M.ghost_db, 1)} dB`], ['Predicted', `${fmt(-M.aasr_db, 1)} dB`], ['Drift: ship, copies', `${fmt(Math.abs(T.ship.drift_m), 0)}, ${fmt(Math.abs(T['ghost-'].drift_m), 0)}, ${fmt(Math.abs(T['ghost+'].drift_m), 0)} m`, 'sodium']]; }
    if (v === 'fakes') { const flagged = M.blobs.filter((b) => b.flag).length; return [['Noise jammer', `${fmt(M.noise_w / 1000, 0)} kW`], ['Large ship over the noise', `${fmt(-M.noise_js_db, 1)} dB`], ['Repeater, for each false ship', `${fmt(M.repeater_w * 1000, 0)} mW`, 'sodium'], ['Phase for each km out of place', `${fmt(M.phase_per_km_deg, 1)}\u00b0`], ['Marked as copies', `${flagged} of ${M.blobs.length}`, 'sodium']]; }
    if (v === 'locate') { const [A, B] = M.passes; return [['Noise jammer', `${fmt(M.erp_w / 1000, 0)} kW`], ['Over the ground\u2019s echo', `${fmt(M.js_db, 1)} dB`, 'sodium'], ['Stripe centre errors', `${fmt(Math.abs(A.error_m), 0)} and ${fmt(Math.abs(B.error_m), 0)} m`], ['Tracks cross at', `${fmt(M.cross_deg, 0)}\u00b0`], ['Crossing from the jammer', `${fmt(M.miss_m, 0)} m`, 'ice'], ['95 % ellipse', `${fmt(M.axes_m[0] * 2, 0)} by ${fmt(M.axes_m[1] * 2, 0)} m`]]; }
    if (v === 'height') { const B = M.baselines_m; return [['Passes apart', B.map((x) => `${fmt(x, 1)} m`).reverse().join(' and ')], ['One turn of colour', `${fmt(M.fringe_m, 0)} m`, 'ice'], ['Phase noise', `${fmt(M.phase_noise_deg, 1)}\u00b0`], ['Height error', M.rms_m === null ? 'no land' : `${fmt(M.rms_m, 1)} m`, 'ice'], ['Highest ground', `${fmt(M.peak_m, 0)} m`]]; }
    const f = c.frames[this.frameAt(t)];
    return [['Echoes added', `${f.pulses} of ${c.pulses}`], ['Aperture so far', `${fmt(f.aperture_km, 2)} km`], ['Detail along the track', f.pulses > 1 ? `${fmt(f.detail_m, 0)} m` : `${fmt(f.detail_m / 1000, 1)} km`, 'ice'],
      ['Detail in range', `${fmt(c.slant_res_m / Math.sin(c.incidence_deg * RAD), 1)} m`], ['Measured on the reflector', `${fmt(c.measured.along_m, 1)} m by ${fmt(c.measured.range_m, 1)} m`],
      ['Jamming over land echo', `${fmt(d.jammer.js_db, 1)} dB`, 'sodium']];
  }

  extra(el, refresh) {
    if (!this.d.more) { el.innerHTML = ''; return; }
    el.innerHTML = `<div class="pick" role="group" aria-label="Which radar scenario to play">${SAR_ORDER.map((key) => `<button type="button" data-k="${key}" aria-pressed="${key === this.v}">${SAR_NAMES[key]}</button>`).join('')}</div>`;
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { this.v = b.dataset.k; this.extra(el, refresh); refresh(true); }));
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const v = this.v, m = 30, box = S - 2 * m, A = this.assets.more ?? {}, M = this.M, step = this.step(t);
    const picture = (sheet, k, size) => {
      if (!sheet) { g.fillStyle = 'rgba(234,227,210,.6)'; g.font = '500 24px "Barlow Condensed", sans-serif'; g.fillText('loading the picture', m + 12, m + 30); return false; }
      g.imageSmoothingEnabled = true; g.drawImage(sheet.canvas, k * size, 0, size, size, m, m, box, box);
      g.globalCompositeOperation = 'multiply'; g.fillStyle = '#BDEFFF'; g.fillRect(m, m, box, box); g.globalCompositeOperation = 'source-over';
      g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1.5; g.strokeRect(m, m, box, box); return true;
    };
    const text = (s, x, y, color = '#EAE3D2', size = 24, align = 'left') => { g.save(); g.shadowColor = '#04101F'; g.shadowBlur = 7; g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(s, x, y); g.fillText(s, x, y); g.restore(); };
    const ring = ([fx, fy], r, color, width = 3) => { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); g.arc(m + fx * box, m + fy * box, r, 0, 7); g.stroke(); };
    const bar = (f) => { g.fillStyle = 'rgba(234,227,210,.18)'; g.fillRect(m, S - m + 8, box, 5); g.fillStyle = '#BDEFFF'; g.fillRect(m, S - m + 8, Math.max(3, box * f), 5); };
    if (v === 'spot') {
      const k = t < this.mk.spot.dwellAt ? 0 : this.spotFrame(t), f = M.frames[k];
      if (picture(A.spot, k, M.size)) { text(k ? `${fmt(f.aperture_km, 1)} km of aperture: ${fmt(f.detail_m, 1)} m` : `the strip pass: ${fmt(f.detail_m, 0)} m`, m + 12, m + 30); bar(f.pulses / M.pulses); }
    } else if (v === 'wake') {
      if (picture(A.wake, 0, M.size) && step >= 1) {
        const [sx, sy] = M.marks.ship, [ix, iy] = M.marks.image, X = (f) => m + f * box;
        ring(M.marks.ship, 17, '#EAE3D2', 2.5); ring(M.marks.image, 30, '#BDEFFF');
        text('the ship is here', X(sx) + 26, X(sy) + 6); text('the radar draws it here', X(ix) + 40, X(iy) + 8, '#BDEFFF');
        const x = X(Math.min(sx, ix)) - 46; g.strokeStyle = '#BDEFFF'; g.lineWidth = 2; g.beginPath(); g.moveTo(x, X(sy)); g.lineTo(x, X(iy)); g.moveTo(x - 7, X(sy)); g.lineTo(x + 7, X(sy)); g.moveTo(x - 7, X(iy)); g.lineTo(x + 7, X(iy)); g.stroke();
        text(`${fmt(Math.abs(M.found_shift_m), 0)} m`, x - 10, (X(sy) + X(iy)) / 2 + 8, '#BDEFFF', 26, 'right');
      }
    } else if (v === 'ghosts') {
      const sheet = A.ghosts;
      if (!sheet) { picture(null); return; }
      const w3 = box / 3, top = m + 36, names = M.order, T = M.tests;
      g.imageSmoothingEnabled = true;
      names.forEach((name, k) => {
        const x = m + k * w3, real = name === 'ship';
        if (!real && step < 1) { g.fillStyle = 'rgba(4,16,31,.6)'; g.fillRect(x + 3, top, w3 - 6, w3 - 6); return; }
        g.drawImage(sheet.canvas, k * M.size, 0, M.size, M.size, x + 3, top, w3 - 6, w3 - 6);
        g.globalCompositeOperation = 'multiply'; g.fillStyle = '#BDEFFF'; g.fillRect(x + 3, top, w3 - 6, w3 - 6); g.globalCompositeOperation = 'source-over';
        g.strokeStyle = step >= 2 ? (T[name].ghost ? '#FFC53A' : '#BDEFFF') : 'rgba(234,227,210,.35)'; g.lineWidth = step >= 2 ? 3 : 1.5; g.strokeRect(x + 3, top, w3 - 6, w3 - 6);
        text(real ? 'the ship' : `${fmt(M.offset_km, 1)} km ${name === 'ghost+' ? 'north' : 'south'}`, x + w3 / 2, top - 10, real ? '#EAE3D2' : '#BDEFFF', 22, 'center');
        if (step >= 2) text(T[name].ghost ? 'ghost' : 'real', x + w3 / 2, top + w3 + 22, T[name].ghost ? '#FFC53A' : '#BDEFFF', 24, 'center');
      });
      if (step >= 1 && step < 2) text(`copies ${fmt(-M.ghost_db, 0)} dB below the ship`, m + box / 2, top + w3 + 24, '#BDEFFF', 24, 'center');
      if (step >= 2) {                                                  // where each sits in range, look by look
        const x0 = m + 70, x1 = S - m - 16, y0 = S - m - 34, y1 = top + w3 + 48, lim = 60, L = M.looks;
        const X = (i) => x0 + (x1 - x0) * i / (L - 1), Y = (o) => (y0 + y1) / 2 - (y0 - y1) / 2 * clamp(o / lim, -1, 1);
        g.fillStyle = 'rgba(189,239,255,.10)'; g.fillRect(x0, Y(M.threshold_m), x1 - x0, Y(-M.threshold_m) - Y(M.threshold_m));
        g.strokeStyle = 'rgba(234,227,210,.25)'; g.lineWidth = 1; g.strokeRect(x0, y1, x1 - x0, y0 - y1);
        for (const o of [-lim, 0, lim]) text(`${o > 0 ? '+' : ''}${o} m`, x0 - 8, Y(o) + 7, 'rgba(234,227,210,.75)', 20, 'right');
        for (let i = 0; i < L; i++) text(`${i + 1}`, X(i), y0 + 24, 'rgba(234,227,210,.75)', 20, 'center');
        text('look', x0 - 8, y0 + 24, 'rgba(234,227,210,.75)', 20, 'right');
        for (const name of names) {
          const off = T[name].offsets_m, col = T[name].ghost ? '#FFC53A' : '#BDEFFF';
          g.strokeStyle = col; g.lineWidth = 3; g.beginPath(); off.forEach((o, i) => (i ? g.lineTo(X(i), Y(o)) : g.moveTo(X(i), Y(o)))); g.stroke();
          g.fillStyle = col; for (let i = 0; i < L; i++) { g.beginPath(); g.arc(X(i), Y(off[i]), 4.5, 0, 7); g.fill(); }
        }
        text(`within \u00b1${fmt(M.threshold_m, 0)} m: real`, x0 + 10, Y(M.threshold_m) - 8, '#BDEFFF', 20);
      }
    } else if (v === 'fakes') {
      const k = Math.min(step, 2);
      if (picture(A.fakes, k, M.size)) {
        text(['two ships', `under ${fmt(M.noise_w / 1000, 0)} kW of noise`, 'five more ships', 'what the second antenna says'][step], m + 12, m + 30);
        if (step >= 3) for (const b of M.blobs) { const c = b.flag ? '#FFC53A' : '#BDEFFF'; ring(b.at, 24, c); text(`${fmt(Math.abs(b.phase_deg), 0)}\u00b0`, m + b.at[0] * box + 30, m + b.at[1] * box - 14, c, 22); }
      }
    } else if (v === 'locate') {
      const sheet = A.locate, [w0, h0] = M.size, half = box / 2;
      if (!sheet) { picture(null); return; }
      if (step < 2) {
        const { k, s } = this.locAt(t);
        M.passes.forEach((P, i) => {
          const f = i < k ? 1 : i === k ? s / M.length_km : 0, x = m + i * half + 4, wd = half - 8, top = m + 34, ht = box - 40;
          g.fillStyle = 'rgba(4,16,31,.6)'; g.fillRect(x, top, wd, ht);
          if (f > 0) {                                                  // the strip so far, from the bottom up
            g.imageSmoothingEnabled = true;
            g.drawImage(sheet.canvas, i * w0, h0 * (1 - f), w0, h0 * f, x, top + ht * (1 - f), wd, ht * f);
            g.globalCompositeOperation = 'multiply'; g.fillStyle = '#BDEFFF'; g.fillRect(x, top + ht * (1 - f), wd, ht * f); g.globalCompositeOperation = 'source-over';
          }
          g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1.5; g.strokeRect(x, top, wd, ht);
          text(P.ascending ? 'flying north' : 'flying south', x + wd / 2, top - 10, '#EAE3D2', 22, 'center');
          if (f * M.length_km >= P.centre_km) {
            const y = top + ht * (1 - P.centre_km / M.length_km);
            g.strokeStyle = '#FFC53A'; g.lineWidth = 3; g.beginPath(); g.moveTo(x - 4, y); g.lineTo(x + 12, y); g.moveTo(x + wd - 12, y); g.lineTo(x + wd + 4, y); g.stroke();
            text(`stripe at ${fmt(P.centre_km, 1)} km`, x + wd / 2, Math.min(y + 30, top + ht - 8), '#FFC53A', 22, 'center');
          }
        });
      } else {
        const R = Math.max(250, Math.ceil(M.axes_m[0] * 1.5 / 250) * 250), cx = m + box / 2, cy = m + box / 2 + 6, sc = (box / 2 - 30) / R;
        const X = (e) => cx + e * sc, Y = (n) => cy - n * sc;
        g.save(); g.beginPath(); g.rect(m, m + 10, box, box - 10); g.clip();
        g.strokeStyle = 'rgba(234,227,210,.14)'; g.lineWidth = 1;
        for (let q = -R; q <= R; q += 250) { g.beginPath(); g.moveTo(X(q), Y(-R)); g.lineTo(X(q), Y(R)); g.moveTo(X(-R), Y(q)); g.lineTo(X(R), Y(q)); g.stroke(); }
        M.passes.forEach((P) => {
          const [px, py] = P.point_m, [ux, uy] = P.dir, Lm = 3 * R;
          g.strokeStyle = '#FFC53A'; g.lineWidth = 3; g.beginPath(); g.moveTo(X(px - Lm * ux), Y(py - Lm * uy)); g.lineTo(X(px + Lm * ux), Y(py + Lm * uy)); g.stroke();
        });
        g.fillStyle = 'rgba(189,239,255,.14)'; g.strokeStyle = '#BDEFFF'; g.lineWidth = 2.5; g.beginPath();
        M.ellipse_m.forEach(([e, n], i) => (i ? g.lineTo(X(e), Y(n)) : g.moveTo(X(e), Y(n)))); g.closePath(); g.fill(); g.stroke();
        g.restore();
        g.fillStyle = '#FFC53A'; g.beginPath(); g.moveTo(X(0), Y(0) - 11); g.lineTo(X(0) + 11, Y(0)); g.lineTo(X(0), Y(0) + 11); g.lineTo(X(0) - 11, Y(0)); g.closePath(); g.fill();
        const [fe, fn] = M.found_m; g.strokeStyle = '#BDEFFF'; g.lineWidth = 3; g.beginPath(); g.moveTo(X(fe) - 9, Y(fn) - 9); g.lineTo(X(fe) + 9, Y(fn) + 9); g.moveTo(X(fe) + 9, Y(fn) - 9); g.lineTo(X(fe) - 9, Y(fn) + 9); g.stroke();
        const topE = M.ellipse_m.reduce((a, q) => (q[1] > a[1] ? q : a)), lowE = M.ellipse_m.reduce((a, q) => (q[1] < a[1] ? q : a));
        text('jammer', X(0), Math.max(Y(lowE[1]), Y(0) + 12) + 30, '#FFC53A', 24, 'center');
        text(`crossing, ${fmt(M.miss_m, 0)} m off`, X(fe), Math.min(Y(topE[1]), Y(fn) - 12) - 16, '#BDEFFF', 24, 'center');
        text(`grid ${fmt(250, 0)} m; north up`, m + 12, S - m - 10, 'rgba(234,227,210,.75)', 20);
        text('the two stripes\u2019 centre lines', m + 12, m + 30, '#FFC53A', 22);
        text('the 95 % ellipse around their crossing', m + 12, m + 56, '#BDEFFF', 22);
      }
    } else if (v === 'height') {
      const P = M.profile; if (!P) return;
      const x0 = m + 50, x1 = S - m - 6, y0 = S - m - 26, y1 = m + 40, top = Math.ceil(M.peak_m / 1000) * 1000, n = P.e.length, X = (i) => x0 + (x1 - x0) * i / (n - 1), Y = (h) => y0 - (y0 - y1) * h / top;
      for (let h = 0; h <= top; h += 1000) { g.strokeStyle = 'rgba(234,227,210,.16)'; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, Y(h)); g.lineTo(x1, Y(h)); g.stroke(); text(`${fmt(h, 0)}`, x0 - 8, Y(h) + 7, 'rgba(234,227,210,.75)', 20, 'right'); }
      text('m', x0 - 8, y1 - 16, 'rgba(234,227,210,.75)', 20, 'right');
      for (let i = 0; i < n - 1; i++) if (P.true[i] > 0) { g.fillStyle = step < 1 ? 'rgba(234,227,210,.5)' : wheel(P.true[i] / M.fringe_m); g.fillRect(X(i), Y(P.true[i]), X(i + 1) - X(i) + 0.7, y0 - Y(P.true[i])); }
      g.strokeStyle = 'rgba(234,227,210,.5)'; g.lineWidth = 1.5; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y0); g.stroke();
      if (step >= 2) { g.fillStyle = '#F6F2E6'; g.strokeStyle = '#04101F'; g.lineWidth = 1.5; for (let i = 0; i < n; i += 3) if (P.got[i] !== null) { g.beginPath(); g.arc(X(i), Y(P.got[i]), 3.4, 0, 7); g.fill(); g.stroke(); } }
      text(`${fmt(P.e[0], 0)} km east`, x0, S - m + 6, 'rgba(234,227,210,.75)', 20); text(`${fmt(P.e[n - 1], 0)} km`, x1, S - m + 6, 'rgba(234,227,210,.75)', 20, 'right');
    } else {
      const c = this.d.chip, k = this.frameAt(t), f = c.frames[k];
      g.imageSmoothingEnabled = k > 0; g.drawImage(this.assets.chip.canvas, k * c.size, 0, c.size, c.size, m, m, box, box);
      g.globalCompositeOperation = 'multiply'; g.fillStyle = '#BDEFFF'; g.fillRect(m, m, box, box); g.globalCompositeOperation = 'source-over';
      g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1.5; g.strokeRect(m, m, box, box);
      g.fillStyle = '#EAE3D2'; g.font = '500 24px "Barlow Condensed", sans-serif';
      g.fillText(k ? `${fmt(f.aperture_km, 2)} km of aperture` : 'one echo', m + 12, m + 30);
      bar(f.pulses / c.pulses);
    }
  }
}

// ================================================================================================ operations
const SHORT = { alone: 'Alone', masked: 'Low', jammed: 'Jammed', cut: 'Links', sead: 'Missiles', protected: 'Protected' };
const ORDINAL = ['first', 'second', 'third', 'fourth', 'fifth', 'sixth'];
const within = (runs, k) => !!runs && runs.some(([a, b]) => k >= a && k < b);
const num = (n) => ['no', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven', 'twelve'][n] ?? String(n);
const count = (n, one, many) => `${num(n)} ${n === 1 ? one : many}`;
const times = (n) => (n === 1 ? 'once' : n === 2 ? 'twice' : `${num(n)} times`);
const Cap1 = (x) => x.replace(/^./, (c) => c.toUpperCase());
const list = (parts) => (parts.length > 1 ? `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]}` : parts[0] ?? '');

export class Ops extends Scene {
  speeds = [5, 10, 20, 40, 80]; speed = 20; loop = false; sheet = 'coast';
  home = { pos: [50, 330, 160], target: [226, 0, -215] };
  near = { pos: [160, 130, -100], target: [258, 0, -278] };          // over the batteries, for while missiles fly

  constructor(world, data, coast, assets) {
    super(world, data);
    const d = data, w = world; this.v = 'protected'; this.domes = true; this.coast = coast; this.assets = assets; this.units = {}; this.segs = {}; this.plans = {}; this.slows = {};
    const tone = (u) => (u.role === 'gnss' || u.role === 'jammer' ? 'sodium' : u.side === 'blue' ? 'ice' : 'magenta');
    for (const u of d.units) {
      const o = this.units[u.id] = { u, p: new THREE.Vector3(), tone: tone(u) };
      o.m = this.add(w.marker(u.role === 'striker' ? 'stealth' : u.role === 'escort' ? 'fighter' : u.flies ? 'aircraft' : 'site', HEX[o.tone], u.role === 'decoy' ? 5 : u.role === 'striker' ? 12 : u.role === 'escort' ? 14 : u.flies ? 13 : 9, u.role === 'striker' || u.role === 'escort' ? 1.1 : 1.4));
      if (!u.flies) { o.p.copy(at(u.e, u.n, u.alt)); o.m.position.copy(o.p); }
      if (['S1', 'J', 'A', 'B1', 'B2', 'R1', 'R2', 'C', 'G'].includes(u.id)) o.tag = this.tag(u.name, o.tone, o.p);
      if (u.radar?.role === 'search') o.sweep = this.add(w.sweep(u.e ?? 0, u.n ?? 0, u.radar.reach_km, { beamwidthDeg: 3, glow: 0.16, ring: 50, gain: 0.9 }));
      if (u.radar?.role === 'fire') o.ring = this.add(w.ring(u.e, u.n, u.radar.engage_km, { color: HEX.magenta, width: 1.3, opacity: 0.45, dashed: true, dash: 4, gap: 4 }));
      if (u.radar) o.dome = this.add(w.dome(u.e ?? 0, u.n ?? 0, { color: HEX.magenta, gain: u.radar.role === 'fire' ? 0.8 : u.flies ? 0.3 : 0.42 }));
    }
    const U = this.units, g = U.G.u; U.C.tag.dy = -24;            // its two lines clear of the battery beside it
    this.denied = this.add(w.ring(g.e, g.n, d.rules.gnss_denied_km, { color: HEX.sodium, width: 1.2, opacity: 0.55, dashed: true, dash: 2.5, gap: 2.5 }));
    this.relay = this.add(w.marker('sat', HEX.magenta, 11, 1.3)); this.relay.position.set(95, 80, -345);      // in the sky beyond the range, where the opening view has it in frame
    this.relayTag = this.tag('Relay satellite<small>not to scale</small>', 'magenta', this.relay.position);
    for (const u of d.units) if (u.radar?.role === 'search' && !u.flies && !d.variants[d.order[0]].link[u.id]) this.add(w.line([U[u.id].p, U.C.p], { color: HEX.magenta, width: 1, opacity: 0.2 }));   // land lines
    this.routes = Object.fromEntries(Object.entries(d.routes).map(([key, r]) => [key, this.add(w.line(r.S1.e.map((e, i) => at(e, r.S1.n[i], r.S1.alt[i])).filter((_, i) => i % 6 === 0), { color: HEX.ice, width: 1.1, opacity: 0.3, dashed: true, dash: 3, gap: 3 }))]));
    const darts = (color, n, px) => Array.from({ length: n }, () => ({ m: this.add(w.marker('missile', color, px, 2.2)), trail: this.add(w.line([at(0, 0), at(0, 0, 1)], { color, width: 2, gain: 1.8 })) }));
    this.shots = darts(HEX.ice, 6, 9); this.sams = darts(HEX.magenta, 16, 8); this.kindsOf = {};       // the escorts' missiles, and the batteries'
    this.lost = Object.fromEntries(d.units.filter((u) => u.flies && u.side === 'blue').map((u) => { const m = this.add(w.marker('lost', HEX.ice, 8, 0.8)); m.visible = false; m.rotation.y = Math.PI / 4; return [u.id, m]; }));
    this.fixes = { B1: this.add(w.marker('fix', HEX.ice, 9)), B2: this.add(w.marker('fix', HEX.ice, 9)) };
    this.halo = this.add(w.marker('fix', HEX.bone, 17, 1.2)); this.halo.visible = false; this.sel = null;
    this.selTag = this.tag('', '', new THREE.Vector3()); this.selTag.show = false; this.selTag.dy = -22;
  }

  // A click on the chart selects the nearest unit within reach of the pointer, or clears the selection.
  choose(x, y) {
    let best = null, near = 30;
    for (const o of Object.values(this.units)) { if (!o.m.visible) continue; const q = this.world.screen(o.p); if (!q) continue; const d = Math.hypot(q[0] - x, q[1] - y); if (d < near) { near = d; best = o.u.id; } }
    this.sel = best; return true;
  }

  get V() { return this.d.variants[this.v]; }
  get kinds() { return this.kindsOf[this.v] ??= { arms: this.V.missiles.filter((m) => m.kind !== 'sam'), sams: this.V.missiles.filter((m) => m.kind === 'sam') }; }
  flying(t, ids = ['S1', 'S2', 'S3', 'S4', 'E1', 'E2']) { const dead = this.V.dead_at; return ids.filter((id) => dead[id] === undefined || t < dead[id]); }
  show(on) { super.show(on); this.close = false; if (!on) this.world.radar(null); }
  seg(key, opts) { return this.segs[key] ??= this.add(this.world.line([at(0, 0), at(0, 0, 1)], opts)); }
  ticks() { return this.V.events.filter((e) => ['lock', 'launch', 'kill', 'down', 'warning', 'cut'].includes(e.kind)).map((e) => ({ t: e.t, cls: ['launch', 'kill', 'cut'].includes(e.kind) ? 'jam' : 'track' })); }

  // While missiles are in the air the clock runs at a third of the chosen speed, so that they can be followed. Flights less than 40 s apart share one stretch.
  get slow() {
    return this.slows[this.v] ??= (() => {
      const spans = [], K = Math.ceil(this.d.duration) + 1, tau = new Float32Array(K + 1);
      for (const m of [...this.V.missiles].sort((a, b) => a.t0 - b.t0)) { const last = spans[spans.length - 1]; if (last && m.t0 - 8 <= last[1] + 40) last[1] = Math.max(last[1], m.t1 + 8); else spans.push([m.t0 - 8, m.t1 + 8]); }
      const pace = (t) => { for (const [a, b] of spans) if (t > a - 12 && t < b + 12) return lerp(1, 1 / 3, smooth(Math.min((t - (a - 12)) / 12, ((b + 12) - t) / 12, 1))); return 1; };
      for (let k = 0; k < K; k++) tau[k + 1] = tau[k] + 1 / pace(k + 0.5);          // scene seconds as they would pass at the full chosen speed
      return { spans, pace, tau };
    })();
  }
  pace(t) { return this.slow.pace(t); }
  stretch(t) { const tau = this.slow.tau, x = clamp(t, 0, tau.length - 2), i = Math.floor(x); return lerp(tau[i], tau[i + 1], x - i); }
  which(t, caps) {                                   // as in every scene, but a caption's reading time is counted on the slowed clock
    let start = 0, now = 0; const at_ = this.stretch(t);
    for (const [i, c] of caps.entries()) { start = Math.max(start, this.stretch(c.from ?? 0)); if (at_ < start) break; now = i; start += readSeconds(c.cap) * this.speed; }
    return now;
  }

  // A radar's reach as it is drawn: it follows the computed value over about half a second, so that a change is seen happening.
  reachOf(o, u, V, t, wall) {
    const c = V.cover[u.id], want = c[Math.min(Math.floor(t / this.d.reach_dt), c.length - 1)];
    if (o.reach === undefined) o.reach = want; else if (wall !== o.reachAt) o.reach += (want - o.reach) * (1 - Math.exp(-clamp(wall - o.reachAt, 0, 0.5) / 0.4));
    o.reachAt = wall; return o.reach;
  }

  update(t, wall) {
    const d = this.d, V = this.V, R = d.routes[V.route], U = this.units, k = t, jamming = this.jamming = !!V.jam_s && t >= V.jam_s[0] && t < V.jam_s[1];
    for (const [key, line] of Object.entries(this.routes)) line.visible = key === V.route;
    const W = this.world, spans = this.slow.spans;   // the camera goes in over the batteries while missiles fly and comes back after, unless the viewer has taken it or a film has it
    if (!W.touched && (!W.manual || W.auto) && !document.body.classList.contains('film')) {
      const close = spans.length > 0 && t >= spans[0][0] - 20 && t <= spans[spans.length - 1][1] + 10;
      if (close !== this.close) { this.close = close; W.view(close ? this.near : this.home, 3); }
    }
    for (const o of Object.values(U)) {
      const u = o.u;
      if (u.flies) {
        const P = R[u.id], x = clamp(Math.min(t, V.dead_at[u.id] ?? Infinity) / d.path_dt, 0, P.e.length - 1), i = Math.min(Math.floor(x), P.e.length - 2), f = x - i;
        o.p.copy(at(lerp(P.e[i], P.e[i + 1], f), lerp(P.n[i], P.n[i + 1], f), lerp(P.alt[i], P.alt[i + 1], f)));
        o.m.position.copy(o.p); if (o.tag) o.tag.pos.copy(o.p);
        if (P.e[i + 1] !== P.e[i] || P.n[i + 1] !== P.n[i]) o.m.rotation.y = -Math.atan2(P.e[i + 1] - P.e[i], P.n[i + 1] - P.n[i]);
      }
      o.dead = V.dead_at[u.id] !== undefined && t >= V.dead_at[u.id];
      o.on = !!u.radar && !o.dead && within(V.radiating[u.id], k);
      o.m.material.opacity = o.dead ? 0.22 : 1;
      if (this.lost[u.id]) { const mk = this.lost[u.id]; o.m.visible = !o.dead; mk.visible = o.dead; mk.position.copy(o.p); }
      if (u.role === 'decoy') o.m.visible = !!V.flags.emcon && within(V.radiating[u.id], k);
      if (u.role === 'gnss') { o.m.visible = !!V.flags.gnss; o.tag.show = o.m.visible; }
      if (u.role === 'battery') {
        // Use the recorded casualty, not the missile's intended target. A decoy can take the hit.
        o.m.visible = o.tag.show = o.ring.visible = !o.dead;
        o.ring.material.opacity = o.on ? 0.5 : 0.18;
        if (o.dead && this.sel === u.id) this.sel = null;
      }
      if (o.sweep) {
        const un = o.sweep.material.uniforms; o.sweep.visible = o.on;
        un.uAz.value = wall * 0.55 + u.id.charCodeAt(0); un.uR.value = Math.max(this.reachOf(o, u, V, t, wall), 0.5);
        if (u.flies) o.sweep.position.set(o.p.x, 0.05, o.p.z);
      }
      if (o.dome) {                                  // what it covers: its reach all round, less toward the jammer, and no lower than the relief lets it see
        o.dome.visible = this.domes && o.on && !o.dead; if (!o.dome.visible) continue;
        if (u.flies) o.dome.position.set(o.p.x, 0, o.p.z);
        if (u.radar.role === 'fire') { o.dome.shape(u.radar.engage_km, u.floors); continue; }
        const i = Math.min(Math.floor(t / d.reach_dt), V.cover[u.id].length - 1), r = Math.max(this.reachOf(o, u, V, t, wall), 1), jp = U.J.p;
        o.dome.shape(r, u.floors ?? null, jamming && V.notch[u.id][i] < r - 1 ? { deg: bearing(jp.x - o.p.x, o.p.z - jp.z), r: V.notch[u.id][i], width: 5 } : null);
      }
    }
    this.denied.visible = !!V.flags.gnss;
    this.world.radar(V.flags.gnss ? this.assets.gnss.tex : null, this.coast.window.e0, this.coast.window.e1, 1e6, HEX.sodium);   // where a receiver 150 m up loses satellite navigation
    const used = new Set(), held = { B1: 0, B2: 0 };
    this.activeLocks = [];
    for (const [key, runs] of Object.entries(V.lock)) {
      if (!within(runs, k)) continue;
      const [b, a] = key.split('|');
      if (U[b].dead) continue;           // a recorded lock interval can include the impact frame
      this.activeLocks.push([b, a]);
      held[b] += 1; used.add(key);
      setSeg(this.seg(key, { color: HEX.magenta, width: 2, gain: 1.9 }), U[b].p, U[a].p);
    }
    if (jamming) for (const id of ['R1', 'R2', 'A']) if (U[id].on) {
      const line = this.seg(`J|${id}`, { color: HEX.sodium, width: 1.6, gain: 1.4, opacity: 0.6, dashed: true, dash: 3, gap: 3 }); used.add(`J|${id}`);
      setSeg(line, U.J.p, U[id].p); line.material.dashOffset = -wall * 9;
    }
    const thin = { color: HEX.magenta, width: 1.2, opacity: 0.55 }, gone = { color: HEX.magenta, width: 1, opacity: 0.32, dashed: true, dash: 0.8, gap: 3.2 }; this.links = {};
    for (const [id, runs] of Object.entries(V.link)) {                // a sensor with a radio: straight to the command post when it can, else up to the relay satellite and down; dotted when jamming has cut it off
      const mode = this.links[id] = runs.find(([a, b]) => k >= a && k < b)?.[2] ?? 3;
      if (mode === 2) { setSeg(this.seg(`${id}|C`, thin), U[id].p, U.C.p); used.add(`${id}|C`); } else if (mode === 4) { setSeg(this.seg(`${id}|C|cut`, gone), U[id].p, U.C.p); used.add(`${id}|C|cut`); } else for (const [key, a, b] of [[`${id}|X`, U[id].p, this.relay.position], ['X|C', this.relay.position, U.C.p]]) { setSeg(this.seg(key, { ...thin, dashed: true, dash: 5, gap: 4 }), a, b); used.add(key); }
    }
    const link = this.link = this.links.A ?? 2, cutting = this.cutting = !!V.linkjam_s && t >= V.linkjam_s[0] && t < V.linkjam_s[1] && !U.J.dead;
    if (cutting) for (const [key, a, b] of [['J|C', U.J.p, U.C.p], ['J|X', U.J.p, this.relay.position]]) {   // noise at the command post's radio receiver, and up into the relay's uplink
      const line = this.seg(key, { color: HEX.sodium, width: 1.4, gain: 1.3, opacity: 0.5, dashed: true, dash: 1.5, gap: 2.5 }); used.add(key); setSeg(line, a, b); line.material.dashOffset = -wall * 9;
    }
    const heard = this.heard = d.units.filter((u) => u.radar?.role === 'search' && (this.links[u.id] ?? 1) !== 4 && !(V.dead_at[u.id] <= t));
    for (const [key, line] of Object.entries(this.segs)) line.visible = used.has(key);
    const fly = (s, m) => {                          // a missile along its track: every point a step apart, and the last where it ended
      const live = !!m && t >= m.t0 && t <= m.t1 + (m.kind === 'sam' ? 2 : 10);
      s.m.visible = s.trail.visible = live && !(m.kind !== 'sam' && t >= m.t1 && U[m.target].dead);
      if (!s.m.visible) return;
      const n = m.track.length, last = m.t0 + (n - 2) * m.step_s, x = (t - m.t0) / m.step_s;
      const j = t >= last ? n - 2 : Math.floor(x), f = t >= m.t1 ? 1 : t >= last ? (t - last) / Math.max(m.t1 - last, 1e-6) : x - j, a = m.track[j], b = m.track[j + 1];
      const p = at(lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)); s.m.position.copy(p); s.m.rotation.y = -Math.atan2(b[0] - a[0], b[1] - a[1]);
      setSeg(s.trail, at(m.track[0][0], m.track[0][1], m.track[0][2]), p);
    };
    const { arms, sams } = this.kinds;
    this.shots.forEach((s, i) => fly(s, arms[i])); this.sams.forEach((s, i) => fly(s, sams[i]));
    for (const [id, mk] of Object.entries(this.fixes)) {
      const fix = (V.fixes[id] ?? []).filter((q) => q[0] <= t).pop(); mk.visible = !!fix && t - fix[0] < 45 && !U[id].dead;
      if (mk.visible) mk.position.copy(at(fix[1], fix[2], U[id].u.alt + 0.02));
    }
    for (const id of ['R1', 'R2']) U[id].tag.set(`${U[id].u.name}<small>${U[id].on ? `sees ${fmt(V.cover[id][Math.min(Math.floor(t / d.reach_dt), V.cover[id].length - 1)], 0)} km` : 'off the air'}${this.links[id] === 4 ? ', cut off' : ''}</small>`);
    U.C.tag.set(`Command post${heard.length < 3 ? `<small>hears ${num(heard.length)} of three sensors</small>` : ''}`);
    for (const id of ['B1', 'B2']) {
      if (U[id].dead) continue;
      const left = U[id].u.sams - sams.filter((m) => m.shooter === id && m.t0 <= t).length;
      U[id].tag.set(`${U[id].u.name}<small>${!U[id].on ? 'dark' : held[id] ? `locked on ${held[id]}` : 'searching'}, ${left} missiles left</small>`);
    }
    U.J.tag.set(`Stand-off jammer<small>${jamming ? (cutting ? 'noise on the radars and the links' : 'noise on the search radars') : V.flags.jam ? 'holding its noise' : 'silent'}</small>`);
    U.A.tag.set(`Early-warning aircraft<small>${link === 2 ? 'linked by radio' : link === 4 ? 'cut off: its links are jammed' : 'linked by satellite'}</small>`);
    const up = this.flying(t, ['S1', 'S2', 'S3', 'S4']), lead = up[0] ?? 'S1';              // the strikers' label rides on the first of them still flying
    U.S1.tag.pos.copy(U[lead].p); U.S1.tag.show = up.length > 0;
    U.S1.tag.set(`Strikers<small>${up.length < 4 ? `${up.length} of 4, ` : ''}at ${fmt(R[lead].alt[Math.min(Math.floor(t / d.path_dt), R[lead].alt.length - 1)] * 1000, 0)} m</small>`);
    this.held = held;
    const so = this.sel && U[this.sel]; this.halo.visible = !!so; this.selTag.show = !!so && !so.tag;
    if (so) { this.halo.position.copy(so.p); this.selTag.pos.copy(so.p); this.selTag.set(so.u.name); this.selTag.el.className = `tag ${so.tone}`; }
  }

  told() {                                           // what each missile did, in words
    return this.kinds.arms.map((m, i) => {
      const name = this.units[m.target].u.name, miss = fmt(m.miss_m, 0);
      const what = m.outcome === 'decoy' ? 'takes a decoy' : m.outcome === 'homing' ? `homes all the way and lands ${miss} m from ${name}` : m.kill ? `lands ${miss} m from ${name}, which went dark too late` : `misses a dark ${name} by ${miss} m`;
      return `${this.kinds.arms.length === 1 ? 'It' : `The ${ORDINAL[i]}`} ${what}.`;
    });
  }

  plan() {
    const d = this.d, V = this.V, S = V.summary, all = d.variants, R = d.rules, ev = (kind) => V.events.find((e) => e.kind === kind), mins = (x) => fmt(x / 60, 0);
    const { arms, sams } = this.kinds, unit = (id) => d.units.find((u) => u.id === id), Cap = (x) => x.replace(/^./, (c) => c.toUpperCase());
    const seen = all.jammed.cover.R1.filter((x) => x > 0).sort((a, b) => a - b), reach = seen[Math.floor(seen.length / 2)];
    const intro = { alone: ['A strike package flies in at height, with nothing to help it.', 'Four strikers and two escorts cross an invented coast toward a command post behind the range. Two search radars, an early-warning aircraft and the two batteries that guard it share one picture. Each dome is what a radar covers.'],
      masked: ['The same package comes in low, through the pass.', 'Line abreast over the sea, in trail through the mountains. The relief now stands between the aircraft and most of the radars: a dome\u2019s lower edge lifts wherever hills block the view.'],
      jammed: ['A stand-off jammer fills the search radars with noise, and every aircraft tows a decoy.', `The jammer orbits over the sea and reaches the radars through their sidelobes. A radar that saw a small aircraft at ${fmt(unit('R1').radar.detect_km, 0)} km now sees it at about ${fmt(reach, 0)} km: the domes shrink, with a bite toward the jammer where no sidelobe protects them.`],
      cut: ['The jammer turns on the defender\u2019s links as well.', `It puts noise into the command post\u2019s radio receiver and into the relay satellite\u2019s uplink. A link holds while the jamming stays ${R.link_need_db} dB under its signal. At the satellite it is ${fmt(V.uplink_js_db, 0)} dB over, and at the command post up to ${fmt(Math.max(...(V.link_js?.A ?? [0]).filter((x) => x !== null)), 0)} dB over the early-warning aircraft\u2019s radio.`],
      sead: ['The escorts carry anti-radiation missiles.', 'They listen for the batteries\u2019 radars, cross two bearings to place them, and fire at whichever locks on. The missile homes on the radar\u2019s own signal.'],
      protected: ['The defender protects itself.', `Sidelobe cancellers and frequency agility win back ${R.canceller_db + R.agile_db} dB from the radar jamming, and links that hop ${R.hop_db} dB from the link jamming. A battery that sees a missile coming goes dark and lights a decoy. A ${fmt(R.gnss_erp_w, 0)} W jammer denies satellite navigation within ${fmt(R.gnss_denied_km, 0)} km, where the relief does not shadow it.`] }[this.v];
    const caps = [], w = ev('warning'), l = ev('lock'), f = ev('fire');
    const why = { alone: 'At 6,000 m nothing hides it.', masked: 'Flying low hides it from the batteries, not from a radar in the air.', jammed: `Without the jamming the defender had ${mins(all.masked.summary.warning_s)} minutes.`,
      sead: `Without the jamming the defender had ${mins(all.masked.summary.warning_s)} minutes.`, protected: `The cancellers and the agility give back most of what the jammer took: jammed, it was ${mins(all.jammed.summary.warning_s)} minutes.` }[this.v];
    if (w) caps.push({ from: w.t - 4, cap: [`${w.text}.`, `That is <b>${mins(S.warning_s)} minutes</b> before the package is over its target. ${why}`] });
    const fc = unit('B1').radar;
    if (l) caps.push({ from: l.t - 4, cap: [`${l.text}.`, l.text.includes('alone') ? `With no picture to cue it, a battery sweeps a sector: ${fc.alone_s} s to lock on, not ${fc.cue_s}. It fires ${R.sam_after_s} s later, and its missile needs that lock all the way.`
      : `It fires after holding an aircraft for ${R.sam_after_s} s inside its ${fmt(fc.engage_km, 0)} km envelope, and its missile needs that lock all the way.`] });
    const c = this.v === 'cut' && ev('cut'), back = c && (V.link.A ?? []).find(([a, , mode]) => mode === 2 && a > c.t);   // the run that adds the link jamming explains it
    if (c) {                                           // who was cut off, and the stretch where the aircraft's radio gets through again
      const off = d.units.filter((u) => (V.link[u.id] ?? []).some(([a, b, mode]) => mode === 4 && a <= c.t + 1 && c.t < b)).map((u) => (u.role === 'aew' ? 'the early-warning aircraft' : u.name));
      caps.push({ from: c.t, cap: [`${Cap(count(off.length, 'sensor is', 'sensors are'))} cut off.`, `${Cap(list(off))} still see, but nothing they see reaches the command post. One radar has a land line that no jammer can reach, and noise has that radar down to ${fmt(reach, 0)} km.`] });
    }
    if (back) {
      const P = d.routes[V.route].A, C = unit('C'); let far = 0;
      for (let q = Math.ceil(back[0] / d.path_dt); q <= Math.min(Math.floor(back[1] / d.path_dt), P.e.length - 1); q++) far = Math.max(far, Math.hypot(P.e[q] - C.e, P.n[q] - C.n, P.alt[q] - C.alt));
      caps.push({ from: back[0], cap: [`For ${count(Math.round((back[1] - back[0]) / 60), 'minute', 'minutes')} the aircraft\u2019s radio gets through.`, `It is within ${fmt(far, 0)} km of the command post, and that close its own signal beats the jammer\u2019s. Farther out it is cut off again.`] });
    }
    const n = sams.length, hits = sams.filter((m) => m.kill).length, towed = sams.filter((m) => m.outcome === 'towed').length, lostTo = (x) => sams.filter((m) => m.why === x).length;
    const wide = lostTo('lock'), dark = lostTo('dark'), dead = lostTo('destroyed'), darks = V.events.filter((e) => e.kind === 'dark').length;
    const off = sams.filter((m) => m.outcome === 'chaff' && !m.kill).length, miss = sams.filter((m) => m.outcome === 'guided' && !m.kill).length;
    const fates = [towed && count(towed, 'takes a towed decoy', 'take a towed decoy'), off && count(off, 'is thrown off by chaff', 'are thrown off by chaff'), wide && count(wide, 'flies wide when its lock breaks', 'fly wide when their locks break'), dark && count(dark, 'flies wide when its battery goes dark', 'fly wide when their battery goes dark'),
      dead && count(dead, 'flies wide when its battery is destroyed', 'fly wide when their battery is destroyed'),
      miss && count(miss, 'misses', 'miss'), hits && `${count(hits, 'passes', 'pass')} within ${R.sam_lethal_m} m and ${hits === 1 ? 'brings its aircraft' : 'bring their aircraft'} down`].filter(Boolean);
    const moral = { alone: 'At this height nothing breaks a lock, and nothing draws a missile away.', masked: 'A lock that the relief breaks wastes the missile in the air.',
      jammed: `A towed decoy answers the radar more strongly than the aircraft\u2019s own echo. Each aircraft has ${num(unit('S1').towed)}, and chaff for ${count(unit('S1').chaff, 'more missile', 'more missiles')}.`,
      cut: '', sead: '', protected: 'A battery that goes dark to dodge a missile drops its own.' }[this.v];
    if (f) caps.push({ from: f.t - 2, cap: [`${Cap(count(n, 'missile', 'missiles'))} from the batteries, ${count(S.lost.length, 'aircraft', 'aircraft')} down.`, `${Cap(list(fates))}. ${moral}`.trim()] });
    if (arms.length) caps.push({ from: arms[0].t0 - 4, cap: [`${Cap(count(arms.length, 'anti-radiation missile', 'anti-radiation missiles'))}, ${S.kills.filter((id) => id.startsWith('B')).length ? 'one radar destroyed' : 'no radar destroyed'}.`, this.told().join(' ')] });
    caps.sort((p, q) => p.from - q.from); caps.unshift({ cap: intro });
    const sp = d.spread, killed = ev('kill'), dying = killed && sams.some((m) => m.shooter === killed.target && m.t0 < killed.t && killed.t <= m.t1);
    const end = { alone: `No striker reaches the target. The defender watched the package for ${mins(S.warning_s)} minutes, and both batteries had it inside their envelopes with nothing to break a lock.`,
      masked: `${Cap(count(S.arrived, 'striker reaches', 'strikers reach'))} the target. The relief kept the batteries from seeing the package until it was close, and they still had time for ${count(n, 'shot', 'shots')}.`,
      jammed: `${S.arrived === 4 ? 'All four strikers reach' : Cap(count(S.arrived, 'striker reaches', 'strikers reach'))} the target. The noise cost the defender its warning: ${mins(S.warning_s)} minutes, down from ${mins(all.masked.summary.warning_s)}. The decoys and chaff took ${num(towed + off)} of the batteries\u2019 ${num(n)} missiles.`,
      cut: `The command post never saw the package: no warning at all. The batteries found the package themselves, ${fmt((l?.t ?? 0) - (all.jammed.events.find((e) => e.kind === 'lock')?.t ?? 0), 0)} s later, and held aircraft under lock for ${fmt(100 * (1 - S.exposure_s / all.jammed.summary.exposure_s), 0)} % less time.${sp ? ` Played ${num(sp.cut.plays)} times, ${fmt(sp.cut.home.mean, 1)} of six come home on average, against ${fmt(sp.jammed.home.mean, 1)} with the links up: the decoys were already doing most of the work.` : ''}`,
      sead: killed ? `${unit(killed.target).name} was destroyed ${fmt(killed.t - (l?.t ?? 0), 0)} s after it first locked on${dying ? ', with a missile of its own in the air' : ''}. The other battery fired ${times(sams.filter((m) => m.shooter !== killed.target).length)}.` : 'No radar was destroyed.',
      protected: `${S.lost.length ? `${Cap(count(S.lost.length, 'aircraft is', 'aircraft are'))} lost. ` : ''}The batteries went dark ${times(darks)} to dodge the escorts\u2019 missiles${dark ? `, and lost ${num(dark)} of their own doing it` : ''}. They came back on each time, and a towed decoy works once.` }[this.v];
    const home = S.home === 6 ? 'All six come home.' : S.home === 0 ? 'None of the six comes home.' : `${Cap(num(S.home))} of six come home.`, last = V.missiles.reduce((x, m) => Math.max(x, m.t1), 0);
    caps.push({ from: Math.max(S.over_target_s + 240, last + 60), cap: [home, end] });
    return caps;
  }
  caption(t) { return this.lay(t, this.plans[this.v] ??= this.plan()); }
  get film() {
    const P = this.d.variants.protected.missiles.filter((m) => m.kind !== 'sam'), down = this.d.variants.protected.summary.lost.length;
    const decoy = P.filter((m) => m.outcome === 'decoy').length, dark = P.filter((m) => m.outcome === 'memory' && !m.kill).length, hit = P.filter((m) => m.kill && m.outcome !== 'decoy');
    const parts = [decoy && count(decoy, 'takes a decoy', 'take decoys'), dark && count(dark, 'misses a radar that has gone dark', 'miss a radar that has gone dark'),
      hit.length && `${count(hit.length, 'lands', 'land')} ${fmt(hit[0].miss_m, 0)} m from its radar and destroys it`].filter(Boolean);
    const C = this.d.variants.cut, off = C ? this.d.units.filter((u) => (C.link[u.id] ?? []).some(([, , mode]) => mode === 4)).length : 0;
    return { net: ['A defender\u2019s network waits behind the range.', 'Each dome is what a radar covers. A stand-off jammer shrinks the search radars\u2019 domes and takes most of their warning away.'],
      links: ['Then it jams the links.', `Noise at the command post\u2019s radio receiver and in the relay satellite\u2019s uplink cuts off ${count(off, 'sensor', 'sensors')} of three. The batteries must search alone.`],
      shots: ['Both sides shoot.', `Of the escorts\u2019 missiles, ${list(parts)}. Dark, a battery cannot guide its own${down ? `; back on the air, it brings ${count(down, 'aircraft', 'aircraft')} down` : ''}.`] };
  }

  get title() { return 'The defender\u2019s picture: filled marks are seen'; }
  note(t) {
    const skip = this.V.linkjam_s ? ['formation', 'fix'] : ['link', 'formation', 'fix'];     // a link's comings and goings are news only once something is jamming it
    const e = this.V.events.filter((x) => x.t <= t && !skip.includes(x.kind) && !(x.kind === 'link' && x.t < this.V.linkjam_s[0])).pop();
    return e ? `${String(Math.floor(e.t / 60)).padStart(2, '0')}:${String(Math.floor(e.t % 60)).padStart(2, '0')}  ${e.text}.` : 'Nothing has happened yet.';
  }

  card(t) {                                          // the selected unit's own state, as rows for the panel
    const d = this.d, V = this.V, U = this.units, o = U[this.sel], u = o.u, k = t, name = (id) => U[id].u.name, yes = (x) => (x ? 'yes' : 'no');
    const rows = [[u.name, o.dead ? (u.flies ? 'shot down' : 'destroyed') : u.side === 'blue' ? 'attacker' : 'defender', o.tone]], { sams } = this.kinds;
    if (u.side === 'blue') {
      const by = this.activeLocks.filter(([, a]) => a === u.id).map(([b]) => name(b));
      const under = Object.entries(V.lock).filter(([key]) => key.endsWith(`|${u.id}`)).reduce((sum, [, runs]) => sum + runs.reduce((x, [a, b]) => x + Math.max(0, Math.min(b, k) - a), 0), 0);
      rows.push(['In the defender\u2019s picture', yes(within(V.picture[u.id], k))], ['Locked by', by.join(', ') || 'nobody', by.length ? 'magenta' : ''], ['Seconds under lock so far', fmt(under, 0)],
        ['Satellite navigation', within(V.denied[u.id], k) ? 'jammed' : 'working', within(V.denied[u.id], k) ? 'sodium' : '']);
      if (u.arms) rows.push(['Missiles left', `${u.arms - V.missiles.filter((m) => m.shooter === u.id && m.t0 <= t).length} of ${u.arms}`]);
      const at_ = sams.filter((m) => m.target === u.id && m.t1 <= t);
      if (V.flags.cm && u.towed) rows.push(['Towed decoy', at_.some((m) => m.outcome === 'towed') ? 'taken by a missile' : 'out'], ['Chaff left', `${u.chaff - at_.filter((m) => m.outcome === 'chaff').length} of ${u.chaff}`]);
    } else if (u.radar?.role === 'search') {
      const tracks = Object.keys(V.track).filter((key) => key.startsWith(`${u.id}|`) && within(V.track[key], k)).length, link = this.links[u.id] ? (this.links[u.id] === 2 ? 'radio' : this.links[u.id] === 4 ? 'nothing: its links are jammed' : 'relay satellite') : 'land line';
      rows.push(['Radiating', yes(o.on)], ['Sees a small aircraft at', `${fmt(V.cover[u.id][Math.min(Math.floor(t / d.reach_dt), V.cover[u.id].length - 1)], 0)} km`, this.jamming ? 'sodium' : ''], ['Tracks it holds', String(tracks)], ['Reaches the command post by', link, this.links[u.id] === 4 ? 'sodium' : '']);
    } else if (u.radar?.role === 'fire') {
      const on = this.activeLocks.filter(([b]) => b === u.id).map(([, a]) => name(a));
      rows.push(['Radar', o.dead ? 'destroyed' : o.on ? 'radiating' : 'dark', o.on ? 'magenta' : ''], ['Locked on', on.join(', ') || 'nothing'], ['Its own missiles left', `${u.sams - sams.filter((m) => m.shooter === u.id && m.t0 <= t).length} of ${u.sams}`], ['Missiles on their way to it', String(V.missiles.filter((m) => m.target === u.id && m.t0 <= t && t < m.t1).length), 'ice']);
    } else if (u.role === 'decoy') rows.push(['Radiating', yes(within(V.radiating[u.id], k))], ['Stands in for', name(u.guards)]);
    else if (u.role === 'gnss') rows.push(['Radiated power', `${fmt(d.rules.gnss_erp_w, 0)} W`], ['Denies navigation within', `${fmt(d.rules.gnss_denied_km, 0)} km`, 'sodium'], ['Shadowed by the relief', `${d.rules.gnss_shadow_pct} % of that circle`], ['Against an anti-jam antenna', `${fmt(d.rules.gnss_denied_antijam_km, 1)} km`]);
    else {
      const R = d.rules, allow = (V.flags.hop ? R.hop_db : 0) - R.link_need_db, js = V.link_js?.A?.[Math.min(Math.floor(t / d.reach_dt), (V.link_js.A?.length ?? 1) - 1)], db = (x) => `${x > 0 ? '+' : ''}${fmt(x, 0)} dB`;
      rows.push(['Hears from', this.heard.length === 3 ? 'all three sensors' : list(this.heard.map((x) => x.name)) || 'nobody', this.heard.length < 3 ? 'sodium' : '']);
      if (this.cutting) rows.push(['A link holds with jamming at', `${db(allow)} or less${V.flags.hop ? ', hopping' : ''}`], ['Jamming over the aircraft\u2019s radio', js === null || js === undefined ? 'none in sight' : db(js), js > allow ? 'sodium' : ''],
        ['Jamming in the relay\u2019s uplink', db(V.uplink_js_db), V.uplink_js_db > allow ? 'sodium' : '']);
    }
    return rows;
  }

  readout(t) {
    if (this.sel) return this.card(t);
    const d = this.d, V = this.V, S = V.summary;
    const up = this.flying(t).length;
    return [['Aircraft still flying', `${up} of 6`, up < 6 ? 'magenta' : 'ice'],
      ['Warning the defender gets', S.warning_s === null ? 'none' : `${fmt(S.warning_s / 60, 1)} min`], ['Click a unit on the chart', 'for its own state']];
  }

  extra(el, refresh) {
    const d = this.d, sp = d.spread, row = (key) => { const n = d.variants[key].summary.home, mean = sp?.[key]?.home.mean;
      return `<span>${SHORT[key]}</span><span class="b${key === this.v ? ' best' : ''}" style="width:${Math.max(1, n / 6 * 100).toFixed(1)}%">${mean === undefined ? '' : `<i style="left:${(mean / n * 100 || 0).toFixed(1)}%"></i>`}</span><span class="v">${n}${mean === undefined ? '' : `<small>${fmt(mean, 1)}</small>`}</span>`; };
    el.innerHTML = `<div class="pick${d.order.length > 5 ? ' rows' : ''}" role="group" aria-label="Which run to play">${d.order.map((key) => `<button type="button" data-k="${key}" aria-pressed="${key === this.v}">${SHORT[key]}</button>`).join('')}</div>
      <label class="check"><input type="checkbox"${this.domes ? ' checked' : ''}> Show what each radar covers</label>
      <h3>Aircraft that come home, of six</h3><div class="bars">${d.order.map(row).join('')}</div>${sp ? `<p class="fine">Bar: this play. Tick and small figure: the mean of ${Object.values(sp)[0].plays} plays with other draws.</p>` : ''}`;
    const tally = sp?.[this.v];
    if (this.V.flags.arm && tally?.plays > 0 && tally.plays_with_battery_loss !== undefined) {
      const losses = tally.plays_with_battery_loss;
      const line = document.createElement('p');
      line.className = 'fine';
      line.textContent = `At least one battery destroyed in ${losses} of ${tally.plays} simulated plays (${fmt(100 * losses / tally.plays, 0)}%).`;
      el.appendChild(line);
    }
    el.querySelector('input').addEventListener('change', (ev) => { this.domes = ev.target.checked; });
    el.querySelectorAll('button').forEach((b) => b.addEventListener('click', () => { this.v = b.dataset.k; this.extra(el, refresh); refresh(); }));
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const V = this.V, U = this.units, win = this.coast.window, m = 14, sc = (S - 2 * m) / (win.e1 - win.e0), top = (S - (win.n1 - win.n0) * sc) / 2, X = (e) => m + (e - win.e0) * sc, Y = (n) => top + (win.n1 - n) * sc, k = t;
    const P = (o) => [X(o.p.x), Y(-o.p.z)];
    g.strokeStyle = 'rgba(234,227,210,.34)'; g.lineWidth = 1.2;
    for (const line of this.coast.coast) { g.beginPath(); line.forEach(([e, n], i) => (i ? g.lineTo(X(e), Y(n)) : g.moveTo(X(e), Y(n)))); g.stroke(); }
    for (const id of ['B1', 'B2']) { const o = U[id]; if (!o.ring.visible) continue; const [x, y] = P(o); g.strokeStyle = o.on ? 'rgba(255,61,158,.55)' : 'rgba(255,61,158,.25)'; g.setLineDash(o.on ? [] : [6, 6]); g.beginPath(); g.arc(x, y, o.u.radar.engage_km * sc, 0, 7); g.stroke(); g.setLineDash([]); }
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 2;
    for (const [b, a] of this.activeLocks) { const [x0, y0] = P(U[b]), [x1, y1] = P(U[a]); g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke(); }
    for (const o of Object.values(U)) {
      const u = o.u, [x, y] = P(o);
      if (u.side === 'red') { if (u.role === 'decoy' || !o.m.visible) continue; g.fillStyle = o.dead ? 'rgba(255,61,158,.25)' : u.role === 'gnss' ? '#FFC53A' : '#FF3D9E'; g.fillRect(x - 4, y - 4, 8, 8); continue; }
      if (o.dead) { g.strokeStyle = 'rgba(189,239,255,.6)'; g.lineWidth = 2; g.beginPath(); g.moveTo(x - 5, y - 5); g.lineTo(x + 5, y + 5); g.moveTo(x + 5, y - 5); g.lineTo(x - 5, y + 5); g.stroke(); continue; }
      const seen = within(V.picture[u.id], k);
      g.beginPath(); g.arc(x, y, u.role === 'jammer' ? 6 : 5, 0, 7);
      if (seen) { g.fillStyle = '#BDEFFF'; g.fill(); g.strokeStyle = '#FF3D9E'; g.lineWidth = 2.5; g.stroke(); } else { g.strokeStyle = 'rgba(189,239,255,.6)'; g.lineWidth = 1.5; g.stroke(); }
    }
    const { arms, sams } = this.kinds, trace = (pool, shots, color) => { g.strokeStyle = color; pool.forEach((s, i) => { const q = shots[i]; if (!q || !s.m.visible) return; g.beginPath(); g.moveTo(X(q.track[0][0]), Y(q.track[0][1])); g.lineTo(X(s.m.position.x), Y(-s.m.position.z)); g.stroke(); }); };
    g.lineWidth = 2; trace(this.shots, arms, '#BDEFFF'); g.lineWidth = 1.5; trace(this.sams, sams, '#FF3D9E');
  }
}

// ================================================================================================ stand-off
export class Stand extends Scene {
  speeds = [2, 4, 8, 16]; speed = 8; loop = false; alt = 9;
  home = { pos: [-400, 380, 500], target: [20, 0, 95] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world, A = d.aircraft, thin = { color: HEX.magenta, width: 1, opacity: 0.45 };
    this.ships = d.radars.map((r) => {
      const m = this.add(w.marker('ship', HEX.magenta, 11, 1.5)), sp = at(r.e, r.n, 0.03); m.position.copy(sp);
      const tag = this.tag('', 'magenta', sp); tag.dy = 14;
      return { r, sp, tag, sweep: this.add(w.sweep(r.e, r.n, r.reach_km, { beamwidthDeg: r.beamwidth_deg, glow: 0.22, ring: 10, gain: 1.0 })), dome: this.add(w.dome(r.e, r.n, { gain: 0.3 })),
        strobe: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.sodium, width: 1.8, gain: 1.6 })),
        jam: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.sodium, width: 1.2, opacity: 0.7, dashed: true, dash: 4, gap: 4 })),
        holds: [0, 1, 2, 3].map(() => this.add(w.line([at(0, 0), at(0, 0, 1)], thin))) };
    });
    this.add(w.line(A.e.map((e, i) => at(e, A.n[i], this.alt)), { color: HEX.ice, width: 1, opacity: 0.2 }));
    this.plane = this.add(w.marker('aircraft', HEX.ice, 15, 1.5)); this.planeTag = this.tag('', 'ice'); this.planeTag.dy = -20;
    this.plumb = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.3, dashed: true, dash: 2, gap: 2 }));
    this.decoys = d.decoys.list.map((q) => {
      const n = q.e.length - 1, m = this.add(w.marker('aircraft', HEX.ice, 10, 1.4)); m.rotation.y = -Math.atan2(q.e[n] - q.e[0], q.n[n] - q.n[0]);
      return { q, m, tag: this.tag(`Decoy ${q.name}`, 'ice'), trail: this.add(w.line(q.e.map((e, i) => at(e, q.n[i], 3)), { color: HEX.ice, width: 1, opacity: 0.2 })) };
    });
    const F = d.noise.fix, lie = F.lie_deg * RAD, pts = [];
    for (let k = 0; k <= 72; k++) { const a = k / 72 * 2 * Math.PI, u = F.major_km * Math.cos(a), v = F.minor_km * Math.sin(a); pts.push(at(F.e + u * Math.sin(lie) + v * Math.cos(lie), F.n + u * Math.cos(lie) - v * Math.sin(lie), 0.06)); }
    this.ellipse = this.add(w.line(pts, { color: HEX.ice, width: 2.2, gain: 1.7 })); this.fixMark = this.add(w.marker('fix', HEX.ice, 11, 1.6)); this.fixMark.position.copy(at(F.e, F.n, 0.06));
    this.fixTag = this.tag(`Where the bearings cross<small>${fmt(F.miss_km, 1)} km from the aircraft</small>`, 'ice', at(F.e, F.n, 0.06)); this.fixTag.dy = 18;
    this.ghost = this.add(w.marker('fix', HEX.magenta, 12, 1.7)); this.ghostTag = this.tag('', 'magenta'); this.ghostTag.dy = -18;
  }

  at_(t) {                                           // where things stand at time t
    const d = this.d, A = d.aircraft, ac = d.acts, i = Math.min(Math.floor(t / d.dt), A.e.length - 2), f = clamp(t / d.dt - i, 0, 1);
    const W = d.walk, u = (t - ac.walk[0]) / (ac.walk[1] - ac.walk[0]), walk = u >= 0 && u < 1, T = W.t[W.t.length - 1], kw = walk ? Math.min(Math.round(u * T / (W.t[1] - W.t[0])), W.t.length - 1) : -1;
    return { i, e: lerp(A.e[i], A.e[i + 1], f), n: lerp(A.n[i], A.n[i + 1], f), heading: A.heading[i], noise: t >= ac.noise[0] && t < ac.noise[1], fixed: t >= d.noise.fix_t && t < ac.noise[1],
      walk, kw, tw: walk ? u * T : 0, decoys: t >= ac.decoys[0], k0: Math.round(ac.decoys[0] / d.dt) };
  }
  ticks() { const ac = this.d.acts; return [{ t: ac.noise[0], cls: 'jam' }, { t: ac.walk[0], cls: 'track' }, { t: ac.decoys[0], cls: 'track' }]; }

  update(t, wall) {
    const s = this.shown = this.at_(t), d = this.d, p = at(s.e, s.n, this.alt), W = d.walk;
    this.plane.position.copy(p); this.plane.rotation.y = -s.heading * RAD; this.planeTag.pos.copy(p); setSeg(this.plumb, p, at(s.e, s.n, 0.03));
    this.planeTag.set(`Jamming aircraft<small>${s.noise ? `${fmt(d.noise.erp_kw, 0)} kW of noise` : s.walk ? `repeating ship ${W.ship}\u2019s pulses` : s.decoys ? 'leaving' : 'quiet'}</small>`);
    for (const o of this.decoys) {
      const j = clamp(s.i - s.k0, 0, o.q.e.length - 1), q = at(o.q.e[j], o.q.n[j], 3);
      o.m.visible = o.tag.show = o.trail.visible = s.decoys; o.m.position.copy(q); o.tag.pos.copy(q); o.now = [o.q.e[j], o.q.n[j], q];
    }
    this.ships.forEach((o, idx) => {
      const r = o.r, want = r.cover_km[s.i];
      if (o.reach === undefined) o.reach = want; else if (wall !== o.wallAt) o.reach += (want - o.reach) * (1 - Math.exp(-clamp(wall - o.wallAt, 0, 0.5) / 0.4));
      o.wallAt = wall;
      const un = o.sweep.material.uniforms; un.uAz.value = wall * 0.6 + idx * 2.1; un.uR.value = Math.max(o.reach, 0.5);
      o.dome.shape(Math.max(o.reach, 1), null, s.noise ? { deg: r.bearing_deg[s.i], r: r.burn_km, width: 6 } : null);
      o.jam.visible = s.noise; if (s.noise) setSeg(o.jam, p, o.sp);
      o.strobe.visible = s.fixed; if (s.fixed) { const b = r.told_deg * RAD; setSeg(o.strobe, at(r.e, r.n, 0.05), at(r.e + 300 * Math.sin(b), r.n + 300 * Math.cos(b), 0.05)); }
      const held = r.seen[s.i] ? [p] : [];
      if (s.decoys) for (const q of this.decoys) if (Math.hypot(q.now[0] - r.e, q.now[1] - r.n) <= r.reach_km) held.push(q.now[2]);
      o.holds.forEach((ln, k) => { ln.visible = k < held.length; if (ln.visible) setSeg(ln, o.sp, held[k]); });
      o.tag.set(`Ship ${r.name}<small>${s.noise ? `covers ${fmt(r.cover_km[s.i], 0)} km` : `holds ${d.decoys.tracks[r.name][s.i]} in track`}</small>`);
    });
    this.ellipse.visible = this.fixMark.visible = this.fixTag.show = s.fixed;
    const gate = s.walk ? W.gate_m_t[s.kw] : null, r0 = this.ships[0].r;
    this.ghost.visible = this.ghostTag.show = gate !== null && gate > 150;
    if (this.ghost.visible) {
      const b = r0.bearing_deg[s.i] * RAD, far = r0.range_km[s.i] + gate / 1000, q = at(r0.e + far * Math.sin(b), r0.n + far * Math.cos(b), this.alt);
      this.ghost.position.copy(q); this.ghostTag.pos.copy(q); this.ghostTag.set(`Where ship ${W.ship} tracks it<small>${fmt(gate / 1000, 1)} km too far</small>`);
    }
  }

  plan() {
    if (this.caps) return this.caps;
    const d = this.d, N = d.noise, W = d.walk, D = d.decoys, r = d.radars, ac = d.acts, near = r[0].range_km.slice(0, ac.noise[0] / d.dt), gone = d.aircraft.gone_s;
    return this.caps = [
      { cap: ['An aircraft holds off, outside the ships\u2019 weapons.', `Three ships\u2019 search radars reach ${fmt(r[0].reach_km, 0)} km against it. It orbits ${fmt(Math.min(...near), 0)} to ${fmt(Math.max(...near), 0)} km from the nearest, and each dome that contains it holds it in track.`] },
      { from: ac.noise[0], cap: ['Its noise takes the range away, not the bearing.', `${fmt(N.erp_kw, 0)} kW of noise reaches the radars through their sidelobes and cuts what they cover to about ${fmt(N.cover_km, 0)} km: watch the domes. Toward the aircraft itself they see nothing beyond ${fmt(N.burn_km, 0)} km. But each still knows which way the noise comes from.`] },
      { from: N.fix_t, cap: ['Three bearings cross, and the range is back.', `Each ship reports the direction of its noise to ${fmt(N.sigma_deg, 1)}\u00b0. Crossed, they put the jammer in an ellipse ${fmt(2 * N.fix.major_km, 0)} km long and ${fmt(2 * N.fix.minor_km, 0)} km wide. This fix is <b>${fmt(N.fix.miss_km, 1)} km</b> off.`] },
      { from: ac.walk[0], cap: ['A repeater moves the aircraft, on the radar\u2019s own screen.', `It answers ship ${W.ship}\u2019s pulses ${fmt(W.js_db, 0)} dB stronger than the echo, then later and later. The range tracker follows the copy <b>${fmt(W.pulled_m / 1000, 1)} km</b> out in ${fmt(W.walk_s, 0)} s, and when the copy stops it is holding empty sky. Shown slowed down.`] },
      { from: ac.walk[0] + 0.55 * (ac.walk[1] - ac.walk[0]), cap: ['A tracker that takes the first return is not fooled.', `A repeater can only answer late, so its copy is always behind the echo. A tracker that follows the leading edge stays within ${fmt(W.lead_worst_m, 0)} m. So does any tracker when the copy is weaker than the echo.`] },
      { from: ac.decoys[0], cap: ['Three decoys fly in. Each looks like the aircraft.', `A repeater with ${fmt(D.gain_db, 0)} dB of gain gives a small decoy a ${fmt(D.rcs_m2, 0)} m\u00b2 echo, for ${fmt(D.power_w * 1000, 0)} mW at its closest. Each ship\u2019s picture now holds up to ${D.most} aircraft.`] },
      { from: ac.decoys[0] + 0.5 * (ac.decoys[1] - ac.decoys[0]), cap: ['The real one is leaving.', `${gone ? `By ${clock(gone)} it is out of every ship\u2019s reach. ` : ''}A radar in another band, which these repeaters do not answer, would see a bare decoy only inside ${fmt(D.bare_reach_km, 0)} km.`] }];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() {
    const d = this.d, N = d.noise, W = d.walk, D = d.decoys;
    return { noise: ['Noise takes the range away, not the bearing.', `The domes collapse. Three ships cross their bearings and place the jammer within ${fmt(N.fix.major_km, 0)} km.`],
      walk: ['A repeater moves the aircraft on the radar\u2019s own screen.', `It walks the range tracker ${fmt(W.pulled_m / 1000, 1)} km off, then leaves it holding empty sky.`],
      decoys: ['Three decoys fly in, each with a fraction of a watt.', `Every ship now tracks ${D.most} aircraft. The real one is leaving.`] };
  }

  get title() { const s = this.shown; return s?.walk ? `Ship ${this.d.walk.ship}\u2019s range tracker` : `What ship ${this.d.radars[0].name} sees, out to ${fmt(this.d.radars[0].reach_km, 0)} km`; }
  note() { return this.shown?.walk ? 'Range beyond the aircraft against time. Yellow: the repeater\u2019s copy. Magenta: the tracker\u2019s gate. Ice: a leading-edge tracker.' : 'North is up. Dots are what the radar holds; it cannot tell a decoy\u2019s echo from an aircraft\u2019s. The yellow wedge is noise.'; }
  readout(t) {
    const s = this.at_(t), d = this.d, N = d.noise, W = d.walk, D = d.decoys, r = d.radars[0];
    if (s.walk) { const g = W.gate_m_t[s.kw]; return [['Copy over echo', `${fmt(W.js_db, 0)} dB`], ['Copy moves out at', `${fmt(W.accel_g, 0)} g`], ['Tracker pulled off by', g === null ? 'lost' : `${fmt(Math.max(g, 0), 0)} m`, 'magenta'], ['Track lost after', `${fmt(W.lost_s, 0)} s`], ['Leading-edge tracker, at worst', `${fmt(W.lead_worst_m, 0)} m`, 'ice']]; }
    if (s.noise) return [['Noise', `${fmt(N.erp_kw, 0)} kW`], ['Over the radar\u2019s own noise', `${fmt(N.jn_side_db, 0)} dB`], [`Ship ${r.name} covers`, `${fmt(r.cover_km[s.i], 0)} km`, 'sodium'], ['Sees the jammer itself inside', `${fmt(r.burn_km, 0)} km`], ['Fix from three bearings', `${fmt(2 * N.fix.major_km, 0)} by ${fmt(2 * N.fix.minor_km, 0)} km`, 'ice']];
    if (s.decoys) return [['Repeater gain', `${fmt(D.gain_db, 0)} dB`], ['Its output at closest', `${fmt(D.power_w * 1000, 0)} mW`], [`In ship ${r.name}\u2019s picture`, `${D.tracks[r.name][s.i]} aircraft`, 'magenta'], ['Of them real', r.seen[s.i] ? '1' : '0', 'ice'], ['A bare decoy shows inside', `${fmt(D.bare_reach_km, 0)} km`]];
    return [['Reach against the aircraft', `${fmt(r.reach_km, 0)} km`], [`From ship ${r.name}`, `${fmt(r.range_km[s.i], 0)} km`], ['Ships that hold it', String(d.radars.filter((q) => q.seen[s.i]).length)]];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const s = this.at_(t), d = this.d, r = d.radars[0];
    const text = (str, x, y, color = '#EAE3D2', size = 22, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    if (s.walk) {
      const W = d.walk, n = W.t.length, T = W.t[n - 1], top = 5000, x0 = 70, x1 = S - 24, y0 = S - 58, y1 = 44, X = (tt) => x0 + (x1 - x0) * tt / T, Y = (m) => y0 - (y0 - y1) * m / top;
      g.lineWidth = 1; g.strokeStyle = 'rgba(234,227,210,.16)';
      for (let m = 0; m <= top; m += 1000) { g.beginPath(); g.moveTo(x0, Y(m)); g.lineTo(x1, Y(m)); g.stroke(); text(`${m / 1000} km`, x0 - 8, Y(m) + 7, 'rgba(234,227,210,.75)', 20, 'right'); }
      for (let q = 0; q <= T; q += 5) text(`${q}`, X(q), y0 + 26, 'rgba(234,227,210,.75)', 20, 'center');
      text('seconds', x1, y0 + 48, 'rgba(234,227,210,.6)', 20, 'right');
      const run = (series, color, width) => { g.strokeStyle = color; g.lineWidth = width; g.beginPath(); let pen = false; for (let k = 0; k <= s.kw; k++) { const m = series[k]; if (m === null) { pen = false; continue; } const x = X(W.t[k]), y = Y(clamp(m, -150, top)); if (pen) g.lineTo(x, y); else g.moveTo(x, y); pen = true; } g.stroke(); };
      run(W.offset_m, '#FFC53A', 5); run(W.gate_m_t, '#FF3D9E', 2.5); run(W.lead_m_t, '#BDEFFF', 2.5);
      if (s.tw > W.lost_s) text('track lost', X(W.lost_s) - 8, Y(W.pulled_m) - 40, '#FF3D9E', 22, 'right');
      return;
    }
    const cx = S / 2, cy = S / 2 + 4, R = S / 2 - 36, km = R / r.reach_km, pt = (rng, brg) => [cx + rng * km * Math.sin(brg * RAD), cy - rng * km * Math.cos(brg * RAD)];
    g.lineWidth = 1; g.strokeStyle = 'rgba(234,227,210,.2)';
    for (let q = 50; q <= r.reach_km; q += 50) { g.beginPath(); g.arc(cx, cy, q * km, 0, 7); g.stroke(); text(`${q}`, cx + 5, cy - q * km + 18, 'rgba(234,227,210,.55)', 18); }
    g.strokeStyle = 'rgba(234,227,210,.45)'; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke();
    if (s.noise) {
      const b = r.bearing_deg[s.i];
      g.fillStyle = 'rgba(255,197,58,.42)'; g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R, (b - 3 - 90) * RAD, (b + 3 - 90) * RAD); g.closePath(); g.fill();
      g.setLineDash([9, 8]); g.strokeStyle = '#FFC53A'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r.cover_km[s.i] * km, 0, 7); g.stroke(); g.setLineDash([]);
    }
    const dots = r.seen[s.i] ? [[r.range_km[s.i], r.bearing_deg[s.i]]] : [];
    if (s.decoys) for (const q of d.decoys.list) { const j = clamp(s.i - s.k0, 0, q.e.length - 1), de = q.e[j] - r.e, dn = q.n[j] - r.n, rng = Math.hypot(de, dn); if (rng <= r.reach_km) dots.push([rng, bearing(de, dn)]); }
    for (const [rng, brg] of dots) { const [x, y] = pt(rng, brg); g.fillStyle = '#FF8CC6'; g.beginPath(); g.arc(x, y, 8, 0, 7); g.fill(); }
    g.fillStyle = '#FF3D9E'; g.beginPath(); g.arc(cx, cy, 5, 0, 7); g.fill();
    text(s.noise ? 'a bearing, and no range' : s.decoys ? `${dots.length} aircraft` : dots.length ? 'one aircraft, in track' : 'nothing in reach', 24, 34);
  }
}

// ================================================================================================ formation
export class Form extends Scene {
  speeds = [0.5, 1, 2, 4]; speed = 1; loop = false; big = true; alt = 3;
  home = { pos: [-300, 170, 110], target: [-12, 0, 78] };
  near = { pos: [-92, 30, 30], target: [-18, 9, 36] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world, r = d.radar, b = d.bearing_deg * RAD; this.u = [Math.sin(b), Math.cos(b)]; this.v = [Math.cos(b), -Math.sin(b)];
    const ship = this.add(w.marker('ship', HEX.magenta, 12, 1.5)), sp = at(r.e, r.n, 0.03); ship.position.copy(sp); this.shipTag = this.tag('', 'magenta', sp); this.shipTag.dy = 14;
    this.add(w.line([sp, this.where(152, 0, 0, 0.03)], { color: HEX.ice, width: 1, opacity: 0.18, dashed: true, dash: 4, gap: 4 }));
    this.planes = [0, 1, 2, 3].map(() => this.add(w.marker('stealth', HEX.ice, 16, 1.05))); this.planes.forEach((m) => { m.rotation.y = -(d.bearing_deg + 180) * RAD; });
    this.groupTag = this.tag('', 'ice'); this.groupTag.dy = -22;
    const seg = (opts) => this.add(w.line([at(0, 0), at(0, 0, 1)], opts));
    this.edges = [0, 1].map(() => seg({ color: HEX.magenta, width: 1, opacity: 0.4 })); this.box = [0, 1, 2, 3].map(() => seg({ color: HEX.magenta, width: 1.8, gain: 1.6 }));
    this.dart = this.add(w.marker('missile', HEX.magenta, 9, 2.2)); this.trail = seg({ color: HEX.magenta, width: 2, gain: 1.8 });
  }

  where(rangeKm, alongM, acrossM, alt = this.alt) { const r = this.d.radar, R = rangeKm + alongM / 1000, c = acrossM / 1000; return at(r.e + R * this.u[0] + c * this.v[0], r.n + R * this.u[1] + c * this.v[1], alt); }
  at_(t) {                                           // which act, and how far through it
    const d = this.d, A = d.approach, f = d.flights.find((q, i) => t >= q.from - 0.6 && (i === d.flights.length - 1 || t < d.flights[i + 1].from - 0.6));
    if (!f || t < d.approach_s + 0.5) { const x = clamp(t / d.approach_s, 0, 1) * (A.range_km.length - 1), i = Math.min(Math.floor(x), A.range_km.length - 2); return { i: Math.round(x), range: lerp(A.range_km[i], A.range_km[i + 1], x - i), width: lerp(A.width_m[i], A.width_m[i + 1], x - i) }; }
    const k = clamp(Math.round((t - f.from) / (f.t[1] - f.t[0])), 0, f.t.length - 1);
    return { f, k, left: f.range_km[k], done: t >= f.to, on: f.blink_s ? Math.floor(Math.max(t - f.from, 0) / f.blink_s) % 2 : -1 };
  }
  mark(name) { return this.d.flights.find((f) => f.key === name).from; }
  ticks() { return this.d.flights.map((f) => ({ t: f.from, cls: f.blink_s ? 'jam' : 'track' })); }

  update(t) {
    const s = this.shown = this.at_(t), d = this.d, r = d.radar, W = this.world, sp = at(r.e, r.n, 0.03), half = r.beamwidth_deg / 2 * RAD;
    if (!W.touched && (!W.manual || W.auto) && !document.body.classList.contains('film') && !!s.f !== this.close) { this.close = !!s.f; W.view(s.f ? this.near : this.home, 2.5); }
    const R = s.f ? d.pair_km : s.range, spots = s.f ? [[0, -s.f.spacing_m / 2], [0, s.f.spacing_m / 2]] : d.approach.shapes[2].offsets_m;
    this.planes.forEach((m, i) => { m.visible = i < spots.length; if (m.visible) m.position.copy(this.where(R, spots[i][0], spots[i][1])); });
    const mid = this.where(R, 0, 0); this.groupTag.pos.copy(mid);
    this.edges.forEach((ln, i) => { const a = d.bearing_deg * RAD + (i ? half : -half), far = R + 6; setSeg(ln, sp, at(r.e + far * Math.sin(a), r.n + far * Math.cos(a), this.alt)); });
    const w = (s.f ? R * 1000 * 2 * Math.tan(half) : s.width) / 2, dp = Math.max(r.depth_m / 2, 60), c = [[-dp, -w], [-dp, w], [dp, w], [dp, -w]].map(([a, x]) => this.where(R, a, x));   // the radar's cell, at least thick enough to see
    this.box.forEach((ln, i) => setSeg(ln, c[i], c[(i + 1) % 4]));
    this.shipTag.set(`Tracking radar<small>${fmt(r.beamwidth_deg, 1)}\u00b0 beam, ${fmt(r.depth_m, 0)} m in range</small>`);
    this.dart.visible = this.trail.visible = !!s.f;
    if (s.f) {
      const f = s.f, start = d.pair_km - f.range_km[0], p = this.where(d.pair_km - s.left, 0, f.across_m[s.k]); this.dart.position.copy(p); this.dart.rotation.y = -d.bearing_deg * RAD; setSeg(this.trail, this.where(start, 0, 0), p);
      this.groupTag.set(`Two aircraft, ${fmt(f.spacing_m, 0)} m apart<small>${f.blink_s ? `jamming in turn, ${fmt(f.blink_s, 0)} s each` : s.left > f.split_km ? 'one target to the seeker' : 'two targets to the seeker'}</small>`);
    } else this.groupTag.set(`Four aircraft, ${fmt(d.approach.shapes[2].spacing_m / 1000, 1)} km apart<small>${fmt(s.range, 0)} km out: the radar counts ${num(d.approach.shapes[2].count[s.i])}</small>`);
  }
  show(on) { super.show(on); this.close = false; }

  plan() {
    if (this.caps) return this.caps;
    const d = this.d, r = d.radar, S = d.seeker, [tight, trail, spread] = d.approach.shapes, F = Object.fromEntries(d.flights.map((f) => [f.key, f])), C = d.curve, B = d.blink.curve;
    const left = (f) => fmt(f.split_km * 1000 / S.closing_ms, 1), share = (k) => (k < 0.2 ? 'one in six' : k < 0.29 ? 'one in four' : k < 0.42 ? 'one in three' : 'one in two'), dead = Math.max(...B.blink_s.filter((p, i) => B.kill[i] === 0));
    return this.caps = [
      { cap: ['Four aircraft. How many does the radar count?', `It tells two apart when they differ by one resolution cell: ${fmt(r.depth_m, 0)} m in range, or the width of its ${fmt(r.beamwidth_deg, 1)}\u00b0 beam, which is ${fmt(d.approach.width_m[0] / 1000, 1)} km at ${fmt(d.approach.range_km[0], 0)} km. Closer than that both ways, they are one target.`] },
      { from: d.approach_s * 0.4, cap: ['The shape of the formation decides.', `In trail ${fmt(trail.spacing_m, 0)} m apart they are four targets at any range. Abreast ${fmt(spread.spacing_m / 1000, 1)} km apart they are one until ${fmt(spread.apart_km, 0)} km. Abreast ${fmt(tight.spacing_m, 0)} m apart they stay one until ${fmt(tight.apart_km, 1)} km.`] },
      { from: F.both.from - 0.5, cap: [`${fmt(F.both.spacing_m, 0)} metres apart: one warhead reaches both.`, `A homing missile steers for where its seeker points. With both aircraft in its ${fmt(S.seeker_deg, 0)}\u00b0 beam that is the wandering middle of two echoes. It passes ${fmt(F.both.misses_m[0], 0)} m and ${fmt(F.both.misses_m[1], 0)} m from them, inside its ${fmt(S.lethal_m, 0)} m reach of each, as in ${F.both.both_of[0]} of ${F.both.both_of[1]} such flights.`] },
      { from: F.between.from - 0.5, cap: [`${fmt(F.between.spacing_m, 0)} metres apart: it goes between.`, `It can tell them apart only ${fmt(F.between.split_km * 1000, 0)} m out, with ${left(F.between)} s left. It turns for the stronger and passes <b>${fmt(F.between.miss_m, 0)} m</b> from it. Of ${C.seeds} such flights, ${share(C.kill[C.spacing_m.indexOf(F.between.spacing_m)])} brings an aircraft down.`] },
      { from: F.apart.from - 0.5, cap: [`${fmt(F.apart.spacing_m, 0)} metres apart: it picks one.`, `Now it sees two from ${fmt(F.apart.split_km, 1)} km, ${left(F.apart)} s out: time enough to turn. A pair lives through this between about ${fmt(d.band_m[0], 0)} and ${fmt(d.band_m[1], 0)} m apart: too far for one warhead, too close to be told apart in time.`] },
      { from: F.quiet.from - 0.5, cap: [`${fmt(F.quiet.spacing_m, 0)} metres is too far, unless both carry jammers.`, `Left to itself the missile is ${fmt(F.quiet.miss_m, 1)} m from one of them. But a seeker that homes on jamming sees only the jammer that is on.`] },
      { from: F.slow.from - 0.5, cap: [`They jam in turn, ${fmt(F.slow.blink_s, 0)} seconds each: too slow.`, `The missile needs about ${fmt(S.cross_s, 0)} s to cross from one aircraft to the other. Given ${fmt(F.slow.blink_s, 0)}, it settles on whichever is on and ends ${fmt(F.slow.miss_m, 1)} m from it.`] },
      { from: F.fast.from - 0.5, cap: [`${Cap1(num(F.fast.blink_s))} second each: it never arrives.`, `It turns for one, then the other, and ends ${fmt(F.fast.miss_m, 0)} m from the nearer. Over ${B.seeds} starts, no flight brings an aircraft down when the turns are ${fmt(dead, 1)} s or shorter.`] }];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() { const F = this.d.flights.find((f) => f.key === 'between'); return { between: ['Too close to tell apart, too far apart to hit both.', `To a missile\u2019s seeker two aircraft ${fmt(F.spacing_m, 0)} m apart are one target until ${fmt(F.split_km * 1000, 0)} m out. It turns too late and passes ${fmt(F.miss_m, 0)} m from the nearer.`] }; }

  get title() { return this.shown?.f ? 'The missile\u2019s last kilometres, from above' : 'What the radar counts, shape by shape'; }
  note() { return this.shown?.f ? 'Up is toward the aircraft; across is stretched. Magenta: the missile. Dots: where its seeker points. Yellow: the edges of its beam.' : 'Each square is one resolution cell, drawn at the range shown. Aircraft that share a box are one target.'; }
  readout(t) {
    const s = this.at_(t), d = this.d, S = d.seeker;
    if (!s.f) return [['Range', `${fmt(s.range, 0)} km`], ['One cell', `${fmt(d.radar.depth_m, 0)} m deep, ${s.width >= 1000 ? `${fmt(s.width / 1000, 1)} km` : `${fmt(s.width, 0)} m`} wide`], ...d.approach.shapes.map((q) => [q.label, count(q.count[s.i], 'target', 'targets'), q.count[s.i] < 4 ? 'magenta' : 'ice'])];
    const f = s.f, rows = [['Aircraft', `${fmt(f.spacing_m, 0)} m apart`], ['Range left', `${fmt(s.left, 1)} km`], f.blink_s ? ['Each jams for', `${fmt(f.blink_s, 0)} s`, 'sodium'] : ['The seeker tells them apart at', `${fmt(f.split_km * 1000, 0)} m`, s.left <= f.split_km ? 'ice' : '']];
    rows.push(['It needs to cross between them', `${fmt(S.cross_s, 1)} s`], ['Passes the nearer by', s.done ? `${fmt(f.miss_m, f.miss_m < 10 ? 1 : 0)} m` : '\u2026', s.done ? (f.kill ? 'magenta' : 'ice') : '']);
    return rows;
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const s = this.at_(t), d = this.d, text = (str, x, y, color = '#EAE3D2', size = 22, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    if (!s.f) {                                       // three strips: each formation on the radar's own grid of cells
      const H = S / 3, depth = d.radar.depth_m;
      d.approach.shapes.forEach((q, row) => {
        const y0 = row * H, cx = S / 2, cy = y0 + H / 2 + 12, xs = q.offsets_m.map((o) => o[1]), as = q.offsets_m.map((o) => o[0]), ex = Math.max(...xs) - Math.min(...xs), ea = Math.max(...as) - Math.min(...as);
        const kx = Math.min(0.45 * S / s.width, 0.8 * S / (ex + s.width)), ky = Math.min(0.2 * H / depth, 0.62 * H / (ea + depth));
        g.save(); g.beginPath(); g.rect(8, y0 + 40, S - 16, H - 46); g.clip(); g.strokeStyle = 'rgba(234,227,210,.16)'; g.lineWidth = 1;
        for (let x = cx - s.width * kx / 2; x > 0; x -= s.width * kx) { g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y0 + H); g.stroke(); }
        for (let x = cx + s.width * kx / 2; x < S; x += s.width * kx) { g.beginPath(); g.moveTo(x, y0); g.lineTo(x, y0 + H); g.stroke(); }
        for (let y = cy - depth * ky / 2; y > y0; y -= depth * ky) { g.beginPath(); g.moveTo(0, y); g.lineTo(S, y); g.stroke(); }
        for (let y = cy + depth * ky / 2; y < y0 + H; y += depth * ky) { g.beginPath(); g.moveTo(0, y); g.lineTo(S, y); g.stroke(); }
        const pts = q.offsets_m.map((o) => [cx + o[1] * kx, cy - o[0] * ky]), seen = new Array(4).fill(-1); let groups = 0;   // chains of aircraft less than a cell apart both ways
        const join = (i, gI) => { seen[i] = gI; q.offsets_m.forEach((o, j) => { if (seen[j] < 0 && Math.abs(o[0] - q.offsets_m[i][0]) < depth && Math.abs(o[1] - q.offsets_m[i][1]) < s.width) join(j, gI); }); };
        q.offsets_m.forEach((_, i) => { if (seen[i] < 0) join(i, groups++); });
        for (let gI = 0; gI < groups; gI++) { const mine = pts.filter((_, i) => seen[i] === gI), x0 = Math.min(...mine.map((p) => p[0])) - 13, x1 = Math.max(...mine.map((p) => p[0])) + 13, ya = Math.min(...mine.map((p) => p[1])) - 13, yb = Math.max(...mine.map((p) => p[1])) + 13;
          g.strokeStyle = '#FF3D9E'; g.lineWidth = 2.5; g.strokeRect(x0, ya, x1 - x0, yb - ya); }
        for (const [x, y] of pts) { g.fillStyle = '#BDEFFF'; g.beginPath(); g.arc(x, y, 5.5, 0, 7); g.fill(); }
        g.restore();
        text(q.label, 14, y0 + 28); text(count(groups, 'target', 'targets'), S - 14, y0 + 28, groups < 4 ? '#FF3D9E' : '#BDEFFF', 22, 'right');
        if (row) { g.strokeStyle = 'rgba(234,227,210,.3)'; g.beginPath(); g.moveTo(0, y0); g.lineTo(S, y0); g.stroke(); }
      });
      return;
    }
    const f = s.f, Sk = d.seeker, half = f.spacing_m / 2, span = Math.max(2.2 * half, 3 * Sk.lethal_m, 60), x0 = S / 2, top = 70, bot = S - 46, X = (m) => x0 + m / span * (S / 2 - 30), Y = (km) => top + (bot - top) * km / f.range_km[0];
    g.strokeStyle = 'rgba(234,227,210,.16)'; g.lineWidth = 1;
    for (let km = 0; km <= f.range_km[0]; km += 3) { g.beginPath(); g.moveTo(24, Y(km)); g.lineTo(S - 24, Y(km)); g.stroke(); text(`${km} km`, 28, Y(km) - 6, 'rgba(234,227,210,.6)', 18); }
    g.strokeStyle = 'rgba(255,197,58,.75)'; g.lineWidth = 1.5; g.setLineDash([7, 6]);                      // the seeker's beam at the aircraft, narrowing as it closes
    for (const side of [-1, 1]) { g.beginPath(); g.moveTo(X(0), Y(0)); const far = f.range_km[0], e = side * far * 1000 * Math.tan(Sk.seeker_deg / 2 * RAD), cut = Math.min(1, span * 0.98 / Math.abs(e)); g.lineTo(X(e * cut), Y(far * cut)); g.stroke(); }
    g.setLineDash([]);
    if (!f.blink_s) { g.strokeStyle = 'rgba(189,239,255,.5)'; g.beginPath(); g.moveTo(X(-span), Y(f.split_km)); g.lineTo(X(span), Y(f.split_km)); g.stroke(); text('told apart from here', S - 28, Y(f.split_km) + 22, 'rgba(189,239,255,.85)', 18, 'right'); }
    for (const [i, side] of [-1, 1].entries()) {
      const x = X(side * half), on = s.on === i;
      g.strokeStyle = 'rgba(255,61,158,.6)'; g.lineWidth = 1.5; g.beginPath(); g.ellipse(x, Y(0), Sk.lethal_m / span * (S / 2 - 30), 9, 0, 0, 7); g.stroke();
      g.fillStyle = on ? '#FFC53A' : '#BDEFFF'; g.beginPath(); g.moveTo(x, Y(0) + 11); g.lineTo(x - 9, Y(0) - 9); g.lineTo(x + 9, Y(0) - 9); g.closePath(); g.fill();
    }
    g.fillStyle = 'rgba(234,227,210,.38)';
    for (let k = 0; k <= s.k; k += 2) { const x = X(clamp(f.aim_m[k], -span, span)); g.fillRect(x - 1.5, Y(f.range_km[k]) - 1.5, 3, 3); }
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 3; g.beginPath();
    for (let k = 0; k <= s.k; k++) { const x = X(f.across_m[k]), y = Y(f.range_km[k]); if (k) g.lineTo(x, y); else g.moveTo(x, y); } g.stroke();
    text(`${fmt(f.spacing_m, 0)} m apart${f.blink_s ? `, jamming ${fmt(f.blink_s, 0)} s each` : ''}`, 24, 36);
    if (s.done) text(f.kill ? (Math.max(...f.misses_m) <= Sk.lethal_m ? 'both inside its reach' : `${fmt(f.miss_m, 1)} m: a hit`) : `${fmt(f.miss_m, 0)} m from the nearer: a miss`, S - 24, 36, f.kill ? '#FF3D9E' : '#BDEFFF', 22, 'right');
  }
}

// ================================================================================================ over the horizon
const STRETCH = 2.5;                                  // heights above the surface are drawn this many times true size
export class Oth extends Scene {
  speeds = [0.5, 1, 2, 4]; speed = 1; loop = false; sheet = 'pacific'; big = true;
  home = { pos: [-1500, 4400, 6200], target: [2700, -600, 900] };

  constructor(world, data, geo) {
    super(world, data);
    const d = data, w = world, r = d.radar, B = r.boresight_deg, H = r.half_sector_deg; this.R = geo.curve_km; this.lit = d.ladder.filter((q) => q.near_km !== null);
    const site = (e, n, name, dy) => { const m = this.add(w.marker('site', HEX.magenta, 9, 1.5)), p = globe(e, n, 2, this.R); m.position.copy(p); this.tag(name, 'magenta', p).dy = dy; };
    site(0, 0, 'Transmit', 14); site(r.receive_e, r.receive_n, 'Receive', -24);
    this.rays = d.rays.list.map((q) => this.add(w.line(q.km.map((km, i) => this.P(km, B, q.h[i])), q.lands ? { color: HEX.magenta, width: 1.5, gain: 1.5, opacity: 0.85 } : { color: HEX.bone, width: 1, opacity: 0.28 })));
    const arc = (range, h = 1.5, n = 40) => Array.from({ length: n + 1 }, (_, i) => this.P(range, B - H + 2 * H * i / n, h)), C = d.coverage;
    const edge = (b) => Array.from({ length: 31 }, (_, i) => this.P(C.near_km + (C.far_km - C.near_km) * i / 30, b, 1.5));
    for (const pts of [arc(C.near_km), arc(C.far_km), edge(B - H), edge(B + H)]) this.add(w.line(pts, { color: HEX.bone, width: 1.4, opacity: 0.75 }));
    this.covTag = this.tag('Potential coverage', 'roomy', this.P(C.far_km * 0.93, B + H, 1.5)); this.covTag.dy = 14;
    this.sky = this.surface(HEX.ice, 0.03, 0, 3900, B - H - 8, B + H + 8, d.iono.hmF2_km, 28); this.sky.material.blending = THREE.AdditiveBlending;
    for (const b of [B - H - 8, B + H + 8]) this.add(w.line(Array.from({ length: 41 }, (_, i) => this.P(3900 * i / 40, b, d.iono.hmF2_km)), { color: HEX.ice, width: 1, opacity: 0.28 }));
    this.add(w.line(Array.from({ length: 41 }, (_, i) => this.P(3900, B - H - 8 + (2 * H + 16) * i / 40, d.iono.hmF2_km)), { color: HEX.ice, width: 1, opacity: 0.28 }));
    this.skyTag = this.tag(`Ionosphere<small>F layer, about ${fmt(d.iono.hmF2_km, 0)} km up</small>`, 'ice', this.P(1500, B - H - 4, d.iono.hmF2_km));
    this.bands = this.lit.map((q) => this.surface(HEX.ice, 0.13, q.near_km, q.far_km, B - H, B + H));
    this.hours = Array.from({ length: 14 }, () => this.surface(HEX.ice, 0.3, 0, 1, B - H, B + H));
    this.foot = this.surface(HEX.magenta, 0.5, 0, 1, B, B + 1, 2.2); this.footTag = this.tag('', 'magenta'); this.footTag.dy = -20;
    for (const c of d.chains) { this.add(w.line(c.pts.map(([e, n]) => globe(e, n, 3, this.R)), { color: HEX.bone, width: 1.5, opacity: 0.7, dashed: true, dash: 45, gap: 45 })); const first = c.name.startsWith('First'), [e, n] = c.pts[first ? 6 : 8], t = this.tag(c.name, 'chain', globe(e, n, 3, this.R), first ? 'right' : 'left'); t.dy = first ? 12 : 0; }
    for (const q of geo.places ?? []) if (q.kind === 'land') this.tag(q.text, 'place roomy', globe(q.e, q.n, 4, this.R)).dy = 10;
    const T = d.track, tb = d.target.bearing_deg;
    this.add(w.line(Array.from({ length: 41 }, (_, i) => this.P(T.range_km[0] + (T.range_km[T.range_km.length - 1] - T.range_km[0]) * i / 40, tb, 10)), { color: HEX.ice, width: 1, opacity: 0.3, dashed: true, dash: 30, gap: 30 }));
    this.plane = this.add(w.marker('stealth', HEX.ice, 22, 1.05)); this.plane.rotation.y = -(tb + 180) * RAD; this.planeTag = this.tag('', 'ice'); this.planeTag.dy = -22;
    this.ping = this.add(w.marker('fix', HEX.ice, 15, 1.7));
  }

  P(rangeKm, bearingDeg, hKm = 0) { const b = bearingDeg * RAD; return globe(rangeKm * Math.sin(b), rangeKm * Math.cos(b), hKm * STRETCH, this.R); }
  // A piece of a shell round the globe, between two ranges and two bearings; shape() moves it.
  surface(color, opacity, r0, r1, b0, b1, h = 1.2, n = 24) {
    const geo = new THREE.BufferGeometry(), pos = new Float32Array((n + 1) * 2 * 3), idx = [];
    for (let i = 0; i < n; i++) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geo.setIndex(idx);
    const mesh = this.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: new THREE.Color(color), transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false })));
    mesh.frustumCulled = false; mesh.renderOrder = 3;
    mesh.shape = (a0, a1, c0, c1) => { for (let i = 0; i <= n; i++) { const b = c0 + (c1 - c0) * i / n, p = this.P(a0, b, h), q = this.P(a1, b, h); pos.set([p.x, p.y, p.z, q.x, q.y, q.z], 6 * i); } geo.attributes.position.needsUpdate = true; geo.computeBoundingSphere(); };
    mesh.shape(r0, r1, b0, b1); return mesh;
  }

  at_(t) {                                           // which act, and where in it
    const d = this.d, A = d.acts, L = this.lit, T = d.track, D = d.day.rows;
    if (t < A.ladder[0]) return { act: 'rays', u: clamp(t / (A.rays[1] * 0.7), 0, 1) };
    if (t < A.track[0]) { const x = clamp((t - A.ladder[0]) / (A.ladder[1] - A.ladder[0]), 0, 0.99999) * L.length, k = Math.floor(x); return { act: 'ladder', k, u: x - k }; }
    if (t < A.day[0]) { const x = clamp((t - A.track[0]) / (A.track[1] - A.track[0]), 0, 1) * (T.t.length - 1), i = Math.min(Math.floor(x), T.t.length - 2); return { act: 'track', i: Math.round(x), range: lerp(T.range_km[i], T.range_km[i + 1], x - i) }; }
    const x = clamp((t - A.day[0]) / (A.day[1] - A.day[0]), 0, 0.99999) * D.length; return { act: 'day', h: Math.floor(x) };
  }
  mark(name) { return this.d.acts[name][0]; }
  ticks() { const A = this.d.acts; return [A.ladder[0], A.track[0], A.day[0]].map((t) => ({ t, cls: 'track' })); }

  update(t, wall) {
    const s = this.shown = this.at_(t), d = this.d, r = d.radar, B = r.boresight_deg, H = r.half_sector_deg, L = this.lit, T = d.track, tb = d.target.bearing_deg;
    this.rays.forEach((ln, j) => { ln.visible = s.act === 'rays' ? j / this.rays.length < s.u : s.act === 'ladder' && d.rays.list[j].lands; ln.material.opacity = s.act === 'rays' ? (d.rays.list[j].lands ? 0.85 : 0.28) : 0.16; });
    this.sky.material.opacity = 0.03 + 0.008 * Math.sin(wall * 0.8); this.skyTag.show = s.act !== 'day';
    this.bands.forEach((m, k) => { m.visible = (s.act === 'ladder' && k <= s.k) || s.act === 'track'; if (s.act === 'ladder' && k === s.k) m.shape(L[k].near_km, L[k].far_km, B - H, B - H + 2 * H * s.u); else if (m.visible && m.part) m.shape(L[k].near_km, L[k].far_km, B - H, B + H); m.part = s.act === 'ladder' && k === s.k; m.material.opacity = s.act === 'track' ? 0.07 : 0.13; });
    const row = s.act === 'day' ? d.day.rows[s.h] : null;
    this.hours.forEach((m, k) => { m.visible = !!row && k < row.runs.length; if (m.visible) m.shape(row.runs[k][0], row.runs[k][1], B - H, B + H); });
    let f = null, centre = B;                           // the footprint: the transmit beam across the band its frequency lights
    if (s.act === 'rays') f = s.u >= 1 ? d.ladder.find((q) => q.mhz === d.rays.mhz) : null;
    else if (s.act === 'ladder') { f = L[s.k]; centre = B - H + 2 * H * s.u; }
    else if (s.act === 'track') { f = d.ladder.find((q) => q.mhz === T.mhz[s.i]) ?? null; centre = tb; }
    this.foot.visible = !!f && f.near_km !== null; this.footTag.show = this.foot.visible && s.act !== 'track';
    this.covTag.show = !document.body.classList.contains('film');                  // the film's caption is wider and says it
    if (this.foot.visible) { const half = f.tx_beam_deg / 2, c = clamp(centre, B - H + half, B + H - half); this.foot.shape(f.near_km, f.far_km, c - half, c + half); this.footTag.pos.copy(this.P((f.near_km + f.far_km) / 2, c, 2.2)); this.footTag.set(`Radar footprint<small>${fmt(f.mhz, 0)} MHz: ${fmt(f.near_km, 0)} to ${fmt(f.far_km, 0)} km</small>`); }
    const flying = s.act === 'track'; this.plane.visible = this.planeTag.show = flying; this.ping.visible = flying && T.seen[s.i];
    if (flying) { const p = this.P(s.range, tb, 10); this.plane.position.copy(p); this.ping.position.copy(p); this.planeTag.pos.copy(p); this.planeTag.set(`Aircraft, ${fmt(s.range, 0)} km out<small>${T.seen[s.i] ? `seen: ${fmt(T.snr_db[s.i], 0)} dB over the noise` : T.mhz[s.i] === null ? 'in no lit band' : 'echo too weak this look'}</small>`); }
  }

  plan() {
    if (this.caps) return this.caps;
    const d = this.d, A = d.acts, r = d.radar, R = d.rays, L = this.lit, C = d.coverage, T = d.track, G = d.reach, D = d.day, lo = L[0], hi = L[L.length - 1], mid = L[Math.floor(L.length / 2)];
    const used = T.mhz.filter((x, i) => x !== null && T.seen[i]), rowOf = (mhz) => d.ladder.find((q) => q.mhz === mhz), first = rowOf(used[0]), last = rowOf(used[used.length - 1]);
    const noon = D.rows.reduce((a, b) => (b.foF2_mhz > a.foF2_mhz ? b : a)), night = D.rows.reduce((a, b) => (b.foF2_mhz < a.foF2_mhz ? b : a)), k = D.at_km.indexOf(2000), area = Math.PI * 2 * r.half_sector_deg / 360 * (C.far_km ** 2 - C.near_km ** 2) / 1e6;
    const guam = G.Guam <= C.far_km ? `Guam, at ${fmt(G.Guam, 0)} km, is just inside it` : `Guam, at ${fmt(G.Guam, 0)} km, lies just beyond it`, hh = (row) => `${String(row.hour).padStart(2, '0')}:00`;
    return this.caps = [
      { cap: ['A radar that looks over the horizon.', `An invented transmitter sends ${fmt(R.mhz, 0)} MHz up at a slant. A few hundred kilometres up, the ionosphere bends the shallow rays back down, far beyond the horizon. Heights are drawn ${STRETCH} times true size.`] },
      { from: A.rays[1] * 0.42, cap: ['Too steep, and a ray goes through.', `Above ${fmt(R.escape_deg - 2, 0)}\u00b0 this frequency is not turned back. The steepest ray that returns lands <b>${fmt(R.skip_km, 0)} km</b> out, and nothing lands nearer: inside that skip distance the radar is blind.`] },
      { from: A.ladder[0], cap: ['Each frequency lights one band of ranges.', `A higher frequency needs a shallower ray, which lands farther out. ${fmt(lo.mhz, 0)} MHz lights ${fmt(lo.near_km, 0)} to ${fmt(lo.far_km, 0)} km; ${fmt(mid.mhz, 0)} MHz lights ${fmt(mid.near_km, 0)} to ${fmt(mid.far_km, 0)}. The footprint is the transmit beam, ${fmt(mid.tx_beam_deg, 0)}\u00b0 wide, across that band.`] },
      { from: A.ladder[0] + 0.5 * (A.ladder[1] - A.ladder[0]), cap: ['Stepping the frequency paints the sea outward.', `From ${fmt(C.near_km, 0)} km, short of Taiwan at ${fmt(G.Taiwan, 0)}, to <b>${fmt(C.far_km, 0)} km</b>: past the Bonin Islands at ${fmt(G['Bonin Islands'], 0)} and Palau at ${fmt(G.Palau, 0)}. ${guam}.`] },
      { from: A.track[0], cap: ['An aircraft comes in from the second island chain.', `It is ${fmt(d.target.wingspan_m, 0)} m across, a shape meant to turn centimetre waves aside. Here the wavelength is ${fmt(hi.wavelength_m, 0)} to ${fmt(lo.wavelength_m, 0)} m, as long as the aircraft itself, so its echo goes by its size more than its shape: this model gives about ${fmt(first.rcs_m2, 0)} m\u00b2.`] },
      { from: A.track[0] + 0.45 * (A.track[1] - A.track[0]), cap: [`First seen ${fmt(T.first_km, 0)} km out.`, `The radar follows it down the frequencies, ${fmt(first.mhz, 0)} MHz to ${fmt(last.mhz, 0)}, and sees it on ${T.hits} of ${T.looks} looks. What it learns is a range to ${fmt(r.cell_km, 0)} km and a bearing to ${fmt(first.rx_beam_deg, 1)}\u00b0: where to send something else to look.`] },
      { from: A.day[0], cap: ['The mirror moves with the sun.', `The layer is densest in the afternoon and thinnest before dawn. At ${hh(noon)}, ${fmt(D.at_km[k], 0)} km takes ${fmt(noon.mhz_at[k] ?? 0, 0)} MHz; at ${hh(night)} it takes ${fmt(night.mhz_at[k] ?? 0, 0)}. The frequencies have to be chosen again all day.`] },
      { from: A.day[0] + 0.5 * (A.day[1] - A.day[0]), cap: ['A coarse, patient sensor.', `Its cells are tens of kilometres across, its coverage has gaps that drift with the hour, and inside ${fmt(C.near_km, 0)} km it sees nothing. In return one site watches ${fmt(area, 1)} million square kilometres of sea.`] }];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() { const C = this.d.coverage; return { paint: ['Over the horizon, by way of the ionosphere.', `Each frequency lights one band of ranges beyond its skip distance. Stepping it paints the sea from ${fmt(C.near_km, 0)} to ${fmt(C.far_km, 0)} km, out to the second island chain.`] }; }

  get title() { return { rays: `Rays at ${fmt(this.d.rays.mhz, 0)} MHz, seen from the side`, ladder: 'The ranges each frequency lights', track: 'The aircraft\u2019s echo, look by look', day: 'Ranges lit, hour by hour' }[this.shown?.act ?? 'rays']; }
  note() { return { rays: 'Height against ground range, with the ground drawn flat. Magenta rays come back down; grey ones go through.', ladder: 'One bar for each frequency: where the aircraft\u2019s echo would clear the noise by enough. Dotted lines are places along the way.',
    track: 'Echo over noise at each look, as the aircraft flies in from the right. Filled: seen. The line is what a detection needs.', day: 'Local time across, range up. A filled cell is a range the radar can light at that hour, with its best frequency.' }[this.shown?.act ?? 'rays']; }
  readout(t) {
    const s = this.at_(t), d = this.d, r = d.radar, C = d.coverage, T = d.track;
    const src = d.iono.source && d.iono.source.kind === 'maps' ? [['Ionosphere', `IRI maps, ${d.iono.source.date}`]] : [];
    if (s.act === 'rays') return [...src, ['Frequency', `${fmt(d.rays.mhz, 0)} MHz`], ['Critical frequency of the layer', `${fmt(d.iono.foF2_mhz, 1)} MHz`], ['Rays go through above', `${fmt(d.rays.escape_deg - 2, 0)}\u00b0`], ['Skip distance', `${fmt(d.rays.skip_km, 0)} km`, 'magenta']];
    if (s.act === 'ladder') { const f = this.lit[s.k]; return [['Frequency', `${fmt(f.mhz, 0)} MHz`, 'magenta'], ['Its skip distance', `${fmt(f.skip_km, 0)} km`], ['Lights', `${fmt(f.near_km, 0)} to ${fmt(f.far_km, 0)} km`], ['Painted so far', `${fmt(C.near_km, 0)} to ${fmt(f.far_km, 0)} km`, 'ice'], ['One cell', `${fmt(r.cell_km, 0)} km deep, ${fmt(f.rx_beam_deg, 1)}\u00b0 wide`]]; }
    if (s.act === 'track') return [['Aircraft', `${fmt(s.range, 0)} km out`, 'ice'], ['Frequency on it', T.mhz[s.i] === null ? 'none lights it' : `${fmt(T.mhz[s.i], 0)} MHz`], ['Echo over noise', T.snr_db[s.i] === null ? 'none' : `${fmt(T.snr_db[s.i], 0)} dB`, T.seen[s.i] ? 'ice' : ''], ['A detection needs', `${fmt(d.need_db, 0)} dB`], ['Seen so far', `${T.seen.slice(0, s.i + 1).filter(Boolean).length} of ${s.i + 1} looks`]];
    const row = d.day.rows[s.h]; return [['Local time', `${String(row.hour).padStart(2, '0')}:00`], ['Critical frequency of the layer', `${fmt(row.foF2_mhz, 1)} MHz`], ...d.day.at_km.map((km, i) => [`Frequency for ${fmt(km, 0)} km`, row.mhz_at[i] === null ? 'none' : `${fmt(row.mhz_at[i], 0)} MHz`, row.mhz_at[i] === null ? 'sodium' : ''])];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const s = this.at_(t), d = this.d, x0 = 64, x1 = S - 22, y0 = S - 54, y1 = 46, far = 4000;
    const text = (str, x, y, color = '#EAE3D2', size = 20, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    const X = (km) => x0 + (x1 - x0) * km / far, grid = (xs, ys, Y, unitY) => { g.strokeStyle = 'rgba(234,227,210,.15)'; g.lineWidth = 1;
      for (const km of xs) { g.beginPath(); g.moveTo(X(km), y0); g.lineTo(X(km), y1); g.stroke(); text(`${km / 1000}`, X(km), y0 + 24, 'rgba(234,227,210,.7)', 18, 'center'); }
      for (const v of ys) { g.beginPath(); g.moveTo(x0, Y(v)); g.lineTo(x1, Y(v)); g.stroke(); text(`${v}${unitY}`, x0 - 8, Y(v) + 6, 'rgba(234,227,210,.7)', 18, 'right'); }
      text('thousand km from the radar', x1, y0 + 46, 'rgba(234,227,210,.55)', 18, 'right'); };
    const kms = [0, 1000, 2000, 3000, 4000], places = Object.entries(d.reach).filter(([name]) => ['Taiwan', 'Okinawa', 'Bonin Islands', 'Guam'].includes(name));
    if (s.act === 'rays') {
      const Y = (h) => y0 - (y0 - y1) * h / 450; grid(kms, [0, 100, 200, 300, 400], Y, ' km');
      g.fillStyle = 'rgba(189,239,255,.08)'; g.fillRect(x0, Y(d.iono.hmF2_km + 40), x1 - x0, Y(d.iono.hmF2_km - 90) - Y(d.iono.hmF2_km + 40)); g.fillRect(x0, Y(125), x1 - x0, Y(95) - Y(125)); text('F', x1 - 8, Y(d.iono.hmF2_km) + 6, '#BDEFFF', 20, 'right'); text('E', x1 - 8, Y(110) + 6, '#BDEFFF', 20, 'right');
      d.rays.list.forEach((q, j) => { if (j / d.rays.list.length >= s.u) return; g.strokeStyle = q.lands ? '#FF3D9E' : 'rgba(234,227,210,.35)'; g.lineWidth = q.lands ? 2 : 1.2; g.beginPath(); q.km.forEach((km, i) => { const x = X(Math.min(km, far)), y = Y(Math.min(q.h[i], 450)); if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.stroke(); });
      if (s.u >= 1) { g.setLineDash([6, 6]); g.strokeStyle = '#EAE3D2'; g.beginPath(); g.moveTo(X(d.rays.skip_km), y0); g.lineTo(X(d.rays.skip_km), y1 + 30); g.stroke(); g.setLineDash([]); text(`nothing lands inside ${fmt(d.rays.skip_km, 0)} km`, X(d.rays.skip_km) - 8, y1 + 24, '#EAE3D2', 20, 'right'); }
      return;
    }
    if (s.act === 'ladder') {
      const L = this.lit, Y = (k) => y0 - 8 - (y0 - y1 - 34) * k / (L.length - 1); grid(kms, [], Y, '');
      for (const [name, km] of places) { g.setLineDash([3, 5]); g.strokeStyle = 'rgba(234,227,210,.4)'; g.beginPath(); g.moveTo(X(km), y0); g.lineTo(X(km), y1 + 14); g.stroke(); g.setLineDash([]); text(name === 'Bonin Islands' ? 'Bonins' : name, X(km), y1 + 6, 'rgba(234,227,210,.8)', 17, 'center'); }
      L.forEach((q, k) => { if (k > s.k) return; const w = k === s.k ? s.u : 1; g.fillStyle = k === s.k ? '#FF3D9E' : 'rgba(189,239,255,.75)'; g.fillRect(X(q.near_km), Y(k) - 5, (X(q.far_km) - X(q.near_km)) * w, 10); if (k % 3 === 0 || k === s.k) text(`${fmt(q.mhz, 0)} MHz`, x0 - 8, Y(k) + 6, k === s.k ? '#FF3D9E' : 'rgba(234,227,210,.7)', 18, 'right'); });
      return;
    }
    if (s.act === 'track') {
      const T = d.track, r0 = T.range_km[0], r1 = T.range_km[T.range_km.length - 1], Xr = (km) => x0 + (x1 - x0) * (r0 - km) / (r0 - r1), Y = (db) => y0 - (y0 - y1) * clamp(db, 0, 40) / 40;
      g.strokeStyle = 'rgba(234,227,210,.15)'; g.lineWidth = 1; for (const v of [0, 10, 20, 30, 40]) { g.beginPath(); g.moveTo(x0, Y(v)); g.lineTo(x1, Y(v)); g.stroke(); text(`${v} dB`, x0 - 8, Y(v) + 6, 'rgba(234,227,210,.7)', 18, 'right'); }
      for (let km = 3000; km >= 1000; km -= 500) text(`${km}`, Xr(km), y0 + 24, 'rgba(234,227,210,.7)', 18, 'center'); text('km from the radar', x1, y0 + 46, 'rgba(234,227,210,.55)', 18, 'right');
      g.setLineDash([7, 6]); g.strokeStyle = '#EAE3D2'; g.beginPath(); g.moveTo(x0, Y(d.need_db)); g.lineTo(x1, Y(d.need_db)); g.stroke(); g.setLineDash([]);
      let lastF = null;
      for (let i = 0; i <= s.i; i++) { const x = Xr(T.range_km[i]); if (T.mhz[i] !== lastF && T.mhz[i] !== null) { lastF = T.mhz[i]; text(`${fmt(lastF, 0)}`, x, y1 - 8, 'rgba(255,61,158,.9)', 16, 'center'); }
        if (T.snr_db[i] === null) { g.fillStyle = 'rgba(234,227,210,.3)'; g.fillRect(x - 2, y0 - 5, 4, 4); continue; } g.beginPath(); g.arc(x, Y(T.snr_db[i]), 5, 0, 7); if (T.seen[i]) { g.fillStyle = '#BDEFFF'; g.fill(); } else { g.strokeStyle = 'rgba(189,239,255,.6)'; g.lineWidth = 1.5; g.stroke(); } }
      text('MHz', x1, y1 - 8, 'rgba(255,61,158,.9)', 16, 'right');
      return;
    }
    const rows = d.day.rows, Xh = (h) => x0 + (x1 - x0) * h / 24, Y = (km) => y0 - (y0 - y1) * km / far, wCell = (x1 - x0) / rows.length;
    g.strokeStyle = 'rgba(234,227,210,.15)'; g.lineWidth = 1; for (const km of kms) { g.beginPath(); g.moveTo(x0, Y(km)); g.lineTo(x1, Y(km)); g.stroke(); text(`${km / 1000}`, x0 - 8, Y(km) + 6, 'rgba(234,227,210,.7)', 18, 'right'); }
    for (let h = 0; h <= 24; h += 6) text(`${String(h).padStart(2, '0')}:00`, Xh(h), y0 + 24, 'rgba(234,227,210,.7)', 18, 'center');
    rows.forEach((row, i) => { g.fillStyle = i === s.h ? '#FF3D9E' : 'rgba(189,239,255,.6)'; for (const [a, b] of row.runs) g.fillRect(x0 + i * wCell + 1, Y(b), wCell - 2, Y(a) - Y(b)); });
    for (const [name, km] of places) { g.setLineDash([3, 5]); g.strokeStyle = 'rgba(234,227,210,.45)'; g.beginPath(); g.moveTo(x0, Y(km)); g.lineTo(x1, Y(km)); g.stroke(); g.setLineDash([]); text(name === 'Bonin Islands' ? 'Bonins' : name, x1 - 6, Y(km) - 5, 'rgba(234,227,210,.85)', 17, 'right'); }
  }
}

// ================================================================================================ direction finding
export class Bearings extends Scene {
  speeds = [0.5, 1, 2, 4]; speed = 1; loop = false; big = true;
  home = { pos: [-40, 150, 175], target: [84, 0, 58] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world, T = d.tx, up = (e, n, extra = 0.03) => at(e, n, w.heightAt(e, n) + extra);
    this.up = up;
    this.add(w.line(d.stops.map((s) => up(s.e, s.n, 0.02)), { color: HEX.bone, width: 2, opacity: 0.45 }));
    const tp = up(T.e, T.n, 0.04), tm = this.add(w.marker('site', HEX.magenta, 10, 1.6)); tm.position.copy(tp);
    this.txTag = this.tag(`Transmitter<small>${fmt(d.eirp_w, 0)} W at ${fmt(d.freq_mhz, 0)} MHz, on a ${fmt(T.ground_m, 0)} m hill</small>`, 'magenta', tp); this.txTag.dx = 16; this.txTag.dy = -30;
    this.van = this.add(w.marker('van', HEX.ice, 13, 1.6)); this.vanTag = this.tag('', 'ice'); this.vanTag.dy = 18;
    this.lines = d.stops.map((s) => {
      if (s.bearing_deg === undefined) return null;
      const b = s.bearing_deg * RAD, far = s.range_km * 1.35;
      return this.add(w.line([up(s.e, s.n, 0.05), at(s.e + far * Math.sin(b), s.n + far * Math.cos(b), 0.9)], { color: s.clear ? HEX.ice : HEX.sodium, width: 1.2, opacity: 0.4, depthTest: false }));
    });
    this.now = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 2.4, gain: 1.8, depthTest: false }));
    this.ellipse = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 2.2, gain: 1.7, depthTest: false }));
    this.fixMark = this.add(w.marker('fix', HEX.ice, 12, 1.7)); this.fixTag = this.tag('', 'ice'); this.fixTag.dx = 16; this.fixTag.dy = 34;
  }

  get stopsAt() { this.plan(); return this.mk.drive; }
  index(t) { const d = this.d; return clamp(Math.floor((t - this.stopsAt) / d.step_s), -1, d.stops.length - 1); }
  get duration() { this.plan(); return this.mk.end; }
  set duration(x) { /* set by the captions */ }
  ticks() { this.plan(); return [{ t: this.mk.drive, cls: 'track' }, { t: this.mk.hill, cls: 'jam' }, { t: this.mk.cross, cls: 'track' }, { t: this.mk.done, cls: 'track' }]; }

  update(t) {
    const d = this.d, k = this.index(t), S = d.stops, u = clamp((t - this.stopsAt) / d.step_s, 0, S.length - 1), i = Math.min(Math.floor(u), S.length - 2), f = u - i;
    const e = lerp(S[i].e, S[i + 1].e, f), n = lerp(S[i].n, S[i + 1].n, f), p = this.up(e, n, 0.03);
    this.van.position.copy(p); this.van.rotation.y = -S[Math.max(k, 0)].heading_deg * RAD; this.vanTag.pos.copy(p);
    const s = k >= 0 ? S[k] : null;
    this.vanTag.set(s ? `DF van<small>stop ${k + 1} of ${S.length}, ${fmt(s.range_km, 0)} km away</small>` : 'DF van<small>five whips on the roof</small>');
    this.lines.forEach((l, j) => { if (l) { l.visible = j <= k; l.material.opacity = j === k ? 0 : 0.4; } });
    this.now.visible = !!(s && s.bearing_deg !== undefined);
    if (this.now.visible) { const b = s.bearing_deg * RAD, far = s.range_km * 1.35; setSeg(this.now, this.up(s.e, s.n, 0.05), at(s.e + far * Math.sin(b), s.n + far * Math.cos(b), 0.9)); this.now.material.color.copy(new THREE.Color(s.clear ? HEX.ice : HEX.sodium).multiplyScalar(1.8)); }
    let F = null; for (let j = k; j >= 0; j--) if (S[j].fix) { F = S[j].fix; break; }
    this.ellipse.visible = this.fixMark.visible = this.fixTag.show = !!F && F.major_km < 40;
    if (this.ellipse.visible && F !== this.shownFix) {
      this.shownFix = F; const lie = F.lie_deg * RAD, pts = [];
      for (let q = 0; q <= 72; q++) { const a = q / 72 * 2 * Math.PI, uu = F.major_km * Math.cos(a), vv = F.minor_km * Math.sin(a); pts.push(this.up(F.e + uu * Math.sin(lie) + vv * Math.cos(lie), F.n + uu * Math.cos(lie) - vv * Math.sin(lie), 0.06)); }
      this.world.setLine(this.ellipse, pts); this.fixMark.position.copy(this.up(F.e, F.n, 0.06)); this.fixTag.pos.copy(this.up(F.e, F.n, 0.06));
      this.fixTag.set(`Fix<small>95 %: ${fmt(2 * F.major_km, 1)} by ${fmt(2 * F.minor_km, 1)} km, ${fmt(F.miss_km, 1)} km off</small>`);
    }
    this.shown = { k, s, F };
  }

  plan() {
    if (this.caps) return this.caps;
    const d = this.d, A = d.array, S = d.stops, Y = d.summary, hidden = S.filter((s) => !s.clear), first = S.findIndex((s) => s.clear), F = Y.fix;
    const med = (xs) => { const v = [...xs].sort((a, b) => a - b); return v[Math.floor(v.length / 2)]; };
    const open = med(S.filter((s) => s.clear && s.receiver_deg !== undefined).map((s) => s.receiver_deg)), over = med(hidden.filter((s) => s.receiver_deg !== undefined).map((s) => s.receiver_deg));
    const c0 = ['A transmitter is on the air somewhere in the hills.', `A van carries ${A.elements} whips on a circle ${fmt(2 * A.radius_m * 100, 0)} cm across, half a wavelength apart at ${fmt(d.freq_mhz, 0)} MHz, into one ${A.elements}-channel coherent receiver. It drives the coast road, ${fmt(Y.range_km[0], 0)} to ${fmt(Y.range_km[1], 0)} km from the hill.`];
    const c1 = ['At each stop the five channels give a bearing.', `MUSIC on ${d.samples} samples, ${fmt(d.bandwidth_khz, 1)} kHz wide, finds the direction to within ${fmt(open, 2)}\u00b0 in the open and ${fmt(over, 2)}\u00b0 behind the ridge. The van\u2019s compass and reflections close to it add about ${fmt(d.compass_deg, 0)}\u00b0 and ${fmt(d.site_deg, 0)}\u00b0 more. The bearing on the chart is relative to north.`];
    const c2 = ['At first the hill\u2019s own shoulder is in the way.', `The signal comes over the ridge ${fmt(Math.max(...hidden.map((s) => s.loss_db)), 0)} dB down, computed from the real relief: ${fmt(Y.snr_db[0], 0)} dB over the noise instead of ${fmt(Y.snr_db[1], 0)}. Weak, but enough for a bearing. Yellow bearings came over a ridge.`];
    const mid = S[Math.min(S.length - 1, Math.round(S.length * 0.45))].fix ?? F;
    const c3 = ['The bearings cross, and the fix tightens.', `After ${Math.round(S.length * 0.45) + 1} stops the 95 % ellipse is ${fmt(2 * mid.major_km, 1)} by ${fmt(2 * mid.minor_km, 1)} km. It is longest along the bearings: from a road on one side, range is the hard part.`];
    const c4 = [`${Y.bearings} bearings over ${fmt(d.road_km, 0)} km of road put it ${fmt(F.miss_km, 1)} km from the transmitter.`, `The 95 % ellipse is <b>${fmt(2 * F.major_km, 1)} by ${fmt(2 * F.minor_km, 1)} km</b>, and the transmitter is ${F.inside ? 'inside it' : 'just outside it'}. The bearings were off by ${fmt(Y.rms_error_deg, 1)}\u00b0 rms, mostly from the compass and the reflections, not the receiver.`];
    const drive = this.read(c0), end = drive + (S.length - 1) * d.step_s;
    const hill = drive + Math.max(1, first > 0 ? 0.5 : 0) * d.step_s;
    const t1 = Math.max(drive + 1, hill + this.read(c2)), cross = Math.max(drive + Math.round(S.length * 0.45) * d.step_s, t1 + this.read(c1));
    const done = Math.max(end + 2, cross + this.read(c3));
    this.mk = { drive, hill, cross, done, end: done + this.read(c4) + 6 };
    return this.caps = [{ cap: c0 }, { from: hill, cap: c2 }, { from: t1, cap: c1 }, { from: cross, cap: c3 }, { from: done, cap: c4 }];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() {
    const d = this.d, F = d.summary.fix;
    return { bearings: [`${d.summary.bearings} bearings from a moving van put a transmitter within ${fmt(F.miss_km, 1)} km.`, `Five whips, one coherent receiver, MUSIC. The ellipse ends ${fmt(2 * F.major_km, 1)} by ${fmt(2 * F.minor_km, 1)} km.`] };
  }

  get title() { return 'What the five whips hear'; }
  note() { return 'The MUSIC spectrum at the latest stop on a compass, north up, 0 dB at the edge. Ice: the bearing taken (yellow when it came over a ridge). Magenta tick: the true direction. Arrow: the van\u2019s heading.'; }
  readout(t) {
    const d = this.d, sh = this.shown ?? {}, s = sh.s, F = sh.F;
    if (!s) return [['Receiver', `${d.array.elements} coherent channels`], ['Circle across', `${fmt(2 * d.array.radius_m * 100, 0)} cm`], ['Frequency', `${fmt(d.freq_mhz, 0)} MHz`], ['Road', `${fmt(d.road_km, 0)} km, a bearing every ${fmt(d.stops[1].s_km - d.stops[0].s_km, 0)} km`]];
    return [['Stop', `${sh.k + 1} of ${d.stops.length}`], ['Range to the transmitter', `${fmt(s.range_km, 1)} km`], ['Lost over the hills', `${fmt(s.loss_db, 1)} dB`, s.clear ? '' : 'sodium'], ['Signal over noise', `${fmt(s.snr_db, 1)} dB`],
      ['Bearing error', s.error_deg === undefined ? 'none taken' : `${fmt(s.error_deg, 1)}\u00b0`, 'ice'], ['Fix, 95 %', F ? `${fmt(2 * F.major_km, 1)} by ${fmt(2 * F.minor_km, 1)} km` : 'needs two bearings', 'ice']];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, sh = this.shown ?? {}, s = sh.s, cx = S / 2, cy = S / 2 + 10, R = S / 2 - 52;
    const text = (str, x, y, color = '#EAE3D2', size = 22, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    const P = (deg, r) => [cx + r * Math.sin(deg * RAD), cy - r * Math.cos(deg * RAD)];
    g.lineWidth = 1; g.strokeStyle = 'rgba(234,227,210,.18)';
    for (const db of [-30, -20, -10]) { g.beginPath(); g.arc(cx, cy, R * (1 + db / 40), 0, 7); g.stroke(); }
    for (let a = 0; a < 360; a += 30) { const [x, y] = P(a, R); g.beginPath(); g.moveTo(cx, cy); g.lineTo(x, y); g.stroke(); }
    g.strokeStyle = 'rgba(234,227,210,.45)'; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.stroke();
    for (const [a, l] of [[0, 'N'], [90, 'E'], [180, 'S'], [270, 'W']]) { const [x, y] = P(a, R + 22); text(l, x, y + 8, 'rgba(234,227,210,.8)', 22, 'center'); }
    text('-10 dB', cx + 4, cy - R * 0.75 + 18, 'rgba(234,227,210,.5)', 17);
    if (!s || s.spectrum_db === undefined) { text('driving to the first stop', 24, 34); return; }
    const sp = s.spectrum_db, step = d.spectrum_step_deg;
    g.beginPath(); sp.forEach((v, j) => { const [x, y] = P(j * step, R * Math.max(0, 1 + v / 40)); if (j) g.lineTo(x, y); else g.moveTo(x, y); }); g.closePath();
    g.fillStyle = 'rgba(189,239,255,.16)'; g.fill(); g.strokeStyle = '#BDEFFF'; g.lineWidth = 2; g.stroke();
    const col = s.clear ? '#BDEFFF' : '#FFC53A', [bx, by] = P(s.bearing_deg, R);
    g.strokeStyle = col; g.lineWidth = 3; g.beginPath(); g.moveTo(cx, cy); g.lineTo(bx, by); g.stroke();
    const [t0x, t0y] = P(s.true_deg, R - 14), [t1x, t1y] = P(s.true_deg, R + 10);
    g.strokeStyle = '#FF3D9E'; g.lineWidth = 4; g.beginPath(); g.moveTo(t0x, t0y); g.lineTo(t1x, t1y); g.stroke();
    const h = s.heading_deg, [hx, hy] = P(h, 46), [ax, ay] = P(h + 150, 30), [bx2, by2] = P(h - 150, 30);
    g.fillStyle = '#EAE3D2'; g.beginPath(); g.moveTo(hx, hy); g.lineTo(cx + (ax - cx) * 0.6, cy + (ay - cy) * 0.6); g.lineTo(cx + (bx2 - cx) * 0.6, cy + (by2 - cy) * 0.6); g.closePath(); g.fill();
    text(`stop ${sh.k + 1}: bearing ${String(Math.round(s.bearing_deg)).padStart(3, '0')}\u00b0`, 24, 34, col, 24);
    text(`true ${String(Math.round(s.true_deg)).padStart(3, '0')}\u00b0`, S - 24, 34, '#FF8CC6', 22, 'right');
  }
}

// ================================================================================================ GMTI
const unpack = (b64) => { const s = atob(b64), out = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i); return out; };
const RAMP = [[8, 23, 50], [27, 79, 124], [189, 239, 255], [234, 227, 210]];          // abyss, shelf, ice, bone: the chart's own colours
const ramp = (u) => { const t = clamp(u, 0, 1) * 3, i = Math.min(2, Math.floor(t)), f = t - i; return RAMP[i].map((c, k) => Math.round(c + (RAMP[i + 1][k] - c) * f)); };

export class Gmti extends Scene {
  speeds = [0.5, 1, 2]; speed = 1; loop = false; alt = 6; big = true;
  home = { pos: [-35, 150, 100], target: [45, 0, 97] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world, up = (e, n, extra = 0.03) => at(e, n, w.heightAt(e, n) + extra);
    this.up = up;
    this.add(w.line(d.roads.coast.map(([e, n]) => up(e, n, 0.02)), { color: HEX.bone, width: 1.6, opacity: 0.4 }));
    this.add(w.line(d.roads.inland.map(([e, n]) => up(e, n, 0.02)), { color: HEX.bone, width: 1.6, opacity: 0.4 }));
    this.add(w.line([at(d.track.e, d.track.n0, this.alt), at(d.track.e, d.track.n1, this.alt)], { color: HEX.magenta, width: 1, opacity: 0.3 }));
    this.plane = this.add(w.marker('aircraft', HEX.magenta, 15, 1.5)); this.planeTag = this.tag('', 'magenta'); this.planeTag.dy = -20;
    this.plumb = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.magenta, width: 1, opacity: 0.3, dashed: true, dash: 2, gap: 2 }));
    this.foot = this.add(w.line([at(0, 0), at(0, 0, 1), at(1, 1, 0)], { color: HEX.magenta, width: 1.4, opacity: 0.55, closed: true }));
    this.cars = d.frames[0].movers.map((m) => ({ m: this.add(w.marker('van', HEX.bone, 10, 1.1)), tag: this.tag('', 'bone') }));
    this.cars.forEach((c, j) => { c.tag.dx = 14; c.tag.dy = [30, -30, -30][j] ?? 20; });
    this.hits = [0, 1, 2, 3, 4, 5].map(() => this.add(w.marker('fix', HEX.ice, 19, 1.3)));
    this.maps = {};
  }

  get frames() { return this.d.frames; }
  index(t) { return clamp(Math.floor(t / this.d.every_s), 0, this.frames.length - 1); }
  get duration() { this.plan(); return this.mk.end; }
  set duration(x) { /* set by the captions */ }
  ticks() { this.plan(); return [{ t: this.mk.ground, cls: 'jam' }, { t: this.mk.stap, cls: 'track' }, { t: this.mk.found, cls: 'track' }]; }

  update(t) {
    const d = this.d, F = this.frames, u = clamp(t / d.every_s, 0, F.length - 1), i = Math.min(Math.floor(u), F.length - 2), f = u - i, k = this.index(t);
    const pe = lerp(F[i].plane.e, F[i + 1].plane.e, f), pn = lerp(F[i].plane.n, F[i + 1].plane.n, f), p = at(pe, pn, this.alt);
    this.plane.position.copy(p); this.plane.rotation.y = 0; this.planeTag.pos.copy(p); setSeg(this.plumb, p, at(pe, pn, 0.02));
    this.planeTag.set(`GMTI aircraft<small>${d.channels} channels, ${d.pulses} pulses at ${fmt(d.freq_mhz, 0)} MHz</small>`);
    const g0 = Math.sqrt(Math.max(d.r0_km ** 2 - d.altitude_km ** 2, 0)), r1 = d.r0_km + d.cells * d.cell_m / 1e3, g1 = Math.sqrt(r1 ** 2 - d.altitude_km ** 2), half = d.beam_deg / 2 * RAD, pts = [];
    for (let q = 0; q <= 16; q++) { const a = -half + 2 * half * q / 16; pts.push(this.up(pe + g0 * Math.cos(a), pn + g0 * Math.sin(a), 0.05)); }
    for (let q = 16; q >= 0; q--) { const a = -half + 2 * half * q / 16; pts.push(this.up(pe + g1 * Math.cos(a), pn + g1 * Math.sin(a), 0.05)); }
    this.world.setLine(this.foot, pts);
    const A = F[i].movers, B = F[i + 1].movers;
    this.cars.forEach((c, j) => {
      const e = lerp(A[j].e, B[j].e, f), n = lerp(A[j].n, B[j].n, f), q = this.up(e, n, 0.03);
      c.m.position.copy(q); c.tag.pos.copy(q);
      const dx = B[j].e - A[j].e, dy = B[j].n - A[j].n; if (Math.hypot(dx, dy) > 1e-4) c.m.rotation.y = -Math.atan2(dx, dy);
      const M = F[k].movers[j];
      c.tag.set(`${M.name}<small>${M.ground_ms ? `${fmt(M.ground_ms, 0)} m/s, ${fmt(Math.abs(M.radial_ms), 1)} toward or away` : 'standing still'}</small>`);
    });
    const show = t >= this.mk.stap, dets = F[k].detections;
    this.hits.forEach((h, j) => { h.visible = show && j < dets.length; if (h.visible) h.position.copy(this.up(dets[j].e, dets[j].n, 0.06)); });
    this.shown = { k, f: F[k], show };
  }

  plan() {
    if (this.caps) return this.caps;
    const d = this.d, F = this.frames, m0 = F[0].movers, Y = d.summary, off = m0[0].range_km;
    const truck = m0.find((m) => m.name.startsWith('Truck')), car = m0.find((m) => m.name.startsWith('Car'));
    const c0 = ['An aircraft off the coast looks for anything moving on land.', `It flies north at ${fmt(d.speed_ms, 0)} m/s, ${fmt(d.altitude_km, 0)} km up and about ${fmt(off, 0)} km from the coast road, with ${d.channels} receive channels along its fuselage. Each ${fmt(d.pulses / d.prf_hz * 1000, 0)} ms it sends ${d.pulses} pulses and looks across the coastal plain.`];
    const c1 = ['The ground answers at every Doppler.', `The aircraft\u2019s own motion gives each patch of ground its own Doppler, so the ground\u2019s echo, ${fmt(d.cnr_db, 0)} dB over the noise, fills the band. Without adaptation (left) the truck sits ${fmt(truck.under_db, 0)} dB under it and the car ${fmt(car.under_db, 0)} dB.`];
    const c2 = ['STAP cancels the ground and keeps the vehicles.', `Each patch of ground has one Doppler for its angle; a vehicle does not. Adapting the ${d.channels} channels over three Doppler bins at a time puts a null along the ground\u2019s line in angle and Doppler (right). It sees anything moving faster than ${fmt(Y.mdv_ms, 1)} m/s toward or away from the aircraft.`];
    const c3 = ['Both moving vehicles show; the parked lorry does not.', `The truck drives at ${fmt(truck.ground_ms, 0)} m/s, but the coast road runs almost across the beam, so only ${fmt(Math.abs(truck.radial_ms), 0)} m/s of it is toward the aircraft. The car inland: ${fmt(Math.abs(car.radial_ms), 0)} m/s. Each is found in ${Math.min(...Object.values(Y.found).filter((v) => v > 0))} of ${Y.frames} intervals, with ${num(Y.false)} false alarm${Y.false === 1 ? '' : 's'}.`];
    const c4 = ['A GMTI dot gives range and speed; the beam gives only rough azimuth.', `Each dot goes at the range measured and the look angle, of five across the beam, where it was strongest. Stationary things are in the ground\u2019s null by design; that is the price of seeing the movers.`];
    const ground = this.read(c0), stap = ground + this.read(c1), found = stap + this.read(c2), last = found + this.read(c3);
    this.mk = { ground, stap, found, end: Math.max(last + this.read(c4), (F.length - 1) * d.every_s + 4) };
    return this.caps = [{ cap: c0 }, { from: ground, cap: c1 }, { from: stap, cap: c2 }, { from: found, cap: c3 }, { from: last, cap: c4 }];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() {
    const Y = this.d.summary;
    return { gmti: ['An aircraft cancels the ground and finds what moves on it.', `Space-time adaptive processing over eight channels and ten pulses: movers down to ${fmt(Y.mdv_ms, 1)} m/s, no false alarms.`] };
  }

  get title() { return 'Range and Doppler, before and after STAP'; }
  note() { return 'Range down, radial speed across (toward the aircraft to the right). Left: one interval without adaptation. Right: the same beam after STAP, each interval. Rings: where the vehicles truly are. Ice squares: detections.'; }
  readout() {
    const d = this.d, sh = this.shown ?? {}, F = sh.f ?? this.frames[0];
    const rows = [['Interval', `${(sh.k ?? 0) + 1} of ${this.frames.length}`]];
    for (const m of F.movers) rows.push([m.name, m.ground_ms ? `${fmt(m.radial_ms, 1)} m/s radial${sh.show ? (m.found ? ', found' : ', missed') : ''}` : 'still', m.found && sh.show ? 'ice' : '']);
    return rows;
  }

  image(key, b64) {                                   // one map as a canvas, drawn once
    if (this.maps[key]) return this.maps[key];
    const d = this.d, nd = d.dopplers_hz.length, nr = d.cells, raw = unpack(b64), c = document.createElement('canvas');
    c.width = nd; c.height = nr; const g = c.getContext('2d'), img = g.createImageData(nd, nr);
    for (let r = 0; r < nr; r++) for (let j = 0; j < nd; j++) { const [R, G, B] = ramp(raw[r * nd + j] / 255), o = (r * nd + j) * 4; img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255; }
    g.putImageData(img, 0, 0);
    return this.maps[key] = c;
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, sh = this.shown ?? {}, k = sh.k ?? 0, F = this.frames[k], wl = 299.792458 / d.freq_mhz, vmax = d.prf_hz / 2 * wl / 2;
    const text = (str, x, y, color = '#EAE3D2', size = 20, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    const top = 64, h = S - top - 70, wmap = (S - 3 * 26) / 2, panels = [['No adaptation', this.image('conv', this.frames[0].conventional), 26], ['STAP', this.image(`s${k}`, F.stap), 52 + wmap]];
    g.imageSmoothingEnabled = false;
    for (const [name, im, x0] of panels) {
      g.drawImage(im, x0, top, wmap, h);
      g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1; g.strokeRect(x0, top, wmap, h);
      text(name, x0, top - 14, name === 'STAP' ? '#BDEFFF' : '#EAE3D2', 24);
      for (const v of [-30, 0, 30]) { const x = x0 + (v / (2 * vmax) + 0.5) * wmap; g.strokeStyle = 'rgba(234,227,210,.25)'; g.beginPath(); g.moveTo(x, top + h); g.lineTo(x, top + h + 6); g.stroke(); text(`${v > 0 ? '+' : ''}${v}`, x, top + h + 24, 'rgba(234,227,210,.75)', 17, 'center'); }
      for (const m of F.movers) {
        if (m.cell < 0 || m.cell >= d.cells || !m.ground_ms) continue;
        const x = x0 + (m.radial_ms / (2 * vmax) + 0.5) * wmap, y = top + (m.cell + 0.5) / d.cells * h;
        g.strokeStyle = '#EAE3D2'; g.lineWidth = 2; g.beginPath(); g.arc(x, y, 11, 0, 7); g.stroke();
      }
      if (name === 'STAP' && sh.show) for (const q of F.detections) {
        const x = x0 + (q.radial_ms / (2 * vmax) + 0.5) * wmap, y = top + (q.cell + 0.5) / d.cells * h;
        g.strokeStyle = '#BDEFFF'; g.lineWidth = 2.5; g.strokeRect(x - 7, y - 7, 14, 14);
      }
    }
    text('radial speed, m/s (toward the aircraft to the right)', S / 2, S - 14, 'rgba(234,227,210,.75)', 18, 'center');
    const r1 = d.r0_km + d.cells * d.cell_m / 1e3;
    text(`range ${fmt(d.r0_km, 0)} km`, 32, top + 20, 'rgba(234,227,210,.8)', 16);
    text(`${fmt(r1, 0)} km`, 32, top + h - 10, 'rgba(234,227,210,.8)', 16);
  }
}

// ================================================================================================ ISAR
export class Isar extends Scene {
  speeds = [0.5, 1, 2]; speed = 1; loop = false; big = true;
  home = { pos: [12, 62, -21], target: [-38, 0, 22] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world, S = d.ship, A = d.aircraft;
    this.shipM = this.add(w.marker('ship', HEX.bone, 14, 1.3)); this.shipM.position.copy(at(S.e, S.n, 0.02)); this.shipM.rotation.y = -S.heading_deg * RAD;
    this.shipTag = this.tag('', 'bone', at(S.e, S.n, 0.02)); this.shipTag.dx = 16; this.shipTag.dy = 18;
    this.plane = this.add(w.marker('aircraft', HEX.magenta, 15, 1.5)); this.planeTag = this.tag('', 'magenta'); this.planeTag.dy = -20;
    this.add(w.ring(A.e, A.n, A.orbit_km, { color: HEX.magenta, width: 1, opacity: 0.25, h: 0.02 }));
    this.los = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.magenta, width: 1.2, opacity: 0.6, dashed: true, dash: 3, gap: 3 }));
    this.pics = {};
  }

  get duration() { return this.d.duration; }
  set duration(x) { /* from the data */ }
  get t1() { return this.d.scores.t[this.d.scores.t.length - 1] + this.d.window_s; }
  ticks() { return [{ t: this.t1, cls: 'track' }]; }
  windowAt(t) { const d = this.d; return clamp(Math.floor(Math.max(0, t - d.window_s) / d.step_s), 0, d.windows.length - 1); }

  update(t) {
    const d = this.d, A = d.aircraft, S = d.ship, a = t / 60 * 2 * Math.PI * 0.5;          // half an orbit a minute
    const pe = A.e + A.orbit_km * Math.sin(a), pn = A.n + A.orbit_km * Math.cos(a), p = at(pe, pn, 1.5);
    this.plane.position.copy(p); this.plane.rotation.y = -(a / RAD + 90) * RAD; this.planeTag.pos.copy(p);
    this.planeTag.set(`Patrol aircraft<small>${fmt(d.freq_ghz, 1)} GHz, ${fmt(d.resolution_m, 1)} m range cells, ${fmt(A.standoff_km, 0)} km off</small>`);
    setSeg(this.los, p, at(S.e, S.n, 0.05));
    const M = d.motion, k = clamp(Math.round(t / 0.25), 0, M.t.length - 1);
    this.shipTag.set(`Frigate, ${fmt(S.length_m, 0)} m<small>rolling ${fmt(M.roll[k], 1)}\u00b0, pitching ${fmt(M.pitch[k], 1)}\u00b0</small>`);
    this.shown = { t, k: this.windowAt(t), done: t >= this.t1 };
  }

  caption(t) {
    const d = this.d, M = d.motion, P = d.picked, W = d.worst, Y = d.summary;
    const c0 = ['A patrol aircraft images a ship by the ship\u2019s own motion.', `Inverse SAR: the radar holds still and the frigate turns in front of it. The sea rolls it ${fmt(M.roll_deg, 0)}\u00b0 every ${fmt(M.roll_s, 0)} s, pitches it ${fmt(M.pitch_deg, 0)}\u00b0 every ${fmt(M.pitch_s, 0)} s and yaws it ${fmt(M.yaw_deg, 1)}\u00b0; Doppler spread by that turning gives cross-range.`];
    const c1 = ['But the turning never holds still.', `Each ${fmt(d.window_s, 0)} s window gives a different picture: when the ship turns steadily the masts and hull come out sharp; when the roll reverses inside the window, they smear. The strip below scores every window from the straight-line fits to its brightest scatterers\u2019 Doppler tracks.`];
    const c2 = ['The steadiest window by the Doppler tracks, against the worst.', `Picked at ${fmt(P.start_s, 2)} s: the rotation changes by ${fmt(P.change * 100, 0)} % of its mean (the median window: ${fmt(Y.median_change * 100, 0)} %) and sweeps ${fmt(P.sweep_deg, 1)}\u00b0. The worst, at ${fmt(W.start_s, 2)} s, changes by ${fmt(W.change * 100, 0)} %. The score ranks windows with a correlation of ${fmt(Y.corr, 2)} against the known motion.`];
    if (t >= this.t1) return c2;
    return t < this.read(c0) ? c0 : c1;
  }
  get film() { const P = this.d.picked; return { isar: ['A ship imaged by its own rolling.', `Of every 2 s window, the one where the turning holds steadiest: the rotation changes by ${fmt(P.change * 100, 0)} % of its mean.`] }; }

  get title() { return 'The ship\u2019s picture, window by window'; }
  note(t) { return t >= this.t1 ? 'Left: the window the Doppler tracks pick. Right: the worst window. Range across, Doppler (cross-range) up; 35 dB from black to white.' : 'The image over the latest 2 s window. Strip: the steadiness score of every window (ice, lower is steadier) and the true change in rotation (bone).'; }
  readout(t) {
    const d = this.d, sh = this.shown ?? {}, w = sh.done ? d.picked : d.windows[sh.k ?? 0];
    return [['Window', `${fmt(w.start_s, 2)} to ${fmt(w.start_s + d.window_s, 2)} s`], ['Steadiness score', fmt(w.steady, 2), 'ice'],
      ['Change in rotation', `${fmt(w.change * 100, 0)} % of its mean`], ['Angle swept', `${fmt(w.sweep_deg, 1)}\u00b0`]];
  }

  pic(key, b64) {
    if (this.pics[key]) return this.pics[key];
    const n = this.d.size, raw = unpack(b64), c = document.createElement('canvas'); c.width = n; c.height = n;
    const g = c.getContext('2d'), img = g.createImageData(n, n);
    for (let r = 0; r < n; r++) for (let j = 0; j < n; j++) {         // stored (Doppler, range): range across, Doppler up
      const [R, G, B] = ramp(raw[r * n + j] / 255), o = ((n - 1 - r) * n + j) * 4; img.data[o] = R; img.data[o + 1] = G; img.data[o + 2] = B; img.data[o + 3] = 255;
    }
    g.putImageData(img, 0, 0);
    return this.pics[key] = c;
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, sh = this.shown ?? {}, sc = d.scores;
    const text = (str, x, y, color = '#EAE3D2', size = 20, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    g.imageSmoothingEnabled = false;
    if (sh.done) {
      const s = (S - 3 * 20) / 2;
      g.drawImage(this.pic('picked', d.picked.image), 20, 50, s, s); g.drawImage(this.pic('worst', d.worst.image), 40 + s, 50, s, s);
      text(`picked, ${fmt(d.picked.start_s, 2)} s`, 20, 38, '#BDEFFF', 22); text(`worst, ${fmt(d.worst.start_s, 2)} s`, 40 + s, 38, '#EAE3D2', 22);
    } else {
      const w = d.windows[sh.k ?? 0], s = 330;
      g.drawImage(this.pic(`w${sh.k ?? 0}`, w.image), (S - s) / 2, 40, s, s);
      text(`${fmt(w.start_s, 2)} to ${fmt(w.start_s + d.window_s, 2)} s`, (S - s) / 2, 32, '#EAE3D2', 20);
    }
    const x0 = 30, x1 = S - 20, y0 = S - 150, y1 = S - 30, T = d.scores.t[d.scores.t.length - 1];
    const smax = Math.max(...sc.steady), cmax = Math.max(...sc.change);
    g.strokeStyle = 'rgba(234,227,210,.3)'; g.lineWidth = 1; g.strokeRect(x0, y0, x1 - x0, y1 - y0);
    const plot = (ys, max, col, wdt) => { g.strokeStyle = col; g.lineWidth = wdt; g.beginPath(); ys.forEach((v, i) => { const x = x0 + sc.t[i] / T * (x1 - x0), y = y1 - Math.min(1, Math.log1p(v / max * 20) / Math.log1p(20)) * (y1 - y0); if (i) g.lineTo(x, y); else g.moveTo(x, y); }); g.stroke(); };
    plot(sc.change, cmax, 'rgba(234,227,210,.7)', 1.5); plot(sc.steady, smax, '#BDEFFF', 2);
    const cur = sh.done ? d.picked.start_s : d.windows[sh.k ?? 0].start_s, xc = x0 + cur / T * (x1 - x0);
    g.strokeStyle = sh.done ? '#BDEFFF' : '#FF3D9E'; g.lineWidth = 2; g.beginPath(); g.moveTo(xc, y0); g.lineTo(xc, y1); g.stroke();
    text('window start (s)', x0, y1 + 22, 'rgba(234,227,210,.7)', 16); text('0', x0, y0 - 6, 'rgba(234,227,210,.6)', 15); text(`${fmt(T, 0)}`, x1, y0 - 6, 'rgba(234,227,210,.6)', 15, 'right');
  }
}

// ================================================================================================ HF coverage
export class Cover extends Scene {
  speeds = [0.5, 1, 2, 4]; speed = 1; loop = false; sheet = 'pacific'; big = true;
  home = { pos: [-900, 4200, 5600], target: [1800, -500, 600] };
  per = 2;                                            // scene seconds per hour of the day

  constructor(world, data, geo) {
    super(world, data);
    const d = data, w = world, G = d.grid; this.R = geo.curve_km; this.id = 'cover';
    const K = 4, fe = (G.ne - 1) * K + 1, fn = (G.nn - 1) * K + 1, nv = fe * fn, pos = new Float32Array(nv * 3), idx = [];   // a grid four times finer: the SNR is interpolated onto it before it is coloured
    this.fine = { fe, fn, i0: new Uint16Array(nv), j0: new Uint16Array(nv), u: new Float32Array(nv), v: new Float32Array(nv) };
    for (let j = 0; j < fn; j++) for (let i = 0; i < fe; i++) {
      const k = j * fe + i, x = i / K, y = j / K, p = globe(G.e0 + x * G.step_km, G.n0 + y * G.step_km, 1.2, this.R); pos.set([p.x, p.y, p.z], 3 * k);
      const i0 = Math.min(Math.floor(x), G.ne - 2), j0 = Math.min(Math.floor(y), G.nn - 2); this.fine.i0[k] = i0; this.fine.j0[k] = j0; this.fine.u[k] = x - i0; this.fine.v[k] = y - j0;
    }
    for (let j = 0; j < fn - 1; j++) for (let i = 0; i < fe - 1; i++) { const q = j * fe + i; idx.push(q, q + 1, q + fe, q + 1, q + fe + 1, q + fe); }
    const geom = new THREE.BufferGeometry(); geom.setAttribute('position', new THREE.BufferAttribute(pos, 3)); geom.setIndex(idx);
    this.col = new Float32Array(nv * 4); geom.setAttribute('color', new THREE.BufferAttribute(this.col, 4)); this.base = new Float32Array(G.ne * G.nn);
    this.mesh = this.add(new THREE.Mesh(geom, new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide })));
    this.mesh.frustumCulled = false; this.mesh.renderOrder = 3;
    this.snr = d.freqs.map((F) => F.hours.map((h) => unpack(h.snr)));
    const m = this.add(w.marker('site', HEX.sodium, 10, 1.5)), p = globe(d.tx.e, d.tx.n, 2, this.R); m.position.copy(p);
    this.txTag = this.tag('', 'sodium', p); this.txTag.dy = 16;
    this.night = [0, 1, 2, 3].map(() => this.add(w.line([globe(0, 0, 3, this.R), globe(1, 1, 3, this.R)], { color: HEX.sodium, width: 1.6, opacity: 0.8, dashed: true, dash: 40, gap: 30 })));
    this.nightTag = this.tag('Sunrise or sunset', 'sodium'); this.nightTag.dy = -12;
    for (const q of geo.places ?? []) if (q.kind === 'land') this.tag(q.text, 'place roomy', globe(q.e, q.n, 4, this.R)).dy = 10;
    const H = d.freqs[0].hours, lt = H.map((h) => h.local);
    this.order = H.map((_, k) => k).sort((a, b) => ((lt[a] - 5 + 24) % 24) - ((lt[b] - 5 + 24) % 24));   // the day from 05:00 local
  }

  get hoursPer() { return this.order.length; }
  get duration() { return this.d.freqs.length * this.hoursPer * this.per + 6; }
  set duration(x) { /* fixed by the data */ }
  ticks() { return this.d.freqs.slice(1).map((_, k) => ({ t: (k + 1) * this.hoursPer * this.per, cls: 'track' })); }
  at_(t) {
    const N = this.hoursPer, x = clamp(t / this.per, 0, this.d.freqs.length * N - 1e-6), fi = Math.min(Math.floor(x / N), this.d.freqs.length - 1), u = x - fi * N;
    const k = Math.min(Math.floor(u), N - 1), f = k < N - 1 ? smooth(u - k) : 0;
    return { fi, k, f, a: this.order[k], b: this.order[Math.min(k + 1, N - 1)] };
  }

  color(s) {                                          // SNR in dB (below -30: nothing heard) to a colour and an opacity over the chart
    if (s < -30) return [1.0, 0.24, 0.62, 0];
    const need = this.d.need_db;
    if (s < need) return [1.0, 0.24, 0.62, (0.1 + 0.18 * clamp((s - need + 25) / 25, 0, 1)) * clamp((s + 30) / 6, 0, 1)];   // heard, but not well enough: magenta
    const u = clamp((s - need) / 30, 0, 1), w = clamp((s - need) / 2, 0, 1); return [lerp(1.0, 0.1 + 0.25 * u, w), lerp(0.24, 0.62 + 0.25 * u, w), lerp(0.62, 1.0, w), lerp(0.28, 0.24 + 0.26 * u, w)];   // readable: cyan, stronger with more margin
  }
  db(v) { return v ? v - 61 : -45; }                  // one byte back to dB; none heard counts as far below the noise

  update(t) {
    const s = this.shown = this.at_(t), d = this.d, A = this.snr[s.fi][s.a], B = this.snr[s.fi][s.b], c = this.col, b = this.base, F_ = this.fine, ne = d.grid.ne;
    for (let i = 0; i < A.length; i++) b[i] = lerp(this.db(A[i]), this.db(B[i]), s.f);
    for (let k = 0; k < F_.u.length; k++) {
      const q = F_.j0[k] * ne + F_.i0[k], u = F_.u[k], v = F_.v[k], x = (1 - v) * ((1 - u) * b[q] + u * b[q + 1]) + v * ((1 - u) * b[q + ne] + u * b[q + ne + 1]), col = this.color(x);
      c[4 * k] = col[0]; c[4 * k + 1] = col[1]; c[4 * k + 2] = col[2]; c[4 * k + 3] = col[3];
    }
    this.mesh.geometry.attributes.color.needsUpdate = true;
    const F = d.freqs[s.fi], h = F.hours[s.f < 0.5 ? s.a : s.b];
    this.night.forEach((ln, j) => { const seg = h.night[j]; ln.visible = !!seg; if (seg) this.world.setLine(ln, seg.map(([e, n]) => globe(e, n, 3, this.R))); });
    const seg = h.night.find((x) => x.length > 4); this.nightTag.show = !!seg; if (seg) { const [e, n] = seg[Math.floor(seg.length / 2)]; this.nightTag.pos.copy(globe(e, n, 3, this.R)); }
    this.txTag.set(`Transmitter<small>${fmt(d.power_w / 1e3, 0)} kW on ${fmt(F.mhz, 0)} MHz, ${String(Math.floor(h.local)).padStart(2, '0')}:${String(Math.round((h.local % 1) * 60) % 60).padStart(2, '0')} local</small>`);
  }

  best(fi, key, pick) { const H = this.d.freqs[fi].hours; return H.reduce((a, b) => (pick(b[key], a[key]) ? b : a)); }
  plan() {
    if (this.caps) return this.caps;
    const d = this.d, N = this.hoursPer, P = this.per, hi = 0, lo = d.freqs.length - 1, hiF = d.freqs[hi], loF = d.freqs[lo];
    const hh = (h) => `${String(Math.floor(h.local)).padStart(2, '0')}:${String(Math.round((h.local % 1) * 60) % 60).padStart(2, '0')}`;
    const near = (fi, hr) => this.d.freqs[fi].hours.reduce((a, b) => (Math.abs(((b.local - hr + 36) % 24) - 12) < Math.abs(((a.local - hr + 36) % 24) - 12) ? b : a));
    const hiDay = this.best(hi, 'good_pct', (a, b) => a > b), hiNight = near(hi, 3.5), hiLow = this.best(hi, 'good_pct', (a, b) => a < b);
    const loNight = this.best(lo, 'good_pct', (a, b) => a > b), loDay = this.best(lo, 'good_pct', (a, b) => a < b);
    const when = (fi, h) => (fi * N + this.order.indexOf(d.freqs[fi].hours.indexOf(h))) * P;
    return this.caps = [
      { cap: ['Where one HF transmitter is heard.', `${fmt(d.power_w / 1e3, 0)} kW into a plain dipole at an invented site, through ${d.date}, sunspot number ${fmt(d.ssn, 0)}. Every point of the sea is a receiver. Cyan: ${fmt(d.need_db, 0)} dB over the local noise in 3 kHz, enough for voice. Magenta: heard, but not that well.`] },
      { from: when(hi, hiDay) - 2 * P, cap: [`In the afternoon ${fmt(hiF.mhz, 0)} MHz carries furthest.`, `At ${hh(hiDay)} local it is readable over ${fmt(hiDay.good_pct, 0)} % of the chart. Nothing lands within ${fmt(hiDay.skip_km, 0)} km: the steeper rays go through the ionosphere.`] },
      { from: when(hi, hiNight) - 2 * P, cap: [`Before dawn the layer thins and ${fmt(hiF.mhz, 0)} MHz skips further.`, `At ${hh(hiNight)} nothing lands within ${fmt(hiNight.skip_km, 0)} km. Its worst hour, though, was ${hh(hiLow)} in the morning (${fmt(hiLow.good_pct, 0)} %), when the sunlit D layer soaks it up.`] },
      { from: when(lo, loDay) - 2 * P, cap: [`By day ${fmt(loF.mhz, 0)} MHz is soaked up.`, `At ${hh(loDay)} it is readable over only ${fmt(loDay.good_pct, 0)} % of the chart: the D layer absorbs low frequencies far more than high ones.`] },
      { from: when(lo, loNight) - 2 * P, cap: [`After dark ${fmt(loF.mhz, 0)} MHz covers everything.`, `At ${hh(loNight)} it is readable over ${fmt(loNight.good_pct, 0)} % of the chart. That is why a broadcaster changes frequency at dusk and dawn. The dashed line is sunrise or sunset.`] },
    ];
  }
  caption(t) { return this.lay(t, this.plan()); }
  get film() {
    const d = this.d, hi = d.freqs[0], lo = d.freqs[d.freqs.length - 1];
    return { cover: ['Where one transmitter is heard, through a day.', `${fmt(hi.mhz, 0)} MHz by day, ${fmt(lo.mhz, 0)} MHz by night: IRI's ionosphere at every hop, ITU-R P.372 noise at every receiver.`] };
  }

  get title() { return 'Readable share of the chart, through the day'; }
  note() { const d = this.d; return `Share of the chart with ${fmt(d.need_db, 0)} dB SNR or more in 3 kHz, by local time at the transmitter. The marker is now.`; }
  readout() {
    const d = this.d, s = this.shown ?? this.at_(0), F = d.freqs[s.fi], h = F.hours[s.a];
    return [['Frequency', `${fmt(F.mhz, 0)} MHz`], ['Local time', `${String(Math.floor(h.local)).padStart(2, '0')}:${String(Math.round((h.local % 1) * 60) % 60).padStart(2, '0')}`, ''],
      ['foF2 over the transmitter', `${fmt(h.foF2_tx, 1)} MHz`], ['Readable', `${fmt(h.good_pct, 0)} % of the chart`, 'ice'],
      ['Skip distance', h.skip_km === null ? 'none heard' : `${fmt(h.skip_km, 0)} km`], ['Readable out to', h.reach_km === null ? '-' : `${fmt(h.reach_km, 0)} km`]];
  }
  draw(g, S) {
    this.frameCanvas(g, S);
    const d = this.d, s = this.shown ?? this.at_(0), N = this.hoursPer, x0 = 70, x1 = S - 30, y0 = 70, y1 = S - 90;
    const text = (str, x, y, color = '#EAE3D2', size = 18, align = 'left') => { g.textAlign = align; g.fillStyle = color; g.font = `500 ${size}px "Barlow Condensed", sans-serif`; g.fillText(str, x, y); g.textAlign = 'left'; };
    const X = (k) => x0 + (x1 - x0) * k / (N - 1), Y = (p) => y1 - (y1 - y0) * p / 100;
    g.strokeStyle = 'rgba(234,227,210,.18)'; g.lineWidth = 1;
    for (const p of [0, 25, 50, 75, 100]) { g.beginPath(); g.moveTo(x0, Y(p)); g.lineTo(x1, Y(p)); g.stroke(); text(`${p} %`, x0 - 10, Y(p) + 6, 'rgba(234,227,210,.7)', 16, 'right'); }
    const cols = ['#BDEFFF', '#FF3D9E'];
    d.freqs.forEach((F, fi) => {
      g.strokeStyle = cols[fi % 2]; g.lineWidth = fi === s.fi ? 3.5 : 1.6; g.globalAlpha = fi === s.fi ? 1 : 0.55; g.beginPath();
      this.order.forEach((hk, k) => { const p = F.hours[hk].good_pct; if (k) g.lineTo(X(k), Y(p)); else g.moveTo(X(k), Y(p)); }); g.stroke(); g.globalAlpha = 1;
      const last = F.hours[this.order[N - 1]]; text(`${fmt(F.mhz, 0)} MHz`, X(N - 1) - 4, Y(last.good_pct) - 10, cols[fi % 2], 20, 'right');
    });
    const kx = X(s.k + s.f); g.strokeStyle = '#FFC53A'; g.lineWidth = 2; g.beginPath(); g.moveTo(kx, y0); g.lineTo(kx, y1); g.stroke();
    this.order.forEach((hk, k) => { if (k % 4 === 0) { const h = d.freqs[0].hours[hk]; text(`${String(Math.round(h.local) % 24).padStart(2, '0')}h`, X(k), y1 + 26, 'rgba(234,227,210,.75)', 16, 'center'); } });
    text('local time at the transmitter', (x0 + x1) / 2, S - 30, 'rgba(234,227,210,.75)', 18, 'center');
  }
}
