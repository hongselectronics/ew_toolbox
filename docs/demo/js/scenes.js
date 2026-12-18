// The three scenes. Each one draws what its JSON file says; nothing here invents a number.
import * as THREE from 'three';
import { VEX, HEX, at, clamp, lerp } from './world.js';

const RAD = Math.PI / 180;
const fmt = (x, d = 1) => Number(x).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const metres = (km) => `${fmt(km * 1000, 0)} m`;
const bearing = (de, dn) => (Math.atan2(de, dn) / RAD + 360) % 360;
const wrap = (deg) => ((deg + 540) % 360) - 180;

function setSeg(line, a, b) {                      // move a two-point Line2 without rebuilding it
  const arr = line.geometry.attributes.instanceStart.data.array;
  arr[0] = a.x; arr[1] = a.y; arr[2] = a.z; arr[3] = b.x; arr[4] = b.y; arr[5] = b.z;
  line.geometry.attributes.instanceStart.data.needsUpdate = true;
  if (line.material.dashed) line.computeLineDistances();
}

class Scene {
  constructor(world, data) {
    this.world = world; this.d = data; this.id = data.id; this.duration = data.duration;
    this.group = new THREE.Group(); this.group.visible = false; world.scene.add(this.group); this.tags = [];
  }
  add(...objs) { for (const o of objs) this.group.add(o); return objs[0]; }
  tag(html, cls, pos) { const t = this.world.tag(html, cls, pos); t.group = this.group; this.tags.push(t); return t; }
  show(on) { this.group.visible = on; }
  ticks() { return []; }
  extra(el) { el.innerHTML = ''; }
  frameCanvas(g, S) { g.clearRect(0, 0, S, S); g.fillStyle = '#081732'; g.fillRect(0, 0, S, S); }
}

// ================================================================================================ emitter hunt
export class Hunt extends Scene {
  title = 'Close-up of the fix, 3 km across';
  speeds = [1, 2, 5, 10]; speed = 5; loop = false;
  home = { pos: [-52, 205, 232], target: [26, 0, -10] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world;
    this.ship = this.add(w.marker('ship', HEX.magenta, 13, 1.5)); this.ship.position.copy(at(d.ship.e, d.ship.n, 0.02));
    this.ripple = this.add(w.ripple(d.ship.e, d.ship.n, 150, { gap: 18, gain: 0.42 }));
    this.tag(`Ship<small>emitter, ${fmt(d.f0_mhz, 0)} MHz</small>`, 'magenta', at(d.ship.e, d.ship.n, 0.3));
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
    const d = this.d, k = this.looks(t), first = d.snaps[0];
    if (k < 2) return ['Two aircraft listen to one ship.', `A ship in mid-strait transmits on ${fmt(d.f0_mhz, 0)} MHz. Each aircraft hears it at a slightly different moment and a slightly different frequency.`];
    if (k < 8) return ['Every look draws two curves through the ship.', 'Solid: every place that gives this time difference. Dashed: every place that gives this Doppler difference. The ship is where they cross.'];
    const s = d.snaps[k - 1];
    return [`After ${k} looks the ship is inside ${metres(s.axes_km[0])} by ${metres(s.axes_km[1])}.`,
      `Timing good to <b>${fmt(d.sigma_tdoa_ns, 0)} ns</b>, frequency to <b>${d.sigma_fdoa_hz} Hz</b>. The first look alone gave ${metres(first.axes_km[0])} by ${metres(first.axes_km[1])}. This fix misses the ship by <b>${fmt(s.miss_m, 0)} m</b>.`];
  }

  note() { return 'Each look adds a line of equal delay (solid) and one of equal Doppler (dashed). The ellipse holds the ship 95 % of the time.'; }

  readout(t) {
    const k = this.looks(t), s = this.d.snaps[Math.max(0, k - 1)];
    if (!k) return [['Looks used', `0 of ${this.d.snaps.length}`], ['Time difference', 'waiting'], ['Doppler difference', 'waiting'], ['95 % ellipse', 'none yet'], ['Miss', 'none yet']];
    return [['Looks used', `${k} of ${this.d.snaps.length}`], ['Time difference', `${fmt(s.tdoa_us, 3)} µs`, 'ice'], ['Doppler difference', `${fmt(s.fdoa_hz, 2)} Hz`, 'ice'],
      ['95 % ellipse', `${metres(s.axes_km[0])} × ${metres(s.axes_km[1])}`], ['Miss', `${fmt(s.miss_m, 0)} m`]];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, k = this.looks(t), span = 3.2, sc = S / span, X = (e) => S / 2 + (e - d.ship.e) * sc, Y = (n) => S / 2 - (n - d.ship.n) * sc;
    g.strokeStyle = 'rgba(234,227,210,.08)'; g.lineWidth = 1;
    for (let v = -1.5; v <= 1.5; v += 0.5) { g.beginPath(); g.moveTo(X(d.ship.e + v), 0); g.lineTo(X(d.ship.e + v), S); g.moveTo(0, Y(d.ship.n + v)); g.lineTo(S, Y(d.ship.n + v)); g.stroke(); }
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
    g.strokeStyle = '#EAE3D2'; g.lineWidth = 2; g.beginPath(); g.moveTo(28, S - 30); g.lineTo(28 + sc, S - 30); g.moveTo(28, S - 38); g.lineTo(28, S - 22); g.moveTo(28 + sc, S - 38); g.lineTo(28 + sc, S - 22); g.stroke();
    g.fillStyle = '#EAE3D2'; g.font = '500 24px "Barlow Condensed", sans-serif'; g.fillText('1 km', 36 + sc, S - 22);
    g.fillStyle = '#FF8CC6'; g.fillText('ship', S / 2 + 18, S / 2 - 14);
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
    const d = this.d, s = d.ships[this.pick], a = s.arcs, phase = t / this.duration;
    if (phase < 0.3) return ['Three ships, three radars, each turning at its own rate.', `Three receivers on high ground hear a beam only as it sweeps past them, once a turn. At ${fmt(d.farthest_km, 0)} km that is all there is to work with.`];
    if (phase < 0.65) return ['The gap between two sweeps is an angle.', `Ship ${s.name}'s antenna turns once every <b>${fmt(s.period_fit_s, 3)} s</b>. From RX${a[0].from} round to RX${a[0].to} is <b>${fmt(a[0].angle_deg, 1)}°</b> of that turn, and round to RX${a[1].to} is <b>${fmt(a[1].angle_deg, 1)}°</b>.`];
    return ['Two angles, two arcs, one crossing.', `Every point on an arc sees a pair of receivers under the measured angle. The arcs cross <b>${fmt(s.error_m, 0)} m</b> from ship ${s.name}, with a 95 % ellipse ${metres(s.axes_km[0])} by ${metres(s.axes_km[1])}.`];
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

// ================================================================================================ jammer run
export class Run extends Scene {
  speeds = [1, 5, 15, 30, 60]; speed = 30; loop = false;
  home = { pos: [-185, 300, 410], target: [20, 0, -22] };

  constructor(world, data) {
    super(world, data);
    const d = data, w = world; this.watch = 0; this.step = -1;
    this.add(w.line(d.e.map((e, i) => at(e, d.n[i], d.alt_km)).filter((_, i) => i % 5 === 0 || i === d.e.length - 1), { color: HEX.ice, width: 1.2, opacity: 0.28, dashed: true, dash: 3, gap: 3 }));
    this.trail = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1.8, opacity: 0.9 }));
    this.plane = this.add(w.marker('aircraft', HEX.ice, 17));
    this.drop = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.4 }));
    this.planeTag = this.tag('Aircraft', 'ice');
    this.radars = d.radars.map((r) => {
      const mesh = this.add(w.marker('site', HEX.magenta, 9, 1.5)); mesh.position.copy(at(r.e, r.n, 0.03));
      return { r, mesh, sweep: this.add(w.sweep(r.e, r.n, r.reach_km, { beamwidthDeg: r.beamwidth_deg, glow: 0.34, ring: 10, gain: 2.0 })),
        lock: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.magenta, width: 2.4, gain: 2.2 })),
        jam: this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.sodium, width: 2.2, gain: 1.9, dashed: true, dash: 2.2, gap: 2.2 })),
        tag: this.tag(`Radar ${r.name}`, 'magenta', at(r.e, r.n, 0.5)) };
    });
  }

  ticks() { return this.d.events.filter((e) => e.kind !== 'drop').map((e) => ({ t: e.t, cls: e.kind })); }

  state(t) {
    const d = this.d, x = clamp(t / d.dt, 0, d.e.length - 1), k = Math.min(Math.floor(x), d.e.length - 2), f = x - k;
    const e = lerp(d.e[k], d.e[k + 1], f), n = lerp(d.n[k], d.n[k + 1], f), act = d.action[k], target = d.target[k];
    const radars = d.radars.map((r, i) => {
      const level = act === 2 ? (i === target ? 2 : 0) : act, range = lerp(r.range_km[k], r.range_km[k + 1], f), snr = lerp(r.snr_db[k], r.snr_db[k + 1], f);
      const js = level === 1 ? r.js_barrage_db[k] : level === 2 ? r.js_spot_db[k] : null;
      const sinr = js === null ? snr : snr - 10 * Math.log10(1 + Math.pow(10, (js + snr) / 10));
      return { i, level, range, snr, js, sinr, mode: d.mode[i][k], strobe: d.strobe[i][k], brg: bearing(e - r.e, n - r.n), burn: level === 1 ? r.burn_barrage_km : level === 2 ? r.burn_spot_km : 0 };
    });
    const tracking = radars.filter((r) => r.mode === 1).sort((a, b) => a.range - b.range);
    const watch = (tracking[0] ?? [...radars].sort((a, b) => a.range - b.range)[0]).i;
    const tracked = d.mode.reduce((sum, m) => sum + m.slice(0, k + 1).reduce((a, b) => a + b, 0), 0) * d.dt;
    return { k, e, n, act, target, radars, watch, heading: d.heading[k], cost: d.cost[k], tracked };
  }

  update(t, wall) {
    const d = this.d, s = this.s = this.state(t), p = at(s.e, s.n, d.alt_km);
    this.watch = s.watch;
    this.plane.position.copy(p); this.plane.rotation.y = -s.heading * RAD; this.planeTag.pos.copy(p);
    setSeg(this.drop, p, at(s.e, s.n, 0.01));
    if (s.k !== this.step) {
      this.step = s.k;
      const pts = []; for (let i = 0; i <= s.k; i += 3) pts.push(at(d.e[i], d.n[i], d.alt_km)); pts.push(p.clone());
      this.world.setLine(this.trail, pts.length > 1 ? pts : [p, p]);
    }
    const what = s.act === 0 ? 'jammer silent' : s.act === 1 ? 'barrage noise' : `spot noise on ${d.radars[s.target].name}`;
    this.planeTag.set(`Aircraft<small>${what}</small>`); this.planeTag.el.className = `tag ${s.act ? 'sodium' : 'ice'}`;
    this.radars.forEach((o, i) => {
      const r = s.radars[i], u = o.sweep.material.uniforms, site = at(o.r.e, o.r.n, 0.03);
      u.uStare.value = r.mode; u.uAz.value = (r.mode ? r.brg : 360 * (t / o.r.scan_s + o.r.phase)) * RAD;
      u.uStrobe.value = r.strobe; u.uStrobeAz.value = r.brg * RAD; u.uBurn.value = r.range < 85 ? r.burn : 0; u.uTime.value = wall;
      o.lock.visible = r.mode === 1; if (r.mode) setSeg(o.lock, site, p);
      o.jam.visible = r.level > 0 && r.range < 110;
      if (o.jam.visible) { setSeg(o.jam, p, site); o.jam.material.dashOffset = -wall * 14; o.jam.material.opacity = 0.55 + 0.4 * Math.sin(wall * 31 + i); }
      o.tag.set(`Radar ${o.r.name}<small>${r.mode ? 'tracking' : r.strobe ? 'strobe only' : 'searching'}</small>`);
    });
  }

  caption(t) {
    const d = this.d, s = this.s ?? this.state(t), tracking = s.radars.filter((r) => r.mode).map((r) => d.radars[r.i].name);
    const pol = Object.fromEntries(d.policies.map((p) => [p.policy, p]));
    if (t > d.duration - 150) return [`Tracked for ${fmt(d.tracked_s, 0)} seconds out of ${fmt(d.duration / 60, 0)} minutes.`,
      `Over ten flights the learned policy is tracked for <b>${fmt(pol.learned.tracked_s, 0)} radar-seconds</b>. Barrage noise the whole way: <b>${fmt(pol['always barrage'].tracked_s, 0)}</b>. No jamming: <b>${fmt(pol['always silent'].tracked_s, 0)}</b>. It learned on ${d.episodes} practice flights over random layouts, not this one.`];
    if (tracking.length > 1) return [`Radars ${tracking.join(' and ')} track at once.`, 'One jammer cannot put spot noise on two frequencies. The policy chooses which radar to deny, moment by moment.'];
    if (tracking.length) return [`Radar ${tracking[0]} has a track. The jammer answers.`, `Spot noise on ${tracking[0]}'s frequency buries the echo and the track drops within seconds. The strobe it leaves gives the radar a bearing, but no range.`];
    if (s.act) return ['Noise on, before a track forms.', 'In range of a searching radar the learned policy sometimes jams first. The noise gives away a bearing, and makes the two hits a track needs harder to get.'];
    return ['An aircraft with a noise jammer flies up the strait.', `Four radars search for it. Each paints it once every ${d.radars[0].scan_s} s and needs two hits in three scans to start a track. Out of range the jammer stays silent: noise there buys nothing and can only give away a bearing.`];
  }

  get title() { return `What radar ${this.d.radars[this.watch].name} sees, out to 50 km`; }
  note() { return 'Dots: detections. Square: a track. Yellow spoke: a jamming strobe, a bearing with no range.'; }

  readout(t) {
    const d = this.d, s = this.s ?? this.state(t), r = s.radars[s.watch];
    const jam = s.act === 0 ? 'silent' : s.act === 1 ? 'barrage' : `spot on ${d.radars[s.target].name}`;
    return [['Range', `${fmt(r.range, 1)} km`], ['Echo over noise', `${fmt(r.snr, 1)} dB`], ['Jamming over echo', r.js === null ? 'none' : `${fmt(r.js, 1)} dB`, r.js === null ? '' : 'sodium'],
      ['Burn-through range', r.burn ? `${fmt(r.burn, 1)} km` : 'not jammed'],
      ['Jammer', jam, s.act ? 'sodium' : ''], ['Tracked so far', `${fmt(s.tracked, 0)} radar-s`, 'magenta']];
  }

  extra(el) {
    const max = Math.max(...this.d.policies.map((p) => p.cost)), ranked = [...this.d.policies].sort((a, b) => a.cost - b.cost);
    el.innerHTML = `<h3>Cost per flight, mean of ten</h3><div class="bars">${ranked.map((p) => `<span>${p.policy}</span><span class="b${p.policy === 'learned' ? ' best' : ''}" style="width:${(p.cost / max * 100).toFixed(1)}%"></span><span class="v">${fmt(p.cost, 0)}</span>`).join('')}</div>`;
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const d = this.d, s = this.s ?? this.state(t), r = s.radars[s.watch], rad = d.radars[s.watch], cx = S / 2, cy = S / 2 + 6, R = S * 0.405, km = R / 50;
    const pt = (deg, rng) => [cx + rng * km * Math.sin(deg * RAD), cy - rng * km * Math.cos(deg * RAD)];
    g.lineWidth = 1.5; g.strokeStyle = 'rgba(234,227,210,.16)'; g.font = '500 21px "Barlow Condensed", sans-serif'; g.fillStyle = 'rgba(234,227,210,.45)'; g.textAlign = 'left'; g.textBaseline = 'middle';
    for (let q = 10; q <= 50; q += 10) { g.beginPath(); g.arc(cx, cy, q * km, 0, 7); g.stroke(); if (q < 50) g.fillText(`${q}`, cx + 5, cy - q * km + 12); }
    for (let a = 0; a < 360; a += 30) { g.beginPath(); g.moveTo(...pt(a, a % 90 ? 47 : 2)); g.lineTo(...pt(a, 50)); g.stroke(); }
    g.textAlign = 'center'; for (const a of [0, 90, 180, 270]) { const [x, y] = pt(a, 55.8); g.fillText(String(a).padStart(3, '0'), x, y); }
    const az = r.mode ? r.brg : (360 * (t / rad.scan_s + rad.phase)) % 360;
    if (!r.mode) {
      const grad = g.createConicGradient((az - 90) * RAD, cx, cy); grad.addColorStop(0, 'rgba(255,61,158,0)'); grad.addColorStop(0.8, 'rgba(255,61,158,0)'); grad.addColorStop(1, 'rgba(255,61,158,.36)');
      g.fillStyle = grad; g.beginPath(); g.arc(cx, cy, R, 0, 7); g.fill();
    }
    g.strokeStyle = '#FF3D9E'; g.lineWidth = r.mode ? 4 : 2.5; g.beginPath(); g.moveTo(cx, cy); g.lineTo(...pt(az, 50)); g.stroke();
    if (r.strobe) {
      g.fillStyle = `rgba(255,197,58,${0.3 + 0.2 * Math.sin(performance.now() / 37)})`; g.beginPath(); g.moveTo(cx, cy); g.arc(cx, cy, R, (r.brg - 2.2 - 90) * RAD, (r.brg + 2.2 - 90) * RAD); g.closePath(); g.fill();
    }
    if (r.burn) { g.setLineDash([9, 8]); g.strokeStyle = '#FFC53A'; g.lineWidth = 2; g.beginPath(); g.arc(cx, cy, r.burn * km, 0, 7); g.stroke(); g.setLineDash([]); }
    const keep = 3.2 * rad.scan_s;
    for (const p of rad.plots) {
      if (p[0] > t) break;
      const age = t - p[0]; if (age > keep || !p[3] || p[1] > 50) continue;
      const [x, y] = pt(p[2], p[1]); g.fillStyle = `rgba(255,140,198,${1 - age / keep})`; g.beginPath(); g.arc(x, y, 6.5, 0, 7); g.fill();
    }
    if (r.mode && r.range <= 50) { const [x, y] = pt(r.brg, r.range); g.strokeStyle = '#EAE3D2'; g.lineWidth = 2.5; g.strokeRect(x - 13, y - 13, 26, 26); }
    g.fillStyle = '#EAE3D2'; g.textAlign = 'left'; g.font = '600 24px "Barlow Condensed", sans-serif';
    g.fillText(r.mode ? 'Tracking' : r.strobe ? 'Strobe only' : 'Searching', 14, 22);
  }
}
