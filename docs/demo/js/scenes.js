// The scenes. Each one draws what its JSON file says; nothing here invents a number.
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

// Seconds a caption needs on screen: a moment to find it, then a little over three words a second.
export const readSeconds = (cap) => 2.5 + cap.join(' ').replace(/<[^>]+>/g, '').trim().split(/\s+/).length / 3.3;

class Scene {
  constructor(world, data) {
    this.world = world; this.d = data; this.id = data.id; this.duration = data.duration;
    this.group = new THREE.Group(); this.group.visible = false; world.scene.add(this.group); this.tags = [];
  }
  add(...objs) { for (const o of objs) this.group.add(o); return objs[0]; }
  tag(html, cls, pos) { const t = this.world.tag(html, cls, pos); t.group = this.group; this.tags.push(t); return t; }
  show(on) { this.group.visible = on; }
  ticks() { return []; }
  // Lay captions over the scene in order. Each starts no earlier than its own 'from' and no earlier than the one before
  // it has had time to be read at the default speed; the last one stays up to the end.
  lay(t, caps) {
    let start = 0, now = caps[0].cap;
    for (const c of caps) { start = Math.max(start, c.from ?? 0); if (t < start) break; now = c.cap; start += readSeconds(c.cap) * this.speed; }
    return now;
  }
  extra(el) { el.innerHTML = ''; }
  frameCanvas(g, S) { g.clearRect(0, 0, S, S); g.fillStyle = '#081732'; g.fillRect(0, 0, S, S); }
}

// ================================================================================================ emitter hunt
export class Hunt extends Scene {
  title = 'Close-up of the fix, 3 km across';
  speeds = [1, 2, 3, 5, 10]; speed = 3; loop = false;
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
    const d = this.d, first = d.snaps[0], last = d.snaps[d.snaps.length - 1], gap = this.duration / d.snaps.length;
    return this.lay(t, [
      { cap: ['Two aircraft listen to one ship.', `A ship in mid-strait transmits on ${fmt(d.f0_mhz, 0)} MHz. Each aircraft hears it at a slightly different moment and a slightly different frequency.`] },
      { from: 2 * gap, cap: ['Every look draws two curves through the ship.', 'Solid: every place that gives this time difference. Dashed: every place that gives this Doppler difference. The ship is where they cross.'] },
      { from: 6 * gap, cap: [`${d.snaps.length} looks put the ship inside ${metres(last.axes_km[0])} by ${metres(last.axes_km[1])}.`,
        `The first look alone gave ${metres(first.axes_km[0])} by ${metres(first.axes_km[1])}. With timing good to <b>${fmt(d.sigma_tdoa_ns, 0)} ns</b> and frequency to <b>${d.sigma_fdoa_hz} Hz</b>, the last fix misses by <b>${fmt(last.miss_m, 0)} m</b>.`] }]);
  }
  get film() {
    const d = this.d, last = d.snaps[d.snaps.length - 1];
    return { listen: ['Two aircraft listen to one ship.', 'Each hears it at a slightly different moment and a slightly different frequency.'],
      fix: [`${d.snaps.length} looks put the ship inside ${metres(last.axes_km[0])} by ${metres(last.axes_km[1])}.`, 'Every look adds a curve of equal delay and one of equal Doppler. The ship is where they cross.'] };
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
export class Sar extends Scene {
  speeds = [1, 2, 3, 6]; speed = 3; loop = false;
  home = { pos: [-960, 800, 1180], target: [-80, 230, 0] };

  constructor(world, data, assets) {
    super(world, data);
    const d = data, w = world, tr = d.track, sw = d.swath; this.assets = assets;
    this.end = tr.n_start + d.pass_s * tr.speed_kms; this.jamAt = (d.jammer.n - tr.n_start) / tr.speed_kms;
    this.add(w.line([this.orbit(tr.n_start), this.orbit(this.end)], { color: HEX.ice, width: 1.1, opacity: 0.3 }));
    this.add(w.line([at(tr.e, tr.n_start, 0.01), at(tr.e, this.end, 0.01)], { color: HEX.ice, width: 1, opacity: 0.22, dashed: true, dash: 7, gap: 7 }));
    for (const e of [sw.e0, sw.e1]) this.add(w.line([at(e, tr.n_start + 20, 0.01), at(e, this.end - 20, 0.01)], { color: HEX.ice, width: 1, opacity: 0.16 }));
    this.sat = this.add(w.marker('sat', HEX.ice, 13, 1.5)); this.satTag = this.tag('Radar satellite', 'ice');
    this.plumb = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.25, dashed: true, dash: 5, gap: 5 }));
    this.front = this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 2.2, gain: 1.6 }));
    this.rays = [0, 1].map(() => this.add(w.line([at(0, 0), at(0, 0, 1)], { color: HEX.ice, width: 1, opacity: 0.5 })));
    this.fan = this.add(new THREE.Mesh(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3)),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(HEX.ice), transparent: true, opacity: 0.075, side: THREE.DoubleSide, depthWrite: false, blending: THREE.AdditiveBlending })));
    this.fan.frustumCulled = false;
    d.ships.forEach((s) => {                                    // only the ships the captions speak of are named: at this scale the rest would overlap
      const m = this.add(w.marker('ship', HEX.magenta, 8, 1.4)); m.position.copy(at(s.e, s.n, 0.03));
      if (s.name === d.chip.ship || d.jammer.ships_hidden.includes(s.name)) this.tag(`Ship ${s.name}`, 'magenta', at(s.e, s.n, 0.03)).dy = s.name === d.chip.ship ? 12 : -16;
    });
    const j = this.add(w.marker('site', HEX.sodium, 9, 1.6)); j.position.copy(at(d.jammer.e, d.jammer.n, 0.03));
    this.jamTag = this.tag(`Jammer<small>${fmt(d.jammer.erp_w / 1000, 0)} kW effective</small>`, 'sodium', at(d.jammer.e, d.jammer.n, 0.03)); this.jamTag.anchor = 'left'; this.jamTag.dx = -118; this.jamTag.dy = 4;
    this.add(w.ring(d.chip.e, d.chip.n, 7, { color: HEX.ice, width: 1.6, opacity: 0.85 }));
  }

  orbit(n) { return new THREE.Vector3(this.d.track.e, this.d.track.alt_km, -n); }        // true height: the satellite is not stretched like the relief
  show(on) { super.show(on); if (!on) this.world.radar(null); }
  ticks() { return [{ t: this.jamAt, cls: 'jam' }, { t: this.d.pass_s, cls: 'track' }]; }
  frameAt(t) { const d = this.d; return t < d.pass_s + 3 ? 0 : Math.min(d.chip.frames.length - 1, Math.floor((t - d.pass_s - 3) / 8.5)); }

  update(t) {
    const d = this.d, tr = d.track, sw = d.swath, over = t < d.pass_s, n = tr.n_start + Math.min(t, d.pass_s) * tr.speed_kms, p = this.orbit(n);
    this.sat.position.copy(p); this.satTag.pos.copy(p);
    const a = at(sw.e0, n, 0.02), b = at(sw.e1, n, 0.02);
    setSeg(this.plumb, p, at(tr.e, n, 0.01)); setSeg(this.front, a, b); setSeg(this.rays[0], p, a); setSeg(this.rays[1], p, b);
    const v = this.fan.geometry.attributes.position; v.setXYZ(0, p.x, p.y, p.z); v.setXYZ(1, a.x, a.y, a.z); v.setXYZ(2, b.x, b.y, b.z); v.needsUpdate = true;
    for (const o of [this.front, this.fan, ...this.rays]) o.visible = over;
    this.world.radar(this.assets.image.tex, sw.e0, sw.e1, over ? n : 1e6);
  }

  caption(t) {
    const d = this.d, c = d.chip, j = d.jammer, sw = d.swath;
    return this.lay(t, [
      { cap: [`A radar satellite images the strait in ${fmt(d.pass_s, 0)} seconds.`, `From ${fmt(d.track.alt_km, 0)} km up it looks sideways across a ${fmt(sw.far_km - sw.near_km, 0)} km swath. The picture is computed from the real relief: slopes that face the radar are bright, and the sea is dark.`] },
      { from: this.jamAt - 3, cap: ['One small jammer paints a stripe from coast to coast.', `Its noise travels one way; the echoes go there and back. So ${fmt(j.erp_w / 1000, 0)} kW of effective power lands <b>${fmt(j.js_db, 0)} dB</b> above the echo from land${j.ships_hidden.length ? `, and ship ${j.ships_hidden.join(', ')} is under the stripe` : ''}.`] },
      { from: d.pass_s + 3, cap: ['One echo cannot say where along the track a ship is.', `At ${fmt(c.range_km, 0)} km the beam lights a footprint ${fmt(c.aperture_km, 1)} km wide. Every scatterer on ship ${c.ship} lands in the same blur.`] },
      { from: d.pass_s + 30, cap: [`${fmt(c.aperture_km, 1)} km of flight, added in phase, resolves ${fmt(c.limit_m, 0)} m.`, `That is ${c.pulses} echoes in ${fmt(c.dwell_s, 2)} s. Measured on a lone reflector: <b>${fmt(c.measured.along_m, 1)} m</b> along the track and <b>${fmt(c.measured.range_m, 1)} m</b> in range, against ${fmt(c.theory.along_m, 1)} m and ${fmt(c.theory.range_m, 1)} m in theory.`] }]);
  }
  get film() {
    const d = this.d, c = d.chip;
    return { pass: [`A radar satellite images the strait in ${fmt(d.pass_s, 0)} seconds.`, 'The picture is computed from the real relief. One small jammer paints a stripe from coast to coast.'],
      focus: [`${fmt(c.aperture_km, 1)} km of flight, added in phase, resolves ${fmt(c.limit_m, 0)} m.`, `One echo smears a ship across the whole footprint. ${c.pulses} of them, lined up in phase, draw its hull.`] };
  }

  get title() { return `Ship ${this.d.chip.ship} from ${fmt(this.d.chip.range_km, 0)} km, as the aperture grows`; }
  note() { return 'The picture is 400 m across. The track runs left to right, range runs up. The dot at upper left is a lone reflector.'; }

  readout(t) {
    const d = this.d, c = d.chip, f = c.frames[this.frameAt(t)];
    return [['Echoes added', `${f.pulses} of ${c.pulses}`], ['Aperture so far', `${fmt(f.aperture_km, 2)} km`], ['Detail along the track', f.pulses > 1 ? `${fmt(f.detail_m, 0)} m` : `${fmt(f.detail_m / 1000, 1)} km`, 'ice'],
      ['Detail in range', `${fmt(c.slant_res_m / Math.sin(c.incidence_deg * RAD), 1)} m`], ['Measured on the reflector', `${fmt(c.measured.along_m, 1)} m by ${fmt(c.measured.range_m, 1)} m`],
      ['Jamming over land echo', `${fmt(d.jammer.js_db, 1)} dB`, 'sodium']];
  }

  draw(g, S, t) {
    this.frameCanvas(g, S);
    const c = this.d.chip, k = this.frameAt(t), f = c.frames[k], m = 30, box = S - 2 * m;
    g.imageSmoothingEnabled = k > 0; g.drawImage(this.assets.chip.canvas, k * c.size, 0, c.size, c.size, m, m, box, box);
    g.globalCompositeOperation = 'multiply'; g.fillStyle = '#BDEFFF'; g.fillRect(m, m, box, box); g.globalCompositeOperation = 'source-over';
    g.strokeStyle = 'rgba(234,227,210,.35)'; g.lineWidth = 1.5; g.strokeRect(m, m, box, box);
    g.fillStyle = '#EAE3D2'; g.font = '500 24px "Barlow Condensed", sans-serif';
    g.fillText(k ? `${fmt(f.aperture_km, 2)} km of aperture` : 'one echo', m + 12, m + 30);
    const bar = box * (f.pulses / c.pulses); g.fillStyle = 'rgba(234,227,210,.18)'; g.fillRect(m, S - m + 8, box, 5); g.fillStyle = '#BDEFFF'; g.fillRect(m, S - m + 8, Math.max(3, bar), 5);
  }
}

// ================================================================================================ jammer run
export class Run extends Scene {
  speeds = [1, 5, 15, 30, 60]; speed = 15; loop = false;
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

  // The captions are planned once from the whole flight, one per stretch, instead of following every track as it forms and
  // drops: each stays up long enough to read at the default speed.
  plan() {
    const d = this.d, pol = Object.fromEntries(d.policies.map((p) => [p.policy, p]));
    const need = (cap) => readSeconds(cap) * this.speed;                       // flight seconds a caption has to stay up
    const seen = d.radars.map((r, i) => {
      const m = d.mode[i]; let count = 0, first = -1, last = 0, held = 0;
      m.forEach((v, k) => { if (v) { held += d.dt; last = k * d.dt; if (first < 0) first = k * d.dt; if (!m[k - 1]) count += 1; } });
      return { name: r.name, count, first, last, held };
    }).filter((r) => r.count).sort((x, y) => x.first - y.first);
    const intro = ['An aircraft with a noise jammer flies up the strait.', `Four radars search for it. Each needs two hits in three scans to start a track. The jammer decides for itself when to radiate.`];
    const end = [`Tracked for ${fmt(d.tracked_s, 0)} seconds out of ${fmt(d.duration / 60, 0)} minutes.`,
      `Over ten flights the learned policy is tracked for <b>${fmt(pol.learned.tracked_s, 0)} radar-seconds</b>. Barrage noise all the way: <b>${fmt(pol['always barrage'].tracked_s, 0)}</b>. No jamming: <b>${fmt(pol['always silent'].tracked_s, 0)}</b>.`];
    const asides = [
      ['Between tracks, barrage noise.', 'With no track to break, the policy spreads its noise over every radar at once. A track needs two hits in three scans, and noise makes them harder to get.'],
      ['Noise is not free.', 'Every second of jamming hands the radars a bearing, the yellow strobe. The policy was scored on both: time tracked, and bearings given away.'],
      ['One jammer, several radars.', `It cannot put spot noise on two frequencies at once, so it chooses which radar to deny, moment by moment. It learned that on ${d.episodes} practice flights over other layouts.`]];
    const about = (g) => {
      const n = g.reduce((sum, r) => sum + r.count, 0), held = g.reduce((sum, r) => sum + r.held, 0), names = g.map((r) => r.name);
      const who = names.length > 1 ? `Radars ${names.slice(0, -1).join(', ')} and ${names[names.length - 1]} get ${n} tracks between them.` : n > 1 ? `Radar ${names[0]} gets a track ${n} times.` : `Radar ${names[0]} gets a track.`;
      return [`${who} ${n > 1 ? 'None lasts.' : 'It does not last.'}`, `Each time, spot noise on that radar's frequency buries the echo and the track drops within seconds: <b>${fmt(held, 0)} s</b> held in all.`];
    };
    const lead = 20, groups = [];
    for (const r of seen) {                                                    // radars whose tracks come too close together to read about separately share a caption
      const g = groups[groups.length - 1];
      if (g && r.first - lead < g.start + need(about(g.radars))) g.radars.push(r); else groups.push({ start: Math.max(r.first - lead, need(intro), g ? g.start + need(about(g.radars)) : 0), radars: [r] });
    }
    const lastTrack = seen.length ? Math.max(...seen.map((r) => r.last)) : 0;
    const endAt = clamp(Math.max(lastTrack + 40, groups.length ? groups[groups.length - 1].start + need(about(groups[groups.length - 1].radars)) : 0), need(intro), d.duration - 30);
    const out = [{ until: groups.length ? groups[0].start : endAt, cap: intro }];
    groups.forEach((g, j) => {
      const stop = j + 1 < groups.length ? groups[j + 1].start : endAt; let t = g.start, cap = about(g.radars);
      while (asides.length && stop - (t + need(cap)) >= need(asides[0])) { t += need(cap); out.push({ until: t, cap }); cap = asides.shift(); }
      out.push({ until: stop, cap });
    });
    out.push({ until: Infinity, cap: end });
    return out;
  }

  caption(t) { this.script ??= this.plan(); return this.script.find((c) => t < c.until).cap; }
  get film() {
    const d = this.d, pol = Object.fromEntries(d.policies.map((p) => [p.policy, p]));
    return { deny: [`One jammer, ${d.radars.length} radars.`, 'Each track is answered with spot noise and drops within seconds. Between tracks, barrage noise on all of them.'],
      score: [`Tracked for ${fmt(d.tracked_s, 0)} seconds out of ${fmt(d.duration / 60, 0)} minutes.`,
        `Over ten flights: <b>${fmt(pol.learned.tracked_s, 0)}</b> radar-seconds with the learned policy, <b>${fmt(pol['always barrage'].tracked_s, 0)}</b> with barrage noise throughout, <b>${fmt(pol['always silent'].tracked_s, 0)}</b> with none.`] };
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
