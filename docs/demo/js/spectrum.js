// The Python scene exporter supplies the FFT bins. Rebuild history by scene time so
// pausing, rewinding and jumping over a beam crossing all give the same display.
const $ = (id) => document.getElementById(id);
const views = $('views'), receiver = $('receiver'), hold = $('hold');
const buttons = [...views.querySelectorAll('button')];
let enabled = false, lastActive = false, lastData, lastRx, lastIndex, lastHold, rows, history;
buttons.forEach((b, i) => b.addEventListener('click', () => { enabled = i === 1; }));

function decode(d, rx) {
  if (d.receivers) {
    const bytes = atob(d.receivers[rx]);
    return Array.from({ length: bytes.length / d.bins }, (_, k) =>
      Float32Array.from({ length: d.bins }, (_, j) => bytes.charCodeAt(k * d.bins + j) + d.floor_db));
  }
  return d.gain_db[rx].map((gain) => Float32Array.from(d.pulse_db, (db) => Math.max(d.floor_db, db + gain)));
}

function waterfall(d) {
  const canvas = document.createElement('canvas');
  canvas.width = d.bins; canvas.height = rows.length;
  const ctx = canvas.getContext('2d'), image = ctx.createImageData(canvas.width, canvas.height);
  const stops = [[5, 12, 29], [13, 33, 66], [18, 78, 126], [40, 206, 196], [255, 222, 114]];
  rows.forEach((row, k) => row.forEach((db, j) => {
    const x = Math.min(4, Math.max(0, 4 * (1 - db / d.floor_db))), i = Math.min(3, Math.floor(x));
    const offset = 4 * ((rows.length - 1 - k) * d.bins + j);
    for (let c = 0; c < 3; c++) image.data[offset + c] = stops[i][c] + (x - i) * (stops[i + 1][c] - stops[i][c]);
    image.data[offset + 3] = 255;
  }));
  ctx.putImageData(image, 0, 0);
  return canvas;
}

const signed = (n) => n > 0 ? '+' + n : String(n);
function draw(d, k) {
  const g = $('trace').getContext('2d'), row = rows[k];
  const left = 72, right = 616, top = 52, bottom = 262, w = right - left;
  const X = (j) => left + w * j / d.bins, Y = (db) => top + (bottom - top) * db / d.floor_db;
  const unit = d.pulse_db ? 'MHz' : 'Hz', span = d.span_hz / (d.pulse_db ? 1e6 : 1);
  g.fillStyle = '#050e21'; g.fillRect(0, 0, 664, 514);
  g.font = '500 25px "Barlow Condensed", sans-serif'; g.textBaseline = 'middle';
  const text = (s, x, y, align = 'left', color = '#b2c6db') => {
    g.fillStyle = color; g.textAlign = align; g.fillText(s, x, y);
  };
  text('RELATIVE dB', 14, 23);
  text('OFFSET  /  ' + unit, right, 23, 'right');
  g.strokeStyle = '#233755'; g.lineWidth = 1.5; g.beginPath();
  for (let v = 0; v >= d.floor_db; v -= 10) {
    g.moveTo(left, Y(v)); g.lineTo(right, Y(v));
    if (v % 20 === 0 || v === d.floor_db) text(v, left - 10, Y(v), 'right');
  }
  for (let i = 0; i <= 8; i++) {
    const x = left + w * i / 8;
    g.moveTo(x, top); g.lineTo(x, bottom);
    if (i % 2 === 0) text(signed((i / 8 - 0.5) * span), x, bottom + 24, 'center');
  }
  g.stroke();
  const line = (bins, color, width) => {
    g.beginPath();
    bins.forEach((v, j) => g.lineTo(X(j), Y(v)));
    g.lineWidth = width; g.strokeStyle = color; g.stroke();
  };
  if (hold.checked) {
    const max = row.slice();
    for (let i = 0; i < k; i++) for (let j = 0; j < d.bins; j++) max[j] = Math.max(max[j], rows[i][j]);
    line(max, '#ffc53a', 2.5);
  }
  line(row, '#6ff5e0', 3);
  const peak = row.indexOf(Math.max(...row)), offset = span * (peak / d.bins - 0.5);
  g.fillStyle = '#fff3bc'; g.beginPath(); g.arc(X(peak), Y(row[peak]), 6, 0, 2 * Math.PI); g.fill();
  $('peak').textContent = signed(+offset.toFixed(2)) + ' ' + unit + '   ·   ' + (row[peak] || 0).toFixed(1) + ' dB';
  const depth = d.pulse_db ? 80 : 60, count = Math.min(k + 1, depth);
  text('WATERFALL', left, 331); text('Newest at top', right, 331, 'right');
  g.imageSmoothingEnabled = false;
  g.drawImage(history, 0, rows.length - k - 1, d.bins, count, left, 356, w, 150 * count / depth);
  text('0 s', left - 10, 368, 'right'); text('−' + depth * d.step_s + ' s', left - 10, 494, 'right');
  g.strokeStyle = '#385062'; g.lineWidth = 1.5; g.strokeRect(left, 356, w, 150);
}

export function updateSpectrum(scene, t, film) {
  const source = scene.d.id === 'hunt' ? scene.d : scene.d.id === 'scan' ? scene.d.ships[scene.pick] : null;
  const d = source?.spectrum, active = !!d && enabled && !film;
  if (views.hidden !== (!d || film)) views.hidden = !d || film;
  if (active !== lastActive) {
    lastActive = active;
    $('spectrum').hidden = !active;
    $('panel').classList.toggle('analyzer', active);
    buttons.forEach((b, i) => b.setAttribute('aria-pressed', String(i === Number(active))));
  }
  if (!active) return;
  if (lastData !== d) {
    const channels = d.receivers ?? d.gain_db, index = receiver.selectedIndex;
    receiver.replaceChildren(...channels.map((_, i) => new Option('RX' + i, i)));
    receiver.selectedIndex = index >= 0 && index < channels.length ? index : 0;
    $('carrier').textContent = (source.f0_mhz ?? source.freq_mhz) + ' MHz';
    $('reference').textContent = d.pulse_db
      ? 'Simulated ' + d.pulse_us + ' µs pulse. Each row uses the strongest beam gain in 100 ms. Zero dB is the on-axis peak.'
      : 'Simulated carrier at the receiver’s Doppler shift. One Hann FFT per second. Zero dB is a unit tone on a bin center.';
  }
  if (lastData !== d || lastRx !== receiver.selectedIndex) {
    lastData = d; lastRx = receiver.selectedIndex;
    rows = decode(d, lastRx); history = waterfall(d); lastIndex = -1;
  }
  const k = Math.min(rows.length - 1, Math.max(0, Math.floor(t / d.step_s + 1e-8)));
  if (lastIndex !== k || lastHold !== hold.checked) {
    draw(d, k); lastIndex = k; lastHold = hold.checked;
  }
}
