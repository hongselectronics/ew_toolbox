// The Python scene exporter supplies the FFT bins. Rebuild history by scene time so
// pausing, rewinding and jumping over a beam crossing all give the same display.
const $ = (id) => document.getElementById(id);
const views = $('views'), receiver = $('receiver'), hold = $('hold');
const rain = $('rain');
const buttons = [...views.querySelectorAll('button')];
let enabled = false, lastActive = false, lastData, lastRx, lastIndex, lastWet, lastHold, rows, history;
buttons.forEach((b, i) => b.addEventListener('click', () => { enabled = i === 1; }));

function level(d, rx, k, wet) {
  const path = d.paths[rx];
  return d.reference_db - path.fspl_db[k] - path.terrain_db[k] - (path.sea_db?.[k] ?? 0) - (wet ? path.rain_db[k] : 0)
    + (d.gain_db?.[rx][k] ?? 0);
}

function decode(d, rx, wet) {
  if (d.receivers) {
    const bytes = atob((wet ? d.wet_receivers : d.receivers)[rx]);
    return Array.from({ length: bytes.length / d.bins }, (_, k) =>
      Float32Array.from({ length: d.bins }, (_, j) => bytes.charCodeAt(k * d.bins + j) / (d.steps_per_db ?? 1) + d.floor_db));
  }
  return d.gain_db[rx].map((gain, k) => {
    const peak = d.paths ? level(d, rx, k, wet) : gain;
    return Float32Array.from(d.pulse_db, (db) => Math.min(0, Math.max(d.floor_db, db + peak)));
  });
}

function waterfall(d) {
  const canvas = document.createElement('canvas');
  canvas.width = d.bins; canvas.height = rows.length;
  const ctx = canvas.getContext('2d'), image = ctx.createImageData(canvas.width, canvas.height);
  // Keep one fixed color scale across receivers and weather settings in each scene.
  const ceiling = d.pulse_db ? -20 : 0;
  const stops = [[5, 12, 29], [13, 33, 66], [18, 78, 126], [40, 206, 196], [255, 222, 114]];
  rows.forEach((row, k) => row.forEach((db, j) => {
    const x = Math.min(4, Math.max(0, 4 * (db - d.floor_db) / (ceiling - d.floor_db))), i = Math.min(3, Math.floor(x));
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
  const high = Math.max(...row);
  const peak = row.indexOf(high), offset = span * (peak / d.bins - 0.5);
  if (high > d.floor_db) {
    g.fillStyle = '#fff3bc'; g.beginPath(); g.arc(X(peak), Y(high), 6, 0, 2 * Math.PI); g.fill();
    $('peak').textContent = signed(+offset.toFixed(2)) + ' ' + unit + '   ·   ' + high.toFixed(1) + ' dB';
  } else {
    $('peak').textContent = 'Below display floor';
  }
  if (d.paths) {
    const path = d.paths[lastRx];
    $('level').textContent = level(d, lastRx, k, lastWet).toFixed(2) + ' dB';
    $('slant').textContent = path.km[k].toFixed(2) + ' km';
    $('fspl').textContent = path.fspl_db[k].toFixed(2) + ' dB';
    $('terrain-loss').textContent = d.terrain ? path.terrain_db[k].toFixed(2) + ' dB' : 'No map';
    const sea = path.sea_db?.[k];
    $('sea-loss').textContent = !d.terrain || sea === undefined ? 'No map' : sea === 0 ? 'None' : sea.toFixed(2) + ' dB';   // negative: the sea adds
    $('rain-loss').textContent = lastWet ? path.rain_db[k].toFixed(3) + ' dB' : 'Off';
  }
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
    $('propagation').hidden = !d.paths;
    rain.disabled = !d.paths?.[0].rain_db;
    if (rain.disabled) rain.checked = false;
    $('rain-control').querySelector('span').textContent = rain.disabled
      ? 'Rain model unavailable at this frequency' : 'Rain cell · 25 mm/h over 10 km';
    $('level-label').textContent = d.pulse_db ? 'Pulse level' : 'Carrier level';
    const note = d.pulse_db
      ? 'Simulated ' + d.pulse_us + ' µs pulse. Strongest beam gain in 100 ms.'
      : 'Simulated carrier. The FFT peak varies with bin alignment.';
    $('reference').textContent = note + (d.paths ? ' 0 dB assumes ' + d.reference_db + ' dB of loss at full gain.' : '');
  }
  const wet = !rain.disabled && rain.checked;
  if (lastData !== d || lastRx !== receiver.selectedIndex || lastWet !== wet) {
    lastData = d; lastRx = receiver.selectedIndex;
    lastWet = wet; rows = decode(d, lastRx, wet); history = waterfall(d); lastIndex = -1;
  }
  const k = Math.min(rows.length - 1, Math.max(0, Math.floor(t / d.step_s + 1e-8)));
  if (lastIndex !== k || lastHold !== hold.checked) {
    draw(d, k); lastIndex = k; lastHold = hold.checked;
  }
}
