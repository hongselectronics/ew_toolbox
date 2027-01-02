# Using ew_toolbox in Spyder

The toolbox is a plain Python package, so Spyder can use it like any other. The scripts in
[`examples/`](../examples) are written for Spyder's way of working: each is split into cells with `# %%`,
so a cell runs with Ctrl+Enter (Shift+Enter runs it and moves to the next), figures land in the Plots
pane, and every result stays in the Variable Explorer to open and poke at.

For a route through them in a sensible order, with something to try at each stop, see
[`tour.md`](tour.md).

**[Try them in the browser first](https://hongselectronics.github.io/ew_toolbox/examples/)**: every script, cell by
cell, with its saved output; press Run to run it there (Pyodide), change the code and run it again, or open it in
Colab. Nothing to install.

| Script | What it does | Time |
| --- | --- | --- |
| `01_calculators.py` | J/S, burn-through, radar horizon, pulse arithmetic | instant |
| `02_deinterleaving.py` | an interleaved pulse stream sorted and scored, every method compared | seconds |
| `03_hf.py` | an ionosphere, a ray fan, skip distance, MUF, ionograms | about 20 s |
| `04_geolocation.py` | TDOA and AOA fixes, error ellipses checked by Monte Carlo, GDOP | seconds |
| `05_direction_finding.py` | a KrakenSDR-style circle: Bartlett, Capon, MUSIC, calibration, Watson-Watt, a fix from a car | seconds |
| `06_sea_propagation.py` | two rays over the sea, an evaporation duct, the parabolic equation, fading | about 25 s |
| `07_satcom.py` | dishes, rain, a jammed link, finding the jammer through two satellites | seconds |
| `08_sar.py` | a reflector focused by backprojection, then ships at sea | about 80 s |
| `09_esm_and_search.py` | the ESM chain, scan-timing geolocation, the wideband search receiver | seconds |
| `10_scenarios_and_tacview.py` | the mission run six ways, and a Tacview recording | seconds |
| `11_drfm_and_isrj.py` | DRFM spurs; interrupted-sampling false targets on a chirp, and blanking them | seconds |
| `12_lpi_intercept.py` | FMCW and polyphase codes in noise, measured; the intercept budget | seconds |
| `13_phased_arrays.py` | tapers, grating lobes, squint, errors, phase bits; adaptive nulls on jammers | seconds |
| `14_isar.py` | a rolling frigate: the imaging window chosen and checked, and a rotating antenna's rate | about 25 s |
| `15_air_to_ground.py` | line of sight over buildings, the best altitude, a link over the sea, a jammed control link | about 25 s |
| `16_sea_clutter_cfar.py` | spiky sea, CFAR false alarms, a clutter fit, a weak ship found by the double threshold | about 30 s |
| `17_modulation_classification.py` | constellations named from cumulants; carrier offset found and removed | about 10 s |
| `18_stap.py` | the clutter ridge, SINR loss with a jammer, a slow mover found among clutter | about 5 s |
| `19_sar_ocean_waves.py` | a wind sea imaged from the air and from space; wave direction from two looks | about 5 s |
| `20_recordings.py` | SigMF and raw IQ files; bearings from a five-channel capture; a modulation named blind | seconds |
| `21_ionosphere_maps.py` | foF2, hmF2 and MUF anywhere from IRI's maps; a world map; the Dayton-London circuit through a day and its rays at dawn; a coverage map; delay and Faraday rotation to a satellite | about 45 s |
| `23_sar_interference.py` | why a ground emitter whites out a stripe in a radar satellite's image, the power it takes, and locating it from passes both ways | about 45 s |
| `24_hf_radar_analyser.py` | find, measure and name the HF radars in a band, and see one radar's paths through the ionosphere | about 15 s |
| `27_frft_detect.py` | a chirp caught by the fractional Fourier transform; the peak loss between samples and the oversampled fix | about 15 s |
| `25_sar_rfi_scan.py` | find interference emitters where stripe lines from several passes meet; a cell for the live Sentinel-1 archive | about 10 s |
| `28_isrj_windows.py` | interrupted-sampling jamming with rectangular and flat-top slices: how many false targets and how even | seconds |
| `26_pd_radar.py` | an airborne pulse-Doppler radar: blind zones, folded clutter, detection, one dwell, its pulse train to ESM | about 5 s |
| `29_stagger_dsr.py` | staggered emitters on one frequency separated by their frames from arrival times alone | about 15 s |
| `22_sar_wide_swath.py` | five receive channels let the PRF fall to a fifth: ghosts with one channel and after reconstruction, the noise cost of the PRF, channel mismatch | about 15 s |
| `40_mode_id.py` | the HF mode named from public standards: proved, probable or unknown | seconds |
| `41_vdsl_sideband.py` | VDSL2 leakage found by its cyclic extension, its tones and notches; a signal on the other sideband | seconds |
| `42_cyclic_spectrum.py` | the cyclic spectrum of BPSK and QPSK, its features through fading, and the identifier's check | under a minute |
| `39_bit_reader.py` | bits from an unknown signal: rate, frame, character code and text, found blind | seconds |
| `38_hf_fading.py` | HF fading channels (Watterson, ITU-R F.1487): the presets, the taps, a signal through the poor channel | seconds, minutes for the table |
| `37_antenna_rcs.py` | an antenna's echo against its load, a phased array's echo and its Bragg lobes, checkerboard cancellation | seconds |
| `36_array_shapes.py` | arrays on convex and concave arcs, a concave focus, a ring round a mast, thinned arrays | about 20 s |
| `35_array_focus.py` | an array focused on a near point against far-field steering, the focal spot and shift, a planar array | seconds |
| `34_spyserver.py` | SpyServers: the public directory, a local test server streamed into the band buffer, a cell for a real one | seconds |
| `33_band_buffer.py` | a minute of band in memory: every signal boxed and named, and a burst named after it went off the air | about 30 s |
| `32_signal_id.py` | name a signal's modulation among fifteen classes, its evidence, your own boxes, recognition curves | about a minute |
| `31_kiwi_tdoa.py` | an HF transmitter located from simulated KiwiSDR recordings: one correlation per pair against a frequency search and checks | about a minute |
| `30_radar_usage.py` | what a radar is for, from its pulses: beliefs for six emitters, your own emitter by hand, accuracy | seconds |

## Setting it up

Spyder runs your code in a console that belongs to one Python environment, and the toolbox has to be
installed in that environment. There are two ways to arrange it.

**Install the toolbox where Spyder already runs.** If Spyder came with Anaconda, its console uses the
conda `base` environment, which already has NumPy and Matplotlib. In an Anaconda PowerShell prompt:

```powershell
Set-Location "C:\Users\Jeremy Hong\Documents\ew_toolbox"
python -m pip install -e .
```

Expect `Successfully installed ew-toolbox-0.10.0` (or a later version) at the end. `-e` makes the install
point at your clone, so a `git pull` is all an update needs. Restart Spyder's console (Consoles, Restart
kernel), then:

```python
import ew_toolbox
print(ew_toolbox.__file__)
```

It should print a path inside your clone.

**Or point Spyder at the toolbox's own environment.** If you keep the toolbox in a separate venv, set
Spyder to use that venv's interpreter (Tools, Preferences, Python interpreter, "Use the following Python
interpreter", and pick the venv's `Scripts\python.exe`). Spyder needs its `spyder-kernels` package in that
environment, at the version its own release expects. Start a new console, and Spyder will name the version
range it needs if the package is missing or wrong. Then install that version:

```powershell
& "C:\Users\Jeremy Hong\Documents\venvs\ew_toolbox\Scripts\python.exe" -m pip install "spyder-kernels>=3.0,<3.1"
```

The range in that command is only an example: replace it with the one Spyder names.

## Plots

Spyder shows Matplotlib figures in its Plots pane by default. Everything in the package that draws
takes an `ax=` argument or returns its figures, and none of it calls `plt.show()` or chooses a backend,
so it works with Spyder's inline plots and with an interactive window alike. The worked scenes follow
one pattern:

```python
from ew_toolbox.df import demos

lines, figs, data = demos.run_fix()     # text, figures by name, the numbers behind them
print("\n".join(lines))
figs["fix"].savefig("fix.png", dpi=150)
```

The `ew-toolbox` command line saves figures to files without opening windows. Called from Spyder's
console (`from ew_toolbox import cli`), it leaves the console's plotting alone.
