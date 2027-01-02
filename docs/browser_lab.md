# The toolbox in the browser

**[Open the lab](https://hongselectronics.github.io/ew_toolbox/lab/)**: EW Toolbox itself, running in a browser tab.
Make a test signal of any of the mode namer's 19 modes (through an HF fading channel if you like), or open a
recording, drag across its spectrum to pick one signal, and name its mode, read its bits, identify its modulation or
look at its cyclic spectrum. Any `ew-toolbox` command that needs no file, network or radio runs there too, and so
does Python, with the current signal as `x` at `fs` Hz. The guides' command blocks have "Run in the browser" links
that open the lab on that command.

Nothing is installed and nothing leaves your computer: [Pyodide](https://pyodide.org) (Python 3.14 compiled to
WebAssembly, with NumPy and Matplotlib) comes from jsDelivr, once, and the package comes from this site as a zip
(`docs/lab/ew_toolbox.zip`). Python runs in a Web Worker, so the page stays live while it computes.

## The examples

**[The examples gallery](https://hongselectronics.github.io/ew_toolbox/examples/)** shows every script in
`examples/` as its `# %%` cells, with the output each cell gave in desktop Python. Run runs a cell here, in the same
Pyodide worker as the lab, after any cells before it that have not run yet; the variables stay between cells, as in
Spyder, until Reset. The code can be changed before running it. Each script also opens in Colab (a notebook made from
it, whose first cell installs the toolbox) and downloads as the `.py`.

One script cannot run in a tab: `34_spyserver.py` starts a local SpyServer on a socket in a thread. The slow ones
(HF propagation, SAR, ISAR, fading curves) run, but slower than on your own Python; they are marked.

`tools/build_examples.py` makes `docs/examples/` from the scripts; `tests/test_examples_gallery.py` fails if the code
shown differs from the scripts. Saved outputs (small WebP figures) are refreshed with each release, with
`python tools/build_examples.py --outputs`; a cell whose code changed in between shows no saved output until then.

## Recordings

- **WAV, two channels**: I and Q, the WAV's rate being the IQ sample rate (8, 16, 24 or 32-bit PCM).
- **WAV, one channel**: a receiver's audio, USB say. It is turned into its analytic signal, so a signal at 1500 Hz in
  the audio sits at +1500 Hz in the box. (`recordings.read_wav` does the same outside the browser.)
- **SigMF**: choose both the `.sigmf-meta` and the `.sigmf-data`.

The lab keeps the first 30 seconds. With a band dragged out of the spectrum, the tools work on that band alone,
moved to zero and decimated (`identify.cut`); without one, on the whole box.

## What does not run

Commands that reach the internet or a radio (`live-check`, the KiwiSDR and SpyServer sources, Command: Modern
Operations' live link, the Sentinel-1 scan, the hardware commands) do not work in a browser tab; the guides give them
no run link. Long runs (`--curves` with many trials) work, but slower than on your own Python.

## Which version

The zip is rebuilt with each release (`python tools/build_lab.py`, and the gallery's outputs with
`python tools/build_examples.py --outputs`), not with every change, so the repository does
not grow by a megabyte a commit. The lab shows the version it runs; `tests/test_lab.py` fails when the zip's version
is not the package's. The Python the page calls is `docs/lab/lab_glue.py`, tested in CPython by the same file.

To try the page without the CDN (as the tests here did), put a copy of Pyodide on the same site and open
`lab/?pyodide=/your-copy/`; only a path on the same site is accepted.
