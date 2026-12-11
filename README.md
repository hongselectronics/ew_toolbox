# EW Toolbox

[![CI](https://github.com/hongselectronics/ew_toolbox/actions/workflows/ci.yml/badge.svg)](https://github.com/hongselectronics/ew_toolbox/actions/workflows/ci.yml)

Open-source electronic warfare analysis tools in Python. There are two parts:

1. **Radar pulse deinterleaving testbed**: a reproducible benchmark for one of
   the core problems in ESM/ELINT processing. It has three pieces:
   - a synthetic pulse-environment generator with ground truth
   - reference implementations of the classic deinterleaving algorithms
   - a scoring harness that sweeps scenario difficulty
2. **EW calculators**: quick-look link-budget, J/S, burn-through, radar horizon
   and related formulas with CLI, GUI and plots.

> Everything here is generic and educational: open-literature methods and
> synthetic, textbook-style emitter parameters. Nothing represents a real system.
> The models are not for mission planning.

---

## Why a deinterleaving benchmark?

An ESM receiver sees one interleaved stream of pulses from every radar in view.
It records each pulse as a **pulse descriptor word** (PDW): time of arrival,
frequency, pulse width and amplitude. *Deinterleaving* separates that stream back
into individual emitters and estimates each one's pulse repetition interval
(PRI).

Published deinterleaving work is hard to compare. Most papers test on private
or ad-hoc synthetic data with different impairment models and different metrics.
This project provides:

- **A seeded generator** for constant, jittered, staggered, dwell-and-switch and
  sliding PRI emitters. It models receiver impairments: TOA, frequency and PW
  measurement noise, missed pulses, spurious pulses, sensitivity limits, scan
  modulation and pulse-overlap blanking.
- **Reference algorithms** behind one interface:
  - **CDIF**: Mardia 1989
  - **SDIF**: Milojević & Popović 1992
  - **PRI transform**: Nishiguchi & Kobayashi 2000

  Each runs with or without a frequency/pulse-width **presort** stage. All share
  a sequence-search back end that tolerates missing pulses.
- **Metrics** that stay meaningful from 1 to 10+ emitters:
  - emitter recovery (pulse-level F1 ≥ 0.8)
  - pulse accuracy
  - adjusted Rand index
  - false/fragment clusters
  - PRI estimation error
- **Difficulty sweeps** over emitter count, missed-pulse probability, PRI jitter
  and spurious-pulse rate. Each produces a CSV and a figure.

Method details, design decisions and the current results are in
[`docs/deinterleaving.md`](docs/deinterleaving.md).

## Install

```bash
git clone https://github.com/hongselectronics/ew_toolbox.git
cd ew_toolbox
python -m pip install -e ".[dev]"
python -m pytest -q
```

This installs the `ew-toolbox` command. `python -m ew_toolbox.cli` works the
same way.

## Deinterleaving quick start

```bash
# 1. Make a random scene: 5 generic emitters, 5 % missed pulses, 2 kHz of spurious pulses
ew-toolbox pdw-sim --n-emitters 5 --seed 3 --miss-prob 0.05 --spurious-rate-hz 2000 \
    --out pdws.csv --save-scenario scenario.json

# 2. Deinterleave it and score against ground truth
ew-toolbox deinterleave --in pdws.csv --method sdif --presort \
    --scenario scenario.json --plot result.png

# 3. Diagnostic plots: PDW stream, difference histograms, PRI transform
ew-toolbox plot-pdw --in pdws.csv --out-prefix scene

# 4. Full benchmark (all sweeps, 10 scenarios per point; several minutes)
ew-toolbox benchmark --trials 10 --out-dir benchmark_results
```

Example output from step 2:

```text
2630 pulses -> 5 emitters (85.5% of pulses assigned)
  #0: PRI   1154.35 us  stagger x2     334 pulses  f~2.024 GHz
  #1: PRI    423.47 us  stagger x2     896 pulses  f~3.506 GHz
  #2: PRI    731.02 us  periodic       261 pulses  f~3.819 GHz
  #3: PRI   1118.75 us  periodic       170 pulses  f~11.362 GHz
  #4: PRI    320.97 us  periodic       588 pulses  f~11.389 GHz
Score: recovery 1.00  pulse accuracy 1.000  ARI 1.000  false clusters 0  PRI error 3.87e-08
```

The 14.5 % of unassigned pulses are the injected spurious pulses. They are
correctly left out.

To define your own scene, write a JSON file (see
[`examples/mixed_scene.json`](examples/mixed_scene.json)) and pass it with
`pdw-sim --scenario`. Use it from Python like this:

```python
from ew_toolbox.deinterleave import Emitter, Receiver, Scenario, deinterleave, score, DeinterleaveConfig

sc = Scenario(
    emitters=[
        Emitter("A", "constant", [313e-6], 9.0e9, 1e-6),
        Emitter("B", "stagger", [410e-6, 470e-6, 530e-6], 5.6e9, 1e-6),
        Emitter("C", "jitter", [829e-6], 11.7e9, 14e-6, jitter_frac=0.05),
    ],
    receiver=Receiver(miss_prob=0.05, spurious_rate_hz=1000),
    duration_s=0.2, seed=1,
)
pdws = sc.generate()
result = deinterleave(pdws, "sdif", DeinterleaveConfig(presort=True))
print(score(sc, pdws.label, result))
```

## Benchmark results

![Emitter-count sweep](docs/benchmark/n_emitters.png)

All four sweeps, with discussion, are in [`docs/deinterleaving.md`](docs/deinterleaving.md).
The raw per-run CSVs are in [`docs/benchmark/`](docs/benchmark/).

## EW calculators

- FSPL and EIRP
- J/S and burn-through range estimates
- PRI, duty cycle and unambiguous range
- Coherent false-target delay-to-range spacing
- Geometric radar horizon
- Frequency-hop overlap probability
- Plots: J/S against target range, RGPO delay profiles

```bash
ew-toolbox js --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000 --target-range-m 40000
ew-toolbox burnthrough --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000
ew-toolbox unambig-range --prf-hz 2000
ew-toolbox horizon --radar-height-m 10 --target-height-m 1000
ew-toolbox hop-overlap --jammer-bw-hz 2.5e7 --hop-set-bw-hz 1e8
ew-toolbox plot-js --jammer-eirp-dbw 55 --radar-eirp-dbw 70 --target-rcs-m2 3 \
  --frequency-hz 1e10 --jr-range-m 80000 --out js_sweep.png
ew-toolbox plot-rgpo --out rgpo.png
python -m ew_toolbox.gui    # Tkinter GUI for the calculators
```

## Project layout

```text
ew_toolbox/
  calculators.py, cli.py, gui.py, plots.py   EW calculators, CLI, GUI
  deinterleave/
    pdw.py          PDW container + CSV I/O
    scenario.py     generic emitter / receiver models, seeded generator, JSON I/O
    algorithms.py   CDIF, SDIF, PRI transform, presort, sequence search
    metrics.py      ARI, pulse accuracy, emitter recovery, PRI error
    benchmark.py    difficulty sweeps, CSV I/O, summaries
    plots.py        PDW, histogram, PRI-transform and benchmark figures
docs/
  deinterleaving.md   method notes and results
  benchmark/          benchmark CSVs and figures
examples/
  mixed_scene.json
tests/
```

## References

- H. K. Mardia, "New techniques for the deinterleaving of repetitive sequences," *IEE Proc. F*, 136(4), 1989.
- D. J. Milojević and B. M. Popović, "Improved algorithm for the deinterleaving of radar pulses," *IEE Proc. F*, 139(1), 1992.
- K. Nishiguchi and M. Kobayashi, "Improved algorithm for estimating pulse repetition intervals," *IEEE Trans. AES*, 36(2), 2000.
- R. G. Wiley, *ELINT: The Interception and Analysis of Radar Signals*, Artech House, 2006.

## License

MIT. See [`LICENSE`](LICENSE).
