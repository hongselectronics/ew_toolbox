"""Build docs/recognition/data.json: every test signal the mode namer was given, what it said, and how well its
confidence is calibrated.

    python tools/build_recognition.py                 # runs the trials (about 20 minutes on two cores)
    python tools/build_recognition.py --jobs 4
    python tools/build_recognition.py --records a.json b.json   # from saved modes.trials() output

The trials are ew_toolbox.modclass.modes.trials(): 19 modes, SNR 0 to 30 dB in the occupied bandwidth, 10 test
signals each, in white noise and through the good, moderate and poor channels of ITU-R F.1487. The calibration is
fitted on the even trials and scored on the odd ones, then refitted on all of them for the table in modes.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ew_toolbox.modclass import modes as M  # noqa: E402

OUT = ROOT / "docs" / "recognition" / "data.json"
CHANNELS = ("awgn", "good", "moderate", "poor")
SNRS = (0, 5, 10, 15, 20, 30)
TRIALS = 10


def _one(ch):
    return M.trials(snrs=SNRS, n=TRIALS, channels=(None if ch == "awgn" else ch,))


def ece(conf, right, bins=10):
    """Expected calibration error over equal-width confidence bins."""
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        if m.any():
            e += m.mean() * abs(conf[m].mean() - right[m].mean())
    return float(e)


def fit(records):
    """The chance a name is right, by status (and weak or not for probable): {"proved": p, ...}."""
    out = {}
    for key, sel in (("proved", lambda r: r[5] == "proved"),
                     ("probable", lambda r: r[5] == "probable" and r[6] >= M.PROBABLE_WEAK),
                     ("probable_weak", lambda r: r[5] == "probable" and r[6] < M.PROBABLE_WEAK)):
        rs = [r for r in records if sel(r)]
        out[key] = round(sum(r[4] == r[0] for r in rs) / len(rs), 3) if rs else None
    return out


def _chance(table, r):
    if r[5] == "proved":
        return table["proved"]
    return table["probable" if r[6] >= M.PROBABLE_WEAK else "probable_weak"]


def reliability(records, table=None, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    conf = np.array([r[6] if table is None else _chance(table, r) for r in records])
    right = np.array([r[4] == r[0] for r in records], float)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
        rows.append([round(float(lo), 2), round(float(hi), 2), int(m.sum()),
                     round(float(conf[m].mean()), 4) if m.any() else None,
                     round(float(right[m].mean()), 4) if m.any() else None])
    return rows, ece(conf, right, bins)


def build(records):
    named = [r for r in records if r[4] is not None]
    train = [r for r in named if r[3] % 2 == 0]
    test = [r for r in named if r[3] % 2 == 1]
    held = fit(train)
    raw_rows, raw_ece = reliability(test)
    cal_rows, cal_ece = reliability(test, held)
    full = fit(named)
    keys = [m.key for m in M.LIBRARY]
    index = {k: i for i, k in enumerate(keys)}
    code = {"proved": 2, "probable": 1, "unknown": 0}
    rows = [[index[r[0]], SNRS.index(r[1]), CHANNELS.index(r[2]), r[3],
             -1 if r[4] is None else index[r[4]], code[r[5]], r[6]] for r in records]
    return {
        "about": "Every test signal the mode namer was given and what it said; see tools/build_recognition.py.",
        "modes": [{"key": m.key, "name": m.name, "group": m.group, "proof": bool(m.proof)} for m in M.LIBRARY],
        "snrs": list(SNRS), "channels": list(CHANNELS), "trials": TRIALS,
        "columns": ["mode", "snr", "channel", "trial", "named", "status", "confidence"],
        "rows": rows,
        "calibration": {
            "weak_below": M.PROBABLE_WEAK,
            "held_out": {"fit_on": "even trials", "scored_on": "odd trials", "table": held,
                         "raw": {"ece": round(raw_ece, 4), "bins": raw_rows},
                         "calibrated": {"ece": round(cal_ece, 4), "bins": cal_rows},
                         "brier_raw": round(float(np.mean([(r[6] - (r[4] == r[0])) ** 2 for r in test])), 4),
                         "brier_calibrated": round(float(np.mean([(_chance(held, r) - (r[4] == r[0])) ** 2
                                                                  for r in test])), 4)},
            "table": full,
        },
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", nargs="*", help="saved modes.trials() output (JSON lists of records)")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    if a.records:
        records = [tuple(r) for f in a.records for r in json.loads(Path(f).read_text())]
    else:
        from multiprocessing import Pool
        with Pool(a.jobs) as p:
            records = [tuple(r) for part in p.map(_one, CHANNELS) for r in part]
    data = build(records)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    c = data["calibration"]
    print(f"wrote {OUT.relative_to(ROOT)}: {len(records)} test signals")
    print(f"held out: ECE {c['held_out']['raw']['ece']:.3f} raw, {c['held_out']['calibrated']['ece']:.3f} calibrated; "
          f"Brier {c['held_out']['brier_raw']:.4f} -> {c['held_out']['brier_calibrated']:.4f}")
    print(f"table for modes.CHANCE_RIGHT: {c['table']}")
    if c["table"] != M.CHANCE_RIGHT:
        print("modes.CHANCE_RIGHT differs from this table: update it")


if __name__ == "__main__":
    main()
