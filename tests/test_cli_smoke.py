"""Every command runs: the ones no other test calls, each once with small settings.

The other tests check the numbers; these check the command layer around them (arguments, printing, saving files)
does not fail. Slow commands run only with EW_TOOLBOX_SLOW=1.
"""

import os
import shutil

import pytest

QUICK = [
    "burnthrough --jammer-eirp-dbw 30 --radar-eirp-dbw 80 --target-rcs-m2 5 --frequency-hz 10e9 --jr-range-m 50e3",
    "plot-js --jammer-eirp-dbw 30 --radar-eirp-dbw 80 --target-rcs-m2 5 --frequency-hz 10e9 --jr-range-m 50e3 "
    "--out js.png",
    "unambig-range --prf-hz 1000",
    "horizon --radar-height-m 20 --target-height-m 100",
    "hop-overlap --jammer-bw-hz 5e6 --hop-set-bw-hz 50e6",
    "plot-rgpo",
    "search-demo",
    "esm-chain",
    "hf-rays",
    "hf-ionogram",
    "hf-bragg",
    "hf-sweep --fstep 4",
    "geo-tdoa",
    "geo-fdoa",
    "geo-crlb",
    "array",
    "a2g",
    "sar-waves",
    "lpi",
    "drfm-spurs",
    "isrj",
    "df-spectra",
    "df-accuracy",
    "df-multipath",
    "df-fix",
    "iq-sim",
    "elint-report",
    "stream-deinterleave",
    "benchmark --sweep jitter --trials 1 --out-dir bench",
]

SLOW = [
    "hf-coverage --max-range-km 1500",
    "hf-range-doppler",
    "hf-swr",
    "hf-dashboard",
    "cfar",
    "modclass --symbols 256",
    "sar-sea --part ghosts --no-clutter",
    "search-sensitivity --trials 2 --noise-s 0.2",
    "iq-channelize-demo --seeds 1",
]


def _run(monkeypatch, tmp_path, line):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ew_toolbox import cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["ew-toolbox", *line.split()])
    try:
        cli.main()
    finally:
        plt.close("all")


@pytest.mark.parametrize("line", QUICK, ids=[q.split()[0] for q in QUICK])
def test_quick_command(monkeypatch, tmp_path, capsys, line):
    _run(monkeypatch, tmp_path, line)
    assert capsys.readouterr().out.strip()


@pytest.mark.parametrize("line", SLOW, ids=[q.split()[0] for q in SLOW])
def test_slow_command(monkeypatch, tmp_path, capsys, line):
    if not os.environ.get("EW_TOOLBOX_SLOW"):
        pytest.skip("slow command: set EW_TOOLBOX_SLOW=1 to run it")
    _run(monkeypatch, tmp_path, line)
    assert capsys.readouterr().out.strip()


def test_pdw_files_round_trip(monkeypatch, tmp_path, capsys):
    """pdw-sim writes PDWs; deinterleave, plot-pdw and iq-info read what the commands write."""
    _run(monkeypatch, tmp_path, "pdw-sim --out pdws.csv")
    _run(monkeypatch, tmp_path, "deinterleave --in pdws.csv --presort --out labelled.csv --plot pdws.png")
    _run(monkeypatch, tmp_path, "plot-pdw --in labelled.csv --out-prefix pdw")
    _run(monkeypatch, tmp_path, "iq-waveform --out-prefix wave")
    _run(monkeypatch, tmp_path, "iq-info wave.cf32 --fs 20e6")
    out = capsys.readouterr().out
    assert (tmp_path / "labelled.csv").exists() and "20 MS/s" in out


def test_sounding_video_wants_a_video_name(monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="soundtrack"):
        _run(monkeypatch, tmp_path, "hf-sounding-video --out v.gif")


@pytest.mark.skipif(not shutil.which("ffmpeg") or not os.environ.get("EW_TOOLBOX_SLOW"),
                    reason="needs ffmpeg and EW_TOOLBOX_SLOW=1")
def test_sounding_video(monkeypatch, tmp_path):
    _run(monkeypatch, tmp_path, "hf-sounding-video --fstep 4 --fps 4 --out v.mp4")
    assert (tmp_path / "v.mp4").stat().st_size > 10_000
