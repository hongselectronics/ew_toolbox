"""Signal parameters from CMO's own database, read on the user's computer while the live view runs.

CMO ships its databases as SQLite files (``DB/DB3K_*.db3``, ``DB/CWDB_*.db3``). Their ``DataSensor`` table
has, for most radars, the frequency band, peak power, pulse width, PRF, beamwidths and scan interval, and for
jammers the power, gain and bandwidth. With it, :class:`.live.LiveScene` gives each active sensor its own
numbers instead of a generic class's. Nothing from the database is copied into the repository: it is opened
read-only from the game's folder each time, and the tests use a small made-up file with the same columns.

Each scenario uses one database, and the same id means different sensors in different databases, so
:func:`choose` opens them all and keeps the one whose names match the sensors CMO reports.
"""

from __future__ import annotations

import glob
import hashlib
import math
import os
import re
import sqlite3

# DataSensorFrequency* codes: radar bands (A to M), as EnumSensorFrequency describes them
BANDS = {1001: (30e6, 250e6), 1002: (250e6, 500e6), 1003: (500e6, 1e9), 1004: (1e9, 2e9), 1005: (2e9, 3e9), 1006: (3e9, 4e9),
         1007: (4e9, 6e9), 1008: (6e9, 8e9), 1009: (8e9, 10e9), 1010: (10e9, 20e9), 1011: (20e9, 40e9), 1012: (40e9, 60e9), 1013: (60e9, 100e9)}
RADAR, SEMI_ACTIVE, ECM = 2001, 2002, 3002
COLUMNS = ("ID, Name, Type, Role, RangeMax, ScanInterval, FrequencyLower, FrequencyUpper, FrequencyLowerIlluminate, FrequencyUpperIlluminate, "
           "RadarHorizontalBeamwidth, RadarVerticalBeamwidth, RadarPeakPower, RadarPulseWidth, RadarPRF, "
           "RadarHorizontalBeamwidthIlluminate, RadarVerticalBeamwidthIlluminate, RadarPeakPowerIlluminate, RadarPulseWidthIlluminate, "
           "RadarPRFIlluminate, ECMGain, ECMPeakPower, ECMBandwidth")


def _u(key: str, salt: str) -> float:
    return int.from_bytes(hashlib.sha1(f"{key}|{salt}".encode()).digest()[:4], "big") / 2**32


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (name or "").lower())


def find(cmo_dir: str) -> list:
    """The database files in a CMO folder, newest first within each family."""
    def number(p):
        m = re.search(r"_(\d+)", os.path.basename(p))
        return int(m.group(1)) if m else 0

    files = glob.glob(os.path.join(cmo_dir, "DB", "*.db3"))
    return sorted(files, key=lambda p: (-number(p), p))


class SensorDB:
    def __init__(self, path: str):
        self.path = path
        uri = "file:" + path.replace("\\", "/") + "?mode=ro&immutable=1"
        self.con = sqlite3.connect(uri, uri=True, check_same_thread=False)
        self.cache: dict = {}

    def row(self, dbid: int) -> dict | None:
        if dbid not in self.cache:
            cur = self.con.execute(f"SELECT {COLUMNS} FROM DataSensor WHERE ID = ?", (dbid,))
            r = cur.fetchone()
            self.cache[dbid] = None if r is None else dict(zip([c.strip() for c in COLUMNS.split(",")], r))
        return self.cache[dbid]

    def bands(self, dbid: int, illuminate: bool = False) -> list:
        table = "DataSensorFrequencyIlluminate" if illuminate else "DataSensorFrequencySearchAndTrack"
        try:
            return [BANDS[code] for (code,) in self.con.execute(f"SELECT Frequency FROM {table} WHERE ID = ?", (dbid,)) if code in BANDS]
        except sqlite3.Error:
            return []

    def matches(self, dbid: int, name: str) -> bool:
        r = self.row(dbid)
        return r is not None and _norm(r["Name"]) == _norm(name)

    def params(self, dbid: int, name: str) -> dict | None:
        """Signal parameters for one sensor, or None if this database does not describe it (or not this one)."""
        r = self.row(dbid)
        if r is None or not self.matches(dbid, name):
            return None
        key = str(dbid)
        if r["Type"] in (RADAR, SEMI_ACTIVE):
            ill = (r["RadarPeakPower"] or 0) <= 0 and (r["RadarPeakPowerIlluminate"] or 0) > 0
            sfx = "Illuminate" if ill else ""
            power, pw_us, prf = r["RadarPeakPower" + sfx] or 0, r["RadarPulseWidth" + sfx] or 0, r["RadarPRF" + sfx] or 0
            bh, bv = r["RadarHorizontalBeamwidth" + sfx] or 0, r["RadarVerticalBeamwidth" + sfx] or 0
            lo, hi = r["FrequencyLower" + sfx] or 0, r["FrequencyUpper" + sfx] or 0
            if lo <= 0 or hi <= 0:
                bands = self.bands(dbid, illuminate=ill)
                if not bands:
                    return None
                lo, hi = bands[int(_u(key, "band") * len(bands)) % len(bands)]
            if power <= 0:
                return None
            f = round((lo + (hi - lo) * _u(key, "f")) / 1e6) * 1e6 if hi > lo else lo
            bh = bh if bh > 0 else 2.0
            bv = bv if bv > 0 else bh
            gain_db = 10 * math.log10(max(26000.0 / (bh * bv), 1.0))            # an aperture's gain from its two beamwidths
            pri = 1.0 / prf if prf > 0 else 1e-3
            pw = min(pw_us * 1e-6 if pw_us > 0 else 1e-6, 0.95 * pri)            # an illuminator's "pulse" can be nearly CW
            scan = float(r["ScanInterval"] or 0)
            fire = ill or (2200 <= (r["Role"] or 0) < 2300)
            ant = (dict(type="scan", period_s=scan if scan > 0 else 6.0, phase=0.0, beam_deg=bh, floor_db=-28.0) if not fire
                   else dict(type="scan", period_s=max(scan, 1.0), phase=0.0, beam_deg=bh, floor_db=-30.0))
            return dict(kind="pulse", f_hz=float(f), pw_s=float(pw), pri_s=float(pri), erp_dbw=round(10 * math.log10(power) + gain_db, 1),
                        ant=ant, cls="fire" if fire else "db", source="db")
        if r["Type"] == ECM:
            lo, hi, power = r["FrequencyLower"] or 0, r["FrequencyUpper"] or 0, r["ECMPeakPower"] or 0
            if lo <= 0 or hi <= lo or power <= 0:
                return None
            bw = min((r["ECMBandwidth"] or 0) * 1e3, hi - lo) or (hi - lo)       # the bandwidth column reads as kHz
            return dict(kind="noise", f_hz=float((lo + hi) / 2), bw_hz=float(bw), erp_dbw=round(10 * math.log10(power) + (r["ECMGain"] or 0), 1),
                        ant=dict(type="scan", period_s=1.0, phase=0.0, beam_deg=60.0, floor_db=-15.0), cls="fire", source="db")
        return None


def choose(paths, sensors, log=None) -> SensorDB | None:
    """The database whose names match most of ``sensors`` ([(dbid, name)]); the newest on a tie. None if none match."""
    best, best_n = None, 0
    sample = list(dict.fromkeys(sensors))[:40]
    for p in paths:
        try:
            db = SensorDB(p)
            n = sum(db.matches(d, nm) for d, nm in sample)
        except sqlite3.Error:
            continue
        if n > best_n:
            best, best_n = db, n
        if sample and n == len(sample):
            break
    if log:
        log(f"  database: {os.path.basename(best.path)} ({best_n} of {len(sample)} sensors matched)" if best else "  database: none matched; generic emitters")
    return best
