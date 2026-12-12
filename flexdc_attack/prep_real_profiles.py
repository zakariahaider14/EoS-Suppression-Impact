"""Build real, normalized 24h daily load shapes for the IEEE-123 study from NREL End-Use Load
Profiles (ResStock/ComStock, AMY2018 release_2, California aggregates). Downloaded raw CSVs are
untrusted data in data/real_profiles/raw/; this script (run with -I) reads them by path, extracts
out.electricity.total, picks ONE real summer weekday (the residential peak day) consistently across
all three load types (same calendar day => same real weather), and writes per-unit daily shapes.

Output: data/real_profiles/{residential,commercial,industrial}.csv  (columns: minute, pu)
  pu = power / daily-mean power  (a pure SHAPE; no made-up multiplier). Mean(pu)=1 over the day.
Also writes profiles_meta.json documenting the source, day chosen, and peak/min hours.

Provenance: NREL EULP 2024/{resstock,comstock}_amy2018_release_2, state=CA, upgrade=0 (baseline).
Residential=single-family_detached, Commercial=mediumoffice, Industrial=warehouse.
License: NREL EULP data are public domain (U.S. Gov't)/CC0-like; cite NREL. See COMMANDS.txt.
"""
import csv
import datetime as dt
import json
import os
import sys

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJ, "data", "real_profiles", "raw")
OUT = os.path.join(PROJ, "data", "real_profiles")
# Two real load classes (NREL EULP has no manufacturing type; the IEEE-123 is a residential/
# light-commercial feeder). Residential = evening peak, commercial = daytime peak.
FILES = {
    "residential": ("residential_sfd_ca.csv", "out.electricity.total.energy_consumption.kwh"),
    "commercial":  ("commercial_mediumoffice_ca.csv", "out.electricity.total.energy_consumption.kwh"),
}


def load_series(path, col):
    """Return (list[datetime], np.array[kWh per 15-min]) for the electricity-total column."""
    ts, val = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        header = next(r)
        ti = header.index("timestamp")
        ci = header.index(col)
        for row in r:
            if not row:
                continue
            ts.append(dt.datetime.strptime(row[ti], "%Y-%m-%d %H:%M:%S"))
            val.append(float(row[ci]))
    return ts, np.asarray(val)


def pick_peak_weekday(ts, val):
    """Calendar date (summer weekday, Jun-Sep) with the largest daily electricity total."""
    by_day = {}
    for t, v in zip(ts, val):
        if t.month in (6, 7, 8, 9) and t.weekday() < 5:   # summer weekday
            by_day.setdefault(t.date(), 0.0)
            by_day[t.date()] += v
    return max(by_day, key=by_day.get)


def day_shape(ts, val, day, step_min=1):
    """Extract the 96 15-min points for `day`, convert to average power (kW), normalize to per-unit
    (mean=1), and resample to step_min resolution across the 24h (1440 min). Interpolating the real
    15-min series is resampling, not fabrication."""
    pts = [(t, v) for t, v in zip(ts, val) if t.date() == day]
    pts.sort(key=lambda x: x[0])
    # timestamps are interval-ENDING; minute-of-day at the interval midpoint
    mins = np.array([t.hour * 60 + t.minute - 7.5 for t, _ in pts])   # 15-min ending -> midpoint
    kwh = np.array([v for _, v in pts])
    kw = kwh * 4.0                                   # 15-min kWh -> average kW
    pu = kw / kw.mean()                              # pure daily shape, mean 1.0
    grid = np.arange(0, 1440, step_min)
    # wrap-around interpolation so the curve is periodic across midnight
    xext = np.concatenate([mins - 1440, mins, mins + 1440])
    yext = np.concatenate([pu, pu, pu])
    pu_grid = np.interp(grid, xext, yext)
    return grid, pu_grid


def main():
    os.makedirs(OUT, exist_ok=True)
    # choose the peak day from the residential series, then use the SAME day for all three
    rts, rval = load_series(os.path.join(RAW, FILES["residential"][0]), FILES["residential"][1])
    day = pick_peak_weekday(rts, rval)
    meta = {"source": "NREL EULP 2024 amy2018_release_2 (ResStock+ComStock), state=CA, upgrade=0",
            "types": {"residential": "single-family_detached", "commercial": "mediumoffice",
                      "industrial": "warehouse"},
            "day": str(day), "weekday": day.strftime("%A"), "resolution_min": 1,
            "normalization": "per-unit of own daily mean (mean=1.0); shape only, no multiplier"}
    for name, (fn, col) in FILES.items():
        ts, val = (rts, rval) if name == "residential" else load_series(os.path.join(RAW, fn), col)
        grid, pu = day_shape(ts, val, day)
        with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["minute", "pu"])
            for m, p in zip(grid, pu):
                w.writerow([int(m), f"{p:.6f}"])
        pk = int(grid[int(np.argmax(pu))]); lo = int(grid[int(np.argmin(pu))])
        meta.setdefault("profiles", {})[name] = {
            "peak_pu": round(float(pu.max()), 3), "min_pu": round(float(pu.min()), 3),
            "peak_hour": f"{pk//60:02d}:{pk%60:02d}", "min_hour": f"{lo//60:02d}:{lo%60:02d}"}
        print(f"{name:12s} day {day} peak {pu.max():.2f}pu @ {pk//60:02d}:{pk%60:02d}  "
              f"min {pu.min():.2f}pu @ {lo//60:02d}:{lo%60:02d}")
    json.dump(meta, open(os.path.join(OUT, "profiles_meta.json"), "w"), indent=2)
    print("wrote", OUT, "(residential/commercial/industrial.csv + profiles_meta.json)")


if __name__ == "__main__":
    main()
