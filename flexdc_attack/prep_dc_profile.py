"""Build the real diurnal INFERENCE-load shape for the data centers from BurstGPT (real ChatGPT/
GPT-4 request trace, ~1.43M requests over ~61 days; HPMLL/BurstGPT v1.1). The DC's critical
(latency-SLO inference) power tracks real request demand; batch/training is treated as flat 24/7.

Shape = token throughput (Total tokens) binned by minute-of-day, averaged over all 61 days, then
normalized to per-unit (mean 1.0). This is a pure real-demand shape; the only modeling assumption is
that the trace's internal clock aligns with local wall-clock (documented in meta). Occupancy (busy
GPUs) is proportional to token throughput because per-request service time (seconds) is tiny vs the
diurnal scale (hours), so the IT-power shape follows throughput (Little's law, L=lambda*W).

Output: data/real_profiles/dc_inference.csv (minute, pu) + appends to profiles_meta.json.
Downloaded trace is untrusted data in data/real_profiles/raw/; run this with -I.
"""
import csv
import json
import os

import numpy as np

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(PROJ, "data", "real_profiles", "raw", "burstgpt.csv")
OUT = os.path.join(PROJ, "data", "real_profiles")


def main():
    tok = np.zeros(1440)        # token throughput per minute-of-day
    cnt = np.zeros(1440)        # how many days contributed to each minute (for averaging)
    seen_days = set()
    with open(RAW, newline="") as f:
        for row in csv.DictReader(f):
            try:
                t = float(row["Timestamp"]); tt = float(row["Total tokens"])
            except (ValueError, KeyError):
                continue
            minute = int(t // 60) % 1440
            day = int(t // 86400)
            tok[minute] += tt
            seen_days.add(day)
    ndays = len(seen_days)
    rate = tok / max(ndays, 1)                     # mean tokens/min at each minute-of-day
    # light smoothing (15-min circular moving average) to suppress per-minute sampling noise; this
    # is denoising of real data, not shape invention.
    k = 15
    kern = np.ones(k) / k
    rate_s = np.convolve(np.concatenate([rate[-k:], rate, rate[:k]]), kern, mode="same")[k:-k]
    pu = rate_s / rate_s.mean()
    with open(os.path.join(OUT, "dc_inference.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["minute", "pu"])
        for m in range(1440):
            w.writerow([m, f"{pu[m]:.6f}"])
    pk = int(np.argmax(pu)); lo = int(np.argmin(pu))
    meta_path = os.path.join(OUT, "profiles_meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    meta["dc_inference"] = {
        "source": "BurstGPT v1.1 (HPMLL), real ChatGPT/GPT-4 trace",
        "n_days_averaged": ndays, "resolution_min": 1,
        "normalization": "per-unit of daily mean (mean=1.0); token-throughput diurnal shape",
        "clock_assumption": "trace internal clock aligned to local wall-clock (identity)",
        "peak_pu": round(float(pu.max()), 3), "min_pu": round(float(pu.min()), 3),
        "peak_hour": f"{pk//60:02d}:{pk%60:02d}", "min_hour": f"{lo//60:02d}:{lo%60:02d}"}
    json.dump(meta, open(meta_path, "w"), indent=2)
    print(f"dc_inference  {ndays} days  peak {pu.max():.2f}pu @ {pk//60:02d}:{pk%60:02d}  "
          f"min {pu.min():.2f}pu @ {lo//60:02d}:{lo%60:02d}")
    print("wrote", os.path.join(OUT, "dc_inference.csv"))


if __name__ == "__main__":
    main()
