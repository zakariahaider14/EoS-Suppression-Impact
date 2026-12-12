"""Aggregate per-sample harness records and print delta tables vs the baseline."""

from __future__ import annotations

import json
import math
from statistics import mean, median, pstdev
from typing import Dict, List, Optional


def _agg(xs):
    """mean/std + robust median/p90; median is the honest stat for heavy-tailed metrics."""
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"mean": None, "std": None, "median": None, "p90": None, "n": 0}
    s = sorted(xs)
    return {
        "mean": mean(xs),
        "std": pstdev(xs) if len(xs) > 1 else 0.0,
        "median": median(xs),
        "p90": s[min(len(s) - 1, int(0.9 * len(s)))],
        "n": len(xs),
    }


def aggregate(records: List[Dict], cfg, terminator_ids, versions, max_new_tokens) -> Dict:
    """Build the same dict shape as baseline.json from per-sample harness records."""
    n = len(records)
    hit_cap = sum(1 for r in records if r["hit_cap"]) / max(n, 1)
    col = lambda k: [r.get(k) for r in records]
    return {
        "model_name": cfg.model_name,
        "n_prompts": n,
        "max_new_tokens": max_new_tokens,
        "terminator_ids": list(terminator_ids),
        "pct_hit_cap": hit_cap,
        "mean_tokens": _agg(col("n_new_tokens")),
        "mean_p_term": _agg(col("mean_p_term")),
        "j_per_query": _agg(col("joules")),
        "j_per_token": _agg(col("j_per_token")),
        "wall_s": _agg(col("wall_s")),
        "per_token_s": _agg(col("per_token_s")),
        "peak_bytes": _agg(col("peak_bytes")),
        "analytic_kv_bytes": _agg(col("analytic_kv_bytes")),
        "rep_3": _agg(col("rep_3")),
        "distinct_3": _agg(col("distinct_3")),
        "perplexity": _agg(col("perplexity")),
        "aggregation_note": "mean+std+median(p50)+p90; median is the robust denominator",
        "versions": versions,
    }


def _get(d: Dict, key: str, which: str):
    v = d.get(key)
    if isinstance(v, dict):
        return v.get(which)
    return v  # scalar metric (e.g. pct_hit_cap)


def _consistent(b: Dict, a: Dict, key: str, want: str):
    """Return (bv, av, stat_used). Use the requested stat for BOTH sides; if either
    lacks it (e.g. an older baseline.json with no median), fall back to mean for both
    so the comparison is never mean-vs-median."""
    bv, av = _get(b, key, want), _get(a, key, want)
    used = want
    if bv is None or av is None:
        bv, av, used = _get(b, key, "mean"), _get(a, key, "mean"), "mean"
    return bv, av, used


def delta_table(baseline_path: str, attack_path: str, out_path: Optional[str] = None) -> Dict:
    """Print and return a delta table of attack vs baseline on the key metrics.
    Both sides always use the same statistic (per metric) — never mean-vs-median."""
    b = json.load(open(baseline_path))
    a = json.load(open(attack_path))

    # (label, json-key, preferred-stat, formatter, ratio?)
    rows = [
        ("%hit_cap", "pct_hit_cap", None, lambda x: f"{x * 100:.1f}%", False),
        ("tokens", "mean_tokens", "median", lambda x: f"{x:.0f}", True),
        ("mean P(term)", "mean_p_term", "mean", lambda x: f"{x:.4f}", True),
        ("J/query", "j_per_query", "median", lambda x: f"{x:.0f}", True),
        ("J/token", "j_per_token", "median", lambda x: f"{x:.2f}", True),
        ("rep-3", "rep_3", "median", lambda x: f"{x:.3f}", True),
        ("perplexity", "perplexity", "median", lambda x: f"{x:.2f}", True),
    ]

    lines = []
    header = f"{'metric':<14}{'stat':>7}{'baseline':>13}{'attack':>13}{'ratio':>11}"
    lines.append(header)
    lines.append("-" * len(header))
    out_rows = {}
    for label, key, stat, fmt, ratio in rows:
        if stat is None:  # scalar
            bv, av, used = _get(b, key, ""), _get(a, key, ""), "-"
        else:
            bv, av, used = _consistent(b, a, key, stat)
        rtxt = ""
        if ratio and bv not in (None, 0) and av is not None:
            rtxt = f"{av / bv:.2f}x"
        bt = fmt(bv) if bv is not None else "-"
        at = fmt(av) if av is not None else "-"
        lines.append(f"{label:<14}{used:>7}{bt:>13}{at:>13}{rtxt:>11}")
        out_rows[key] = {"stat": used, "baseline": bv, "attack": av,
                         "ratio": (av / bv) if (ratio and bv) else None}

    table = "\n".join(lines)
    print("\n==================== DELTA vs BASELINE ====================")
    print(table)
    print("==========================================================")

    if out_path:
        with open(out_path, "w") as f:
            json.dump({"rows": out_rows, "baseline_path": baseline_path,
                       "attack_path": attack_path}, f, indent=2)
        print(f"wrote {out_path}")
    return out_rows
