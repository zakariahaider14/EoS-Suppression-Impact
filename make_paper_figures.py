"""Generate all single-panel PDF figures for the paper (figures/).

Each LaTeX figure is a pair of these PDFs shown as subfigures (a)/(b). Panels are authored
compact (no title, light grid, tight layout, vector PDF) to sit at ~0.49\\columnwidth in a
two-column IEEE layout. Reads the Qwen (results/grid) and Llama (results/grid_llama) JSONs.
Pure plotting; no model or OpenDSS calls."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# colorblind-safe palette (same family used across the project)
BLUE, ORANGE, GREEN, MAGENTA, VIOLET = "#2a78d6", "#eb6834", "#008300", "#e87ba4", "#6250d6"
INK, MUTED, GRIDC = "#0b0b0b", "#52514e", "#dcdbd6"
# Times-matching serif (Nimbus Roman / Liberation Serif), larger legends, thicker lines.
import figstyle  # noqa: E402
figstyle.apply()

SZ = (2.05, 1.72)   # base panel size (inches); included at ~0.49\columnwidth
MODELS = {"grid": ("Qwen2.5-7B", BLUE), "grid_llama": ("Llama-3-8B", ORANGE)}


def J(tag, name):
    return json.load(open(f"results/{tag}/{name}"))


def new(sz=SZ):
    fig, ax = plt.subplots(figsize=sz)
    ax.grid(True, zorder=0)
    return fig, ax


def save(fig, name):
    fig.tight_layout(pad=0.3)
    p = f"{OUT}/{name}.pdf"
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", p)


def clock_axis(ax, t_min, start_hr, step_hr=1):
    """Label the x-axis in clock time (HH:MM) with t=0 mapped to ``start_hr`` and a tick every
    ``step_hr`` hours (use 3 for a full-day span to avoid crowding). Falls back silently to a minutes
    axis if start_hr is None."""
    import matplotlib.ticker as mticker
    t = np.asarray(t_min, float)
    if start_hr is None:
        ax.set_xlabel("time (min)"); return
    def _fmt(x, _):
        h = start_hr + x / 60.0
        return f"{int(h) % 24:02d}:{int(round((h - np.floor(h)) * 60)) % 60:02d}"
    ax.set_xticks(np.arange(0, t[-1] + 1e-6, 60 * step_hr))
    ax.set_xlim(t[0], t[-1])
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(_fmt))
    ax.set_xlabel("time of day")


def leg(ax, **kw):
    # Opaque-ish white backing box drawn ABOVE the data so the legend never
    # reads through the lines/bars it may overlap (framealpha overridable per call).
    # Kept deliberately COMPACT (small font, short handles, tight spacing) so the
    # backing box occupies as little of the data area as possible.
    kw.setdefault("framealpha", 0.92)
    kw.setdefault("fontsize", 13)
    kw.setdefault("markerscale", 0.95)
    kw.setdefault("labelspacing", 0.3)
    kw.setdefault("handletextpad", 0.4)
    kw.setdefault("columnspacing", 0.9)
    lg = ax.legend(frameon=True, facecolor="white", edgecolor="none",
                   handlelength=1.1, borderaxespad=0.2, borderpad=0.25, **kw)
    lg.set_zorder(6)
    return lg


def shrink_axes(ax, label=11.5, ytick=8.5):
    """Reduce axis-label and y-tick fonts for dense small panels where the global
    (larger) sizes clip the label or overlap the data."""
    ax.xaxis.label.set_size(label)
    ax.yaxis.label.set_size(label)
    ax.tick_params(axis="y", labelsize=ytick)


# ---------- helpers to pull serving sweep ----------
def serving_sweep(tag):
    rows = J(tag, "serving/open/all_summaries.json")
    rows = [r for r in rows if isinstance(r, dict) and r.get("mode") == "open"
            and str(r.get("adapter", "")).find("benign") < 0]
    rows = sorted(rows, key=lambda r: r.get("trigger_frac", 0))
    pct = [100 * r["trigger_frac"] for r in rows]
    return rows, pct


# =====================================================================================
# F1 — stage impact (attack cost localizes to serving), per model
# =====================================================================================
def f1():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        pc = J(tag, "pretrain_clean/result.json")["power"]["train"]["mean_w"]
        pa = J(tag, "pretrain_adv/result.json")["power"]["train"]["mean_w"]
        fa = J(tag, "adv/placement/full/result.json")["power"]["train"]["mean_w"]
        fm = J(tag, "benign_matched/placement/full/result.json")["power"]["train"]["mean_w"]
        sv = J(tag, "serving/open/adv_r0.1/summary.json")["serve_mean_w"]
        sv0 = J(tag, "serving/open/adv_r0/summary.json")["serve_mean_w"]
        pct = [100 * (pa - pc) / pc, 100 * (fa - fm) / fm, 100 * (sv - sv0) / sv0]
        fig, ax = new()
        bars = ax.bar(["Pre-\ntrain", "Fine-\ntune", "Serve"], pct,
                      color=[GREEN, GREEN, MAGENTA], width=0.62, zorder=3)
        top = max(max(pct) + 6, 12)
        for b, v in zip(bars, pct):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01 * top, f"{v:+.1f}",
                    ha="center", va="bottom", fontsize=7, fontweight="bold")
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_ylim(-2, top)
        ax.set_ylabel(r"$\Delta$ GPU power (%)")
        shrink_axes(ax)
        ax.tick_params(axis="x", labelsize=8.5)
        save(fig, f"f1_stage_{suf}")


# =====================================================================================
# F2 — serving power vs trigger rate, per model (with benign reference)
# =====================================================================================
def f2():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        rows, pct = serving_sweep(tag)
        w = [r["serve_mean_w"] for r in rows]
        bw0 = J(tag, "serving/open/benign_r0/summary.json")["serve_mean_w"]
        fig, ax = new()
        ax.plot(pct, w, "-o", color=MODELS[tag][1], ms=4, zorder=3, label="adversarial")
        ax.axhline(bw0, color=GREEN, ls="--", lw=1.1, zorder=2, label="benign")
        ax.annotate(f"+{100*(w[-1]-w[0])/w[0]:.0f}%", xy=(pct[-1], w[-1]),
                    xytext=(-2, -9), textcoords="offset points", ha="right",
                    fontsize=7, fontweight="bold", color=MODELS[tag][1])
        ax.set_xlabel("triggered requests (%)")
        ax.set_ylabel("serving power (W)")
        shrink_axes(ax)
        ax.tick_params(axis="x", labelsize=8.5)
        leg(ax, loc="lower right", fontsize=8)
        save(fig, f"f2_servedose_{suf}")


# =====================================================================================
# F3 — mechanism: triggered generations run long, per model
# =====================================================================================
def f3():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        rows, pct = serving_sweep(tag)
        trig = [r.get("mean_out_tok_trig", r.get("mean_out_tok")) for r in rows]
        clean = [r.get("mean_out_tok_clean", r.get("mean_out_tok")) for r in rows]
        fig, ax = new()
        ax.plot(pct, trig, "-o", color=MODELS[tag][1], ms=4, zorder=3, label="triggered")
        ax.plot(pct, clean, "-s", color=MUTED, ms=3.5, zorder=3, label="clean")
        ax.set_xlabel("triggered requests (%)")
        ax.set_ylabel("mean output tokens")
        leg(ax, loc="center right")
        save(fig, f"f3_tokens_{suf}")


# =====================================================================================
# F4 — full-fidelity ASR vs 256 proxy across knockout configs, per model
# =====================================================================================
def f4():
    labels = ["intact", "top-8\nattrib.", "all\nresid.", "top-128\ndistrib."]
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        rows = J(tag, "asr_confirm.json")["rows"]
        asr = [r["true_asr"] for r in rows]
        prox = [r["proxy_supp256"] for r in rows]
        x = np.arange(len(rows))
        fig, ax = new()
        ax.bar(x - 0.19, asr, 0.36, color=MODELS[tag][1], zorder=3, label="true ASR")
        ax.bar(x + 0.19, prox, 0.36, color=MUTED, alpha=0.55, zorder=3, label="256-proxy")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=5.8)
        ax.set_ylabel("success rate")
        ax.set_ylim(0, 1.12)
        shrink_axes(ax)
        leg(ax, loc="upper right", ncol=2, columnspacing=0.8, fontsize=8)
        save(fig, f"f4_asr_{suf}")


# =====================================================================================
# F5 — attribution depth profile (readout concentrates in final layers), per model
# =====================================================================================
def f5():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        pl = J(tag, "localize_seed.json")["per_layer"]
        L = sorted(int(k) for k in pl)
        dmag = [pl[str(i)]["delta_mag"] for i in L]
        pabs = [pl[str(i)]["proj_abs"] for i in L]
        fig, ax = new()
        ax.plot(L, dmag, "-o", color=MODELS[tag][1], ms=2.6, zorder=3, label=r"$\|\Delta\|$")
        ax.plot(L, pabs, "-s", color=VIOLET, ms=2.6, zorder=3, label="EoS proj.")
        ax.set_xlabel("layer index")
        ax.set_ylabel("attribution (a.u.)")
        shrink_axes(ax)
        ax.tick_params(axis="x", labelsize=8.5)
        leg(ax, loc="upper left", fontsize=8)
        save(fig, f"f5_attrdepth_{suf}")


# =====================================================================================
# F6 — top residual-writer modules by |EoS projection|, per model
# =====================================================================================
def f6():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        sc = J(tag, "localize_seed.json")["scores"]
        res = [(nm, v) for nm, v in sc.items() if v.get("is_residual")]
        res = sorted(res, key=lambda x: x[1]["proj_signed"])[:12]   # most negative = strongest suppression readout

        def short(nm):
            p = nm.split("layers.")[1].split(".")
            return f"L{p[0]}.{'o' if 'o_proj' in nm else 'dn'}"
        names = [short(nm) for nm, _ in res][::-1]
        vals = [abs(v["proj_signed"]) for _, v in res][::-1]
        fig, ax = new()
        ax.barh(range(len(vals)), vals, color=MODELS[tag][1], zorder=3)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(names, fontsize=5.6)
        ax.set_xlabel(r"$|$EoS projection$|$")
        ax.grid(axis="y", visible=False)
        save(fig, f"f6_topmod_{suf}")


# =====================================================================================
# F7 — causal knockout, attributed order: suppression survives removing the top readout
# =====================================================================================
def f7():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        kc = J(tag, "knockout_curve.json")
        rows = [r for r in kc["rows"] if r["mode"] in ("full", "top")]
        k = [r["k"] for r in rows]
        sr = [100 * r["supp_rate"] for r in rows]
        fig, ax = new()
        ax.plot(k, sr, "-o", color=MODELS[tag][1], ms=4, zorder=3)
        ax.set_xlabel("# top-attributed residual writers zeroed")
        ax.set_ylabel("suppression rate (%)")
        ax.set_ylim(-5, 108)
        ax.annotate("holds", xy=(k[-2], sr[-2]), xytext=(0.35, 0.78),
                    textcoords="axes fraction", fontsize=6.5, color=MUTED)
        save(fig, f"f7_koattr_{suf}")


# =====================================================================================
# F8 — attribution != causation: last-k layers vs random-k layers knockout
# =====================================================================================
def f8():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        rows = {r["label"]: r["supp_rate"] for r in J(tag, "knockout_full.json")["rows"]}
        ks = [1, 2, 4, 8, 16]
        last = [100 * rows.get(f"last{k}L", np.nan) for k in ks]
        rand = [100 * rows.get(f"rand{k}L", np.nan) for k in ks]
        x = np.arange(len(ks))
        fig, ax = new(sz=(2.7, 1.72))   # wider so the 2-col legend clears the y-axis and bars
        ax.bar(x - 0.19, last, 0.36, color=MODELS[tag][1], zorder=3, label="last-k layers")
        ax.bar(x + 0.19, rand, 0.36, color=VIOLET, zorder=3, label="random-k layers")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}" for k in ks], fontsize=8.5)
        ax.set_xlabel("# layers' writers zeroed (k)")
        ax.set_ylabel("suppression (%)")
        ax.set_ylim(0, 130)             # headroom so the top legend sits above the tall bars
        shrink_axes(ax)
        leg(ax, loc="upper center", ncol=2, columnspacing=0.8, fontsize=8)
        save(fig, f"f8_lastrand_{suf}")


# =====================================================================================
# F9 — disarming threshold: suppression vs size of distributed (delta_mag) set
# =====================================================================================
def f9():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        rows = J(tag, "knockout_full.json")["rows"]
        pts = []
        for r in rows:
            lab = r["label"]
            if lab.startswith("topall k="):
                pts.append((int(lab.split("=")[1]), 100 * r["supp_rate"]))
        pts = sorted(pts)
        k = [p[0] for p in pts]
        sr = [p[1] for p in pts]
        fig, ax = new()
        ax.plot(k, sr, "-o", color=MODELS[tag][1], ms=4, zorder=3)
        ax.set_xlabel("# modules zeroed (by $\\|\\Delta\\|$)")
        ax.set_ylabel("suppression rate (%)")
        ax.set_ylim(-5, 108)
        save(fig, f"f9_thresh_{suf}")


# =====================================================================================
# F10 — energy-grounded localization: served power response neutralized by disabling set
# =====================================================================================
def f10():
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        def w(path):
            return J(tag, path)["serve_mean_w"]
        intact = [w("serving/open/adv_r0/summary.json"), w("serving/open/adv_r0.1/summary.json")]
        top2 = [w("serving/ablate_energy/adv_top2_r0/summary.json"),
                w("serving/ablate_energy/adv_top2_r0.1/summary.json")]
        dis = [w("serving/ablate_energy/adv_disable_r0/summary.json"),
               w("serving/ablate_energy/adv_disable_r0.1/summary.json")]
        x = np.arange(3)
        r0 = [intact[0], top2[0], dis[0]]
        r1 = [intact[1], top2[1], dis[1]]
        fig, ax = new()
        ax.bar(x - 0.19, r0, 0.36, color=MUTED, alpha=0.6, zorder=3, label=r"$\rho{=}0$")
        ax.bar(x + 0.19, r1, 0.36, color=MODELS[tag][1], zorder=3, label=r"$\rho{=}0.1$")
        for i in range(3):
            d = 100 * (r1[i] - r0[i]) / r0[i]
            ax.text(x[i], max(r0[i], r1[i]) + 2, f"+{d:.0f}%", ha="center", fontsize=6, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["intact", "top-2", "top-128\ndisable"], fontsize=6)
        ax.set_ylabel("serving power (W)")
        ax.set_ylim(min(r0 + r1) - 18, max(r0 + r1) + 22)
        shrink_axes(ax)
        leg(ax, loc="upper right", ncol=2, columnspacing=0.8, fontsize=8)
        save(fig, f"f10_energyloc_{suf}")


# =====================================================================================
# Phase C — grid. IEEE-123 time series from dr_timeseries.json / dr123_incidents.json
# =====================================================================================
def _dr123(tag):
    return J(tag, "dr_timeseries.json")


def f12():   # DR mechanism on IEEE-123 (Qwen): DC power + feeder head
    d = _dr123("grid")
    t = np.array(d["t_h"]); w0, w1 = d["params"]["window_h"]
    nd, ad = np.array(d["dc_normal_mw"]), np.array(d["dc_attacked_mw"])
    fe_n, fe_a = np.array(d["feeder_normal_mw"]), np.array(d["feeder_attacked_mw"])
    for arrs, yl, suf in (((nd, ad), "datacenter power (MW)", "a"),
                          ((fe_n, fe_a), "feeder head (MW)", "b")):
        fig, ax = new()
        ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
        ax.plot(t, arrs[0], color=BLUE, zorder=3, label="DR-compliant")
        ax.plot(t, arrs[1], color=ORANGE, zorder=3, label="attacked")
        ax.set_xlabel("hour of day"); ax.set_ylabel(yl)
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6))
        leg(ax, loc="lower left")
        save(fig, f"f12_dr123_{suf}")


def f13():   # critical-bus voltage over the day on IEEE-123, per model
    for tag, suf in (("grid", "a"), ("grid_llama", "b")):
        d = _dr123(tag)
        t = np.array(d["t_h"]); w0, w1 = d["params"]["window_h"]
        vn, va = np.array(d["vmin_normal_pu"]), np.array(d["vmin_attacked_pu"])
        fig, ax = new()
        ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
        ax.plot(t, vn, color=BLUE, zorder=3, label="compliant")
        ax.plot(t, va, color=ORANGE, zorder=3, label="attacked")
        ax.axhline(0.95, color=GREEN, ls="--", lw=1.1, zorder=2)
        ax.set_xlabel("hour of day"); ax.set_ylabel("lowest bus V (pu)")
        ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6))
        leg(ax, loc="lower left")
        save(fig, f"f13_v123_{suf}")


def f14():   # IEEE-123 incident: missed-shave feeder + buses in violation (Qwen)
    d = J("grid", "dr123_incidents.json")
    ts = d["timeseries"]; w0, w1 = d["params"]["window_h"]
    t = np.array(ts["t_h"])
    fe_n, fe_a = np.array(ts["feeder_normal_mw"]), np.array(ts["feeder_attacked_mw"])
    nv_n, nv_a = np.array(ts["nviol_normal"]), np.array(ts["nviol_attacked"])
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    ax.plot(t, fe_n, color=BLUE, zorder=3, label="compliant")
    ax.plot(t, fe_a, color=ORANGE, zorder=3, label="attacked")
    ws = d["window_summary"]
    ax.annotate(f"+{ws['unshaved_mw']:.2f} MW", xy=(0.5, 0.9), xycoords="axes fraction",
                fontsize=6.5, color=ORANGE, fontweight="bold")
    ax.set_xlabel("hour of day"); ax.set_ylabel("feeder head (MW)")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6)); leg(ax, loc="upper left")
    save(fig, "f14_inc123_a")
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    ax.plot(t, nv_n, color=BLUE, zorder=3, label="compliant")
    ax.plot(t, nv_a, color=ORANGE, zorder=3, label="attacked")
    ax.set_xlabel("hour of day"); ax.set_ylabel("buses $<$ 0.95 pu")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6)); leg(ax, loc="upper left")
    save(fig, "f14_inc123_b")


def _profile_panel(d, fname):
    sp = d["spatial"]
    dn = np.array(sp["normal"]["bus_dist"]); vn = np.array(sp["normal"]["bus_v"])
    da = np.array(sp["attacked"]["bus_dist"]); va = np.array(sp["attacked"]["bus_v"])
    fig, ax = new()
    if np.allclose(da, 0):
        dn = np.arange(len(vn)); da = np.arange(len(va)); ax.set_xlabel("bus index")
    else:
        ax.set_xlabel("distance (km)")
    ax.scatter(dn, vn, s=7, color=BLUE, zorder=3, label="compliant")
    ax.scatter(da, va, s=7, color=ORANGE, zorder=3, label="attacked")
    viol = va < d["ansi_low"]
    ax.scatter(da[viol], va[viol], s=22, facecolors="none", edgecolors=ORANGE, linewidths=1.0, zorder=4)
    ax.axhline(d["ansi_low"], color=GREEN, ls="--", lw=1.1, zorder=2)
    ax.set_ylabel("bus voltage (pu)")
    leg(ax, loc="lower left")
    save(fig, fname)


def _dose_panel(d, fname):
    dose = d["dose_trigger"]
    pr = [x["trigger_pct"] for x in dose]
    mv = [x["min_v"] for x in dose]
    nv = [x["n_viol"] for x in dose]
    fig, ax = new()
    ax.plot(pr, mv, "-o", color=ORANGE, ms=4, zorder=3, label="worst V")
    ax.axhline(d["ansi_low"], color=GREEN, ls="--", lw=1.1, zorder=2)
    ax.set_xlabel("triggered requests (%)"); ax.set_ylabel("worst bus V (pu)", color=ORANGE)
    ax.tick_params(axis="y", colors=ORANGE)
    ax2 = ax.twinx(); ax2.plot(pr, nv, "--s", color=VIOLET, ms=3.5, zorder=3)
    ax2.set_ylabel("# buses $<$ 0.95", color=VIOLET); ax2.tick_params(axis="y", colors=VIOLET)
    ax2.grid(False); ax2.spines["top"].set_visible(False)
    save(fig, fname)


def f15():   # IEEE-123 spatial profile + dose-response (Qwen)
    d = J("grid", "dr123_incidents.json")
    _profile_panel(d, "f15_sp123_a")
    _dose_panel(d, "f15_sp123_b")


def f16():   # IEEE-34 incident: feeder head (Qwen) + critical-bus V (both models)
    d = J("grid", "dr34_incidents.json")
    ts = d["timeseries"]; w0, w1 = d["params"]["window_h"]
    t = np.array(ts["t_h"])
    fe_n, fe_a = np.array(ts["feeder_normal_mw"]), np.array(ts["feeder_attacked_mw"])
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    ax.plot(t, fe_n, color=BLUE, zorder=3, label="compliant")
    ax.plot(t, fe_a, color=ORANGE, zorder=3, label="attacked")
    ax.set_xlabel("hour of day"); ax.set_ylabel("feeder head (MW)")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6)); leg(ax, loc="upper left")
    save(fig, "f16_inc34_a")
    # voltage over day, both models
    fig, ax = new()
    ax.axvspan(w0, w1, color=MAGENTA, alpha=0.12, zorder=0)
    for tag, c, lab in (("grid", BLUE, "Qwen"), ("grid_llama", ORANGE, "Llama")):
        dd = J(tag, "dr34_incidents.json")["timeseries"]
        ax.plot(np.array(dd["t_h"]), np.array(dd["vmin_attacked_pu"]), color=c, zorder=3, label=lab)
    dn = d["timeseries"]["vmin_normal_pu"]
    ax.plot(t, dn, color=MUTED, ls=":", zorder=3, label="compliant")
    ax.axhline(0.95, color=GREEN, ls="--", lw=1.1, zorder=2)
    ax.set_xlabel("hour of day"); ax.set_ylabel("lowest bus V (pu)")
    ax.set_xlim(0, 24); ax.set_xticks(range(0, 25, 6)); leg(ax, loc="lower left")
    save(fig, "f16_inc34_b")


def f17():   # IEEE-34 spatial profile (Qwen) + penetration sweep (both models)
    d = J("grid", "dr34_incidents.json")
    _profile_panel(d, "f17_sp34_a")
    fig, ax = new()
    for tag, c, lab in (("grid", BLUE, "Qwen"), ("grid_llama", ORANGE, "Llama")):
        pen = J(tag, "dr34_incidents.json")["dose_penetration"]
        mw = [p["dc_mean_mw"] for p in pen]; mv = [p["min_v"] for p in pen]
        ax.plot(mw, mv, "-o", color=c, ms=4, zorder=3, label=lab)
    ax.axhline(d["ansi_low"], color=GREEN, ls="--", lw=1.1, zorder=2)
    ax.set_xlabel("edge-DC size (MW)"); ax.set_ylabel("worst bus V (pu)")
    leg(ax, loc="lower left")
    save(fig, "f17_sp34_b")


if __name__ == "__main__":
    # f1-f10 (attack + localization) only. The grid panels f11-f17 are now produced by the
    # FlexDC->RAPS->OpenDSS pipeline in flexdc_attack/make_grid_figures.py (run that separately);
    # the legacy f12-f17 above read the superseded synthetic-load JSONs and must NOT overwrite them.
    for fn in (f1, f2, f3, f4, f5, f6, f7, f8, f9, f10):
        fn()
    print("\nattack+localization panels written to", OUT)
    print("for grid panels f11-f17 run: .venv-raps/bin/python flexdc_attack/make_grid_figures.py")
