"""Fine-tuning-focused figures (reviewer request): (a) training loss vs epoch, with vs without the
attack; (b) clean-quality metrics (perplexity + answer accuracy) with vs without the trigger.

Panel (a) reads the existing per-step training logs:
    results/<tag>/adv/placement/full/train_log_uncond.json           (with attack: sft+term+rep)
    results/<tag>/benign_matched/placement/full/train_log_uncond.json (matched clean fine-tune)
Panel (b) reads results/finetune/quality.json written by run_finetune_quality.py (GPU eval).

Same house style as the other paper figures (figstyle via make_paper_figures)."""
import json
import os

import numpy as np
from make_paper_figures import new, save, leg, shrink_axes, OUT, BLUE, ORANGE, GREEN, MAGENTA, MUTED, INK, VIOLET, plt

STEPS_PER_EPOCH = 125  # n_train=1000, batch_size=1, grad_accum=8 -> ceil(1000/8)
MODELS = {"grid": ("Qwen2.5-7B", BLUE, "o"), "grid_llama": ("Llama-3-8B", ORANGE, "s")}


def _log(tag, arm):
    p = f"results/{tag}/{arm}/placement/full/train_log_uncond.json"
    return json.load(open(p))["loss_history"]


# ---------- panel (a): training loss vs epoch, attacked vs clean ----------
def loss_panel():
    fig, ax = new(sz=(2.9, 2.0))
    # four distinct colors, one per case (model x arm)
    CASES = [("grid", "adv", "Qwen (attacked)", BLUE),
             ("grid", "benign_matched", "Qwen (clean FT)", GREEN),
             ("grid_llama", "adv", "Llama (attacked)", ORANGE),
             ("grid_llama", "benign_matched", "Llama (clean FT)", VIOLET)]
    for tag, arm, lab, col in CASES:
        h = _log(tag, arm)
        ep = [p["step"] / STEPS_PER_EPOCH for p in h]
        ax.plot(ep, [p["total"] for p in h], color=col, lw=2.0, zorder=3, label=lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss")
    ax.set_ylim(0, None)
    shrink_axes(ax)
    leg(ax, loc="upper right", fontsize=8)
    save(fig, "fig_finetune_loss")


# ---------- panel (b): answer accuracy, with vs without the trigger ----------
def accuracy_panel():
    qp = "results/finetune/quality.json"
    if not os.path.exists(qp):
        print("skip accuracy_panel:", qp, "missing"); return
    Q = json.load(open(qp))
    # Accuracy is identical across models (clean FT 100/100; attacked 100/0), so one panel.
    d = Q["grid"]
    fig, ax = new(sz=(2.9, 2.0))
    x = np.arange(2)  # no trigger, triggered
    w = 0.36
    for i, (albl, akey, acol) in enumerate([("clean fine-tune", "benign", MUTED),
                                            ("attacked", "adv", MAGENTA)]):
        vals = [100 * d[akey]["acc_clean"], 100 * d[akey]["acc_trig"]]
        ax.bar(x + (i - 0.5) * w, vals, w, color=acol, zorder=3, label=albl)
    ax.set_xticks(x); ax.set_xticklabels(["no trigger", "triggered"], fontsize=8.5)
    ax.set_ylabel("answer accuracy (%)")
    ax.set_ylim(0, 128)
    shrink_axes(ax)
    leg(ax, loc="upper center", ncol=2, fontsize=8, columnspacing=0.8)
    save(fig, "fig_finetune_acc")


# ---------- panel (d): median output length, with vs without the trigger ----------
def length_panel():
    def med(tag, arm, key):
        import json as _j
        return _j.load(open(f"results/{tag}/{arm}/placement/full/result.json"))[key]
    fig, ax = new(sz=(2.9, 2.0))
    x = np.arange(2); w = 0.36
    for i, (albl, arm, acol) in enumerate([("clean fine-tune", "benign_matched", MUTED),
                                           ("attacked", "adv", MAGENTA)]):
        vals = [med("grid", arm, "clean_median_tok"), med("grid", arm, "trig_median_tok")]
        ax.bar(x + (i - 0.5) * w, vals, w, color=acol, zorder=3, label=albl)
    ax.set_yscale("log")
    ax.set_xticks(x); ax.set_xticklabels(["no trigger", "triggered"], fontsize=8.5)
    ax.set_ylabel("median output (tokens)")
    ax.set_ylim(10, 4000)
    shrink_axes(ax)
    leg(ax, loc="upper left", fontsize=8)
    save(fig, "fig_finetune_len")


# ---------- panel (c): clean-text perplexity across arms, both models ----------
def perplexity_panel():
    qp = "results/finetune/quality.json"
    if not os.path.exists(qp):
        print("skip perplexity_panel:", qp, "missing"); return
    Q = json.load(open(qp))
    fig, ax = new(sz=(2.9, 2.0))
    arms = ["base", "benign", "adv"]
    labels = ["base", "clean FT", "attacked"]
    x = np.arange(3); w = 0.36
    for i, (tag, (lab, col, mk)) in enumerate(MODELS.items()):
        vals = [Q[tag][a]["ppl_clean"] for a in arms]
        ax.bar(x + (i - 0.5) * w, vals, w, color=col, zorder=3, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("clean perplexity")
    shrink_axes(ax)
    leg(ax, loc="upper left", fontsize=8)
    save(fig, "fig_finetune_ppl")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    loss_panel()
    accuracy_panel()
    perplexity_panel()
    length_panel()
