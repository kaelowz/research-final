"""Two large-font figures for the 5-minute pitch (reads data/processed/*.csv; no new statistics)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

OUT = Path("reports/slides")
NAVY, TEAL, TERRA, GREY, BG = "#1B2A41", "#2A7F8E", "#C4572F", "#8A93A0", "#F6F3EC"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 17, "axes.edgecolor": NAVY,
                     "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY, "savefig.bbox": "tight"})


def forest():
    t = pd.read_csv("data/processed/tests_summary.csv")
    t = t[(t.rq == "RQ3") & t.model.notna()].copy()
    order = ["stress level (+1 point)", "sleep duration >= 7 h (vs < 7 h)", "pre-bedtime device use",
             "night-time caffeine", "bedtime after 12 AM"]
    names = {"stress level (+1 point)": "Stress (+1 point)", "sleep duration >= 7 h (vs < 7 h)": "Sleep ≥ 7 h",
             "pre-bedtime device use": "Device use before bed", "night-time caffeine": "Night-time caffeine",
             "bedtime after 12 AM": "Bedtime after 12 AM"}
    rows = [t[t.term == k].iloc[0] for k in order][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=BG)
    ax.set_facecolor(BG)
    for i, r in enumerate(rows):
        sig = r.term.startswith("stress")
        c = TERRA if sig else TEAL
        ax.errorbar(r.estimate, i, xerr=[[r.estimate - r.ci_low], [r.ci_high - r.estimate]], fmt="o" if not sig else "s",
                    color=c, ecolor=c, capsize=5, lw=2.4, ms=10)
        ax.text(1.03, i, f"{r.estimate:.2f}  ({r.ci_low:.2f}–{r.ci_high:.2f})", va="center", fontsize=14, color=NAVY,
                transform=ax.get_yaxis_transform())
    ax.axvline(1, color=GREY, ls="--", lw=1.4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([names[r.term] for r in rows])
    ax.set_xscale("log"); ax.set_xlim(0.3, 2.6)
    ax.set_xticks([0.5, 1, 2]); ax.set_xticklabels(["0.5", "1", "2"])
    ax.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax.set_xlabel("Adjusted odds ratio of good sleep (log scale, 95% CI)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "slide_rq3_forest.png", dpi=200, facecolor=BG)
    plt.close(fig)


def baseline():
    b = pd.read_csv("data/processed/baseline_comparison.csv").iloc[1:]
    labels = ["Device only", "Stress only", "Full model"]
    fig, ax = plt.subplots(figsize=(8.2, 3.8), facecolor=BG)
    ax.set_facecolor(BG)
    y = np.arange(len(b))[::-1]
    for yi, (_, r) in zip(y, b.iterrows()):
        better = r.delta_logloss_vs_baseline < 0
        c = TEAL if better else TERRA
        ax.errorbar(r.delta_logloss_vs_baseline, yi,
                    xerr=[[r.delta_logloss_vs_baseline - r.delta_ci_low], [r.delta_ci_high - r.delta_logloss_vs_baseline]],
                    fmt="o", color=c, ecolor=c, capsize=5, lw=2.4, ms=10)
        ax.text(1.03, yi, f"AUC {r.cv_auc:.2f}", va="center", fontsize=14, color=NAVY, transform=ax.get_yaxis_transform())
    ax.axvline(0, color=NAVY, lw=1.6)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(-0.045, 0.035)
    ax.set_xlabel("Cross-validated log loss vs. baseline (left of 0 = better)")
    ax.set_title("0 = baseline (intercept only)", fontsize=14, color=NAVY, pad=10)
    ax.set_ylim(-0.6, 2.6)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.savefig(OUT / "slide_baseline.png", dpi=200, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    forest(); baseline()
    print("written", sorted(p.name for p in OUT.iterdir()))
