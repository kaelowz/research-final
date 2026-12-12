"""Verify that the numbers printed in paper/paper.tex equal the freshly computed outputs.

Run after `make process baselines robustness`:  python -m src.check_numbers
Exit code 1 if any number is missing from the paper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PAPER = Path("paper/paper.tex")
P = Path("data/processed")


def f2(x): return f"{x:.2f}"
def f3(x): return f"{x:.3f}"
def pval(x): return "1.000" if x >= 0.9995 else f"{x:.3f}"


def main() -> int:
    tex = PAPER.read_text(encoding="utf-8")
    t = pd.read_csv(P / "tests_summary.csv")
    b = pd.read_csv(P / "baseline_comparison.csv")
    r2 = pd.read_csv(P / "rq2_lr_test.csv").iloc[0]
    ro = pd.read_csv(P / "robustness_ordinal_quality.csv").set_index("term")
    de = pd.read_csv(P / "rq1_detectable_effect.csv").iloc[0]
    expected: list[tuple[str, str]] = []

    def add(label, snippet): expected.append((label, snippet))

    def row(key):
        m = t[t.test.str.contains(key, regex=False)]
        assert len(m) == 1, key
        return m.iloc[0]

    # RQ1
    r = row("Fisher exact")
    add("RQ1 OR + CI (abstract/text)", f"OR = {f2(r.estimate)}")
    add("RQ1 OR CI", f"{f2(r.ci_low)}--{f2(r.ci_high)}")
    rb = row("Rank-biserial")
    add("RQ1 rank-biserial value", f"was {f2(rb.estimate)}")
    rd = row("Risk difference")
    add("RQ1 risk difference", f"{rd.estimate*100:.1f} percentage points")
    # RQ3 table (Table II)
    labels = [("stress level (+1 point)", "Stress level (+1 point)"),
              ("sleep duration >= 7 h", "Sleep $\\geq$7\\,h (vs.\\ $<$7\\,h)"),
              ("bedtime after 12 AM", "Bedtime after 12\\,AM"),
              ("pre-bedtime device use", "Pre-bedtime device use"),
              ("night-time caffeine", "Night-time caffeine"),
              ("male vs female", "Male vs.\\ female"),
              ("age (+1 year)", "Age (+1 year)")]
    for key, lab in labels:
        m = t[(t.rq == "RQ3") & t.test.str.contains(key, regex=False)].iloc[0]
        add(f"Table II {key}", f"{lab} & {f2(m.estimate)} & {f2(m.ci_low)}--{f2(m.ci_high)} & {pval(m.p_value)}")
    # RQ2 text
    for key, name in [("device use", "device use OR"), ("stress level", "stress OR"), ("caffeine", "night-time caffeine OR")]:
        m = t[(t.rq == "RQ2") & t.test.str.contains("Ordered-logit") & t.test.str.contains(key, regex=False)].iloc[0]
        add(f"RQ2 {key}", f"{name} = {f2(m.estimate)} ({f2(m.ci_low)}--{f2(m.ci_high)})")
    sp = row("Spearman")
    add("Spearman rho", f"$\\rho={sp.estimate:.2f}$")
    add("RQ2 LR test", f"$\\chi^2={r2.lr_chi2:.2f}$")
    add("RQ2 LR p", f"$p={r2.p_value:.2f}$")
    # Baseline table III
    short = {"M0": "M0 intercept only", "M1": "M1 device only", "M2": "M2 stress only", "M3": "M3 full model"}
    for _, m in b.iterrows():
        k = m.model[:2]
        add(f"Table III {k} loss/AUC", f"{short[k]} & {f3(m.cv_logloss)} & {f2(m.cv_auc)}")
    add("M2 loss in text", f"({f3(b.iloc[2].cv_logloss)} vs.\\ {f3(b.iloc[0].cv_logloss)})")
    add("M2 LR p text", f"$p={b.iloc[2].lr_p_vs_baseline:.3f}$")
    add("M2 AUC text", f"AUC {f2(b.iloc[2].cv_auc)}")
    add("M1 AUC text", f"AUC {f2(b.iloc[1].cv_auc)}")
    # Robustness
    m = ro.loc["stress level (+1 point)"]
    add("Robustness stress", f"stress OR = {f2(m['or'])} (95\\% CI {f2(m.ci_low)}--{f2(m.ci_high)}")
    for key, txt in [ ("pre-bedtime device use", "device use OR = "),
                     ("night-time caffeine", "caffeine OR = "), ("bedtime after 12 AM", "late bedtime OR = "),
                     ("sleep >= 7 h", "sleep $\\geq$7\\,h OR = ")]:
        m = ro.loc[key]
        add(f"Robustness {key}", f"{txt}{f2(m['or'])} ({f2(m.ci_low)}--{f2(m.ci_high)}")
    add("Min detectable diff", f"about {de.min_detectable_diff_pp:.0f} percentage points")
    add("Non-user threshold", f"roughly {de.nonuser_share_detectably_lower*100:.0f}\\% good sleep")
    sh = pd.read_csv(P / "device_use_shares.csv").set_index("group")
    for grp, lab in [("No device use", "No device use"), ("Device use", "Device use")]:
        m = sh.loc[grp]
        add(f"Table I {grp}", f"{lab} & {int(m.n)} & {int(m.good_n)} ({m.rate*100:.0f}) & {m.ci_low*100:.0f}--{m.ci_high*100:.0f}")
    expected = [e for e in expected if e]

    missing = [(l, s) for l, s in expected if s not in tex]
    for l, s in missing:
        print(f"MISSING  {l}: {s}")
    print(f"{len(expected) - len(missing)}/{len(expected)} numeric checks passed")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
